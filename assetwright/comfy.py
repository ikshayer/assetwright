"""Start a private ComfyUI, run one graph, stop it.

One server per job is slower than a warm one, but each stage starts with an empty GPU, which
matters on a 12 GB card where the image and mesh models do not fit together.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Self

from assetwright.process import KillOnCloseJob, WorkerError, log_tail


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class ComfyServer:
    """Context manager around one ComfyUI process whose files all live in `work`.

    Entering only starts it; `run` waits until it is up, so other work can go on meanwhile.
    """

    def __init__(self, python: Path, main: Path, work: Path, *,
                 models: dict[str, Path] | None = None, custom_nodes: Sequence[str] = ()) -> None:
        self.work = work
        self.log = work / "server.log"
        self.port = _free_port()
        self._job: KillOnCloseJob | None = None
        self._child: subprocess.Popen | None = None
        self._python, self._main = python, main
        self._models = models or {}
        self._custom_nodes = custom_nodes

    def _command(self) -> list[str]:
        command = [
            str(self._python), "-s", "-B", str(self._main),
            "--listen", "127.0.0.1", "--port", str(self.port), "--cuda-device", "0",
            "--disable-auto-launch", "--disable-api-nodes", "--preview-method", "none",
            "--cache-none", "--database-url", "sqlite:///:memory:",
            "--disable-all-custom-nodes",
        ]
        if self._custom_nodes:
            command += ["--whitelist-custom-nodes", *self._custom_nodes]
        for kind in ("input", "output", "temp", "user"):
            command += [f"--{kind}-directory", str(self.work / kind)]
        if self._models:
            config = self.work / "models.yaml"  # JSON is valid YAML
            config.write_text(json.dumps({"assetwright": {
                "base_path": str(self.work), "is_default": True,
                **{kind: str(path) for kind, path in self._models.items()},
            }}), encoding="utf-8")
            command += ["--extra-model-paths-config", str(config)]
        return command

    def __enter__(self) -> Self:
        for kind in ("input", "output", "temp", "user"):
            (self.work / kind).mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "PYTHONDONTWRITEBYTECODE": "1", "TEMP": str(self.work / "temp"),
               "TMP": str(self.work / "temp")}
        self._job = KillOnCloseJob()
        try:
            with self.log.open("wb") as stream:
                self._child = subprocess.Popen(
                    self._command(), stdout=stream, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, env=env, cwd=self._main.parent)
            self._job.add(self._child)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._job is not None:
            self._job.close()
            self._job = None
        if self._child is not None:
            self._child.wait()

    def _wait_until_up(self) -> None:
        while True:
            self._check_alive()
            try:
                self._get("/system_stats")
                return
            except (urllib.error.URLError, OSError):
                time.sleep(0.5)

    def _check_alive(self) -> None:
        if self._child is not None and self._child.poll() is not None:
            raise WorkerError(
                f"ComfyUI exited with {self._child.returncode}; log {self.log}\n{log_tail(self.log)}")

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=30) as reply:
            return json.load(reply)

    def run(self, graph: dict[str, dict]) -> list[Path]:
        """Queue one graph, wait for it, and return the files it wrote."""
        self._wait_until_up()
        body = json.dumps({"prompt": graph, "client_id": uuid.uuid4().hex}).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/prompt", data=body,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                prompt_id = json.load(reply)["prompt_id"]
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise WorkerError(f"ComfyUI rejected the graph: {detail}") from exc
        while True:
            self._check_alive()
            try:
                record = self._get(f"/history/{prompt_id}").get(prompt_id)
            except (urllib.error.URLError, TimeoutError):
                record = None  # a long node can starve the HTTP thread; process death is checked above
            if record:
                status = record["status"]
                if status["status_str"] != "success":
                    raise WorkerError(f"ComfyUI graph failed; log {self.log}\n{log_tail(self.log)}")
                return sorted(p for p in (self.work / "output").rglob("*") if p.is_file())
            time.sleep(1)
