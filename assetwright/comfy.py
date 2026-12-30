"""Start a private ComfyUI, run graphs sequentially, stop it.

One server per job is slower than a warm one, but each stage starts with an empty GPU, which
matters on a 12 GB card where the image and mesh models do not fit together.
"""

from __future__ import annotations

import json
import math
import os
import socket
import stat
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Self

from assetwright import graphs, resources
from assetwright.library import sha256
from assetwright.process import KillOnCloseJob, WorkerError, log_tail
from assetwright.workers import trellis_cpu_uv

_UV_WORKER = Path(trellis_cpu_uv.__file__).resolve()


def _verified_bake(path: Path, size: int) -> dict:
    """Require evidence from this graph's CPU bake before returning any output."""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024:
            raise ValueError("missing or unsafe receipt")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TypeError("expected a JSON object")
        elapsed = data.get("elapsed_seconds")
        pins = trellis_cpu_uv.PINS
        if (data.get("schema") != trellis_cpu_uv.SCHEMA
                or data.get("implementation") != trellis_cpu_uv.IMPLEMENTATION
                or data.get("blocked_packages") != list(trellis_cpu_uv.DENIED)
                or data.get("loaded_forbidden_packages") != []
                or data.get("worker_sha256") != sha256(_UV_WORKER)
                or data.get("verified_sources") not in (pins, pins | trellis_cpu_uv.OPTIONAL_PINS)):
            raise ValueError("worker, source or renderer identity mismatch")
        if (any(type(data.get(field)) is not int or data[field] <= 0
                for field in ("size", "triangles", "covered_texels"))
                or data["size"] != size or data["covered_texels"] > size * size
                or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0):
            raise ValueError("invalid bake measurements or unexpected texture size")
    except (OSError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise WorkerError(f"Invalid TRELLIS CPU UV receipt {path}: {exc}") from exc
    return data


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class ComfyServer:
    """Context manager around one ComfyUI process whose files all live in `work`.

    Entering only starts it; `run` waits until it is up. Calls to `run` are serialized so
    multiple graphs can use the same private server in sequence.
    """

    def __init__(self, python: Path, main: Path, work: Path, *,
                 models: dict[str, Path] | None = None, custom_nodes: Sequence[str] = (),
                 offload_inactive_models: bool = False, startup_timeout_s: float = 300,
                 run_timeout_s: float = 1800, ram_floor_gb: float = 4.0) -> None:
        if not isinstance(offload_inactive_models, bool):
            raise TypeError("offload_inactive_models must be a bool")
        for name, value in (("startup_timeout_s", startup_timeout_s), ("run_timeout_s", run_timeout_s)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be a finite positive number")
        if (isinstance(ram_floor_gb, bool) or not isinstance(ram_floor_gb, (int, float))
                or not math.isfinite(ram_floor_gb) or ram_floor_gb < 0):
            raise ValueError("ram_floor_gb must be a finite nonnegative number")
        self.work = work
        self.log = work / "server.log"
        self.port = _free_port()
        self._job: KillOnCloseJob | None = None
        self._child: subprocess.Popen | None = None
        self._python, self._main = python, main
        self._models = models or {}
        self._custom_nodes = tuple(custom_nodes)
        self._uv_report = work / "uv-bake.json" if self._custom_nodes == graphs.TRELLIS_NODES else None
        self.uv_bake: dict | None = None
        self._offload_inactive_models = offload_inactive_models
        self._startup_timeout_s = float(startup_timeout_s)
        self._run_timeout_s = float(run_timeout_s)
        self._ram_floor_gb = float(ram_floor_gb)
        self._run_lock = threading.Lock()

    def _command(self) -> list[str]:
        command = [
            str(self._python), "-s", "-B", str(self._main),
            "--listen", "127.0.0.1", "--port", str(self.port), "--cuda-device", "0",
            "--disable-auto-launch", "--disable-api-nodes", "--preview-method", "none",
            "--cache-none", "--database-url", "sqlite:///:memory:",
            "--disable-all-custom-nodes",
        ]
        if self._uv_report is not None:
            command[3:4] = [str(_UV_WORKER), "--report", str(self._uv_report.absolute()),
                            "--worker", str(self._main.absolute()), "--"]
        if self._custom_nodes:
            command += ["--whitelist-custom-nodes", *self._custom_nodes]
        if self._offload_inactive_models:
            command.append("--disable-smart-memory")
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

    def _check_ram_floor(self) -> None:
        if self._ram_floor_gb == 0:
            return
        try:
            available = resources.free_ram_gb()
        except Exception as exc:
            raise WorkerError(
                f"Could not check ComfyUI's system-memory floor; log {self.log}\n{log_tail(self.log)}"
            ) from exc
        if (isinstance(available, bool) or not isinstance(available, (int, float))
                or not math.isfinite(available)):
            raise WorkerError(
                f"Free system-memory measurement was invalid; log {self.log}\n{log_tail(self.log)}")
        if available < self._ram_floor_gb:
            raise WorkerError(
                f"ComfyUI needs at least {self._ram_floor_gb:.1f} GiB free system memory; "
                f"{available:.1f} GiB is available; log {self.log}\n{log_tail(self.log)}"
            )

    def __enter__(self) -> Self:
        for kind in ("input", "output", "temp", "user"):
            (self.work / kind).mkdir(parents=True, exist_ok=True)
        self._check_ram_floor()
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
        job, child = self._job, self._child
        self._job = None
        self._child = None
        try:
            if job is not None:
                job.close()
        finally:
            if child is not None:
                if child.poll() is None:
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        try:
                            child.terminate()
                        except OSError:
                            pass
                        try:
                            child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                else:
                    child.wait()

    def _timeout_error(self, operation: str, timeout_s: float) -> WorkerError:
        return WorkerError(
            f"ComfyUI {operation} exceeded {timeout_s:g} s; log {self.log}\n{log_tail(self.log)}")

    def _wait_until_up(self) -> None:
        deadline = time.monotonic() + self._startup_timeout_s
        while True:
            self._check_alive()
            self._check_ram_floor()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise self._timeout_error("startup", self._startup_timeout_s)
            try:
                self._get("/system_stats", timeout_s=min(30.0, remaining))
                self._check_alive()
                self._check_ram_floor()
                return
            except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise self._timeout_error("startup", self._startup_timeout_s)
                time.sleep(min(0.5, remaining))

    def _check_alive(self) -> None:
        if self._child is None:
            raise WorkerError(f"ComfyUI was not started; log {self.log}\n{log_tail(self.log)}")
        if self._child.poll() is not None:
            raise WorkerError(
                f"ComfyUI exited with {self._child.returncode}; log {self.log}\n{log_tail(self.log)}")

    def _get(self, path: str, *, timeout_s: float = 30.0) -> dict:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}{path}", timeout=timeout_s) as reply:
            return json.load(reply)

    def _output_snapshot(self) -> dict[str, tuple[int, int, int, int]]:
        output_root = self.work / "output"
        snapshot: dict[str, tuple[int, int, int, int]] = {}
        for path in output_root.rglob("*"):
            try:
                info = path.stat()
                if stat.S_ISREG(info.st_mode):
                    snapshot[path.relative_to(output_root).as_posix()] = (
                        info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino)
            except OSError:
                continue
        return snapshot

    def _history_output_paths(self, record: dict) -> set[str]:
        output_root = (self.work / "output").resolve()
        outputs = record.get("outputs")
        if not isinstance(outputs, dict):
            return set()
        found: set[str] = set()
        for node_output in outputs.values():
            if not isinstance(node_output, dict):
                continue
            for values in node_output.values():
                if not isinstance(values, list):
                    continue
                for value in values:
                    if not isinstance(value, dict):
                        continue
                    filename = value.get("filename")
                    subfolder = value.get("subfolder", "")
                    if (not isinstance(filename, str) or not filename
                            or not isinstance(subfolder, str)
                            or value.get("type", "output") != "output"):
                        continue
                    try:
                        path = (output_root / subfolder / filename).resolve()
                        if path.is_relative_to(output_root):
                            found.add(path.relative_to(output_root).as_posix())
                    except OSError:
                        continue
        return found

    def _new_output_files(
            self, record: dict, before: dict[str, tuple[int, int, int, int]],
            after: dict[str, tuple[int, int, int, int]]) -> list[Path]:
        changed = {relative for relative, signature in after.items()
                   if before.get(relative) != signature}
        history_paths = self._history_output_paths(record)
        selected = changed & history_paths if history_paths else changed
        output_root = (self.work / "output").resolve()
        return sorted(output_root / Path(relative) for relative in selected)

    def run(self, graph: dict[str, dict]) -> list[Path]:
        """Queue one graph, wait for it, and return only this invocation's files."""
        with self._run_lock:
            self._check_ram_floor()
            self._wait_until_up()
            self.uv_bake = None
            if self._uv_report is not None:
                if self._uv_report.exists() or self._uv_report.is_symlink():
                    raise WorkerError(f"Stale TRELLIS CPU UV receipt {self._uv_report}")
                texture_size = graph.get("finish", {}).get("inputs", {}).get("texture_size")
                if type(texture_size) is not int or texture_size <= 0:
                    raise WorkerError("TRELLIS graph has no valid texture size")
            before = self._output_snapshot()
            deadline = time.monotonic() + self._run_timeout_s
            body = json.dumps({"prompt": graph, "client_id": uuid.uuid4().hex}).encode()
            request = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/prompt", data=body,
                headers={"Content-Type": "application/json"})
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise self._timeout_error("graph run", self._run_timeout_s)
            try:
                with urllib.request.urlopen(request, timeout=min(60.0, remaining)) as reply:
                    response = json.load(reply)
                prompt_id = response.get("prompt_id") if isinstance(response, dict) else None
                if not isinstance(prompt_id, str) or not prompt_id:
                    raise ValueError("ComfyUI returned no prompt_id")
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")
                raise WorkerError(
                    f"ComfyUI rejected the graph: {detail}; log {self.log}\n{log_tail(self.log)}") from exc
            except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
                raise WorkerError(
                    f"Could not queue the ComfyUI graph: {exc}; log {self.log}\n{log_tail(self.log)}") from exc

            while True:
                self._check_alive()
                self._check_ram_floor()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise self._timeout_error("graph run", self._run_timeout_s)
                try:
                    history = self._get(f"/history/{prompt_id}", timeout_s=min(30.0, remaining))
                    record = history.get(prompt_id) if isinstance(history, dict) else None
                except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError):
                    record = None  # a long node can temporarily starve or reset the HTTP thread
                if isinstance(record, dict):
                    status = record.get("status")
                    if not isinstance(status, dict) or status.get("status_str") != "success":
                        raise WorkerError(
                            f"ComfyUI graph failed; log {self.log}\n{log_tail(self.log)}")
                    self._check_ram_floor()
                    if self._uv_report is not None:
                        self.uv_bake = _verified_bake(self._uv_report, texture_size)
                    after = self._output_snapshot()
                    return self._new_output_files(record, before, after)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise self._timeout_error("graph run", self._run_timeout_s)
                time.sleep(min(1.0, remaining))
