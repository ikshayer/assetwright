"""One folder per asset: its files plus asset.json, which records how each file was made."""

from __future__ import annotations

import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

#: What each step is made from.
MADE_FROM = {"cutout": "image", "mesh": "cutout", "prop": "mesh", "rig": "mesh", "video": "rig"}

# Batch policy, not a measured model requirement: small outputs stay serial.
_PARALLEL_HASH_MIN_BYTES = 8 * 1024 * 1024


class AssetError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _output_hashes(files: list[Path]) -> list[str]:
    """Hash in input order, with at most two streaming readers for large batches."""
    parallel = False
    if len(files) > 1:
        try:
            parallel = sum(path.stat().st_size for path in files) >= _PARALLEL_HASH_MIN_BYTES
        except OSError:
            # Size is only a scheduling hint. Let ordered streaming reads report
            # the actual file error, just as the serial finish path did.
            pass
    if not parallel:
        return [sha256(path) for path in files]
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="asset-hash") as pool:
        futures = [pool.submit(sha256, path) for path in files]
        try:
            return [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            # The executor waits for active readers before propagating the error.
            raise


def _editable_mesh(steps: dict[str, Any]) -> bool:
    """A single imported mesh, without a generated-image lineage, is editable input."""
    entry = steps.get("mesh")
    return (entry is not None and len(entry["files"]) == 1
            and "outdated_by" not in entry and not entry["models"]
            and "detail" not in entry["settings"]
            and "image" not in steps and "cutout" not in steps)


class Asset:
    def __init__(self, library: Path, name: str) -> None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
            raise AssetError("asset names use lowercase letters, digits, - and _")
        self.name = name
        self.path = library / name
        self._record = self.path / "asset.json"
        self._mesh_input_hashes: dict[str, str] | None = None

    @property
    def record(self) -> dict[str, Any]:
        if not self._record.is_file():
            return {"name": self.name, "steps": {}}
        return json.loads(self._record.read_text(encoding="utf-8"))

    def file(self, step: str) -> Path:
        """The main output of a finished step."""
        steps = self.record["steps"]
        entry = steps.get(step)
        kind = steps.get("image", {}).get("settings", {}).get("kind")
        command = "creature" if step == "rig" and kind == "creature" else step  # both record a rig
        if entry is None:
            raise AssetError(f"{self.name} has no {step} yet; run {command} first")
        if newer := entry.get("outdated_by"):
            raise AssetError(f"the {step} of {self.name} was made before the latest {newer}; run {command} again")
        if not entry["files"]:
            raise AssetError(f"{self.name} has no recorded {step} files; run {command} again")
        path = self.path / next(iter(entry["files"]))
        if not path.is_file():
            raise AssetError(f"{path} is recorded but missing")
        # Imported meshes can be edited before rigging. A successful downstream
        # finish accepts their new hash; reads themselves never change the record.
        problem = None
        if step == "mesh" and _editable_mesh(steps):
            try:
                self._mesh_input_hashes = {next(iter(entry["files"])): sha256(path)}
            except OSError as exc:
                raise AssetError(f"cannot verify mesh input {path}: {exc}") from exc
        else:
            problem = self._changed_step(step, steps, {})
        if problem:
            source, reason = problem
            if source == "image":
                remedy = "record the picture with image --file, then rerun " + command
            else:
                rerun = "creature" if source == "rig" and kind == "creature" else source
                remedy = f"run {rerun} again"
                if source != step:
                    remedy += f", then {command} again"
            raise AssetError(f"the {step} of {self.name} is not current: {source} {reason}; {remedy}")
        return path

    def work(self, step: str) -> Path:
        """A fresh scratch folder for one run; kept for its logs."""
        base = self.path / "work"
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        folder = base / f"{step}-{stamp}"
        folder.mkdir(parents=True)
        return folder

    def current(self, step: str, **settings: Any) -> bool:
        """Whether settings, recorded outputs and any recorded ancestors still match."""
        steps = self.record["steps"]
        entry = steps.get(step)
        if (entry is None or "outdated_by" in entry
                or not all(entry["settings"].get(key) == value for key, value in settings.items())):
            return False
        return self._changed_step(step, steps, {}) is None

    def _changed_step(
        self, step: str, steps: dict[str, Any], hashes: dict[Path, str],
    ) -> tuple[str, str] | None:
        """Check one record snapshot, hashing each file at most once per walk.

        Missing ancestor records are allowed: a step may start with an imported
        output. No digest cache survives this check, so later edits are re-read.
        """
        entry = steps.get(step)
        problem = None
        if entry is None or not entry["files"]:
            problem = (step, "has no recorded files")
        elif "outdated_by" in entry:
            problem = (step, f"predates the latest {entry['outdated_by']}")
        else:
            for name in entry["files"]:
                if not (self.path / name).is_file():
                    problem = (step, f"file {self.path / name} is recorded but missing")
                    break
            source = MADE_FROM.get(step)
            while source is not None and source not in steps:
                source = MADE_FROM.get(source)
            if problem is None and source is not None:
                problem = self._changed_step(source, steps, hashes)
            if problem is None:
                for name, expected in entry["files"].items():
                    path = self.path / name
                    if path not in hashes:
                        try:
                            hashes[path] = sha256(path)
                        except (FileNotFoundError, IsADirectoryError):
                            problem = (step, f"file {path} is recorded but missing")
                            break
                        except OSError as exc:
                            raise AssetError(f"cannot verify recorded file {path}: {exc}") from exc
                    if hashes[path] != expected:
                        problem = (step, f"file {path} differs from its recorded hash")
                        break
        return problem

    def install(self, made: dict[Path, Path]) -> list[Path]:
        """Move finished files (target: source) into place, all or none of them."""
        for target in made:
            if target.exists():
                try:
                    with target.open("r+b"):
                        pass
                except PermissionError as exc:
                    raise AssetError(f"{target} is open in another program; close it and run this "
                                     "again") from exc
        for target, source in made.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
        return list(made)

    def finish(self, step: str, files: list[Path], *, seconds: float, settings: dict[str, Any],
               models: dict[str, str]) -> None:
        """Record a step. `models` maps each model or source used to its licence."""
        names = [path.relative_to(self.path).as_posix() for path in files]
        hashes = dict(zip(names, _output_hashes(files), strict=True))
        record = self.record  # read after the slow hashing, so another step's record is not lost
        changed = {step}
        if MADE_FROM.get(step) == "mesh" and _editable_mesh(record["steps"]):
            mesh = record["steps"]["mesh"]
            try:
                mesh_hashes = {name: sha256(self.path / name) for name in mesh["files"]}
            except OSError as exc:
                raise AssetError(f"cannot verify mesh input of {self.name}: {exc}; run {step} again") from exc
            expected = self._mesh_input_hashes if self._mesh_input_hashes is not None else mesh["files"]
            if mesh_hashes != expected:
                raise AssetError(f"the mesh of {self.name} changed while {step} was running; run {step} again")
            if mesh_hashes != mesh["files"]:
                mesh["files"] = mesh_hashes
                changed.add("mesh")  # Other products still belong to the previous input.
        outdated_by = "mesh" if "mesh" in changed else step
        for later, source in MADE_FROM.items():
            if source in changed:
                changed.add(later)
                if later in record["steps"]:
                    record["steps"][later]["outdated_by"] = outdated_by
        record["steps"][step] = {
            "files": hashes,
            "settings": settings,
            "models": models,
            "seconds": round(seconds, 1),
            "finished": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        partial = self._record.with_suffix(".tmp")
        partial.write_text(json.dumps(record, indent=2), encoding="utf-8")
        partial.replace(self._record)
