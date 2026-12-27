"""One folder per asset: its files plus asset.json, which records how each file was made."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

#: What each step is made from.
MADE_FROM = {"cutout": "image", "mesh": "cutout", "prop": "mesh", "rig": "mesh", "video": "rig"}


class AssetError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Asset:
    def __init__(self, library: Path, name: str) -> None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
            raise AssetError("asset names use lowercase letters, digits, - and _")
        self.name = name
        self.path = library / name
        self._record = self.path / "asset.json"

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
        path = self.path / next(iter(entry["files"]))
        if not path.is_file():
            raise AssetError(f"{path} is recorded but missing")
        return path

    def work(self, step: str) -> Path:
        """A fresh scratch folder for one run; kept for its logs."""
        base = self.path / "work"
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        folder = base / f"{step}-{stamp}"
        folder.mkdir(parents=True)
        return folder

    def current(self, step: str, **settings: Any) -> bool:
        """Whether a step is done, up to date, and was made with these settings."""
        entry = self.record["steps"].get(step)
        return (entry is not None and "outdated_by" not in entry
                and all((self.path / name).is_file() for name in entry["files"])
                and all(entry["settings"].get(key) == value for key, value in settings.items()))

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
        hashes = {f.relative_to(self.path).as_posix(): sha256(f) for f in files}
        record = self.record  # read after the slow hashing, so another step's record is not lost
        changed = {step}
        for later, source in MADE_FROM.items():
            if source in changed:
                changed.add(later)
                if later in record["steps"]:
                    record["steps"][later]["outdated_by"] = step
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
