"""Fingerprints for model inputs and asset-local, verified rig predictions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from assetwright.config import Machine
from assetwright.library import Asset, AssetError, file_hashes, sha256

PACKAGE = Path(__file__).parent
CODE = {".py", ".yaml", ".yml", ".json"}
WEIGHTS = {".safetensors", ".bin", ".ckpt", ".pt", ".pth", ".onnx"}


def _digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _identity(root: Path, *, source: bool = False) -> dict:
    """Hash the configured code or model files, ignoring generated Python caches."""
    root = Path(root).resolve()
    if not root.is_dir():
        return {"path": str(root), "sha256": sha256(root) if root.is_file() else None}
    suffixes = CODE if source else CODE | WEIGHTS
    files = sorted(
        path for path in root.rglob("*")
        if path.suffix.lower() in suffixes
        and path.name not in {"pose.pth", "bw_normal.pth"}  # unused MIA checkpoints
        and path.is_file()
    )
    return {"path": str(root), "files": dict(zip(
        (file.relative_to(root).as_posix() for file in files), file_hashes(files), strict=True))}


def _weights(root: Path) -> dict:
    identity = _identity(root)
    if not identity.get("sha256") and not any(
        Path(name).suffix.lower() in WEIGHTS for name in identity.get("files", {})
    ):
        raise AssetError(f"no model weights found at {root}")
    return identity


def cutout_settings(machine: Machine, workers: Path, image: Path) -> dict:
    recipe = {"worker": _identity(workers / "cutout.py"),
              "python": _identity(machine.rig_python), "model": _weights(machine.birefnet)}
    return {"recipe": _digest(recipe), "image_sha256": sha256(image)}


class Prediction:
    """One NPZ per input recipe. Only promote fresh output after a successful Blender bind."""

    def __init__(self, asset: Asset, machine: Machine, workers: Path, mesh: Path, kind: str,
                 **settings: object) -> None:
        self.mesh = mesh
        inputs = {"kind": kind, "settings": settings, "mesh_sha256": sha256(mesh),
                  "predict_rig": _identity(workers / "predict_rig.py"),
                  "skeleton": _identity(PACKAGE / "skeleton.py")}
        if kind == "mia":
            inputs.update(python=_identity(machine.rig_python),
                          source=_identity(machine.mia_source, source=True),
                          pytorch3d=_identity(machine.mia_source.parent / "pytorch3d", source=True),
                          weights=_weights(machine.mia_weights))
        else:
            inputs.update(python=_identity(machine.creature_python),
                          source=_identity(machine.skintokens_source, source=True),
                          weights=_weights(machine.skintokens_weights),
                          predict_skintokens=_identity(workers / "predict_rig_skintokens.py"),
                          skinning=_identity(PACKAGE / "skinning.py"))
        self.inputs = inputs
        self.key = _digest(inputs)
        self.path = asset.path / "work" / "predictions" / f"{kind}-{self.key}.npz"
        self.manifest = self.path.with_suffix(".json")
        self._candidate: tuple[Path, dict] | None = None

    def _record(self, path: Path) -> dict:
        return {"inputs": self.inputs, "sha256": sha256(path)}

    def verified(self) -> bool:
        if not self.path.is_file() or not self.manifest.is_file():
            return False
        try:
            record = json.loads(self.manifest.read_text(encoding="utf-8"))
            return self.path.stat().st_size > 0 and record == self._record(self.path)
        except (OSError, ValueError):
            return False

    def stage(self, made: Path) -> Path:
        if not made.is_file() or not made.stat().st_size:
            raise AssetError(f"missing or empty prediction from rig worker: {made}")
        self._candidate = made, self._record(made)
        return made

    def publish(self) -> None:
        """Commit the exact bytes that the downstream workers successfully consumed."""
        if self._candidate is None:
            return
        made, record = self._candidate
        if sha256(self.mesh) != self.inputs["mesh_sha256"]:
            raise AssetError("mesh changed during prediction, run the rig stage again")
        if not made.is_file() or sha256(made) != record["sha256"]:
            raise AssetError("prediction changed during binding, run the rig stage again")
        partial = made.with_suffix(".json")
        partial.write_text(json.dumps(record, indent=2), encoding="utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        made.replace(self.path)
        partial.replace(self.manifest)
        self._candidate = None
