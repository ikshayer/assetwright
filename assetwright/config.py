"""Where the tools and weights live on this PC (machine.toml)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Machine:
    library: Path
    clips: Path
    blender: Path
    ffmpeg: Path
    comfy_python: Path
    comfy_main: Path
    image_weights: Path
    sound_weights: Path
    trellis_python: Path
    trellis_main: Path
    rig_python: Path
    birefnet: Path
    mia_source: Path
    mia_weights: Path
    creature_python: Path
    skintokens_source: Path
    skintokens_weights: Path
    offload_inactive_models: bool = True


def read_machine(path: Path | None = None) -> Machine:
    """Read machine.toml without checking that what it points at exists."""
    path = path or Path(os.environ.get("ASSETWRIGHT_MACHINE", REPO / "machine.toml"))
    if not path.is_file():
        raise ConfigError(f"{path} not found; copy machine.example.toml to machine.toml and edit it")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8-sig"))  # Windows editors may add a mark
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"cannot read {path}: {exc} (write paths with / instead of \\)") from exc
    try:
        offload_inactive_models = raw["comfyui"].get("offload_inactive_models", True)
        if type(offload_inactive_models) is not bool:
            raise ConfigError(f"{path}: [comfyui].offload_inactive_models must be a boolean")
        return Machine(
            library=Path(raw["library"]),
            clips=Path(raw["clips"]),
            blender=Path(raw["blender"]),
            ffmpeg=Path(raw["ffmpeg"]),
            comfy_python=Path(raw["comfyui"]["python"]),
            comfy_main=Path(raw["comfyui"]["main"]),
            image_weights=Path(raw["comfyui"]["weights"]),
            sound_weights=Path(raw["comfyui"]["sound_weights"]),
            trellis_python=Path(raw["trellis"]["python"]),
            trellis_main=Path(raw["trellis"]["main"]),
            rig_python=Path(raw["rig"]["python"]),
            birefnet=Path(raw["rig"]["birefnet"]),
            mia_source=Path(raw["rig"]["mia_source"]),
            mia_weights=Path(raw["rig"]["mia_weights"]),
            creature_python=Path(raw["creature"]["python"]),
            skintokens_source=Path(raw["creature"]["skintokens_source"]),
            skintokens_weights=Path(raw["creature"]["skintokens_weights"]),
            offload_inactive_models=offload_inactive_models,
        )
    except KeyError as exc:
        raise ConfigError(f"{path} has no value for {exc}") from exc


def missing_paths(machine: Machine) -> dict[str, Path]:
    """The fields that point at nothing. The library is made when first used."""
    return {name: value for name, value in vars(machine).items()
            if name != "library" and isinstance(value, Path) and not value.exists()}


def load_machine(needs: set[str], path: Path | None = None) -> Machine:
    """`needs` names the fields this command uses; a tool it does not use may be missing."""
    machine = read_machine(path)
    missing = [f"{name} = {value}" for name, value in missing_paths(machine).items()
               if name in needs]
    if missing:
        raise ConfigError("machine.toml points at missing files:\n  " + "\n  ".join(missing))
    return machine
