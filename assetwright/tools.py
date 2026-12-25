"""Every tool the project uses: what it does, who uses it, whether it is here, and its licence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from assetwright.config import ConfigError, missing_paths, read_machine

NVDIFFRAST = "NVIDIA Source Code License, research and evaluation use only"


@dataclass(frozen=True)
class Tool:
    name: str
    does: str
    commands: tuple[str, ...]  # empty for an experiment
    licences: dict[str, str]  # part -> licence, as recorded in asset.json
    commercial: Literal["yes", "no", "check"]
    needs: tuple[str, ...] = ()  # Machine fields that must exist for it to count as installed
    why: str = ""  # why commercial use is not a plain yes


Z_IMAGE = Tool(
    "Z-Image", "reference picture from words", ("image",),
    {"Z-Image (Tongyi-MAI)": "Apache-2.0"}, "yes",
    needs=("comfy_python", "comfy_main", "image_weights"))
BIREFNET = Tool(
    "BiRefNet", "removes the background", ("cutout",),
    {"BiRefNet": "MIT"}, "yes", needs=("rig_python", "birefnet"))
TRELLIS = Tool(
    "TRELLIS.2", "textured mesh from a picture", ("mesh",),
    {"TRELLIS.2-4B": "MIT", "DINOv3 ViT-L": "Meta DINOv3 License",
     "nvdiffrast (texture baking)": NVDIFFRAST},
    "no", needs=("trellis_python", "trellis_main"),
    why="texture baking uses nvdiffrast, licensed for research and evaluation only")
MIA = Tool(
    "Make-It-Animatable", "humanoid skeleton and skinning", ("rig",),
    {"Make-It-Animatable code": "MIT", "Make-It-Animatable weights": "Apache-2.0, trained partly on Mixamo characters"},
    "check", needs=("rig_python", "mia_source", "mia_weights"),
    why="code MIT and weights Apache-2.0, but trained partly on Mixamo characters")
SKINTOKENS = Tool(
    "SkinTokens", "skeleton and skinning for any shape", ("rig", "creature"),
    {"SkinTokens": "MIT, with a GPL part (Michelangelo)"}, "check",
    needs=("creature_python", "skintokens_source", "skintokens_weights"),
    why="MIT, but its Michelangelo folder is GPL")
BLENDER = Tool(
    "Blender", "binding, clips, export and filming", ("rig", "creature", "video"),
    {"Blender": "GPL (what you make with it is yours)"}, "yes", needs=("blender",))
STABLE_AUDIO = Tool(
    "Stable Audio 3 Medium", "sound effects and ambience from words", ("sound",),
    {"Stable Audio 3 Medium": "Stability AI Community License",
     "T5Gemma text encoder": "Gemma Terms of Use"},
    "check", needs=("comfy_python", "comfy_main", "sound_weights"),
    why="free below USD 1 million yearly revenue, after registering with Stability AI")
QUATERNIUS = Tool(
    "Universal Animation Library", "humanoid animation clips (Quaternius)", ("rig",),
    {"Universal Animation Library": "CC0"}, "yes", needs=("clips",))
FFMPEG = Tool(
    "ffmpeg", "writes films and sound files", ("video", "sound"),
    {"ffmpeg": "LGPL or GPL, depending on the build"}, "yes", needs=("ffmpeg",))
ANIGEN = Tool(
    "AniGen", "picture to rigged mesh in one go", (),
    {"AniGen code": "MIT", "nvdiffrast": NVDIFFRAST,
     "DSINE": "Imperial College, restrictive"},
    "no", why="code MIT, but it needs nvdiffrast and DSINE, both restrictive")
UNIMATE = Tool(
    "UniMate", "animation from a text prompt", (),
    {"UniMate code": "MIT", "UniMate weights": "CC BY-NC 4.0"},
    "no", why="code MIT, but the weights are CC BY-NC 4.0 (non-commercial)")

TOOLS = (Z_IMAGE, BIREFNET, TRELLIS, MIA, SKINTOKENS, STABLE_AUDIO, BLENDER, QUATERNIUS, FFMPEG,
         ANIGEN, UNIMATE)


def needs(command: str, *, without: tuple[Tool, ...] = ()) -> set[str]:
    """The Machine fields one command uses."""
    return {field for tool in TOOLS if command in tool.commands and tool not in without
            for field in tool.needs}


def report(path: Path | None = None) -> str:
    """The tool list as plain ASCII text, also on a PC that is only partly set up."""
    lines: list[str] = []
    try:
        absent = set(missing_paths(read_machine(path)))
    except ConfigError as exc:
        absent = {field for tool in TOOLS for field in tool.needs}
        lines += [f"Cannot check what is installed: {exc}", ""]

    rows = [("TOOL", "WHAT IT DOES", "USED BY", "STATUS", "COMMERCIAL")]
    for tool in TOOLS:
        if not tool.commands:
            status = "experiment"
        else:
            status = "missing" if absent.intersection(tool.needs) else "ready"
        rows.append((tool.name, tool.does, ", ".join(tool.commands) or "-", status,
                     tool.commercial))
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    lines += ["  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
              for row in rows]

    lines += ["", "Commercial use that is not a plain yes:"]
    lines += [f"  {tool.name}: {tool.why}" for tool in TOOLS if tool.commercial != "yes"]
    return "\n".join(lines).encode("ascii", "replace").decode("ascii")
