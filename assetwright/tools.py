"""Every tool the project uses: what it does, who uses it, whether it is here, and its licence."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from assetwright.config import ConfigError, missing_paths, read_machine

NVDIFFRAST = "NVIDIA Source Code License, research and evaluation use only"


@dataclass(frozen=True)
class Tool:
    name: str
    does: str
    commands: tuple[str, ...]
    licences: dict[str, str]  # part -> licence, as recorded in asset.json
    commercial: Literal["yes", "no", "check"]
    needs: tuple[str, ...] = ()  # Machine fields that must exist for it to count as installed
    why: str = ""  # why commercial use is not a plain yes
    program: str = ""  # an outside service's command-line program, found on PATH


Z_IMAGE = Tool(
    "Z-Image", "reference picture from words", ("image",),
    {"Z-Image (Tongyi-MAI)": "Apache-2.0"}, "yes",
    needs=("comfy_python", "comfy_main", "image_weights"))
GPT_IMAGE = Tool(
    "GPT-Image", "picture from words, by OpenAI", ("image",),
    {"GPT-Image, through Codex": "OpenAI terms of the account used"}, "check", program="codex",
    why="an outside service: your OpenAI account's terms apply, and the words are sent to it")
NANO_BANANA = Tool(
    "Nano Banana", "picture from words, by Google", ("image",),
    {"Nano Banana, through agy": "Google terms of the account used"}, "check", program="agy",
    why="an outside service: your Google account's terms apply, and the words are sent to it")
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
    "Blender", "binding, clips, export and pictures", ("mesh", "prop", "rig", "creature", "video"),
    {"Blender": "GPL (what you make with it is yours)"}, "yes", needs=("blender",))
STABLE_AUDIO = Tool(
    "Stable Audio 3 Medium", "sound effects and ambience", ("sound",),
    {"Stable Audio 3 Medium": "Stability AI Community License",
     "T5Gemma text encoder": "Gemma Terms of Use"},
    "check", needs=("comfy_python", "comfy_main", "sound_weights"),
    why="free below USD 1 million yearly revenue, after registering with Stability AI")
QUATERNIUS = Tool(
    "Universal Animation Library", "humanoid clips (Quaternius)", ("rig",),
    {"Universal Animation Library": "CC0"}, "yes", needs=("clips",))
FFMPEG = Tool(
    "ffmpeg", "writes films and sound files", ("video", "sound"),
    {"ffmpeg": "LGPL or GPL, depending on the build"}, "yes", needs=("ffmpeg",))

TOOLS = (Z_IMAGE, GPT_IMAGE, NANO_BANANA, BIREFNET, TRELLIS, MIA, SKINTOKENS, STABLE_AUDIO, BLENDER, QUATERNIUS, FFMPEG)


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
        gone = absent.intersection(tool.needs) or (tool.program and not shutil.which(tool.program))
        status = "missing" if gone else "ready"
        rows.append((tool.name, tool.does, ", ".join(tool.commands), status,
                     tool.commercial))
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    lines += ["  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
              for row in rows]

    lines += ["", "Commercial use that is not a plain yes:"]
    lines += [f"  {tool.name}: {tool.why}" for tool in TOOLS if tool.commercial != "yes"]
    return "\n".join(lines).encode("ascii", "replace").decode("ascii")
