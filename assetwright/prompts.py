"""Turn a short description into a reference image prompt.

Two separate concerns: what the next stage needs from the picture (kind), and how it should look
(style, optional).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

STYLES = Path(__file__).parent / "styles"

#: What the next step needs from the picture: mesh generation, rigging, or a material.
KIND_FRAMING = {
    "prop": (
        "{subject}. Single object, three-quarter view, whole object in frame, plain light grey "
        "studio background, even diffuse light, no cast shadows"
    ),
    "character": (
        "{subject}. Full-body character reference, front view, facing the camera, standing upright "
        "in a symmetrical A-pose, arms straight and held away from the body at 45 degrees, empty "
        "open hands, legs slightly apart, head to feet in frame, plain light grey studio "
        "background, even diffuse light, no cast shadows"
    ),
    "creature": (
        "{subject}. Full-body creature reference, three-quarter view, standing still in a neutral "
        "pose, every limb fully visible and clearly separated from the others and from the body, "
        "whole creature in frame, plain light grey studio background, even diffuse light, no cast "
        "shadows"
    ),
    "surface": (
        "{subject}. Flat game texture seen exactly straight on, filling the whole frame edge to "
        "edge, even detail everywhere with no centre of interest, soft even light, no perspective, "
        "no border, no other objects, no text"
    ),
    "effect": (
        "{subject}. Isolated on a pure black background that fills the rest of the frame, whole "
        "effect in frame, no other objects, no text"
    ),
}

#: Used as they are, as materials or see-through cards.
PICTURES_ONLY = ("surface", "effect")


def available_styles() -> list[str]:
    return sorted(path.stem for path in STYLES.glob("*.toml"))


def compose_prompt(subject: str, *, kind: str, style: str | None = None) -> str:
    prompt = KIND_FRAMING[kind].format(subject=subject.strip().rstrip("."))
    if style is None:
        return prompt + "."
    path = STYLES / f"{style}.toml"
    if style not in available_styles():
        raise ValueError(f"unknown style {style!r}; available: {', '.join(available_styles())}")
    return f"{prompt}. {tomllib.loads(path.read_text(encoding='utf-8'))['prompt']}."
