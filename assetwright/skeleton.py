"""The humanoid skeleton every rigged character gets.

Names follow the common side-suffix style, which engines and retargeting tools can map, and
belong to no vendor. Order matters: `MIA_NAMES` lines up with the rigging model's output.
No imports beyond the standard library, so Blender and the workers can load it too.
"""

from __future__ import annotations

FPS = 30  # of every clip and film
_FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def _arm(side: str) -> list[tuple[str, str]]:
    chain = [(f"shoulder.{side}", "spine.003"), (f"upper_arm.{side}", f"shoulder.{side}"),
             (f"forearm.{side}", f"upper_arm.{side}"), (f"hand.{side}", f"forearm.{side}")]
    for finger in _FINGERS:
        parent = f"hand.{side}"
        for joint in (1, 2, 3):
            name = f"{finger.lower()}.{joint:02d}.{side}"
            chain.append((name, parent))
            parent = name
    return chain


def _leg(side: str) -> list[tuple[str, str]]:
    return [(f"thigh.{side}", "hips"), (f"shin.{side}", f"thigh.{side}"),
            (f"foot.{side}", f"shin.{side}"), (f"toe.{side}", f"foot.{side}")]


#: (bone, parent) with parents always before children
BONES: tuple[tuple[str, str | None], ...] = (
    ("hips", None), ("spine.001", "hips"), ("spine.002", "spine.001"),
    ("spine.003", "spine.002"), ("neck", "spine.003"), ("head", "neck"),
    *_arm("L"), *_arm("R"), *_leg("L"), *_leg("R"),
)
NAMES: tuple[str, ...] = tuple(name for name, _ in BONES)
PARENT: dict[str, str | None] = dict(BONES)
INDEX: dict[str, int] = {name: i for i, name in enumerate(NAMES)}


def _mia_side(side: str) -> list[str]:
    return [f"{side}Shoulder", f"{side}Arm", f"{side}ForeArm", f"{side}Hand",
            *(f"{side}Hand{finger}{joint}" for finger in _FINGERS for joint in (1, 2, 3))]


#: Make-It-Animatable's name for each entry of `NAMES`, in the same order
MIA_NAMES: tuple[str, ...] = tuple(f"mixamorig:{name}" for name in (
    "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", *_mia_side("Left"), *_mia_side("Right"),
    "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
    "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
))


def is_finger(name: str) -> bool:
    return name.split(".")[0].capitalize() in _FINGERS


def exclusive_region(name: str) -> str | None:
    """Body region whose skin must not follow another region's bones.

    Hips, spine, shoulders and thighs return None: skin there blends across regions.
    """
    base = name.split(".")[0]
    side = name[-1]
    if base in ("neck", "head"):
        return "head"
    if base in ("shin", "foot", "toe"):
        return f"leg.{side}"
    if base in ("upper_arm", "forearm", "hand"):
        return f"arm.{side}"
    if is_finger(name):
        return f"arm.{side}.{base}"
    return None


def regions_conflict(a: str | None, b: str | None) -> bool:
    if a is None or b is None or a == b:
        return False
    # A finger may share skin with its own hand, but not with another finger.
    return not (a.startswith(b + ".") or b.startswith(a + "."))
