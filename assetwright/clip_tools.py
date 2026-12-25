"""What a creature's own animation file is written with: keyed tracks, footsteps, squash, settling.

No animation lives here. Each creature's are in `clips.py` in its asset folder, for example:

    import numpy as np
    from assetwright.clip_tools import Pose, hold_head, step, wave

    def walk(hound):  # one Pose per frame, 30 a second
        poses = []
        for frame in range(32):
            pose = Pose(offset=np.array([0, 0, -0.03 + 0.01 * wave(frame / 16)]))
            hold_head(hound, pose, neck=15, head=-10)
            pose.legs = [step(leg.home, frame / 32 - 0.5 * (leg.side > 0), duty=0.6, stride=0.3,
                              lift=0.1, toe=40) for leg in hound.legs]
            poses.append(pose)
        return poses

    CLIPS = {"walk": (walk, True)}  # name: (function, whether it loops)

Units and axes are those of `creature_motion.py`.
"""

from __future__ import annotations

import runpy
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from assetwright.creature_motion import Creature, LegGoal, Pose, trail, turn

FPS = 30


def _back(t: float) -> float:
    return 1 + 2.9 * (t - 1) ** 3 + 1.9 * (t - 1) ** 2


#: How a track arrives at a key.
EASES: dict[str, Callable[[float], float]] = {
    "line": lambda t: t,
    "soft": lambda t: t * t * (3 - 2 * t),
    "in": lambda t: t ** 3,  # creeps, then rushes
    "out": lambda t: 1 - (1 - t) ** 3,  # rushes, then eases
    "back": _back,  # overshoots, then returns
    "spring": lambda t: 1 - np.exp(-5.5 * t) * np.cos(15 * t) * (1 - t),
}


class Track:
    """Values keyed by frame: Track((0, 0), (12, 0.2), (15, 1, "out"))."""

    def __init__(self, *keys: tuple) -> None:
        self.keys = [(key[0], np.asarray(key[1], dtype=float), key[2] if len(key) > 2 else "soft")
                     for key in keys]

    def __call__(self, frame: float):
        if frame <= self.keys[0][0]:
            return self.keys[0][1]
        for (start, a, _), (end, b, ease) in zip(self.keys, self.keys[1:], strict=False):
            if frame <= end:
                return a + (b - a) * EASES[ease]((frame - start) / (end - start))
        return self.keys[-1][1]


@dataclass
class Clip:
    name: str
    poses: list[Pose]
    loop: bool


def wave(t: float, phase: float = 0.0) -> float:
    return float(np.sin(2 * np.pi * (t - phase)))


def shiver(frame: int, seed: int = 0) -> float:
    """A fast, uneven tremble between about -1 and 1."""
    return float(np.sin(frame * 2.6 + seed) * 0.6 + np.sin(frame * 4.3 + 2 * seed) * 0.4)


def squash(length: float) -> np.ndarray:
    """Longer front to back and slimmer, or shorter and fatter."""
    return np.array([length ** -0.5, length, length ** -0.5])


def flatten(height: float) -> np.ndarray:
    return np.array([height ** -0.5, height ** -0.5, height])


def step(home: np.ndarray, t: float, *, duty: float, stride: float, lift: float,
         toe: float) -> LegGoal:
    """One foot of a gait. On the ground it slides back at a steady speed, so a game can move the
    creature at a matching speed. In the air it peels off, whips forward and reaches before landing."""
    t %= 1
    if t < duty:
        t /= duty
        push = max(0, t - 0.6) / 0.4  # the heel comes up and the toes push off
        return LegGoal(home + (0, stride * (t - 0.5), 0.05 * push * toe / 60), pitch=toe * push)
    t = (t - duty) / (1 - duty)
    travel = Track((0, 0), (0.18, -0.06), (0.72, 1.08), (1, 1))(t)
    height = Track((0, 0.05 * toe / 60 / lift), (0.35, 1, "out"), (0.7, 0.75), (1, 0, "in"))(t)
    pitch = Track((0, 1), (0.3, 1), (0.75, -0.25), (1, 0))(t)
    loose = Track((0, 1), (0.25, 0.25), (0.7, 0.3), (1, 1))(t)  # the foot hangs until it reaches
    return LegGoal(home + (0, stride * (0.5 - travel), lift * height), pitch=toe * pitch,
                   flat=float(loose))


def hop(start, end, begin: float, finish: float, height: float,
        ease: str = "soft") -> Callable[[float], np.ndarray]:
    """A foot picked up at `begin` and set down at `finish`."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)

    def at(frame: float) -> np.ndarray:
        t = float(np.clip((frame - begin) / (finish - begin), 0, 1))
        return start + (end - start) * EASES[ease](t) + (0, 0, height * np.sin(np.pi * t))
    return at


def rest_on_floor(creature: Creature, pose: Pose) -> None:
    """Lift the whole pose until nothing sinks into the ground."""
    sunk = -float(creature.skin(creature.solve(pose))[:, 2].min())
    if sunk > 0:
        pose.offset = pose.offset + (0, 0, sunk)
        for goal in pose.legs:
            goal.ankle = goal.ankle + (0, 0, sunk)


def bend(pose: Pose, joints: list[int], **angles: float) -> None:
    """Share a bend along a run of joints."""
    for joint in joints:
        share = turn(**{name: angle / len(joints) for name, angle in angles.items()})
        pose.turns[joint] = pose.turns.get(joint, np.eye(3)) @ share


def hold_head(creature: Creature, pose: Pose, *, neck: float = 0, head: float = 0, yaw: float = 0,
              roll: float = 0) -> None:
    """Bend the neck and turn the head."""
    bend(pose, creature.head[:-1], pitch=neck, yaw=0.6 * yaw)
    bend(pose, creature.head[-1:], pitch=head, yaw=0.4 * yaw, roll=roll)


def set_ears(creature: Creature, pose: Pose, *, back: float = 0, left: float = 0,
             right: float = 0) -> None:
    """`back` pins both ears; `left` and `right` swing one ear forward (or back, if negative)."""
    for ear, own in zip(creature.ears, (left, right), strict=False):
        side = 1 if creature.heads[ear[0]][0] > 0 else -1
        bend(pose, ear, pitch=own - back, roll=side * 0.45 * back)


def follow_through(creature: Creature, poses: list[Pose], *, loop: bool) -> None:
    """Make the tail or abdomen, and the ears, trail behind the body and settle after it."""
    if creature.rear:
        heavy = len(creature.rear) == 1
        trail(creature, creature.rear, poses, loop=loop, stiffness=0.55 if heavy else 0.40,
              damping=0.42 if heavy else 0.34, swing=25 if heavy else 50)
    for ear in creature.ears:
        trail(creature, ear, poses, loop=loop, stiffness=0.9, damping=0.5, swing=30)


def load_clips(path: Path, creature: Creature) -> list[Clip]:
    """Run an animation file on this creature."""
    found = runpy.run_path(str(path)).get("CLIPS")
    if not found:
        raise ValueError(f"{path} defines no CLIPS")
    clips = []
    for name, (author, loop) in found.items():
        # copies, because an author may hold one Pose for several frames
        poses = [replace(pose, turns=dict(pose.turns)) for pose in author(creature)]
        follow_through(creature, poses, loop=loop)
        clips.append(Clip(name, poses, loop))
    return clips
