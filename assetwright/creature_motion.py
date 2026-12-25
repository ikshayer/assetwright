"""Work out what a predicted creature skeleton is made of, and pose it.

Plain numpy, no Blender. Axes: the creature faces -Y, +X is its left, Z is up. Lengths are in
creature heights. Angles are degrees: +pitch puts the nose down, +yaw turns it to its left.
Animations are written with `clip_tools.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np

UP = np.array([0.0, 0.0, 1.0])
ANKLE_LIMIT = 50  # degrees; the skin pinches flat beyond this
HANG = 42  # how far a loose paw drops back in line with its leg


def rotation(axis, degrees: float) -> np.ndarray:
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    a = np.radians(degrees)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * skew + (1 - np.cos(a)) * skew @ skew


def turn(pitch: float = 0, yaw: float = 0, roll: float = 0) -> np.ndarray:
    return rotation((0, 0, 1), yaw) @ rotation((1, 0, 0), pitch) @ rotation((0, 1, 0), roll)


def between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation taking direction a to direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis, cosine = np.cross(a, b), float(np.clip(a @ b, -1, 1))
    if np.linalg.norm(axis) < 1e-9:
        if cosine > 0:
            return np.eye(3)
        axis = np.cross(a, UP if abs(a[2]) < 0.9 else (1, 0, 0))
    return rotation(axis, np.degrees(np.arccos(cosine)))


def pure_rotation(matrix: np.ndarray) -> np.ndarray:
    u, _, v = np.linalg.svd(matrix)
    return u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v


def partial(matrix: np.ndarray, share: float) -> np.ndarray:
    """A fraction of a rotation."""
    axis = np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0],
                     matrix[1, 0] - matrix[0, 1]])
    if share <= 0 or np.linalg.norm(axis) < 1e-9:
        return np.eye(3)
    angle = np.degrees(np.arccos(np.clip((np.trace(matrix) - 1) / 2, -1, 1)))
    return rotation(axis, angle * share)


def limited(matrix: np.ndarray, most: float) -> np.ndarray:
    """The same rotation, turned no further than `most` degrees."""
    angle = np.degrees(np.arccos(np.clip((np.trace(matrix) - 1) / 2, -1, 1)))
    return matrix if angle <= most else partial(matrix, most / angle)


def stretch_along(axis: np.ndarray, amount: float) -> np.ndarray:
    """Longer along the axis and thinner across it, keeping the volume."""
    along = np.outer(axis, axis)
    return amount * along + (np.eye(3) - along) / np.sqrt(amount)


@dataclass
class Leg:
    """A limb that reaches the ground. `joints` runs from the hip to the ankle, `foot` follows."""
    shoulder_blade: int | None
    joints: list[int]
    foot: list[int]
    home: np.ndarray  # ankle at rest
    side: int  # +1 left, -1 right
    axis: np.ndarray  # the hinge every joint in this leg folds about
    bends: np.ndarray  # signed rest bend of each joint between hip and ankle
    upright: bool  # stands under the body like a dog's, not out to the side like a spider's
    folds: np.ndarray  # how far each of them turns per unit of folding
    row: int = 0  # 0 is the front pair


@dataclass
class LegGoal:
    ankle: np.ndarray
    pitch: float = 0.0  # of the foot; + points the toes down
    flat: float = 1.0  # 1 keeps the foot level with the ground, 0 lets it follow the leg
    smear: float = 1.0


@dataclass
class Pose:
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    body: np.ndarray = field(default_factory=lambda: np.eye(3))
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    turns: dict[int, np.ndarray] = field(default_factory=dict)
    smears: dict[int, float] = field(default_factory=dict)
    legs: list[LegGoal] = field(default_factory=list)


@dataclass
class Solved:
    """Per joint: local rotation and stretch along the bone, then the resulting world transform."""
    local: np.ndarray
    stretch: np.ndarray
    world: np.ndarray
    heads: np.ndarray
    missed: float = 0.0  # worst distance between a leg's goal and where it could reach


class Creature:
    def __init__(self, heads: np.ndarray, tails: np.ndarray, parents: np.ndarray,
                 vertices: np.ndarray, weights: np.ndarray) -> None:
        self.heads, self.tails, self.parents = heads, tails, [int(p) for p in parents]
        self.vertices, self.weights = vertices, weights
        count = len(self.parents)
        self.children = [[c for c in range(count) if self.parents[c] == i] for i in range(count)]
        self.root = self.parents.index(-1)
        self.order = [self.root]
        for joint in self.order:
            self.order.extend(self.children[joint])
        axes = tails - heads
        self.axes = axes / np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-9)

        front, rear = [], []
        chains = [self._chain(i) for i in range(count) if not self.children[i]]
        grounded = []
        for chain in chains:
            owned = vertices[weights[:, chain].sum(axis=1) > 0.5]
            if len(chain) >= 3 and len(owned) and owned[:, 2].min() < 0.12:
                grounded.append(chain)
        # A hanging tail can reach the ground too, but unlike a leg it runs along the middle.
        aside = [np.abs(heads[chain][:, 0]).mean() for chain in grounded]
        self.legs = [self._leg(chain) for chain, x in zip(grounded, aside, strict=True)
                     if x > 0.4 * np.median(aside)]
        if len(self.legs) < 4:
            raise ValueError(f"found {len(self.legs)} legs; clips need a creature with at least 4")
        middle = np.mean([leg.home[1] for leg in self.legs])
        in_legs = {j for leg in self.legs for j in (leg.shoulder_blade, *leg.joints, *leg.foot)}
        for chain in chains:
            if chain[0] in in_legs or weights[:, chain].sum() < 30:
                continue
            (front if tails[chain[-1]][1] < middle else rear).append(chain)
        #: one forward limb is a neck and head, which may end in a jaw and ears; a pair is feelers
        self.head = front[0] if len(front) == 1 else self._shared_neck(front)
        self.feelers = [] if self.head else front
        self.rear = max(rear, key=lambda c: weights[:, c].sum(), default=[])  # tail or abdomen
        self.spine = self._path_to(self.head[0])[1:-1] if self.head else []
        #: the back half of the trunk, from the root to the hips
        self.loin = [j for j in self._path_to(self.rear[0])[1:-1] if j not in self.spine] \
            if self.rear else []
        #: pairs of limbs standing up from the head, away from the middle; left first
        self.ears = sorted((c for c in front if self.head and self.parents[c[0]] == self.head[-1]
                            and heads[c[0]][2] > heads[self.head[-1]][2]
                            and abs(heads[c[0]][0]) > 0.02), key=lambda c: -heads[c[0]][0])
        for side in (1, -1):
            row = sorted((leg for leg in self.legs if leg.side == side), key=lambda leg: leg.home[1])
            for i, leg in enumerate(row):
                leg.row = i
        self.legs.sort(key=lambda leg: (leg.row, -leg.side))
        self.pivot = np.mean([heads[leg.joints[0]] for leg in self.legs], axis=0) * (0, 1, 1)
        trunk = [j for j in range(count) if j not in in_legs]
        self.trunk_skin = weights[:, trunk].sum(axis=1) > 0.6

    def _chain(self, leaf: int) -> list[int]:
        chain = [leaf]
        while (parent := self.parents[chain[-1]]) != -1 and len(self.children[parent]) == 1 \
                and self.parents[parent] != -1:
            chain.append(parent)
        return chain[::-1]

    def _shared_neck(self, chains: list[list[int]]) -> list[int]:
        """The joints that every one of these limbs hangs from, beyond the last one with a leg."""
        if not chains:
            return []
        carries_legs = {j for leg in self.legs for j in self._path_to(leg.joints[0])}
        paths = [self._path_to(chain[-1]) for chain in chains]
        return [j for j in paths[0] if j not in carries_legs and all(j in path for path in paths)]

    def _path_to(self, joint: int) -> list[int]:
        path = [joint]
        while self.parents[path[-1]] != -1:
            path.append(self.parents[path[-1]])
        return path[::-1]

    def _leg(self, chain: list[int]) -> Leg:
        points = [*self.heads[chain], self.tails[chain[-1]]]
        lengths = [float(np.linalg.norm(b - a)) for a, b in pairwise(points)]
        # The short bones at the end are the foot.
        foot = 1
        while foot < len(chain) - 2 and sum(lengths[-foot - 1:]) < 0.26 * sum(lengths):
            foot += 1
        joints, toes = chain[:len(chain) - foot + 1], chain[len(chain) - foot:]
        reach = self.heads[joints[-1]] - self.heads[joints[0]]
        upright = np.linalg.norm(reach[:2]) < 0.5 * abs(reach[2])
        blade = joints.pop(0) if upright and len(joints) >= 5 else None
        axis = np.array([1.0, 0, 0]) if upright else np.cross(UP, [reach[0], reach[1], 0])
        axis = axis / np.linalg.norm(axis)

        bends = []
        for a, b, c in zip(joints, joints[1:], joints[2:], strict=False):
            u, v = self.heads[b] - self.heads[a], self.heads[c] - self.heads[b]
            u, v = u - axis * (u @ axis), v - axis * (v @ axis)
            bends.append(np.degrees(np.arctan2(np.cross(u, v) @ axis, u @ v)))
        bends = np.array(bends)
        # A nearly straight joint does not say which way it folds: animal legs fold in a zigzag.
        folds = np.sign(bends) * np.maximum(np.abs(bends), 25)
        for i in np.nonzero(np.abs(bends) < 8)[0]:
            near = i - 1 if i > 0 else i + 1
            folds[i] = -0.7 * folds[near] if 0 <= near < len(folds) else 25
        return Leg(shoulder_blade=blade, joints=joints, foot=toes, axis=axis, bends=bends, folds=folds,
                   upright=bool(upright),
                   home=self.heads[joints[-1]].copy(), side=1 if self.heads[joints[-1]][0] > 0 else -1)

    # --- posing -------------------------------------------------------------------------------

    def _folded(self, leg: Leg, amount: float) -> tuple[np.ndarray, list[np.ndarray]]:
        """Hip to ankle, and each inner joint's rotation. -1 is straight, 0 rest, more is folded."""
        angles = amount * leg.bends if amount < 0 else np.clip(
            leg.bends + amount * leg.folds, -150, 150) - leg.bends
        turns = [rotation(leg.axis, angle) for angle in angles]
        reach = self.heads[leg.joints[1]] - self.heads[leg.joints[0]]
        carried = np.eye(3)
        for a, b, local in zip(leg.joints[1:], leg.joints[2:], turns, strict=False):
            carried = carried @ local
            reach = reach + carried @ (self.heads[b] - self.heads[a])
        return reach, turns

    def _fold_to(self, leg: Leg, distance: float) -> float:
        low, high = -0.93, 4.0
        if np.linalg.norm(self._folded(leg, low)[0]) <= distance:
            return low
        # First crossing from the straight end, then halve the interval.
        previous = low
        for amount in np.linspace(low, high, 30)[1:]:
            if np.linalg.norm(self._folded(leg, amount)[0]) <= distance:
                low, high = previous, amount
                break
            previous = amount
        else:
            return high
        for _ in range(14):
            middle = (low + high) / 2
            if np.linalg.norm(self._folded(leg, middle)[0]) > distance:
                low = middle
            else:
                high = middle
        return (low + high) / 2

    def solve(self, pose: Pose) -> Solved:
        count = len(self.parents)
        local, stretch = np.tile(np.eye(3), (count, 1, 1)), np.ones(count)
        world, heads = np.empty((count, 3, 3)), np.empty((count, 3))
        body = pose.body @ np.diag(pose.scale)
        starts = {(leg.shoulder_blade if leg.shoulder_blade is not None else leg.joints[0]): i
                  for i, leg in enumerate(self.legs)}
        for joint, matrix in pose.turns.items():
            local[joint] = matrix
        for joint, amount in pose.smears.items():
            stretch[joint] = amount
        missed = 0.0
        for joint in self.order:
            parent = self.parents[joint]
            if parent == -1:
                above = body
                heads[joint] = self.pivot + pose.offset + body @ (self.heads[joint] - self.pivot)
            else:
                above = world[parent]
                heads[joint] = heads[parent] + above @ (self.heads[joint] - self.heads[parent])
            if joint in starts and pose.legs:
                self._pose_leg(self.legs[starts[joint]], pose.legs[starts[joint]], above,
                               heads[joint], local, stretch)
            world[joint] = above @ local[joint] @ stretch_along(self.axes[joint], stretch[joint])
        for leg, goal in zip(self.legs, pose.legs, strict=False):
            if goal.smear == 1:
                missed = max(missed, float(np.linalg.norm(heads[leg.joints[-1]] - goal.ankle)))
        return Solved(local, stretch, world, heads, missed)

    def _pose_leg(self, leg: Leg, goal: LegGoal, above: np.ndarray, start: np.ndarray,
                  local: np.ndarray, stretch: np.ndarray) -> None:
        first = leg.shoulder_blade if leg.shoulder_blade is not None else leg.joints[0]
        # Work in the rest pose of whatever the leg hangs from.
        target = self.heads[first] + np.linalg.solve(above, goal.ankle - start)
        hip = self.heads[leg.joints[0]]
        carried = above
        if leg.shoulder_blade is not None:
            blade = partial(between(leg.home - hip, target - hip), 0.3)
            local[first] = blade
            target = self.heads[first] + blade.T @ (target - self.heads[first])
            carried = carried @ blade
        aim = target - hip
        amount = self._fold_to(leg, float(np.linalg.norm(aim)))
        reach, turns = self._folded(leg, amount)
        local[leg.joints[0]] = between(reach, aim)
        for joint, matrix in zip(leg.joints[1:], turns, strict=False):
            local[joint] = matrix
        for joint in leg.joints[:-1]:
            carried = carried @ local[joint]
        level = pure_rotation(np.linalg.solve(carried, rotation((1, 0, 0), goal.pitch)))
        hang = rotation(leg.axis, HANG * (1 - goal.flat)) if leg.upright else np.eye(3)
        local[leg.foot[0]] = limited(hang @ partial(level, goal.flat), ANKLE_LIMIT)
        if goal.smear != 1:
            along = (leg.home - hip) / np.linalg.norm(leg.home - hip)
            best = max(leg.joints[:-1], key=lambda j: abs(self.axes[j] @ along))
            stretch[best] = goal.smear

    def ground_legs(self) -> list[LegGoal]:
        return [LegGoal(leg.home.copy()) for leg in self.legs]

    def skin(self, solved: Solved) -> np.ndarray:
        moved = np.zeros_like(self.vertices)
        for joint in range(len(self.parents)):
            weight = self.weights[:, joint]
            used = weight > 1e-4
            moved[used] += weight[used, None] * (
                (self.vertices[used] - self.heads[joint]) @ solved.world[joint].T + solved.heads[joint])
        return moved


def trail(creature: Creature, chain: list[int], poses: list[Pose], *, loop: bool,
          stiffness: float, damping: float, swing: float) -> None:
    """Let a chain drag behind the body, swing past and settle, by simulating its joints as weights
    on springs that pull towards the posed position. No bone swings more than `swing` degrees away
    from its posed direction, which keeps a tail out of the body. Changes `poses` in place."""
    rest = [*creature.heads[chain], creature.tails[chain[-1]]]
    parent = creature.parents[chain[0]]
    frames = list(range(len(poses))) * (4 if loop else 1)
    aimed = []
    for pose in poses:
        solved = creature.solve(pose)
        points = [*solved.heads[chain], solved.heads[chain[-1]] + solved.world[chain[-1]] @ (
            rest[-1] - rest[-2])]
        above = solved.world[parent] if parent != -1 else pose.body @ np.diag(pose.scale)
        aimed.append((np.array(points), above))
    position, speed = aimed[0][0].copy(), np.zeros_like(aimed[0][0])
    steps, results = 8, {}
    last = aimed[frames[0]][0]
    for frame in frames:
        goal = aimed[frame][0]
        for step in range(1, steps + 1):
            wanted = last + (goal - last) * step / steps
            position[0] = wanted[0]
            for i in range(1, len(position)):
                loose = stiffness / (1 + 0.45 * (i - 1))
                speed[i] += (loose * (wanted[i] - position[i]) - damping * speed[i]) / steps
                position[i] += speed[i] / steps
                # Keep each bone its own length.
                link, posed = position[i] - position[i - 1], wanted[i] - wanted[i - 1]
                length = np.linalg.norm(posed)
                link = limited(between(posed, link), swing) @ posed
                position[i] = position[i - 1] + link * length / max(np.linalg.norm(link), 1e-9)
        last = goal
        results[frame] = position.copy()
    for frame, pose in enumerate(poses):
        above = pure_rotation(aimed[frame][1])
        for i, joint in enumerate(chain):
            now = above.T @ (results[frame][i + 1] - results[frame][i])
            pose.turns[joint] = between(rest[i + 1] - rest[i], now)
            above = above @ pose.turns[joint]


def bone_tails(heads: np.ndarray, parents: np.ndarray, vertices: np.ndarray,
               weights: np.ndarray) -> np.ndarray:
    """Where each bone ends: at its heaviest child, or for a tip, at the far end of its skin."""
    tails = np.empty_like(heads)
    for joint in range(len(parents)):
        children = np.nonzero(parents == joint)[0]
        if len(children):
            tails[joint] = heads[max(children, key=lambda c: weights[:, c].sum())]
            continue
        along = heads[joint] - heads[parents[joint]]
        along = along / max(np.linalg.norm(along), 1e-6)
        owned = vertices[weights[:, joint] > 0.5]
        reach = np.percentile((owned - heads[joint]) @ along, 95) if len(owned) else 0
        tails[joint] = heads[joint] + along * max(reach, 0.03)
    short = np.linalg.norm(tails - heads, axis=1) < 0.005
    tails[short] = heads[short] + (0, 0, 0.02)
    return tails


def distance_to_bones(points: np.ndarray, heads: np.ndarray, tails: np.ndarray) -> np.ndarray:
    along = tails - heads
    offset = points[:, None] - heads[None]
    share = np.clip((offset * along).sum(-1) / np.maximum((along ** 2).sum(-1), 1e-12), 0, 1)
    return np.linalg.norm(offset - share[..., None] * along, axis=-1)


def without_strays(vertices: np.ndarray, weights: np.ndarray, heads: np.ndarray,
                   tails: np.ndarray) -> tuple[np.ndarray, float]:
    """Drop weights to bones nowhere near the skin; returns the weights and the share of skin fixed.

    SkinTokens can confuse limbs that look alike: it tied part of a hind paw to a front paw's bone.
    """
    distance = distance_to_bones(vertices, heads, tails)
    nearest = distance.min(axis=1)
    stray = (weights > 0.01) & (distance > np.maximum(0.3, 3 * nearest)[:, None])
    kept = np.where(stray, 0, weights)
    empty = kept.sum(axis=1) < 0.05
    kept[empty] = 0
    kept[empty, distance[empty].argmin(axis=1)] = 1
    return kept / kept.sum(axis=1, keepdims=True), float(stray.any(axis=1).mean())


@dataclass
class Placement:
    """Turns glTF-axis points of the generated mesh into the clips' space: facing -Y, one unit tall,
    standing on the ground at the origin."""
    turned: np.ndarray
    origin: np.ndarray
    size: float

    @classmethod
    def of(cls, vertices: np.ndarray, heading: float) -> Placement:
        """`heading` is where the mesh faces now, in degrees: 0 is -Y, 90 is +X."""
        to_blender = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
        turned = rotation(UP, -heading) @ to_blender
        v = vertices @ turned.T
        origin = np.array([np.mean([v[:, 0].min(), v[:, 0].max()]),
                           np.mean([v[:, 1].min(), v[:, 1].max()]), v[:, 2].min()])
        return cls(turned, origin, 1 / float(np.ptp(v[:, 2])))

    def __call__(self, points: np.ndarray) -> np.ndarray:
        return (points @ self.turned.T - self.origin) * self.size


def load_creature(rig: Path, heading: float) -> tuple[Creature, Placement, float]:
    """Read an --any-shape rig written by predict_rig_skintokens.py. Also returns the share of its
    skin that was tied to a far-away bone and has been fixed."""
    data = np.load(rig)
    place = Placement.of(data["vertices"], heading)
    vertices, heads, parents = place(data["vertices"]), place(data["heads"]), data["parents"]
    tails = bone_tails(heads, parents, vertices, data["weights"])
    weights, strays = without_strays(vertices, data["weights"], heads, tails)
    return Creature(heads, tails, parents, vertices, weights), place, strays
