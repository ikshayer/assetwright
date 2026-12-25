"""A two-legged winged creature: arms ending in fingers, feet ending in toes, and a jaw."""

import numpy as np
import pytest
from test_creature import tube

from assetwright.clip_tools import Pose, turn
from assetwright.creature_motion import Creature, WingGoal, bone_tails


def wyvern(*, wings: bool = True, snout: bool = True) -> Creature:
    heads, parents = [(0, 0, 0.4)], [-1]

    def chain(points, parent):
        for point in points:
            heads.append(point)
            parents.append(parent)
            parent = len(heads) - 1
        return parent

    chest = chain([(0, -0.1, 0.5)], 0)
    skull = chain([(0, -0.2, 0.65), (0, -0.25, 0.75), (0, -0.25, 0.85)], chest)
    if snout:
        chain([(0, -0.3, 0.88), (0, -0.4, 0.9)], skull)
    jaw = chain([(0, -0.3, 0.83), (0, -0.38, 0.8)], skull) - 1
    chain([(0, 0.02, 0.56), (0, 0.05, 0.56)], chest)  # a stub on the back, not a second neck
    chain([(0, 0.15, 0.35), (0, 0.4, 0.3), (0, 0.6, 0.3)], 0)
    for side in (1, -1):
        ankle = chain([(0.1 * side, 0, 0.38), (0.12 * side, -0.08, 0.22), (0.12 * side, 0.03, 0.08)], 0)
        for x in (0.09, 0.12, 0.15):
            chain([(x * side, -0.02, 0.02), (x * side, -0.07, 0.01)], ankle)
        if wings:
            wrist = chain([(0.08 * side, -0.1, 0.52), (0.2 * side, 0, 0.55), (0.22 * side, -0.1, 0.8)],
                          chest)
            for y in (0.2, -0.15, 0.03):  # not in order
                chain([(0.4 * side, y, 0.65), (0.6 * side, 1.4 * y, 0.4)], wrist)
    heads, parents = np.array(heads, dtype=float), np.array(parents)
    ends = [heads[np.nonzero(parents == i)[0][0]] if (parents == i).any()
            else heads[i] + 0.6 * (heads[i] - heads[parents[i]]) for i in range(len(heads))]
    skin = [tube(a, b, radius=0.01) for a, b in zip(heads, ends, strict=True)]
    vertices = np.concatenate(skin)
    vertices[:, 2] = np.maximum(vertices[:, 2], 0)
    weights = np.repeat(np.eye(len(heads)), [len(s) for s in skin], axis=0)
    made = Creature(heads, bone_tails(heads, parents, vertices, weights), parents, vertices, weights)
    made.expected_jaw = jaw
    return made


@pytest.fixture(scope="module")
def dragon():
    return wyvern()


def test_finds_wings_jaw_and_toes(dragon):
    assert [leg.side for leg in dragon.legs] == [1, -1]
    assert all(len(leg.toes) == 3 for leg in dragon.legs)
    assert [wing.side for wing in dragon.wings] == [1, -1]
    for wing in dragon.wings:
        assert len(wing.arm) == 3
        reach = [dragon.tails[finger[-1]][1] for finger in wing.fingers]
        assert len(reach) == 3 and reach == sorted(reach)  # the leading edge first
    assert dragon.heads[dragon.head[-1]] == pytest.approx((0, -0.25, 0.85))
    assert dragon.jaw == dragon.expected_jaw
    assert len(dragon.rear) == 3  # the tail, not a wing finger


def test_a_muzzle_that_is_one_piece_is_not_a_jaw():
    assert wyvern(snout=False).jaw is None


def test_two_legs_without_wings_are_refused():
    with pytest.raises(ValueError, match="2 legs and 0 wings"):
        wyvern(wings=False)


def goals(dragon, **aims):
    """The same wing pose on both sides."""
    made = []
    for wing in dragon.wings:
        flip = np.array([wing.side, 1, 1])
        made.append(WingGoal(
            fingers=[np.array(f) * flip for f in ((1, 0, 0), (0.8, 0.6, 0), (0.3, 1, 0))],
            under=np.array([0, 0, -1.0]), **{name: np.array(aim) * flip for name, aim in aims.items()}))
    return made


@pytest.mark.parametrize("aims", [{"upper": (1, 0.2, 0.1), "fore": (1, -0.3, 0.1)},
                                  {"wrist": (0.25, -0.3, 0.45), "elbow": (1, 0, 1)}])
def test_wings_go_where_they_are_aimed_and_mirror_each_other(dragon, aims):
    pose = Pose(body=turn(pitch=30), wings=goals(dragon, **aims))
    solved = dragon.solve(pose)
    assert solved.missed < 1e-6
    for wing, goal in zip(dragon.wings, pose.wings, strict=True):
        shoulder, elbow, wrist = solved.heads[wing.arm]
        if goal.wrist is None:
            for bone, aim in ((elbow - shoulder, goal.upper), (wrist - elbow, goal.fore)):
                assert bone / np.linalg.norm(bone) == pytest.approx(aim / np.linalg.norm(aim))
        for finger, aim in zip(wing.fingers, goal.fingers, strict=True):
            bone = solved.heads[finger[1]] - solved.heads[finger[0]]
            assert bone / np.linalg.norm(bone) == pytest.approx(aim / np.linalg.norm(aim))
        for joint in (*wing.arm, *wing.fingers[0]):
            assert np.linalg.det(solved.world[joint]) == pytest.approx(1)  # turned, never mirrored
    left, right = (solved.heads[[*wing.arm, *(j for finger in wing.fingers for j in finger)]]
                   for wing in dragon.wings)
    assert left == pytest.approx(right * (-1, 1, 1), abs=1e-3)  # the made-up skin is a little uneven


def test_an_unreachable_wrist_is_reported(dragon):
    pose = Pose(wings=goals(dragon, wrist=(2, 0, 0), elbow=(0, 0, 1)))
    assert dragon.solve(pose).missed > 1


def test_the_claw_past_a_wrist_does_not_stay_with_the_forearm():
    dragon = wyvern()
    _, elbow, wrist = dragon.wings[0].arm
    vertices = np.concatenate([dragon.vertices, dragon.heads[wrist] + [(0, 0, 0.05)]])
    weights = np.concatenate([dragon.weights, np.eye(len(dragon.parents))[[elbow]]])
    again = Creature(dragon.heads, dragon.tails, np.array(dragon.parents), vertices, weights)
    assert again.weights[-1, wrist] == 1 and again.weights[-1, elbow] == 0
