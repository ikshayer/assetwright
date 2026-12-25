from itertools import pairwise

import numpy as np
import pytest

from assetwright.clip_tools import LegGoal, Pose, load_clips, set_ears
from assetwright.config import REPO
from assetwright.creature_motion import Creature, bone_tails, without_strays

CLIPS_PY = '''
import numpy as np
from assetwright.clip_tools import LegGoal, Pose, Track, bend, hold_head, hop, squash, step, wave


def walk(animal):
    poses = []
    for frame in range(24):
        pose = Pose(offset=np.array([0, 0, -0.04 + 0.01 * wave(frame / 12)]))
        hold_head(animal, pose, neck=20, head=-15)
        bend(pose, animal.rear, yaw=15 * wave(frame / 24))
        pose.legs = [step(leg.home, frame / 24 - 0.5 * ((leg.row + (leg.side > 0)) % 2), duty=0.6,
                          stride=0.2, lift=0.1, toe=40) for leg in animal.legs]
        poses.append(pose)
    return poses


def jump(animal):
    up = Track((0, 0), (8, -0.1), (12, 0.25, "out"), (18, -0.08, "in"), (24, 0, "back"), (40, 0))
    long = Track((0, 1), (8, 0.9), (11, 1.15, "out"), (18, 0.9), (24, 1), (40, 1))
    return [Pose(offset=np.array([0, 0, float(up(frame))]), scale=squash(float(long(frame))),
                 legs=[LegGoal(hop(leg.home, leg.home, 9, 17, 0.3)(frame)) for leg in animal.legs])
            for frame in range(41)]


CLIPS = {"walk": (walk, True), "jump": (jump, False)}
'''


def tube(start, end, radius=0.03, count=60):
    """Points around a bone, standing in for skin."""
    rng = np.random.default_rng(0)
    along = np.linspace(0, 1, count)[:, None]
    return start + along * (np.asarray(end) - start) + rng.normal(0, radius / 3, (count, 3))


def creature(legs_per_side: int, *, long_tail: bool = False, jaw_and_ears: bool = False) -> Creature:
    """A plain body with a head, a tail and legs, facing -Y."""
    heads, parents = [(0, 0, 0.6)], [-1]

    def chain(points, parent):
        for point in points:
            heads.append(point)
            parents.append(parent)
            parent = len(heads) - 1

    if legs_per_side == 2:
        chain([(0, -0.3, 0.7), (0, -0.45, 0.85), (0, -0.55, 0.95)], 0)
    else:
        for side in (1, -1):
            chain([(0.05 * side, -0.35, 0.6), (0.05 * side, -0.45, 0.5), (0.05 * side, -0.5, 0.4)], 0)
    if jaw_and_ears:
        skull = len(heads) - 1
        for tips in ([(0, -0.6, 0.9), (0, -0.7, 0.88)], [(0.06, -0.55, 1.05), (0.07, -0.55, 1.12)],
                     [(-0.06, -0.55, 1.05), (-0.07, -0.55, 1.12)]):
            chain(tips, skull)
    chain([(0, 0.35, 0.6), (0.01, 0.5, 0.3), (0.02, 0.6, 0.05)] if long_tail else
          [(0, 0.35, 0.6), (0, 0.5, 0.5), (0, 0.6, 0.45)], 0)
    for y in np.linspace(-0.25, 0.25, legs_per_side):
        for side in (1, -1):
            if legs_per_side == 2:
                chain([(0.1 * side, y, 0.55), (0.1 * side, y - 0.06, 0.32), (0.1 * side, y + 0.03, 0.1),
                       (0.1 * side, y - 0.02, 0.03)], 0)
            else:
                chain([(0.1 * side, y, 0.6), (0.4 * side, y, 0.9), (0.7 * side, y, 0.3),
                       (0.75 * side, y, 0.05)], 0)
    heads, parents = np.array(heads, dtype=float), np.array(parents)
    ends = np.array([heads[np.nonzero(parents == i)[0][0]] if (parents == i).any()
                     else heads[i] + (0, -0.05, -0.02) for i in range(len(heads))])
    skin = [tube(a, b) for a, b in zip(heads, ends, strict=True)]
    vertices = np.concatenate(skin)
    vertices[:, 2] = np.maximum(vertices[:, 2], 0)
    weights = np.repeat(np.eye(len(heads)), [len(s) for s in skin], axis=0)
    return Creature(heads, bone_tails(heads, parents, vertices, weights), parents, vertices, weights)


@pytest.fixture(scope="module", params=[2, 4], ids=["beast", "crawler"])
def animal(request):
    return creature(request.param)


@pytest.fixture(scope="module")
def clips(animal, tmp_path_factory):
    path = tmp_path_factory.mktemp("creature") / "clips.py"
    path.write_text(CLIPS_PY, encoding="utf-8")
    return load_clips(path, animal)


def test_finds_the_parts(animal):
    assert len(animal.legs) in (4, 8)
    assert animal.rear
    assert bool(animal.head) == (len(animal.legs) == 4)
    assert len(animal.feelers) == (0 if len(animal.legs) == 4 else 2)
    assert {leg.row for leg in animal.legs} == set(range(len(animal.legs) // 2))


def test_a_tail_on_the_ground_is_not_a_leg():
    animal = creature(2, long_tail=True)
    assert len(animal.legs) == 4
    assert len(animal.rear) == 3


def test_a_jaw_and_ears_belong_to_one_head():
    animal = creature(2, jaw_and_ears=True)
    assert len(animal.head) == 3  # the neck and skull they hang from
    assert not animal.feelers
    assert [animal.heads[ear[0]][0] > 0 for ear in animal.ears] == [True, False]  # the jaw is not one


def test_ears_pin_back():
    animal, pose = creature(2, jaw_and_ears=True), Pose()
    set_ears(animal, pose, back=50)
    before, after = animal.solve(Pose()).heads, animal.solve(pose).heads
    for ear in animal.ears:
        assert after[ear[-1]][1] > before[ear[-1]][1] + 0.02


def test_a_clip_file_without_clips_is_refused(tmp_path):
    (tmp_path / "clips.py").write_text("poses = []", encoding="utf-8")
    with pytest.raises(ValueError, match="no CLIPS"):
        load_clips(tmp_path / "clips.py", creature(2))


def test_the_package_ships_no_animations():
    """They are asset content, so that work on the tool never has to read them."""
    assert not list((REPO / "assetwright").rglob("*clips.py"))


def test_no_leg_joint_ever_bends_backwards(animal, clips):
    for clip in clips:
        for pose in clip.poses:
            solved = animal.solve(pose)
            for leg in animal.legs:
                for joint, bend in zip(leg.joints[1:-1], leg.bends, strict=True):
                    local = solved.local[joint]
                    # Only the leg's own hinge turns, so a knee cannot buckle sideways.
                    assert np.allclose(local @ leg.axis, leg.axis, atol=1e-6)
                    sine = leg.axis @ [local[2, 1] - local[1, 2], local[0, 2] - local[2, 0],
                                       local[1, 0] - local[0, 1]]
                    now = bend + np.degrees(np.arctan2(sine, np.trace(local) - 1))
                    assert abs(bend) < 8 or now * np.sign(bend) > -1e-6


def test_a_reachable_foot_goal_is_reached(animal):
    pose = Pose(offset=np.array([0, 0, -0.05]), legs=animal.ground_legs())
    pose.legs[0] = LegGoal(animal.legs[0].home + (0, -0.05, 0.05))
    assert animal.solve(pose).missed < 0.002


def test_loops_close_and_one_shots_start_and_end_at_rest(animal, clips):
    for clip in clips:
        skins = [animal.skin(animal.solve(pose)) for pose in clip.poses]
        steps = [np.linalg.norm(b - a, axis=1).max() for a, b in pairwise(skins)]
        if clip.loop:
            assert np.linalg.norm(skins[0] - skins[-1], axis=1).max() < 1.5 * max(steps)
        else:
            legs = [leg.joints[-1] for leg in animal.legs]
            start, end = (animal.solve(clip.poses[i]).heads[legs] for i in (0, -1))
            assert np.allclose(start, end, atol=0.01)


def test_skin_tied_to_a_far_limb_is_released():
    animal = creature(2)
    front, hind = animal.legs[0].foot[0], animal.legs[-1].foot[0]
    weights = animal.weights.copy()
    paw = weights[:, hind] == 1
    weights[paw, hind], weights[paw, front] = 0.8, 0.2
    fixed, share = without_strays(animal.vertices, weights, animal.heads, animal.tails)
    assert share == pytest.approx(paw.mean())
    assert np.allclose(fixed, animal.weights)


def test_a_pose_held_for_several_frames_still_lets_the_tail_swing(animal, tmp_path):
    (tmp_path / "clips.py").write_text("""
from assetwright.clip_tools import Pose, bend


def flick(animal):
    away, held = Pose(), Pose()
    bend(away, animal.rear, yaw=40)
    return [away] * 5 + [held] * 10


CLIPS = {"flick": (flick, False)}
""", encoding="utf-8")
    if animal.rear:
        poses = load_clips(tmp_path / "clips.py", animal)[0].poses
        tips = [animal.solve(pose).heads[animal.rear[-1]][0] for pose in poses[5:]]
        assert len({round(float(tip), 4) for tip in tips}) > 3
