"""Bind a generated creature to its predicted skeleton, give it clips, and export it.

Runs inside Blender:
    blender -b --factory-startup --python-exit-code 1 -P animate_creature.py -- <job.json>

job.json: mesh, rig (from predict_rig_skintokens.py), heading (where the mesh faces, 0 is -Y, 90 is +X),
height_m, output_dir, clip_file (the creature's clips.py, or null for none), clips (names, or null for all)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from assetwright.clip_tools import Clip, load_clips
from assetwright.creature_motion import Creature, Pose, load_creature
from assetwright.skeleton import FPS
from assetwright.workers import bind

ROOT = "root"  # carries the whole body: travel, tilt, squash and stretch


def bone_names(creature: Creature) -> list[str]:
    """Readable names. SkinTokens gives none, and its joint order changes between runs."""
    names = [f"body.{joint:03d}" for joint in range(len(creature.parents))]
    for i, joint in enumerate(creature.spine):
        names[joint] = f"spine.{i:03d}"
    for i, joint in enumerate(creature.head):
        names[joint] = "head" if joint == creature.head[-1] else f"neck.{i:03d}"
    for i, joint in enumerate(creature.rear):
        names[joint] = f"tail.{i:03d}"
    for i, chain in enumerate(creature.feelers):
        for k, joint in enumerate(chain):
            names[joint] = f"feeler{i + 1}.{k:03d}"
    if creature.jaw is not None:
        names[creature.jaw] = "jaw"
    for wing in creature.wings:
        side = "L" if wing.side > 0 else "R"
        for k, joint in enumerate(wing.arm):
            names[joint] = f"wing.{k:03d}.{side}"
        for i, finger in enumerate(wing.fingers):
            for k, joint in enumerate(finger):
                names[joint] = f"wing_finger{i + 1}.{k:03d}.{side}"
    for leg in creature.legs:
        side = "L" if leg.side > 0 else "R"
        upper = [j for j in (leg.shoulder_blade, *leg.joints[:-1]) if j is not None]
        for k, joint in enumerate(upper):
            names[joint] = f"leg{leg.row + 1}.{k:03d}.{side}"
        for k, joint in enumerate(leg.foot):
            names[joint] = f"foot{leg.row + 1}.{k:03d}.{side}"
        for i, toe in enumerate(leg.toes):
            for k, joint in enumerate(toe):
                names[joint] = f"toe{leg.row + 1}_{i + 1}.{k:03d}.{side}"
    return names


def build_armature(creature: Creature, names: list[str], size: float) -> bpy.types.Object:
    data = bpy.data.armatures.new("skeleton")
    armature = bpy.data.objects.new("skeleton", data)
    bpy.context.collection.objects.link(armature)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    root = data.edit_bones.new(ROOT)
    root.head = Vector(creature.pivot * size)
    root.tail = root.head + Vector((0, 0.2 * size, 0))  # along +Y its axes are the world's
    for joint, name in enumerate(names):
        bone = data.edit_bones.new(name)
        bone.head, bone.tail = Vector(creature.heads[joint] * size), Vector(creature.tails[joint] * size)
    for joint, name in enumerate(names):
        parent = creature.parents[joint]
        data.edit_bones[name].parent = root if parent == -1 else data.edit_bones[names[parent]]
    bpy.ops.object.mode_set(mode="OBJECT")
    data.bones[ROOT].use_deform = False
    for bone in armature.pose.bones:
        bone.rotation_mode = "QUATERNION"
    return armature


def skin(mesh: bpy.types.Object, armature: bpy.types.Object, creature: Creature, names: list[str],
         size: float) -> float:
    """Copy the weights over by position; returns the worst mismatch."""
    tree = KDTree(len(creature.vertices))
    for i, point in enumerate(creature.vertices * size):
        tree.insert(point, i)
    tree.balance()
    groups = [mesh.vertex_groups.new(name=name) for name in names]
    worst = 0.0
    for vertex in mesh.data.vertices:
        _, source, distance = tree.find(vertex.co)
        worst = max(worst, distance)
        for joint in np.nonzero(creature.weights[source] > 1e-4)[0]:
            groups[joint].add([vertex.index], float(creature.weights[source][joint]), "REPLACE")
    modifier = mesh.modifiers.new("skeleton", "ARMATURE")
    modifier.object = armature
    mesh.parent = armature
    return worst


def bake(armature: bpy.types.Object, creature: Creature, names: list[str], clip: Clip,
         size: float) -> bpy.types.Action:
    """Key every bone on every frame. A loop gets its first pose again at the end."""
    action = bpy.data.actions.new(clip.name)
    action.use_fake_user = True
    armature.animation_data.action = action
    rests = [np.array(armature.data.bones[name].matrix_local.to_3x3()) for name in names]
    previous: dict[str, Quaternion] = {}

    def key(name: str, frame: int, matrix: np.ndarray, scale) -> None:
        bone = armature.pose.bones[name]
        turned = Matrix(matrix).to_quaternion()
        if name in previous and previous[name].dot(turned) < 0:
            turned.negate()
        previous[name] = turned
        bone.rotation_quaternion, bone.scale = turned, Vector(scale)
        bone.keyframe_insert("rotation_quaternion", frame=frame)
        bone.keyframe_insert("scale", frame=frame)

    for frame, pose in enumerate([*clip.poses, clip.poses[0]] if clip.loop else clip.poses):
        root = armature.pose.bones[ROOT]
        root.location = Vector(pose.offset * size)
        root.keyframe_insert("location", frame=frame)
        key(ROOT, frame, pose.body, pose.scale)
        solved = creature.solve(pose)
        for joint, name in enumerate(names):
            thin = solved.stretch[joint] ** -0.5
            key(name, frame, rests[joint].T @ solved.local[joint] @ rests[joint],
                (thin, solved.stretch[joint], thin))
    return action


def check_against_solver(mesh: bpy.types.Object, creature: Creature, clip: Clip,
                         size: float) -> float:
    """Blender's result must be the pose the clip asked for. Returns the worst error."""
    worst = 0.0
    for frame in range(0, len(clip.poses), max(1, len(clip.poses) // 6)):
        bpy.context.scene.frame_set(frame)
        evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
        wanted = creature.skin(creature.solve(clip.poses[frame])) * size
        tree = KDTree(len(wanted))
        for i, point in enumerate(wanted):
            tree.insert(point, i)
        tree.balance()
        worst = max(worst, max(tree.find(v.co)[2] for v in list(evaluated.data.vertices)[::23]))
    return worst


def framing(poses: list[Pose], creature: Creature, size: float) -> float:
    """How wide a view centred on the origin must be to hold the creature in all these poses."""
    reach = max(np.linalg.norm(creature.skin(creature.solve(pose))[:, :2], axis=1).max() for pose in poses)
    return size * max(1.35, 2.1 * float(reach))


def main() -> None:
    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
    out, height = Path(job["output_dir"]), job["height_m"]
    previews = out / "previews"
    previews.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = FPS

    creature, place, strays = load_creature(Path(job["rig"]), job["heading"])
    mesh = bind.load_mesh(Path(job["mesh"]))
    # `place` starts from glTF axes; Blender's importer has already turned the mesh out of them.
    turned = place.turned @ np.linalg.inv(np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]))
    mesh.data.transform(Matrix.Scale(place.size * height, 4) @ Matrix.Translation(-Vector(place.origin))
                        @ Matrix(turned).to_4x4())
    mesh.data.update()
    names = bone_names(creature)
    armature = build_armature(creature, names, height)
    armature.animation_data_create()
    if (worst := skin(mesh, armature, creature, names, height)) > 0.001 * height:
        raise SystemExit(f"rig and mesh do not line up: a vertex is {worst:.4f} m from its weights")

    clips = load_clips(Path(job["clip_file"]), creature) if job["clip_file"] else []
    if job.get("clips"):
        if unknown := set(job["clips"]) - {clip.name for clip in clips}:
            raise SystemExit(f"no clip {sorted(unknown)}; this creature has {[c.name for c in clips]}")
        clips = [clip for clip in clips if clip.name in job["clips"]]
    actions = [bake(armature, creature, names, clip, height) for clip in clips]
    bind.export_character(mesh, armature, actions, out)

    for track in list(armature.animation_data.nla_tracks):
        armature.animation_data.nla_tracks.remove(track)
    camera = bind.setup_render(height)
    camera.data.ortho_scale = framing([Pose()], creature, height)
    report: dict = {"vertices": len(mesh.data.vertices), "faces": len(mesh.data.polygons),
                    "bones": len(armature.data.bones), "legs": len(creature.legs),
                    "stray_skin_fixed": round(strays, 4), "clips": {}}
    for yaw in (0, 90, 180):
        bind.shoot(camera, height, yaw, previews / f"bind_{yaw:03d}.png")
    for clip, action in zip(clips, actions, strict=True):
        bind.play(armature, action)
        error = check_against_solver(mesh, creature, clip, height)
        if error > 0.002 * height:
            raise SystemExit(f"{clip.name}: Blender is {error:.4f} m away from the intended pose")
        camera.data.ortho_scale = framing(clip.poses[::3], creature, height)
        length, worst_frame = int(action.frame_range[1]), {}
        for frame in range(0, length + 1, max(1, length // 24)):
            bpy.context.scene.frame_set(frame)
            worst_frame = {k: max(v, worst_frame.get(k, 0))
                           for k, v in bind.stretch_report(mesh).items()}
        for i in range(6):
            bpy.context.scene.frame_set(round(length * i / (6 if clip.loop else 5)))
            bind.shoot(camera, height, 50, previews / f"{clip.name}_{i}.png")
        report["clips"][clip.name] = {"frames": length + 1, "fps": FPS, "loop": clip.loop, **worst_frame}
    (out / "rig_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
