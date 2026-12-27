"""Skin a mesh to its predicted skeleton, retarget clips onto it, export and render checks.

Runs inside Blender:
    blender -b --factory-startup --python-exit-code 1 -P bind.py -- <job.json>

job.json: mesh, rig (npz), output_dir, height_m, clips [{name, file, action, start, end, loop,
source_map}]
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from assetwright import skeleton
from assetwright.skeleton import FPS

LEG = ("thigh.L", "shin.L", "foot.L")


def import_file(path: Path) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    if path.suffix.lower() == ".bvh":
        bpy.ops.import_anim.bvh(filepath=str(path), update_scene_fps=False, use_fps_scale=True)
    elif path.suffix.lower() == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    else:
        bpy.ops.import_scene.gltf(filepath=str(path))
    return [obj for obj in bpy.data.objects if obj not in before]


def gltf_to_blender(points: np.ndarray) -> np.ndarray:
    return np.stack([points[:, 0], -points[:, 2], points[:, 1]], axis=1)


def load_mesh(path: Path) -> bpy.types.Object:
    parts = [obj for obj in import_file(path) if obj.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for part in parts:
        world = part.matrix_world.copy()
        part.parent = None
        part.matrix_world = world
        part.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    if len(parts) > 1:
        bpy.ops.object.join()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    mesh = bpy.context.view_layer.objects.active
    for other in [o for o in bpy.data.objects if o is not mesh]:
        bpy.data.objects.remove(other)
    mesh.name = mesh.data.name = "body"
    shade_smooth(mesh.data)
    return mesh


def shade_smooth(mesh: bpy.types.Mesh) -> None:
    """TRELLIS writes flat-shaded faces, with the surface cut along every texture seam. Average the
    normals by position, so that neither the faces nor the seams show."""
    corners, faces = len(mesh.loops), len(mesh.polygons)
    points, vertex = np.empty(len(mesh.vertices) * 3), np.empty(corners, dtype=np.int32)
    normals, areas, sizes = np.empty(faces * 3), np.empty(faces), np.empty(faces, dtype=np.int32)
    mesh.vertices.foreach_get("co", points)
    mesh.loops.foreach_get("vertex_index", vertex)
    mesh.polygons.foreach_get("normal", normals)
    mesh.polygons.foreach_get("area", areas)
    mesh.polygons.foreach_get("loop_total", sizes)
    points = points.reshape(-1, 3)
    grid = (points / (1e-5 * max(np.ptp(points), 1e-9))).round().astype(np.int64)
    place = np.unique(grid, axis=0, return_inverse=True)[1].ravel()[vertex]
    total = np.zeros((place.max() + 1, 3))
    np.add.at(total, place, np.repeat(normals.reshape(-1, 3) * areas[:, None], sizes, axis=0))
    total /= np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)
    mesh.polygons.foreach_set("use_smooth", np.ones(faces, dtype=bool))
    mesh.normals_split_custom_set(total[place].tolist())


def build_armature(heads: np.ndarray, tails: np.ndarray, fingers: bool) -> bpy.types.Object:
    data = bpy.data.armatures.new("skeleton")
    armature = bpy.data.objects.new("skeleton", data)
    bpy.context.collection.objects.link(armature)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    for i, (name, parent) in enumerate(skeleton.BONES):
        if not fingers and skeleton.is_finger(name):
            continue
        bone = data.edit_bones.new(name)
        bone.head, bone.tail = Vector(heads[i]), Vector(tails[i])
        if bone.length < 1e-3:
            bone.tail = bone.head + Vector((0, 0, 0.02))
        # One fixed reference direction keeps bone rolls predictable and the two sides mirrored.
        bone.align_roll(Vector((0, -1, 0)))
        if parent is not None:
            bone.parent = data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    return armature


def skin(mesh: bpy.types.Object, armature: bpy.types.Object, rig_vertices: np.ndarray,
         weights: np.ndarray, names: Sequence[str]) -> float:
    """Copy weights by position, since the importer may reorder vertices. `names` has the bone for
    each column of `weights`. Returns the worst mismatch."""
    tree = KDTree(len(rig_vertices))
    for i, point in enumerate(rig_vertices):
        tree.insert(point, i)
    tree.balance()
    groups = {name: mesh.vertex_groups.new(name=name) for name in names if name in armature.data.bones}
    worst = 0.0
    for vertex in mesh.data.vertices:
        _, source, distance = tree.find(vertex.co)
        worst = max(worst, distance)
        row = weights[source]
        for joint in np.nonzero(row > 1e-4)[0]:
            groups[names[joint]].add([vertex.index], float(row[joint]), "REPLACE")
    modifier = mesh.modifiers.new("skeleton", "ARMATURE")
    modifier.object = armature
    mesh.parent = armature
    return worst


def world_rest(armature: bpy.types.Object, bone: str) -> Matrix:
    return armature.matrix_world @ armature.data.bones[bone].matrix_local


def direction(armature: bpy.types.Object, bone: str, child: str | None) -> Vector:
    """Rest direction towards the child joint; bone tails are unreliable in imported files."""
    head = world_rest(armature, bone).translation
    end = (world_rest(armature, child).translation if child
           else armature.matrix_world @ armature.data.bones[bone].tail_local)
    return (end - head).normalized()


#: The joint each bone points at, for matching rest poses.
AIM = {"hips": "spine.001", "spine.001": "spine.002", "spine.002": "spine.003",
       "spine.003": "neck", "neck": "head",
       **{f"{a}.{s}": f"{b}.{s}" for s in "LR" for a, b in (
           ("shoulder", "upper_arm"), ("upper_arm", "forearm"), ("forearm", "hand"),
           ("thigh", "shin"), ("shin", "foot"), ("foot", "toe"),
           *((f"{finger}.{i:02d}", f"{finger}.{i + 1:02d}") for i in (1, 2)
             for finger in ("thumb", "index", "middle", "ring", "pinky")))}}


def retarget(target: bpy.types.Object, clip: dict) -> bpy.types.Action:
    """Copy a clip's world-space rotations, corrected for the difference in rest pose."""
    new = import_file(Path(clip["file"]))
    source = next(obj for obj in new if obj.type == "ARMATURE")
    if clip.get("action"):
        source.animation_data_create()
        action = bpy.data.actions[clip["action"]]
        source.animation_data.action = action
        if action.slots:
            source.animation_data.action_slot = action.slots[0]
    span = source.animation_data.action.frame_range
    first = int(clip.get("start") or span[0])
    last = int(clip.get("end") or span[1])
    mapping = {ours: theirs for ours, theirs in clip["source_map"].items()
               if theirs in source.pose.bones and ours in target.pose.bones}
    unknown = set(clip["source_map"].values()) - set(source.pose.bones.keys())
    if unknown:
        raise SystemExit(f"clip {clip['name']}: source has no bones {sorted(unknown)}")

    source_rest, align = {}, {}
    for ours, theirs in mapping.items():
        source_rest[ours] = world_rest(source, theirs).to_quaternion()
        aim = AIM.get(ours)
        if aim in mapping:
            align[ours] = direction(target, ours, aim).rotation_difference(
                direction(source, theirs, mapping[aim]))
        else:
            # Hands, toes, fingertips and head follow their parent's correction.
            parent = skeleton.PARENT[ours]
            align[ours] = align.get(parent, Quaternion())

    def leg_length(armature: bpy.types.Object, names: list[str]) -> float:
        joints = [world_rest(armature, name).translation for name in names]
        return sum((b - a).length for a, b in pairwise(joints))

    stride = leg_length(target, list(LEG)) / leg_length(source, [mapping[n] for n in LEG])
    source_hips_rest = world_rest(source, mapping["hips"]).translation
    target_hips_rest = world_rest(target, "hips").translation

    scene = bpy.context.scene
    target.animation_data_create()
    action = bpy.data.actions.new(clip["name"])
    target.animation_data.action = action
    order = [name for name in skeleton.NAMES if name in target.pose.bones]
    for bone in target.pose.bones:
        bone.rotation_mode = "QUATERNION"
    previous: dict[str, Quaternion] = {}

    def hips_offset(frame: int) -> Vector:
        scene.frame_set(frame)
        hips = source.matrix_world @ source.pose.bones[mapping["hips"]].matrix
        return (hips.translation - source_hips_rest) * stride

    end_xy, start_xy = hips_offset(last).xy, hips_offset(first).xy
    for frame in range(first, last + 1):
        offset = hips_offset(frame)
        posed: dict[str, Matrix] = {}
        if clip.get("in_place", True):
            # Games move the character themselves: remove steady travel, keep sway and height.
            offset.xy = offset.xy - start_xy.lerp(end_xy, (frame - first) / max(1, last - first))
        for name in order:
            rest = target.data.bones[name].matrix_local
            parent = skeleton.PARENT[name]
            if parent is None:
                carried = rest.copy()
            else:
                carried = posed[parent] @ target.data.bones[parent].matrix_local.inverted() @ rest
            if name in mapping:
                now = (source.matrix_world @ source.pose.bones[mapping[name]].matrix).to_quaternion()
                delta = now @ source_rest[name].inverted() @ align[name]
                rotation = delta @ rest.to_quaternion()
            else:
                rotation = carried.to_quaternion()
            location = target_hips_rest + offset if parent is None else carried.translation
            posed[name] = Matrix.LocRotScale(location, rotation, None)
            basis = carried.inverted() @ posed[name]
            bone = target.pose.bones[name]
            turn = basis.to_quaternion()
            if name in previous and previous[name].dot(turn) < 0:
                turn.negate()
            previous[name] = turn
            bone.rotation_quaternion = turn
            bone.keyframe_insert("rotation_quaternion", frame=frame - first)
            if parent is None:
                bone.location = basis.translation
                bone.keyframe_insert("location", frame=frame - first)
    for obj in new:
        bpy.data.objects.remove(obj)
    action.use_fake_user = True
    target.animation_data.action = None
    return action


def play(armature: bpy.types.Object, action: bpy.types.Action) -> None:
    armature.animation_data.action = action
    if action.slots:
        armature.animation_data.action_slot = action.slots[0]


def reset_pose(armature: bpy.types.Object) -> None:
    armature.animation_data_create()
    armature.animation_data.action = None
    for bone in armature.pose.bones:
        bone.matrix_basis = Matrix()


def stretch_report(mesh: bpy.types.Object) -> dict[str, float]:
    """Edge lengths in the current pose against rest: tearing and collapse show up as outliers."""
    evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    count = len(mesh.data.vertices)
    rest, now = np.empty(count * 3), np.empty(count * 3)
    mesh.data.vertices.foreach_get("co", rest)
    evaluated.data.vertices.foreach_get("co", now)
    edges = np.empty(len(mesh.data.edges) * 2, dtype=np.int32)
    mesh.data.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)

    def lengths(flat: np.ndarray) -> np.ndarray:
        points = flat.reshape(-1, 3)
        return np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)

    before = lengths(rest)
    keep = before > 1e-5
    ratio = lengths(now)[keep] / before[keep]
    return {"p99_stretch": round(float(np.percentile(ratio, 99)), 3),
            "max_stretch": round(float(ratio.max()), 2),
            "edges_over_2x": round(float((ratio > 2).mean()), 5)}


def setup_render(height: float) -> bpy.types.Object:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x, scene.render.resolution_y = 480, 640
    scene.render.fps = FPS
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("preview")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.35, 0.36, 0.38, 1)
    for energy, turn in ((7.0, (50, 0, 30)), (3.5, (60, 0, -120))):
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy = energy
        sun.rotation_euler = [math.radians(a) for a in turn]
        scene.collection.objects.link(sun)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = height * 1.35
    scene.collection.objects.link(camera)
    scene.camera = camera
    return camera


def middle(mesh: bpy.types.Object) -> tuple[float, float]:
    """Where a posed mesh is on the floor, so a body that has fallen over stays in the picture."""
    posed = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    points = np.empty(len(posed.data.vertices) * 3, dtype=np.float32)
    posed.data.vertices.foreach_get("co", points)
    points = points.reshape(-1, 3)
    x, y, _ = mesh.matrix_world @ Vector(((points.min(axis=0) + points.max(axis=0)) / 2).tolist())
    return x, y


def shoot(camera: bpy.types.Object, height: float, yaw: float, path: Path,
          at: tuple[float, float] = (0, 0)) -> None:
    angle = math.radians(yaw)
    camera.location = (at[0] + 4 * height * math.sin(angle),
                       at[1] - 4 * height * math.cos(angle), height * 0.5)
    camera.rotation_euler = (math.pi / 2, 0, angle)
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def export_character(mesh: bpy.types.Object, armature: bpy.types.Object,
                     actions: list[bpy.types.Action], out: Path) -> None:
    """Write character.glb, .fbx and .blend with every action as its own clip, at rest."""
    reset_pose(armature)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in (mesh, armature):
        obj.select_set(True)
    bpy.context.view_layer.objects.active = armature
    # Anything left over from clip files would be exported as an extra animation.
    for action in list(bpy.data.actions):
        if action not in actions:
            bpy.data.actions.remove(action)
    for action in actions:
        track = armature.animation_data.nla_tracks.new()
        track.name = action.name
        track.strips.new(action.name, 0, action)
        track.mute = True
    bpy.ops.export_scene.gltf(
        filepath=str(out / "character.glb"), export_format="GLB", use_selection=True,
        export_animations=bool(actions), export_animation_mode="NLA_TRACKS", export_yup=True)
    for track in armature.animation_data.nla_tracks:
        track.mute = False  # the FBX exporter silently skips muted tracks
    bpy.ops.export_scene.fbx(
        filepath=str(out / "character.fbx"), use_selection=True, add_leaf_bones=False,
        object_types={"ARMATURE", "MESH"}, bake_anim=bool(actions),
        bake_anim_use_nla_strips=True, bake_anim_use_all_actions=False,
        bake_anim_simplify_factor=0.0,
        path_mode="COPY", embed_textures=True)
    # Unmuted tracks keep driving the bones, so silence them before returning to the rest pose.
    for track in armature.animation_data.nla_tracks:
        track.mute = True
    reset_pose(armature)
    bpy.context.view_layer.update()
    at_rest = stretch_report(mesh)
    if at_rest["max_stretch"] > 1.01:
        raise SystemExit(f"the saved character is not in its rest pose: {at_rest}")
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "character.blend"))


def main() -> None:
    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
    out = Path(job["output_dir"])
    previews = out / "previews"
    previews.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = FPS

    mesh = load_mesh(Path(job["mesh"]))
    rig = np.load(job["rig"])
    vertices, heads, tails = (gltf_to_blender(rig[key]) for key in ("vertices", "heads", "tails"))

    # Face forward (-Y in Blender, +Z in GLB): generated meshes are often turned a little.
    joint = dict(zip(skeleton.NAMES, heads, strict=True))
    across = sum(joint[f"{name}.L"] - joint[f"{name}.R"] for name in ("thigh", "upper_arm"))
    turn = -math.atan2(across[1], across[0])
    straighten = np.array(Matrix.Rotation(turn, 3, "Z"))
    vertices, heads, tails = (points @ straighten.T for points in (vertices, heads, tails))
    # Real height, feet on the ground, hips over the origin.
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    size = job["height_m"] / (high[2] - low[2])
    origin = np.array([heads[0][0], heads[0][1], low[2]])

    def place(points: np.ndarray) -> np.ndarray:
        return (points - origin) * size

    mesh.data.transform(Matrix.Scale(size, 4) @ Matrix.Translation(Vector(-origin))
                        @ Matrix.Rotation(turn, 4, "Z"))
    mesh.data.update()
    armature = build_armature(place(heads), place(tails), bool(rig["fingers"]))
    worst = skin(mesh, armature, place(vertices), rig["weights"], skeleton.NAMES)
    if worst > 0.001 * job["height_m"]:
        raise SystemExit(f"rig and mesh do not line up: a vertex is {worst:.4f} m from its weights")

    actions = []
    for clip in job["clips"]:
        actions.append((clip, retarget(armature, clip)))

    export_character(mesh, armature, [action for _, action in actions], out)

    for track in list(armature.animation_data.nla_tracks):
        armature.animation_data.nla_tracks.remove(track)
    camera = setup_render(job["height_m"])
    bpy.context.scene.render.resolution_y = bpy.context.scene.render.resolution_x
    report: dict = {"vertices": len(mesh.data.vertices), "faces": len(mesh.data.polygons),
                    "bones": len(armature.data.bones),
                    "turned_degrees": round(math.degrees(turn), 1), "clips": {}}
    for yaw in (0, 90, 180):
        shoot(camera, job["height_m"], yaw, previews / f"bind_{yaw:03d}.png")
    for clip, action in actions:
        play(armature, action)
        length = int(action.frame_range[1])
        worst_frame: dict[str, float] = {}
        shots = {round(length * i / 5) for i in range(6)}
        for frame in range(0, length + 1, max(1, length // 24)):
            bpy.context.scene.frame_set(frame)
            stretch = stretch_report(mesh)
            worst_frame = {k: max(v, worst_frame.get(k, 0)) for k, v in stretch.items()}
        for i, frame in enumerate(sorted(shots)):
            bpy.context.scene.frame_set(frame)
            shoot(camera, job["height_m"], 30, previews / f"{clip['name']}_{i}.png",
                  middle(mesh))
        report["clips"][clip["name"]] = {
            "frames": length + 1, "fps": FPS, "loop": clip.get("loop", False), **worst_frame}
    (out / "rig_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
