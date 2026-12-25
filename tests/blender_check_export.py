"""Reopen exported characters and compare their joints with the clip pack they came from.

    blender -b --factory-startup --python-exit-code 1 -P tests/blender_check_export.py -- \
        <bind.json> <character.glb|.fbx> ...

Only meaningful for the reference mannequin (tests/blender_reference_rig.py), whose skeleton is the
clip pack's own: any distance between the two is an error in our retargeting or export.
"""

import json
import sys
from pathlib import Path

import bpy

job_path, *files = sys.argv[sys.argv.index("--") + 1:]
job = json.loads(Path(job_path).read_text())
LIMIT = 0.01  # metres


def joints(path: str, clip: dict, theirs: bool) -> list[dict]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = 30
    if path.endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        bpy.ops.import_scene.gltf(filepath=path)
    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    wanted = clip["action"] if theirs else clip["name"]
    found = [a for a in bpy.data.actions if a.name == wanted or a.name.endswith("|" + wanted)
             or f"|{wanted}|" in a.name]
    if len(found) != 1:
        raise SystemExit(f"{path}: {wanted} not found once in {[a.name for a in bpy.data.actions]}")
    armature.animation_data_create()
    for track in armature.animation_data.nla_tracks:
        track.mute = True
    armature.animation_data.action = found[0]
    armature.animation_data.action_slot = found[0].slots[0]
    first, last = (round(v) for v in found[0].frame_range)
    poses = []
    for i in range(7):
        bpy.context.scene.frame_set(first + round((last - first) * i / 6))
        names = clip["source_map"].items() if theirs else ((n, n) for n in clip["source_map"])
        place = {ours: armature.matrix_world @ armature.pose.bones[name].head for ours, name in names}
        hips = place["hips"].copy()
        poses.append({name: point - hips for name, point in place.items()})
    return poses


worst = {}
for clip in job["clips"]:
    source = joints(clip["file"], clip, theirs=True)
    for path in files:
        ours = joints(path, clip, theirs=False)
        error, bone = max(((a[n] - b[n]).length, n) for a, b in zip(source, ours) for n in a)
        worst[f"{Path(path).name} {clip['name']}"] = error
        print(f"CHECK {Path(path).name} {clip['name']}: worst joint error {error * 1000:.1f} mm ({bone})")
if max(worst.values()) > LIMIT:
    raise SystemExit("joints do not match the source clip")
