"""Write a known-good job for workers/bind.py from the clip pack's own mannequin.

The predicted rig is replaced by the mannequin's real joints and weights, so any fault in the
result comes from binding, retargeting or export and not from the rigging model.

    blender -b --factory-startup --python-exit-code 1 -P tests/blender_reference_rig.py -- \
        <clip pack .glb> <out dir> [clip ...]
"""

import json
import sys
from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from assetwright import pipeline, skeleton

pack, out, *names = sys.argv[sys.argv.index("--") + 1:]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
clip_set = pipeline.available_clip_sets()[0]
clips, _ = pipeline.load_clips(clip_set, names, Path(pack).parent.parent)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=pack)
armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
armature.animation_data_clear()
for bone in armature.pose.bones:
    bone.matrix_basis.identity()
mesh = max((o for o in bpy.data.objects if o.type == "MESH" and o.vertex_groups),
           key=lambda o: len(o.data.vertices))
bones = clips[0]["source_map"]


def to_gltf(point):
    return (point.x, point.z, -point.y)


world = armature.matrix_world
heads = [to_gltf(world @ armature.data.bones[bones[n]].head_local) for n in skeleton.NAMES]
tails = [to_gltf(world @ armature.data.bones[bones[n]].tail_local) for n in skeleton.NAMES]
vertices = [to_gltf(mesh.matrix_world @ v.co) for v in mesh.data.vertices]
column = {mesh.vertex_groups[theirs].index: skeleton.INDEX[ours]
          for ours, theirs in bones.items() if theirs in mesh.vertex_groups}
weights = np.zeros((len(vertices), len(skeleton.NAMES)), dtype=np.float32)
for vertex in mesh.data.vertices:
    for group in vertex.groups:
        if group.group in column:
            weights[vertex.index, column[group.group]] = group.weight
np.savez(out / "rig.npz", vertices=np.array(vertices, np.float32), heads=np.array(heads),
         tails=np.array(tails), weights=weights, fingers=True)

for other in [o for o in bpy.data.objects if o is not mesh]:
    if other is not armature:
        bpy.data.objects.remove(other)
mesh.modifiers.clear()
kept = mesh.matrix_world.copy()
mesh.parent = None
mesh.matrix_world = kept
bpy.data.objects.remove(armature)
bpy.ops.export_scene.gltf(filepath=str(out / "mesh.glb"), export_format="GLB",
                          export_animations=False, export_skins=False)
height = float(np.ptp(np.array(vertices)[:, 1]))
(out / "bind.json").write_text(json.dumps({
    "mesh": str(out / "mesh.glb"), "rig": str(out / "rig.npz"), "output_dir": str(out / "out"),
    "height_m": height, "clips": clips}))
print(f"reference: {len(vertices)} vertices, {height:.2f} m")
