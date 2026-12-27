"""proof.py -- scene.blend outdir : single pieces taken out of a finished scene, in plain grey light, with and without texture; prints triangles"""
import bpy, sys, math; from mathutils import Vector
a = sys.argv[sys.argv.index("--") + 1:]; bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene
NAMES = {"pillar": "dun-pillar", "arch": "dun-arch", "chandelier": "dun-chandelier", "brazier": "dun-brazier", "cart": "dun-cart", "rubble": "dun-column-rubble", "railing": "dun-balustrade", "mace": "extra-mace-gpt-image", "shield": "dun-shield-back"}
from pathlib import Path
CODE = a[0].endswith("code"); H = Path(a[0]); FILES = {"brazier": "../../hall/code/cmp-brazier", "mace": "../../hall/code/cmp-mace", "cart": "../../hall/code/cmp-handcart", "rubble": "rubble", "railing": "balustrade", "shield": "shield_back"}
if not CODE:
    with bpy.data.libraries.load(a[0]) as (s, d): d.meshes = [n for n in NAMES.values() if n in s.meshes]
S.render.engine = "CYCLES"; S.cycles.device = "CPU"; S.cycles.samples = 10; S.cycles.use_denoising = True; S.render.resolution_x = S.render.resolution_y = 300; S.view_settings.view_transform = "Standard"
w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.20, .20, .20, 1)
for r, e in (((.9, 0, -.6), 2.6), ((1.2, 0, 2.2), .7)): l = bpy.data.lights.new("s", "SUN"); l.energy = e; l.angle = .1; o = bpy.data.objects.new("s", l); o.rotation_euler = r; S.collection.objects.link(o)
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); S.collection.objects.link(cam); S.camera = cam; cam.data.type = "ORTHO"
clay = bpy.data.materials.new("clay"); clay.use_nodes = True; clay.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.5, .5, .5, 1); clay.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .8
import os
ONLY = os.environ.get("ONLY", "").split()
for key, n in NAMES.items():
    if ONLY and key not in ONLY: continue
    if CODE:
        f = H / f"{FILES.get(key, key)}.blend"
        if f.exists():
            with bpy.data.libraries.load(str(f)) as (s, d): d.objects = s.objects
            got = [q for q in d.objects if q]; [S.collection.objects.link(q) for q in got]; bpy.context.view_layer.update(); ms = [q for q in got if q.type == "MESH"]; bpy.ops.object.select_all(action="DESELECT")
            for q in ms: m_ = q.matrix_world.copy(); q.data = q.data.copy(); q.parent = None; q.matrix_world = m_; q.select_set(True)
            bpy.context.view_layer.objects.active = ms[0]
            if len(ms) > 1: bpy.ops.object.join()
            q = bpy.context.view_layer.objects.active; q.data.transform(q.matrix_world); q.data.name = n; [bpy.data.objects.remove(z) for z in [z for z in S.collection.objects if z.type != "CAMERA" and z.type != "LIGHT" and not z.hide_render]]
    me = bpy.data.meshes.get(n)
    if not me: print("NONE", key); continue
    me.calc_loop_triangles(); print("TRIS", key, len(me.loop_triangles)); o = bpy.data.objects.new(key, me); o.color = (1, 1, 1, 1); S.collection.objects.link(o); v = [Vector(c) for c in o.bound_box]; c = sum(v, Vector()) / 8; r = max((q - c).length for q in v)
    d = Vector((-.55, -1, .32 if key != "chandelier" else -.35)).normalized()
    if key == "shield": d = Vector((-.35, -1 if CODE else 1, .2)).normalized()
    cam.location = c + d * r * 4; cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler(); cam.data.ortho_scale = r * 1.9; cam.data.clip_end = 200
    for mode in ("tex", "clay"): S.view_layers[0].material_override = clay if mode == "clay" else None; S.render.filepath = f"{a[1]}/{key}_{mode}.png"; bpy.ops.render.render(write_still=True)
    if CODE:                                                            # saved as GLB, the way a game engine gets it, and opened again
        S.view_layers[0].material_override = None; bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); f = f"{a[1]}/{key}.glb"; bpy.ops.export_scene.gltf(filepath=f, use_selection=True, export_format="GLB"); o.hide_render = True; old = set(S.objects); bpy.ops.import_scene.gltf(filepath=f); new = set(S.objects) - old
        print("GLB", key, os.path.getsize(f) // 1024, "KB", "pictures", len({n_.image for q in new if q.type == "MESH" for m in q.data.materials if m and m.use_nodes for n_ in m.node_tree.nodes if n_.type == "TEX_IMAGE"})); S.render.filepath = f"{a[1]}/{key}_glb.png"; bpy.ops.render.render(write_still=True); [bpy.data.objects.remove(q) for q in new]; os.remove(f)
    o.hide_render = True
