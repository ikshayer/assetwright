"""blender -b --factory-startup -P look.py -- outdir size samples file [file ...] : every asset in the same plain light, from the same angles.
Four pictures each: front, three-quarter, three-quarter without texture, back. A character adds one frame from each of its clips."""
import bpy, sys, math, os; from mathutils import Vector; import numpy as np
OUT, SIZE, SAMPLES, *FILES = sys.argv[sys.argv.index('--') + 1:]; os.makedirs(OUT, exist_ok=True)
for f in FILES:
    name = os.environ.get('NAME') or os.path.splitext(os.path.basename(f))[0]
    if f.endswith('.blend'): bpy.ops.wm.open_mainfile(filepath=f)
    else: bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=f)
    S = bpy.context.scene; arm = next((o for o in S.objects if o.type == 'ARMATURE'), None); ms = [o for o in S.objects if o.type == 'MESH' and not o.hide_render and o.name not in ('Icosphere',)]
    def pose(clip, t):
        if not arm: return
        a = next((a for a in bpy.data.actions if a.name.split('|')[-1].lower().startswith(clip)), None) if clip else None
        if a is None: arm.data.pose_position = 'REST'
        else: arm.data.pose_position = 'POSE'; arm.animation_data_create(); arm.animation_data.action = a; (a.slots and setattr(arm.animation_data, 'action_slot', a.slots[0])); r = a.frame_range; S.frame_set(int(r[0] + (r[1] - r[0]) * t))
        bpy.context.view_layer.update()
    def bounds():
        dg = bpy.context.evaluated_depsgraph_get(); P = []
        for o in ms: e = o.evaluated_get(dg); m = e.to_mesh(); v = np.empty(len(m.vertices) * 3, np.float32); m.vertices.foreach_get('co', v); v = v.reshape(-1, 3); M = np.array(o.matrix_world); P.append(v @ M[:3, :3].T + M[:3, 3]); e.to_mesh_clear()
        P = np.concatenate(P); return P.min(0), P.max(0)
    pose('idle', 0) if arm and any('idle' in a.name.lower() for a in bpy.data.actions) else pose(None, 0); lo, hi = bounds(); c = (lo + hi) / 2; H = max(hi - lo)
    fl = bpy.data.meshes.new('floor'); s = 40; fl.from_pydata([(-s, -s, lo[2]), (s, -s, lo[2]), (s, s, lo[2]), (-s, s, lo[2])], [], [(0, 1, 2, 3)]); fo = bpy.data.objects.new('floor', fl); S.collection.objects.link(fo); m = bpy.data.materials.new('floor'); m.use_nodes = True; m.node_tree.nodes['Principled BSDF'].inputs[0].default_value = (.16, .16, .165, 1); m.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = .9; fl.materials.append(m)
    grey = bpy.data.materials.new('clay'); grey.use_nodes = True; grey.node_tree.nodes['Principled BSDF'].inputs[0].default_value = (.42, .42, .42, 1); grey.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = .75
    w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.5, .52, .55, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .45
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); S.collection.objects.link(cam); S.camera = cam; cam.data.lens = 70; key = bpy.data.objects.new('key', bpy.data.lights.new('key', 'SUN')); S.collection.objects.link(key); key.data.energy = 3.4; key.data.angle = .15; rim = bpy.data.objects.new('rim', bpy.data.lights.new('rim', 'SUN')); S.collection.objects.link(rim); rim.data.energy = 1.6; rim.data.angle = .3
    S.render.engine = 'CYCLES'; S.cycles.samples = int(SAMPLES); S.cycles.use_denoising = True; S.cycles.max_bounces = 3; S.render.resolution_x = S.render.resolution_y = int(SIZE); S.render.resolution_percentage = 100; S.render.image_settings.file_format = 'PNG'; S.view_settings.view_transform = 'AgX'; S.view_settings.look = 'None'; S.view_settings.exposure = 0
    def shoot(tag, yaw, clay=False, fit=None):
        a, b = fit or (lo, hi); c = Vector((a + b) / 2); r = np.linalg.norm(b - a) / 2; y = math.radians(yaw + float(os.environ.get('TURN', 0))); d = Vector((math.sin(y) * math.cos(.2), -math.cos(y) * math.cos(.2), math.sin(.2))); cam.location = c + d * r / math.tan(math.atan(18 / 70)) * 1.02; cam.rotation_euler = (c - cam.location).to_track_quat('-Z', 'Y').to_euler()
        for l, q, e in ((key, y - .75, .85), (rim, y + 2.6, .7)): l.rotation_euler = Vector((-math.sin(q) * math.cos(e), math.cos(q) * math.cos(e), -math.sin(e))).to_track_quat('-Z', 'Y').to_euler()
        S.view_layers[0].material_override = grey if clay else None; S.render.filepath = f'{OUT}/{name}_{tag}.png'; bpy.ops.render.render(write_still=True)
    if os.environ.get('CLIPS_ONLY') != '1': [shoot(*q) for q in (('1front', 0), ('2side', 40), ('3clay', 40, True), ('4back', 180))]
    if arm:
        for i, (cl, t) in enumerate((('idle', .5), ('walk', .25), ('sword', .30), ('sword', .60))):
            if any(a.name.split('|')[-1].lower().startswith(cl) for a in bpy.data.actions): pose(cl, t); shoot(f'{5 + i}{cl}', 25, fit=bounds())
    print('LOOK', name, [round(float(x), 2) for x in hi - lo], flush=True)
