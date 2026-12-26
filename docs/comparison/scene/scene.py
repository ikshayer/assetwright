"""blender -b hall.blend -P scene.py -- out.blend side dir : puts one side's ten assets into the locked hall, by the same rules for both.
side = code (dir/<name>.blend) or assetwright (dir/<name>/character.glb, creature.glb or prop.glb)."""
import bpy, sys, os, json, math, glob; from mathutils import Vector, Matrix; import numpy as np
OUT, SIDE, DIR = sys.argv[sys.argv.index('--') + 1:]; HERE = os.path.dirname(os.path.abspath(__file__)); S = bpy.context.scene; COL = S.collection
P = json.load(open(HERE + '/layout.json')); SPEC = json.load(open(os.environ.get('ASSETS', HERE + '/../assets.json')))['assets']; S.render.fps = 30
TURN = {'cmp-shield': -90, 'cmp-mace': -90}   # assetwright made these two facing sideways; this shows their broad side
def bring(name):
    old = set(bpy.data.objects); acts = set(bpy.data.actions)
    if SIDE == 'code':
        with bpy.data.libraries.load(f'{DIR}/{name}.blend') as (a, b): b.objects = a.objects; b.actions = a.actions
        for o in b.objects: COL.objects.link(o)
    else:
        f = next((f'{DIR}/{name}/{k}.glb' for k in ('character', 'creature', 'prop') if os.path.exists(f'{DIR}/{name}/{k}.glb')), None)
        if not f: print('MISSING', name, flush=True); return None
        bpy.ops.import_scene.gltf(filepath=f)
    new = [o for o in bpy.data.objects if o not in old]
    for o in [o for o in new if o.name.startswith('Icosphere')]: new.remove(o); bpy.data.objects.remove(o)
    r = bpy.data.objects.new(name + ' place', None); COL.objects.link(r)
    t = bpy.data.objects.new(name + ' turn', None); COL.objects.link(t); t.parent = r; t.rotation_euler = (0, 0, math.radians(TURN.get(name, 0) if SIDE != 'code' else 0))
    for o in new:
        if o.parent is None: o.parent = t
    return dict(root=r, objs=new, arm=next((o for o in new if o.type == 'ARMATURE'), None), acts={a.name.split('|')[-1].split('.')[0]: a for a in bpy.data.actions if a not in acts})
def box(objs):
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for o in objs:
        if o.type != 'MESH': continue
        e = o.evaluated_get(dg); m = e.to_mesh(); v = np.empty(len(m.vertices) * 3, np.float32); m.vertices.foreach_get('co', v); M = np.array(o.matrix_world); v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0)); e.to_mesh_clear()
    return lo, hi
A = {a['name']: bring(a['name']) for a in SPEC}
def play(q, order, start=0, end=400):
    """Clips one after another, each at its own speed, until the end."""
    ad = q['arm'].animation_data_create(); ad.action = None; [ad.nla_tracks.remove(t) for t in list(ad.nla_tracks)]; f, i, tr = start, 0, [ad.nla_tracks.new(), ad.nla_tracks.new()]
    while f < end:
        a = q['acts'].get(order[i % len(order)]); L = round(a.frame_range[1] - a.frame_range[0]); s = tr[i % 2].strips.new(f'{a.name} {i}', round(f), a)
        if a.slots: s.action_slot = a.slots[0]
        s.frame_end = round(f) + L; s.extrapolation = 'NOTHING' if i else 'HOLD_FORWARD'; s.blend_in = 6 if i else 0; f += L - 6; i += 1
S.frame_set(0)
for n, order in (('cmp-skeleton-soldier', ['idle', 'sword_attack']), ('cmp-executioner', ['walk'])):
    if A[n] and A[n]['arm']: play(A[n], order)
S.frame_set(0)
for n, q in A.items():                                                       # stand each asset on its spot, by the middle of its footprint
    if not q or n == 'note' or 'at' not in P[n]: continue
    lo, hi = box(q['objs']); x, y = P[n]['at']; R = Matrix.Rotation(math.radians(P[n]['face']), 4, 'Z'); c = Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2])); q['root'].matrix_world = Matrix.Translation((x, y, 0)) @ R @ Matrix.Translation(-c)
bpy.context.view_layer.update()
def hold(n, bone, along, axis, front, grip, off=(0, 0, 0)):
    """The same hold on both sides: a set world direction at the first frame, then it follows the hand bone."""
    q, w = A[n], A[P[n]['held_by']]
    if not q or not w: return
    a = w['arm']; b = a.pose.bones[bone]; M = a.matrix_world; h, t = M @ b.head, M @ b.tail; d = (t - h).normalized(); lo, hi = box(q['objs']); c = Vector((lo + hi) / 2); g = Vector((c.x, c.y, lo[2] + grip)) if grip is not None else Vector((c.x, hi[1], c.z))
    z = Vector(axis).normalized(); y = -Vector(front); y = (y - z * y.dot(z)).normalized(); x = y.cross(z); R = Matrix((x, y, z)).transposed().to_4x4(); R = w['root'].matrix_world.to_quaternion().to_matrix().to_4x4() @ R; at = h + d * along + w['root'].matrix_world.to_quaternion() @ Vector(off); W = Matrix.Translation(at) @ R @ Matrix.Translation(-g)
    r = q['root']; r.parent = a; r.parent_type = 'BONE'; r.parent_bone = bone; bpy.context.view_layer.update(); r.matrix_world = W
hold('cmp-mace', 'hand.R', .085, (-.12, -.72, .68), (0, -1, 0), .15)
hold('cmp-shield', 'hand.L', .05, (0, .05, 1), (.25, -1, 0), None, (.02, -.055, .06))
def ground(n, last=240, step=3):
    """Keep the lowest point of a character on the floor, on both sides. What it corrects is printed, because it hides a fault."""
    q = A[n]
    if not q or not q['arm']: return
    lowest = [o for o in q['objs'] if o.type == 'MESH' and box([o])[0][2] < .12]; r = q['root']; z0 = r.location.z; got = []
    for f in range(0, last + 1, step): S.frame_set(f); got.append((f, float(box(lowest)[0][2])))
    for f, z in got: r.location.z = z0 - z; r.keyframe_insert('location', index=2, frame=f)
    print('GROUND', n, 'floats up to', round(max(z for _, z in got) * 100, 1), 'cm, sinks up to', round(-min(z for _, z in got) * 100, 1), 'cm', flush=True)
[ground(n) for n in ('cmp-skeleton-soldier', 'cmp-executioner')]; S.frame_set(0)
for i in bpy.data.images:
    if i.filepath and not i.packed_file and i.has_data: i.pack()
bpy.ops.wm.save_as_mainfile(filepath=OUT); print('SCENE', SIDE, sum(1 for q in A.values() if q), 'assets', flush=True)
