"""blender -b --factory-startup --python-exit-code 1 -P code_assets.py -- outdir name [name ...]
The ten assets of the comparison, made only from code. Each is built facing the camera (-y), at its real height, on the floor.
Characters get their own skeleton, skinning and three clips; the rat gets a skeleton and skinning."""
import bpy, sys, os, json, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "../scene")); bpy.ops.wm.read_factory_settings(use_empty=True)
from kit import *
from mathutils import Quaternion
OUT, *NAMES = sys.argv[sys.argv.index("--") + 1:]; os.makedirs(OUT, exist_ok=True)
X, Y, Z = V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)
unit = lambda a: a / np.linalg.norm(a)

# ---------- materials
BONE = material("bone", (.20, .15, .09), (.50, .41, .27), 9, rough=.75, bump=.45, fine=80, dirt=(.05, .035, .02), dirty=.7)
RUST = material("rusted iron", (.055, .045, .04), (.25, .125, .06), 6, rough=.6, bump=.55, fine=55, metal=.55, dirty=.35, dirt=(.10, .04, .015))
IRON = material("iron", (.05, .046, .044), (.17, .14, .12), 8, rough=.5, bump=.4, fine=60, metal=.8, dirty=.4, dirt=(.09, .04, .02))
LEATHER = material("leather", (.045, .025, .014), (.17, .09, .045), 7, rough=.62, bump=.5, fine=90, dirty=.5)
APRON = material("stained leather", (.07, .04, .025), (.21, .125, .07), 4, rough=.7, bump=.5, fine=80, dirt=(.045, .010, .006), dirty=.85)
SACK = material("sackcloth", (.15, .11, .065), (.36, .28, .175), 6, rough=.95, bump=.6, fine=150, dirty=.55)
CLOTH = material("bandage", (.18, .13, .08), (.46, .37, .24), 14, rough=.95, bump=.4, fine=160, own="strip", dirty=.5, wear=.7)
TROUSER = material("trousers", (.035, .030, .025), (.11, .09, .07), 6, rough=.95, bump=.5, fine=120, dirty=.4)
FLESH = material("dead flesh", (.16, .13, .095), (.36, .29, .21), 5, rough=.6, bump=.45, fine=70, dirt=(.10, .035, .025), dirty=.6)
STONE = material("carved stone", (.13, .125, .115), (.36, .345, .31), 3.2, rough=.88, bump=.7, fine=34, dirt=(.05, .055, .035), dirty=.7)
WOOD = material("cart wood", (.055, .035, .02), (.23, .145, .08), 6, (1, 1, .10), .8, .6, 55, dirty=.45)
CLAY = material("clay", (.17, .085, .045), (.40, .215, .12), 2.6, rough=.7, bump=.35, fine=45, dirty=.6)
FUR = material("fur", (.025, .018, .013), (.13, .09, .06), 9, rough=.9, bump=.6, fine=120, dirty=.3)
NAKED = material("bare skin", (.20, .10, .075), (.40, .24, .18), 9, rough=.55, bump=.4, fine=110, dirty=.5)
TOOTH = material("tooth", (.38, .28, .11), (.58, .47, .24), 25, rough=.4, bump=.1, dirty=.35, wear=0)
def plain(name, col, rough=.3, glow=None):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough
    if glow: b.inputs["Emission Color"].default_value = (*glow[:3], 1); b.inputs["Emission Strength"].default_value = glow[3]
    return m
EYE_ = plain("eye", (.012, .008, .006), .12)
def ringmail():
    """Small overlapping rings, as relief."""
    m = material("chainmail", (.05, .045, .04), (.20, .165, .135), 9, rough=.45, bump=0, fine=60, metal=.85, dirty=.5, dirt=(.10, .045, .02)); t = m.node_tree; N, L = t.nodes.new, t.links.new; c = N("ShaderNodeTexCoord"); v = N("ShaderNodeTexVoronoi"); v.feature = "DISTANCE_TO_EDGE"; v.inputs["Scale"].default_value = 95; v.inputs["Randomness"].default_value = .22; L(c.outputs["Object"], v.inputs["Vector"]); r = N("ShaderNodeMapRange"); r.inputs[2].default_value = .22; L(v.outputs[0], r.inputs[0]); b = N("ShaderNodeBump"); b.inputs["Strength"].default_value = 1; b.inputs["Distance"].default_value = .006; L(r.outputs[0], b.inputs["Height"]); s = t.nodes["Principled BSDF"]; L(b.outputs[0], s.inputs["Normal"]); q = s.inputs["Base Color"].links[0].from_socket; x = N("ShaderNodeMix"); x.data_type = "RGBA"; x.blend_type = "MULTIPLY"; x.inputs[0].default_value = .85; L(q, x.inputs[6]); L(r.outputs[0], x.inputs[7]); L(x.outputs[2], s.inputs["Base Color"]); return m

# ---------- helpers
def rough(o, *layers):
    v, n = co(o), nor(o); d = sum(a * f(v) for a, f in layers); move(o, v + n * d[:, None]); return o
def trim(o, keep):
    """Drop the faces outside the kept points: torn cloth and cut plates."""
    b = bmesh.new(); b.from_mesh(o.data); b.verts.ensure_lookup_table(); bmesh.ops.delete(b, geom=[v for v, k in zip(b.verts, keep) if not k], context="VERTS"); b.to_mesh(o.data); b.free(); return o
def largest(o):
    """Keep only the biggest connected piece."""
    b = bmesh.new(); b.from_mesh(o.data); seen, best = set(), []
    for v in b.verts:
        if v in seen: continue
        seen.add(v); part, todo = [v], [v]
        while todo:
            for e in todo.pop().link_edges:
                for w in e.verts:
                    if w not in seen: seen.add(w); part.append(w); todo.append(w)
        if len(part) > len(best): best = part
    keep = set(best); bmesh.ops.delete(b, geom=[v for v in b.verts if v not in keep], context="VERTS"); b.to_mesh(o.data); b.free(); return o
def thicken(o, t):
    m = o.modifiers.new("t", "SOLIDIFY"); m.thickness = t; m.offset = 0; me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); o.modifiers.clear(); o.data = me; return o
def place(o, at=(0, 0, 0), turn=(0, 0, 0), s=1.0):
    R = np.array(Matrix.Rotation(turn[2], 3, "Z") @ Matrix.Rotation(turn[1], 3, "Y") @ Matrix.Rotation(turn[0], 3, "X")); move(o, (co(o) * s) @ R.T + V(*at)); return o
def tube(name, pts, rad, mat, seg=14, sub=8):
    """A smooth round rod through the points."""
    P = [V(*p) for p in pts]; P = [2 * P[0] - P[1]] + P + [2 * P[-1] - P[-2]]; rad = [rad] * len(pts) if np.isscalar(rad) else list(rad); c, r = [], []
    for i in range(1, len(P) - 2):
        for t in np.linspace(0, 1, sub, endpoint=i == len(P) - 3): a, b, d, e = P[i - 1:i + 3]; c.append(.5 * (2 * b + (d - a) * t + (2 * a - 5 * b + 4 * d - e) * t ** 2 + (3 * b - a - 3 * d + e) * t ** 3)); r.append(rad[i - 1] * (1 - t) + rad[i] * t)
    c, r = np.array(c), np.array(r); T = np.gradient(c, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); s = unit(np.cross(T[0], V(.31, .2, .93))); v = []
    for k in range(len(c)): s = unit(s - T[k] * (s @ T[k])); u = np.cross(T[k], s); a = np.linspace(0, 2 * math.pi, seg + 1)[:-1]; v.append(c[k] + r[k] * (np.cos(a)[:, None] * s + np.sin(a)[:, None] * u))
    n = len(c); i = np.arange(n * seg).reshape(n, seg); j = np.roll(i, -1, 1); o = mesh(name, np.concatenate(v), np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4), mat); b = bmesh.new(); b.from_mesh(o.data); b.verts.ensure_lookup_table(); b.faces.new([b.verts[q] for q in i[0][::-1]]); b.faces.new([b.verts[q] for q in i[-1]]); b.to_mesh(o.data); b.free(); return o
def spike(name, a, b, r, mat, bend=(0, 0, 0)): a, b = V(*a), V(*b); return tube(name, [a, (a + b) / 2 + V(*bend), b], [r, r * .62, r * .05], mat, 10, 7)
def stud(at, r, mat, flat=1.0): d, f = ball(2); return mesh("stud", d * V(r, r, r * flat) + V(*at), f, mat)
def wrap(o, a, b, W=.045, seed=1, lift=.006, slant=1):
    """Turns of bandage round one limb."""
    a, b = V(*a), V(*b); v, n = co(o), nor(o); u = unit(b - a); t = (v - a) @ u; r = v - a - t[:, None] * u; e1 = unit(np.cross(u, V(.2, 1, .1))); e2 = np.cross(u, e1); q = t / W + slant * np.arctan2(r @ e2, r @ e1) / (2 * math.pi) + .55 * noise(v * 9, seed) + .15 * noise(v * 28, seed + 1); i = np.floor(q); f = q - i; h = (np.sin(i * 127.1 + seed * 74.7) * 43758.5) % 1; move(o, v + n * (lift * smooth(f, 0, .06) * (1.1 - .7 * f) * (.7 + .5 * h) + .0012 * noise(v * 80, 3))[:, None]); attr(o, "strip", np.clip(.30 + .60 * h - .5 * (f > .93) - .35 * (f < .05), 0, 1)); return o
def skull(M, h, s=1.0, teeth=True):
    """Cut into a solid: cranium, sockets, nose, cheeks, jaw and teeth, looking towards -y."""
    e = lambda c, r, k, cut=False: M.egg(h + V(*c) * s, V(*r) * s, k * s, cut); b = lambda p, q, r0, r1, k, cut=False: M.bone(h + V(*p) * s, h + V(*q) * s, r0 * s, r1 * s, k * s, cut)
    e((0, .018, .035), (.073, .092, .080), .02); e((0, -.030, -.030), (.047, .050, .052), .025); e((0, -.050, .040), (.055, .035, .040), .02)
    for q in (-1, 1): b((q * .012, -.082, .022), (q * .052, -.062, .026), .009, .009, .008); e((q * .050, -.052, -.016), (.016, .020, .011), .010); b((q * .058, -.045, -.014), (q * .066, .01, -.004), .0075, .006, .006); e((q * .029, -.084, .000), (.0205, .032, .0175), .005, True); e((q * .062, -.012, -.040), (.018, .032, .026), .008, True); b((q * .056, .004, -.040), (q * .047, -.012, -.090), .012, .012, .008); b((q * .047, -.012, -.090), (q * .018, -.070, -.104), .0125, .0125, .008)
    b((-.018, -.070, -.104), (.018, -.070, -.104), .013, .013, .008); e((0, -.092, -.026), (.0095, .022, .0155), .004, True); b((0, -.080, .012), (0, -.090, -.008), .0065, .007, .005); b((-.026, -.062, -.052), (.026, -.062, -.052), .014, .014, .010); e((0, -.05, -.078), (.030, .050, .010), .006, True)
    if teeth:
        for i in range(8):
            x = (i - 3.5) * .0074; y = -.077 + abs(x) ** 1.6 * 2.6
            b((x, y, -.056), (x, y - .001, -.071), .0040, .0033, .0008); b((x, y + .003, -.098), (x, y + .002, -.083), .0038, .0031, .0008)
def finger_set(M, w, d, side, up, out, L=1.0, r=.0085, k=.004, curl=.22, spread=.10):
    """Four fingers and a thumb from a wrist w, pointing along d."""
    pm = w + d * .078 * L
    for q in range(4):
        b = pm + side * (.026 - .0175 * q) * L * out; M.bone(w + d * .012 * L, b, r * 1.05, r * 1.0, k * 2); g, dr = b, d + side * out * (.10 - .07 * q) * spread * 10
        for n_, (l, f) in enumerate(((.043, 1.0), (.029, .9), (.023, .78))): dr = unit(dr - up * curl); e = g + dr * l * L * (1 - .1 * abs(q - 1.3)); M.bone(g, e, r * f, r * f * .86, k * .6); M.egg(e, (r * f * 1.12,) * 3, k * .6); g = e
    g, dr = w + d * .022 * L + side * out * .020 * L, unit(d + side * out * .9 - up * .2)
    for l, f in ((.040, 1.15), (.030, 1.0), (.024, .85)): e = g + dr * l * L; M.bone(g, e, r * f, r * f * .9, k); g = e; dr = unit(dr + d * .45)

# ---------- skeletons, skinning, clips
def rig(name, joints, parts, stiff=False):
    """joints: bone -> (parent, head, tail). Points follow the nearest bones; stiff parts follow one bone each."""
    d = bpy.data.armatures.new(name + " rig"); A = bpy.data.objects.new(name + " rig", d); COL.objects.link(A); bpy.context.view_layer.objects.active = A; bpy.ops.object.mode_set(mode="EDIT")
    for b, (p, h, t) in joints.items(): e = d.edit_bones.new(b); e.head, e.tail = Vector(h), Vector(t); e.parent = d.edit_bones[p] if p else None
    bpy.ops.object.mode_set(mode="OBJECT"); names = list(joints); H = np.array([joints[b][1] for b in names], float); T = np.array([joints[b][2] for b in names], float)
    for o in parts:
        only = o.get("bones"); only = json.loads(only) if only else None; v = co(o); U = T - H; q = np.clip(((v[:, None] - H) * U).sum(2) / (U * U).sum(1), 0, 1); D = np.linalg.norm(v[:, None] - H - q[..., None] * U, axis=2)
        if only: D[:, [i for i, b in enumerate(names) if b not in only]] = 9
        w = 1 / (D + .004) ** (14 if stiff and not o.get("soft") else 6); w[w < w.max(1, keepdims=True) * .02] = 0; w /= w.sum(1, keepdims=True); g = [o.vertex_groups.new(name=b) for b in names]
        for i, b in enumerate(names):
            nz = np.nonzero(w[:, i] > .003)[0]; lv = np.round(w[nz, i] * 50).astype(int)
            for l in np.unique(lv): l and g[i].add(nz[lv == l].tolist(), l / 50, "REPLACE")
        m = o.modifiers.new("rig", "ARMATURE"); m.object = A; o.parent = A
    return A
def turn_to(a, b): return Vector(a).normalized().rotation_difference(Vector(b).normalized())
def clip(A, name, keys, last, loop, fps=30):
    """keys: frame -> {bone: direction, 'move': (x, y, z)}. Directions are in the world; bones left out follow their parent."""
    act = bpy.data.actions.new(name); A.animation_data_create(); A.animation_data.action = act; act.use_fake_user = True; order = list(A.data.bones); fr = sorted(keys); full = {}
    for f in fr:
        rot, base = {}, {}
        for b in order:
            pr = rot[b.parent.name] if b.parent else Quaternion(); rest = (b.tail_local - b.head_local).normalized(); want = keys[f].get(b.name); rot[b.name] = (turn_to(pr @ rest, Vector(want)) @ pr) if want is not None else pr.copy(); R0 = b.matrix_local.to_quaternion(); base[b.name] = R0.inverted() @ pr.inverted() @ rot[b.name] @ R0
        full[f] = base
    prev = {}
    for f in range(0, last + 1):
        i = max(k for k in range(len(fr)) if fr[k] <= f); j = min(i + 1, len(fr) - 1); t = 0 if i == j else (f - fr[i]) / (fr[j] - fr[i]); t = t * t * (3 - 2 * t)
        for b in order:
            q = full[fr[i]][b.name].slerp(full[fr[j]][b.name], t); p = A.pose.bones[b.name]; p.rotation_mode = "QUATERNION"
            if b.name in prev and prev[b.name].dot(q) < 0: q.negate()
            prev[b.name] = q; p.rotation_quaternion = q; p.keyframe_insert("rotation_quaternion", frame=f)
            if not b.parent: m = Vector(keys[fr[i]].get("move", (0, 0, 0))).lerp(Vector(keys[fr[j]].get("move", (0, 0, 0))), t); p.location = b.matrix_local.to_3x3().inverted() @ m; p.keyframe_insert("location", frame=f)
    act["loop"] = loop
def human(J):
    """Bones from a table of joints."""
    B = {"hips": (None, J["pel"], J["waist"]), "spine": ("hips", J["waist"], J["chest"]), "chest": ("spine", J["chest"], J["neck"]), "neck": ("chest", J["neck"], J["head"]), "head": ("neck", J["head"], J["top"])}
    for s in "LR": B |= {f"shoulder.{s}": ("chest", J["neck"] * .8 + J["chest"] * .2, J["sh" + s]), f"arm.{s}": (f"shoulder.{s}", J["sh" + s], J["el" + s]), f"forearm.{s}": (f"arm.{s}", J["el" + s], J["wr" + s]), f"hand.{s}": (f"forearm.{s}", J["wr" + s], J["ha" + s]), f"thigh.{s}": ("hips", J["hi" + s], J["kn" + s]), f"shin.{s}": (f"thigh.{s}", J["kn" + s], J["an" + s]), f"foot.{s}": (f"shin.{s}", J["an" + s], J["to" + s])}
    return B
def human_clips(A, heavy=1.0):
    """Idle, walk and an overhead blow. L is the side at +x."""
    st = {"hips": (0, .02, 1), "spine": (0, -.06, 1), "chest": (0, -.10, 1), "neck": (0, -.25, 1), "head": (0, -.10, 1), "arm.R": (-.42, -.18, -1), "forearm.R": (-.28, -.75, -.42), "hand.R": (-.18, -.95, -.15), "arm.L": (.42, -.20, -1), "forearm.L": (.02, -.85, -.10), "hand.L": (-.1, -.95, -.05), "thigh.R": (-.13, -.10, -1), "shin.R": (-.06, .10, -1), "foot.R": (-.25, -1, -.32), "thigh.L": (.13, -.06, -1), "shin.L": (.06, .10, -1), "foot.L": (.25, -1, -.32), "move": (0, 0, -.012)}
    mix = lambda **k: st | {a.replace("_", "."): b for a, b in k.items()}
    clip(A, "idle", {0: st, 30: mix(chest=(.02, -.15, 1), head=(.05, -.04, 1), arm_R=(-.46, -.20, -1), forearm_R=(-.30, -.75, -.36), arm_L=(.45, -.22, -1), move=(0, 0, -.024)), 60: st}, 60, True)
    f = lambda s, o: {"thigh." + s: (0, -.52, -1), "shin." + s: (0, -.02, -1), "foot." + s: (0, -1, -.12), "thigh." + o: (0, .34, -1), "shin." + o: (0, .72, -1), "foot." + o: (0, -.62, -1)}; g = lambda s, o: {"thigh." + s: (0, -.04, -1), "shin." + s: (0, .08, -1), "foot." + s: (0, -1, -.32), "thigh." + o: (0, -.36, -1), "shin." + o: (0, .75, -1), "foot." + o: (0, -.8, -.6)}
    sw = lambda s: {"arm.R": (-.30, -.25 + .32 * s, -1), "forearm.R": (-.15, -.65 + .2 * s, -.7), "arm.L": (.30, -.25 - .20 * s, -1), "chest": (.05 * s, -.14, 1)}; w = int(16 * heavy)
    clip(A, "walk", {0: st | f("L", "R") | sw(-1) | {"move": (0, 0, -.055)}, w // 2: st | g("L", "R") | sw(0) | {"move": (.015, 0, -.005)}, w: st | f("R", "L") | sw(1) | {"move": (0, 0, -.055)}, w + w // 2: st | g("R", "L") | sw(0) | {"move": (-.015, 0, -.005)}, 2 * w: st | f("L", "R") | sw(-1) | {"move": (0, 0, -.055)}}, 2 * w, True)
    up = mix(spine=(.03, .10, 1), chest=(.06, .20, 1), head=(0, -.12, 1), arm_R=(-.55, .10, .95), forearm_R=(-.05, .45, .9), hand_R=(.05, .75, .6), arm_L=(.45, -.6, -.6), forearm_L=(-.25, -.9, .15), thigh_R=(-.12, .18, -1), shin_R=(-.05, .25, -1), thigh_L=(.13, -.30, -1), shin_L=(.05, .12, -1), move=(0, .05, -.02))
    dn = mix(spine=(-.03, -.38, 1), chest=(-.05, -.62, 1), neck=(0, -.5, 1), head=(0, -.25, 1), arm_R=(-.05, -1, -.45), forearm_R=(.05, -.85, -.75), hand_R=(.05, -.7, -.9), arm_L=(.6, .15, -.8), forearm_L=(.4, -.5, -.5), thigh_L=(.10, -.75, -1), shin_L=(.04, .10, -1), foot_L=(.1, -1, -.25), thigh_R=(-.12, .42, -1), shin_R=(-.05, .55, -1), foot_R=(-.15, -.8, -.7), move=(0, -.16, -.13)); h = heavy
    clip(A, "sword_attack", {0: st, int(16 * h): up, int(24 * h): up, int(28 * h): dn, int(40 * h): dn, int(56 * h): st}, int(56 * h), False)

# ---------- the ten assets
def skeleton_soldier():
    J = {k: V(*q) for k, q in dict(pel=(0, .02, .93), waist=(0, .03, 1.06), chest=(0, .035, 1.22), neck=(0, .02, 1.46), head=(0, -.005, 1.555), top=(0, 0, 1.74), shL=(.175, .02, 1.40), elL=(.345, .035, 1.175), wrL=(.485, -.01, .965), haL=(.55, -.03, .86), hiL=(.085, .02, .90), knL=(.115, 0, .50), anL=(.125, .035, .10), toL=(.145, -.16, .04)).items()}; J |= {k[:-1] + "R": q * V(-1, 1, 1) for k, q in list(J.items()) if k.endswith("L")}
    M = Solid((-.72, -.27, .02), (.72, .27, 1.80), .0036); b, e = M.bone, M.egg; skull(M, V(0, -.012, 1.635), 1.02)
    for i in range(17):                                                             # spine
        t = i / 16; p = V(0, .035 + .035 * math.sin(t * 5.2), .955 + .625 * t); w = .021 - .006 * t; e(p, (w * 1.25, w, w * .72), .004); b(p, p + V(0, .040 - .012 * t, -.012), .0065, .004, .004); [b(p, p + V(s * .036, .014, .002), .0065, .004, .004) for s in (-1, 1)]
    for i in range(10):                                                             # ribs
        t = i / 9; z = 1.405 - .245 * t; w = .082 + .062 * math.sin(min(1, .25 + t * .95) * math.pi * .72); dp = .085 + .035 * math.sin(t * 2.4); end = 1.0 if i < 7 else 1.0 - .13 * (i - 6); a = np.linspace(.12, end, 13)
        for s in (-1, 1):
            c = [V(s * w * math.sin(q * math.pi * .96), .045 - .005 + .055 * math.cos(q * math.pi) - dp * (1 - math.cos(q * math.pi)) * .42, z + .03 * math.cos(q * math.pi) - .075 * q + (.030 * smooth(np.array(q), .72, 1) if i < 7 else 0)) for q in a]
            for p, q in zip(c, c[1:]): b(p, q, .0072, .0072, .002)
    b((0, -.082, 1.375), (0, -.100, 1.20), .017, .014, .01); [b((s * .012, -.075, 1.405), (s * .165, .0, 1.425), .0095, .0105, .006) for s in (-1, 1)]
    for s in (-1, 1): e((s * .115, .095, 1.33), (.048, .010, .075), .008); e((s * .082, .030, .965), (.070, .042, .060), .016); e((s * .083, -.018, .975), (.044, .038, .040), .012, True); b((s * .035, -.02, .885), (s * .008, -.045, .895), .016, .014, .010)
    e((0, .06, .945), (.045, .022, .055), .015)
    for q, s in (("L", 1), ("R", -1)):
        sh, el, wr, hi, kn, an = (J[k + q] for k in ("sh", "el", "wr", "hi", "kn", "an")); e(sh, (.024,) * 3, .008); b(sh, el, .0135, .0125, .006); e(el, (.022, .018, .018), .008); u = unit(np.cross(wr - el, Y)); [b(el + u * k * .009, wr + u * k * .013, .0085, .0080, .002) for k in (-1, 1)]; e(wr, (.018, .014, .014), .006); d = unit(wr - el); finger_set(M, wr, d, Y, X * s, -1, .95, .0078, .003, .62)
        e(hi + V(s * .012, 0, .01), (.027,) * 3, .008); b(hi + V(s * .035, 0, -.02), kn + V(0, 0, .02), .0165, .0165, .010); [e(kn + V(k * .019, 0, .016), (.021, .024, .022), .008) for k in (-1, 1)]; e(kn + V(0, -.028, .012), (.018, .011, .021), .003); e(kn - V(0, 0, .018), (.032, .024, .018), .008); b(kn - V(0, 0, .02), an, .0155, .0125, .006); b(kn + V(s * .028, .012, -.03), an + V(s * .020, .008, .02), .0075, .0075, .004)
    bones = rough(M.skin("bones", BONE), (.0011, lambda v: noise(v * 60, 1)), (.0016, lambda v: -smooth(ridged(v * 24, 2, 3), .55, .72)))
    S_ = lambda f, lo, hi, step, mat, name: (lambda q: (f(q), q.skin(name, mat))[1])(Solid(lo, hi, step))
    def shirt(q):                                                                   # torn mail over the shoulders, and a skirt of it
        q.egg((0, .015, 1.335), (.172, .128, .165), .05); q.bone((-.17, .02, 1.40), (.17, .02, 1.40), .062, .062, .04)
        for s in "LR": q.bone(J["sh" + s], J["sh" + s] * .45 + J["el" + s] * .55, .064, .062, .03)
    mail = S_(shirt, (-.45, -.25, 1.05), (.45, .28, 1.58), .006, ringmail(), "mail"); v = co(mail); r = np.hypot(v[:, 0], v[:, 1] - .01); tear = .055 * noise(v * 9, 2) + .03 * noise(v * 26, 3); ax = np.abs(v[:, 0]); keep = (v[:, 2] > 1.27 + tear - .10 * (v[:, 1] > .0)) & ~((r < .072) & (v[:, 2] > 1.40)) & ~((ax > .20) & (v[:, 2] < 1.285 + tear * .6)) & ~((v[:, 1] < -.02) & (ax < .085 + tear) & (v[:, 2] < 1.385)); trim(rough(mail, (.006, lambda v: fbm(v * 11, 3, 5))), keep); thicken(mail, .006)
    a, z = np.meshgrid(np.linspace(0, 2 * math.pi, 241)[:-1], np.linspace(0, 1, 60));
    def skirt(name, mat, top, low, w0, w1, seed, wob=.012, tear=.06):
        p = np.stack([np.cos(a), np.sin(a), z * 2 + seed], -1).reshape(-1, 3); w = (w0 + (w1 - w0) * z).ravel() + wob * (np.sin(a * 9 + seed + 1.5 * noise(p, 1).reshape(a.shape)) * z).ravel(); zz = top + (low - top) * z.ravel(); i = np.arange(a.size).reshape(a.shape); j = np.roll(i, -1, 1); o = mesh(name, np.stack([w * np.cos(a).ravel(), .02 + w * .78 * np.sin(a).ravel(), zz], 1), np.stack([i[:-1], i[1:], j[1:], j[:-1]], -1).reshape(-1, 4), mat); return thicken(trim(o, z.ravel() < .80 + 3 * tear * noise(p * V(3, 3, .8), 4) + tear * 1.5 * noise(p * V(9, 9, 1), 5)), .005)
    sk = skirt("mail skirt", ringmail(), 1.02, .62, .130, .200, 1); cl = skirt("cloth skirt", SACK, 1.0, .55, .120, .182, 7, .016, .09)
    belt = lathe("belt", [-.036, -.036, .036, .036], [.128, .141, .141, .128], LEATHER, (0, 0, 0), 180, lambda A, Zz: .004 * np.sin(A * 3 + 1)); place(rough(belt, (.003, lambda v: noise(v * 30, 2)))); v = co(belt); move(belt, v * V(1.02, .84, 1) + V(0, .02, 1.02)); buckle = tube("buckle", [(-.032, -.106, .99), (.032, -.106, .99), (.032, -.106, 1.05), (-.032, -.106, 1.05), (-.032, -.106, .99)], .006, IRON, 10, 3)
    def helm(q): q.egg((0, .008, 1.690), (.104, .124, .105), .02)
    h = S_(helm, (-.14, -.15, 1.55), (.14, .16, 1.82), .0036, RUST, "helmet"); v = co(h); front = (v[:, 1] < -.045); trim(rough(h, (.0045, lambda v: fbm(v * 14, 3, 4)), (-.012, lambda v: smooth(noise(v * 9 + 3, 6), .34, .6))), (v[:, 2] > 1.700) | (~front & (v[:, 2] > 1.585 + .012 * noise(v * 20, 2)))); thicken(h, .006)
    t = np.linspace(-1.15, 1.15, 9); brow = tube("helmet rim", [(.107 * math.sin(q), .006 - .127 * math.cos(q), 1.703) for q in t], .0075, RUST, 10, 6); crest = tube("helmet ridge", [(0, .008 - .127 * math.cos(q), 1.69 + .108 * math.sin(q)) for q in np.linspace(.0, 2.6, 9)], .0065, RUST, 8, 6); nasal = block("nasal", (0, -.128, 1.668), (.017, .006, .072), RUST, (.06, 0, 0), .001, 1, 4); rv = [stud((.110 * math.sin(q), .006 - .131 * math.cos(q), 1.716), .0055, IRON) for q in np.linspace(-1.1, 1.1, 7)]
    legs = []
    for q, s in (("L", 1), ("R", -1)):
        kn, an, to = J["kn" + q], J["an" + q], J["to" + q]
        g = S_(lambda m: (m.bone(kn - V(0, .0, .035), an + V(0, 0, .10), .052, .044, .01), m.egg(kn + V(0, -.012, .005), (.054, .052, .055), .02)), kn + V(-.1, -.1, -.40), kn + V(.1, .1, .1), .004, IRON, "greave"); v = co(g); trim(rough(g, (.004, lambda v: fbm(v * 14, 3, 7)), (.010, lambda v, x=kn[0]: np.exp(-((v[:, 0] - x) / .009) ** 2) * (v[:, 1] < 0)), (.011, lambda v, z=kn[2]: smooth(v[:, 2], z - .052, z - .046)), (.007, lambda v, z=kn[2]: np.exp(-((v[:, 2] - z + .30) / .008) ** 2)), (-.010, lambda v: smooth(noise(v * 11 + 1, 9), .32, .55))), v[:, 1] < kn[1] + .016 + .012 * noise(v * 18, 2)); thicken(g, .005); g["bones"] = json.dumps(["shin." + q])
        B = S_(lambda m: (m.bone(an + V(0, .01, .14), an + V(0, .01, -.01), .054, .050, .02), m.egg(an + V(0, .025, -.045), (.047, .058, .045), .02), m.bone(an + V(0, -.01, -.035), to + V(0, -.02, .012), .046, .038, .03), m.egg(to + V(0, -.025, .004), (.053, .062, .042), .02), m.box((an[0] * .5 + to[0] * .5, -.065, .013), (.047, .122, .013), .012, .010)), an + V(-.12, -.32, -.10), an + V(.12, .12, .19), .0042, LEATHER, "boot"); v = co(B); fold = lambda v, z0=an[2]: np.sin((v[:, 2] - z0) * 150 + 3 * noise(v * 12, 3)) * smooth(v[:, 2], z0 - .01, z0 + .05); rough(B, (.0035, fold), (.003, lambda v: fbm(v * 20, 3, 2))); v = co(B); v[:, 2] = np.maximum(v[:, 2], .004); move(B, v); B["bones"] = json.dumps(["shin." + q, "foot." + q]); st = tube("strap", [an + V(.056 * math.cos(k), .01 + .056 * math.sin(k), .085) for k in np.linspace(0, 2 * math.pi, 13)], .007, LEATHER, 8, 4); st["bones"] = json.dumps(["shin." + q]); legs += [g, B, st]
    for o in [h, brow, crest, nasal, *rv]: o["bones"] = '["head"]'
    for o in (belt, buckle): o["bones"] = '["hips"]'
    for o in (sk, cl): o["bones"] = '["hips","thigh.L","thigh.R"]'; o["soft"] = 1
    mail["bones"] = '["chest","shoulder.L","shoulder.R","arm.L","arm.R"]'; mail["soft"] = 1
    A = rig("skeleton soldier", human(J), [bones, mail, sk, cl, belt, buckle, h, brow, crest, nasal, *rv, *legs], True); human_clips(A)

def executioner():
    J = {k: V(*q) for k, q in dict(pel=(0, .03, 1.08), waist=(0, .03, 1.24), chest=(0, .04, 1.48), neck=(0, .02, 1.80), head=(0, -.02, 1.90), top=(0, -.01, 2.16), shL=(.30, .03, 1.70), elL=(.52, .05, 1.38), wrL=(.70, 0, 1.10), haL=(.785, -.03, .95), hiL=(.135, .03, 1.04), knL=(.180, 0, .58), anL=(.195, .05, .13), toL=(.225, -.20, .05)).items()}; J |= {k[:-1] + "R": q * V(-1, 1, 1) for k, q in list(J.items()) if k.endswith("L")}
    M = Solid((-1.0, -.42, .85), (1.0, .42, 2.0), .0058); b, e = M.bone, M.egg; e((0, .03, 1.18), (.215, .180, .20), .06); e((0, -.02, 1.24), (.200, .185, .18), .08); e((0, .04, 1.50), (.265, .180, .24), .08); b((-.20, .05, 1.72), (.20, .05, 1.72), .105, .105, .08); b((0, .04, 1.72), (0, 0, 1.92), .105, .090, .05)
    for q, s in (("L", 1), ("R", -1)):
        sh, el, wr = J["sh" + q], J["el" + q], J["wr" + q]; e((s * .125, -.105, 1.585), (.130, .070, .085), .035); e(sh + V(s * .01, 0, .0), (.118, .115, .125), .05); b(sh, el, .092, .066, .05); e(sh * .5 + el * .5 + V(0, -.028, 0), (.072, .062, .10), .04); b(el, wr, .068, .044, .03); d = unit(wr - el); e(wr + d * .055, (.052, .036, .062), .03); finger_set(M, wr + d * .02, d, Y, X * s, -1, 1.45, .0170, .006, .24)
    body = rough(M.skin("body", FLESH, 0), (.006, lambda v: fbm(v * 9, 3, 2)), (.0035, lambda v: ridged(v * V(26, 26, 14), 2, 5)), (-.012, lambda v: smooth(ridged(v * V(3.6, 3.6, 6.5) + 4, 1, 8), .57, .64)))
    S_ = lambda f, lo, hi, step, mat, name: (lambda q: (f(q), q.skin(name, mat))[1])(Solid(lo, hi, step)); parts = [body]
    h = S_(lambda q: (q.egg((0, -.015, 1.985), (.128, .145, .172), .04), q.bone((0, 0, 1.90), (0, .02, 1.79), .125, .165, .05), q.egg((0, .02, 1.76), (.185, .150, .055), .04)), (-.24, -.22, 1.66), (.24, .22, 2.20), .0048, SACK, "hood"); v = co(h); holes = np.zeros(len(v), bool)
    for s in (-1, 1): holes |= (((v[:, 0] - s * .050) / .027) ** 2 + ((v[:, 2] - 2.005 - .10 * (v[:, 0] * s - .05)) / .017) ** 2 + .25 * noise(v * 60, 3) < 1) & (v[:, 1] < -.05)
    trim(rough(h, (.005, lambda v: np.sin(np.arctan2(v[:, 1], v[:, 0]) * 9 + 2.5 * noise(v * 7, 2)) * (1 - smooth(v[:, 2], 1.84, 1.93))), (.007, lambda v: fbm(v * 13, 3, 4)), (.004, lambda v: ridged(v * V(20, 20, 8), 2, 6))), ~holes & (v[:, 2] > 1.735 + .022 * noise(v * 14, 5))); thicken(h, .006); parts.append(h); inner = S_(lambda q: q.egg((0, -.005, 1.985), (.112, .124, .155), .01), (-.14, -.15, 1.8), (.14, .15, 2.16), .008, plain("dark", (.006, .004, .004), .9), "in the hood"); parts.append(inner)
    parts += [stud((s * .050, -.122, 2.004), .0095, plain("glow", (.2, .06, .02), .4, (1, .30, .06, 3.0))) for s in (-1, 1)]; rope = tube("hood rope", [(.132 * math.cos(k), .012 + .128 * math.sin(k), 1.865 + .008 * math.sin(3 * k)) for k in np.linspace(0, 2 * math.pi, 17)], .0125, SACK, 10, 6); rough(rope, (.004, lambda v: np.sin(np.arctan2(v[:, 1], v[:, 0]) * 40 + v[:, 2] * 300))); rend = tube("rope end", [(.03, -.120, 1.862), (.045, -.150, 1.80), (.040, -.165, 1.70)], [.012, .010, .008], SACK, 9, 7)
    for o in [h, inner, *parts[-2:], rope, rend]: o["bones"] = '["head"]'
    parts += [rope, rend]
    a, z = np.meshgrid(np.linspace(-1, 1, 150), np.linspace(0, 1, 190)); aa, zz = a.ravel(), z.ravel(); wide = .165 + .115 * smooth(zz, .10, .42) - .015 * zz; Zc = 1.60 - 1.08 * zz; bulge = np.interp(Zc, [.5, .8, 1.0, 1.2, 1.35, 1.5, 1.62], [.16, .175, .195, .225, .222, .218, .205]); p = np.stack([aa * 3, zz * 6, zz * 0], 1); yy = -.012 - bulge * np.sqrt(np.clip(1 - (aa * wide / .345) ** 2, .05, 1)) - .012 + .012 * np.sin(aa * 9 + 2 * noise(p * .7, 1)) * smooth(zz, .4, .8) + .006 * fbm(p * 1.4, 4, 2)
    i = np.arange(a.size).reshape(a.shape); ap = mesh("apron", np.stack([aa * wide, yy, Zc], 1), np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4), APRON); thicken(trim(ap, (zz < .95 + .05 * noise(p * 2.2, 5) + .02 * noise(p * 7, 6)) & (np.abs(aa) < .985 + .03 * noise(p * 3, 8))), .012); ap["bones"] = '["chest","spine","hips","thigh.L","thigh.R"]'; ap["soft"] = 1; parts.append(ap)
    for s in (-1, 1): q = tube("strap", [(s * .135, -.225, 1.585), (s * .160, -.160, 1.70), (s * .165, .02, 1.815), (s * .10, .205, 1.62), (-s * .05, .225, 1.40)], .014, LEATHER, 10, 8); v = co(q); q["bones"] = '["chest"]'; parts.append(q); r = stud((s * .135, -.240, 1.578), .017, IRON, .7); r["bones"] = '["chest"]'; parts.append(r)
    belt = tube("belt", [(.245 * math.cos(k), .02 + .235 * math.sin(k), 1.155) for k in np.linspace(0, 2 * math.pi, 25)], .020, LEATHER, 12, 5); v = co(belt); v[:, 2] = 1.155 + (v[:, 2] - 1.155) * 1.9; move(belt, v); bk = block("buckle", (0, -.232, 1.155), (.085, .018, .075), IRON, (0, 0, 0), .002, 3, 6); [o.__setitem__("bones", '["hips"]') for o in (belt, bk)]; parts += [belt, bk]
    for q, s in (("L", 1), ("R", -1)):
        el, wr, hi, kn, an, to = (J[k + q] for k in ("el", "wr", "hi", "kn", "an", "to")); f = S_(lambda m: (m.bone(el * .82 + wr * .18, wr, .073, .051, .01)), np.minimum(el, wr) - .12, np.maximum(el, wr) + .12, .005, CLOTH, "bandage"); wrap(f, el, wr, .052, 3 + s, .009, s); f["bones"] = json.dumps(["forearm." + q]); parts.append(f)
        t = S_(lambda m: (m.bone(hi, kn, .142, .108, .04), m.bone(kn, an + V(0, 0, .12), .106, .086, .03), m.egg(hi + V(0, .02, .03), (.135, .15, .11), .05)), (min(0, s) * .42 - .02, -.24, .18), (max(0, s) * .42 + .02, .28, 1.22), .0068, TROUSER, "trousers"); rough(t, (.010, lambda v: np.sin(v[:, 2] * 38 + 5 * noise(v * 4, 3)) * (.4 + .6 * noise(v * 3, 4))), (.006, lambda v: fbm(v * 9, 3, 5))); t["bones"] = json.dumps(["hips", "thigh." + q, "shin." + q]); t["soft"] = 1; parts.append(t)
        B = S_(lambda m: (m.bone(an + V(0, .01, .24), an, .092, .080, .03), m.egg(an + V(0, .03, -.05), (.075, .09, .07), .03), m.bone(an + V(0, -.02, -.04), to + V(0, -.02, .02), .072, .062, .05), m.egg(to + V(0, -.02, .01), (.086, .098, .064), .03), m.box((an[0] * .5 + to[0] * .5, -.085, .018), (.076, .170, .018), .016, .012)), an + V(-.18, -.42, -.14), an + V(.18, .18, .36), .006, LEATHER, "boot"); rough(B, (.005, lambda v: np.sin(v[:, 2] * 100 + 3 * noise(v * 9, 3)) * smooth(v[:, 2], .12, .2)), (.005, lambda v: fbm(v * 14, 3, 2))); v = co(B); v[:, 2] = np.maximum(v[:, 2], .004); move(B, v); B["bones"] = json.dumps(["shin." + q, "foot." + q]); parts.append(B)
        for z in (.20, .29): st = tube("boot strap", [an + V(.094 * math.cos(k), .01 + .094 * math.sin(k), z - an[2] + .02) for k in np.linspace(0, 2 * math.pi, 15)], .012, LEATHER, 8, 4); st["bones"] = json.dumps(["shin." + q]); parts.append(st)
    human_clips(rig("executioner", human(J), parts), 1.35)

def crypt_rat():
    M = Solid((-.36, -1.05, -.01), (.36, .72, .95), .0058); b, e = M.bone, M.egg; e((0, .30, .52), (.235, .32, .275), .08); e((0, -.10, .56), (.200, .32, .235), .10); e((0, -.34, .60), (.165, .20, .185), .08); b((0, -.38, .64), (0, -.58, .67), .135, .115, .07); e((0, -.62, .665), (.112, .165, .110), .05); b((0, -.68, .650), (0, -.90, .600), .080, .036, .04); e((0, -.915, .605), (.027, .025, .022), .012); b((0, -.62, .595), (0, -.83, .545), .050, .026, .025); e((0, -.80, .578), (.042, .13, .014), .008, True)
    for s in (-1, 1):
        e((s * .068, -.725, .705), (.027, .032, .026), .012); e((s * .080, -.742, .705), (.0165, .018, .0165), .004, True); b((s * .035, -.72, .655), (s * .055, -.80, .60), .034, .022, .02); e((s * .150, .26, .45), (.115, .19, .20), .06); b((s * .185, .20, .34), (s * .200, .36, .18), .062, .036, .03); b((s * .200, .36, .18), (s * .195, .26, .055), .034, .028, .02); b((s * .195, .27, .035), (s * .205, .08, .030), .034, .026, .02); b((s * .130, -.30, .48), (s * .175, -.22, .28), .068, .042, .05); b((s * .175, -.22, .28), (s * .165, -.33, .07), .040, .026, .02); b((s * .165, -.33, .045), (s * .172, -.42, .030), .029, .025, .015)
        for t in range(4): x = (t - 1.5) * .020; b((s * .205 + x, .09, .028), (s * .205 + x * 1.7, .015, .018), .012, .009, .004); b((s * .172 + x * .85, -.41, .028), (s * .172 + x * 1.5, -.475, .016), .010, .008, .004)
    for i in range(7): y = -.20 + .062 * i; e((.225, y, .54), (.045, .021, .13), .008, True)                                  # one flank is rotted open
    body = M.skin("body", FUR, 0); v = co(body); flank = smooth(v[:, 0], .10, .16) * smooth(.24 - np.abs(v[:, 1] + .02), 0, .06) * smooth(.15 - np.abs(v[:, 2] - .54), 0, .05); bald = np.clip(flank + smooth(-v[:, 1], .80, .86) + smooth(.12 - v[:, 2], 0, .04) + smooth(noise(v * 4.6 + 2, 9), .30, .40), 0, 1); rough(body, (.007, lambda v: fbm(v * 12, 3, 2)), (.007, lambda v: ridged(v * V(38, 9, 30), 2, 5) * (1 - bald)), (.0025, lambda v: ridged(v * 60, 2, 6) * bald)); body.data.materials.append(NAKED); fb = np.array([bald[list(p.vertices)].mean() for p in body.data.polygons]); body.data.polygons.foreach_set("material_index", (fb > .5).astype(np.int32)); parts = [body]
    for i in range(6): y = -.17 + .062 * i; parts.append(tube("rib", [(.10, y - .01, .72), (.190, y, .655), (.222, y + .006, .56), (.205, y + .012, .455), (.13, y + .02, .39)], .0115, BONE, 9, 7))
    v, n = co(body), nor(body); rd = np.random.default_rng(3); pick = rd.choice(len(v), 26000, replace=False, p=(1 - bald) / (1 - bald).sum()); p, m_ = v[pick], n[pick]; back = np.stack([.10 * noise(p * 6, 2), np.full(len(p), 1.0), -.35 + .2 * noise(p * 5, 3)], 1); dr = back - m_ * (back * m_).sum(1, keepdims=True) * .9 + m_ * .34; dr /= np.linalg.norm(dr, axis=1, keepdims=True); L_ = rd.uniform(.022, .062, len(p)) * (1 + .5 * smooth(p[:, 2], .6, .8)) * (1 - .6 * smooth(-p[:, 1], .55, .75)); sd = np.cross(dr, m_); sd /= np.linalg.norm(sd, axis=1, keepdims=True); w = .0017; a0 = p - m_ * .003; mid = a0 + dr * L_[:, None] * .55 + m_ * .004; tip = a0 + dr * L_[:, None] - Z * .006; hv = np.stack([a0 - sd * w, a0 + sd * w, mid + sd * w * .8, mid - sd * w * .8, tip], 1).reshape(-1, 3); k = np.arange(len(p))[:, None] * 5; tri = np.concatenate([k + V(0, 1, 2).astype(int), k + V(0, 2, 3).astype(int), k + V(3, 2, 4).astype(int)]); hair = mesh("hair", hv, tri, FUR); parts.append(hair)
    for s in (-1, 1):
        d, f = ball(4); ear = d * V(.058, .012, .070); ear[:, 1] += .55 * (ear[:, 0] ** 2 + ear[:, 2] ** 2) / .06 * -.25; o = mesh("ear", ear, f, NAKED); vv = co(o); trim(o, (vv[:, 2] < .045 + .05 * noise(vv * 45 + s, 2)) | (np.abs(vv[:, 0] - .02 * s) > .022)); place(o, (s * .100, -.555, .800), (.12, s * .42, s * .45)); parts += [o, stud((s * .076, -.752, .706), .0175, plain("rat eye", (.02, .006, .004), .08, (1, .12, .03, .6)))]; [parts.append(spike("tooth", (s * .010 + q * 0, -.905, .592 - q * .018), (s * .009, -.925 + q * .035, .520 + q * .072), .0095, TOOTH, (0, -.008, 0))) for q in (0, 1)]
        for t in range(3): parts.append(spike("tooth", (s * (.022 + .007 * t), -.86 + .035 * t, .580), (s * (.024 + .007 * t), -.86 + .035 * t, .555), .0055, TOOTH))
        for t in range(6): a = V(s * .028, -.875 + .008 * t, .605 + .004 * t); parts.append(tube("whisker", [a, a + V(s * .07, -.01 + .012 * t, .02 - .010 * t), a + V(s * .15, .02 + .02 * t, .01 - .022 * t)], [.0012, .0009, .0004], TOOTH, 5, 5))
        for y0, x0 in ((.015, .205), (-.475, .172)): parts += [spike("claw", (s * x0 + (t - 1.5) * .033, y0 + .004, .020), (s * x0 + (t - 1.5) * .036, y0 - .040, .004), .0075, TOOTH, (0, 0, .008)) for t in range(4)]
    T = [(0, .56, .50), (.02, .76, .36), (.07, .96, .20), (.02, 1.18, .09), (-.12, 1.36, .055), (-.24, 1.55, .05), (-.20, 1.76, .04)]; tail = tube("tail", T, [.070, .054, .043, .034, .026, .018, .008], NAKED, 20, 40); rough(tail, (.0042, lambda v: np.sin(np.cumsum(np.r_[0, np.linalg.norm(np.diff(v.reshape(-1, 20, 3).mean(1) if len(v) % 20 == 0 else v[:1], axis=0), axis=1)]).repeat(20)[:len(v)] * 260) if len(v) % 20 == 0 else noise(v * 60, 2))); parts.append(tail)
    B = {"hips": (None, (0, .30, .55), (0, .08, .60)), "spine": ("hips", (0, .08, .60), (0, -.20, .62)), "chest": ("spine", (0, -.20, .62), (0, -.42, .64)), "neck": ("chest", (0, -.42, .64), (0, -.56, .67)), "head": ("neck", (0, -.56, .67), (0, -.92, .61)), "jaw": ("head", (0, -.62, .60), (0, -.84, .545))}
    for q, s in (("L", 1), ("R", -1)): B |= {f"thigh.{q}": ("hips", (s * .14, .26, .48), (s * .185, .20, .34)), f"shin.{q}": (f"thigh.{q}", (s * .185, .20, .34), (s * .2, .36, .18)), f"hock.{q}": (f"shin.{q}", (s * .2, .36, .18), (s * .195, .26, .05)), f"paw.{q}": (f"hock.{q}", (s * .195, .26, .05), (s * .205, .02, .02)), f"arm.{q}": ("chest", (s * .13, -.30, .48), (s * .175, -.22, .28)), f"forearm.{q}": (f"arm.{q}", (s * .175, -.22, .28), (s * .165, -.33, .06)), f"hand.{q}": (f"forearm.{q}", (s * .165, -.33, .06), (s * .172, -.47, .02))}
    for i in range(6): B[f"tail.{i}"] = (f"tail.{i-1}" if i else "hips", T[i], T[i + 1])
    rig("crypt rat", B, parts)

def gargoyle():
    M = Solid((-.78, -.66, 0), (.78, .66, 1.66), .0088); b, e = M.bone, M.egg; M.box((0, 0, .06), (.46, .46, .065), .02, .01); M.box((0, 0, .20), (.40, .40, .10), .015, .01); M.box((0, 0, .32), (.45, .45, .045), .02, .01)
    e((0, .10, .66), (.225, .215, .23), .06); e((0, -.02, .88), (.215, .175, .215), .08); b((-.17, -.02, 1.01), (.17, -.02, 1.01), .105, .105, .06); b((0, -.05, 1.05), (0, -.19, 1.16), .105, .090, .05); e((0, -.215, 1.215), (.118, .135, .120), .04); b((0, -.27, 1.185), (0, -.375, 1.155), .074, .052, .03); e((0, -.335, 1.085), (.066, .080, .032), .02); e((0, -.36, 1.120), (.060, .075, .018), .008, True)
    for s in (-1, 1):
        b((s * .012, -.335, 1.255), (s * .105, -.265, 1.292), .024, .017, .015); e((s * .050, -.338, 1.222), (.026, .030, .018), .006, True); e((s * .050, -.318, 1.221), (.015, .015, .014), .003); e((s * .024, -.418, 1.168), (.012, .014, .010), .004, True); b((s * .070, -.20, 1.300), (s * .125, -.14, 1.415), .034, .022, .02); b((s * .125, -.14, 1.415), (s * .115, -.05, 1.485), .022, .008, .01); b((s * .110, -.19, 1.225), (s * .215, -.12, 1.300), .030, .008, .02); b((s * .035, -.33, 1.18), (s * .090, -.29, 1.16), .014, .012, .012)
        [b((s * x, -.395 + abs(x) * .5, 1.136), (s * x, -.402 + abs(x) * .5, 1.100 - .022 * (x > .03)), .0085, .0025, .003) for x in (.012, .040)]; b((s * .034, -.385, 1.095), (s * .036, -.392, 1.135), .008, .002, .003)
        b((s * .20, -.03, 1.00), (s * .290, -.16, .74), .076, .056, .04); b((s * .290, -.16, .74), (s * .205, -.315, .46), .058, .042, .03); e((s * .200, -.335, .405), (.062, .075, .038), .025); b((s * .17, .12, .58), (s * .310, -.17, .665), .115, .085, .05); b((s * .310, -.17, .665), (s * .290, .03, .43), .072, .045, .03); e((s * .295, -.06, .392), (.060, .125, .034), .025)
        for t in range(4): x = (t - 1.5) * .032; b((s * .200 + x, -.375, .392), (s * .200 + x * 1.25, -.435, .372), .017, .012, .006); b((s * .200 + x * 1.25, -.435, .374), (s * .200 + x * 1.3, -.468, .345), .010, .002, .004); b((s * .295 + x, -.155, .385), (s * .300 + x * 1.2, -.215, .375), .017, .010, .006)
        W = [V(s * .13, .13, 1.02), V(s * .32, .25, 1.40), V(s * .50, .22, 1.08), V(s * .47, .20, .62), V(s * .36, .22, .44)]; b(W[0], W[1], .040, .032, .02); b(W[1], W[2], .032, .024, .015); b(W[1], W[3], .026, .016, .015); b(W[1], W[4], .024, .015, .015); b(W[1], V(s * .22, .24, .50), .022, .014, .015); b(W[1], W[1] + V(s * .03, -.02, .11), .026, .004, .01)
        for t in np.linspace(0, 1, 34): lo = W[2] * (1 - t) + V(s * .20, .20, .56) * t; b(W[1] - V(0, 0, .02), lo + V(0, .012 * math.sin(t * 18), .030 * math.sin(t * 18)), .015, .013, .030)
    for i in range(7): z = .62 + .085 * i; b((0, .30 - .02 * i, z), (0, .365 - .02 * i, z + .035), .030, .006, .015)
    b((0, .30, .50), (.26, .36, .40), .055, .038, .04); b((.26, .36, .40), (.44, .16, .395), .038, .020, .03); [e((0, -.165 - .012 * (2 - abs(i - 2)), .73 + .055 * i), (.12, .035, .026), .035) for i in range(4)]
    rough(largest(M.skin("gargoyle", STONE, 1)), (.007, lambda v: fbm(v * 8, 4, 2)), (.0035, lambda v: ridged(v * 34, 2, 4)), (-.030, lambda v: smooth(noise(v * 5.2 + 1, 7), .36, .58)), (-.007, lambda v: smooth(ridged(v * V(3, 3, 3), 1, 9), .62, .665)))

def brazier():
    z = np.linspace(0, 1, 46); r0 = .36; prof = lambda t: .05 + (r0 - .05) * np.sin(t * math.pi / 2) ** .8; zs = np.r_[.86 + .15 * z ** 1.7, 1.01, .995 - .13 * z ** 1.4]; rs = np.r_[prof(z), r0 - .016, prof(1 - z) * .95]; o = lathe("bowl", zs, rs, RUST, (0, 0, 0), 240); rough(o, (.004, lambda v: fbm(v * 12, 4, 2)), (.006, lambda v: noise(v * 5, 3))); tube("rim", [(r0 * math.cos(k), r0 * math.sin(k), 1.012) for k in np.linspace(0, 2 * math.pi, 49)], .0135, RUST, 12, 4)
    for q in range(12): a = q * math.pi / 6; stud((r0 * 1.0 * math.cos(a), r0 * math.sin(a), 1.030), .0125, IRON)
    for q in range(3):
        a = q * 2 * math.pi / 3 - math.pi / 2 + .35; u = V(math.cos(a), math.sin(a), 0); P = lambda r, h: u * r + Z * h; tube("leg", [P(.30, .955), P(.235, .80), P(.115, .56), P(.150, .30), P(.285, .07), P(.335, .012), P(.385, .020), P(.392, .058), P(.362, .070)], [.017, .017, .016, .016, .015, .014, .012, .010, .007], RUST, 12, 9); tube("scroll", [P(.205, .70), P(.285, .72), P(.330, .78), P(.305, .835), P(.262, .815), P(.275, .780)], [.010, .010, .009, .009, .008, .006], RUST, 9, 8); block("leg band", P(.117, .56), (.05, .05, .035), IRON, (0, 0, a), .002, q, 5)
    for h, r in ((.56, .115), (.22, .195)): tube("ring", [(r * math.cos(k), r * math.sin(k), h) for k in np.linspace(0, 2 * math.pi, 33)], .0105, RUST, 10, 4)
    coal = material("coal", (.012, .010, .009), (.055, .045, .038), 14, rough=.95, bump=.8, fine=60, dirty=0); t = coal.node_tree; n = t.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = 17; n.inputs["Detail"].default_value = 6; g = t.nodes.new("ShaderNodeMapRange"); g.inputs[1].default_value = .55; g.inputs[2].default_value = .72; g.inputs[4].default_value = 6; s = t.nodes["Principled BSDF"]; t.links.new(t.nodes.new("ShaderNodeTexCoord").outputs["Object"], n.inputs["Vector"]); t.links.new(n.outputs[0], g.inputs[0]); t.links.new(g.outputs[0], s.inputs["Emission Strength"]); s.inputs["Emission Color"].default_value = (1, .16, .02, 1); rd = random.Random(2); d, f = ball(3); sv, sf = [], []
    for k in range(120): a, r = rd.uniform(0, 6.28), .265 * math.sqrt(rd.random()); s_ = rd.uniform(.022, .042); p = d * (1 + .45 * noise(d * 1.7 + k * 3.1, 2)[:, None]); c = unit(V(rd.gauss(0, 1), rd.gauss(0, 1), rd.gauss(0, 1))); p -= np.maximum(p @ c - .5, 0)[:, None] * c; sv.append(p * s_ + V(r * math.cos(a), r * math.sin(a), .992 + .06 * (1 - (r / .27) ** 2) + rd.uniform(-.008, .015))); sf.append(f + k * len(d))
    mesh("coals", np.concatenate(sv), np.concatenate(sf), coal)

def handcart():
    def wheel(at, turn, miss=()):
        R = .42; o = []; a, q = np.meshgrid(np.linspace(0, 2 * math.pi, 181)[:-1], np.arange(4)); prof = [(R - .055, -.028), (R, -.028), (R, .028), (R - .055, .028)]; v = np.array([[(prof[k][0]) * math.cos(t), prof[k][1], prof[k][0] * math.sin(t)] for k in range(4) for t in a[0]]); i = np.arange(720).reshape(4, 180); j = np.roll(i, -1, 1); k = np.roll(i, -1, 0); o.append(rough(mesh("wheel", v, np.stack([i, j, np.roll(j, -1, 0), k], -1).reshape(-1, 4), WOOD), (.003, lambda v: noise(v * 20, 2)))); prof = [(R, -.030), (R + .010, -.030), (R + .010, .030), (R, .030)]; v = np.array([[prof[k][0] * math.cos(t), prof[k][1], prof[k][0] * math.sin(t)] for k in range(4) for t in a[0]]); o.append(rough(mesh("tyre", v, np.stack([i, j, np.roll(j, -1, 0), k], -1).reshape(-1, 4), RUST), (.002, lambda v: noise(v * 25, 3))))
        o.append(tube("hub", [(0, -.085, 0), (0, -.05, 0), (0, .05, 0), (0, .085, 0)], [.045, .068, .068, .045], WOOD, 24, 5)); o += [tube("hub band", [(.066 * math.cos(t), y, .066 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 21)], .007, RUST, 8, 3) for y in (-.045, .045)]
        for s in range(10):
            t = s * math.pi / 5 + .15; u = V(math.cos(t), 0, math.sin(t)); end = R - .045 if s not in miss else .20; o.append(tube("spoke", [u * .05, u * .2, u * end], [.019, .016, .015 if s not in miss else .004], WOOD, 9, 6))
        return [place(x, at, turn) for x in o]
    tilt = -.10; wheel((-.50, .02, .425), (0, .3, math.pi / 2 + .02)); wheel((.51, .05, .415), (.15, 1.0, math.pi / 2 - .08), (2, 3)); tube("axle", [(-.60, .02, .425), (0, .035, .415), (.60, .05, .40)], .030, WOOD, 12, 6)
    P = lambda x, y, z: V(x, y * math.cos(tilt) - z * math.sin(tilt), y * math.sin(tilt) + z * math.cos(tilt)) + V(0, .02, .50); rd = random.Random(5)
    def plank(name, c, size, turn=(0, 0, 0), seed=0, broken=0):                      # long side first; a broken end is torn into splinters
        L_, w, t = size; o = block(name, (0, 0, 0), (t, w, L_), WOOD, (0, 0, 0), .006, seed, 26, .10); v = co(o)
        if broken: e = v[:, 2] - (L_ / 2 - .16); k = np.clip(e, 0, None) / .16; saw = .5 + .5 * noise(np.stack([v[:, 0] * 40, v[:, 1] * 34, v[:, 0] * 0 + seed], 1), 3); v[:, 2] -= np.clip(e, 0, None) * (1 - np.clip(saw * 1.2, .05, 1)); v[:, 0] *= 1 - .8 * k * (1 - saw)
        move(o, v); m = np.array(((0, 0, 1), (0, 1, 0), (1, 0, 0)), float); move(o, co(o) @ m.T); o.matrix_world = Matrix.Identity(4); return place(o, P(*c), (turn[0] + tilt, turn[1], turn[2]))
    for i in range(6): plank("bed plank", (rd.uniform(-.02, .02), -.52 + .21 * i, .02), (.80, .19, .028), (rd.uniform(-.02, .02), rd.uniform(-.03, .03), rd.uniform(-.03, .03)), i * 3.3, i in (1, 4))
    for s in (-1, 1):
        plank("shaft", (s * .36, -.28, -.035), (2.15, .055, .065), (0, 0, math.pi / 2 + s * .02), 20 + s, s == 1); [plank("side", (s * .41, .02, .11 + .17 * k), (1.20 if (s, k) != (1, 1) else .72, .026, .14), (0, rd.uniform(-.03, .03), math.pi / 2 + rd.uniform(-.02, .02)), 30 + s * 3 + k * 7, (s, k) in ((1, 1), (-1, 1))) for k in range(2)]
        for y in (-.50, 0, .55): q = block("post", P(s * .385, y, .15), (.045, .045, .42), WOOD, (tilt, s * .04, 0), .004, y * 7 + s, 8); [stud(P(s * .43, y, h), .010, RUST) for h in (.08, .25)]
    plank("tail board", (0, .63, .14), (.80, .026, .20), (0, .05, 0), 51, 1); plank("loose plank", (.10, -.15, .16), (.95, .15, .026), (.12, .22, .65), 61, 1); plank("front board", (0, -.60, .10), (.78, .026, .13), (0, -.04, 0), 71)

def urn():
    H = 1.14; z = np.r_[np.linspace(0, H, 420), np.linspace(H, .72, 60)]; key = [(0, .235), (.03, .255), (.12, .345), (.35, .480), (.60, .525), (.78, .485), (.92, .365), (.99, .285), (1.03, .270), (1.07, .300), (1.10, .330), (1.14, .322)]; kz, kr = np.array(key).T
    from numpy import interp; sm = np.convolve(np.pad(interp(np.linspace(0, H, 420), kz, kr), 9, "edge"), np.ones(19) / 19, "valid"); r = np.r_[sm, interp(np.linspace(0, 1, 60), [0, .2, 1], [.300, .235, .36])]
    def carve(A, Zz):
        out = np.zeros_like(A); k = A / (2 * math.pi) * 18; f = np.abs(k - np.round(k)) * 2; b = smooth(Zz, .700, .712) * (1 - smooth(Zz, .868, .880)); zz = (Zz - .79) / .075; tri = np.abs(zz) - (1 - f) * 1.0; out += b * (-.012 + .016 * smooth(tri, -.12, .02) * (1 - smooth(tri, .16, .30)) + .012 * smooth(.30 - np.hypot((1 - f) * 1.0, zz * .9), 0, .12)); out += .012 * (np.exp(-((Zz - .694) / .010) ** 2) + np.exp(-((Zz - .886) / .010) ** 2)); p = np.stack([np.cos(A).ravel() * 1.4, np.sin(A).ravel() * 1.4, Zz.ravel() * 2.4], 1); out += (.008 * fbm(p * 1.5, 4, 2)).reshape(A.shape) + .0011 * np.sin(Zz * 170 + 5 * noise(p, 3).reshape(A.shape)) * (.5 + noise(p * 1.7, 12)).reshape(A.shape); c = np.abs(noise(p * 1.25 + 7, 8) + .22 * noise(p * 6, 9)); out -= (.013 * (1 - smooth(c, 0, .016)) * (noise(p * .8, 4) > -.05)).reshape(A.shape); chip = smooth(noise(p * 3.2, 11), .42, .55).reshape(A.shape) * smooth(Zz, 1.06, 1.10); return out - .035 * chip
    lathe("urn", z, r, CLAY, (0, 0, 0), 900, lambda A, Zz: carve(A, Zz) * np.r_[np.ones(420), np.zeros(60)][:, None])
    for s in (-1, 1): h = tube("handle", [(s * .25, 0, .985), (s * .43, 0, 1.050), (s * .575, 0, 1.00), (s * .60, 0, .87), (s * .515, 0, .735), (s * .47, 0, .70)], [.040, .036, .034, .034, .038, .046], CLAY, 28, 22); v = co(h); v[:, 1] *= 1.5; move(h, v); rough(h, (.004, lambda v: fbm(v * 14, 3, 5)), (-.010, lambda v: 1 - smooth(np.abs(noise(v * 7 + s, 6)), 0, .05)))

def mace():
    o = stick("handle", (0, 0, .02), (0, 0, .56), .0165, .0185, WOOD, 5); rough(o, (.0012, lambda v: noise(v * V(70, 70, 9), 3))); winding("grip", (0, 0, .055), (0, 0, .20), .0185, .022, 1, CLOTH, 3); lathe("pommel", np.linspace(0, .055, 16), .006 + .024 * np.sin(np.linspace(.12, math.pi - .5, 16)), RUST, (0, 0, 0), 64); lathe("collar", [.515, .52, .528, .552, .56, .565], [.018, .029, .025, .025, .031, .019], IRON, (0, 0, 0), 72); lathe("core", [.56, .565, .60, .72, .745, .765, .785, .80], [.018, .026, .024, .024, .028, .021, .010, .001], RUST, (0, 0, 0), 72)
    key = [(.572, .024), (.590, .040), (.640, .066), (.690, .088), (.712, .092), (.722, .078), (.742, .040), (.752, .024)]
    for q in range(7):
        a = q * 2 * math.pi / 7; n = 70; t = np.linspace(0, 1, n); h = .572 + .18 * t; w = np.interp(h, *np.array(key).T); u, k = np.meshgrid(np.linspace(0, 1, 22), np.arange(n)); r = .016 + (w[:, None] - .016) * u; th = (.0062 * (1 - u) + .0012) * (1 + .8 * np.exp(-((u - .15) / .1) ** 2)); hh = np.repeat(h[:, None], 22, 1); nick = .006 * np.clip(noise(np.stack([hh.ravel() * 60, r.ravel() * 0 + q, r.ravel() * 0], 1), 2), 0, 1).reshape(r.shape) * u ** 6; r = r - nick; f, bk = np.stack([r, th, hh], -1), np.stack([r, -th, hh], -1); v = np.concatenate([f.reshape(-1, 3), bk.reshape(-1, 3)]); R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); i = np.arange(n * 22).reshape(n, 22); g = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4); m = n * 22; e = np.stack([i[:-1, -1], i[:-1, -1] + m, i[1:, -1] + m, i[1:, -1]], -1); rough(mesh("flange", v @ R.T, np.concatenate([g[:, ::-1], g + m, e]), RUST), (.0010, lambda v: noise(v * 90, 4)))

def shield():
    R = .335; a, q = np.meshgrid(np.linspace(0, 2 * math.pi, 721)[:-1], np.linspace(0, 1, 240)); x, z = q * R * np.cos(a), q * R * np.sin(a); xx, zz, qq = x.ravel(), z.ravel(), q.ravel(); k = xx / .096 + .5; f = np.abs(k - np.round(k)) * .096; c = np.floor(k); p = np.stack([xx, zz, zz * 0], 1); y = -.045 * (1 - qq ** 2) + .006 * (1 - smooth(f, 0, .006)) - .004 * np.sin(c * 12.9) - .0018 * fbm(np.stack([xx * 60, zz * 5, c * 3.1], 1), 3, 2); rd = np.random.default_rng(5)
    for _ in range(26): c0 = rd.uniform(-.22, .22, 2); t = rd.uniform(0, math.pi); L_ = rd.uniform(.04, .17); u = V(math.cos(t), math.sin(t)); s = (p[:, :2] - c0) @ u; d = np.abs((p[:, :2] - c0) @ V(-u[1], u[0]) + .004 * np.sin(s * 40)); w = .0035 * np.clip(1 - (s / L_) ** 2, 0, 1); y += rd.uniform(.005, .010) * (1 - smooth(d, w * .2, w + 1e-5)) * (np.abs(s) < L_)
    i = np.arange(a.size).reshape(a.shape); j = np.roll(i, -1, 1); fr = np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4); n = a.size; board = mesh("board", np.concatenate([np.stack([xx, y, zz], 1), np.stack([xx, -.045 * (1 - qq ** 2) + .016, zz], 1)]), np.concatenate([fr, fr[:, ::-1] + n]), WOOD)
    rim = tube("rim", [(R * math.cos(t), 0, R * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 73)], .015, RUST, 16, 4); v = co(rim); v[:, 1] *= 1.25; move(rim, v); rough(rim, (.0016, lambda v: noise(v * 26, 3)), (-.003, lambda v: smooth(noise(v * 12, 5), .4, .6)))
    d, f_ = ball(5); b = d[:] * V(.078, .066, .078); o = mesh("boss", b + V(0, -.045, 0), f_, RUST); trim(rough(o, (.003, lambda v: fbm(v * 26, 3, 4)), (-.012, lambda v: smooth(noise(v * 13 + 2, 6), .3, .55))), co(o)[:, 1] < -.040); fl = [(r * math.cos(t), -.046 - (r < .1) * .003, r * math.sin(t)) for r in (.070, .108) for t in np.linspace(0, 2 * math.pi, 97)[:-1]]; i = np.arange(192).reshape(2, 96); j = np.roll(i, -1, 1); thicken(mesh("boss flange", fl, np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4), RUST), .005); [stud((.092 * math.cos(t), -.052, .092 * math.sin(t)), .0075, IRON) for t in np.arange(8) * math.pi / 4]; [stud((R * .945 * math.cos(t), -.014, R * .945 * math.sin(t)), .0080, IRON) for t in np.arange(16) * math.pi / 8]
    for zc in (-.09, .09): s = tube("strap", [(-.10, .012, zc), (-.06, .050, zc), (.06, .050, zc), (.10, .012, zc)], .011, LEATHER, 9, 7); v = co(s); v[:, 2] = zc + (v[:, 2] - zc) * 1.9; move(s, v)

def bone_pile():
    rd = random.Random(9); parts = []
    def one_skull(at, turn, s=1.0): M = Solid((-.10, -.12, -.13), (.10, .13, .13), .0026); skull(M, V(0, 0, 0)); o = rough(M.skin("skull", BONE), (.0010, lambda v: noise(v * 70, 2)), (-.0035, lambda v: 1 - smooth(np.abs(noise(v * 16 + turn[2], 6)), 0, .035))); place(o, at, turn, s)
    def long_bone(at, turn, L_, r): M = Solid((-.05, -.05, -L_ / 2 - .06), (.05, .05, L_ / 2 + .06), .003); M.bone((0, 0, -L_ / 2), (.006, 0, L_ / 2), r, r * .95, .01); [M.egg((s * r * 1.05, 0, e * L_ / 2), (r * 1.12, r * 1.15, r * 1.2), .012) for s in (-1, 1) for e in (-1, 1)]; o = rough(M.skin("long bone", BONE), (.0012, lambda v: noise(v * 55, 3)), (.0012, lambda v: noise(v * V(90, 90, 12), 4))); place(o, at, turn)
    def rib(at, turn, s): t = np.linspace(.1, 2.8, 9); o = tube("rib", [(.12 * math.sin(q), .10 * math.cos(q), .02 * q) for q in t], [.0085, .0078, .0072, .0070, .0070, .0068, .0064, .0058, .004], BONE, 9, 7); v = co(o); place(o, at, turn, s)
    one_skull((-.05, -.13, .215), (-.18, .14, .25), 1.08); one_skull((.24, .05, .105), (.5, 1.0, -.7), 1.0); one_skull((-.27, .06, .10), (.2, -.7, 1.2), .98)
    for k in range(38): a = rd.uniform(0, 6.28); r = rd.uniform(.0, .25); h = .03 + .17 * max(0, 1 - r / .27) * rd.uniform(.3, 1); long_bone((r * math.cos(a), r * math.sin(a), h), (math.pi / 2 + rd.uniform(-.28, .28), 0, rd.uniform(0, 6.28)), rd.uniform(.20, .38), rd.uniform(.0115, .0165))
    for k in range(16): a = rd.uniform(0, 6.28); r = rd.uniform(.05, .32); rib((r * math.cos(a), r * math.sin(a), .025 + .14 * max(0, 1 - r / .3) * rd.random()), (rd.uniform(-.5, .5), rd.uniform(-.5, .5), rd.uniform(0, 6.28)), rd.uniform(.75, 1.1))
    d, f = ball(3); [mesh("chip", d * V(rd.uniform(.012, .022), rd.uniform(.010, .016), rd.uniform(.008, .014)) * (1 + .3 * noise(d * 2 + k, 1)[:, None]) + V(rd.gauss(0, .17), rd.gauss(0, .15), .012), f, BONE) for k in range(34)]
    for o in [o for o in bpy.data.objects if o.type == "MESH"]: v = co(o); v[:, 2] += max(0, .001 - v[:, 2].min()); move(o, v)

# ---------- one file per asset, at its real height, on the floor
SPEC = {a["name"]: a for a in json.load(open(os.path.join(HERE, "../assets.json")))["assets"]}
for name in NAMES:
    t0 = time.time(); [bpy.data.objects.remove(o) for o in list(bpy.data.objects)]; [bpy.data.actions.remove(a) for a in list(bpy.data.actions)]; globals()[name.replace("cmp-", "").replace("-", "_")](); bpy.context.view_layer.update(); ms = [o for o in bpy.data.objects if o.type == "MESH"]; arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm: arm.data.pose_position = "REST"
    for o in ms:                                                                    # settle every part's own transform into its points
        if not arm: o.data.transform(o.matrix_world); o.matrix_world = Matrix.Identity(4)
    P = np.concatenate([co(o) for o in ms]); lo, hi = P.min(0), P.max(0); k = SPEC[name]["height_m"] / (hi[2] - lo[2]); root = bpy.data.objects.new(name, None); COL.objects.link(root)
    for o in ([arm] if arm else ms): o.parent = root
    root.scale = (k,) * 3; root.location = (0, 0, -lo[2] * k)
    if arm: arm.data.pose_position = "POSE"; arm.animation_data and setattr(arm.animation_data, "action", bpy.data.actions.get("idle"))
    info = dict(name=name, seconds=round(time.time() - t0, 1), triangles=int(sum(len(p.vertices) - 2 for o in ms for p in o.data.polygons)), parts=len(ms), bones=len(arm.data.bones) if arm else 0, clips=[a.name for a in bpy.data.actions], size=[round(float(x), 2) for x in (hi - lo) * k]); json.dump(info, open(f"{OUT}/{name}.json", "w")); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(f"{OUT}/{name}.blend")); print("MADE", info, flush=True)
