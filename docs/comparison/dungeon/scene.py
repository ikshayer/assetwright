"""scene.py -- out.blend : a vaulted dungeon hall in first person, laid out after a screenshot the user chose (not included here). Metres; the player stands at the origin and looks along +Y.
Structure (floor, walls, vaults) is plain geometry wearing assetwright surfaces; everything else is an assetwright model."""
import bpy, math, random, sys, os
from pathlib import Path
from mathutils import Vector, Matrix, Euler, noise
HERE = Path(__file__).resolve().parent; LIB = Path("E:/Projects/AI-ML/assetwright/library"); CAVE = HERE.parent / "cave"
A = sys.argv[sys.argv.index("--") + 1:]; OUT = Path(A[0]).resolve(); CODE = "code" in A[1:]; random.seed(5)        # code: every model, picture and clip is made by code_dun.py and code_assets.py
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; COL = S.collection
FIRE, COLD = (1.0, .50, .17), (.60, .76, .86); EYE = Vector((0, 0, 1.62)); B = 6.4                 # B: one vault bay
PX, PY = [-11.0, -4.6, 1.8, 8.2, 14.6], [-1.8, 4.6, 11.0, 17.4, 23.8]; SPRING = 5.0

# ---------- surfaces
def image(asset):
    if CODE: return bpy.data.images.load(str(HERE / "code" / f"{asset}.png"), check_existing=True)
    for t in ("g", "n"):
        p = LIB / f"{asset}-{t}" / "image.png"
        if p.exists(): return bpy.data.images.load(str(p), check_existing=True)
    raise SystemExit(f"no picture for {asset}")
def surface(name, asset, size, tint=(1, 1, 1), bump=.6, depth=.03, rough=.8, wet=0.0, turn=0.0, box=True):
    """An assetwright surface laid on by position; big soft stains hide its repeats."""
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; N = t.nodes.new; L = t.links.new; b = t.nodes["Principled BSDF"]; g = N("ShaderNodeNewGeometry")
    im = image(asset); w, h = im.size; mp = N("ShaderNodeMapping"); mp.inputs["Rotation"].default_value = (0, 0, math.radians(turn)); mp.inputs["Scale"].default_value = (1 / size, 1 / size, w / h / size)
    if not box: mp.inputs["Scale"].default_value = (1 / size, w / h / size, 1)
    L(g.outputs["Position"], mp.inputs[0]); x = N("ShaderNodeTexImage"); x.image = im; x.extension = "MIRROR"; L(mp.outputs[0], x.inputs[0])
    if box: x.projection = "BOX"; x.projection_blend = .15
    n = N("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = .7; n.inputs["Detail"].default_value = 7; n.inputs["Roughness"].default_value = .65; L(g.outputs["Position"], n.inputs[0])
    r = N("ShaderNodeMapRange"); r.inputs["From Min"].default_value = .32; r.inputs["From Max"].default_value = .68; r.inputs["To Min"].default_value = .42; r.inputs["To Max"].default_value = 1.12; L(n.outputs[0], r.inputs[0])
    c = N("ShaderNodeVectorMath"); c.operation = "SCALE"; L(x.outputs[0], c.inputs[0]); L(r.outputs[0], c.inputs["Scale"]); q = N("ShaderNodeVectorMath"); q.operation = "MULTIPLY"; q.inputs[1].default_value = tint; L(c.outputs[0], q.inputs[0]); L(q.outputs[0], b.inputs["Base Color"])
    bw = N("ShaderNodeRGBToBW"); L(x.outputs[0], bw.inputs[0]); u = N("ShaderNodeBump"); u.inputs["Strength"].default_value = bump; u.inputs["Distance"].default_value = depth; L(bw.outputs[0], u.inputs["Height"]); L(u.outputs[0], b.inputs["Normal"])
    k = N("ShaderNodeMapRange"); k.inputs["From Min"].default_value = .4; k.inputs["From Max"].default_value = .7; k.inputs["To Min"].default_value = rough; k.inputs["To Max"].default_value = rough - wet; L(n.outputs[0], k.inputs[0]); L(k.outputs[0], b.inputs["Roughness"]); return m
def mesh(name, v, f, mat, smooth=False):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(p) for p in v], [], f); me.materials.append(mat); me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons)); o = bpy.data.objects.new(name, me); COL.objects.link(o); return o
def grid(name, nx, ny, fn, mat, smooth=True):
    return mesh(name, [fn(i / nx, j / ny) for j in range(ny + 1) for i in range(nx + 1)], [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)], mat, smooth)
def box(name, lo, hi, mat):
    (a, b, c), (d, e, f) = lo, hi; return mesh(name, [(a, b, c), (d, b, c), (d, e, c), (a, e, c), (a, b, f), (d, b, f), (d, e, f), (a, e, f)], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat)

# ---------- models
LOADED = {}
MADE = {"dun-cart": "cmp-handcart", "dun-brazier": "cmp-brazier", "urn": "cmp-urn", "bones": "cmp-bone-pile", "extra-mace-gpt-image": "cmp-mace", "footman-shield": "cmp-shield", "dun-column-rubble": "rubble"}
def code_model(name, height, width):
    n = MADE.get(name, name.replace("dun-", "").replace("-", "_")); f = (HERE.parent / "hall/code" / f"{n}.blend") if n.startswith("cmp-") else HERE / "code" / f"{n}.blend"
    if not f.exists(): print("MISSING", name); return None
    with bpy.data.libraries.load(str(f)) as (a, b): b.objects = a.objects
    got = [o for o in b.objects if o]; [COL.objects.link(o) for o in got]; bpy.context.view_layer.update(); ms = [o for o in got if o.type == "MESH"]; bpy.ops.object.select_all(action="DESELECT")
    for o in ms: w = o.matrix_world.copy(); o.data = o.data.copy(); o.parent = None; o.matrix_world = w; o.select_set(True)
    bpy.context.view_layer.objects.active = ms[0]
    if len(ms) > 1: bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active; me = o.data; me.transform(o.matrix_world); [bpy.data.objects.remove(q) for q in list(bpy.data.objects) if q in got or q == o]
    vs = [v.co for v in me.vertices]; lo = Vector([min(v[i] for v in vs) for i in range(3)]); hi = Vector([max(v[i] for v in vs) for i in range(3)]); k = height / (hi.z - lo.z) if height else width / max(hi.x - lo.x, hi.y - lo.y); me.transform(Matrix.Scale(k, 4) @ Matrix.Translation(-Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z)))); LOADED[name] = me; print("MODEL", name, len(me.polygons), [round((hi - lo)[i] * k, 2) for i in range(3)]); return me
def model(name, height=None, width=None, rough=None, metal=None, tint=(1, 1, 1), src=None, sat=1.0):
    key = name
    if key in LOADED: return LOADED[key]
    if CODE: return code_model(name, height, width)
    cands = [Path(src)] if src else [LIB / f"{name}-{t}" / f for t in ("g", "n") for f in ("prop.glb",)] + [LIB / name / "prop.glb"]; p = next((q for q in cands if q.exists()), None)
    if p is None: print("MISSING", name); return None
    old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=str(p)); new = [o for o in bpy.data.objects if o not in old]; o = max((q for q in new if q.type == "MESH"), key=lambda q: len(q.data.vertices)); me = o.data; me.transform(o.matrix_world)
    for q in new: bpy.data.objects.remove(q)
    vs = [v.co for v in me.vertices]; lo = Vector([min(v[i] for v in vs) for i in range(3)]); hi = Vector([max(v[i] for v in vs) for i in range(3)]); k = height / (hi.z - lo.z) if height else width / max(hi.x - lo.x, hi.y - lo.y)
    me.transform(Matrix.Scale(k, 4) @ Matrix.Translation(-Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z)))); me.name = name; LOADED[key] = me; print("MODEL", name, len(me.polygons), [round((hi - lo)[i] * k, 2) for i in range(3)])
    for m in me.materials:
        t = m.node_tree; b = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
        for key_, v in (("Metallic", metal), ("Roughness", rough)):
            if v is not None:
                for l in list(b.inputs[key_].links): t.links.remove(l)
                b.inputs[key_].default_value = v
        l = b.inputs["Base Color"].links
        if l:                                                             # each copy can be a little darker or lighter
            s = l[0].from_socket; oi = t.nodes.new("ShaderNodeObjectInfo"); x = t.nodes.new("ShaderNodeVectorMath"); x.operation = "MULTIPLY"; t.links.new(s, x.inputs[0]); t.links.new(oi.outputs["Color"], x.inputs[1]); y = t.nodes.new("ShaderNodeVectorMath"); y.operation = "MULTIPLY"; y.inputs[1].default_value = tint; t.links.new(x.outputs[0], y.inputs[0]); hs = t.nodes.new("ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = sat; t.links.new(y.outputs[0], hs.inputs["Color"]); t.links.new(hs.outputs[0], b.inputs["Base Color"])
    return me
def put(name, at, turn=0, scale=1, tilt=(0, 0), shade=1.0, label=None, **how):
    me = model(name, **how)
    if me is None: return None
    o = bpy.data.objects.new(label or name, me); COL.objects.link(o); o.location = at; o.rotation_euler = Euler([math.radians(q) for q in (*tilt, turn)]); o.scale = (scale,) * 3 if isinstance(scale, (int, float)) else scale; o.color = (shade, shade, shade, 1); return o
C = lambda n: dict(src=str(CAVE / "glb" / f"{n}.glb"))

# ---------- light and fire
def lamp(at, watts, colour, radius=.1, flicker=0, name="light"):
    d = bpy.data.lights.new(name, "POINT"); d.energy = watts; d.color = colour; d.shadow_soft_size = radius; o = bpy.data.objects.new(name, d); COL.objects.link(o); o.location = at
    if flicker: d.driver_add("energy").driver.expression = f"{watts}*(1+{flicker}*(.6*sin(frame*.83+{at[0]:.2f}*9)+.4*sin(frame*2.17+{at[1]:.2f}*5)))"
    return o
FM = {}
def glow(asset, strength, speed=.05, sway=.12):
    if (asset, strength) in FM: return FM[asset, strength]
    m = bpy.data.materials.new(asset); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); N = t.nodes.new; L = t.links.new; uv = N("ShaderNodeTexCoord"); sp = N("ShaderNodeSeparateXYZ"); L(uv.outputs["UV"], sp.inputs[0])
    mp = N("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (2.2, 1.6, 1); L(uv.outputs["UV"], mp.inputs[0]); mp.inputs["Location"].driver_add("default_value", 1).driver.expression = f"-frame*{speed}"
    n = N("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = 2.4; L(mp.outputs[0], n.inputs[0]); s = N("ShaderNodeVectorMath"); s.operation = "SUBTRACT"; s.inputs[1].default_value = (.5, .5, .5); L(n.outputs["Color"], s.inputs[0])
    a = N("ShaderNodeMath"); a.operation = "MULTIPLY"; a.inputs[1].default_value = sway; L(sp.outputs["Y"], a.inputs[0]); k = N("ShaderNodeVectorMath"); k.operation = "SCALE"; L(s.outputs[0], k.inputs[0]); L(a.outputs[0], k.inputs["Scale"]); ad = N("ShaderNodeVectorMath"); L(uv.outputs["UV"], ad.inputs[0]); L(k.outputs[0], ad.inputs[1])
    x = N("ShaderNodeTexImage"); x.image = image(asset); x.extension = "CLIP"; L(ad.outputs[0], x.inputs[0]); g = N("ShaderNodeGamma"); g.inputs[1].default_value = 1.25; L(x.outputs[0], g.inputs[0]); e = N("ShaderNodeEmission"); e.inputs[1].default_value = strength; L(g.outputs[0], e.inputs[0])
    tr = N("ShaderNodeBsdfTransparent"); su = N("ShaderNodeAddShader"); L(e.outputs[0], su.inputs[0]); L(tr.outputs[0], su.inputs[1]); o = N("ShaderNodeOutputMaterial"); L(su.outputs[0], o.inputs[0]); FM[asset, strength] = m; return m
def fire(at, h, asset="dun-torch-flame", strength=6, sink=.08, flip=False, wide=1.0):
    im = image(asset); w = h * im.size[0] / im.size[1] * wide; me = bpy.data.meshes.new("fire"); me.from_pydata([(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, 0, h), (-w / 2, 0, h)], [], [(0, 1, 2, 3)]); u = me.uv_layers.new()
    for j, c in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))): u.data[j].uv = (1 - c[0], c[1]) if flip else c
    me.materials.append(glow(asset, strength)); o = bpy.data.objects.new("fire", me); COL.objects.link(o); d = Vector(at) - EYE; o.location = Vector(at) - Vector((0, 0, sink * h)); o.rotation_euler = (0, 0, -math.atan2(d.x, d.y)); o.visible_shadow = o.visible_diffuse = o.visible_glossy = False; return o

# ---------- the hall
STONE = surface("wall", "dun-wall", 3.4, (.92, .86, .78), depth=.05); VAULT = surface("vault", "dun-ribbed-vault", 3.2, (.95, .95, 1.0), depth=.04); FLOOR = surface("floor", "dun-floor", 5.2, (.46, .43, .39), bump=1.0, depth=.05, rough=.80, wet=.16, turn=33, box=False); DARK = surface("dark stone", "dun-wall", 2.6, (.55, .55, .58))
PIT = (2.9, 11.9, 14.6, 17.0)                                               # x0 y0 x1 y1 : the drop to the floor below
def fz(x, y): return .035 * noise.noise(Vector((x * .5, y * .5, 0))) + .02 * noise.noise(Vector((x * 1.9, y * 1.9, 3)))
def slab(name, x0, y0, x1, y1): return grid(name, max(2, int((x1 - x0) * 6)), max(2, int((y1 - y0) * 6)), lambda u, v: (x0 + (x1 - x0) * u, y0 + (y1 - y0) * v, fz(x0 + (x1 - x0) * u, y0 + (y1 - y0) * v)), FLOOR)
slab("floor near", -11, -2, 14.6, PIT[1]); slab("floor left", -11, PIT[1], -3.4, 24); slab("floor far", -3.4, PIT[3], 14.6, 24)
box("pit floor", (-3.4, 11.9, -3.2), (14.6, 17, -3.0), DARK); box("pit wall", (-3.4, 16.95, -3.1), (14.6, 17.3, -.03), STONE); box("pit side", (-3.7, 11.9, -3.1), (-3.4, 17, -.03), STONE)
for i in range(16):                                                         # the worn kerb along the drop
    x = -3.3 + i * 1.12; o = box("kerb", (0, 0, 0), (1.07, .42, .20 + random.uniform(-.03, .03)), STONE); o.location = (x, 11.62 + random.uniform(-.04, .04), -.04); o.rotation_euler = (random.uniform(-.02, .02), random.uniform(-.02, .02), random.uniform(-.03, .03)); q = o.modifiers.new("b", "BEVEL"); q.width = .035; q.segments = 2
def arc(d, rise=1.0): d = min(1.0, abs(d)); return math.sqrt(max(0, 1 - ((d + .25) / 1.25) ** 2)) / math.sqrt(1 - (.25 / 1.25) ** 2) * rise    # a slightly pointed arch
RISE = 2.7
def vault(x, y):                                                            # groin vault over each bay
    u = ((x - PX[0]) / B) % 1 * 2 - 1; v = ((y - PY[0]) / B) % 1 * 2 - 1; return SPRING + RISE * max(arc(u), arc(v)) + .03 * noise.noise(Vector((x * 1.3, y * 1.3, 0)))
grid("vault", 230, 230, lambda a, b: (PX[0] + 25.6 * a, PY[0] + 25.6 * b, vault(PX[0] + 25.6 * a, PY[0] + 25.6 * b)), VAULT)
def rib(points, w, mat):                                                    # moulded: a wide band with a narrower roll under it
    for wide, drop in ((w, .0), (w * .55, .13)):
        c = bpy.data.curves.new("rib", "CURVE"); c.dimensions = "3D"; c.bevel_depth = wide; c.bevel_resolution = 2; s = c.splines.new("POLY"); s.points.add(len(points) - 1)
        for p, q in zip(s.points, points): p.co = (q[0], q[1], q[2] - drop, 1)
        c.materials.append(mat); o = bpy.data.objects.new("rib", c); COL.objects.link(o)
T = [i / 28 for i in range(29)]
GONE = {(2, 1)}                                                             # this pillar has fallen: it is the heap on the right
for i, x in enumerate(PX):
    for j, y in enumerate(PY):
        if i + 1 < len(PX): rib([(x + B * t, y, SPRING + RISE * arc(2 * t - 1)) for t in T], .24, STONE)
        if j + 1 < len(PY): rib([(x, y + B * t, SPRING + RISE * arc(2 * t - 1)) for t in T], .24, STONE)
        if i + 1 < len(PX) and j + 1 < len(PY):
            for a, b in ((0, 1), (1, 0)): rib([(x + B * t, y + B * (a + (b - a) * t), SPRING + RISE * arc(2 * t - 1) + .02) for t in T], .11, STONE)
        if (i, j) in GONE or y < 0: continue
        put("dun-pillar", (x + (.42 if (i, j) == (1, 1) else 0), y, -.02), turn=random.choice((0, 90, 180, 270)) + 20, height=5.2, rough=.85, metal=0, shade=random.uniform(.85, 1.05), label="pillar")
for args in (((-11.4, -2, 0), (-11, 24, 8)), ((14.6, -2, -3), (15, 24, 8))): box("side wall", *args, STONE)
box("behind", (-11, -2.4, 0), (14.6, -2, 8), DARK); box("end wall", (-11, 28, -3), (14.6, 28.4, 8), DARK)
for i, x in enumerate(PX[:-1]):                                             # the far side: a generated archway in every bay, with a lit room behind it
    put("dun-arch", (x + B / 2, 23.7, 0), turn=0, height=5.4, rough=.85, metal=0, shade=.9)
    put("dun-arch", (-10.75, PY[0] + B * i + B / 2, 0), turn=90, height=5.4, shade=.8); put("dun-arch", (14.4, PY[0] + B * i + B / 2, 0), turn=90, height=5.4, shade=.8)
    for a, b in ((x, x + 1.45), (x + B - 1.45, x + B)): box("end pier", (a, 23.6, 0), (b, 24.0, 8), STONE)
    box("over arch", (x, 23.6, 5.0), (x + B, 24.0, 8), STONE)
# ---------- the broken column still hanging from the vault
me = model("dun-pier", height=5.0, rough=.85, metal=0)
if me:
    import bmesh
    h = bmesh.new(); h.from_mesh(me); r = bmesh.ops.bisect_plane(h, geom=h.verts[:] + h.edges[:] + h.faces[:], plane_co=(0, 0, 2.35), plane_no=(.28, .1, 1), clear_inner=True); bmesh.ops.holes_fill(h, edges=[q for q in h.edges if q.is_boundary], sides=0); n = me.copy(); h.to_mesh(n); o = bpy.data.objects.new("hanging pier", n); COL.objects.link(o); o.location = (-1.4, 10.6, .55); o.scale = (1.15, 1.15, 1.42)
    put("boulder", (-1.62, 10.5, 2.75), turn=40, scale=(.8, .8, 1.35), height=.95, metal=0, rough=.85, tint=(.80, .74, .66), sat=.30, **C("boulder"))
def embers(at, n, seed=2):
    """Sparks climbing out of the fire; each one loops."""
    rd = random.Random(seed); m = bpy.data.materials.new("ember"); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); e = t.nodes.new("ShaderNodeEmission"); e.inputs[0].default_value = (1, .30, .05, 1); e.inputs[1].default_value = 14; t.links.new(e.outputs[0], t.nodes.new("ShaderNodeOutputMaterial").inputs[0]); bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=1); q = bpy.context.object; me = q.data; me.materials.append(m); bpy.data.objects.remove(q)
    for i in range(n):
        o = bpy.data.objects.new("ember", me); COL.objects.link(o); s = rd.uniform(.004, .010); o.scale = (s, s, s * 1.8); T_, f0, a, b, w = rd.uniform(50, 110), rd.uniform(0, 110), rd.uniform(-.25, .25), rd.uniform(-.35, .35), rd.uniform(.05, .14); up = f"(((frame+{f0:.1f})%{T_:.1f})/{T_:.1f})"
        for ax, ex in enumerate((f"{at[0]:.3f}+{a:.3f}*{up}*2+{w:.3f}*sin({up}*9+{i})", f"{at[1]:.3f}+{b:.3f}*{up}*1.5", f"{at[2]:.3f}+2.6*{up}")): o.driver_add("location", ax).driver.expression = ex
        o.visible_shadow = o.visible_diffuse = False
# ---------- props
CARTT = float(os.environ.get("CARTT", 60))
def brazier(at, h=1.45, flame=1.5):
    put("dun-brazier", at, turn=15, height=h, rough=.55); p = Vector(at) + Vector((0, 0, h)); fire(p, flame, "dun-fire", 7, sink=.10); fire(p + Vector((.05, -.05, -.02)), flame * .62, "dun-fire", 5, sink=.10, flip=True, wide=1.35); return p
def floor_torch(at, h=1.5, watts=110):
    put("dun-floor-torch", at, turn=30, height=h, rough=.55); p = Vector(at) + Vector((0, 0, h)); fire(p, .62, strength=8, sink=.12); lamp(p + Vector((0, 0, .25)), watts, FIRE, .1, .08)
P = brazier((-2.75, 7.3, 0)); lamp(P + Vector((0, 0, .55)), 900, FIRE, .22, .08, "big fire"); lamp(P + Vector((.1, -.3, .15)), 160, FIRE, .15, .08, "big fire low")
embers(P + Vector((0, 0, .5)), 34); floor_torch((-1.7, 11.45, 0), watts=120)
put("dun-cart", (-5.0, 8.9, 0), turn=CARTT, width=2.9, rough=.8, metal=0, label="cart"); put("dun-crate", (-5.7, 11.0, 0), turn=12, height=.8, rough=.8, metal=0)
put("urn", (-7.3, 12.6, 0), turn=20, height=2.1, src=str(LIB / "cmp-urn/prop.glb"), tint=(.8, .8, .85))
for x, y, k in ((-3.3, 12.0, 1.0), (-2.9, 12.35, .9), (-3.9, 12.5, 1.05), (4.2, 5.9, 1.0), (4.9, 6.2, 1.1)): put("barrel", (x, y, 0), turn=x * 80, scale=k, height=.95, rough=.8, metal=0, **C("barrel"))
put("dun-boards", (-.6, 14.4, -.12), turn=4, scale=(1, 1.0, 1), width=5.4, rough=.85, metal=0); put("dun-boards", (-.9, 12.6, -.06), turn=-7, scale=.8, width=5.4)
for i in range(3): put("dun-balustrade", (3.9 + i * 1.95, 11.75, .1), turn=0, width=2.0, rough=.85, metal=0)
put("dun-column-rubble", (3.75, 3.95, -.12), turn=200, scale=(1.12, 1.12, 1.45 if CODE else 1.75), width=3.6, rough=.88, metal=0, label="heap"); put("dun-column-rubble", (4.6, 6.6, -.1), turn=70, scale=.8, label="heap 2"); put("dun-column-rubble", (-8.6, 6.5, -.1), turn=120, scale=.8, label="heap 3")
for i in range(46):                                                         # stones thrown out from the fallen pillar
    a, d = random.uniform(1.9, 4.0), random.uniform(1.0, 4.4) ** 1.0; x, y = 3.4 + d * math.cos(a), 4.2 + d * math.sin(a) * .9; k = random.uniform(.05, .20) * (1.25 - d / 6); put("boulder", (x, y, fz(x, y) - k * .25), turn=random.uniform(0, 360), tilt=(random.uniform(-40, 40), random.uniform(-40, 40)), scale=k / .95, shade=random.uniform(.8, 1.1), height=.95, metal=0, rough=.85, tint=(.80, .74, .66), sat=.30, **C("boulder"))
put("bones", (-.85, 5.3, 0), turn=-35, width=.95, rough=.8, metal=0, tint=(.9, .72, .5), **C("bones"))
def wicks(me):
    """The tops of the candles: local peaks standing on the ring."""
    v = [q.co for q in me.vertices]; R = max(math.hypot(q.x, q.y) for q in v); H = max(q.z for q in v); best = {}
    for q in v:
        d = math.hypot(q.x, q.y)
        if d > .80 * R and q.z < .55 * H: a = round(math.atan2(q.y, q.x) / (math.pi / 36)); best[a] = max(best.get(a, q), q, key=lambda p: p.z)
    low = sorted(p.z for p in best.values())[len(best) // 4]; out = []
    for p in sorted(best.values(), key=lambda p: -p.z):
        if p.z > low + .05 and all((p - q).length > .16 for q in out): out.append(p)
    return [p.copy() for p in out[:12]]
def chandelier(at, k, lit=True):
    o = put("dun-chandelier", at, turn=at[0] * 40, scale=k, height=1.4, rough=.45)
    top = Vector(at) + Vector((0, 0, 1.4 * k)); z = top.z
    while z < 7.8: q = put_link(Vector((top.x, top.y, z)), (z * 10) % 2 > 1); z += .105
    if lit:
        lamp(Vector(at) + Vector((0, 0, .75 * k)), 34, (1, .62, .30), .4)
        if o:                                                               # a flame on every candle: the candles are found on the model, not guessed
            W_ = o.matrix_world if o.matrix_world.translation.length else Matrix.Translation(at) @ o.rotation_euler.to_matrix().to_4x4() @ Matrix.Scale(k, 4)
            for c in wicks(o.data): fire(W_ @ c, .085 * k, strength=10, sink=.0, wide=1.5)
LINK = None
def put_link(at, turned):
    global LINK
    if LINK is None: bpy.ops.mesh.primitive_torus_add(major_radius=.05, minor_radius=.014, major_segments=14, minor_segments=6); LINK = bpy.context.object.data; LINK.transform(Matrix.Rotation(math.pi / 2, 4, "X") @ Matrix.Diagonal((.7, 1.35, 1, 1))); k = bpy.data.materials.new("iron"); k.use_nodes = True; b = k.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.05, .04, .035, 1); b.inputs["Roughness"].default_value = .5; b.inputs["Metallic"].default_value = .8; LINK.materials.append(k); bpy.data.objects.remove(bpy.context.object)
    o = bpy.data.objects.new("link", LINK); COL.objects.link(o); o.location = at; o.rotation_euler = (0, 0, math.pi / 2 * turned)
chandelier((4.3, 8.6, 3.55), 1.25); chandelier((-3.9, 17.6, 3.9), 1.0); chandelier((6.8, 19, 4.0), 1.0)
for x, y, z in ((1.0, 14.2, 3.3), (3.1, 7.0, 1.6)):
    q = z
    while q < 7.7: put_link(Vector((x, y, q)), (q * 10) % 2 > 1); q += .105
def web_material():
    m = bpy.data.materials.new("cobweb"); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); N = t.nodes.new; L = t.links.new; x = N("ShaderNodeTexImage"); x.image = image("dun-cobweb"); x.extension = "CLIP"; bw = N("ShaderNodeRGBToBW"); L(x.outputs[0], bw.inputs[0]); k = N("ShaderNodeMapRange"); k.inputs["From Min"].default_value = .06; k.inputs["From Max"].default_value = .55; k.inputs["To Max"].default_value = .8; L(bw.outputs[0], k.inputs[0])
    d = N("ShaderNodeBsdfDiffuse"); d.inputs[0].default_value = (.42, .39, .35, 1); e = N("ShaderNodeBsdfTranslucent"); e.inputs[0].default_value = (.42, .39, .35, 1); a = N("ShaderNodeMixShader"); a.inputs[0].default_value = .45; L(d.outputs[0], a.inputs[1]); L(e.outputs[0], a.inputs[2]); tr = N("ShaderNodeBsdfTransparent"); q = N("ShaderNodeMixShader"); L(k.outputs[0], q.inputs[0]); L(tr.outputs[0], q.inputs[1]); L(a.outputs[0], q.inputs[2]); o = N("ShaderNodeOutputMaterial"); L(q.outputs[0], o.inputs[0]); return m
WEB = web_material()
def web(a, b, drop, sag=.25, seed=0, out=(0, 0, 0)):
    """A cobweb hung between two points: the picture on a sheet that sags and sways a little."""
    a, b, n, k = Vector(a), Vector(b), 24, 12; v = []
    for j in range(k + 1):
        for i in range(n + 1): u, w_ = i / n, j / k; p = a.lerp(b, u) - Vector((0, 0, drop * w_ + sag * 4 * u * (1 - u) * .3)) + Vector(out) * w_ ** 1.5; v.append(p + Vector((noise.noise(p * 2.1 + Vector((seed, 0, 0))), noise.noise(p * 2.1 + Vector((0, seed, 9))), 0)) * .10)
    o = mesh("web", v, [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(k) for i in range(n)], WEB, True); u = o.data.uv_layers.new()
    for l in o.data.loops: i, j = l.vertex_index % (n + 1), l.vertex_index // (n + 1); u.data[l.index].uv = (i / n, 1 - j / k)
web((2.15, 3.5, 1.35), (3.35, 3.2, 2.05), .95, seed=1, out=(-.15, -.35, 0)); web((2.3, 4.2, 1.2), (3.6, 4.6, 1.9), .8, seed=4, out=(0, -.3, 0)); web((-4.0, 10.3, 4.6), (-1.9, 10.4, 4.9), 1.3, seed=2); web((1.2, 11, 5.0), (-.9, 11, 5.3), 1.2, seed=6); web((2.4, 11.4, 4.9), (5.2, 11.4, 6.2), 1.5, seed=8); web((3.3, 11.6, .95), (5.3, 11.6, 1.0), .8, seed=9); web((-6.4, 9.6, 1.8), (-4.6, 9.2, 1.7), .8, seed=11)
# torch on the pillar, facing the player
wt = Vector((1.62, 10.27, 1.95)); put("wall-torch", wt - Vector((0, 0, .5)), turn=203 + 90 - 170, height=.95, rough=.6, **C("wall-torch_gpt")); fire(wt + Vector((0, -.12, .42)), .62, strength=8, sink=.12); lamp(wt + Vector((0, -.34, .62)), 210, FIRE, .09, .08, "pillar torch")
# glow from the rooms beyond, and cold air high up
for x, w in ((-7.8, 60), (-1.4, 130), (5, 220), (11.4, 90)): lamp((x, 26, 1.8), w, FIRE, .3, .05, "far room")
lamp((8.5, 14.5, -1.4), 60, FIRE, .3, .05, "below"); lamp((10.8, 9.5, 2.0), 110, FIRE, .2, .05, "right bay")
for at, w in (((-1, 16, 6.4), 150), ((6, 13, 6.4), 170), ((-7.5, 15, 6.0), 90), ((1.5, 8, 6.6), 45)): lamp(at, w, COLD, .9, 0, "cold")
for at, w in (((-7.5, 20.5, 5.2), 420), ((-1.4, 21, 5.4), 420), ((5, 20.5, 5.4), 480), ((11.4, 19, 5.2), 420), ((11.4, 9, 5.4), 300), ((-7.8, 8, 5.8), 130)): lamp(at, w, COLD, 1.2, 0, "cold far")
lamp((-.5, -.6, 2.3), 26, FIRE, .3, .06, "behind the player")

# ---------- camera, air, look
cd = bpy.data.cameras.new("eye"); cam = bpy.data.objects.new("eye", cd); COL.objects.link(cam); cam.location = EYE; cam.rotation_euler = (math.radians(90 - 6.2), 0, 0); cd.lens = 21.4; S.camera = cam; cd.clip_start = .02
exec((HERE / "held.py").read_text(encoding="utf8"))
BEFORE = set(COL.objects)
exec((HERE / ("foes_code.py" if CODE else "foes.py")).read_text(encoding="utf8"))
lit = bpy.data.collections.new("lit foes"); [lit.objects.link(o) for o in set(COL.objects) - BEFORE if o.type == "MESH"]     # firelight that only the enemies catch, so that they stand out of the dark
for at, w, n in (((-1.9, 4.6, 1.9), 85, "foe key"), ((-1.2, 7.6, 2.3), 70, "foe rim"), ((1.6, 7.6, 2.2), 45, "foe rim")): lamp(at, w, FIRE, .15, .06, n).light_linking.receiver_collection = lit
v = box("air", (-10.9, -1.9, -3), (14.5, 28, 7.9), bpy.data.materials.new("air")); m = v.data.materials[0]; m.use_nodes = True; t = m.node_tree; t.nodes.clear(); q = t.nodes.new("ShaderNodeVolumeScatter"); q.inputs["Density"].default_value = .007; q.inputs["Anisotropy"].default_value = .35; q.inputs["Color"].default_value = (.85, .88, 1, 1); t.links.new(q.outputs[0], t.nodes.new("ShaderNodeOutputMaterial").inputs["Volume"]); v.visible_shadow = False
w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.03, .045, .08, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .05
S.render.engine = "CYCLES"; S.cycles.use_denoising = True; S.cycles.max_bounces = 5; S.cycles.volume_bounces = 0; S.cycles.sample_clamp_indirect = 3; S.cycles.transparent_max_bounces = 24; S.render.resolution_x, S.render.resolution_y = 1920, 1080; S.render.fps = 30
sys.path.insert(0, str(HERE)); from look import look; look()
bpy.ops.file.pack_all() if "pack" in A else None
bpy.ops.wm.save_as_mainfile(filepath=str(OUT)); print("SCENE", len(COL.objects), "objects")
