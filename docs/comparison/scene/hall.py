"""blender -b --factory-startup -P hall.py -- out.blend : the shared dungeon hall, its lights and camera. No compared asset is in it."""
import bpy, sys; sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0]); bpy.ops.wm.read_factory_settings(use_empty=True)
from kit import *
OUT = sys.argv[sys.argv.index("--") + 1]
STONE = material("hall stone", (.16, .13, .095), (.40, .33, .235), 1.5, rough=.82, bump=.6, fine=26, dirty=.55)
FLAG = material("flagstone", (.13, .11, .085), (.31, .26, .19), 1.2, rough=.72, bump=.5, fine=24, dirty=.6)
WOOD = material("old beam", (.05, .03, .016), (.17, .10, .055), 5, (1, 1, .12), .8, .5, 50, dirty=.4); IRON = material("hall iron", (.03, .027, .025), (.10, .075, .055), 9, rough=.5, bump=.3, fine=60, metal=.7, dirty=.2); WAX = material("wax", (.35, .28, .18), (.55, .46, .32), 20, rough=.6, bump=.1, dirty=.1, wear=0)
def bricks(u, z, w, h, seed, gap=.013, soft=.018):
    """Courses of stone: how far the face stands out at (u, z). Every block sits a little differently."""
    p = np.stack([u, z, u * 0 + seed], 1); u = u + .012 * noise(p * 3, 1); z = z + .010 * noise(p * 2.6, 2); r = np.floor(z / h); u = u / w + .5 * (r % 2) + .13 * np.sin(r * 7.3 + seed); c = np.floor(u); fu, fz = (u - c) * w, (z / h - r) * h
    e = np.minimum.reduce([fu, w - fu, fz, h - fz]); k = (np.sin(c * 91.7 + r * 47.3 + seed * 13.1) * 43758.5) % 1; chip = np.maximum(0, noise(p * 7, 3) - .28) * .09
    return -.034 * (1 - smooth(e - chip, gap * .4, gap * .4 + soft)) + .020 * (k - .5) + .010 * fbm(p * 5, 4, 4) - .05 * smooth(noise(p * 1.9, 6), .47, .62) * smooth(noise(p * 9, 7), -.1, .3)
# floor of worn slabs
def floor(u, v):
    x, y = -7.5 + 15 * u, -.6 + 17 * v ** 1.45; p = np.stack([x, y, 0 * x], 1); a = .12; X, Y = x * math.cos(a) + y * math.sin(a) + .03 * noise(p * 1.3, 1), -x * math.sin(a) + y * math.cos(a) + .03 * noise(p * 1.3, 2); w = 1.15; r = np.floor(Y / w); q = X / (w * 1.12) + .37 * r; c = np.floor(q); fx, fy = (q - c) * w * 1.12, (Y / w - r) * w; e = np.minimum.reduce([fx, w * 1.12 - fx, fy, w - fy]); h = lambda s: (np.sin(c * 127.1 + r * 311.7 + s) * 43758.5) % 1 - .5
    crack = np.abs(noise(p * 1.1 + 5, 8) + .25 * noise(p * 5, 9)); z = -.03 * (1 - smooth(e - .05 * np.maximum(0, noise(p * 6, 3) - .2), .006, .026)) + .014 * h(1) + .012 * (h(2) * (fx - .6) + h(3) * (fy - .6)) + .010 * fbm(p * 2.4, 5, 4) - .014 * (1 - smooth(crack, .0, .014)) * (h(5) > -.1)
    return np.stack([x, y, z - .01], 1)
grid("hall floor", 900, 1000, floor, FLAG)
# round pillars with a base and a head
def pillar(R=.46, H=4.6):
    z = np.r_[np.linspace(0, H, 560)]; a = np.linspace(0, 2 * math.pi, 421)[:-1]; A, Z = np.meshgrid(a, z); n = 9; u = (A / (2 * math.pi) * n * .42).ravel(); d = bricks(u, Z.ravel(), .42, .29, 3).reshape(A.shape); wrap = smooth(A / (2 * math.pi), .985, 1.0); d = d * (1 - wrap) + d[:, :1] * wrap
    prof = R + .16 * (1 - smooth(Z, .16, .20)) + .10 * np.exp(-((Z - .27) / .055) ** 2) + .07 * (1 - smooth(Z, .30, .46)) + .09 * np.exp(-((Z - 3.35) / .05) ** 2) + .24 * smooth(Z, 3.42, 3.85); r = prof + d; i = np.arange(A.size).reshape(A.shape); j = np.roll(i, -1, 1); o = mesh("pillar", np.stack([r * np.cos(A), r * np.sin(A), Z], -1).reshape(-1, 3), np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4), STONE); return o.data, o
data, first = pillar()
for k, (x, y, t) in enumerate(((-3.1, 2.75, 0), (3.55, 3.9, 1.1), (-3.9, 8.6, 2.2), (-.75, 8.9, 3.9), (2.45, 8.9, 5.0), (5.6, 8.6, .7))):
    o = first if k == 0 else bpy.data.objects.new("pillar", data); k and COL.objects.link(o); o.location = (x, y, -.02); o.rotation_euler = (0, 0, t)
# a wall of courses with arched openings; each opening gets a ring of wedge stones and a deep inside
def arcade(name, y, x0, x1, H, opens, depth, seed, nx=900, nz=420):
    U, Z = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(0, H, nz)); u, z = U.ravel(), Z.ravel(); d = bricks(u, z, .62, .31, seed); hole = np.zeros(len(u), bool); ring = 0
    for c, w, s in opens:
        r = np.hypot(u - c, np.maximum(z - s, 0) * .86); a = np.arctan2(np.maximum(z - s, 0) * .86, u - c); hole |= r < w; band = (r >= w - .05) & (r < w + .30) & (z > s - .05); k = a / math.pi * 13; g = np.minimum(np.abs(k - np.round(k)) / 13 * math.pi * w, .30 - np.abs(r - w)); d = np.where(band, .045 - .035 * (1 - smooth(np.abs(k - np.round(k)) * .24 * w, .004, .022)) + .008 * noise(np.stack([u, z, u * 0], 1) * 8, 5), d)
    i = np.arange(len(u)).reshape(U.shape); f = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4); mesh(name, np.stack([u, y - d, z], 1), f[~hole[f].any(1)], STONE)
    for c, w, s in opens:
        t = np.linspace(0, 1, 260); q = np.linspace(0, 1, 60); T, Q = np.meshgrid(t, q); L_ = s * 2 + math.pi * w; l = T * L_; ang = np.clip((l - s) / w, 0, math.pi); px = c + np.where(l < s, w, np.where(l > s + math.pi * w, -w, w * np.cos(ang))); pz = np.where(l < s, l, np.where(l > s + math.pi * w, L_ - l, s + w * np.sin(ang) / .86)); e = .02 * bricks((Q * depth).ravel(), l.ravel(), .5, .3, seed + 3).reshape(T.shape) / .034; i = np.arange(T.size).reshape(T.shape); mesh(name + " inside", np.stack([px + e * np.sign(px - c), y - .03 + Q * depth, pz], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4), STONE)
arcade("arcade", 9.1, -7.5, 8.5, 5.4, ((-2.33, 1.15, 1.9), (.85, 1.15, 1.9), (4.05, 1.15, 1.9)), .8, 5)
arcade("back wall", 14.2, -8, 9, 5.4, ((-2.6, .8, 1.5), (3.7, .9, 1.6)), .6, 9, 700, 300)
for name, x, s in (("left wall", -5.6, 1), ("right wall", 6.3, -1)):
    U, Z = np.meshgrid(np.linspace(-.5, 15, 800), np.linspace(0, 5.4, 300)); d = bricks(U.ravel(), Z.ravel(), .62, .31, 21 + s); i = np.arange(U.size).reshape(U.shape); f = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4); mesh(name, np.stack([x + s * d, U.ravel(), Z.ravel()], 1), f if s < 0 else f[:, ::-1], STONE)
# ceiling: boards and beams
block("ceiling", (.4, 7, 5.25), (15, 17, .1), WOOD, rough=.02, cuts=20)
for k, y in enumerate((1.4, 3.6, 5.8, 8.0, 11, 13)): block("beam", (.4, y, 4.98), (14.5, .30, .36), WOOD, (0, 0, 0), .03, k * 3.1, 16)
for k, x in enumerate((-3.6, -.8, 2.2, 5)): block("beam", (x, 7, 4.72), (.22, 16, .24), WOOD, (0, 0, 0), .025, k * 5.7 + 1, 16)
# fallen stones along the right pillar and on the floor
rd = random.Random(21)
for k in range(26):
    s = rd.uniform(.12, .46) * (1 if k < 15 else .5); a = rd.random(); x, y = (rd.gauss(3.6, .45), rd.gauss(3.0, .4)) if k < 15 else (rd.gauss(2.6, .6), rd.gauss(3.5, .7)); z = (max(0, .52 - math.hypot(x - 3.9, y - 3.0) * .55)) if k < 15 else 0
    block("fallen stone", (x, y, z + s * .32), (s * rd.uniform(.9, 1.5), s, s * rd.uniform(.55, .85)), STONE, (rd.uniform(-.5, .5), rd.uniform(-.5, .5), rd.uniform(0, 3)), s * .05, k * 7.7, 9, .22)
d, f = ball(2); sv, sf = [], []
for k in range(420):
    y = 1.3 + 7 * rd.random() ** 1.3; x = rd.uniform(-1, 1) * (.6 + y * .62); r = .010 * math.exp(rd.gauss(.3, .6)); p = d * (1 + .35 * noise(d * 1.6 + k * 5.7, 2)[:, None]) * V(rd.uniform(.7, 1.4), rd.uniform(.7, 1.3), rd.uniform(.4, .8)) * r; sv.append(p + V(x, y, r * .3)); sf.append(f + k * len(d))
mesh("gravel", np.concatenate(sv), np.concatenate(sf), FLAG)
# chandeliers on chains
def link(at, turn, s=.045): A, B = np.meshgrid(np.linspace(0, 2 * math.pi, 21)[:-1], np.linspace(0, 2 * math.pi, 9)[:-1]); r = .009 * s / .045; x, z = np.cos(A) * (s * .55 + r * np.cos(B)), np.sin(A) * (s + r * np.cos(B)); y = r * np.sin(B); p = np.stack([x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn), z], -1).reshape(-1, 3) + V(*at); i = np.arange(A.size).reshape(A.shape); j = np.roll(i, -1, 1); k = np.roll(i, -1, 0); return p, np.stack([i, j, np.roll(j, -1, 0), k], -1).reshape(-1, 4)
def chain(name, a, b, s=.045):
    a, b = V(*a), V(*b); n = max(2, int(np.linalg.norm(b - a) / (s * 1.62))); v, f = [], []
    for k in range(n): p, q = link(a + (b - a) * (k + .5) / n, 1.57 * (k % 2) + .3, s); f.append(q + sum(map(len, v))); v.append(p)
    mesh(name, np.concatenate(v), np.concatenate(f), IRON)
FL = [flame_material(f"flame {i}", flame_picture(f"flame {i}", i + 1), 5.0) for i in range(4)]
def fire(at, w, h, k, name="fire", back=0.0):
    at = Vector(at); d = (at - Vector(EYE)); d.z = 0; d.normalize(); at = at + d * back; r = Vector((d.y, -d.x, 0)); me = bpy.data.meshes.new(name); me.from_pydata([at + r * a * w + Vector((0, 0, b * h)) for a, b in ((-.5, 0), (.5, 0), (.5, 1), (-.5, 1))], [], [(0, 1, 2, 3)]); uv = me.uv_layers.new(name="UVMap"); uv.data.foreach_set("uv", [0, 0, 1, 0, 1, 1, 0, 1]); me.materials.append(FL[k % 4]); o = bpy.data.objects.new(name, me); COL.objects.link(o)
    o.visible_diffuse = o.visible_glossy = o.visible_shadow = o.visible_volume_scatter = False
def lamp(name, at, watts, col, size=.08):
    d = bpy.data.lights.new(name, "POINT"); d.energy = watts; d.color = col; d.shadow_soft_size = size; o = bpy.data.objects.new(name, d); COL.objects.link(o); o.location = at; return o
WARM, COLD = (1, .47, .13), (.40, .56, .95)
for k, (x, y, z, R) in enumerate(((2.25, 4.9, 3.15, .42), (-1.5, 7.2, 3.2, .5))):
    lathe("chandelier", [-.02, -.02, .02, .02, -.02], [R - .012, R + .012, R + .012, R - .012, R - .012], IRON, (x, y, z), 96); chain("chandelier chain", (x, y, z + .62), (x, y, 4.9))
    for q in range(3): a = q * 2.094 + .4; chain("chandelier chain", (x + R * math.cos(a), y + R * math.sin(a), z), (x, y, z + .62), .032)
    for q in range(8): a = q * .785 + .2; c = V(x + R * math.cos(a), y + R * math.sin(a), z); stick("chandelier candle", c + V(0, 0, .0), c + V(0, 0, .10), .016, .014, WAX, q); fire(c + V(0, 0, .095), .045, .10, q, "flame")
    lamp("chandelier light", (x, y, z + .2), 26, WARM, .3)
def wall_torch(x, y, z, watts, dx=0, dy=-1):
    d = V(dx, dy, 0); a = V(x, y, z) + d * .05; b = a + d * .16 + V(0, 0, .42); stick("hall torch", a, b, .02, .03, WOOD, 3); band("hall torch ring", a + (b - a) * .45, b - a, .03, .03, .008, IRON); block("hall torch plate", (x, y, z + .10), (.09, .05, .30), IRON, (0, 0, 0), .003, 1, 5); fire(b + V(0, 0, -.10), .22, .40, int(x * 3) % 4, "flame"); fire(b + V(.01, 0, -.08), .16, .28, int(x * 3 + 1) % 4, "flame", back=.02); lamp("torch light", b + d * .10 + V(0, 0, .12), watts, WARM, .06)
wall_torch(-.75, 8.40, 1.75, 95); wall_torch(2.45, 8.40, 1.75, 95); wall_torch(3.38, 3.42, 1.80, 48, -.45, -.9); wall_torch(.6, 14.1, 1.7, 120); wall_torch(-5.35, 5.0, 1.8, 90, 1, 0)
# the brazier's fire belongs to the hall, so that both sides get the same one
B = V(-2.05, 4.75, 1.02); [fire(B + V(dx, 0, dz), w, h, k, back=b) for dx, dz, w, h, k, b in ((0, 0, .46, .80, 0, 0), (.07, 0, .38, .52, 1, -.05), (-.08, 0, .36, .46, 2, -.07), (.02, .02, .30, .60, 3, .04))]
lamp("brazier light", B + V(0, -.02, .42), 240, WARM, .10)
lamp("near torch", (-.55, .55, 2.25), 300, (1, .56, .24), .2); lamp("cold back", (1.0, 11.6, 4.2), 150, COLD, .6); lamp("cold edge", (3.7, 7.4, 3.6), 85, COLD, .3); lamp("cold edge", (-3.4, 7.9, 3.5), 50, COLD, .3)
c = bpy.data.objects.new("camera", bpy.data.cameras.new("camera")); COL.objects.link(c); S.camera = c; c.data.lens = 22; c.location = (0, 0, 1.62); c.rotation_euler = (math.radians(85.5), 0, 0)
b = [(x, y, z) for z in (-.2, 5.3) for y in (-.5, 14.3) for x in (-5.7, 6.4)]; m = bpy.data.materials.new("air"); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); a = t.nodes.new("ShaderNodeVolumeScatter"); a.inputs["Color"].default_value = (.92, .94, 1, 1); a.inputs["Density"].default_value = .010; a.inputs["Anisotropy"].default_value = .3; t.links.new(a.outputs[0], t.nodes.new("ShaderNodeOutputMaterial").inputs["Volume"]); mesh("air", b, [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)], m)
w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.012, .013, .017, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .5
S.render.engine = "CYCLES"; S.cycles.samples = 64; S.cycles.use_denoising = True; S.cycles.max_bounces = 6; S.cycles.transparent_max_bounces = 16; S.cycles.sample_clamp_indirect = 4; S.cycles.volume_bounces = 0; S.cycles.volume_max_steps = 96
S.render.resolution_x, S.render.resolution_y = 1920, 1080; S.view_settings.view_transform = "AgX"; S.view_settings.look = "AgX - Punchy"; S.view_settings.exposure = 0
bpy.ops.wm.save_as_mainfile(filepath=OUT); say("saved", len(bpy.data.objects), "objects")
