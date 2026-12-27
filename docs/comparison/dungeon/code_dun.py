"""blender -b --factory-startup --python-exit-code 1 -P code_dun.py -- outdir name [name ...]
The dungeon's pieces and pictures made only from code: no generated or downloaded model, picture or animation. Each piece stands on the floor, facing -y, at its real size."""
import bpy, sys, os; REPO = "E:/Projects/AI-ML/assetwright/docs/comparison"; sys.path.insert(0, REPO + "/scene"); bpy.ops.wm.read_factory_settings(use_empty=True)
from kit import *
OUT, *NAMES = sys.argv[sys.argv.index("--") + 1:]; os.makedirs(OUT, exist_ok=True); PI = math.pi
STONE = material("stone", (.17, .145, .11), (.46, .39, .28), 1.6, rough=.85, bump=.75, fine=30, dirty=.6); GREY = material("grey stone", (.15, .145, .13), (.42, .40, .35), 1.6, rough=.85, bump=.75, fine=30, dirty=.6)
WOOD = material("old wood", (.05, .035, .02), (.24, .165, .10), 6, (1, .10, 1), .82, .65, 55, dirty=.45); WOODZ = material("old wood up", (.05, .035, .02), (.24, .165, .10), 6, (1, 1, .10), .82, .65, 55, dirty=.45)
IRON = material("iron", (.035, .03, .028), (.15, .10, .07), 8, rough=.55, bump=.5, fine=60, metal=.7, dirty=.45, dirt=(.10, .045, .018)); WAX = material("wax", (.40, .32, .20), (.62, .53, .37), 20, rough=.55, bump=.15, dirty=.15, wear=0); LEATHER = material("leather", (.035, .02, .012), (.15, .08, .04), 7, rough=.65, bump=.6, fine=90, dirty=.55)
SKIN = material("bare skin", (.20, .10, .07), (.42, .25, .18), 9, rough=.6, bump=.45, fine=110, dirty=.7, dirt=(.06, .035, .02))
rd = random.Random(4)
def bricks(u, z, w, h, seed, gap=.016, soft=.022):
    p = np.stack([u, z, u * 0 + seed], 1); u = u + .014 * noise(p * 3, 1); z = z + .012 * noise(p * 2.6, 2); r = np.floor(z / h); u = u / w + .5 * (r % 2) + .13 * np.sin(r * 7.3 + seed); c = np.floor(u); fu, fz = (u - c) * w, (z / h - r) * h; e = np.minimum.reduce([fu, w - fu, fz, h - fz]); k = (np.sin(c * 91.7 + r * 47.3 + seed * 13.1) * 43758.5) % 1
    chip = np.maximum(0, noise(p * 7, 3) - .22) * .10; return -.034 * (1 - smooth(e - chip, gap * .4, gap * .4 + soft)) + .022 * (k - .5) + .011 * fbm(p * 5, 4, 4) - .05 * smooth(noise(p * 1.9, 6), .45, .62) * smooth(noise(p * 9, 7), -.1, .3)
def turned(name, H, prof, mat, blocks=None, seg=420, rows=640, seed=3):
    z = np.linspace(0, H, rows); A, Z_ = np.meshgrid(np.linspace(0, 2 * PI, seg + 1)[:-1], z); R = prof(Z_, A)
    if blocks: w, h, n = blocks; d = bricks((A / (2 * PI) * n * w).ravel(), Z_.ravel(), w, h, seed).reshape(A.shape); q = smooth(A / (2 * PI), .985, 1); R = R + d * (1 - q) + d[:, :1] * q
    else: R = R + (.012 * fbm(np.stack([np.cos(A) * R, np.sin(A) * R, Z_], -1).reshape(-1, 3) * 5, 4, seed)).reshape(A.shape)
    i = np.arange(A.size).reshape(A.shape); j = np.roll(i, -1, 1); return mesh(name, np.stack([R * np.cos(A), R * np.sin(A), Z_], -1).reshape(-1, 3), np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4), mat)
bump_ = lambda Z_, c, w: np.exp(-((Z_ - c) / w) ** 2)
def pillar(): turned("pillar", 5.2, lambda Z_, A: .58 + .30 * (1 - smooth(Z_, .34, .40)) + .16 * bump_(Z_, .50, .07) + .10 * bump_(Z_, .68, .05) + .10 * bump_(Z_, 4.55, .06) + .34 * smooth(Z_, 4.62, 4.95) , STONE, (.48, .36, 9))
def clustered(Z_, A, H=5.0, r=.20, R0=.30, n=8): base, cap = 1 - smooth(Z_, .55, .75), smooth(Z_, H - .75, H - .25); c = np.abs(np.cos(A * n / 2)) ** .55; return R0 + r * c * (1 - .8 * np.maximum(base, cap)) + .30 * base + .08 * bump_(Z_, .82, .05) + .07 * bump_(Z_, H - .82, .04) + .34 * cap + .05 * cap * np.maximum(0, np.cos(A * 16)) * (1 - smooth(Z_, H - .3, H - .2))
def pier(): turned("pier", 5.0, lambda Z_, A: clustered(Z_, A), GREY, seg=560)
def arch():
    H, W = 5.0, 1.55                                                                                     # opening half width; two piers and a moulded pointed ring
    for s in (-1, 1): o = turned("arch pier", 2.75, lambda Z_, A: clustered(Z_, A, 2.75, .15, .24), GREY, seg=420, rows=360, seed=5 + s); o.location = (s * (W + .33), 0, 0)
    t = np.linspace(0, 1, 420); q = np.linspace(0, 2 * PI, 97)[:-1]; T, Q = np.meshgrid(t, q); side = np.where(T < .5, -1, 1); u = np.where(T < .5, T * 2, 2 - T * 2); rad = 2 * W + .1; ang = u * math.acos((W + .1 - .05) / rad); cx = -side * (W * 1 - 0) * 1.0; px = side * (rad * np.cos(ang) - W) ; pz = 2.7 + rad * np.sin(ang) * .82
    nx, nz = side * np.cos(ang), np.sin(ang); a = np.cos(Q); b = np.sin(Q); prof = .34 * np.sign(a) * np.abs(a) ** .45; dep = .34 * np.sign(b) * np.abs(b) ** .45; step_ = 1 - .16 * (np.floor((np.abs(b)) * 3.99) % 2) * (a < .2); wedge = np.minimum(np.abs((T * 22) % 1), 1 - np.abs((T * 22) % 1)); g = .022 * (1 - smooth(wedge, .02, .07)); ro = .33 + (prof - g * np.sign(prof)) * step_ + .0
    p = np.stack([px + nx * ro, (dep - g * np.sign(dep)) * step_, pz + nz * ro], -1); p = p + .016 * np.stack([fbm(p.reshape(-1, 3) * 4, 3, k).reshape(T.shape) for k in range(3)], -1); i = np.arange(T.size).reshape(T.shape); j = np.roll(i, -1, 0); f = np.stack([i[:, :-1], i[:, 1:], j[:, 1:], j[:, :-1]], -1).reshape(-1, 4); mesh("arch ring", p.reshape(-1, 3), f, GREY)
def floor_torch():
    stick("post", (0, 0, .16), (0, 0, 1.22), .020, .017, IRON, 1, 4); lathe("collar", [.7, .72, .76, .78], [.018, .034, .034, .018], IRON, (0, 0, 0), 64)
    for k in range(3): a = k * 2.094 + .5; d = V(math.cos(a), math.sin(a), 0); stick("foot", V(0, 0, .24), d * .17 + V(0, 0, .10), .015, .014, IRON, k); stick("foot", d * .17 + V(0, 0, .10), d * .26 + V(0, 0, .015), .014, .016, IRON, k + 5)
    for z, r in ((1.24, .06), (1.36, .10), (1.48, .115)): band("hoop", (0, 0, z), (0, 0, 1), r, .022, .008, IRON)
    for k in range(8): a = k * PI / 4; d = V(math.cos(a), math.sin(a), 0); stick("bar", d * .05 + V(0, 0, 1.22), d * .105 + V(0, 0, 1.37), .007, .007, IRON, k); stick("bar", d * .105 + V(0, 0, 1.37), d * .125 + V(0, 0, 1.53), .007, .006, IRON, k)
def chandelier():
    R = .66; lathe("hoop", [.16, .16, .24, .24, .16], [R - .010, R + .010, R + .010, R - .010, R - .010], IRON, (0, 0, 0), 160); band("top ring", (0, 0, 1.18), (0, 0, 1), .09, .03, .012, IRON); band("eye", (0, 0, 1.31), (0, 1, 0), .05, .02, .012, IRON)
    for k in range(4): a = k * PI / 2 + .4; d = V(math.cos(a), math.sin(a), 0); stick("rod", d * R + V(0, 0, .2), d * .10 + V(0, 0, 1.18), .010, .010, IRON, k)
    for k in range(10):
        a = k * PI / 5 + .1; c = V(math.cos(a), math.sin(a), 0) * (R + .02); h = rd.uniform(.10, .17); lathe("dish", [.235, .25, .27, .26, .245], [.02, .062, .070, .058, .015], IRON, c, 48); lathe("candle", np.linspace(.25, .25 + h, 24), [.034 + .006 * math.exp(-q * .5) for q in range(23)] + [.004], WAX, c, 60, lambda A, Z_: .005 * np.maximum(0, np.sin(A * 5 + k)) * smooth(.25 + h - Z_, 0, h))
def rubble():
    def drum(c, r, L_, tilt, seed): o = turned("drum", L_, lambda Z_, A: r - .03 * bump_(Z_, 0, .03) - .03 * bump_(Z_, L_, .03) - .025 * np.abs(np.cos(A * 9)) ** 4, STONE, seg=300, rows=160, seed=seed); d, f = ball(4); e = [mesh("cap", d * V(r * .985, r * .985, .05) + V(0, 0, z), f, STONE) for z in (.0, L_)]; M = Matrix.Translation(c) @ Matrix.Rotation(tilt[1], 4, "Z") @ Matrix.Rotation(tilt[0], 4, "Y"); [setattr(q, "matrix_world", M) for q in (o, *e)]
    drum((-.9, -.55, .42), .40, 1.0, (1.45, .35), 1); drum((.75, .1, 1.0), .36, .8, (1.2, 2.4), 2); drum((-.2, .7, .3), .42, .9, (1.6, 1.3), 5)
    for k, (c, s) in enumerate((((.55, -.55, .42), (1.0, .7, .75)), ((-.35, .25, .85), (.9, .8, .6)), ((.25, .35, 1.30), (.75, .6, .5)), ((1.15, -.25, .25), (.7, .6, .5)), ((-1.2, .35, .3), (.7, .7, .55)), ((.0, -.95, .22), (.6, .45, .42)))): block("block", c, s, STONE, (rd.uniform(-.35, .35), rd.uniform(-.35, .35), rd.uniform(0, 3)), .03, k * 5.1, 24, .10)
    for k in range(120): a, d = rd.uniform(0, 2 * PI), abs(rd.gauss(0, .85)) + .25; s = rd.uniform(.06, .24); d = min(d, 1.8); block("stone", (d * math.cos(a), d * math.sin(a) * .85, max(0, .85 - d * .62) + s * .25), (s * rd.uniform(.9, 1.6), s, s * rd.uniform(.5, .9)), STONE, (rd.uniform(-1, 1), rd.uniform(-1, 1), rd.uniform(0, 3)), s * .10, k * 3.3, 6, .2)
def boards():
    for y in (-.42, .42): block("bearer", (0, y, .07), (5.4, .12, .12), WOOD, rough=.01, seed=y, cuts=12)
    x = -2.65
    for k in range(24):
        w = rd.uniform(.17, .25); L_ = 1.35 * rd.uniform(.88, 1.06) * (.55 if k in (6, 15) else 1)
        if k != 11: o = block("board", (x + w / 2, rd.uniform(-.06, .06) + (.3 if k in (6, 15) else 0), .155 + rd.uniform(0, .012)), (w - .02, L_, .045), WOOD, (rd.uniform(-.03, .03), rd.uniform(-.04, .04), rd.uniform(-.035, .035)), .010, k * 2.3, 20, .25)
        x += w + .012
def balustrade():
    block("rail", (0, 0, .87), (2.0, .34, .16), GREY, rough=.016, cuts=26); block("foot", (0, 0, .08), (2.0, .34, .16), GREY, rough=.016, seed=4, cuts=26)
    for x in (-.86, .86): block("post", (x, 0, .47), (.28, .28, .66), GREY, rough=.016, seed=x, cuts=16)
    for k in range(5): o = turned("baluster", .64, lambda Z_, A: .055 + .035 * bump_(Z_, .20, .11) + .045 * (1 - smooth(Z_, .03, .06)) + .045 * smooth(Z_, .58, .61) + .02 * bump_(Z_, .50, .02), GREY, seg=96, rows=130, seed=k); o.location = (-.56 + k * .28, 0, .155)
def shield_back():
    d, z0 = .31, .31; Rr, A = np.meshgrid(np.linspace(0, 1, 120), np.linspace(0, 2 * PI, 361)[:-1]); x, z = Rr * d * np.cos(A), Rr * d * np.sin(A); p = np.stack([x, x * 0, z], -1).reshape(-1, 3); y = -.035 * (1 - Rr ** 2) + .003 * fbm(p * 22, 4, 2).reshape(x.shape) + .05; i = np.arange(x.size).reshape(x.shape); j = np.roll(i, -1, 0); mesh("lining", np.stack([x, y - .05 + .035, z + z0], -1).reshape(-1, 3), np.stack([i[:, :-1], i[:, 1:], j[:, 1:], j[:, :-1]], -1).reshape(-1, 4), LEATHER)
    o = lathe("rim", [-.018, -.024, .018, .018, -.018], [d - .022, d + .004, d + .006, d - .022, d - .022], IRON, (0, 0, 0), 200); o.matrix_world = Matrix.Translation((0, .03, z0)) @ Matrix.Rotation(PI / 2, 4, "X"); q, f = ball(2)
    for k in range(20): a = k * PI / 10; mesh("rivet", q * .008 + V((d - .010) * math.cos(a), .005, z0 + (d - .010) * math.sin(a)), f, IRON)
    for x, m, r in ((-.11, LEATHER, .016), (.12, WOODZ, .014)): t = np.linspace(-1, 1, 7); pts = [V(x, -.012 - .055 * (1 - abs(k) ** 3), z0 + k * .085) for k in t]; [stick("grip", a, b, r, r, m, 3) for a, b in zip(pts, pts[1:])]
def barrel():
    turned("barrel", .95, lambda Z_, A: .31 + .085 * (1 - ((Z_ - .475) / .475) ** 2) - .008 * (np.abs(np.sin(A * 10)) < .07), WOODZ, seg=600, rows=140); d, f = ball(4); mesh("lid", d * V(.30, .30, .02) + V(0, 0, .91), f, WOOD)
    for z in (.10, .27, .68, .85): band("hoop", (0, 0, z), (0, 0, 1), .31 + .085 * (1 - ((z - .475) / .475) ** 2) - .003, .045, .010, IRON)
def boulder(): d, f = ball(6); p = d * (1 + .30 * noise(d * 1.4, 2) + .16 * ridged(d * 2.6, 3, 5) + .02 * fbm(d * 14, 3, 7))[:, None]; mesh("boulder", p * V(.55, .5, .45) + V(0, 0, .42), f, STONE)
def wall_torch():
    block("plate", (0, .05, .22), (.09, .03, .36), IRON, rough=.003, cuts=8); stick("arm", (0, .04, .20), (0, -.12, .28), .012, .012, IRON, 2); a, b = V(0, -.10, .0), V(0, -.16, .74); stick("shaft", a, b, .020, .030, WOODZ, 3); band("ring", a + (b - a) * .40, b - a, .031, .035, .008, IRON); winding("cloth", a + (b - a) * .74, b + V(0, -.012, .18), .045, .045, 5, material("tarred cloth", (.03, .022, .015), (.12, .085, .05), 14, rough=.95, bump=.5, fine=150, own="strip", dirty=.6), 3)
def fist():
    """A right hand closed on a stick that runs up through the origin, with the forearm going down and back."""
    M = Solid((-.13, -.11, -.30), (.13, .16, .09), .0022); palm = V(.030, .035, 0); M.egg((.036, .030, 0), (.022, .036, .044), .012); M.bone((.040, .055, -.02), (.055, .12, -.17), .030, .034, .02); M.bone((.055, .12, -.17), (.065, .15, -.29), .036, .045, .02)
    for k, z in enumerate((.034, .012, -.010, -.031)):
        r = (.0105, .011, .0105, .009)[k]; pts = [V(.040, .008, z), V(.030, -.024, z + .002), V(.000, -.032, z), V(-.024, -.018, z - .002), V(-.024, .006, z - .003)]; [M.bone(a, b, r * (1 - .05 * j), r * (1 - .05 * (j + 1)), .005) for j, (a, b) in enumerate(zip(pts, pts[1:]))]; [M.egg(p, (r * 1.10,) * 3, .004) for p in pts[1:3]]
    M.bone((.030, .040, .030), (.000, .030, .050), .014, .0125, .010); M.bone((.000, .030, .050), (-.026, .002, .048), .0125, .010, .005); o = M.skin("fist", SKIN); v = co(o); move(o, v + nor(o) * (.0009 * fbm(v * 90, 3, 3) - .0008 * ridged(v * 60, 2, 8))[:, None])
# ---------- pictures painted with numbers
def save(name, rgb): h, w = rgb.shape[:2]; im = bpy.data.images.new(name, w, h); im.pixels.foreach_set(np.dstack([np.clip(rgb, 0, 1), np.ones((h, w))])[::-1].astype(np.float32).ravel()); im.filepath_raw = f"{OUT}/{name}.png"; im.file_format = "PNG"; im.save()
def paint(name, w, h, n, W, H_, dark, light, seed):
    v, u = np.mgrid[0:n, 0:int(n * w / h)]; u, v = u.ravel() / n * h, v.ravel() / n * h; d = bricks(u, v, W, H_, seed, .022 * H_ / .3, .05 * H_ / .3); p = np.stack([u, v, 0 * u], 1); t = np.clip(.52 + d * 9 + .28 * fbm(p * 1.6, 4, 3) + .20 * fbm(p * 14, 4, 9), 0, 1)[:, None]; c = V(*dark) * (1 - t) + V(*light) * t; c = c * (1 - .45 * smooth(fbm(p * V(1.6, .5, 1), 4, 21), .10, .5))[:, None]; save(name, c.reshape(n, -1, 3))
def dun_wall(): paint("dun-wall", 4.2, 2.8, 1100, .52, .34, (.07, .068, .064), (.66, .64, .60), 3)
def dun_ribbed_vault(): paint("dun-ribbed-vault", 4.2, 2.8, 1100, .42, .20, (.05, .05, .05), (.38, .37, .35), 8)
def dun_floor():
    n = 1400; v, u = np.mgrid[0:n, 0:n] / n * 4.0; p = np.stack([u, v, 0 * u], -1).reshape(-1, 3); u, v = u.ravel() + .02 * noise(p * 2, 1), v.ravel() + .02 * noise(p * 2, 2); fu, fv = u % 1, v % 1; e = np.minimum.reduce([fu, 1 - fu, fv, 1 - fv]) - .03 * np.maximum(0, noise(p * 9, 3) - .2); k = (np.sin(np.floor(u) * 91.7 + np.floor(v) * 47.3) * 43758.5) % 1; crack = np.abs(noise(p * 1.3 + 4, 8) + .25 * noise(p * 6, 9))
    t = np.clip(.55 + .16 * (k - .5) + .28 * fbm(p * 1.8, 5, 4) + .16 * fbm(p * 16, 3, 6), 0, 1) * (.18 + .82 * smooth(e, .006, .022)) * (.45 + .55 * smooth(crack, .0, .012)); save("dun-floor", (V(.10, .085, .07) * (1 - t[:, None]) + V(.62, .55, .46) * t[:, None]).reshape(n, n, 3))
def black(name, im): a = np.empty(len(im.pixels), np.float32); im.pixels.foreach_get(a); a = a.reshape(im.size[1], im.size[0], 4); save(name, (np.clip(a[..., :3] * a[..., 3:], 0, 1) ** (1 / 2.2))[::-1])
def dun_fire(): black("dun-fire", flame_picture("f", 2, 512, 760))
def dun_torch_flame(): black("dun-torch-flame", flame_picture("t", 5, 300, 760))
def dun_cobweb():
    W, H_ = 1200, 800; a = np.zeros((H_, W), np.float32); r = np.random.default_rng(3)
    def line(p, q, s, w=.5):
        n = int(np.hypot(*(q - p)) * 1.3) + 2; t = np.linspace(0, 1, n); x = p[0] + (q[0] - p[0]) * t; y = p[1] + (q[1] - p[1]) * t + s * 4 * t * (1 - t); i, j = np.clip(y.astype(int), 0, H_ - 1), np.clip(x.astype(int), 0, W - 1); a[i, j] = np.maximum(a[i, j], w); return np.stack([x, y], 1)
    top = [line(V(40, 40 + 30 * k), V(1160, 30 + 40 * k), 130 + 60 * k, .8) for k in range(4)]
    for k in range(260): p = top[r.integers(4)]; s = p[r.integers(len(p))]; L_ = r.gamma(2, 80); line(s, s + V(r.normal(0, 40), L_), 0, r.uniform(.15, .7))
    for k in range(700): p = top[r.integers(4)]; s = p[r.integers(len(p))] + V(0, r.gamma(2, 50)); line(s, s + V(r.normal(0, 70), r.normal(0, 25)), r.uniform(5, 30), r.uniform(.1, .4))
    b = (a + np.roll(a, 1, 0) * .5 + np.roll(a, 1, 1) * .5); save("dun-cobweb", np.dstack([np.clip(b, 0, 1) * q for q in (.62, .60, .56)]))
for n in NAMES:
    for o in list(COL.objects): bpy.data.objects.remove(o)
    globals()[n]()
    if n.startswith("dun_"): say(n); continue
    bpy.context.view_layer.update(); objs = [o for o in COL.objects if o.type == "MESH"]; [bpy.data.objects.__getitem__(o.name).select_set(True) for o in objs]; bpy.context.view_layer.objects.active = objs[0]
    for o in objs:                                                                   # wear is painted from each part's own shape, so parts keep their own materials
        o.data = o.data.copy() if o.data.users > 1 else o.data
    bpy.ops.object.join(); o = bpy.context.view_layer.objects.active; bpy.ops.object.transform_apply(location=True, rotation=True, scale=True); o.name = n; bpy.data.libraries.write(f"{OUT}/{n}.blend", {o}, fake_user=True); say(n, len(o.data.polygons), "faces", [round(q, 2) for q in o.dimensions])
