"""kit.py: noise, solids, materials and small shape helpers, all plain numpy and Blender. Shared by the hall and the code-only assets."""
import bpy, bmesh, json, math, random, sys, time
import numpy as np, openvdb
from pathlib import Path
from mathutils import Matrix, Vector
HERE = Path(__file__).resolve().parent
T0 = time.time()
S = bpy.context.scene; COL = S.collection; EYE = np.array([0, 0, 1.62])
V = lambda *a: np.array(a, float)
def say(*a): print("BUILD %5.1fs" % (time.time() - T0), *a, flush=True)

# ---------- noise in numpy
def _hash(i, j, k, s):
    h = (i.astype(np.int64) * 374761393 + j.astype(np.int64) * 668265263 + k.astype(np.int64) * 2147483647 + s * 1274126177) & 0xffffffff
    h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff
    return h ^ (h >> 16)
def noise(p, s=0):
    """Smooth gradient noise, about -1..1, for points (n, 3)."""
    i = np.floor(p).astype(np.int64); f = p - i; w = f * f * f * (f * (f * 6 - 15) + 10); out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                h = _hash(i[:, 0] + a, i[:, 1] + b, i[:, 2] + c, s)
                g = ((h & 1023) / 511.5 - 1) * (f[:, 0] - a) + (((h >> 10) & 1023) / 511.5 - 1) * (f[:, 1] - b) + (((h >> 20) & 1023) / 511.5 - 1) * (f[:, 2] - c)
                out = out + g * (w[:, 0] if a else 1 - w[:, 0]) * (w[:, 1] if b else 1 - w[:, 1]) * (w[:, 2] if c else 1 - w[:, 2])
    return out * 1.3
def fbm(p, n=4, s=0): return sum(noise(p * 2.03 ** k + 7.1 * k, s + k) * .5 ** k for k in range(n))
def ridged(p, n=3, s=0): return sum((1 - np.abs(noise(p * 2.07 ** k + 3.3 * k, s + k)) * 2) * .5 ** k for k in range(n)) / 1.6
def smooth(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

# ---------- meshes
def mesh(name, v, f, mat, at=(0, 0, 0), flat=False):
    me = bpy.data.meshes.new(name); v = np.asarray(v, np.float32); f = np.asarray(f, np.int32)
    me.vertices.add(len(v)); me.vertices.foreach_set("co", v.ravel()); n = f.shape[1]
    me.loops.add(f.size); me.loops.foreach_set("vertex_index", f.ravel()); me.polygons.add(len(f)); me.polygons.foreach_set("loop_start", np.arange(0, f.size, n)); me.polygons.foreach_set("loop_total", np.full(len(f), n))
    me.update(calc_edges=True); me.polygons.foreach_set("use_smooth", [not flat] * len(f)); me.materials.append(mat); o = bpy.data.objects.new(name, me); COL.objects.link(o); o.location = at; return o
def co(o): a = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get("co", a); return a.reshape(-1, 3).astype(float)
def nor(o): a = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get("normal", a); return a.reshape(-1, 3).astype(float)
def move(o, v): o.data.vertices.foreach_set("co", np.asarray(v, np.float32).ravel()); o.data.update()
def attr(o, name, x): o.data.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", np.asarray(x, np.float32))
def grid(name, nx, ny, f, mat):
    u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny)); i = np.arange(nx * ny).reshape(ny, nx)
    return mesh(name, f(u.ravel(), v.ravel()), np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4), mat)
BALLS = {}
def ball(n):
    if n not in BALLS:
        b = bmesh.new(); bmesh.ops.create_icosphere(b, subdivisions=n, radius=1); b.verts.ensure_lookup_table()
        BALLS[n] = np.array([v.co[:] for v in b.verts]), np.array([[v.index for v in f.verts] for f in b.faces]); b.free()
    return BALLS[n]

# ---------- solid shapes: distances on a grid, melted together, then turned into a skin
class Solid:
    def __init__(s, lo, hi, step):
        s.lo, s.h = V(*lo), step; s.ax = [np.arange(l, h, step, dtype=np.float32) for l, h in zip(lo, hi)]; s.d = np.full([len(a) for a in s.ax], .5, np.float32)
    def put(s, lo, hi, f, k=.02, cut=False):
        pad = k * 2 + s.h * 4; q = [slice(int(np.clip(np.searchsorted(a, l - pad), 0, len(a))), int(np.clip(np.searchsorted(a, h + pad), 0, len(a)))) for a, l, h in zip(s.ax, lo, hi)]
        X, Y, Z = np.meshgrid(*[a[i] for a, i in zip(s.ax, q)], indexing="ij", sparse=True)
        if min(len(a[i]) for a, i in zip(s.ax, q)) == 0: return
        d = f(X, Y, Z); a = -s.d[tuple(q)] if cut else s.d[tuple(q)]; h = np.clip(.5 + .5 * (a - d) / k, 0, 1); r = a * (1 - h) + d * h - k * h * (1 - h); s.d[tuple(q)] = -r if cut else r
    def bone(s, a, b, ra, rb=None, k=.02, cut=False, squash=None):
        a, b = V(*a), V(*b); rb = ra if rb is None else rb; ab = b - a; L = max(ab @ ab, 1e-9); m = max(ra, rb)
        def f(X, Y, Z):
            t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1] + (Z - a[2]) * ab[2]) / L, 0, 1); return np.sqrt((X - a[0] - t * ab[0]) ** 2 + (Y - a[1] - t * ab[1]) ** 2 + (Z - a[2] - t * ab[2]) ** 2) - (ra + (rb - ra) * t)
        s.put(np.minimum(a, b) - m, np.maximum(a, b) + m, f, k, cut)
    def egg(s, c, r, k=.02, cut=False, turn=None):
        c, r = V(*c), V(*r); R = np.eye(3) if turn is None else np.array(turn); m = r.max()
        def f(X, Y, Z):
            p = [X - c[0], Y - c[1], Z - c[2]]; q = [(R[0, i] * p[0] + R[1, i] * p[1] + R[2, i] * p[2]) / r[i] for i in range(3)]; n = np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2); return (n - 1) * r.min()
        s.put(c - m, c + m, f, k, cut)
    def box(s, c, half, round_=.02, k=.02, cut=False):
        c, half = V(*c), V(*half)
        def f(X, Y, Z):
            q = [np.abs(X - c[0]) - half[0] + round_, np.abs(Y - c[1]) - half[1] + round_, np.abs(Z - c[2]) - half[2] + round_]; return np.sqrt(np.maximum(q[0], 0) ** 2 + np.maximum(q[1], 0) ** 2 + np.maximum(q[2], 0) ** 2) + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0) - round_
        s.put(c - half, c + half, f, k, cut)
    def skin(s, name, mat, finer=0):
        g = openvdb.FloatGrid(.5); g.copyFromArray(s.d); p, q = g.convertToQuads(0.0); p = p * s.h + s.lo
        a, b, c = p[q[:, 0]], p[q[:, 1]], p[q[:, 2]]
        if (np.cross(b - a, c - a) * a).sum() < 0: q = q[:, ::-1]
        o = mesh(name, p, q, mat)
        if finer:
            b = bpy.data.objects[o.name]; m = b.modifiers.new("s", "SUBSURF"); m.levels = finer; me = bpy.data.meshes.new_from_object(b.evaluated_get(bpy.context.evaluated_depsgraph_get())); b.modifiers.clear(); b.data = me
        return o

# ---------- materials, all from Blender's own noise
def material(name, dark, light, scale=2.0, stretch=(1, 1, 1), rough=.8, bump=.5, fine=30.0, dirt=(.05, .035, .022), dirty=.5, metal=0, wear=1.0, own=None, tint=0, spec=.4):
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; N, L = t.nodes.new, t.links.new; b = t.nodes["Principled BSDF"]
    def ma(op, a, c, clamp=False):
        n = N("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for i, q in enumerate((a, c)):
            if isinstance(q, (int, float)): n.inputs[i].default_value = q
            else: L(q, n.inputs[i])
        return n.outputs[0]
    def tex(sc, det, vec, rg=.6): n = N("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = sc; n.inputs["Detail"].default_value = det; n.inputs["Roughness"].default_value = rg; L(vec, n.inputs["Vector"]); return n.outputs[0]
    def mix(f, a, c, mode="MIX"):
        n = N("ShaderNodeMix"); n.data_type = "RGBA"; n.blend_type = mode
        for i, q in ((0, f), (6, a), (7, c)):
            if isinstance(q, (int, float)): n.inputs[i].default_value = q
            elif isinstance(q, tuple): n.inputs[i].default_value = (*q, 1)
            else: L(q, n.inputs[i])
        return n.outputs[2]
    def step(x, lo, hi): n = N("ShaderNodeMapRange"); n.interpolation_type = "SMOOTHSTEP"; L(x, n.inputs[0]); n.inputs[1].default_value = lo; n.inputs[2].default_value = hi; return n.outputs[0]
    g = N("ShaderNodeNewGeometry"); c = N("ShaderNodeTexCoord"); mp = N("ShaderNodeMapping"); L(c.outputs["Object"], mp.inputs[0]); mp.inputs["Scale"].default_value = stretch; w = mp.outputs[0]
    big, mid, small = tex(scale, 6, w), tex(scale * 4.3, 8, w, .7), tex(fine, 6, w, .75)
    col = mix(step(big, .36, .64), dark, light); col = mix(.55, col, mix(step(mid, .3, .7), (.42, .40, .38), (1.25, 1.2, 1.15)), "MULTIPLY"); col = mix(.5, col, mix(step(small, .3, .7), (.5, .5, .5), (1.3, 1.3, 1.3)), "MULTIPLY")
    if own:
        a = N("ShaderNodeAttribute"); a.attribute_name = own; col = mix(1.0, col, mix(a.outputs["Fac"], (.22, .17, .12), (1.25, 1.22, 1.18)), "MULTIPLY")
    if wear: p = g.outputs["Pointiness"]; col = mix(step(p, .50, .56), col, mix(.6, col, (1.9, 1.8, 1.7), "MULTIPLY")); col = mix(ma("MULTIPLY", ma("SUBTRACT", 1.0, step(p, .40, .495)), wear), col, dirt)
    if dirty: col = mix(ma("MULTIPLY", step(tex(scale * 1.7, 7, w, .7), .5, .66), dirty), col, dirt)
    L(col, b.inputs["Base Color"]); L(ma("ADD", ma("MULTIPLY", mid, .3), rough - .15), b.inputs["Roughness"]); b.inputs["Metallic"].default_value = metal; b.inputs["Specular IOR Level"].default_value = spec
    if bump: h = ma("ADD", ma("MULTIPLY", mid, 1.0), ma("MULTIPLY", small, .45)); n = N("ShaderNodeBump"); n.inputs["Strength"].default_value = bump; n.inputs["Distance"].default_value = .25 / (scale * 4.3); L(h, n.inputs["Height"]); L(n.outputs[0], b.inputs["Normal"])
    return m
def block(name, c, size, mat, turn=(0, 0, 0), rough=.02, seed=0, cuts=9, bevel=.12):
    b = bmesh.new(); bmesh.ops.create_cube(b, size=2); bmesh.ops.subdivide_edges(b, edges=b.edges[:], cuts=cuts, use_grid_fill=True); b.verts.ensure_lookup_table(); p = np.array([v.co[:] for v in b.verts]); f = np.array([[v.index for v in q.verts] for q in b.faces]); b.free()
    h = V(*size) / 2; w = p * h; m = min(h) * bevel; q = np.sign(w) * np.maximum(np.abs(w) - (h - m), 0); L_ = np.linalg.norm(q, axis=1, keepdims=True); w = np.where(L_ > m, w - q + q / np.maximum(L_, 1e-9) * m, w)
    w = w + rough * np.stack([noise(w * (1.6 / max(max(size) * .3, .1)) + seed * 3.7, 30 + i) + .5 * noise(w * (6 / max(max(size) * .3, .1)) + seed, 33 + i) for i in range(3)], 1); R = np.array(Matrix.Rotation(turn[2], 3, "Z") @ Matrix.Rotation(turn[1], 3, "Y") @ Matrix.Rotation(turn[0], 3, "X")); o = mesh(name, w, f, mat, c); o.matrix_world = Matrix.Translation(Vector(c)) @ Matrix(R).to_4x4(); return o
def lathe(name, zs, rs, mat, at, seg=432, shape=None):
    a = np.linspace(0, 2 * math.pi, seg + 1)[:-1]; A, Z = np.meshgrid(a, zs); R = np.repeat(np.array(rs)[:, None], seg, 1)
    if shape: R = R + shape(A, Z)
    i = np.arange(len(zs) * seg).reshape(len(zs), seg); j = np.roll(i, -1, 1); return mesh(name, np.stack([R * np.cos(A), R * np.sin(A), Z], -1).reshape(-1, 3), np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4), mat, at)
def flame_picture(name, seed, w=384, h=640):
    v, u = np.mgrid[0:h, 0:w]; u = (u + .5) / w * 2 - 1; v = (v + .5) / h; P = lambda a, b, s: noise(np.stack([(u * a).ravel() + seed * 9.1, (v * b).ravel() - seed, np.full(u.size, seed * 1.7)], 1), s).reshape(u.shape)
    x = u + v * (.55 * P(1.1, 2.2, 1) + .28 * P(2.6, 5, 2) + .10 * P(6, 11, 3)); wide = .62 * np.minimum(1, (v / .14)) ** .5 * np.clip(1 - v, 0, 1) ** .9 + 1e-3; body = 1 - np.abs(x) / wide
    lick = .5 + .5 * ridged(np.stack([(x * 3.1).ravel() + seed, (v * 2.7).ravel(), np.full(u.size, seed * 2.3)], 1), 3, 5).reshape(u.shape); heat = np.clip(body, 0, 1) ** .55 * (1.16 - .55 * v) * (.16 + 1.0 * lick) - .55 * v * np.clip(.5 + 1.3 * P(3.2, 3.6, 7), 0, 1); heat = np.clip(heat, 0, 1.1)
    a = smooth(heat, .20, .50) * .96; rgb = np.stack([np.interp(heat, [.2, .45, .8, 1.05], c) for c in ((.62, 1, 1, 1), (.045, .15, .34, .62), (.0015, .006, .030, .16))], -1) * np.interp(heat, [.2, .5, 1], [.12, .30, .95])[..., None]
    im = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True); im.colorspace_settings.name = "Non-Color"; im.alpha_mode = "CHANNEL_PACKED"; im.pixels.foreach_set(np.dstack([rgb, a]).astype(np.float32).ravel()); im.pack(); return im
def flame_material(name, im, strength):
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); N, L = t.nodes.new, t.links.new; i = N("ShaderNodeTexImage"); i.image = im; e, c, x, o = N("ShaderNodeEmission"), N("ShaderNodeBsdfTransparent"), N("ShaderNodeMixShader"), N("ShaderNodeOutputMaterial")
    e.inputs[1].default_value = strength; L(i.outputs[0], e.inputs[0]); L(i.outputs[1], x.inputs[0]); L(c.outputs[0], x.inputs[1]); L(e.outputs[0], x.inputs[2]); L(x.outputs[0], o.inputs[0]); return m
def winding(name, a, b, r, W, turns, mat, seed, seg=72, rings=None):
    """Cloth wound round a stick from a to b: overlapping turns with raised edges."""
    a, b = V(*a), V(*b); L_ = np.linalg.norm(b - a); w = (b - a) / L_; s = np.cross(w, V(.3, .9, .1)); s /= np.linalg.norm(s); t = np.cross(w, s); rings = rings or int(L_ / .0022); A, Z = np.meshgrid(np.linspace(0, 2 * math.pi, seg + 1)[:-1], np.linspace(0, 1, rings)); q = Z * L_ / W + A / (2 * math.pi) * turns; wob = noise(np.stack([np.cos(A).ravel() * 1.5, np.sin(A).ravel() * 1.5, Z.ravel() * 7 + seed], 1), 2).reshape(A.shape); q = q + .55 * wob; fr = q - np.floor(q)
    R = r * (1.06 + .16 * wob - .22 * smooth(Z, .82, 1) - .10 * (1 - smooth(Z, 0, .08))) + .0032 * smooth(fr, 0, .08) * (1 - .55 * fr) - .0016 * (fr > .95) + .0012 * np.sin(fr * 26 + 9 * wob); R = R * np.where((Z < .004) | (Z > .996), .1, 1); p = a + (b - a) * Z[..., None] + R[..., None] * (np.cos(A)[..., None] * s + np.sin(A)[..., None] * t); i = np.arange(A.size).reshape(A.shape); j = np.roll(i, -1, 1); o = mesh(name, p.reshape(-1, 3), np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4), mat);
    h = (np.sin(np.floor(q) * 78.2 + seed) * 43758.5) % 1; attr(o, "strip", (np.clip(.35 + .6 * h, 0, 1) * (1 - .8 * (fr > .9)) * (1 - .55 * (fr < .05))).ravel()); return o
def stick(name, a, b, ra, rb, mat, seed=0, sides=7):
    a, b = V(*a), V(*b); w = (b - a) / np.linalg.norm(b - a); s = np.cross(w, V(.3, .9, .1)); s /= np.linalg.norm(s); t = np.cross(w, s); A, Z = np.meshgrid(np.linspace(0, 2 * math.pi, 85)[:-1], np.linspace(0, 1, 90)); R = (ra + (rb - ra) * Z) * (1 + .05 * np.cos(A * sides) + .10 * noise(np.stack([np.cos(A).ravel() * 2.4, np.sin(A).ravel() * 2.4, Z.ravel() * 2 + seed], 1), 5).reshape(A.shape)); R = R * np.where((Z == 0) | (Z == 1), .02, 1); i = np.arange(A.size).reshape(A.shape); j = np.roll(i, -1, 1)
    M = np.stack([s, t, w], 1); o = mesh(name, np.stack([R * np.cos(A), R * np.sin(A), Z * np.linalg.norm(b - a)], -1).reshape(-1, 3), np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4), mat); o.matrix_world = Matrix.Translation(Vector(a)) @ Matrix(M).to_4x4(); return o
def band(name, c, axis, r, w, thick, mat):
    c, axis = V(*c), V(*axis); axis /= np.linalg.norm(axis); o = lathe(name, [-w / 2, -w / 2, w / 2, w / 2], [r, r + thick, r + thick, r], mat, (0, 0, 0), 64); s = np.cross(axis, V(.3, .9, .1)); s /= np.linalg.norm(s); o.matrix_world = Matrix.Translation(Vector(c)) @ Matrix(np.stack([s, np.cross(axis, s), axis], 1)).to_4x4()
