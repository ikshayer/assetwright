# ground.py (runs inside scene.py) : a worn flagstone floor with real relief, and the dirt that ties everything standing on it together. Used on both sides.
import numpy as np
SLAB, TURN = 5.2 / 4, math.radians(33)                                      # both floor pictures show 4 x 4 slabs, so the relief lines up with the picture
def _h(i, j, s): q = np.sin(i * 127.1 + j * 311.7 + s * 74.7) * 43758.5453; return q - np.floor(q)
def vn(x, y, s=0):
    i, j = np.floor(x), np.floor(y); u, v = x - i, y - j; u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    return ((_h(i, j, s) * (1 - u) + _h(i + 1, j, s) * u) * (1 - v) + (_h(i, j + 1, s) * (1 - u) + _h(i + 1, j + 1, s) * u) * v) * 2 - 1
def fb(x, y, s=0, n=4): return sum(vn(x * 2 ** k + 17 * k, y * 2 ** k - 9 * k, s + k) * .5 ** k for k in range(n)) / 1.6
def sm(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def relief(x, y):
    """Height in metres and how much loose dirt covers each point."""
    x, y = np.asarray(x, float), np.asarray(y, float); c, s = math.cos(TURN), math.sin(TURN); a, b = (c * x - s * y) / SLAB, (s * x + c * y) / SLAB; i, j = np.floor(a), np.floor(b); p, q = a - i, b - j
    e = np.minimum(np.minimum(p, 1 - p), np.minimum(q, 1 - q)) * SLAB + .016 * fb(x * 9, y * 9, 3) + .010 * vn(x * 34, y * 34, 5)          # ragged edges
    top = .034 * (_h(i, j, 1) - .5) + .030 * (p - .5) * (_h(i, j, 2) - .5) * 2 + .030 * (q - .5) * (_h(i, j, 3) - .5) * 2 - .030 * (_h(i, j, 4) > .84)      # slabs settled unevenly
    top = top + .013 * fb(x * 1.7, y * 1.7, 7) + .0095 * fb(x * 8, y * 8, 11) + .0048 * fb(x * 38, y * 38, 13, 3) - .010 * sm(fb(x * 5, y * 5, 17), .30, .55)       # worn hollows, pits
    ci, cj = np.round(a), np.round(b); near = np.hypot(a - ci, b - cj) * SLAB + .05 * fb(x * 7, y * 7, 19); r = .30 * np.maximum(0, _h(ci + .3 * i, cj + .3 * j, 6) - .45); broken = 1 - sm(near, r - .02, r + .012)
    split = np.abs(fb(x * .9 + 4, y * .9, 23, 5)); top = top - .016 * (1 - sm(split, .004, .020)) * (_h(i, j, 8) > .45) - .030 * broken - .040 * (1 - sm(e, .004, .034))
    heap = np.exp(-(((x - 3.6) / 1.9) ** 2 + ((y - 4.2) / 2.0) ** 2)); dirt = -.021 + .017 * fb(x * 1.1, y * 1.1, 29) + .006 * fb(x * 7, y * 7, 31) + .0036 * vn(x * 45, y * 45, 37) + .030 * heap
    return np.maximum(top, dirt), sm(dirt - top, -.006, .006)
def fz(x, y): return float(relief(x, y)[0])
def spread(lo, hi, a, b, fine, coarse):
    """Points close together where the player looks, wider apart elsewhere."""
    out = [np.arange(lo, a, coarse)] if a > lo else []; f0, f1 = max(lo, a), min(hi, b)
    if f1 > f0: out.append(np.arange(f0, f1, fine))
    if hi > b: out.append(np.arange(max(lo, b), hi, coarse))
    return np.append(np.concatenate(out), hi)
def slab(name, x0, y0, x1, y1):
    X, Y = np.meshgrid(spread(x0, x1, -4.4, 4.6, .018, .07), spread(y0, y1, 1.0, 8.6, .018, .07)); Z, D = relief(X, Y); ny, nx = X.shape; k = np.arange(nx * ny).reshape(ny, nx); f = np.stack([k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]], -1).reshape(-1, 4)
    me = bpy.data.meshes.new(name); me.vertices.add(nx * ny); me.vertices.foreach_set("co", np.stack([X, Y, Z], -1).ravel()); me.loops.add(f.size); me.loops.foreach_set("vertex_index", f.ravel()); me.polygons.add(len(f)); me.polygons.foreach_set("loop_start", np.arange(0, f.size, 4)); me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool)); me.attributes.new("dirt", "FLOAT", "POINT").data.foreach_set("value", D.ravel()); me.materials.append(FLOOR); o = bpy.data.objects.new(name, me); COL.objects.link(o); return o
def mean(im): p = np.empty(im.size[0] * im.size[1] * 4, np.float32); im.pixels.foreach_get(p); p = p.reshape(-1, 4)[::7]; p = p[p[:, 3] > .5, :3]; p = p[p.sum(1) > .02]; return np.where(p <= .04045, p / 12.92, ((p + .055) / 1.055) ** 2.4).mean(0)
LUM = np.array((.2126, .7152, .0722)); FTINT = np.array((1.02, .98, .90)); FTINT = tuple(float(q) for q in FTINT * .125 / (mean(image("dun-floor")) * FTINT @ LUM)); STONEC = Vector([float(q) for q in mean(image("dun-floor")) * np.array(FTINT) * .85]); DIRTC = Vector((STONEC.x * .92, STONEC.y * .87, STONEC.z * .78)); print("FLOOR colour", [round(q, 3) for q in STONEC])
def paint_mean(m):
    """The average brightness of a material made of code patterns instead of a picture: the middle of the colours it mixes."""
    c = [i.default_value[:3] for n in m.node_tree.nodes if n.type == "MIX" and n.data_type == "RGBA" for i in (n.inputs[6], n.inputs[7]) if not i.is_linked]; return float(np.mean(c, 0) @ np.array((.2126, .7152, .0722))) if c else .30
class Paint:
    """Small helper to layer things over a material's colour."""
    def __init__(s, m): s.t = m.node_tree; s.b = next(n for n in s.t.nodes if n.type == "BSDF_PRINCIPLED"); s.N = s.t.nodes.new; s.L = s.t.links.new; l = s.b.inputs["Base Color"].links; s.c = l[0].from_socket if l else None
    def noise(s, scale, lo, hi, much=1.0, coord="Object", detail=8):
        g = s.N("ShaderNodeNewGeometry").outputs["Position"] if coord == "World" else s.N("ShaderNodeTexCoord").outputs[coord]; n = s.N("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail; n.inputs["Roughness"].default_value = .65; s.L(g, n.inputs[0]); return s.range(n.outputs[0], lo, hi, 0, much)
    def range(s, v, a, b, c, d): r = s.N("ShaderNodeMapRange"); [setattr(r.inputs[k], "default_value", q) for k, q in (("From Min", a), ("From Max", b), ("To Min", c), ("To Max", d))]; s.L(v, r.inputs[0]); return r.outputs[0]
    def math(s, op, a, b): n = s.N("ShaderNodeMath"); n.operation = op; [s.L(q, n.inputs[k]) if hasattr(q, "node") else setattr(n.inputs[k], "default_value", q) for k, q in enumerate((a, b))]; return n.outputs[0]
    def over(s, colour, much, blend="MIX"):
        x = s.N("ShaderNodeMix"); x.data_type = "RGBA"; x.blend_type = blend; s.L(much, x.inputs[0]) if hasattr(much, "node") else setattr(x.inputs[0], "default_value", much); s.L(s.c, x.inputs[6]); s.L(colour, x.inputs[7]) if hasattr(colour, "node") else setattr(x.inputs[7], "default_value", (*colour, 1)); s.c = x.outputs[2]
    def up(s): g = s.N("ShaderNodeSeparateXYZ"); s.L(s.N("ShaderNodeNewGeometry").outputs["Normal"], g.inputs[0]); return g.outputs[2]
    def grit(s, height, strength, distance):
        u = s.N("ShaderNodeBump"); u.inputs["Strength"].default_value = strength; u.inputs["Distance"].default_value = distance; s.L(height, u.inputs["Height"]); l = s.b.inputs["Normal"].links
        if l: s.L(l[0].from_socket, u.inputs["Normal"])
        s.L(u.outputs[0], s.b.inputs["Normal"])
    def done(s, rough=.96, spec=.12, metal=None):
        s.L(s.c, s.b.inputs["Base Color"])
        for k, v in (("Roughness", rough), ("Specular IOR Level", spec), ("Metallic", metal)):
            if v is None: continue
            for l in list(s.b.inputs[k].links): s.t.links.remove(l)
            s.b.inputs[k].default_value = v
def dirty_floor(m):
    p = Paint(m); a = p.N("ShaderNodeAttribute"); a.attribute_name = "dirt"; g = p.noise(38, .3, .7, 1, "World"); h = p.noise(3.1, .40, .66, .75, "World"); k = p.math("MAXIMUM", a.outputs["Fac"], h); k = p.math("MULTIPLY", k, p.range(g, 0, 1, .62, 1.0))
    c = p.N("ShaderNodeMix"); c.data_type = "RGBA"; p.L(p.noise(9, .3, .7, 1, "World"), c.inputs[0]); c.inputs[6].default_value = (*(DIRTC * .70), 1); c.inputs[7].default_value = (*(DIRTC * 1.25), 1); p.over(c.outputs[2], k); p.grit(g, .55, .006); p.grit(p.noise(150, .3, .7, 1, "World", 3), .5, .002); p.done()
def match_floor(me, k, gain=1.0, dust=.7):
    """Pull a thing's colour towards the floor's own (keeping its light and dark detail), with dust lying on top."""
    for m in me.materials:
        if m is None or m.get("floor"): continue
        m["floor"] = True; p = Paint(m)
        if p.c is None: v = p.b.inputs["Base Color"].default_value; q = p.N("ShaderNodeRGB"); q.outputs[0].default_value = v; p.c = q.outputs[0]
        ims = [n.image for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image and n.image.colorspace_settings.name == "sRGB"]; av = float(mean(ims[0]) @ np.array((.2126, .7152, .0722))) if ims else paint_mean(m)
        w = p.N("ShaderNodeRGBToBW"); p.L(p.c, w.inputs[0]); x = p.N("ShaderNodeVectorMath"); x.operation = "SCALE"; x.inputs[0].default_value = STONEC * gain; p.L(p.range(w.outputs[0], 0, av * 2, .25 if ims else .95, 1.75), x.inputs["Scale"]); p.over(x.outputs[0], k)
        lie = p.math("MULTIPLY", p.range(p.up(), -.1, .75, 0, 1), p.noise(11, .28, .55, dust, "World")); p.over(DIRTC * 1.1, lie); p.grit(p.noise(60, .3, .7, 1, "World"), .5, .004); p.done(metal=0)
def weather(m, coord="Generated", size=1.0, bone=.7, feet=True):
    """Centuries underground: dark grime in blotches, pits, scratches, and floor dirt climbing from the feet."""
    p = Paint(m)
    if p.c is None: q = p.N("ShaderNodeRGB"); q.outputs[0].default_value = p.b.inputs["Base Color"].default_value; p.c = q.outputs[0]
    h = p.N("ShaderNodeHueSaturation"); h.inputs["Saturation"].default_value = .72; p.L(p.c, h.inputs["Color"]); p.c = h.outputs[0]
    p.over((.55, .44, .33), p.noise(5 * size, .38, .60, bone, coord), "MULTIPLY"); p.over((.34, .25, .18), p.noise(17 * size, .46, .62, .80, coord), "MULTIPLY"); p.over((.10, .07, .05), p.noise(60 * size, .54, .66, .75, coord), "MULTIPLY")
    if feet: z = p.N("ShaderNodeSeparateXYZ"); p.L(p.N("ShaderNodeTexCoord").outputs[coord], z.inputs[0]); p.over(DIRTC * 1.15, p.math("MULTIPLY", p.range(z.outputs[2], .0, .38, .95, 0), p.noise(13 * size, .30, .55, 1, coord)))
    p.over(DIRTC * 1.2, p.math("MULTIPLY", p.range(p.up(), .1, .9, 0, 1), p.noise(8 * size, .35, .6, .6, coord))); p.grit(p.noise(34 * size, .35, .65, 1, coord), .9, .010); p.grit(p.noise(130 * size, .35, .65, 1, coord, 4), .7, .003); p.done(metal=0)
def erode(o, by=.006, size=.035):
    """Eat into the smooth surface itself, before the skeleton moves it."""
    for n, (s, k) in enumerate(((size, by), (size * .35, by * .5))):
        t = bpy.data.textures.new(f"erode {n}", "CLOUDS"); t.noise_scale = s; t.noise_depth = 3; d = o.modifiers.new(f"erode {n}", "DISPLACE"); d.texture = t; d.texture_coords = "LOCAL"; d.strength = k / max(1e-6, o.matrix_world.to_scale().x); d.mid_level = .62; o.modifiers.move(len(o.modifiers) - 1, n)
