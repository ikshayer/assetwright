"""film.py -- outdir first:last:step percent samples : the same slow walk on both sides, with the weapon following a little late. Frames that exist are kept."""
import bpy, sys, os, math; from mathutils import Matrix, Vector, Euler; a = sys.argv[sys.argv.index("--") + 1:]; S = bpy.context.scene; cam = S.camera; R = S.render; f0, f1, st = map(int, a[1].split(":"))
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def eye(f):
    """Smooth walk: weight shifts, no shake; stops as the blow lands."""
    w = ease(f / 30) * (1 - ease((f - 84) / 26)); d = sum(ease(k / 30) * (1 - ease((k - 84) / 26)) for k in range(int(f))) * .0135; s = 2 * math.pi * f / 38; hit = math.exp(-max(0, f - 98) / 9) * (f >= 98)
    p = Vector((.018 * w * math.sin(s / 2), d - .05 * hit, 1.62 - .016 * w * (1 - math.cos(s)) / 2 + .004 * math.sin(f / 22))); r = Euler((math.radians(90 - 6.2 + .18 * w * math.sin(s) + 1.1 * hit * math.cos((f - 98) * .5)), math.radians(.25 * w * math.sin(s / 2)), math.radians(.5 * math.sin(f / 45)))); return Matrix.Translation(p) @ r.to_matrix().to_4x4()
base = cam.matrix_world.copy(); held = [o for o in bpy.data.collections["held"].objects if o.parent is None]; rel = {o: base.inverted() @ o.matrix_world for o in held}
raise_ = lambda f: ease((f - 66) / 20) * (1 - ease((f - 112) / 30))                          # the shield comes up when the sword does
for f in range(f0, f1 + 1, st):
    o = f"{a[0]}/{f:04d}.png"
    if os.path.exists(o): continue
    S.frame_set(f); cam.matrix_world = eye(f); late = eye(max(0, f - 3)); late = Matrix.Translation(cam.matrix_world.translation) @ late.to_quaternion().to_matrix().to_4x4(); w = ease(f / 30) * (1 - ease((f - 84) / 26)); s = 2 * math.pi * f / 38; g = raise_(f)
    for h in held:
        left = "shield" in h.name; t = Matrix.Translation((.006 * w * math.sin(s / 2 + .6), .007 * w * math.sin(s + .8) + .003 * math.sin(f / 20), 0))
        if left: t = Matrix.Translation((.07 * g, .10 * g, -.02 * g)) @ t
        else: t = Matrix.Translation((.03 * g, .014 + .006 * g, .03 * g)) @ t
        h.matrix_world = late @ t @ rel[h]
    if f == f0:
        os.makedirs(a[0], exist_ok=True); R.resolution_percentage = int(a[2]); S.cycles.samples = int(a[3]); R.use_persistent_data = True; p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.get_devices(); [setattr(d, "use", d.type == "OPTIX") for d in p.devices]; S.cycles.device = "CPU" if os.environ.get("ONCPU") else "GPU"
    R.filepath = o + ".tmp.png"; bpy.ops.render.render(write_still=True); os.replace(o + ".tmp.png", o)
