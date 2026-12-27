# held.py (runs inside scene.py) : the mace in the right hand, the round shield on the left arm. Points are camera space: right, up, towards the player.
HELD = bpy.data.collections.new("held"); COL.children.link(HELD); CM = Matrix.Translation(EYE) @ cam.rotation_euler.to_matrix().to_4x4(); TOW = CM.to_3x3()
def cs(x, y, z): return CM @ Vector((x, y, z))
def filthy(m):
    t = m.node_tree; b = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED"); N = t.nodes.new; L = t.links.new; src = b.inputs["Base Color"].links[0].from_socket; c = N("ShaderNodeTexCoord"); out = src
    for size, lo, hi, tone, much in ((7, .42, .60, (.50, .38, .30), .55), (22, .46, .62, (.36, .27, .21), .40), (70, .48, .66, (.28, .20, .15), .45)):
        n = N("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = size; n.inputs["Detail"].default_value = 8; L(c.outputs["Generated"], n.inputs[0]); r = N("ShaderNodeMapRange"); r.inputs["From Min"].default_value = lo; r.inputs["From Max"].default_value = hi; r.inputs["To Max"].default_value = much; L(n.outputs[0], r.inputs[0])
        x = N("ShaderNodeMix"); x.data_type = "RGBA"; x.blend_type = "MULTIPLY"; L(r.outputs[0], x.inputs[0]); L(out, x.inputs[6]); x.inputs[7].default_value = (*tone, 1); out = x.outputs[2]
    L(out, b.inputs["Base Color"])
    for k, v in (("Roughness", .74), ("Metallic", 0)):
        for l in list(b.inputs[k].links): t.links.remove(l)
        b.inputs[k].default_value = v
def fist(at, up, turn, mirror=False):
    """The rigged bare hand closed on a stick through `at` along `up`; `turn` spins it about the stick."""
    with bpy.data.libraries.load(str(CAVE / "hand/gripD.blend")) as (s, d): d.objects = [n for n in s.objects if n in ("Hand rig", "Bare hand")]
    rig = next(o for o in d.objects if o.type == "ARMATURE"); skin = next(o for o in d.objects if o.type == "MESH"); [HELD.objects.link(o) for o in (rig, skin)]
    g, k = Vector(rig["stick"]), Vector(rig["stick_dir"]).normalized(); F = Matrix.Diagonal((-1, 1, 1, 1)) if mirror else Matrix()
    g, k = F @ g, (F.to_3x3() @ k).normalized(); up = Vector(up).normalized(); back = F.to_3x3() @ Vector((0, 0, -1)); back = (back - k * back.dot(k)).normalized(); eye = EYE - Vector(at); eye = (eye - up * eye.dot(up)).normalized(); want = Matrix.Rotation(math.radians(-turn), 3, up) @ eye
    fr = lambda z, x: Matrix((x, z.cross(x), z)).transposed(); r = fr(up, want) @ fr(k, back).inverted(); rig.matrix_world = Matrix.Translation(at) @ r.to_4x4() @ Matrix.Translation(-g) @ F; [filthy(m) for m in skin.data.materials]; return rig, skin
E_ = os.environ; num = lambda k, v: float(E_.get(k, v))
foot, head = cs(.262, -.335, -.60), cs(.232, .335, -.80); up = (head - foot).normalized()
me = model("extra-mace-gpt-image", height=.80, rough=None, tint=(1.7, 1.35, 1.05))
if me is None: bpy.ops.mesh.primitive_cylinder_add(radius=.016, depth=.8, location=(0, 0, .4)); q = bpy.context.object; me = q.data; me.transform(Matrix.Translation((0, 0, .4))); bpy.data.objects.remove(q)
mace = bpy.data.objects.new("mace", me); HELD.objects.link(mace); mace.color = (1, 1, 1, 1); mace.matrix_world = Matrix.Translation(foot - up * .06) @ up.to_track_quat("Z", "Y").to_matrix().to_4x4() @ Matrix.Rotation(math.radians(num("MTURN", 20)), 4, "Z") @ Matrix.Diagonal((1, 1, 1, 1) if CODE else (.74, .74, .97, 1))
if CODE: q = bpy.data.objects.new("fist", model("fist", height=.36)); HELD.objects.link(q); q.matrix_world = Matrix.Translation(foot + up * num("MGRIP", .075)) @ up.to_track_quat("Z", "Y").to_matrix().to_4x4() @ Matrix.Rotation(math.radians(num("CT", 120)), 4, "Z") @ Matrix.Translation((0.0372, 0.057, -0.2975))
else: RH, RS = fist(foot + up * num("MGRIP", .075), up, num("RT", -4), mirror=True)
me = model("dun-shield-back", height=.62, rough=.7, tint=(1.15, .95, .8))
if me:
    sh = bpy.data.objects.new("shield", me); HELD.objects.link(sh); sh.color = (1, 1, 1, 1); c = cs(-.335, -.375, -.70); face = (EYE - c).normalized(); face = (face + TOW @ Vector((.18, .10, 0))).normalized(); sh.matrix_world = Matrix.Translation(c) @ face.to_track_quat("-Y", "Z").to_matrix().to_4x4() @ Matrix.Rotation(math.radians(num("STURN", 0)), 4, "Y") @ Matrix.Rotation(0 if CODE else math.pi, 4, "Z") @ Matrix.Translation((0, 0, -.31))
hl = bpy.data.collections.new("lit held"); [hl.objects.link(o) for o in HELD.objects if o.type == "MESH"]                # the fire's light on what the player holds; it moves with the player
for at, w in ((cs(-.75, .35, -1.15), 13), (cs(.05, .55, -.35), 1.6), (cs(.95, .25, -.9), 2.2)):
    q = lamp(at, w, FIRE, .12, 0, "held light"); COL.objects.unlink(q); HELD.objects.link(q); q.light_linking.receiver_collection = hl
