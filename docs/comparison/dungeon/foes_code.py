# foes_code.py (runs inside scene.py) : the same two enemies' places, played by the code-only characters with their code-only clips
def coded(name, at, turn, start, attack=True):
    with bpy.data.libraries.load(str(HERE.parent / "hall/code" / f"{name}.blend")) as (a, b): b.objects = a.objects; b.actions = a.actions
    got = [o for o in b.objects if o]; [COL.objects.link(o) for o in got]; arm = next(o for o in got if o.type == "ARMATURE"); act = {q.name.split(".")[0]: q for q in b.actions}; ad = arm.animation_data or arm.animation_data_create(); [ad.nla_tracks.remove(t) for t in list(ad.nla_tracks)]; ad.action = None
    t = ad.nla_tracks.new(); s = t.strips.new("idle", 0, act["idle"]); s.repeat = start / 60 if attack else 4
    if attack: q = t.strips.new("hit", start, act["sword_attack"]); u = t.strips.new("idle2", int(q.frame_end) + 1, act["idle"]); u.repeat = 3
    e = bpy.data.objects.new(name + " place", None); COL.objects.link(e); [setattr(o, "parent", e) for o in got if o.parent is None]; e.location = at; e.rotation_euler = (0, 0, math.radians(turn)); bpy.context.view_layer.update(); print("CODED", name, list(act)); return e, arm
def held_by(arm, bone, name, height, axis, front, grip, along, off=(0, 0, 0)):
    me = model(name, height=height).copy(); own = [m.copy() for m in me.materials]; me.materials.clear(); [me.materials.append(m) for m in own]; o = bpy.data.objects.new(name, me); COL.objects.link(o); S.frame_set(0); b = arm.pose.bones[bone]; M = arm.matrix_world; h, t = M @ b.head, M @ b.tail; d = (t - h).normalized(); z = Vector(axis).normalized(); y = -Vector(front); y = (y - z * y.dot(z)).normalized(); R = Matrix((y.cross(z), y, z)).transposed().to_4x4()
    W = Matrix.Translation(h + d * along + Vector(off)) @ R @ Matrix.Translation(-Vector((0, 0, grip))); o.parent = arm; o.parent_type = "BONE"; o.parent_bone = bone; bpy.context.view_layer.update(); o.matrix_world = W
_, SA = coded("cmp-skeleton-soldier", (.25, 5.7, fz(.25, 5.7)), -4, 60); held_by(SA, "hand.R", "extra-mace-gpt-image", .8, (-.12, -.72, .68), (0, -1, 0), .15, .085); held_by(SA, "hand.L", "footman-shield", .62, (0, .05, 1), (.25, -1, 0), .31, .05, (.02, -.09, .06))
coded("cmp-executioner", (-1.1, 14.4, .05), 8, 0, attack=False)
for o in list(COL.objects):                                                  # the same wear as on assetwright's side, fitted to models that are built from many small parts
    if o in BEFORE or o.type != "MESH": continue
    for m in o.data.materials:
        if m and not m.get("worn") and "glow" not in m.name: m["worn"] = True; weather(m, "Object", 2.2 if o.parent_type == "BONE" else .6, .3, feet=False)
    if o.parent_type != "BONE" and min(o.dimensions) > .1: erode(o)
