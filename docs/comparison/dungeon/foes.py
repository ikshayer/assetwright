# foes.py (runs inside scene.py) : assetwright characters, each playing one of its own clips
def foe(name, clip, at, turn, height=None, frame0=0, rough=.75, shade=1.0, weapon=None):
    p = LIB / name / "character.glb"; old = set(bpy.data.objects); acts = set(bpy.data.actions); bpy.ops.import_scene.gltf(filepath=str(p)); new = [o for o in bpy.data.objects if o not in old]; rig = next(o for o in new if o.type == "ARMATURE"); body = max((o for o in new if o.type == "MESH"), key=lambda o: len(o.data.vertices))
    mine = [a for a in bpy.data.actions if a not in acts]; act = next((a for a in mine if a.name.split(".")[0].split("_character")[0].endswith(clip) or clip in a.name), None); print("FOE", name, [a.name for a in mine], "->", act and act.name)
    for o in new:
        if o not in (rig, body) and o.type == "MESH": bpy.data.objects.remove(o)
    ad = rig.animation_data or rig.animation_data_create(); [ad.nla_tracks.remove(t) for t in list(ad.nla_tracks)]; ad.action = None
    if act: st = ad.nla_tracks.new().strips.new(act.name, 1, act); st.frame_start = 1 - frame0; st.repeat = 12
    e = bpy.data.objects.new(name + " place", None); COL.objects.link(e); top = rig
    while top.parent: top = top.parent
    top.parent = e; e.location = at; e.rotation_euler = (0, 0, math.radians(turn))
    for m in body.data.materials:
        b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); l = b.inputs["Base Color"].links
        if l and shade != 1: s = l[0].from_socket; x = m.node_tree.nodes.new("ShaderNodeVectorMath"); x.operation = "SCALE"; x.inputs["Scale"].default_value = shade; m.node_tree.links.new(s, x.inputs[0]); m.node_tree.links.new(x.outputs[0], b.inputs["Base Color"])
        for k in b.inputs["Roughness"].links: m.node_tree.links.remove(k)
        b.inputs["Roughness"].default_value = rough
    return e, rig, body
MON = HERE.parent / "monsters"; sys.path.insert(0, str(MON)); import fight, json, runpy
STAGE = json.loads((MON / "stage.json").read_text(encoding="utf8"))
def fighter(name, at, turn, start, before="idle", shade=1.0, attack=True, frames=200):
    """A monster with its weapons and its own clips: waits, attacks at frame `start`, waits again."""
    G = STAGE[name]; f = MON / "rigs" / f"{name}.blend"; f = f if f.exists() else LIB / name / "character.blend"
    with bpy.data.libraries.load(str(f)) as (x, y): y.objects = x.objects
    got = [o for o in y.objects if o and o.type in ("MESH", "ARMATURE")]; [COL.objects.link(o) for o in got]; arm = next(o for o in got if o.type == "ARMATURE"); skin = next(o for o in got if o.type == "MESH"); arm.animation_data_clear(); bpy.context.view_layer.update(); body = fight.Body(arm); mine = [arm]
    for side, p in G.get("props", {}).items():
        fin = MON / "glb/finished" / f"{p['name']}.glb"; me = model(p["name"], height=p["size"], rough=p.get("rough") or .6, src=str(fin if fin.exists() else MON / "glb" / f"{p['name']}.glb")); me = me.copy() if p.get("shield") else me; p.get("shield") and me.transform(Matrix.Rotation(math.radians(float(os.environ.get("FST", -90))), 4, "Z")); o = bpy.data.objects.new(p["name"], me); COL.objects.link(o); o.color = (1, 1, 1, 1); body.hold(o, side, p["grip"], 1, p.get("shield", False))
        mine += [q for q in (o,) if q.parent is None]
    clips = {}; exec((MON / "clips" / f"{G.get('clips', name)}.py").read_text(encoding="utf8").replace("handL=(.18, -.80, .05)", "handL=(.40, -.62, -.30)"), clips); clips = clips["CLIPS"];      # the shield hangs lower than in the clip itself, so that it does not hide the face
    idle, hit = clips["idle"](), clips[G["attack"]]()
    for k in range(frames + 1): body.key(hit.pose(k - start) if attack and start <= k <= start + hit.length else idle.pose((k - start) % idle.length), k)
    e = bpy.data.objects.new(name + " place", None); COL.objects.link(e); [setattr(q, "parent", e) for q in mine]; e.location = at; e.rotation_euler = (0, 0, math.radians(turn))
    for m in skin.data.materials:
        b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); l = b.inputs["Base Color"].links
        if l and shade != 1: s_ = l[0].from_socket; q = m.node_tree.nodes.new("ShaderNodeVectorMath"); q.operation = "SCALE"; q.inputs["Scale"].default_value = shade; m.node_tree.links.new(s_, q.inputs[0]); m.node_tree.links.new(q.outputs[0], b.inputs["Base Color"])
    [weather(m) for m in skin.data.materials]; erode(skin); [weather(m, "Object", 2.2, feet=False) for q in mine if q.type == "MESH" for m in q.data.materials]
    print("FIGHTER", name, "attack", start, "to", start + hit.length, "events", hit.events); return e
fighter("hollow-footman", (.25, 5.7, fz(.25, 5.7)), -4, 60); fighter("ghoul-rusher", (-1.1, 14.4, .05), 8, 0, attack=False, shade=.85)
