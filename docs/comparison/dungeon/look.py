# look.py (runs inside scene.py, or alone on a saved scene) : light levels and colour, one place for both sides
import bpy
def look(k=None):
    K = dict(view="Filmic", grade="Very High Contrast", ev=.35, fire=.58, cold=.13, cfar=.20, far=1.6, fog=.0028, pillar=250, front=.45, hue=(1.0, .50, .17)); K.update(k or {}); S = bpy.context.scene
    S.view_settings.view_transform = K["view"]; S.view_settings.look = K["grade"]; S.view_settings.exposure = K["ev"]
    for o in S.objects:
        if o.type != "LIGHT": continue
        n = o.name.split(".")[0]; d = o.data; w = o.get("base") or d.energy; f = {"cold": K["cold"], "cold far": K["cfar"], "far room": K["far"], "behind the player": K["front"]}.get(n, K["fire"]); o["base"] = w; d.energy = w * f; ad = d.animation_data
        for c in (ad.drivers if ad else ()):
            if "base_ex" not in o: o["base_ex"] = c.driver.expression
            c.driver.expression = f"{f:.4f}*({o['base_ex']})"
        if "cold" not in n: d.color = K["hue"]
    if "pillar glow" not in bpy.data.objects: d = bpy.data.lights.new("pillar glow", "POINT"); o = bpy.data.objects.new("pillar glow", d); S.collection.objects.link(o); o.location = (-2.35, 2.9, 1.5); d.shadow_soft_size = .25
    o = bpy.data.objects["pillar glow"]; o.data.energy = K["pillar"]; o.data.color = K["hue"]
    for n in bpy.data.materials["air"].node_tree.nodes:
        if n.type == "VOLUME_SCATTER": n.inputs["Density"].default_value = K["fog"]
