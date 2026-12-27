# look.py (runs inside scene.py, or alone on a saved scene) : light levels and colour, one place for both sides. Every light sits in a flame.
import bpy
def look(k=None):
    K = dict(view="Filmic", grade="Very High Contrast", ev=.35, fire=.46, fog=.0028, hue=(1.0, .50, .17)); K.update(k or {}); S = bpy.context.scene
    S.view_settings.view_transform = K["view"]; S.view_settings.look = K["grade"]; S.view_settings.exposure = K["ev"]
    for o in S.objects:
        if o.type != "LIGHT": continue
        d = o.data; w = o.get("base") or d.energy; f = K["fire"]; o["base"] = w; d.energy = w * f; d.color = K["hue"]; ad = d.animation_data
        for c in (ad.drivers if ad else ()):
            if "base_ex" not in o: o["base_ex"] = c.driver.expression
            c.driver.expression = f"{f:.4f}*({o['base_ex']})"
    for n in bpy.data.materials["air"].node_tree.nodes:
        if n.type == "VOLUME_SCATTER": n.inputs["Density"].default_value = K["fog"]
