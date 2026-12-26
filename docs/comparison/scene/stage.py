"""The final light and the two cameras, set the same way on both sides at render time."""
import bpy, math
from mathutils import Vector
CAMS = {'wide': ((0, 0, 1.62), None, 22), 'enemies': ((.15, 1.75, 1.50), (.80, 4.7, 1.12), 27)}
def stage(cam='wide'):
    S = bpy.context.scene; S.view_settings.exposure = .5; S.view_settings.look = 'AgX - Medium High Contrast'
    for o in S.objects:
        if o.type != 'LIGHT': continue
        if o.name.startswith('near torch'): o.data.color = (1, .74, .50); o.data.energy = 330; o.location = (-.75, .75, 2.45)
        if o.name.startswith('cold edge'): o.data.energy *= 1.8
    if 'key right' not in bpy.data.objects:
        d = bpy.data.lights.new('key right', 'POINT'); d.energy = 130; d.color = (1, .70, .44); d.shadow_soft_size = .25; o = bpy.data.objects.new('key right', d); S.collection.objects.link(o); o.location = (2.6, 2.6, 2.5)
    for n in bpy.data.materials['air'].node_tree.nodes:
        if n.type == 'VOLUME_SCATTER': n.inputs['Density'].default_value = .0035
    p, aim, lens = CAMS[cam]; c = S.camera; c.location = p; c.data.lens = lens
    if aim: c.rotation_euler = (Vector(aim) - Vector(p)).to_track_quat('-Z', 'Y').to_euler()
