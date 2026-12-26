"""blender -b hall.blend -P shot.py -- out.png percent samples cpu|gpu [boxes] : a picture; boxes = plain stand-ins where the assets go"""
import bpy,sys,json,math,os; from pathlib import Path; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from stage import stage; a=sys.argv[sys.argv.index('--')+1:]; S=bpy.context.scene; S.render.resolution_percentage=int(a[1]); S.cycles.samples=int(a[2])
if a[3]=='gpu': p=bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type='OPTIX'; p.get_devices(); [setattr(d,'use',d.type=='OPTIX') for d in p.devices]; S.cycles.device='GPU'
if 'boxes' in a:
    L=json.loads((Path(__file__).parent/'layout.json').read_text()); H={q['name']:(q['height_m'],q['kind']) for q in json.loads((Path(__file__).parents[1]/'assets.json').read_text())['assets']}; m=bpy.data.materials.new('grey'); m.use_nodes=True; m.node_tree.nodes['Principled BSDF'].inputs[0].default_value=(.3,.3,.3,1)
    for n,q in L.items():
        if n=='note' or 'at' not in q: continue
        h,k=H[n]; w={'character':(.62,.36),'creature':(.6,1.5)}.get(k,(h*.9,h*.8)); bpy.ops.mesh.primitive_cube_add(size=1,location=(*q['at'],h/2),rotation=(0,0,math.radians(q['face']))); o=bpy.context.object; o.scale=(*w,h); o.data.materials.append(m)
stage(a[a.index("cam")+1] if "cam" in a else "wide")
if "frame" in a: S.frame_set(int(a[a.index("frame")+1]))
S.render.image_settings.file_format='PNG'; S.render.filepath=a[0]; bpy.ops.render.render(write_still=True)
