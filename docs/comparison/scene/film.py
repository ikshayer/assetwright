"""blender -b scene.blend -P film.py -- outdir f0:f1:step percent samples : the locked camera drifting forward, same path for both sides."""
import bpy,sys,os,math; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from stage import stage; o,r,p,n,*cam=sys.argv[sys.argv.index('--')+1:]; S=bpy.context.scene; a,b,k=map(int,r.split(':')); os.makedirs(o,exist_ok=True); q=bpy.context.preferences.addons['cycles'].preferences; q.compute_device_type='OPTIX'; q.get_devices(); [setattr(d,'use',d.type=='OPTIX') for d in q.devices]; S.cycles.device='GPU'; S.render.use_persistent_data=True; S.render.resolution_percentage=int(p); S.cycles.samples=int(n); S.render.image_settings.file_format='PNG'; stage(*cam); c=S.camera; L=c.location.copy(); R=c.rotation_euler.copy()
for f in range(a,b+1,k):
    g=f'{o}/{f:04d}.png'
    if os.path.exists(g): continue
    S.frame_set(f); t=f/210; e=t*t*(3-2*t); c.location=(L.x-.25+.55*e,L.y+.75*e,L.z-.06*math.sin(t*3)); c.rotation_euler=(R.x-.01*e,R.y,R.z+.03-.07*e); S.render.filepath=g; bpy.ops.render.render(write_still=True); print('FRAME',f,flush=True)
