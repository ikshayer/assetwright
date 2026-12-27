import bpy,sys; a=sys.argv[sys.argv.index('--')+1:]; S=bpy.context.scene; S.render.resolution_percentage=int(a[1]); S.cycles.samples=int(a[2])
if a[3]=='gpu':
    p=bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type='OPTIX'; p.get_devices(); [setattr(d,'use',d.type=='OPTIX') for d in p.devices]; S.cycles.device='GPU'
S.frame_set(int(a[4]) if len(a)>4 else 1); S.render.filepath=a[0]; bpy.ops.render.render(write_still=True)
