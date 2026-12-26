import bpy,sys,os; from pathlib import Path; out,*fs=sys.argv[sys.argv.index('--')+1:]
for f in fs:
    bpy.ops.wm.open_mainfile(filepath=f); n=Path(f).stem; o=f'{out}/{n}.glb'; bpy.ops.export_scene.gltf(filepath=o,export_format='GLB',export_animation_mode='ACTIONS'); print('GLB',n,round(os.path.getsize(o)/1e6,1),'MB, images',len([i for i in bpy.data.images if i.users]),'materials',len(bpy.data.materials),flush=True)
