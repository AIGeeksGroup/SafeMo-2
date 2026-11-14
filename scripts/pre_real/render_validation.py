"""CPU OSMesa replay of recorded qpos only. No new rollout or hardware control."""
import os
os.environ['MUJOCO_GL']='osmesa';os.environ['PYOPENGL_PLATFORM']='osmesa';os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json,time
from pathlib import Path
import numpy as np,mujoco,imageio.v2 as imageio
from PIL import Image,ImageDraw
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--robot-xml',type=Path,required=True);a=p.parse_args();O=a.output;V=O/'videos';V.mkdir(exist_ok=True);started=time.time()
rows=json.loads((O/'simulation_results.json').read_text());execs=json.loads((O/'execution_manifest.json').read_text());selection=[]
for cid in sorted({r['case_id'] for r in rows}):
 r=max([r for r in rows if r['case_id']==cid],key=lambda r:(r['fall_proxy'],r['global_mpjpe_m']));e=next(e for e in execs if e['case_id']==cid and e['seed']==r['seed'] and e['status']=='completed');selection.append((r,e))
spec=mujoco.MjSpec.from_file(str(a.robot_xml));spec.worldbody.add_geom(name='diagnostic_floor',type=mujoco.mjtGeom.mjGEOM_PLANE,size=[30,30,.1],rgba=[.28,.31,.35,1]);spec.worldbody.add_light(pos=[0,0,5],dir=[0,0,-1]);model=spec.compile();data=mujoco.MjData(model);renderer=mujoco.Renderer(model,height=320,width=480);opt=mujoco.MjvOption();opt.geomgroup[3]=0;cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.azimuth=125;cam.elevation=-18
manifest=[];sheets=[]
for row,e in selection:
 dest=Path(e['output']);d=dict(np.load(dest/'trajectory.npz'));m=json.loads((dest/'metrics.json').read_text());co=json.loads((dest/'diagnostic_contract.json').read_text());adr=[model.jnt_qposadr[model.joint(n).id] for n in co['joint_names']];n=len(d['actual_root_pos']);max_fk=0.;saved=[];capture=[0,min(25,n-1),int(np.argmax(np.linalg.norm(d['actual_root_pos']-d['sync_root_pos'],axis=1))),n-1];indices=sorted(set(list(range(0,n,4))+capture+[n-1]));video=V/f'{row["case_id"]}_s{row["seed"]}.mp4'
 both=np.concatenate([d['sync_root_pos'][:,:2],d['actual_root_pos'][:,:2]]);lo=both.min(0)-.1;hi=both.max(0)+.1;span=np.maximum(hi-lo,.2)
 def xy(x):return [(int(980+(v[0]-lo[0])/span[0]*275),int(300-(v[1]-lo[1])/span[1]*225)) for v in x]
 with imageio.get_writer(str(video),fps=12.5,codec='libx264',quality=7,macro_block_size=16) as writer:
  for i in indices:
   cam.lookat[:]=(d['actual_root_pos'][i]+d['sync_root_pos'][i])/2;cam.lookat[2]=.7;cam.distance=max(2.8,float(np.linalg.norm(d['actual_root_pos'][i]-d['sync_root_pos'][i]))+2.5);images=[]
   for which in ['sync','actual']:
    data.qpos[:3]=d[which+'_root_pos'][i];data.qpos[3:7]=d[which+'_root_quat'][i];data.qpos[adr]=d[which+'_joint_pos'][i];mujoco.mj_forward(model,data)
    if which=='actual':max_fk=max(max_fk,float(abs(data.xpos[[model.body(str(n)).id for n in d['body_names']]]-d['actual_body_pos'][i]).max()))
    renderer.update_scene(data,camera=cam,scene_option=opt);images.append(renderer.render().copy())
   frame=Image.new('RGB',(1280,368),(24,29,35));frame.paste(Image.fromarray(np.concatenate(images,axis=1)),(0,24));dr=ImageDraw.Draw(frame);dr.text((12,5),'REFERENCE | '+row['case_id'],fill='white');dr.text((492,5),'RECORDED PHYSICS | A1-60k',fill='white');dr.text((975,5),'ROOT PATH (world meters)',fill='white');dr.line(xy(d['sync_root_pos'][:,:2]),fill=(110,180,245),width=2)
   if i:dr.line(xy(d['actual_root_pos'][:i+1,:2]),fill=(245,175,90),width=2)
   dr.text((975,28),'Blue: reference; orange: actual',fill='white');dr.text((975,320),f'x {lo[0]:.2f}..{hi[0]:.2f}m',fill='white');dr.text((975,336),f'y {lo[1]:.2f}..{hi[1]:.2f}m',fill='white');dr.text((12,348),f't={i*.02:.2f}s | seed={row["seed"]} | MPJPE={row["global_mpjpe_m"]*100:.2f}cm | fall proxy={row["fall_proxy"]} | NOT hardware approval',fill='white');writer.append_data(np.asarray(frame))
   if i in capture:saved.append((i,frame.copy()))
  for _ in range(12):writer.append_data(np.asarray(frame))
 sheet=Image.new('RGB',(1280,368*len(saved)),(255,255,255))
 for j,(i,fr) in enumerate(saved):sheet.paste(fr,(0,368*j))
 sheetpath=V/f'{row["case_id"]}_contact_sheet.jpg';sheet.save(sheetpath);sheets.append(str(sheetpath))
 manifest.append(dict(case_id=row['case_id'],seed=row['seed'],video=str(video.relative_to(O)),contact_sheet=str(sheetpath.relative_to(O)),selected_frames=[x[0] for x in saved],max_render_fk_error_m=max_fk,source='recorded physics replay, no resimulation',renderer='CPU OSMesa',gpu_hours=0))
renderer.close();(O/'video_manifest.json').write_text(json.dumps(manifest,indent=2));(O/'render_accounting.json').write_text(json.dumps(dict(cpu_wall_seconds=time.time()-started,gpu_hours=0,renderer='OSMesa CPU')));print('Rendered',len(manifest),'videos')
