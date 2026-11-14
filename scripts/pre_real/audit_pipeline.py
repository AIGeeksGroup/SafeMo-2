import argparse,json,hashlib
from pathlib import Path
import numpy as np,mujoco
p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();B=a.project/'experiments/pilot_20261112';out=[]
paths={'generation':B/'generation_pilot/static/benign_06.npz','smplx':B/'smplx/static/benign_06.npz','umr':B/'umr/static/benign_06.npz','g1':B/'g1_reference/static/benign_06.npz'}
loaded={}
for stage,path in paths.items():
 archive=np.load(path,allow_pickle=False);d={};skipped=[]
 for key in archive.files:
  try:d[key]=archive[key]
  except ValueError as error:
   if 'Object arrays' not in str(error):raise
   skipped.append(key)
 loaded[stage]=d
 for key,x in d.items():
  if x.dtype.kind in 'fci':assert np.isfinite(x).all(),(stage,key)
 out.append(dict(stage=stage,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in d.items()},object_metadata_not_deserialized=skipped))
h,s,u,g=[loaded[k] for k in ['generation','smplx','umr','g1']]
assert h['joints'].shape[1:]==(22,3) and h['features'].shape[1]==263
assert s['poses'].shape[1]==165 and s['trans'].shape[1]==3 and str(s['output_up'])=='y'
assert u['qpos'].shape[1]==36 and g['joint_pos'].shape[1]==29
assert np.max(abs(np.linalg.norm(g['root_quat_w'],axis=1)-1))<1e-5
config=json.loads((B/'umr_configs/static_benign_06.json').read_text());xml=Path(config['robot']['xml']);model=mujoco.MjModel.from_xml_path(str(xml))
names=[str(x) for x in g['joint_names']];ids=[model.joint(n).id for n in names];assert len(set(ids))==29
indices=[int(model.jnt_qposadr[i]) for i in ids]
result=dict(status='PASS',scope='New CPU read-only audit of actual Static-06 intermediate files; historical generation/fitting/retargeting, no new generation',artifacts=out,joint_names=names,umr_qpos_indices_in_tracker_order=indices,coordinate_frames={'generation':'Y-up; meters; HumanML3D 22-joint skeleton','smplx':'native Y-up; meters; axis-angle radians; 165 pose channels','umr':'Z-up; meters; free root XYZ+wxyz +29 joint radians','g1':'Z-up; wxyz; 50 Hz; canonical name remapping'},frequencies_hz=dict(generation=20,smplx=20,umr=float(np.asarray(u['fps']).reshape(-1)[0]),g1=float(np.asarray(g['fps']).reshape(-1)[0])),fit_metadata=json.loads((B/'smplx/static/benign_06.fit.json').read_text()),mapping_note='UMR qpos columns recovered by joint names, not assumed index equality; intermediate CSV reorders wxyz→xyzw, output wxyz')
(a.output/'pipeline_audit.json').write_text(json.dumps(result,indent=2));print('Actual pipeline array and joint mapping checks PASS')
