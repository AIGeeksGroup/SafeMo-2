"""Convert official UMR qpos to mjlab motion using mjlab's own resampler."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from mjlab.scripts.csv_to_npz import JOINT_NAMES, MotionLoader

p = argparse.ArgumentParser()
p.add_argument('--input', type=Path, required=True)
p.add_argument('--robot-xml', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
d = np.load(a.input, allow_pickle=False)
q = np.asarray(d['qpos'], dtype=np.float64)
fps = float(np.asarray(d['fps']).reshape(-1)[0])
model = mujoco.MjModel.from_xml_path(str(a.robot_xml.resolve()))
if q.ndim != 2 or q.shape[1] != model.nq or len(q) < 3 or fps <= 0 or not np.isfinite(q).all():
    raise ValueError('Invalid source qpos/fps')
free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
if len(free) != 1 or model.jnt_qposadr[free[0]] != 0:
    raise ValueError('Expected one free root at qpos[0:7]')
ids = [mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in JOINT_NAMES]
if min(ids)<0:
    raise ValueError('G1 model missing canonical joint names')
joint_q = q[:,model.jnt_qposadr[ids]]
quat = q[:,3:7]
norm = np.linalg.norm(quat,axis=1,keepdims=True)
if np.any(norm<1e-8): raise ValueError('Zero root quaternion')
quat = quat/norm
a.output.parent.mkdir(parents=True,exist_ok=True)
csv = a.output.with_suffix('.csv')
np.savetxt(csv,np.concatenate([q[:,:3],quat[:,[1,2,3,0]],joint_q],axis=1),delimiter=',')
converted = MotionLoader(str(csv),fps,50.,device='cpu').arrays()
np.savez_compressed(a.output,**converted)
limited = model.jnt_limited[ids].astype(bool)
limits = model.jnt_range[ids]
violations = ((joint_q<limits[:,0]-1e-5)|(joint_q>limits[:,1]+1e-5)) & limited
report = dict(source=str(a.input),input_fps=fps,output_fps=50.,source_frames=len(q),
    output_frames=len(converted['joint_pos']),source_quaternion='wxyz',csv_quaternion='xyzw',
    output_quaternion='wxyz',joint_names=list(JOINT_NAMES),
    joint_limit_violation_fraction=float(violations.mean()),
    max_joint_velocity_rad_s=float(np.abs(converted['joint_vel']).max()),
    root_height_min_m=float(converted['root_pos_w'][:,2].min()),
    interpolation='official mjlab MotionLoader: linear position + quaternion SLERP',
    note='Reference conversion only; tracking and safety are not evaluated here.')
a.output.with_suffix('.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
