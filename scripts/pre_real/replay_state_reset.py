"""CPU-only replay of recorded physics. Never runs simulation or sends commands."""
import argparse, json
from pathlib import Path
import numpy as np
from safemo2.deployment.state_replay import build_sensor, reset_admission
p=argparse.ArgumentParser()
p.add_argument('--recordings',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.output.exists(): raise FileExistsError(a.output)
rows=[]
for folder in sorted((a.recordings/'evaluations').iterdir()):
    if not (folder/'actions_goals.npz').exists(): continue
    with np.load(folder/'trajectory.npz',allow_pickle=False) as t, np.load(folder/'actions_goals.npz',allow_pickle=False) as logged:
        c=json.loads((folder/'diagnostic_contract.json').read_text()); names=c['joint_names']
        sensor=[]
        for i in range(len(logged['sensors'])):
            sensor.append(build_sensor(root_position=t['actual_root_pos'][i],root_quaternion_wxyz=t['actual_root_quat'][i],root_linear_velocity_world=t['actual_root_lin_vel'][i],root_angular_velocity_world=t['actual_root_ang_vel'][i],joint_position=t['actual_joint_pos'][i],joint_velocity=t['actual_joint_vel'][i],joint_names=names,expected_joint_names=names))
        error=np.abs(np.array(sensor)-logged['sensors'])
        gate=reset_admission(reference_position=t['sync_joint_pos'][0],reference_velocity=t['sync_joint_vel'][0],actual_position=t['actual_joint_pos'][0],actual_velocity=t['actual_joint_vel'][0],soft_limits=np.asarray(c['joint_soft_limits'],dtype=np.float32),physical_frame=0,command_frame=int(t['command_cursor'][0]),position_tolerance=1e-5,velocity_tolerance=1e-5)
        rows.append(dict(case=folder.name,frames=len(sensor),sensor_max_abs_error=float(error.max()),sensor_mean_abs_error=float(error.mean()),sensor_parity_pass=bool(error.max()<=1e-5),reset_admission=gate))
result=dict(scope='Recorded simulator state only; no real hardware samples; goal replay not independently validated here',gpu_hours=0,rows=rows,total_frames=sum(r['frames'] for r in rows),sensor_parity_pass=all(r['sensor_parity_pass'] for r in rows),hardware_status='NO-GO',reset_policy='Reject mismatch; do not clip, modify existing references, reset behavior or checkpoints')
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
if not rows or not result['sensor_parity_pass']: raise SystemExit(1)
