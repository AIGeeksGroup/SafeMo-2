"""Offline JSONL -> 738D actor input. No robot SDK or transport import."""
import argparse,json
from pathlib import Path
import numpy as np
from safemo2.deployment.state_replay import sensor_from_log_packet,build_goal
from safemo2.deployment.actor_contract import validate_actor_observation
p=argparse.ArgumentParser();p.add_argument('--packets',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--max-estimator-skew-s',type=float,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
if not np.isfinite(a.max_estimator_skew_s) or a.max_estimator_skew_s<0:raise ValueError('Explicit nonnegative skew required')
c=json.loads(a.calibration.read_text());outputs=[];timestamps=[];last=-float('inf')
with np.load(a.reference,allow_pickle=False) as ref:
 if list(ref['joint_names'])!=c['joint_names']:raise ValueError('Reference joint order mismatch')
 if float(np.asarray(ref['fps']).reshape(-1)[0])!=50:raise ValueError('Only 50Hz reference supported')
 for line in a.packets.read_text().splitlines():
  packet=json.loads(line);t=packet['timestamp_s'];et=packet['estimator']['timestamp_s']
  if not np.isfinite([t,et]).all() or t<=last or abs(t-et)>a.max_estimator_skew_s:raise ValueError('Stale, out-of-order or unsynchronized state')
  last=t;sensor=sensor_from_log_packet(packet,c,expected_joint_names=c['joint_names'])
  est=packet['estimator'];goal=build_goal(ref,packet['reference_cursor'],np.asarray(est['root_position_world_m'],np.float32),np.asarray(est['root_quaternion_wxyz'],np.float32))
  outputs.append(validate_actor_observation(np.concatenate([sensor,goal])[None])[0]);timestamps.append(t)
if not outputs:raise ValueError('Empty replay')
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('xb') as f:np.savez_compressed(f,actor_observation=np.stack(outputs),timestamp_s=np.array(timestamps))
print(f'{len(outputs)} offline frames written; no inference normalization applied: use frozen export graph exactly once')
