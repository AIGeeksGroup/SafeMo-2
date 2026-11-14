"""Paired read-only comparison, preserving original synchronized metrics."""
import argparse,json,csv,hashlib
from pathlib import Path
import numpy as np
from root_tracking_metrics import decompose
p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
baseline_runs={(x['case_id'],x['seed']):a.baseline/'evaluations'/Path(x['output']).name for x in json.loads((a.baseline/'execution_manifest.json').read_text()) if x['status']=='completed'}
old=json.loads((a.baseline/'simulation_results.json').read_text());lookup={(r['case_id'],r['seed']):r for r in old};rows=[]
for e in json.loads((a.candidate/'execution_manifest.json').read_text()):
 if e['status']!='completed':continue
 folder=a.candidate/'evaluations'/Path(e['output']).name
 m=json.loads((folder/'metrics.json').read_text());t=np.load(folder/'trajectory.npz');d=decompose(t['sync_body_pos'],t['actual_body_pos'],t['sync_root_pos'],t['actual_root_pos'],t['sync_root_quat'],t['actual_root_quat'])
 baseline=lookup[(e['case_id'],e['seed'])];global_error=float(d['global_mpjpe_m'].mean());success=bool(m['completed'] and not m['fall_proxy'] and global_error<.15)
 row=dict(case=e['case_id'],seed=e['seed'],baseline_success=baseline['strict_success'],candidate_success=success,baseline_global_mpjpe_m=baseline['global_mpjpe_m'],candidate_global_mpjpe_m=global_error,global_delta_m=global_error-baseline['global_mpjpe_m'],baseline_root_relative_mpjpe_m=baseline['root_relative_mpjpe_m'],candidate_root_relative_mpjpe_m=float(d['root_relative_mpjpe_m'].mean()),baseline_root_endpoint_error_m=baseline['root_endpoint_error_m'],candidate_root_endpoint_error_m=float(d['root_position_error_m'][-1]),baseline_peak_joint_velocity_rad_s=baseline['joint_velocity_max_rad_s'],candidate_peak_joint_velocity_rad_s=float(abs(t['actual_joint_vel']).max()),baseline_fall=baseline['fall_proxy'],candidate_fall=m['fall_proxy'],candidate_initial_cursor=int(t['command_cursor'][0]),initial_joint_clip_rad=float(abs(t['actual_joint_pos'][0]-t['sync_joint_pos'][0]).max()),gpu_hours=e['gpu_hours'])
 original=np.load(baseline_runs[(e['case_id'],e['seed'])]/'trajectory.npz')
 row['initial_physical_state_max_abs_delta']=max(float(abs(t[k][0]-original[k][0]).max()) for k in ['actual_root_pos','actual_root_quat','actual_root_lin_vel','actual_root_ang_vel','actual_joint_pos','actual_joint_vel'])
 row['baseline_initial_cursor']=int(original['command_cursor'][0])
 row['root_relative_delta_m']=row['candidate_root_relative_mpjpe_m']-row['baseline_root_relative_mpjpe_m']
 row['root_endpoint_delta_m']=row['candidate_root_endpoint_error_m']-row['baseline_root_endpoint_error_m']
 rows.append(row)
assert rows
with (a.output/'paired_regression.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(a.output/'paired_regression.json').write_text(json.dumps(rows,indent=2))
print('completed',len(rows),'success',sum(x['candidate_success'] for x in rows),'max MPJPE delta',max(x['global_delta_m'] for x in rows))
