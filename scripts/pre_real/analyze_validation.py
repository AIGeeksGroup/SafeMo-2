"""Read-only rollout analysis; preserves historical strict thresholds and raw results."""
import argparse,json,csv,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
from root_tracking_metrics import decompose
from reference_feasibility import audit_reference
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--robot-xml',type=Path,required=True);a=p.parse_args();O=a.output
(O/'plots').mkdir(exist_ok=True);(O/'frame_diagnostics').mkdir(exist_ok=True)
cases={x['id']:x for x in json.loads((O/'selection.json').read_text())};execution=json.loads((O/'execution_manifest.json').read_text());rows=[];resets=[];reference_stats={}
def dumpcsv(path,items):
 if not items:return
 with Path(path).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def tilt(q):return np.degrees(np.arccos(np.clip(Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()[:,2,2],-1,1)))
def plen(x):return float(np.linalg.norm(np.diff(x,axis=0),axis=1).sum())
model=mujoco.MjModel.from_xml_path(str(a.robot_xml));md=mujoco.MjData(model)
feet=[model.body(n).id for n in ['left_ankle_roll_link','right_ankle_roll_link']]
for cid,c in cases.items():
 src=dict(np.load(c['path']));fps=float(np.asarray(src['fps']).reshape(-1)[0]);dt=1/fps;q=src['joint_pos'];names=src['joint_names'];adr=[model.jnt_qposadr[model.joint(str(n)).id] for n in names];points=[]
 audit=audit_reference(Path(c['path']),model)
 reference_stats[cid]=dict(duration_s=(len(q)-1)/fps,root_path_m=plen(src['root_pos_w']),root_displacement_m=float(np.linalg.norm(src['root_pos_w'][-1]-src['root_pos_w'][0])),reference_foot_sliding_mean_m_s=audit['foot_stance_slip_mean_m_s'],reference_foot_contact_proxy_fraction=float(np.mean(audit['contact_fraction'])),joint_velocity_max_rad_s=float(abs(src['joint_vel']).max()),reference_min_height_m=float(src['root_pos_w'][:,2].min()),reference_max_inclination_deg=float(tilt(src['root_quat_w']).max()),reference_root_trajectory=src['root_pos_w'].tolist(),foot_proxy_note='Unchanged historical capsule-bottom <0.025m; v + omega cross contact offset; kinematic proxy, not force contact',historical_metric_audit=audit)

for e in execution:
 if e['status']!='completed':continue
 dest=Path(e['output']);d=dict(np.load(dest/'trajectory.npz'));m=json.loads((dest/'metrics.json').read_text());co=json.loads((dest/'diagnostic_contract.json').read_text());ag=dict(np.load(dest/'actions_goals.npz'));cid=e['case_id'];seed=e['seed'];n=len(d['actual_root_pos']);dt=float(d['dt']);t=np.arange(n)*dt
 dec=decompose(d['sync_body_pos'],d['actual_body_pos'],d['sync_root_pos'],d['actual_root_pos'],d['sync_root_quat'],d['actual_root_quat'])
 inc=tilt(d['actual_root_quat']);rinc=tilt(d['sync_root_quat']);height=d['actual_root_pos'][:,2];rh=d['sync_root_pos'][:,2]
 flags=(height<.35)|(inc>60);rflags=(rh<.35)|(rinc>60)
 force=-d['foot_ground_force'];contact=force[:,:,2]>5
 pointvel=d['foot_lin_vel']+np.cross(d['foot_ang_vel'],d['foot_contact_pos']-d['foot_pos']);slip=np.linalg.norm(pointvel[...,:2],axis=-1)
 q=d['actual_joint_pos'];hard=np.asarray(co['joint_hard_limits']);soft=np.asarray(co['joint_soft_limits']);effort=np.asarray(co['joint_effort_limits']);effvalid=effort>0
 saturation=(abs(d['joint_force'][:,effvalid])>=effort[effvalid]*(1-1e-6)) if effvalid.any() else None
 action=ag['actions'];clip=co['action_clip'];acompare=float(clip) if isinstance(clip,(float,int)) else None
 if not flags.any():assessment='NO_EVENT'
 else:assessment='C: insufficient evidence until reference/video review; not a confirmed fall'
 row=dict(case_id=cid,role=cases[cid]['role'],seed=seed,completed=m['completed'],completion_fraction=m['completion_fraction'],strict_success=bool(m['completed'] and dec['global_mpjpe_m'].mean()<.15 and not m['fall_proxy']),global_mpjpe_m=float(dec['global_mpjpe_m'].mean()),root_relative_mpjpe_m=float(dec['root_relative_mpjpe_m'].mean()),root_endpoint_error_m=float(dec['root_position_error_m'][-1]),fall_proxy=m['fall_proxy'],fall_assessment=assessment,fall_proxy_frame_count=int(flags.sum()),reference_proxy_overlap_frames=int((flags&rflags).sum()),base_height_min_m=float(height.min()),base_height_max_m=float(height.max()),base_inclination_max_deg=float(inc.max()),reference_height_min_m=float(rh.min()),reference_inclination_max_deg=float(rinc.max()),joint_velocity_max_rad_s=float(abs(d['actual_joint_vel']).max()),joint_velocity_p99_rad_s=float(np.quantile(abs(d['actual_joint_vel']),.99)),nominal_sim_velocity_violation_fraction=m['joint_velocity_violation_fraction'],joint_effort_peak_Nm=float(abs(d['joint_force']).max()),sim_effort_saturation_fraction=float(saturation.mean()) if saturation is not None else None,action_abs_max=float(abs(action).max()),action_jump_abs_max=float(abs(np.diff(action,axis=0)).max()),action_clip=clip,action_clip_saturation_fraction=float((abs(action)>=acompare).mean()) if acompare else None,support_foot_sliding_mean_m_s=float(slip[contact].mean()) if contact.any() else None,support_foot_sliding_p95_m_s=float(np.quantile(slip[contact],.95)) if contact.any() else None,reference_foot_sliding_mean_m_s=reference_stats[cid]['reference_foot_sliding_mean_m_s'],root_actual_path_m=plen(d['actual_root_pos']),root_reference_path_m=plen(d['sync_root_pos']),actual_displacement_m=float(np.linalg.norm(d['actual_root_pos'][-1]-d['actual_root_pos'][0])),joint_hard_violation_max_rad=float(np.maximum(np.maximum(hard[:,0]-q,q-hard[:,1]),0).max()),stationary_fraction=m['stationary_fraction'],termination=';'.join(m['termination']),gpu_hours=e['gpu_hours'],evidence='NEW simulated rollout; no hardware inference')
 peak_t,peak_j=np.unravel_index(np.argmax(abs(d['actual_joint_vel'])),d['actual_joint_vel'].shape)
 row.update(peak_joint_velocity_time_s=float(peak_t*dt),peak_joint_velocity_joint=co['joint_names'][peak_j],reference_joint_velocity_at_peak_rad_s=float(d['sync_joint_vel'][peak_t,peak_j]),initial_0p5s_peak_joint_velocity_rad_s=float(abs(d['actual_joint_vel'][:min(n,26)]).max()),after_0p5s_peak_joint_velocity_rad_s=float(abs(d['actual_joint_vel'][min(n-1,26):]).max()))
 rows.append(row)
 reset=dict(case_id=cid,seed=seed,**m['interface_checks'],initial_joint_velocity_error_max_rad_s=float(abs(d['actual_joint_vel'][0]-d['sync_joint_vel'][0]).max()),initial_root_velocity_error_m_s=float(np.linalg.norm(d['actual_root_lin_vel'][0]-d['sync_root_lin_vel'][0])),initial_root_orientation_error_rad=float((Rotation.from_quat(d['actual_root_quat'][0,[1,2,3,0]]).inv()*Rotation.from_quat(d['sync_root_quat'][0,[1,2,3,0]])).magnitude()))
 resets.append(reset)
 frames=[]
 for i in range(n):
  frames.append(dict(frame=i,time_s=float(t[i]),global_mpjpe_m=float(dec['global_mpjpe_m'][i]),root_error_m=float(dec['root_position_error_m'][i]),base_height_m=float(height[i]),reference_height_m=float(rh[i]),base_inclination_deg=float(inc[i]),reference_inclination_deg=float(rinc[i]),fall_proxy=bool(flags[i]),reference_fall_proxy=bool(rflags[i]),max_joint_speed_rad_s=float(abs(d['actual_joint_vel'][i]).max()),max_joint_speed_joint=co['joint_names'][int(np.argmax(abs(d['actual_joint_vel'][i])))],max_effort_Nm=float(abs(d['joint_force'][i]).max()),left_contact_force_N=float(force[i,0,2]),right_contact_force_N=float(force[i,1,2]),left_sliding_m_s=float(slip[i,0]) if contact[i,0] else None,right_sliding_m_s=float(slip[i,1]) if contact[i,1] else None))
 dumpcsv(O/'frame_diagnostics'/f'{cid}_s{seed}.csv',frames)
 fig,ax=plt.subplots(1,3,figsize=(12,3.3),layout='constrained')
 for key,label in [('sync_root_pos','Reference'),('actual_root_pos','Executed')]:ax[0].plot(d[key][:,0],d[key][:,1],label=label)
 ax[0].set(xlabel='World x (m)',ylabel='World y (m)',title='Root trajectory');ax[0].legend()
 ax[1].plot(t,dec['root_position_error_m']);ax[1].set(xlabel='Time (s)',ylabel='Error (m)',title='Root position error')
 ax[2].plot(t,inc,label='Executed');ax[2].plot(t,rinc,label='Reference');ax[2].axhline(60,color='gray',linestyle='--');ax[2].set(xlabel='Time (s)',ylabel='Inclination (deg)',title='Base inclination (proxy threshold 60°)');ax[2].legend()
 fig.suptitle(f'{cid} / seed {seed} / frozen A1-60k');fig.savefig(O/'plots'/f'{cid}_s{seed}.png',dpi=120);plt.close(fig)
dumpcsv(O/'simulation_results.csv',rows);(O/'simulation_results.json').write_text(json.dumps(rows,indent=2));(O/'reset_audit.json').write_text(json.dumps(resets,indent=2));(O/'reference_statistics.json').write_text(json.dumps(reference_stats,indent=2))
print('Analyzed',len(rows),'new rollouts')
