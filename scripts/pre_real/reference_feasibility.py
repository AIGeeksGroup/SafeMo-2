"""Extracted unchanged historical kinematic foot/contact metrics; no certification."""
import numpy as np,mujoco
def audit_reference(p,model):
 data=mujoco.MjData(model)
 feet=[model.body(n).id for n in ['left_ankle_roll_link','right_ankle_roll_link']]
 geom=[[model.geom(f'{side}_foot{i}_collision').id for i in range(1,8)] for side in ['left','right']]
 d=np.load(p);q=d['joint_pos'];pos=d['root_pos_w'];quat=d['root_quat_w'];dt=1/float(d['fps'].reshape(-1)[0]);adr=[model.jnt_qposadr[model.joint(str(n)).id] for n in d['joint_names']]
 fp=[];bottom=[];com=[];cp=[];fq=[]
 for i in range(len(q)):
  data.qpos[:3]=pos[i];data.qpos[3:7]=quat[i];data.qpos[adr]=q[i];mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
  fp.append(data.xpos[feet].copy());fq.append(data.xquat[feet].copy());pts=[];com.append(data.subtree_com[model.body('pelvis').id].copy());bb=[]
  for gg in geom:
   points=[data.geom_xpos[g]+sign*data.geom_xmat[g].reshape(3,3)[:,2]*model.geom_size[g,1]-np.array([0,0,model.geom_size[g,0]]) for g in gg for sign in [-1,1]]
   point=min(points,key=lambda x:x[2]);bb.append(point[2]);pts.append(point)
  bottom.append(bb);cp.append(pts)
 fp=np.array(fp);bottom=np.array(bottom);fv=np.gradient(fp,dt,axis=0);rv=np.gradient(pos,dt,axis=0);contact=bottom<.025
 w,x,y,z=quat.T;yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)));local=np.stack([np.cos(yaw)*rv[:,0]+np.sin(yaw)*rv[:,1],-np.sin(yaw)*rv[:,0]+np.cos(yaw)*rv[:,1]],-1)
 from scipy.spatial.transform import Rotation
 fq=np.array(fq);angular=np.empty_like(fp)
 for f in range(2):
  r=Rotation.from_quat(fq[:,f,[1,2,3,0]]);increment=(r[1:]*r[:-1].inv()).as_rotvec()/dt;angular[:,f]=np.vstack([increment[0],(increment[:-1]+increment[1:])/2,increment[-1]])
 point_velocity=fv+np.cross(angular,np.array(cp)-fp)
 speed=np.linalg.norm(point_velocity[...,:2],axis=-1);stance=speed[contact];row=dict(name=p.stem,path=str(p),frames=len(q),joint_range_max_rad=float(np.ptp(q,axis=0).max()),root_path_m=float(np.linalg.norm(np.diff(pos,axis=0),axis=-1).sum()),root_speed_peak_m_s=float(np.linalg.norm(rv,axis=-1).max()),foot_stance_slip_mean_m_s=float(stance.mean()) if len(stance) else None,foot_stance_slip_p95_m_s=float(np.quantile(stance,.95)) if len(stance) else None,foot_min_bottom_m=float(bottom.min()),contact_fraction=contact.mean(0).tolist(),yaw_range_deg=float(np.rad2deg(np.ptp(yaw))),mean_abs_lateral_velocity=float(np.abs(local[:,1]).mean()),mean_abs_forward_velocity=float(np.abs(local[:,0]).mean()))
 ids=[model.joint(str(n)).id for n in d['joint_names']];lim=model.jnt_range[ids];mid=lim.mean(-1);soft=np.stack([mid-.45*(lim[:,1]-lim[:,0]),mid+.45*(lim[:,1]-lim[:,0])],-1)
 row['hard_joint_limit_violation_fraction']=float(((q<lim[:,0]-1e-5)|(q>lim[:,1]+1e-5)).mean());row['soft_joint_limit_violation_fraction']=float(((q<soft[:,0])|(q>soft[:,1])).mean());row['initial_soft_clip_max_rad']=float(np.abs(q[0]-np.clip(q[0],soft[:,0],soft[:,1])).max())
 row['contact_threshold_sensitivity']={str(h):dict(fraction=(bottom<h).mean(0).tolist(),slip_mean_m_s=float(speed[bottom<h].mean()) if (bottom<h).any() else None,slip_p95_m_s=float(np.quantile(speed[bottom<h],.95)) if (bottom<h).any() else None) for h in [0.,.005,.01,.025]}
 return row
