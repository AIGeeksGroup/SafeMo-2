"""Auditable NumPy metrics; world xyz in metres, quaternions explicitly wxyz.

No best-fit alignment, scale fitting, time warping, or terminal-frame removal.
First-frame alignment uses only t=0, yaw + full xyz translation.
Per-frame alignment removes xy and yaw only, retaining height error.
"""
import numpy as np

def unit_quat(q):
 q=np.asarray(q,dtype=np.float64); n=np.linalg.norm(q,axis=-1,keepdims=True)
 if q.shape[-1]!=4 or np.any(n<1e-10) or not np.isfinite(q).all(): raise ValueError('Invalid wxyz quaternion')
 return q/n

def yaw(q):
 w,x,y,z=np.moveaxis(unit_quat(q),-1,0)
 return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))

def wrap(a): return np.arctan2(np.sin(a),np.cos(a))

def rotate_z(v,a):
 v=np.asarray(v,dtype=float);a=np.asarray(a)
 while a.ndim<v.ndim-1: a=a[...,None]
 c,s=np.cos(a),np.sin(a)
 return np.stack([c*v[...,0]-s*v[...,1],s*v[...,0]+c*v[...,1],v[...,2]],axis=-1)

def quat_mul(a,b):
 a,b=unit_quat(a),unit_quat(b)
 aw,ax,ay,az=np.moveaxis(a,-1,0);bw,bx,by,bz=np.moveaxis(b,-1,0)
 return np.stack([aw*bw-ax*bx-ay*by-az*bz,aw*bx+ax*bw+ay*bz-az*by,aw*by-ax*bz+ay*bw+az*bx,aw*bz+ax*by-ay*bx+az*bw],axis=-1)

def legacy_aligned_reference(ref_body,ref_anchor,actual_anchor,ref_quat,actual_quat):
 inv=unit_quat(ref_quat).copy();inv[...,1:]*=-1
 delta_yaw=yaw(quat_mul(actual_quat,inv))
 origin=np.asarray(actual_anchor,dtype=float).copy();origin[...,2]=ref_anchor[...,2]
 return rotate_z(ref_body-ref_anchor[:,None,:],delta_yaw)+origin[:,None,:]

def decompose(ref_body,actual_body,ref_root,actual_root,ref_quat,actual_quat):
 rb,ab,rr,ar=map(lambda x:np.asarray(x,dtype=float),(ref_body,actual_body,ref_root,actual_root))
 if rb.shape!=ab.shape or rb.ndim!=3 or rr.shape!=ar.shape or rr.shape!=(len(rb),3): raise ValueError('Shape mismatch')
 if not all(np.isfinite(x).all() for x in (rb,ab,rr,ar)): raise ValueError('Nonfinite positions')
 ry,ay=yaw(ref_quat),yaw(actual_quat)
 def mp(x,y):return np.linalg.norm(x-y,axis=-1).mean(axis=-1)
 first=rotate_z(rb-rr[0],wrap(ay[0]-ry[0]))+ar[0]
 per_origin=ar.copy();per_origin[:,2]=rr[:,2]
 per=rotate_z(rb-rr[:,None,:],wrap(ay-ry))+per_origin[:,None,:]
 rootrel_ref=rb-rr[:,None,:];rootrel_actual=ab-ar[:,None,:]
 return dict(global_mpjpe_m=mp(rb,ab),root_position_error_m=np.linalg.norm(ar-rr,axis=-1),
  root_xy_error_m=np.linalg.norm((ar-rr)[:,:2],axis=-1),root_z_error_m=np.abs((ar-rr)[:,2]),
  root_yaw_error_rad=wrap(ay-ry),root_relative_mpjpe_m=mp(rootrel_ref,rootrel_actual),
  heading_local_mpjpe_m=mp(rotate_z(rootrel_ref,-ry),rotate_z(rootrel_actual,-ay)),
  first_frame_aligned_global_mpjpe_m=mp(first,ab),per_frame_aligned_mpjpe_m=mp(per,ab))
