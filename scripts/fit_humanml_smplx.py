"""Fit HumanML3D's 22 joints to neutral SMPL-X, export official UMR NPZ."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import smplx
import torch

p=argparse.ArgumentParser()
p.add_argument('--input',type=Path,required=True)
p.add_argument('--model',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--steps',type=int,default=350)
a=p.parse_args()
torch.set_num_threads(4)
d=np.load(a.input)
target=torch.tensor(d['joints'],device='cuda',dtype=torch.float32)
frames=len(target)
assert target.shape==(frames,22,3) and frames>=3 and torch.isfinite(target).all()
model=smplx.SMPLX(str(a.model),gender='neutral',ext=a.model.suffix[1:],
    use_pca=False,flat_hand_mean=True,batch_size=frames).cuda()
model.requires_grad_(False)
zero=torch.zeros((frames,3),device='cuda')
with torch.no_grad():
    rest=model().joints[:,:22]
    parents=model.parents[:22]
    lengths=(target[:,1:]-target[:,parents[1:]]).norm(dim=-1).median(dim=0).values
    rest_lengths=(rest[:,1:]-rest[:,parents[1:]]).norm(dim=-1).median(dim=0).values
    scale=(rest_lengths[lengths>0.03]/lengths[lengths>0.03]).median()
    target=target*scale
    # Both recovered HumanML3D and native SMPL-X use Y-up.
    across=(target[:,2]-target[:,1])+(target[:,17]-target[:,16])
    across_rest=(rest[:,2]-rest[:,1])+(rest[:,17]-rest[:,16])
    yaw=torch.atan2(across_rest[:,2],across_rest[:,0])-torch.atan2(across[:,2],across[:,0])
    yaw=torch.tensor(np.unwrap(yaw.cpu().numpy()),device='cuda')
    orient_init=zero.clone();orient_init[:,1]=yaw
body=torch.nn.Parameter(torch.zeros((frames,63),device='cuda'))
orient=torch.nn.Parameter(orient_init)
trans=torch.nn.Parameter(target[:,0]-rest[:,0])
opt=torch.optim.Adam([body,orient,trans],lr=0.035)
for step in range(a.steps):
    opt.zero_grad()
    out=model(body_pose=body,global_orient=orient,transl=trans,return_verts=False)
    joints=out.joints[:,:22]
    positional=(joints-target).square().mean()
    velocity=(body[1:]-body[:-1]).square().mean()+0.2*(orient[1:]-orient[:-1]).square().mean()
    accel=(trans[2:]-2*trans[1:-1]+trans[:-2]).square().mean()
    loss=250*positional+0.025*body.square().mean()+0.15*(velocity+10*accel)
    loss.backward();torch.nn.utils.clip_grad_norm_([body,orient,trans],10.);opt.step()
    if step%50==0: print(step,float(loss.detach()),flush=True)
with torch.no_grad():
    fitted=model(body_pose=body,global_orient=orient,transl=trans).joints[:,:22]
    error=(fitted-target).norm(dim=-1).cpu().numpy()
poses=np.zeros((frames,165),dtype=np.float32)
poses[:,:3]=orient.detach().cpu().numpy();poses[:,3:66]=body.detach().cpu().numpy()
a.output.parent.mkdir(parents=True,exist_ok=True)
np.savez_compressed(a.output,poses=poses,trans=trans.detach().cpu().numpy(),betas=np.zeros(10,dtype=np.float32),
    gender='neutral',mocap_frame_rate=float(d['fps']),output_up='y')
a.output.with_suffix('.fit.json').write_text(json.dumps(dict(source=str(a.input),
    body_model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),steps=a.steps,
    scale=float(scale),mean_joint_error_m=float(error.mean()),max_joint_error_m=float(error.max()),
    coordinate_convention='SMPL-X native Y-up, UMR output_up=y',
    note='Joint fit quality only; no embodied safety conclusion.'),indent=2))
