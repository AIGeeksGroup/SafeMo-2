"""Reproduce reset clipping from saved simulator limits, without changing data."""
import argparse,json,csv
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--references',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
rows=[]
for f in sorted(a.references.glob('*.npz')):
 with np.load(f,allow_pickle=False) as ref,np.load(a.baseline/'evaluations'/(f.stem+'_s2026')/'trajectory.npz',allow_pickle=False) as actual:
  contract=json.loads((a.baseline/'evaluations'/(f.stem+'_s2026')/'diagnostic_contract.json').read_text());hard=np.array(contract['joint_hard_limits']);soft=np.array(contract['joint_soft_limits']);mid=hard.mean(1)
  assert np.max(abs(mid[:,None]+.9*(hard-mid[:,None])-soft))<1e-6
  q=ref['joint_pos'][0];clipped=np.clip(q,soft[:,0],soft[:,1]);assert np.max(abs(clipped-actual['actual_joint_pos'][0]))<1e-6
  for i in np.flatnonzero(abs(q-clipped)>1e-5):rows.append(dict(case=f.stem,joint=contract['joint_names'][i],reference_initial_rad=float(q[i]),actual_reset_rad=float(actual['actual_joint_pos'][0,i]),hard_min=float(hard[i,0]),hard_max=float(hard[i,1]),soft_min=float(soft[i,0]),soft_max=float(soft[i,1]),clip_delta_rad=float(abs(q[i]-clipped[i])),hard_violation=bool(q[i]<hard[i,0] or q[i]>hard[i,1])))
with a.output.open('x') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
