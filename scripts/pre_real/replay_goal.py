"""Independent NumPy goal replay against recorded actor inputs; CPU only."""
import argparse,json
from pathlib import Path
import numpy as np
from safemo2.deployment.state_replay import build_goal
p=argparse.ArgumentParser();p.add_argument('--recordings',type=Path,required=True);p.add_argument('--references',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
rows=[]
for folder in sorted((a.recordings/'evaluations').iterdir()):
 if not (folder/'actions_goals.npz').exists():continue
 cid=folder.name.split('_s')[0]
 with np.load(a.references/(cid+'.npz'),allow_pickle=False) as ref,np.load(folder/'trajectory.npz',allow_pickle=False) as t,np.load(folder/'actions_goals.npz',allow_pickle=False) as ag:
  errors=[]
  for i,g in enumerate(ag['goals']):
   built=build_goal(ref,int(t['command_cursor'][i]),t['actual_root_pos'][i],t['actual_root_quat'][i])
   errors.append(np.abs(built-g))
  e=np.stack(errors)
  rows.append(dict(case=folder.name,frames=len(e),content_error=float(e[:,:580].max()),position_error=float(e[:,580:610].max()),orientation_error=float(e[:,610:].max()),passed=bool(e.max()<1e-5)))
a.output.write_text(json.dumps(dict(rows=rows,passed=all(r['passed'] for r in rows),tolerance=1e-5,hardware_validation='BLOCKED: no real logs'),indent=2))
print('Goal parity:',all(r['passed'] for r in rows),'max error',max(max(r[k] for k in ['content_error','position_error','orientation_error']) for r in rows))
if not rows or not all(r['passed'] for r in rows):raise SystemExit(1)
