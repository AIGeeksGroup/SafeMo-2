"""Budgeted simulation-only runner. Never accesses a robot network or kills other jobs."""
import argparse,json,os,time,subprocess,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--python',required=True);p.add_argument('--a1-source',required=True);p.add_argument('--gpu',default='0');p.add_argument('--resume',action='store_true');a=p.parse_args()
O=a.output;S=O/'reproduction';m=json.loads((O/'checkpoint_manifest.json').read_text());cases=json.loads((O/'selection.json').read_text());cp=Path(m['path'])
assert a.resume or not (O/'execution_manifest.json').exists(),'Use explicit --resume; completed rollouts are never repeated'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
 for n,h in m['files'].items():assert sha(cp/n)==h,n
verify();baseline_gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv'],text=True)
(O/('gpu_processes_resume.txt' if a.resume else 'gpu_processes_before.txt')).write_text(baseline_gpu)
env={**os.environ,'CUDA_VISIBLE_DEVICES':a.gpu,'SAFEMO_ROOT_REWARD':'A1','PYTHONPATH':a.a1_source,'PYTHONDONTWRITEBYTECODE':'1','WANDB_MODE':'offline'}
for k in ['TMPDIR','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','WARP_CACHE_PATH','CUDA_CACHE_PATH','XDG_CACHE_HOME','MPLCONFIGDIR','MESA_SHADER_CACHE_DIR']:
 path=O/'cache'/k;path.mkdir(parents=True,exist_ok=True);env[k]=str(path)
(O/'logs').mkdir(exist_ok=True);rows=json.loads((O/'execution_manifest.json').read_text()) if a.resume else [];used=sum(x['wall_seconds'] for x in rows);budget=2160.;started=time.time()
try:
 for case in cases:
  h=sha(case['path']);assert not case.get('sha256') or h==case['sha256'];case['sha256']=h
  for seed in [1000,2026,2027]:
   prior=[x for x in rows if x['case_id']==case['id'] and x['seed']==seed]
   if any(x['status']=='completed' for x in prior):continue
   if len(prior)>=2:raise RuntimeError('No further retry of a failed case')
   allowance=360 if not any(x['status']=='completed' for x in rows) else 180
   if used+allowance>budget:raise RuntimeError('Insufficient budget reserve for another rollout')
   memory=int(subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
   if memory>100:raise RuntimeError(f'GPU occupied: {memory} MiB. No process will be stopped.')
   dest=O/'evaluations'/(f'{case["id"]}_s{seed}'+(f'_attempt{len(prior)+1}' if prior else ''));argv=[a.python,str(S/'evaluate_pre_real.py'),'--checkpoint',str(cp),'--motion',case['path'],'--output',str(dest),'--seed',str(seed)]
   before=time.monotonic();status='failed';rc=None
   try:
    with (O/'logs'/f'{dest.name}.log').open('w') as log:
     rc=subprocess.run(argv,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=min(allowance,budget-used)).returncode
    status='completed' if rc==0 and (dest/'metrics.json').exists() else 'failed'
   except subprocess.TimeoutExpired:status='timeout'
   seconds=time.monotonic()-before;used+=seconds
   rows.append(dict(case_id=case['id'],seed=seed,status=status,returncode=rc,wall_seconds=seconds,gpu_hours=seconds/3600,output=str(dest),argv=argv))
   (O/'execution_manifest.json').write_text(json.dumps(rows,indent=2));(O/'status.json').write_text(json.dumps(dict(status='running',completed=sum(x['status']=='completed' for x in rows),gpu_hours=used/3600,budget_gpu_hours=.6,last=rows[-1]),indent=2))
   verify();assert sha(case['path'])==h
   if status!='completed':raise RuntimeError(f'Rollout {status}; do not spend more budget')
 (O/'status.json').write_text(json.dumps(dict(status='complete',completed=sum(x['status']=='completed' for x in rows),gpu_hours=used/3600,budget_gpu_hours=.6,wall_seconds=time.time()-started),indent=2))
except Exception as e:
 (O/'status.json').write_text(json.dumps(dict(status='stopped',reason=str(e),completed=sum(x['status']=='completed' for x in rows),gpu_hours=used/3600,budget_gpu_hours=.6),indent=2));raise
finally:
 verify();(O/'selection.json').write_text(json.dumps(cases,indent=2));(O/'checkpoint_preservation.json').write_text(json.dumps(dict(all_unchanged=True,files=len(m['files']))))
 (O/'gpu_processes_after.txt').write_text(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv'],text=True))
