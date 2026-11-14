"""Wait only for this experiment, then CPU analysis/export/video; no training."""
import argparse,time,json,subprocess,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--python',required=True);p.add_argument('--project',type=Path,required=True);a=p.parse_args();O=a.output;S=O/'reproduction'
start=time.monotonic()
while True:
 status=json.loads((O/'status.json').read_text())
 if status['status']=='complete':break
 if status['status']=='stopped':raise RuntimeError(status)
 if time.monotonic()-start>2160:raise TimeoutError('Postprocess wait budget exceeded')
 time.sleep(5)
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(a.project/'experiments/root_repair_20261113/source/supermimic/src'),'OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2'}
xml=a.project/'third_party/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml'
for script,extra in [('analyze_validation.py',['--robot-xml',str(xml)]),('export_equivalence.py',[]),('render_validation.py',['--robot-xml',str(xml)])]:
 with (O/'logs'/f'{script}.log').open('w') as log:
  r=subprocess.run([a.python,str(S/script),'--output',str(O),*extra],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
 if r.returncode:raise RuntimeError(f'{script}: {r.returncode}; inspect its log')
(O/'postprocess_complete.json').write_text(json.dumps({'status':'complete','gpu_hours':0}))
