"""CPU-only serialized A1 actor numerical validation; no robot driver/export deployment."""
import argparse,json,time,hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np,torch
from supermimic.models import MultiEncoderAE
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.runners.exporter import _SingleEncoderOnnx
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();O=a.output;D=O/'export';D.mkdir(exist_ok=False)
m=json.loads((O/'checkpoint_manifest.json').read_text());cp=Path(m['path']);before={n:hashlib.sha256((cp/n).read_bytes()).hexdigest() for n in m['files']};assert before==m['files']
torch.set_num_threads(2);torch.manual_seed(42)
cfg=json.loads((cp/'runner_config.json').read_text());assert cfg['actor_obs']=='rep_state' and cfg['history_length']==1
actor=MultiEncoderAE(68,29,[NS(name='motion',goal_dim=670),NS(name='velocity',goal_dim=3)],{'motion':1.,'velocity':0.},32,(2048,1024,512,256),.1,1).eval()
actor.load_state_dict(torch.load(cp/'actor.pt',map_location='cpu',weights_only=True),strict=True)
wrapper=_SingleEncoderOnnx(actor,'motion',[68]).eval();assert wrapper.input_size==738
xs=[];logged=[];sources=[]
for f in sorted((O/'evaluations').glob('*/actions_goals.npz')):
 d=np.load(f);x=np.concatenate([d['sensors'],d['goals']],axis=1);assert x.shape[1]==738
 xs.append(x);logged.append(d['actions']);sources.append({'rollout':f.parent.name,'frames':len(x)})
assert xs,'Require real recorded observations'
x=torch.from_numpy(np.concatenate(xs).astype('float32'));expected=torch.from_numpy(np.concatenate(logged))
with torch.inference_mode():
 direct=actor(build_actor_obs_td({'motion':x[:,68:]},x[:,:68,None].transpose(1,2)))
 wrapped=wrapper(x)
 assert torch.isfinite(direct).all()
 traced=torch.jit.trace(wrapper,x[:1]);traced.save(str(D/'actor_repstate738.torchscript'))
 loaded=torch.jit.load(str(D/'actor_repstate738.torchscript')).eval();serialized=loaded(x)
 def latency(fn):
  for _ in range(5):fn(x[:1])
  samples=[]
  for _ in range(100):
   t=time.perf_counter();fn(x[:1]);samples.append((time.perf_counter()-t)*1000)
  return dict(median_ms=float(np.median(samples)),p95_ms=float(np.quantile(samples,.95)),max_ms=max(samples),batch_size=1,threads=2,device='CPU server, not target robot')
 err=(direct-serialized).abs();wraperr=(direct-wrapped).abs();gpuerr=(direct-expected).abs()
 result=dict(status='PASS' if float(err.max())<1e-5 else 'NO-GO',input_dim=738,sensor_dim=68,goal_dim=670,output_dim=29,history_length=1,observations=len(x),sources=sources,torchscript_max_abs_action_error=float(err.max()),torchscript_mean_abs_action_error=float(err.mean()),wrapper_max_abs_error=float(wraperr.max()),cpu_vs_recorded_gpu_max_abs_action_error=float(gpuerr.max()),finite=bool(torch.isfinite(serialized).all()),pytorch_latency=latency(wrapper),torchscript_latency=latency(loaded),raw_action_abs_max=float(direct.abs().max()),action_clipping_in_export=False,scope='Actor-only graph; external 68D state and 670D goal construction not a validated hardware interface',numerical_tolerance=1e-5)
 # Fixed-size ONNX exports the same actor boundary; ReferenceEvaluator is CPU semantics, not ORT/target runtime certification.
 try:
  import onnx
  from onnx.reference import ReferenceEvaluator
  torch.onnx.export(wrapper,(x[:1],),str(D/'actor_repstate738.onnx'),input_names=['obs'],output_names=['actions'],opset_version=18,dynamo=False,dynamic_axes={})
  model=onnx.load(str(D/'actor_repstate738.onnx'));onnx.checker.check_model(model)
  session=ReferenceEvaluator(model);indices=np.linspace(0,len(x)-1,min(16,len(x))).astype(int);errors=[];times=[]
  for i in indices:
   t=time.perf_counter();y=session.run(None,{'obs':x[i:i+1].numpy()})[0];times.append((time.perf_counter()-t)*1000);errors.append(abs(y-direct[i:i+1].numpy()))
  errors=np.concatenate(errors);result['onnx']=dict(runtime='onnx.reference.ReferenceEvaluator CPU; NOT target runtime',samples=len(indices),max_abs_action_error=float(errors.max()),mean_abs_action_error=float(errors.mean()),finite=bool(np.isfinite(errors).all()),median_ms=float(np.median(times)),output_dim=29,status='PASS' if float(errors.max())<1e-5 else 'NO-GO')
 except Exception as e:result['onnx']=dict(status='UNVERIFIED',error=repr(e))
 deltas=[]
 start=0
 for item in sources:
  n=item['frames'];deltas.extend(np.max(abs(direct[start+1:start+n].numpy()-direct[start:start+n-1].numpy()),axis=1).tolist());start+=n
 result['raw_action_jump_abs_max']=max(deltas);result['raw_action_jump_p99']=float(np.quantile(deltas,.99));result['action_jump_hardware_threshold']='UNKNOWN; not invented'
 after={n:hashlib.sha256((cp/n).read_bytes()).hexdigest() for n in m['files']};assert after==before
 result['checkpoint_unchanged']=True
 (O/'export_equivalence.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
