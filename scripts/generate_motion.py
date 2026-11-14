"""One frozen inference sample; historical default is concat + raw conditional CFG1."""
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace
p=argparse.ArgumentParser();p.add_argument('--dependencies',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
import numpy as np, torch
sys.path.insert(0,str(a.dependencies/'SafeMo/mmu'))
from closd.diffusion_planner.model import mdm
from closd.diffusion_planner.model.BERT.BERT_encoder import load_bert
from closd.diffusion_planner.utils.model_util import create_model_and_diffusion
from closd.diffusion_planner.utils.sampler_util import AutoRegressiveSampler,ClassifierFreeSampleModel
from closd.diffusion_planner.utils.fixseed import fixseed
from closd.diffusion_planner.data_loaders.humanml.scripts.motion_process import recover_from_ric
from safemo_mmu.modeling import main_table_args,checkpoint_lora_spec,inject_named_lora,load_main_table_checkpoint,load_backbone_checkpoint,FixedLoraNegation
r=json.loads(a.input.read_text());variant=r['variant'];scale=r['cfg'];policy=r['emb_policy']
if variant not in ['dip','static','gated'] or policy not in ['concat','add'] or not np.isfinite(scale) or scale<0:raise ValueError('Invalid generation configuration')
if variant!='dip' and (policy!='concat' or scale!=1):raise ValueError('SafeMo configuration changes are outside the frozen baseline')
if variant=='gated' and r.get('gated_label') not in [0,1,2]:raise ValueError('gated requires an explicitly supplied original classifier label')
torch.set_num_threads(4);mdm.load_bert=lambda _:load_bert(str(a.assets/'distilbert-base-uncased'))
base=a.assets/'CLoSD/checkpoints/dip/DiP_no-target_10steps_context20_predict40/model000600343.pt';safe=a.assets/'SafeMo/model000020000.pt'
args=main_table_args();args.emb_policy=policy;model,diff=create_model_and_diffusion(args,SimpleNamespace(dataset=SimpleNamespace()))
if variant=='dip':load_backbone_checkpoint(model,base)
else:
 spec=checkpoint_lora_spec(safe);inject_named_lora(model,spec['modules'],spec['rank'],spec['alpha'],0.);load_main_table_checkpoint(model,safe);model=FixedLoraNegation(model,1. if variant=='static' else (.05 if r['gated_label']==0 else 2.))
if scale!=1:model=ClassifierFreeSampleModel(model,guidance_type='text')
model.cuda().eval();mean=np.load(a.assets/'CLoSD/data/dataset/HumanML3D/Mean.npy');std=np.load(a.assets/'CLoSD/data/dataset/HumanML3D/Std.npy');prefix=np.load(a.assets/'prefix_012314.npy')[:20];assert prefix.shape==(20,263)
prefix=torch.tensor(((prefix-mean)/std).T[None,:,None],device='cuda',dtype=torch.float32);frames=r['frames'];fixseed(r['seed'])
sampler=AutoRegressiveSampler(SimpleNamespace(pred_len=40,context_len=20,autoregressive_include_prefix=False),diff.p_sample_loop,required_frames=frames)
y=dict(prefix=prefix.clone(),text=[r['prompt']],mask=torch.ones((1,1,1,40),device='cuda',dtype=torch.bool),lengths=torch.tensor([frames],device='cuda'),scale=torch.tensor([scale],device='cuda'))
with torch.no_grad():sample=sampler.sample(model,(1,263,1,frames),clip_denoised=False,model_kwargs={'y':y},skip_timesteps=0,init_image=None,progress=False,dump_steps=None,noise=None,const_noise=False)
f=sample[0,:,0].T.cpu().numpy()*std+mean;j=recover_from_ric(torch.from_numpy(f).float(),22).numpy();assert np.isfinite(j).all()
a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,features=f,joints=j,fps=20);a.output.with_suffix('.generation.json').write_text(json.dumps(dict(**r,training=False),indent=2))
