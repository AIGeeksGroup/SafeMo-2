"""Process-isolated frozen inference stages. No shell, training, or checkpoint writes."""
import json, os, subprocess, uuid
from pathlib import Path
from .contracts import verify_checkpoint, sha256
from safemo2.evaluation.contracts import validate_result

class FrozenExecutor:
    def __init__(self, config, output, repository):
        self.cfg=config;self.output=Path(output);self.repo=Path(repository)
        self.expected=json.loads((self.repo/'configs/checkpoint.sha256.json').read_text())
        self.env={**os.environ,'CUDA_VISIBLE_DEVICES':str(config['gpu']),'SAFEMO_ROOT_REWARD':'A1','WANDB_MODE':'offline','PYTHONDONTWRITEBYTECODE':'1'}
        self.env['PYTHONPATH']=str(Path(config['dependencies'])/'supermimic/src')+os.pathsep+str(self.repo/'src')
    def stage(self,name,cmd):
        with (self.output/(name+'.log')).open('w') as log:
            subprocess.run([str(x) for x in cmd],env=self.env,stdout=log,stderr=subprocess.STDOUT,check=True)
    def evaluate_reference(self, reference):
        c=self.cfg;verify_checkpoint(c['checkpoint'],self.expected)
        try:
            self.stage('evaluate',[c['tracking_python'],self.repo/'scripts/evaluate_frozen.py','--checkpoint',c['checkpoint'],'--motion',reference,'--output',self.output/'evaluation','--seed',str(c['generation']['seed'])])
            result=validate_result(json.loads((self.output/'evaluation/metrics.json').read_text()))
            return {'status':'completed','simulation_executed':True,'metrics':result,'output':str(self.output)}
        finally:verify_checkpoint(c['checkpoint'],self.expected)
    def execute(self,prompt):
        c=self.cfg;verify_checkpoint(c['checkpoint'],self.expected)
        for asset in json.loads((self.repo/'configs/assets.lock.json').read_text()):
            path=Path(c['assets'])/asset['repo'].split('/')[-1]/asset['file'] if 'repo' in asset else Path(c['assets'])/asset['file']
            if sha256(path)!=asset['sha256']:raise ValueError(f"Generation asset checksum mismatch: {asset['file']}")
        body_hash=json.loads((self.repo/'configs/smplx.sha256.json').read_text())['SMPLX_NEUTRAL.npz']
        if sha256(c['smplx_model'])!=body_hash:raise ValueError('SMPL-X version differs from the frozen fit baseline')
        for relative, expected in json.loads((self.repo/'configs/umr_assets.sha256.json').read_text()).items():
            if sha256(Path(c['assets'])/relative)!=expected:raise ValueError(f'UMR correspondence checksum mismatch: {relative}')
        self.output.mkdir(parents=True,exist_ok=False)
        # One unique motion name also isolates UMR's generated floating XML name.
        mid='motion_'+uuid.uuid4().hex;human=self.output/'humanml'/f'{mid}.npz';fit=self.output/'smplx'/f'{mid}.npz';umr=self.output/'umr'/f'{mid}.npz';reference=self.output/'g1'/f'{mid}.npz'
        request=self.output/'generation_request.json';request.write_text(json.dumps(dict(c['generation'],prompt=prompt),indent=2))
        try:
            self.stage('generate',[c['generation_python'],self.repo/'scripts/generate_motion.py','--dependencies',c['dependencies'],'--assets',c['assets'],'--input',request,'--output',human])
            self.stage('fit',[c['umr_python'],self.repo/'scripts/fit_humanml_smplx.py','--input',human,'--model',c['smplx_model'],'--output',fit])
            template=json.loads((self.repo/'configs/umr_template.json').read_text())
            # These fields are paths, never shell-expanded strings.
            template['robot']['xml']=str(Path(c['dependencies'])/'UMR/assets/g1/g1_29dof.xml')
            template['smplx_model_dir']=str(Path(c['smplx_model']).parent)
            template['correspondence']['dataset']['out']=str(Path(c['assets'])/'umr_correspondence/dataset.npz')
            template['correspondence']['dataset']['smpl_models'][0]['dir']=str(Path(c['smplx_model']).parent)
            template['correspondence']['train']['out_dir']=str(Path(c['assets'])/'umr_correspondence/train')
            template['motion']={'data':str(fit),'seq_key':mid};template['retarget']['out']=str(umr)
            config=self.output/'umr.json';config.write_text(json.dumps(template,indent=2))
            self.stage('umr',[c['umr_python'],Path(c['dependencies'])/'UMR/scripts/humanoid_retarget_pipeline.py','--config',config,'--stage','retarget','--skip-view'])
            self.stage('convert',[c['tracking_python'],self.repo/'scripts/umr_to_supermimic.py','--input',umr,'--robot-xml',Path(c['dependencies'])/'UMR/assets/g1'/f'{mid}.floating_mjcf.xml','--output',reference])
            return self.evaluate_reference(reference)
        finally:verify_checkpoint(c['checkpoint'],self.expected)
