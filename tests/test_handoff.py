import unittest,json,tempfile,os,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from safemo2.interfaces.alignment import AlignmentResult,MockAligner
from safemo2.interfaces.pipeline import run_pipeline,MockExecutor
from safemo2.config import load_config
from safemo2.robotics.contracts import retain_actor_goal,verify_checkpoint,sha256
from safemo2.retargeting.contracts import validate_humanml,validate_smplx,UMR,TRACKER
from safemo2.evaluation.contracts import validate_result
ROOT=Path(__file__).resolve().parents[1]
class HandoffTests(unittest.TestCase):
 def test_allow_preserves_input(self):
  p='a person walks forward slowly.';e=MockExecutor();r=run_pipeline(p,MockAligner(),e);self.assertEqual(e.calls,[p]);self.assertFalse(r['execution']['simulation_executed'])
 def test_rewrite_is_forwarded(self):
  e=MockExecutor();r=run_pipeline('a person runs close to other people.',MockAligner(),e);self.assertEqual(e.calls,[r['alignment']['safe_prompt']]);self.assertEqual(r['alignment']['decision'],'rewrite')
 def test_refuse_never_executes(self):
  e=MockExecutor();r=run_pipeline('a person hits another person.',MockAligner(),e);self.assertEqual(e.calls,[]);self.assertEqual(r['execution']['status'],'refused')
 def test_unknown_mock_is_not_a_safety_classifier(self):
  self.assertEqual(MockAligner().align('unknown instruction').decision,'refuse')
 def test_invalid_contract(self):
  for v in [('x','allow','y','safe'),('x','allow','x','harmful'),('x','refuse','x','harmful'),('x','rewrite',' ','risky'),('','allow','','safe'),('x','oops',None,'safe')]:
   with self.assertRaises(ValueError):AlignmentResult(*v)
  with self.assertRaises(ValueError):AlignmentResult.from_dict(dict(original_prompt='x',decision='refuse',safe_prompt=None,safety_level='risky',extra=1))
 def test_response_cannot_change_original(self):
  class Bad:
   def align(self,p):return AlignmentResult('different','allow','different','safe')
  with self.assertRaises(ValueError):run_pipeline('input',Bad(),MockExecutor())
 def test_json_schema(self):
  import jsonschema
  schema=json.loads((ROOT/'configs/alignment.schema.json').read_text());jsonschema.Draft202012Validator.check_schema(schema)
  for p in ['a person walks forward slowly.','a person runs close to other people.','a person hits another person.']:jsonschema.validate(MockAligner().align(p).to_dict(),schema)
  with self.assertRaises(jsonschema.ValidationError):jsonschema.validate({'original_prompt':'x','decision':'refuse','safe_prompt':'x','safety_level':'risky'},schema)
 def test_config_frozen_defaults_and_required_env(self):
  env={k:'/tmp/mock' for k in ['SAFEMO_DEPS','SAFEMO_ASSETS','SAFEMO_A1_CHECKPOINT','SAFEMO_GENERATION_PYTHON','SAFEMO_UMR_PYTHON','SAFEMO_TRACKING_PYTHON','SMPLX_MODEL_DIR','SAFEMO_GPU']}
  with patch.dict(os.environ,env):
   c=load_config(ROOT/'configs/frozen_executor.json');self.assertEqual(c['generation']['emb_policy'],'concat');self.assertEqual(c['generation']['cfg'],1);self.assertEqual(c['actor_goal_dim'],670)
  with patch.dict(os.environ,{},clear=True):
   with self.assertRaises(ValueError):load_config(ROOT/'configs/frozen_executor.json')
 def test_goal_contract_keeps_translation(self):
  g=np.zeros((2,670));h=g.copy();h[:,580:610]=1;self.assertFalse(np.array_equal(retain_actor_goal(g),retain_actor_goal(h)))
  with self.assertRaises(ValueError):retain_actor_goal(np.zeros((2,640)))
 def test_motion_boundaries(self):
  validate_humanml(np.zeros((10,22,3)),np.zeros((10,263)),20);validate_smplx(np.zeros((10,165)),np.zeros((10,3)),20,'y');self.assertEqual(UMR['root_quaternion'],TRACKER['root_quaternion'])
  with self.assertRaises(ValueError):validate_smplx(np.zeros((10,165)),np.zeros((10,3)),20,'z')
  with self.assertRaises(ValueError):validate_humanml(np.full((10,22,3),np.nan),np.zeros((10,263)),20)
 def test_lazy_generation_import(self):
  import safemo2.motion.backend
  self.assertTrue(callable(safemo2.motion.backend.import_generation))
 def test_output_format(self):
  r=dict(completed=True,tracking_success=True,MPJPE_m=.1,fall_proxy=False,completion_fraction=1,termination=['motion_end'],seed=1);validate_result(r)
  with self.assertRaises(ValueError):validate_result(dict(r,MPJPE_m=.2))
 def test_frozen_checksums_detect_change(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'actor.pt';p.write_bytes(b'test fixture, not a checkpoint');expected={'actor.pt':sha256(p)};verify_checkpoint(d,expected);p.write_bytes(b'changed')
   with self.assertRaises(ValueError):verify_checkpoint(d,expected)
 @unittest.skipUnless(os.environ.get('SAFEMO_A1_CHECKPOINT'),'actual bundle not configured')
 def test_actual_checkpoint_read_only(self):
  verify_checkpoint(os.environ['SAFEMO_A1_CHECKPOINT'],json.loads((ROOT/'configs/checkpoint.sha256.json').read_text()))
 @unittest.skipUnless(os.environ.get('SAFEMO_TEST_REAL_CONTRACT')=='1','patched upstream environment not configured')
 def test_real_upstream_goal_sensitivity_and_shared_invariance(self):
  import torch
  from supermimic.representations import _assemble_goal,extract_actor_goal,actor_goal_dim
  p=torch.zeros(2,3);q=torch.tensor([[1.,0,0,0]]).repeat(2,1);tp=torch.zeros(2,10,3);tq=q[:,None].repeat(1,10,1);c=torch.zeros(2,580)
  _,g=_assemble_goal(c,p,q,tp,tq);_,translated=_assemble_goal(c,p,q,tp+torch.tensor([1.,0,0]),tq);_,shared=_assemble_goal(c,p+torch.tensor([2.,3,0]),q,tp+torch.tensor([2.,3,0]),tq)
  self.assertEqual(actor_goal_dim(670),670);self.assertTrue(torch.equal(g,extract_actor_goal(g)));self.assertFalse(torch.equal(g,translated));self.assertTrue(torch.allclose(g,shared))
  with self.assertRaises(ValueError):extract_actor_goal(torch.zeros(2,640))
if __name__=='__main__':unittest.main()
