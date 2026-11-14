import unittest,numpy as np
from safemo2.deployment.actor_contract import infer_checked,validate_actor_observation
class DeploymentContractTests(unittest.TestCase):
 def test_rejects_old_goal_and_proprio_layout(self):
  for n in [640,670,708,765]:
   with self.assertRaises(ValueError):validate_actor_observation(np.zeros((1,n),np.float32))
 def test_no_padding_cast_or_truncation(self):
  for x in [np.zeros((1,738),np.float64),np.zeros(738,np.float32),np.zeros((0,738),np.float32),np.full((1,738),np.nan,np.float32)]:
   with self.assertRaises(ValueError):validate_actor_observation(x)
 def test_checked_inference(self):
  x=np.zeros((2,738),np.float32);self.assertEqual(infer_checked(lambda x:np.zeros((len(x),29),np.float32),x).shape,(2,29))
  with self.assertRaises(ValueError):infer_checked(lambda x:np.zeros((2,28),np.float32),x)
if __name__=='__main__':unittest.main()
