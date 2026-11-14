import unittest
import numpy as np
from safemo2.deployment.offline_guard import OfflineGuard
class OfflineGuardTests(unittest.TestCase):
 def create(self):
  return OfflineGuard(lower=[-1,-1],upper=[1,1],velocity_limit=[2,2],action_limit=[1,1],target_rate=[.5,.5],scale=[1,1],offset=[0,0],timeout_s=.1,startup_s=.2,shutdown_s=.2)
 def armed(self):
  g=self.create();g.arm(now=0.,position=[0,0],observation_time=0.,sequence=0);return g
 def tick(self,g,**kw):
  v=dict(now=.02,observation_time=.02,sequence=1,position=[0,0],velocity=[0,0],action=[.8,-.8]);v.update(kw);return g.tick(**v)
 def test_no_hardware_defaults(self):
  with self.assertRaises(TypeError):OfflineGuard()
  with self.assertRaises(ValueError):OfflineGuard(lower=[-1],upper=[1],velocity_limit=[1],action_limit=[1],target_rate=[2],scale=[1],offset=[0],timeout_s=.1,startup_s=.2,shutdown_s=.2)
 def test_disarmed_no_output(self):self.assertIsNone(self.tick(self.create()).target)
 def test_startup_and_rate(self):
  g=self.armed();r=self.tick(g);np.testing.assert_allclose(r.target,[.01,-.01]);self.assertEqual(r.state,'STARTING')
 def test_position_limit(self):self.assertEqual(self.tick(self.armed(),position=[1.01,0]).state,'FAULT')
 def test_velocity_limit(self):self.assertEqual(self.tick(self.armed(),velocity=[2.01,0]).state,'FAULT')
 def test_magnitude_limit(self):self.assertEqual(self.tick(self.armed(),action=[1.01,0]).state,'FAULT')
 def test_nonfinite_and_shape(self):
  for x in [[np.nan,0],[np.inf,0],[0]]:self.assertIsNone(self.tick(self.armed(),action=x).target)
 def test_stale_future_sequence(self):
  for kw in [dict(observation_time=-1),dict(observation_time=.03),dict(sequence=0),dict(now=-1),dict(now=np.nan)]:self.assertEqual(self.tick(self.armed(),**kw).state,'FAULT')
 def test_watchdog_without_tick(self):self.assertEqual(self.armed().watchdog(.101).state,'FAULT')
 def test_fault_latches(self):
  g=self.armed();g.emergency_stop();self.assertIsNone(self.tick(g).target);self.assertEqual(g.arm(now=1,position=[0,0],observation_time=1,sequence=1).state,'FAULT')
 def test_shutdown_requires_explicit_pose(self):
  g=self.armed();self.assertEqual(g.request_shutdown(now=.01,approved_target=None).state,'FAULT')
 def test_smooth_shutdown(self):
  g=self.armed();self.tick(g);g.request_shutdown(now=.02,approved_target=[0,0]);prev=g.last.copy()
  for i in range(2,15):
   r=self.tick(g,now=.02*i,observation_time=.02*i,sequence=i)
   if r.target is not None:self.assertLessEqual(float(abs(r.target-prev).max()),.01000001);prev=r.target
  self.assertEqual(g.state,'STOPPED');self.assertIsNone(self.tick(g,now=.3,observation_time=.3,sequence=15).target)
 def test_out_of_bounds_initial_pose(self):
  g=self.create();self.assertIsNone(g.arm(now=0,position=[2,0],observation_time=0,sequence=0).target)
 def test_nominal_jumps_are_rate_limited(self):
  g=self.armed();last=np.zeros(2)
  for i in range(1,100):
   r=self.tick(g,now=.02*i,observation_time=.02*i,sequence=i,action=[(-1)**i]*2)
   self.assertLessEqual(float(abs(r.target-last).max()),.0100001);last=r.target
  self.assertEqual(g.state,'RUNNING')
if __name__=='__main__':unittest.main()
