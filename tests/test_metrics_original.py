import unittest
import numpy as np
from safemo2.evaluation.metrics import decompose,rotate_z,yaw,wrap,legacy_aligned_reference,quat_mul

def qyaw(a):
 a=np.asarray(a);return np.stack([np.cos(a/2),a*0,a*0,np.sin(a/2)],axis=-1)
class MetricTests(unittest.TestCase):
 def setUp(self):
  self.root=np.array([[0.,0.,1.],[.3,.2,1.1],[.6,.3,1.]])
  self.quat=qyaw(np.array([.2,.4,.6]))
  self.body=self.root[:,None,:]+rotate_z(np.array([[[0.,0.,0.],[.2,.1,.4],[-.2,-.1,-.8]]]*3),np.array([.2,.4,.6]))
 def calc(self,b=None,r=None,q=None):return decompose(self.body,self.body if b is None else b,self.root,self.root if r is None else r,self.quat,self.quat if q is None else q)
 def test_reference_equals_prediction(self):
  for v in self.calc().values():np.testing.assert_allclose(v,0,atol=1e-14)
 def test_quaternion_double_cover(self):
  for v in self.calc(q=-self.quat).values():np.testing.assert_allclose(v,0,atol=1e-14)
 def test_constant_translation(self):
  v=np.array([3.,4.,0.]);d=self.calc(self.body+v,self.root+v)
  np.testing.assert_allclose(d['global_mpjpe_m'],5)
  for k in ['root_relative_mpjpe_m','first_frame_aligned_global_mpjpe_m','per_frame_aligned_mpjpe_m']:np.testing.assert_allclose(d[k],0,atol=1e-14)
 def test_constant_coordinate_yaw_translation(self):
  a=1.1;v=np.array([2.,-4.,.3]);d=self.calc(rotate_z(self.body,a)+v,rotate_z(self.root,a)+v,quat_mul(qyaw(a),self.quat))
  np.testing.assert_allclose(d['first_frame_aligned_global_mpjpe_m'],0,atol=1e-14)
  np.testing.assert_allclose(d['heading_local_mpjpe_m'],0,atol=1e-14)
 def test_accumulated_drift_not_removed_by_first_frame(self):
  drift=np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]])
  d=self.calc(self.body+drift[:,None,:],self.root+drift)
  np.testing.assert_allclose(d['first_frame_aligned_global_mpjpe_m'],[0,1,2],atol=1e-14)
  np.testing.assert_allclose(d['per_frame_aligned_mpjpe_m'],0,atol=1e-14)
 def test_yaw_drift_retained_in_root_relative(self):
  a=np.array([0.,.1,.3]);b=rotate_z(self.body-self.root[:,None,:],a)+self.root[:,None,:]
  d=self.calc(b,q=quat_mul(qyaw(a),self.quat))
  np.testing.assert_allclose(d['root_yaw_error_rad'],a,atol=1e-14)
  self.assertGreater(d['root_relative_mpjpe_m'][-1],.01)
  np.testing.assert_allclose(d['per_frame_aligned_mpjpe_m'],0,atol=1e-14)
 def test_height_error_retained(self):
  v=np.array([0.,0.,.2]);d=self.calc(self.body+v,self.root+v)
  np.testing.assert_allclose(d['per_frame_aligned_mpjpe_m'],.2)
  np.testing.assert_allclose(d['root_relative_mpjpe_m'],0,atol=1e-14)
 def test_local_joint_error_not_hidden(self):
  b=self.body.copy();b[:,1,0]+=.3;d=self.calc(b)
  for k in ['global_mpjpe_m','root_relative_mpjpe_m','per_frame_aligned_mpjpe_m']:np.testing.assert_allclose(d[k],.1,atol=1e-14)
 def test_pi_wrap(self):np.testing.assert_allclose(wrap(np.deg2rad(179)-np.deg2rad(-179)),np.deg2rad(-2),atol=1e-14)
 def test_known_wxyz_yaw(self):np.testing.assert_allclose(yaw([[2**-.5,0,0,2**-.5]]),np.pi/2,atol=1e-14)
 def test_legacy_identity(self):np.testing.assert_allclose(legacy_aligned_reference(self.body,self.root,self.root,self.quat,self.quat),self.body,atol=1e-14)
 def test_invalid_quaternion(self):
  with self.assertRaises(ValueError):self.calc(q=self.quat*0)
 def test_nonfinite_positions(self):
  with self.assertRaises(ValueError):self.calc(b=self.body*np.nan)
 def test_shape_mismatch(self):
  with self.assertRaises(ValueError):self.calc(b=self.body[:1])
if __name__=='__main__':unittest.main(verbosity=2)
