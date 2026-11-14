import unittest
import numpy as np
from safemo2.deployment.state_replay import build_sensor, reset_admission

class StateReplayTests(unittest.TestCase):
    def setUp(self):
        self.names=[f'joint_{i}' for i in range(29)]
        self.args=dict(root_position=np.array([2,3,1],np.float32),root_quaternion_wxyz=np.array([1,0,0,0],np.float32),root_linear_velocity_world=np.array([1,2,3],np.float32),root_angular_velocity_world=np.array([4,5,6],np.float32),joint_position=np.arange(29,dtype=np.float32)/100,joint_velocity=np.zeros(29,np.float32),joint_names=self.names,expected_joint_names=self.names)
        self.gate=dict(reference_position=np.zeros(29,np.float32),reference_velocity=np.zeros(29,np.float32),actual_position=np.zeros(29,np.float32),actual_velocity=np.zeros(29,np.float32),soft_limits=np.tile(np.array([-1,1],np.float32),(29,1)),physical_frame=0,command_frame=0,position_tolerance=1e-5,velocity_tolerance=1e-5)
    def test_identity(self):
        x=build_sensor(**self.args)
        self.assertEqual(x.shape,(68,)); self.assertEqual(x.dtype,np.float32)
        np.testing.assert_array_equal(x[:10],[1,0,0,-1,1,2,3,4,5,6])
    def test_yaw_and_quaternion_sign(self):
        self.args['root_quaternion_wxyz']=np.array([2**-.5,0,0,2**-.5],np.float32)
        x=build_sensor(**self.args)
        np.testing.assert_allclose(x[4:7],[2,-1,3],atol=1e-6)
        self.args['root_quaternion_wxyz']*=-1
        np.testing.assert_array_equal(x,build_sensor(**self.args))
    def test_horizontal_translation_invariance(self):
        x=build_sensor(**self.args);self.args['root_position'][:2]+=10
        np.testing.assert_array_equal(x,build_sensor(**self.args))
    def test_reject_bad_measurement(self):
        for key in ['root_position','root_linear_velocity_world','joint_velocity']:
            old=self.args[key];self.args[key]=old.astype(np.float64)
            with self.assertRaises(ValueError):build_sensor(**self.args)
            self.args[key]=old
        self.args['root_position'][0]=np.nan
        with self.assertRaises(ValueError):build_sensor(**self.args)
    def test_reject_quaternion_and_joint_order(self):
        self.args['root_quaternion_wxyz']*=2
        with self.assertRaises(ValueError):build_sensor(**self.args)
        self.args['root_quaternion_wxyz']/=2
        self.args['joint_names']=self.names[::-1]
        with self.assertRaises(ValueError):build_sensor(**self.args)
    def test_reset_admission(self):self.assertTrue(reset_admission(**self.gate)['admitted'])
    def test_clipping_is_rejected_without_mutation(self):
        self.gate['reference_position'][0]=1.2;self.gate['actual_position'][0]=1
        result=reset_admission(**self.gate)
        self.assertFalse(result['admitted']);self.assertIn('reference_outside_soft_limits',result['reasons'])
        self.assertIn('reset_position_mismatch',result['reasons'])
        self.assertAlmostEqual(float(self.gate['reference_position'][0]),1.2,places=6)
    def test_cursor_velocity_and_bad_tolerance(self):
        self.gate['command_frame']=1;self.gate['actual_velocity'][0]=.1
        r=reset_admission(**self.gate)
        self.assertEqual(set(r['reasons']),{'reset_velocity_mismatch','reference_cursor_mismatch'})
        self.gate['position_tolerance']=float('nan')
        with self.assertRaises(ValueError):reset_admission(**self.gate)

class GoalAndPacketTests(unittest.TestCase):
    def test_goal_shared_translation_and_reference_only_translation(self):
        from safemo2.deployment.state_replay import build_goal
        ref=dict(joint_pos=np.zeros((4,29),np.float32),joint_vel=np.zeros((4,29),np.float32),root_pos_w=np.zeros((4,3),np.float32),root_quat_w=np.tile(np.array([1,0,0,0],np.float32),(4,1)))
        q=np.array([1,0,0,0],np.float32);pos=np.zeros(3,np.float32)
        base=build_goal(ref,0,pos,q)
        self.assertEqual(base.shape,(670,))
        np.testing.assert_array_equal(base[610:616],[1,0,0,1,0,0])
        ref['root_pos_w']+=np.array([1,2,3],np.float32)
        moved=build_goal(ref,0,pos,q)
        np.testing.assert_array_equal(moved[580:610].reshape(10,3),np.tile([1,2,3],(10,1)))
        np.testing.assert_array_equal(build_goal(ref,0,np.array([1,2,3],np.float32),q),base)
        ref['joint_pos'][:,0]=np.arange(4)
        goal=build_goal(ref,2,pos,q)
        np.testing.assert_array_equal(goal[:580].reshape(10,58)[:,0],[2,3,3,3,3,3,3,3,3,3])
    def test_explicit_motor_permutation_and_imu_calibration(self):
        from safemo2.deployment.state_replay import sensor_from_log_packet
        names=[str(i) for i in range(29)]
        calibration=dict(joint_names=names,motor_indices=list(range(28,-1,-1)),signs=[-1]*29,offsets_rad=[.1]*29,imu_to_root_rotation=[[0,-1,0],[1,0,0],[0,0,1]])
        packet=dict(schema='safemo2.offline_state.v1',units='SI',world_frame='registered_z_up',motor_q=list(range(35)),motor_dq=list(range(35)),imu_gyroscope_rad_s=[1,0,0],estimator=dict(root_quaternion_wxyz=[1,0,0,0],root_position_world_m=[0,0,1],root_velocity_world_m_s=[0,0,0]))
        x=sensor_from_log_packet(packet,calibration,expected_joint_names=names)
        np.testing.assert_allclose(x[7:10],[0,1,0]);np.testing.assert_allclose(x[10:39],-np.arange(28,-1,-1)+.1,atol=1e-6)
        del packet['estimator']
        with self.assertRaises(KeyError):sensor_from_log_packet(packet,calibration,expected_joint_names=names)
    def test_reject_duplicate_mapping_and_bad_imu(self):
        from safemo2.deployment.state_replay import map_logged_motors
        with self.assertRaises(ValueError):map_logged_motors(np.zeros(35,np.float32),np.zeros(35,np.float32),indices=[0]*29,signs=np.ones(29,np.float32),offsets=np.zeros(29,np.float32))
