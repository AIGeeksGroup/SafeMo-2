import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np

class PacketReplayCliTests(unittest.TestCase):
    def test_timestamp_and_missing_state_fail_without_output(self):
        repo=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);names=[str(i) for i in range(29)]
            np.savez(p/'ref.npz',fps=np.array([50]),joint_names=np.array(names),joint_pos=np.zeros((2,29),np.float32),joint_vel=np.zeros((2,29),np.float32),root_pos_w=np.zeros((2,3),np.float32),root_quat_w=np.tile(np.array([1,0,0,0],np.float32),(2,1)))
            calibration=dict(joint_names=names,motor_indices=list(range(29)),signs=[1]*29,offsets_rad=[0]*29,imu_to_root_rotation=np.eye(3).tolist())
            (p/'cal.json').write_text(json.dumps(calibration))
            packet=dict(schema='safemo2.offline_state.v1',units='SI',world_frame='registered_z_up',timestamp_s=1,reference_cursor=0,motor_q=[0]*29,motor_dq=[0]*29,imu_gyroscope_rad_s=[0]*3,estimator=dict(timestamp_s=1,root_quaternion_wxyz=[1,0,0,0],root_position_world_m=[0,0,1],root_velocity_world_m_s=[0]*3))
            cmd=[sys.executable,str(repo/'scripts/pre_real/replay_packets.py'),'--packets',str(p/'packets.jsonl'),'--calibration',str(p/'cal.json'),'--reference',str(p/'ref.npz'),'--max-estimator-skew-s','0','--output',str(p/'out.npz')]
            env={**os.environ,'PYTHONPATH':str(repo/'src')}
            for mutate in ['duplicate_time','estimator_skew','missing_velocity','bad_imu']:
                q=json.loads(json.dumps(packet));cal=json.loads(json.dumps(calibration))
                if mutate=='estimator_skew':q['estimator']['timestamp_s']=0
                if mutate=='missing_velocity':del q['estimator']['root_velocity_world_m_s']
                if mutate=='bad_imu':cal['imu_to_root_rotation'][0][0]=2
                (p/'cal.json').write_text(json.dumps(cal))
                (p/'packets.jsonl').write_text(json.dumps(q)+'\n'+(json.dumps(q)+'\n' if mutate=='duplicate_time' else ''))
                r=subprocess.run(cmd,env=env,capture_output=True,text=True)
                self.assertNotEqual(r.returncode,0,mutate);self.assertFalse((p/'out.npz').exists())
            (p/'cal.json').write_text(json.dumps(calibration));(p/'packets.jsonl').write_text(json.dumps(packet)+'\n')
            r=subprocess.run(cmd,env=env,capture_output=True,text=True);self.assertEqual(r.returncode,0,r.stderr)
            self.assertEqual(np.load(p/'out.npz')['actor_observation'].shape,(1,738))
