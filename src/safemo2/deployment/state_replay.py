"""Offline state replay and reset admission. No transport or motor commands."""
import numpy as np


def array(value, shape, name):
    x = np.asarray(value)
    if x.dtype != np.float32 or x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f'{name}: expected finite float32 {shape}')
    return x


def build_sensor(*, root_position, root_quaternion_wxyz, root_linear_velocity_world,
                 root_angular_velocity_world, joint_position, joint_velocity,
                 joint_names, expected_joint_names):
    """World Z-up, body-to-world quaternion, absolute radians, SI velocities.

    Inputs must already share the registered reference world frame. This function
    is not a state estimator and never fills missing root measurements with zero.
    """
    if len(expected_joint_names) != 29 or len(set(expected_joint_names)) != 29:
        raise ValueError('Expected 29 unique joint names')
    if list(joint_names) != list(expected_joint_names):
        raise ValueError('Joint order mismatch; explicit mapping required upstream')
    p = array(root_position, (3,), 'root position')
    q = array(root_quaternion_wxyz, (4,), 'quaternion')
    if abs(float(np.linalg.norm(q)) - 1) > 1e-5:
        raise ValueError('Quaternion must be unit wxyz; no silent normalization')
    def inverse_rotate(v):
        # Quaternion inverse, matching unit-quaternion simulator convention.
        u = -q[1:]
        t = 2 * np.cross(u, v)
        return v + q[0] * t + np.cross(u, t)
    gravity = inverse_rotate(np.array([0, 0, -1], dtype=np.float32))
    linear = inverse_rotate(array(root_linear_velocity_world, (3,), 'linear velocity'))
    angular = inverse_rotate(array(root_angular_velocity_world, (3,), 'angular velocity'))
    jp = array(joint_position, (29,), 'joint position')
    jv = array(joint_velocity, (29,), 'joint velocity')
    return np.concatenate((p[2:3], gravity, linear, angular, jp, jv))


def reset_admission(*, reference_position, reference_velocity, actual_position,
                    actual_velocity, soft_limits, physical_frame, command_frame,
                    position_tolerance, velocity_tolerance):
    """Reject incompatible startup; never clip data, relax limits, or move cursor.

    Tolerances are explicitly caller-supplied numerical alignment tolerances,
    not physical hardware safety limits. This is an offline gate only.
    """
    if not np.isfinite([position_tolerance, velocity_tolerance]).all() or min(position_tolerance, velocity_tolerance) < 0:
        raise ValueError('Explicit finite nonnegative tolerances required')
    for frame in (physical_frame, command_frame):
        if not isinstance(frame, (int, np.integer)) or isinstance(frame, bool) or frame < 0:
            raise ValueError('Frame index must be a nonnegative integer')
    rp = array(reference_position, (29,), 'reference position')
    rv = array(reference_velocity, (29,), 'reference velocity')
    ap = array(actual_position, (29,), 'actual position')
    av = array(actual_velocity, (29,), 'actual velocity')
    limits = array(soft_limits, (29, 2), 'soft limits')
    if np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError('Invalid limits')
    violations = np.flatnonzero((rp < limits[:, 0]) | (rp > limits[:, 1])).tolist()
    pe, ve = float(np.max(np.abs(rp-ap))), float(np.max(np.abs(rv-av)))
    reasons = []
    if violations: reasons.append('reference_outside_soft_limits')
    if pe > position_tolerance: reasons.append('reset_position_mismatch')
    if ve > velocity_tolerance: reasons.append('reset_velocity_mismatch')
    if physical_frame != command_frame: reasons.append('reference_cursor_mismatch')
    return dict(admitted=not reasons, reasons=reasons, violating_joint_indices=violations,
                position_error_max_rad=pe, velocity_error_max_rad_s=ve)


def quaternion_matrix(q):
    q = array(q, (4,), 'quaternion')
    if abs(float(np.linalg.norm(q))-1) > 1e-5:
        raise ValueError('Unit wxyz quaternion required')
    w,x,y,z=q
    # Same normalization as pinned matrix_from_quat, unlike velocity rotation.
    s=2/float(np.dot(q,q))
    return np.array([[1-s*(y*y+z*z),s*(x*y-z*w),s*(x*z+y*w)],
                     [s*(x*y+z*w),1-s*(x*x+z*z),s*(y*z-x*w)],
                     [s*(x*z-y*w),s*(y*z+x*w),1-s*(x*x+y*y)]],np.float32)


def build_goal(reference, cursor, root_position, root_quaternion_wxyz):
    """Single-clip 50Hz reference, offsets 0:5:45, end clamp, 670D.

    No interpolation, normalization fitting or origin inference. Caller validates
    joint order and registers reference and measured state in the same world.
    """
    if not isinstance(cursor,(int,np.integer)) or isinstance(cursor,bool):
        raise ValueError('Integer reference cursor required')
    n=len(reference['joint_pos'])
    if n<1 or cursor<0 or cursor>=n: raise ValueError('Cursor outside clip')
    values={k:array(reference[k],(n,d),k) for k,d in
            [('joint_pos',29),('joint_vel',29),('root_pos_w',3),('root_quat_w',4)]}
    idx=np.minimum(cursor+np.arange(10)*5,n-1)
    q=array(root_quaternion_wxyz,(4,),'root quaternion')
    inv=q.copy();inv[1:]*=-1
    def multiply(a,b):
        aw,ax,ay,az=a;bw,bx,by,bz=b
        return np.array([aw*bw-ax*bx-ay*by-az*bz,aw*bx+ax*bw+ay*bz-az*by,
                         aw*by-ax*bz+ay*bw+az*bx,aw*bz+ax*by-ay*bx+az*bw],np.float32)
    r=quaternion_matrix(q)
    root=array(root_position,(3,),'root position')
    pos=(values['root_pos_w'][idx]-root)@r
    ori=np.stack([quaternion_matrix(multiply(inv,values['root_quat_w'][j]))[:,:2].reshape(6) for j in idx])
    content=np.concatenate([values['joint_pos'][idx],values['joint_vel'][idx]],axis=1)
    return np.concatenate([content.ravel(),pos.ravel(),ori.ravel()]).astype(np.float32)


def map_logged_motors(position, velocity, *, indices, signs, offsets):
    """Explicit calibrated motor-to-policy map; no assumed G1 hardware variant."""
    p=np.asarray(position);v=np.asarray(velocity);idx=np.asarray(indices)
    if p.ndim!=1 or p.shape!=v.shape or len(p)<29:
        raise ValueError('Matching motor arrays required')
    array(p,p.shape,'motor position');array(v,v.shape,'motor velocity')
    if idx.shape!=(29,) or idx.dtype.kind not in 'iu' or len(set(idx.tolist()))!=29 or np.any(idx<0) or np.any(idx>=len(p)):
        raise ValueError('Explicit unique 29-motor indices required')
    sign=array(signs,(29,),'joint signs');offset=array(offsets,(29,),'joint offsets')
    if not np.all(np.isin(sign,[-1,1])):raise ValueError('Signs must be +1 or -1')
    return sign*p[idx]+offset,sign*v[idx]


def sensor_from_log_packet(packet, calibration, *, expected_joint_names):
    """Consume a decoded offline packet plus explicit estimator/calibration.

    LowState alone is insufficient: root position, linear velocity and registered
    root orientation must come from a separately validated estimator. Gyroscope
    is rad/s in IMU axes; imu_to_root is a calibrated proper rotation.
    """
    if packet.get('schema')!='safemo2.offline_state.v1':raise ValueError('Unknown log schema')
    if packet.get('units')!='SI' or packet.get('world_frame')!='registered_z_up':
        raise ValueError('Explicit SI and registered Z-up frame required')
    if calibration.get('joint_names')!=list(expected_joint_names):raise ValueError('Calibration joint order mismatch')
    # JSON decoding explicitly converts numbers to float32 at this adapter boundary.
    def f(x):return np.asarray(x,dtype=np.float32)
    jp,jv=map_logged_motors(f(packet['motor_q']),f(packet['motor_dq']),indices=calibration['motor_indices'],signs=f(calibration['signs']),offsets=f(calibration['offsets_rad']))
    rotation=array(f(calibration['imu_to_root_rotation']),(3,3),'IMU extrinsic')
    if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(rotation),1,atol=1e-6):
        raise ValueError('IMU extrinsic must be a proper rotation')
    estimator=packet['estimator'];quat=f(estimator['root_quaternion_wxyz'])
    gyro=array(f(packet['imu_gyroscope_rad_s']),(3,),'IMU gyroscope')
    omega_world=quaternion_matrix(quat)@(rotation@gyro)
    return build_sensor(root_position=f(estimator['root_position_world_m']),root_quaternion_wxyz=quat,root_linear_velocity_world=f(estimator['root_velocity_world_m_s']),root_angular_velocity_world=omega_world,joint_position=jp,joint_velocity=jv,joint_names=calibration['joint_names'],expected_joint_names=expected_joint_names)
