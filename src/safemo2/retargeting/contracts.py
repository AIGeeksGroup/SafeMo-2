"""Explicit boundary conventions; no silent axis or quaternion conversion."""
HUMANML={"joints":22,"features":263,"fps":20,"up":"y"}
SMPLX={"pose_dim":165,"up":"y","gender":"neutral"}
UMR={"joints":29,"qpos_dim":36,"root_quaternion":"wxyz","up":"z"}
TRACKER={"joints":29,"fps":50,"root_quaternion":"wxyz","up":"z"}

def validate_humanml(joints, features, fps):
    import numpy as np
    if joints.ndim!=3 or joints.shape[1:]!=(22,3) or features.shape!=(len(joints),263) or len(joints)<3 or fps!=20:
        raise ValueError("Invalid HumanML shape/fps")
    if not np.isfinite(joints).all() or not np.isfinite(features).all(): raise ValueError("Non-finite motion")

def validate_smplx(poses, trans, fps, up):
    import numpy as np
    if poses.ndim!=2 or poses.shape[1]!=165 or trans.shape!=(len(poses),3) or fps<=0 or up!='y':
        raise ValueError("Invalid SMPL-X boundary")
    if not np.isfinite(poses).all() or not np.isfinite(trans).all():raise ValueError("Non-finite SMPL-X")
