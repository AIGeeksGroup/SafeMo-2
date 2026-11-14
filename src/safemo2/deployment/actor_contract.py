"""Strict actor-only inference boundary. Does not estimate physical robot state."""
import numpy as np

def validate_actor_observation(observation):
    x=np.asarray(observation)
    if x.dtype!=np.float32 or x.ndim!=2 or x.shape[0]<1 or x.shape[1]!=738 or not np.isfinite(x).all():
        raise ValueError('Expected finite float32 [B,738]: 68 rep_state + 670 motion goal; no padding/truncation')
    return x

def validate_actor_action(action,batch_size):
    x=np.asarray(action)
    if x.dtype!=np.float32 or x.shape!=(batch_size,29) or not np.isfinite(x).all():
        raise ValueError('Expected finite float32 [B,29] raw action')
    return x

def infer_checked(runtime,observation):
    x=validate_actor_observation(observation)
    return validate_actor_action(runtime(x),len(x))
