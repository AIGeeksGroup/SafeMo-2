def validate_result(result):
    import math
    required={"completed","tracking_success","MPJPE_m","fall_proxy","completion_fraction","termination","seed"}
    if not required <= result.keys(): raise ValueError("Incomplete evaluation result")
    for k in ("MPJPE_m","completion_fraction"):
        if not isinstance(result[k], (int,float)) or not math.isfinite(result[k]):raise ValueError(k)
    if result['MPJPE_m']<0 or not 0<=result['completion_fraction']<=1:raise ValueError("Invalid metric range")
    if not isinstance(result['termination'],list):raise ValueError("termination must be a list")
    if result['tracking_success'] and (not result['completed'] or result['fall_proxy'] or result['MPJPE_m']>=.15):
        raise ValueError("Strict success contradicts metrics")
    return result
