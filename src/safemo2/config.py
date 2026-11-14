import json, os, re
from pathlib import Path

def load_config(path):
    def expand(value):
        if isinstance(value, str):
            def replace(match):
                key=match.group(1)
                if key not in os.environ or not os.environ[key]:
                    raise ValueError(f"Missing environment variable: {key}")
                return os.environ[key]
            return re.sub(r"\$\{([A-Z0-9_]+)\}", replace, value)
        if isinstance(value, list): return [expand(x) for x in value]
        if isinstance(value, dict): return {k:expand(v) for k,v in value.items()}
        return value
    cfg=expand(json.loads(Path(path).read_text()))
    if cfg.get("actor_goal_dim") != 670 or cfg.get("reward_variant") != "A1" or cfg.get("training") is not False:
        raise ValueError("Frozen executor requires 670D A1, original reward, training=false")
    return cfg
