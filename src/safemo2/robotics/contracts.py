import hashlib
from pathlib import Path
ACTOR_GOAL_DIM=670
ROOT_WINDOW=slice(580,610)

def retain_actor_goal(goal):
    if goal.shape[-1] != ACTOR_GOAL_DIM:
        raise ValueError("Expected full 670D goal; a 640D A0 actor is incompatible")
    return goal

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""): h.update(b)
    return h.hexdigest()

def verify_checkpoint(directory, expected):
    actual={name:sha256(Path(directory)/name) for name in expected}
    if actual != expected: raise ValueError("Frozen A1-60k checkpoint checksum mismatch")
    return actual
