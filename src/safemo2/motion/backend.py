"""Lazy upstream imports: importing this module never allocates a GPU."""
import importlib, sys
from pathlib import Path

def import_generation(dependencies):
    sys.path.insert(0,str(Path(dependencies)/"SafeMo/mmu"))
    return {name:importlib.import_module(name) for name in (
        "safemo_mmu.modeling", "closd.diffusion_planner.utils.sampler_util",
        "closd.diffusion_planner.data_loaders.humanml.scripts.motion_process")}
