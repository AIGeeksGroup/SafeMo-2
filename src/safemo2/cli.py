import argparse, importlib, json
from pathlib import Path
from .interfaces.alignment import MockAligner
from .interfaces.pipeline import run_pipeline, MockExecutor

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['mock','run','evaluate']);p.add_argument('--instruction',default='a person walks forward slowly.');p.add_argument('--config',type=Path);p.add_argument('--output',type=Path);p.add_argument('--motion',type=Path);p.add_argument('--aligner',help='Importable module:factory; factory returns an Aligner');a=p.parse_args()
    aligner=MockAligner()
    if a.aligner:
        module,factory=a.aligner.split(':');aligner=getattr(importlib.import_module(module),factory)()
    if a.command=='mock':result=run_pipeline(a.instruction,aligner,MockExecutor())
    else:
        if not a.config or not a.output:p.error('--config and --output required for GPU execution')
        if a.command=='evaluate' and not a.motion:p.error('--motion required')
        from .config import load_config
        from .robotics.executor import FrozenExecutor
        repo=Path(__file__).resolve().parents[2]
        executor=FrozenExecutor(load_config(a.config),a.output.resolve(),repo)
        if a.command=='evaluate':
            a.output.mkdir(parents=True,exist_ok=False);result=executor.evaluate_reference(a.motion.resolve())
        else:result=run_pipeline(a.instruction,aligner,executor)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
