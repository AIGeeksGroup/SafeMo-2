"""Clone exact upstream commits into an empty dependency directory; never reset existing work."""
import argparse,json,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);a=p.parse_args();repo=Path(__file__).resolve().parents[1]
for spec in json.loads((repo/'configs/upstreams.lock.json').read_text()):
 dest=a.directory/spec['name']
 if dest.exists():raise SystemExit(f'Refusing to modify existing dependency: {dest}')
 dest.parent.mkdir(parents=True,exist_ok=True)
 subprocess.run(['git','clone',spec['url'],str(dest)],check=True)
 subprocess.run(['git','-C',str(dest),'checkout','--detach',spec['commit']],check=True)
 if spec['name']=='supermimic':
  patch=repo/'patches/supermimic-a1.patch'
  subprocess.run(['git','-C',str(dest),'apply','--check',str(patch)],check=True)
  subprocess.run(['git','-C',str(dest),'apply',str(patch)],check=True)
