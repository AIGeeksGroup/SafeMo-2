"""Fetch pinned public assets, verify hashes; licensed/private assets remain manual."""
import argparse,json,urllib.request
from pathlib import Path
from safemo2.robotics.contracts import sha256
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();repo=Path(__file__).resolve().parents[1]
for row in json.loads((repo/'configs/assets.lock.json').read_text()):
 if 'repo' not in row:
  print('Manual authorized asset required:',row['file']);continue
 dest=a.output/row['repo'].split('/')[-1]/row['file'];dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():
  if sha256(dest)!=row['sha256']:raise SystemExit(f'Existing asset differs; not overwriting: {dest}')
  continue
 url=f"https://huggingface.co/{row['repo']}/resolve/{row['revision']}/{row['file']}"
 tmp=dest.with_suffix(dest.suffix+'.part')
 with urllib.request.urlopen(url,timeout=120) as src,tmp.open('xb') as out:
  while chunk:=src.read(1024*1024):out.write(chunk)
 if sha256(tmp)!=row['sha256']:raise SystemExit(f'Checksum mismatch: {tmp}')
 tmp.rename(dest);print('Verified',dest)
