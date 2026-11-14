import argparse
from safemo2.motion.backend import import_generation
p=argparse.ArgumentParser();p.add_argument('--dependencies',required=True);a=p.parse_args()
print('Imported:',', '.join(import_generation(a.dependencies)))
