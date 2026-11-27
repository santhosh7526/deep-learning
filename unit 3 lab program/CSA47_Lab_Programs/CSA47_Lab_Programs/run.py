"""Run a CSA47 lab experiment by its original number."""
import argparse
from importlib import import_module
from pathlib import Path
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'

NUMBERS=(*range(1,12),*range(25,49))

def main(number=None):
    parser=argparse.ArgumentParser(description=__doc__)
    if number is None:
        parser.add_argument('number',type=int,choices=NUMBERS)
    parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--output',type=Path,default=Path('outputs'))
    parser.add_argument('--images',type=Path,help='ImageFolder dataset for 41 or 46')
    parser.add_argument('--predict',type=Path,help='Classify a new image after training 41 or 46')
    parser.add_argument('--series',type=Path,help='Single-column temperature CSV without a header for 48')
    parser.add_argument('--limit',type=int,default=10000,help='MNIST training sample cap')
    parser.add_argument('--test-limit',type=int,default=2000,help='MNIST test sample cap')
    args=parser.parse_args()
    n=number if number is not None else args.number
    if min(args.epochs,args.limit,args.test_limit)<1:
        parser.error('epochs and dataset limits must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    module=('foundations' if n<12 else 'sequences' if n>=47 else
            'vision' if n in (34,38,39,40,41,42,43,44,45,46) else 'networks')
    getattr(import_module(module),f'exp{n:02d}')(args)

if __name__=='__main__':
    main()
