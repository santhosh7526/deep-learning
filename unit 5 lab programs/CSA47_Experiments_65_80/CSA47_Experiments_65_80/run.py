import argparse
from importlib import import_module
from pathlib import Path
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'

def main(number=None):
    p=argparse.ArgumentParser(description='CSA47 experiments 65–80')
    if number is None:
        p.add_argument('number',type=int,choices=range(65,81))
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--output',type=Path,default=Path('outputs'))
    p.add_argument('--parallel',type=Path,help='CSV with source,target columns for 65')
    p.add_argument('--wav',type=Path,help='stereo microphone WAV for 73')
    p.add_argument('--reference',type=Path,help='optional aligned stereo source references')
    a=p.parse_args()
    if a.epochs<1:
        p.error('--epochs must be positive')
    a.output.mkdir(parents=True,exist_ok=True)
    n=a.number if number is None else number
    deep=n in (65,66,80)
    if deep:
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(42)
    getattr(import_module('deep_labs' if deep else 'analysis_labs'),f'exp{n}')(a)

if __name__=='__main__':
    main()
