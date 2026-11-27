"""Run a CSA47 CO4 Python experiment by number."""
import argparse
import os
from pathlib import Path
from importlib import import_module
os.environ.setdefault("MPLBACKEND","Agg")
os.environ["OMP_NUM_THREADS"]="1"

def main(number=None):
    parser=argparse.ArgumentParser(description=__doc__)
    if number is None:
        parser.add_argument("number",type=int,choices=range(49,65))
    parser.add_argument("--epochs",type=int,default=15)
    parser.add_argument("--csv",type=Path)
    parser.add_argument("--target",type=int,default=0,help="zero-based target column for forecasting")
    parser.add_argument("--text",type=Path,help="UTF-8 corpus for 50 and 53")
    parser.add_argument("--prompt")
    parser.add_argument("--output",type=Path,default=Path("outputs"))
    args=parser.parse_args()
    if args.epochs<1:
        parser.error("--epochs must be positive")
    args.number=number if number is not None else args.number
    args.output.mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(42)
    n=args.number
    name="gradients" if n==59 else "language" if n in (49,50,53,63,64) else "forecasting"
    getattr(import_module(name),f"exp{n}")(args)

if __name__=="__main__":
    main()
