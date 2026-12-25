"""2 轮工程冒烟；指标不作为正式实验结论。"""
from .runtime import run_case
import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, choices=[2, 3], default=2)
    parser.add_argument('--batch', type=int, choices=[8, 16], default=16)
    parser.add_argument('--workers', type=int, choices=[0, 2, 4], default=0)
    parser.add_argument('--name', default='smoke_v1')
    args = parser.parse_args()
    run_case(args.name, epochs=args.epochs, batch=args.batch, workers=args.workers)
