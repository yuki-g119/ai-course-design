"""Prespecified ten-run style matrix; this stage runs smoke only when requested."""
import argparse
from .transfer import run
from ..common import config
def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke-test',action='store_true');a=p.parse_args();cfg=config('style.yaml')
    for pair in ['gear','animal']:
        if a.smoke_test:run(pair,True);continue
        for weight in cfg['weight_candidates']:run(pair,False,{'style_weight':weight},f'{pair}_full_beta{weight:g}')
        for name in ['shallow','deep']:run(pair,False,{'style_layers':cfg['layer_sets'][name]},f'{pair}_{name}')
if __name__=='__main__':main()
