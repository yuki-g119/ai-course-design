"""Paired, class-stratified bootstrap with repeated-text clusters."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import binomtest


def compare(correct, labels, hashes):
    rng = np.random.default_rng(2026)
    scores = correct.to_numpy(dtype=float)
    obs = scores.mean(0)
    boot = np.zeros((10000, len(obs)))
    for y in (0,1):
        mask = labels == y
        _, inv, sizes = np.unique(hashes[mask], return_inverse=True, return_counts=True)
        sums = np.zeros((len(sizes),len(obs)))
        np.add.at(sums,inv,scores[mask])
        for start in range(0,len(boot),200):
            idx = rng.integers(len(sizes),size=(200,len(sizes)))
            boot[start:start+200] += .5*sums[idx].sum(1)/sizes[idx].sum(1)[:,None]
    rows = []
    for i,j in combinations(range(len(obs)),2):
        delta = scores[:,j]-scores[:,i]
        wins,losses = int((delta>0).sum()),int((delta<0).sum())
        lo,hi = np.quantile(boot[:,j]-boot[:,i],[.025,.975])
        p = binomtest(wins,wins+losses).pvalue if wins+losses else 1.
        rows.append(dict(A=correct.columns[i],B=correct.columns[j],B_minus_A=obs[j]-obs[i],
                         B_only=wins,A_only=losses,low=lo,high=hi,p=p))
    pairs=pd.DataFrame(rows).sort_values('p')
    pairs['holm']=(pairs.p*np.arange(len(rows),0,-1)).cummax().clip(upper=1)
    return np.quantile(boot,[.025,.975],axis=0),pairs
