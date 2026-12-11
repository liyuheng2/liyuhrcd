"""Tie-aware rank statistics, requiring only NumPy."""
import numpy as np


def ranks(x):
    _,inverse,counts=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(counts-1)/2)[inverse]


def correlation(x,y):
    return float(np.corrcoef(ranks(x),ranks(y))[0,1])


def binary_scores(y,score):
    count=y.sum()
    auc=(ranks(score)[y==1].sum()-count*(count+1)/2)/(count*(len(y)-count))
    order=np.argsort(-score,kind='stable')
    endpoints=np.r_[np.flatnonzero(np.diff(score[order])),len(y)-1]
    tp=np.cumsum(y[order])[endpoints]
    ap=np.sum(np.diff(np.r_[0,tp])/count*tp/(endpoints+1))
    return float(auc),float(ap)

