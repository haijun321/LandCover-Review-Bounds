"""Offline aggregate verification and crossed resampling. No raster data needed."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
def weights():
    # Independent implementation of original Park-Miller stream.
    mod=2**31-1;q=mod//10
    t=73021;v=[]
    while len(v)<150000:
        t=(16807*t)%mod
        if t<=10*q:v.append((t-1)//q)
    counts=np.array([np.bincount(k,minlength=10) for k in np.array(v).reshape(-1,10)]).reshape(5000,3,10)
    a=counts[:,0,:,None].repeat(20,axis=2).reshape(-1,200)
    b=np.tile(counts[:,1:,:].reshape(-1,20),(1,10))
    assert np.all((a*b).sum(1)==200)
    return {'paired':a*b,'seed':a,'field':b}
