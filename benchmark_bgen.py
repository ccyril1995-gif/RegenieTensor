"""Alternating synchronized wall time comparison for streamed BGEN on CUDA."""
from pathlib import Path
import json
import time
import sys
import numpy as np
import torch
from genotypes import source, aligned
from rt_engine import analyze


def benchmark(folder):
    """Rotate synchronous and threaded reads and check every result against the first run."""
    with source('bgen',folder/'paired.bgen',folder/'paired.sample') as g:
        y=aligned(folder/'pheno.txt',g.ids,['Y'])
        cov=aligned(folder/'cov.txt',g.ids)
        times={0:[],1:[],2:[],4:[]}
        baseline=None
        for i in range(4):
            for workers in np.roll([0,1,2,4],i):
                torch.cuda.synchronize()
                start=time.perf_counter()
                r=analyze(g,g.chrom,y,cov,block=128,device='cuda',io_workers=int(workers))
                torch.cuda.synchronize()
                times[workers].append(time.perf_counter()-start)
                if baseline is None:
                    baseline=r
                for k in ('loco','beta','se','neg_log10_p'):
                    np.testing.assert_allclose(r[k],baseline[k],atol=1e-10)
        print(json.dumps(dict(shape=g.shape,seconds=times),indent=2))


if __name__=='__main__':
    benchmark(Path(sys.argv[1]))

