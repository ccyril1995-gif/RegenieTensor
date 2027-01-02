"""Time matched FP64 backend runs on an existing phase4_bench.py cohort."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from genotypes import source,aligned
from rt_engine import analyze


def benchmark(root, mode, block, runs, native_first=False):
    binary=mode!='qt'
    traits=['B1','B2'] if binary else ['Q1','Q2']
    correction=mode if mode in ('spa','firth') else 'score'
    with source('bed',root/'sim') as g:
        y=aligned(root/'pheno',g.ids,traits)
        cov=aligned(root/'cov',g.ids)
        opts=dict(device='cuda',block=block,binary=binary,correction=correction,threshold=.001)
        times={'native':[],'torch':[]}
        peak={'native':[],'torch':[]}
        torch.cuda.init()
        # Initialize each backend and GPU libraries on a small input without timing it.
        rng=np.random.default_rng(37)
        a=rng.binomial(2,.3,(512,64)).astype(float)
        v=rng.binomial(1,.2,(512,2)).astype(float) if binary else rng.normal(size=(512,2))
        for name in times:
            analyze(a,np.arange(64)%4,v,backend=name,**opts)
        max_abs={}
        for repeat in range(runs):
            values={}
            for name in (['torch','native'] if repeat%2==int(native_first) else ['native','torch']):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                result=analyze(g,g.chrom,y,cov,backend=name,**opts)
                torch.cuda.synchronize()
                times[name].append(time.perf_counter()-start)
                peak[name].append(torch.cuda.max_memory_allocated())
                assert result['backend']==name
                values[name]=result
                print(mode,name,times[name][-1],peak[name][-1],flush=True)
            for key in ('test','penalty','fold','chrom','loco_chrom'):
                np.testing.assert_array_equal(values['native'][key],values['torch'][key])
            for key in ('beta','se','neg_log10_p','loco','cv_loss'):
                x,yref=values['native'][key],values['torch'][key]
                if not (np.isfinite(x).all() and np.isfinite(yref).all()):
                    raise ValueError('Nonfinite '+key)
                np.testing.assert_allclose(x,yref,atol=1e-8,rtol=1e-7)
                max_abs[key]=max(max_abs.get(key,0.),float(np.max(np.abs(x-yref))))
        return dict(native_first=native_first,shape=g.shape,mode=mode,traits=traits,block=block,device=torch.cuda.get_device_name(),
                    torch=torch.__version__,seconds=times,peak_allocated_bytes=peak,max_abs=max_abs,
                    speedup=float(np.median(times['torch'])/np.median(times['native'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--modes',nargs='+',choices=['qt','score','firth','spa'],default=['qt','score'])
    p.add_argument('--block',type=int,default=625)
    p.add_argument('--native-first',action='store_true')
    p.add_argument('--runs',type=int,default=1)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.runs<1 or a.out.exists():
        p.error('Require a positive run count and a new output path')
    records=[]
    for mode in a.modes:
        records.append(benchmark(a.root,mode,a.block,a.runs,a.native_first))
        a.out.write_text(json.dumps(records,indent=2))
