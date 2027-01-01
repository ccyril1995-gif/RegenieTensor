"""Bounded BGEN prefetch and deterministic multi-GPU trait partitioning."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import numpy as np
import torch
from genotypes import Bgen


def stream(g,specs,like,load,workers):
    if not isinstance(g,Bgen) or workers==0:
        for label,idx in specs:
            yield label,idx,load(g,idx,like)
        return

    def decode(idx,pool):
        host=torch.empty((len(idx),g.shape[0]),dtype=like.dtype,pin_memory=like.is_cuda)
        out=host.numpy()
        def fill(part):
            start,stop=part
            g.decode(idx[start:stop],out=out[start:stop])
        chunk=max(1,(len(idx)+workers-1)//workers)
        pieces=[(j,min(j+chunk,len(idx))) for j in range(0,len(idx),chunk)]
        list(pool.map(fill,pieces))
        return host

    # One pending host block per reader. The allocator tracks pinned DMA lifetime.
    with ThreadPoolExecutor(workers) as pool, ThreadPoolExecutor(1) as ahead:
        pending=ahead.submit(decode,specs[0][1],pool)
        for i,(label,idx) in enumerate(specs):
            host=pending.result()
            if i+1<len(specs):
                pending=ahead.submit(decode,specs[i+1][1],pool)
            x=host.to(like.device,non_blocking=True).T
            if g.flip:
                x=2-x
            yield label,idx,torch.where(x.isnan(),x.nanmean(0).nan_to_num(),x)


def partition(names,devices):
    """Split ordered trait names into contiguous groups, one per distinct CUDA device."""
    if not devices or len(devices)>len(names) or len(set(devices))!=len(devices):
        raise ValueError('Supply distinct devices and at least one phenotype per device')
    if len(set(names))!=len(names):
        raise ValueError('Duplicate phenotype names')
    return [(dev,list(chunk)) for dev,chunk in zip(devices,np.array_split(names,len(devices)))]


def merge(results):
    axes={'traits','beta','se','neg_log10_p','p','test','loco','penalty','cv_loss','cv_mse'}
    merged={}
    for key in results[0]:
        values=[r[key] for r in results]
        if key in axes:
            merged[key]=np.concatenate(values,axis=0)
        else:
            if any(not np.array_equal(v,values[0]) for v in values[1:]):
                raise ValueError('Device results disagree on '+key)
            merged[key]=values[0]
    return merged


def distributed(args,runner):
    devices=[int(x) for x in args.gpus.split(',')]
    if any(d<0 or d>=torch.cuda.device_count() for d in devices):
        raise ValueError('Unknown visible CUDA device')
    jobs=partition(args.phenoColList.split(','),devices)
    def work(job):
        d,names=job
        a=copy(args)
        a.phenoColList=','.join(names)
        a.device=f'cuda:{d}'
        a.gpus=None
        with torch.cuda.device(d):
            return runner(a)
    with ThreadPoolExecutor(len(jobs)) as pool:
        return merge(list(pool.map(work,jobs)))

