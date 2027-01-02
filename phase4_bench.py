"""Linux reproducible 100k x 100k benchmark. Run from an installed environment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

N=M=100000
B=625


def generate():
    """Write a seeded four-chromosome BED cohort with two continuous and two binary traits."""
    rng=np.random.default_rng(202701)
    cov=rng.normal(size=(N,2))
    effects=np.zeros((N,4))
    with open('sim.bed','xb') as bed,open('sim.bim','x') as bim:
        bed.write(bytes([108,27,1]))
        for j in range(M):
            # Two independent alleles sampled at multiples of 1/256.
            freq=2 if j%101==0 else rng.integers(15,122)
            a=rng.integers(0,256,(2,N),dtype=np.uint8)
            x=(a[0]<freq).astype(np.uint8)+(a[1]<freq)
            if j%503==7:
                effects+=np.outer(x-2.*freq/256,rng.normal(0,.055,4))
            if j in (0,17,123,235):
                effects+=np.outer(x-2.*freq/256,[.14,-.1,.35,-.44])
            v=3-x-(x==2)
            bed.write((v[::4]|(v[1::4]<<2)|(v[2::4]<<4)|(v[3::4]<<6)).tobytes())
            bim.write(f'{1+j//25000} rs{j+1} 0 {j+101} A G\n')
    qt=effects[:,:2]+rng.normal(size=(N,2))+.4*cov
    bt=rng.binomial(1,1/(1+np.exp(-(effects[:,2:]+.32*cov-[1.6,3.6]))))
    print('cases',bt.sum(0),flush=True)
    with open('sim.fam','x') as fam,open('pheno','x') as ph,open('cov','x') as cv:
        ph.write('FID IID Q1 Q2 B1 B2\n')
        cv.write('FID IID X1 X2\n')
        for i in range(N):
            key=f'F{i} I{i}'
            fam.write(f'{key} 0 0 2 -9\n')
            ph.write(f'{key} {qt[i,0]:.13g} {qt[i,1]:.13g} {bt[i,0]} {bt[i,1]}\n')
            cv.write(f'{key} {cov[i,0]:.13g} {cov[i,1]:.13g}\n')


def invoke(cmd,log):
    print('running',cmd,flush=True)
    with open(log,'w') as out:
        start=time.perf_counter()
        subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,check=True)
        elapsed=time.perf_counter()-start
    print(log,elapsed,flush=True)
    return elapsed


def benchmark(a):
    common=['--bed','sim','--covarFile','cov','--phenoFile','pheno']
    for kind in a.kinds:
        qt=kind=='qt'
        flags=common+['--phenoColList','Q1,Q2' if qt else 'B1,B2','--qt' if qt else '--bt']
        modes=['qt'] if qt else ['score','spa','firth']
        if a.reference:
            fit='fit'+kind
            base=[a.reference,*flags,'--bsize',str(B),'--threads','12']
            first=base+['--step','1','--cv','5','--out',fit]
            fit_time=invoke(first,fit+'.txt')
            Path(fit+'time.json').write_text(json.dumps(fit_time))
        for mode in modes:
            opt=[] if mode in ('qt','score') else ['--'+mode,'--pThresh','0.001']
            if a.reference:
                out='ref'+mode
                second=base+['--step','2','--pred',fit+'_pred.list',*opt,'--out',out]
                times=[fit_time,invoke(second,out+'.txt')]
                cmds=[first,second]
            else:
                out='gpu'+mode
                cmd=[sys.executable,'-m','regenie_tensor',*flags,'--device','cuda','--backend','native','--block',str(B),*opt,'--out',out+'.npz']
                times=[invoke(cmd,out+'.txt')]
                cmds=[cmd]
            Path(out+'.json').write_text(json.dumps(dict(times=times,commands=cmds),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--generate',action='store_true')
    p.add_argument('--reference',type=lambda s:str(Path(s).resolve()))
    p.add_argument('--kinds',nargs='+',choices=['qt','bt'],default=['qt','bt'])
    a=p.parse_args()
    if a.generate:
        a.folder.mkdir()
    os.chdir(a.folder)
    if a.generate:
        generate()
    benchmark(a)
