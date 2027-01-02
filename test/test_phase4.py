from pathlib import Path
import tempfile
import unittest
from argparse import Namespace
from unittest.mock import patch
import numpy as np
import torch
from genotypes import source
from rt_parallel import partition, merge, stream, distributed
from rt_engine import _load, analyze
from rt_gpu import firth_batch, spa_batch
from rt_corrections import firth, spa
from test.test_files import make_bgen


class Phase4(unittest.TestCase):
    """Exercise dispatch, streaming and correction batches, including a hardware-gated two-GPU run."""
    def test_partition(self):
        self.assertEqual(partition(list('ABCDE'),[2,1]),[(2,list('ABC')),(1,list('DE'))])
        for devices in [[0,0],[],[0,1,2]]:
            with self.assertRaises(ValueError):
                partition(['a','b'],devices)

    def test_dispatch(self):
        from contextlib import nullcontext
        a=Namespace(gpus='1,0',phenoColList='z,a,c',device='cuda')
        def worker(args):
            names=args.phenoColList.split(',')
            return dict(traits=np.array(names),beta=np.full((len(names),1),int(args.device[-1])),
                        chrom=np.array([1]),method='qt')
        with patch('torch.cuda.device_count',return_value=2),patch('torch.cuda.device',return_value=nullcontext()):
            r=distributed(a,worker)
        self.assertEqual(r['traits'].tolist(),['z','a','c'])
        self.assertEqual(r['beta'].ravel().tolist(),[1,1,0])
        with self.assertRaises(ValueError):
            merge([dict(chrom=[1]),dict(chrom=[2])])

    def test_bgen_prefetch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sim.bgen'
            sample=Path(tmp)/'sim.sample'
            sample.write_text('ID_1 ID_2 missing\n0 0 0\nf a 0\nf b 0\nf c 0\nf d 0\n')
            devices=['cpu','cuda'] if torch.cuda.is_available() else ['cpu']
            for codec in [0,1,2]:
                for bits in [8,16]:
                    make_bgen(path,codec,bits)
                    with source('bgen',path,sample,True) as g:
                        for dev in devices:
                            q=torch.ones(4,1,dtype=torch.float64,device=dev)
                            specs=[('1',np.array([0]*k)) for k in (5,2,1)]
                            for a,b in zip(stream(g,specs,q,_load,0),stream(g,specs,q,_load,3)):
                                torch.testing.assert_close(a[2],b[2])

    def test_correction_batch(self):
        rng=np.random.default_rng(924)
        n=320
        c=np.column_stack((np.ones(n),rng.normal(size=n)))
        y=rng.binomial(1,.1,n).astype(float)
        g=rng.binomial(2,[[.025],[.22],[.49]],(3,n)).astype(float)
        start=np.array([-2.1,.1])
        offset=rng.normal(scale=.05,size=n)
        eta=c@start+offset
        for device in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
            def t(x):
                return torch.as_tensor(x,device=device)
            for sparse in (True,False):
                v=spa_batch(t(c),t(g),t(y),t(eta),sparse)
                np.testing.assert_allclose(v.cpu(),[spa(c,x,y,eta,sparse) for x in g],atol=2e-7)
            b=firth_batch(t(c),t(g),t(y),t(offset),t(start))
            np.testing.assert_allclose(b.cpu(),[firth(c,x,y,offset,start) for x in g],atol=2e-7)

    @unittest.skipUnless(torch.cuda.is_available(),'requires CUDA')
    def test_separated_gpu(self):
        y=torch.arange(30,device='cuda',dtype=torch.float64).ge(20).double()
        b=firth_batch(torch.ones_like(y)[:,None],y[None,:],y,torch.zeros_like(y),y.new_zeros(1))
        self.assertAlmostEqual(float(b[0,0]),np.log(21*41),places=6)

    @unittest.skipUnless(torch.cuda.device_count()>=2,'requires two CUDA devices')
    def test_two_devices(self):
        from regenie_tensor import demo
        g,c,y,cov=demo(512,64)
        traits=np.column_stack([y,y[::-1]])
        def work(a):
            v=analyze(g,c,traits[:,[int(a.phenoColList)]],cov,device=a.device)
            v['traits']=np.array([a.phenoColList])
            return v
        out=distributed(Namespace(gpus='0,1',phenoColList='0,1'),work)
        ref=analyze(g,c,traits,cov,device='cuda:0')
        np.testing.assert_allclose(out['beta'],ref['beta'],atol=1e-9)


if __name__=='__main__':
    unittest.main()
