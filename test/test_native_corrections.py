"""Cross-check native corrections against independent SciPy reference fits."""
import importlib.util
import unittest
from unittest.mock import patch
import numpy as np
import torch
from rt_native import load
from rt_corrections import firth, spa
from rt_engine import analyze


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('_regenie_cuda'),
                     'requires native CUDA build')
class Corrections(unittest.TestCase):
    def setUp(self):
        self.ext=load('native','cuda')
        rng=np.random.default_rng(763)
        n=1025
        self.c=np.column_stack([np.ones(n),rng.normal(size=n)])
        self.y=rng.binomial(1,.14,n).astype(float)
        self.g=rng.binomial(2,[[.02],[.43]],(2,n)).astype(float)
        self.start=np.array([-1.8,.06])
        self.off=rng.normal(0,.1,n)
        self.eta=self.c@self.start+self.off

    def gpu(self,*args):
        return [torch.as_tensor(a,device='cuda',dtype=torch.float64) for a in args]

    def test_firth_separation(self):
        markers=np.vstack([self.g,self.y])
        expected=[firth(self.c,g,self.y,self.off,self.start) for g in markers]
        actual=self.ext.firth_batch(*self.gpu(self.c,markers,self.y,self.off,self.start))
        np.testing.assert_allclose(actual.cpu(),expected,atol=1e-8,rtol=1e-7)

    def test_spa_dense_sparse_and_extreme(self):
        markers=np.vstack([self.g,self.y])
        for sparse in (True,False):
            expected=[spa(self.c,g,self.y,self.eta,sparse) for g in markers]
            self.assertGreater(expected[-1][-1],50)
            stream=torch.cuda.Stream()
            with torch.cuda.stream(stream):
                actual=self.ext.spa_batch(*self.gpu(self.c,markers,self.y,self.eta),sparse)
                np.testing.assert_allclose(actual.cpu(),expected,atol=1e-8,rtol=1e-7)

    def test_invalid_batches(self):
        c,g,y,e,start=self.gpu(self.c,self.g,self.y,self.eta,self.start)
        with self.assertRaises(RuntimeError):
            self.ext.firth_batch(c,g,y,e,start[:-1])
        with self.assertRaises(RuntimeError):
            self.ext.spa_batch(c,g,y[:-1],e,True)
        with self.assertRaises(RuntimeError):
            self.ext.spa_batch(c,g.float(),y,e,True)
        g[0].zero_()
        for values in (self.ext.firth_batch(c,g,y,e,start),self.ext.spa_batch(c,g,y,e,True)):
            self.assertTrue(torch.isnan(values[0]).any())
            self.assertTrue(torch.isfinite(values[1]).all())

    def test_no_python_correction_fallback(self):
        rng=np.random.default_rng(85)
        g=rng.binomial(2,.35,(len(self.y),24)).astype(float)
        with patch('rt_engine.firth_batch',side_effect=AssertionError), patch(
                'rt_engine.spa_batch',side_effect=AssertionError):
            for mode in ('firth','spa'):
                r=analyze(g,np.repeat([1,2,3],8),self.y,device='cuda',backend='native',
                          binary=True,block=8,correction=mode,threshold=1.)
                self.assertTrue((r['test']==mode).all())
