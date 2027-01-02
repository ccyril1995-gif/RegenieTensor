import unittest
import numpy as np
import torch
from scipy.special import expit
from rt_engine import analyze
from rt_corrections import firth, spa
from regenie_tensor import demo,run


class Phase3(unittest.TestCase):
    """Test separate versus joint fits, separation, score thresholds and allele flips."""
    def setUp(self):
        self.g,self.chrom,y,self.c=demo(301,32)
        self.y=np.column_stack((y,y[::-1]))
        self.bin=(self.y>[.7,1.4]).astype(float)
        self.g[0,3]=np.nan

    def test_joint_qt(self):
        joint=analyze(self.g,self.chrom,self.y,self.c,block=7)
        for i in range(2):
            old=run(self.g,self.chrom,self.y[:,i],self.c,compatible=True,block=7)
            for key in ('beta','se','neg_log10_p','loco','penalty'):
                np.testing.assert_allclose(joint[key][i],old[key],atol=1e-10)

    def test_joint_bt(self):
        joint=analyze(self.g,self.chrom,self.bin,self.c,binary=True,block=7)
        for i in range(2):
            single=analyze(self.g,self.chrom,self.bin[:,i],self.c,binary=True,block=7)
            for key in ('beta','se','neg_log10_p','loco','penalty'):
                np.testing.assert_allclose(joint[key][i],single[key][0],atol=1e-9)

    def test_firth_separation(self):
        # Saturated 2x2 table has a closed-form bias-reduced log odds ratio.
        y=np.r_[np.zeros(20),np.ones(10)]
        b,se,lp=firth(np.ones((30,1)),y,y,np.zeros(30),np.zeros(1))
        self.assertAlmostEqual(b,np.log(21*41),places=6)
        self.assertTrue(se>0 and lp>5)

    def test_spa_flip(self):
        x=self.g[:,7].astype(float)
        c=np.column_stack((np.ones(len(x)),self.c))
        y=self.bin[:,0]
        eta=c@np.array([-.4,.1,.2])
        b,se,p=spa(c,x,y,eta,False)
        br,sr,pr=spa(c,2-x,y,eta,False)
        np.testing.assert_allclose([b,se,p],[-br,sr,pr],atol=1e-8)

    def test_sparse_spa(self):
        n=200
        g=np.zeros(n)
        g[:30]=1
        y=np.zeros(n)
        y[:10]=1
        y[40:50]=1
        c=np.ones((n,1))
        eta=np.full(n,np.log(1/9))
        fast=spa(c,g,y,eta)
        full=spa(c,g,y,eta,False)
        self.assertTrue(np.isfinite(fast).all() and fast[2]>1)
        self.assertNotAlmostEqual(fast[2],full[2],places=6)

    def test_invalid(self):
        for y in (self.y,self.bin*0,self.bin+1):
            with self.assertRaises(ValueError):
                analyze(self.g,self.chrom,y,self.c,binary=True)
        with self.assertRaises(ValueError):
            analyze(self.g,self.chrom,self.y,self.c,correction='spa')

    def test_threshold(self):
        for mode in ('spa','firth'):
            r=analyze(self.g,self.chrom,self.bin,self.c,binary=True,correction=mode,threshold=.1)
            original=analyze(self.g,self.chrom,self.bin,self.c,binary=True)
            np.testing.assert_equal(r['test']==mode,original['p']<.1)
            self.assertTrue(np.isfinite(r['p']).all())

    @unittest.skipUnless(torch.cuda.is_available(),'requires CUDA')
    def test_cuda_binary(self):
        for mode in ['spa','firth']:
            opts=dict(binary=True,correction=mode,threshold=.1)
            a=analyze(self.g,self.chrom,self.bin,self.c,**opts)
            b=analyze(self.g,self.chrom,self.bin,self.c,device='cuda',**opts)
            np.testing.assert_equal(a['test'],b['test'])
            for k in ('beta','se','neg_log10_p','loco'):
                np.testing.assert_allclose(a[k],b[k],atol=1e-8)


if __name__=='__main__':
    unittest.main()

