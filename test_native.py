import importlib.util
import unittest
import numpy as np
import torch
from rt_native import load
from rt_engine import analyze
from regenie_tensor import demo


class Selection(unittest.TestCase):
    def test_cpu(self):
        self.assertIsNone(load("auto","cpu"))
        self.assertIsNone(load("torch","cuda"))
        with self.assertRaises(RuntimeError):
            load("native","cpu")
        with self.assertRaises(ValueError):
            load("unknown","cpu")


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('_regenie_cuda'),
                     'requires compiled CUDA wheel and visible GPU')
class Native(unittest.TestCase):
    def setUp(self):
        self.ext=load("native","cuda")

    def test_bed_padding_flip_and_missing(self):
        rng=np.random.default_rng(776)
        for n in (1,3,4,5,255,256,257,32769):
            packed=rng.integers(0,256,(13,(n+3)//4),dtype=np.uint8)
            packed[0,:]=85
            code=((packed[:,:,None]>>np.arange(0,8,2))&3).reshape(13,-1)[:,:n]
            for flip in (False,True):
                ref=np.array([2.,np.nan,1.,0.])[code]
                if flip:
                    ref=2-ref
                mean=np.nansum(ref,1)/np.maximum(1,(~np.isnan(ref)).sum(1))
                expected=np.where(np.isnan(ref),mean[:,None],ref)
                actual=self.ext.decode_bed(torch.tensor(packed,device='cuda'),n,flip)
                np.testing.assert_allclose(actual.cpu().numpy(),expected.T,atol=1e-14)

    def test_guardrails(self):
        x=torch.ones((4,2),device="cuda",dtype=torch.uint8)
        for bad,n in [(x.cpu(),8),(x.float(),8),(x,9),(x,0),(x.T,16)]:
            with self.assertRaises(RuntimeError):
                self.ext.decode_bed(bad,n,False)
        with self.assertRaises(RuntimeError):
            self.ext.binary_block(x.double(),x[:,0].double(),x[:2,0].double(),
                                  x.double(),x[:2].double())

    def test_current_stream(self):
        s=torch.cuda.Stream()
        with torch.cuda.stream(s):
            packed=torch.full((33,257),0,dtype=torch.uint8,device='cuda')
            a=self.ext.decode_bed(packed,1027,False)
            total=a.sum()
        s.synchronize()
        self.assertEqual(total.item(),2*33*1027)

    def test_models(self):
        g,c,y,cov=demo(513,53)
        g[::11,3]=np.nan
        g[:,4]=1
        y=np.column_stack([y,y[::-1]])
        for mode in ['qt','score','spa','firth']:
            binary=mode!='qt'
            traits=(y>[.1,1.4]).astype(float) if binary else y
            kwargs=dict(binary=binary,correction=mode if mode in ('spa','firth') else 'score',
                        threshold=.1,device='cuda',block=9,folds=4,testing=(g[:,::2],c[::2]))
            ref=analyze(g,c,traits,cov,backend="torch",**kwargs)
            val=analyze(g,c,traits,cov,backend="native",**kwargs)
            self.assertEqual(val["backend"],"native")
            for k in ['fold','test','penalty']:
                np.testing.assert_array_equal(ref[k],val[k])
            for k in ['cv_loss','loco','beta','se','neg_log10_p']:
                np.testing.assert_allclose(ref[k],val[k],atol=1e-8,rtol=1e-7)
            if mode in ('spa','firth'):
                self.assertTrue((val['test']==mode).any())


if __name__=='__main__':
    unittest.main()
