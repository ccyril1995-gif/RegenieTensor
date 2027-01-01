import struct
import tempfile
import unittest
import zlib
from pathlib import Path
import numpy as np
import zstandard
from genotypes import source, aligned
from regenie_tensor import run, demo


def make_bgen(path, codec, bits, phased=0):
    flags = 8 + codec
    with path.open('wb') as f:
        f.write(struct.pack('<IIII4sI',20,20,1,4,b'bgen',flags))
        f.write(b'\x00\x00\x03\x00rs1\x01\x001')
        f.write(struct.pack('<IH',11,2)+b'\x01\0\0\0A\x01\0\0\0G')
        d = struct.pack('<IHBBBBBBBB',4,2,2,2,2,2,2,130,phased,bits)
        scale = ((1<<bits)-1)//255
        d += (np.array([255,0,0,0,64,32,0,0])*scale).astype('u1' if bits==8 else '<u2').tobytes()
        if codec:
            payload = zlib.compress(d) if codec==1 else zstandard.ZstdCompressor().compress(d)
            d = struct.pack('<I',len(d))+payload
        f.write(struct.pack('<I',len(d))+d)


class FileTests(unittest.TestCase):
    """Exercise allele order, missing calls, compression, input errors and sample matching."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sample = self.root/'x.sample'
        self.sample.write_text('ID_1 ID_2 missing\n0 0 0\nf a 0\nf b 0\nf c 0\nf d 0\n')

    def test_probability(self):
        for codec in range(3):
            for bits in [8,16]:
                path = self.root/'x.bgen'
                make_bgen(path,codec,bits)
                for flip in [False,True]:
                    with source('bgen',path,self.sample,flip) as g:
                        x = np.array([2,0,160/255,np.nan])
                        np.testing.assert_allclose(g[:,[0]][:,0],2-x if flip else x)
                        self.assertEqual(g.a1[0], 'G' if flip else 'A')

    def test_bad_inputs(self):
        path = self.root/'x.bgen'
        make_bgen(path,1,8,1)
        with self.assertRaises(ValueError), source('bgen',path,self.sample) as g:
            g[:,[0]]
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError), source('bgen',path,self.sample):
            pass

    def test_bed(self):
        p = self.root/'x'
        p.with_suffix('.fam').write_text(''.join(f'f {i} 0 0 1 -9\n' for i in range(5)))
        p.with_suffix('.bim').write_text('1 rs1 0 17 A G\n')
        p.with_suffix('.bed').write_bytes(bytes([108,27,1,228,0]))
        with source('bed',p) as g:
            np.testing.assert_allclose(g[:,[0]][:,0],[2,np.nan,1,0,2])

    def test_alignment(self):
        path = self.root/'data'
        path.write_text('FID IID y\nf b 3\nf a 2\n')
        np.testing.assert_equal(aligned(path,[('f','a'),('f','b')]),[[2],[3]])
        with self.assertRaises(ValueError):
            aligned(path,[('f','c')])
        path.write_text('FID IID y\nf b 3\nf b 2\n')
        with self.assertRaises(ValueError):
            aligned(path,[('f','b')])

    def test_step2_subset(self):
        g,c,y,cov = demo(111,33)
        r = run(g,c,y,cov,compatible=True)
        alt = run(g,c,y,cov,compatible=True,testing=(2-g[:,::3],c[::3]))
        np.testing.assert_allclose(r['beta'][::3],-alt['beta'],atol=1e-12)
        np.testing.assert_allclose(r['se'][::3],alt['se'],atol=1e-12)
        np.testing.assert_equal(np.bincount(r['fold']),[22,22,22,22,23])


if __name__ == '__main__':
    unittest.main()

