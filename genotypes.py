"""Block readers for biallelic autosomal genotype files."""
from pathlib import Path
from contextlib import contextmanager
import shutil
import struct
import subprocess
import tempfile
import zlib
import mmap
import threading
import numpy as np
import zstandard


def rows(path):
    with open(path, encoding='utf-8-sig') as handle:
        for line in handle:
            if line.strip():
                yield line.split()


def unique(keys, label):
    if not keys or len(set(keys)) != len(keys):
        raise ValueError(f'Empty or duplicate {label}')


class Matrix:
    def setup(self, ids, variants, flip):
        unique(ids, 'sample IDs')
        unique([r[2] for r in variants], 'variant IDs')
        if any(a in ('0','.') or b in ('0','.') or ',' in a+b for _,_,_,a,b in variants):
            raise ValueError('Require two known alleles per variant')
        self.ids, self.flip = ids, flip
        self.shape = len(ids), len(variants)
        self.chrom, self.pos, self.name, self.a1, self.a0 = map(np.array, zip(*variants))
        if np.any(self.a1 == self.a0) or np.isin(self.name, ['', '.']).any():
            raise ValueError('Require distinct alleles and named variants')
        if not np.isin(self.chrom, [str(i) for i in range(1,23)]).all():
            raise ValueError('Only autosomes 1..22 are supported')
        if flip:
            self.a1, self.a0 = self.a0, self.a1

    def __getitem__(self, key):
        x = self.decode(key[1])
        return (2-x if self.flip else x)[key[0]]

    def metadata(self):
        return dict(fid=np.array([s[0] for s in self.ids]), iid=np.array([s[1] for s in self.ids]),
                    variant=self.name, position=self.pos, allele1=self.a1, allele0=self.a0)

    def close(self):
        pass


BED_LUT = np.array([2,np.nan,1,0],np.float64)[
    (np.arange(256)[:,None] >> np.arange(0,8,2)) & 3]


class Bed(Matrix):
    def __init__(self, prefix, flip=False):
        prefix = str(prefix)
        ids = [(r[0],r[1]) for r in rows(prefix+'.fam')]
        variants = [(c,int(pos),rs,a,b) for c,rs,_,pos,a,b in rows(prefix+'.bim')]
        self.setup(ids, variants, flip)
        n,m = self.shape
        path = Path(prefix+'.bed')
        with path.open('rb') as f:
            if f.read(3) != b'\x6c\x1b\x01' or path.stat().st_size != 3+m*((n+3)//4):
                raise ValueError('Invalid SNP-major BED or mismatched FAM/BIM dimensions')
        self.data = np.memmap(path, dtype='u1', mode='r', offset=3, shape=(m,(n+3)//4))

    def decode(self, idx):
        return BED_LUT[self.data[idx]].reshape(len(idx),-1)[:,:self.shape[0]].T

    def close(self):
        self.data._mmap.close()


def exact(f, size):
    data = f.read(size)
    if len(data) != size:
        raise ValueError('Truncated BGEN')
    return data


def number(f, size=4):
    return int.from_bytes(exact(f,size),'little')


def string(f, size=2):
    return exact(f,number(f,size)).decode()


class Bgen(Matrix):
    def __init__(self, path, sample=None, flip=False):
        self.f = open(path, 'rb')
        try:
            self.scan(sample, flip)
        except Exception:
            self.close()
            raise

    def scan(self, sample, flip):
        f = self.f
        end = f.seek(0,2)
        f.seek(0)
        offset, header, m, n, magic = struct.unpack('<IIII4s',exact(f,20))
        if magic not in (b'bgen',bytes(4)) or header < 20 or offset < header or offset+4 > end:
            raise ValueError('Invalid BGEN header')
        f.seek(header)
        flags = number(f)
        self.codec = flags & 3
        if (flags>>2)&15 != 2 or self.codec == 3:
            raise ValueError('Require layout 2 BGEN with raw, zlib or Zstandard blocks')
        embedded = []
        if flags >> 31:
            size = number(f)
            if number(f) != n or size+header > offset:
                raise ValueError('Invalid BGEN sample count or block length')
            embedded = [string(f) for _ in range(n)]
        if sample:
            it = rows(sample)
            head = next(it)
            if head[0] != 'ID_1' or len(head)<2:
                raise ValueError('Expected an Oxford sample header')
            next(it)
            ids = [(r[0],r[1] if head[1]=='ID_2' else r[0]) for r in it]
            if embedded and embedded not in ([i for _,i in ids],[a+'_'+b for a,b in ids]):
                raise ValueError('Embedded IDs disagree with the Oxford sample order')
        else:
            ids = [(i,i) for i in embedded]
        if len(ids) != n:
            raise ValueError('Provide a matching Oxford --sample file or embedded IDs')
        f.seek(offset+4)
        self.offsets = []
        variants = []
        for _ in range(m):
            snp, rs, c, pos = string(f), string(f), string(f), number(f)
            if number(f,2) != 2:
                raise ValueError('Only biallelic BGEN variants supported')
            variants.append((c,int(pos),rs or snp,string(f,4),string(f,4)))
            length = number(f)
            start = f.tell()
            if start+length > end or length > 20*n+4096:
                raise ValueError('Invalid genotype block length')
            self.offsets.append((start,length))
            f.seek(length,1)
        self.setup(ids, variants, flip)
        self.mapped=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        self.local=threading.local()

    def decode(self, idx, out=None):
        n = self.shape[0]
        if out is None:
            out = np.empty((len(idx),n))
        if self.codec==2 and not hasattr(self.local,'zstd'):
            self.local.zstd=zstandard.ZstdDecompressor()
        for row,j in zip(out, idx):
            start,length = self.offsets[j]
            d = self.mapped[start:start+length]
            if self.codec:
                size = int.from_bytes(d[:4],'little')
                if not 10+n <= size <= 10+5*n:
                    raise ValueError('Unsupported BGEN probability size')
                if self.codec == 1:
                    obj = zlib.decompressobj()
                    d = obj.decompress(d[4:],size+1)
                    if not obj.eof:
                        raise ValueError('Invalid zlib stream')
                else:
                    frame = zstandard.frame_content_size(d[4:])
                    if frame not in (-1, size):
                        raise ValueError('Zstandard content size mismatch')
                    d = self.local.zstd.decompress(d[4:],max_output_size=size)
                if len(d) != size:
                    raise ValueError('Invalid BGEN decompression length')
            if struct.unpack_from('<IHBB',d) != (n,2,2,2):
                raise ValueError('Require diploid biallelic BGEN')
            ploidy = np.frombuffer(d,'u1',n,8)
            phased,bits = d[n+8:n+10]
            if phased or bits not in (8,16) or (ploidy & 63 != 2).any():
                raise ValueError('Require unphased diploid 8/16-bit BGEN')
            prob = np.frombuffer(d,'u1' if bits==8 else '<u2',offset=n+10).reshape(n,2)
            denom = (1<<bits)-1
            if (prob[:,0].astype(np.uint32)+prob[:,1] > denom).any():
                raise ValueError('Invalid genotype probabilities')
            row[:] = (2.*prob[:,0]+prob[:,1])/denom
            row[ploidy>=128] = np.nan
        return out.T

    def close(self):
        if hasattr(self,'mapped'):
            self.mapped.close()
        self.f.close()


@contextmanager
def source(kind, path, sample=None, flip=False, plink=None):
    with tempfile.TemporaryDirectory() as tmp:
        if kind == 'pgen':
            exe = plink or shutil.which('plink2')
            if not exe:
                raise ValueError('Use --plink2 PATH for PGEN conversion')
            prefix = str(Path(tmp)/'input')
            subprocess.run([str(exe),'--pfile',str(path),'--export','bgen-1.2','bits=16',
                            '--out',prefix],check=True, stdout=subprocess.DEVNULL)
            path, sample = prefix+'.bgen', prefix+'.sample'
        reader = Bed(path,flip) if kind=='bed' else Bgen(path,sample,flip)
        try:
            yield reader
        finally:
            reader.close()


def aligned(path, ids, columns=None):
    it = rows(path)
    header = next(it)
    if header[:2] not in (['FID','IID'],['#FID','IID']) or len(header)<3:
        raise ValueError('Expected FID IID followed by numeric columns')
    unique(header, 'header names')
    cols = [header.index(c) for c in (columns or header[2:])]
    lookup = {}
    for row in it:
        key = tuple(row[:2])
        if len(row)!=len(header) or key in lookup:
            raise ValueError(f'Duplicate or malformed row in {path}')
        lookup[key] = row
    if any(k not in lookup for k in ids):
        raise ValueError(f'Missing sample in {path}')
    return np.array([[float(lookup[k][i]) for i in cols] for k in ids])

