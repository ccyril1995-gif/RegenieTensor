"""Generate deterministic paired synthetic inputs. Run in a fresh directory."""
import argparse
from pathlib import Path
import subprocess
import numpy as np


def make(folder, n, m, plink):
    """Create paired BED, BGEN and PGEN inputs with shuffled covariate rows for alignment tests."""
    folder = Path(folder).resolve()
    folder.mkdir()
    rng = np.random.default_rng(123)
    cov = rng.normal(size=(n, 2))
    y = cov[:, 0] - .3*cov[:, 1] + rng.normal(size=n)
    with (folder/'sim.bed').open('wb') as f, (folder/'sim.bim').open('w') as bim:
        f.write(b'\x6c\x1b\x01')
        for j in range(m):
            chrom = j*4//m+1
            x = rng.binomial(2, rng.uniform(.08, .48), n)
            if j % 17 == 7:
                y += rng.normal(scale=.12)*x
            if j == 8:
                y += .35*x
            codes = np.array([3, 2, 0], np.uint8)[x]
            codes = np.pad(codes, (0, -n % 4)).reshape(-1, 4)
            f.write((codes << np.array([0, 2, 4, 6], np.uint8)).sum(1, dtype=np.uint8).tobytes())
            bim.write(f'{chrom}\trs{j+1}\t0\t{1000+j}\tA\tG\n')
    with (folder/'sim.fam').open('w') as fam, (folder/'pheno.txt').open('w') as ph, (folder/'cov.txt').open('w') as cv:
        ph.write('FID IID Y\n')
        cv.write('FID IID C1 C2\n')
        for i in range(n):
            fam.write(f'F{i} I{i} 0 0 2 -9\n')
            ph.write(f'F{i} I{i} {y[i]:.14g}\n')
        for i in reversed(range(n)):
            cv.write(f'F{i} I{i} {cov[i,0]:.14g} {cov[i,1]:.14g}\n')
    for flags in [['--export','bgen-1.2','bits=8'], ['--make-pgen']]:
        subprocess.run([plink,'--bfile','sim',*flags,'--out','paired'],cwd=folder,check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder')
    p.add_argument('plink')
    p.add_argument('n', type=int)
    p.add_argument('m', type=int)
    a = p.parse_args()
    make(a.folder, a.n, a.m, str(Path(a.plink).resolve()))
