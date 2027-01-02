"""Stacked ridge regression for quantitative and binary traits."""
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.special import stdtr, betaln, hyp2f1, log_ndtr
from genotypes import aligned, source

H2 = (.01, .25, .5, .75, .99)

GRID = (0.01, 0.1, 1., 10., 100.)


def ridge(x, y, grid=GRID):
    """Solve penalties in a batch. Return features x penalties."""
    return solve_grid(x.T @ x, x.T @ y, len(x), grid)


def solve_grid(gram, rhs, n, grid=GRID):
    penalties = gram.new_tensor(grid) * n
    eye = torch.eye(len(gram), dtype=gram.dtype, device=gram.device)
    systems = gram[None] + penalties[:, None, None] * eye
    return torch.linalg.solve(systems, rhs[:, None].expand(len(grid), -1, 1)).squeeze(-1).T


def predict_folds(x, y, splits, features=None):
    gram, rhs = x.T @ x, x.T @ y
    for test in splits:
        xt = x.index_select(0, test)
        grid = GRID if features is None else tuple(features*(1-h)/h for h in H2)
        coefs = solve_grid(gram - xt.T @ xt, rhs - xt.T @ y[test],
                           len(y)-len(test) if features is None else 1, grid)
        yield test, xt @ coefs, coefs


def residual(x, q):
    return x - q @ (q.T @ x)


def blocks(chrom, size):
    for c in np.unique(chrom):
        idx = np.flatnonzero(chrom == c)
        for j in range(0, len(idx), size):
            yield c, idx[j:j+size]


def design(g, idx, q):
    x = torch.tensor(g[:, idx], dtype=q.dtype, device=q.device)
    if ((x < 0) | (x > 2)).any():
        raise ValueError("Expected 0..2 dosages or NaN")
    x = torch.where(x.isnan(), x.nanmean(0), x)
    return residual(x.nan_to_num(), q)


@torch.no_grad()
def run(g, chrom, y, cov=None, *, device="cpu", block=256, folds=5, seed=42, compatible=False, testing=None):
    """Return LOCO offsets, selected penalty ratio and variant-wise estimates."""
    n, m = g.shape
    chrom = np.asarray(chrom)
    if chrom.shape != (m,) or chrom.dtype.kind not in "iuU" or len(np.unique(chrom)) < 2:
        raise ValueError("Need a chromosome label per column and at least two chromosomes")
    if block < 1 or not 2 <= folds <= n // 2:
        raise ValueError("Invalid block size or fold count")
    c = np.ones((n, 1)) if cov is None else np.column_stack((np.ones(n), cov))
    df = n - c.shape[1] - 1
    if df < 1 or not np.isfinite(c).all() or np.linalg.matrix_rank(c) != c.shape[1]:
        raise ValueError("Need finite, independent covariates without an intercept and positive residual df")
    if np.shape(y) != (n,) or not np.isfinite(y).all():
        raise ValueError("Need one complete phenotype vector")
    def tensor(a):
        return torch.tensor(a, device=device, dtype=torch.float64)
    q = torch.linalg.qr(tensor(c), mode="reduced").Q
    y = residual(tensor(y), q)
    if y.norm() < 1e-10:
        raise ValueError("No residual phenotype variation")
    fold = torch.tensor(np.random.default_rng(seed).permutation(n) % folds, device=device)
    if compatible:
        fold = (torch.arange(n, device=device)//(n//folds)).clamp_max(folds-1)
        yscale = y.norm() / np.sqrt(df+1)
        y /= yscale
    splits = [torch.where(fold == k)[0] for k in range(folds)]
    specs = list(blocks(chrom, block))
    width = len(GRID)
    w = y.new_empty((n, len(specs)*width))
    for j, (_, idx) in enumerate(specs):
        x = design(g, idx, q)
        scale = x.norm(dim=0)/np.sqrt(df+1) if compatible else x.square().mean(0).sqrt()
        x[:, scale < 1e-10] = 0
        x /= scale.clamp_min(1e-10)
        for test, predictions, _ in predict_folds(x, y, splits, m if compatible else None):
            w[test, j*width:(j+1)*width] = predictions
    w -= w.mean(0)
    w /= (w.norm(dim=0)/np.sqrt(n-1 if compatible else n)).clamp_min(1e-10)
    loss = y.new_zeros(width)
    fold_weights = []
    for test, predictions, coefs in predict_folds(w, y, splits, w.shape[1] if compatible else None):
        fold_weights.append(coefs)
        loss += (predictions - y[test, None]).square().sum(0)
    best = int(loss.argmin())
    if not compatible:
        weights = ridge(w, y, (GRID[best],))[:, 0]
    labels = np.repeat([c for c, _ in specs], width)
    loco = {}
    for c in np.unique(chrom):
        keep = torch.tensor(labels != c, device=device)
        if compatible:
            pred = torch.empty_like(y)
            for test, coefs in zip(splits, fold_weights):
                pred[test] = w.index_select(0,test)[:,keep] @ coefs[keep,best]
            loco[c] = pred
        else:
            loco[c] = residual(w[:, keep] @ weights[keep], q)
    training_chrom = np.unique(chrom)
    if testing is not None:
        g, chrom = testing
        m = g.shape[1]
        if not set(chrom).issubset(loco):
            raise ValueError("Step 2 includes chromosomes absent from Step 1")
        specs = list(blocks(chrom, block))
    stats = y.new_empty((m, 2))
    for c, idx in specs:
        x = design(g, idx, q)
        r = y - loco[c]
        ss = x.square().sum(0)
        b = (x.T @ r) / ss.masked_fill(ss < 1e-18*n, torch.nan)
        se = ((r[:, None] - x*b).square().sum(0) / (df*ss)).sqrt()
        if compatible:
            se = r.norm() / ((df+1)*ss).sqrt()
            se = se.masked_fill(b.isnan(), torch.nan)
            b, se = b*yscale, se*yscale
        stats[idx] = torch.stack((b, se), 1)
    b, se = stats.cpu().numpy().T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.abs(b/se)
        p = 2*stdtr(df, -t)
        logp = -np.log10(p)
        # Evaluate the incomplete beta in log space for extreme t tails.
        tiny = p < 1e-290
        z = df/(df+t[tiny]**2)
        a = df/2
        logp[tiny] = -(a*np.log(z) - np.log(a) - betaln(a, .5)
                       + np.log(hyp2f1(a, .5, a+1, z)))/np.log(10)
        if compatible:
            logp = -(np.log(2.) + log_ndtr(-t))/np.log(10.)
            p = 10.**(-logp)
    return dict(method='regenie-qt' if compatible else 'prototype', chrom=chrom, beta=b, se=se, p=p, neg_log10_p=logp,
                loco_chrom=training_chrom, loco=torch.stack(list(loco.values())).cpu().numpy(),
                penalty=(H2 if compatible else GRID)[best], cv_mse=loss.cpu().numpy()/n, fold=fold.cpu().numpy())


def demo(n=1024, m=256):
    rng = np.random.default_rng(11)
    g = rng.binomial(2, rng.uniform(.1, .5, m), (n, m)).astype("float32")
    cov = rng.normal(size=(n, 2))
    y = .55*g[:, 7] + .25*g[:, -1] + cov[:, 0] + rng.normal(size=n)
    return g, np.arange(m) % 4 + 1, y, cov


def file_run(a):
    """Align named traits, run both stages and attach test-marker and sample metadata."""
    from contextlib import ExitStack
    kind = next(k for k in ("bed","bgen","pgen") if getattr(a,k))
    with ExitStack() as stack:
        g = stack.enter_context(source(kind, getattr(a,kind), a.sample, a.ref_first, a.plink2))
        names=(a.phenoColList or a.phenoCol).split(',')
        if len(set(names))!=len(names) or any(not name or name in ('FID','IID') for name in names):
            raise ValueError("Expected unique phenotype names")
        y = aligned(a.phenoFile, g.ids, names)
        cov = aligned(a.covarFile, g.ids) if a.covarFile else None
        test = g
        if a.test_bgen:
            test = stack.enter_context(source("bgen", a.test_bgen, a.test_sample, a.test_ref_first))
            if test.ids != g.ids:
                raise ValueError("Step 2 sample IDs and order must match Step 1")
        testing=(test,test.chrom) if test is not g else None
        if a.method=="prototype":
            if len(names)>1 or a.bt:
                raise ValueError("Legacy mode supports one quantitative trait")
            result=run(g,g.chrom,y[:,0],cov,device=a.device,block=a.block,folds=a.folds,testing=testing)
        else:
            from rt_engine import analyze
            result=analyze(g,g.chrom,y,cov,backend=a.backend,binary=a.bt,correction=a.correction,
                               threshold=a.pThresh,io_workers=a.io_workers,correction_batch=a.correction_batch,sparse_spa=not a.spa_full,device=a.device,block=a.block,folds=a.folds,testing=testing)
            if not a.bt:
                result["cv_mse"]=result["cv_loss"]
            if len(names)==1 and not a.phenoColList:
                for key in ("beta","se","neg_log10_p","p","test","loco","penalty","cv_loss","cv_mse"):
                    if key in result:
                        result[key]=result[key][0]
            failed=int((result["test"]=="failed").sum())
            if failed:
                print(f"WARNING: {failed} corrections failed and are marked NaN")
        result["traits"]=np.array(names)
        result.update(test.metadata())
        return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", action="store_true")
    src.add_argument("--data", type=Path, help="Folder containing g.npy, chrom.npy, y.npy and optional cov.npy")
    for kind in ("bed", "bgen", "pgen"):
        src.add_argument("--"+kind, type=Path)
    p.add_argument("--sample", type=Path)
    p.add_argument("--phenoFile", type=Path)
    cols=p.add_mutually_exclusive_group()
    cols.add_argument("--phenoCol")
    cols.add_argument("--phenoColList",help="Comma-separated list of same-type phenotypes")
    kind=p.add_mutually_exclusive_group()
    kind.add_argument("--qt",action="store_true")
    kind.add_argument("--bt",action="store_true",help="Binary 0/1 traits")
    correction=p.add_mutually_exclusive_group()
    correction.add_argument("--spa",action="store_const",dest="correction",const="spa")
    correction.add_argument("--firth",action="store_const",dest="correction",const="firth")
    p.add_argument("--spa-full",action="store_true",help="Disable sparse noncarrier approximation with --spa")
    p.set_defaults(correction="score")
    p.add_argument("--pThresh",type=float,default=.05)
    p.add_argument("--covarFile", type=Path)
    p.add_argument("--ref-first", action="store_true")
    p.add_argument("--plink2", type=Path)
    p.add_argument("--test-bgen", type=Path)
    p.add_argument("--test-sample", type=Path)
    p.add_argument("--test-ref-first", action="store_true")
    p.add_argument("--method", choices=("regenie-qt","prototype"))
    p.add_argument("--backend",choices=["auto","torch","native"],default="auto",help="CUDA extension when available, original PyTorch, or mandatory CUDA extension")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--gpus",help="Comma-separated visible CUDA IDs for trait parallelism")
    p.add_argument("--io-workers",type=int,default=4,help="BGEN decoder threads per device, 0 for synchronous I/O")
    p.add_argument("--correction-batch",type=int,default=8,help="Maximum CUDA correction batch per block")
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.backend=='native' and (a.device!='cuda' or a.method=='prototype'):
        p.error("--backend native requires --device cuda and the two-stage regression engine")
    if a.gpus and (not a.phenoColList or a.method=='prototype' or a.device!='cuda'):
        p.error("--gpus requires --device cuda, --phenoColList and the default engine")
    if a.spa_full and a.correction!='spa':
        p.error("--spa-full requires --spa")
    if not a.bt and a.correction!="score":
        p.error("--spa and --firth require --bt")
    if a.bt and a.method:
        p.error("Omit quantitative --method for binary traits")
    if (a.bt or a.phenoColList or a.phenoCol) and (a.demo or a.data):
        p.error("Use --bed, --bgen or --pgen for named traits")
    if a.bed or a.bgen or a.pgen:
        if not a.phenoFile or not (a.phenoCol or a.phenoColList):
            p.error("Provide --phenoFile and --phenoCol")
        if a.sample and not a.bgen or a.ref_first and a.pgen:
            p.error("--sample requires --bgen, and PGEN always counts ALT")
        if not a.test_bgen and (a.test_sample or a.test_ref_first):
            p.error("Provide --test-bgen")
        from threadpoolctl import threadpool_limits
        from rt_parallel import distributed
        with threadpool_limits(limits=1,user_api="blas"):
            result=distributed(a,file_run) if a.gpus else file_run(a)
    elif a.demo:
        data = demo()
    else:
        data = [np.load(a.data / (key + ".npy"), mmap_mode="r") for key in ("g", "chrom", "y")]
        if (a.data / "cov.npy").exists():
            data.append(np.load(a.data / "cov.npy"))
    if a.demo or a.data:
        if a.test_bgen or a.phenoFile or a.covarFile or a.sample or a.ref_first:
            p.error("Genotype file options require --bed, --bgen or --pgen")
        if a.method=="regenie-qt" or a.backend=="native":
            from rt_engine import analyze
            result=analyze(*data,device=a.device,block=a.block,folds=a.folds,backend=a.backend)
            result["cv_mse"]=result["cv_loss"]
            if data[2].ndim==1:
                for key in ("beta","se","neg_log10_p","p","test","loco","penalty","cv_loss","cv_mse"):
                    result[key]=result[key][0]
        else:
            result=run(*data,device=a.device,block=a.block,folds=a.folds)
    result.setdefault("backend","torch")
    with a.out.open("xb") as f:
        np.savez(f, **result)
    print(a.device, result["backend"], result["method"], "penalty", result["penalty"], "max -log10 P", np.nanmax(result["neg_log10_p"]), a.out)


if __name__ == "__main__":
    main()
