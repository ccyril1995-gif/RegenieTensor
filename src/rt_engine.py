"""Shared blockwise ridge and trait-specific association engine."""
import numpy as np
import torch
from scipy.special import log_ndtr
from genotypes import Bed
from rt_parallel import stream
from rt_gpu import firth_batch,spa_batch
from rt_corrections import firth, spa

GRID = np.array([.01,.25,.5,.75,.99])


def _load(g, idx, like, native=None):
    if isinstance(g,Bed) and like.is_cuda:
        # Transfer 2 bits/call. Decode directly into a column-major tensor.
        packed = torch.from_numpy(g.data[idx]).to(like.device)
        if native is not None:
            return native.decode_bed(packed,len(like),bool(g.flip))
        lut = like.new_tensor([2.,float('nan'),1.,0.] if not g.flip else [0.,float('nan'),1.,2.])
        shift = torch.arange(0,8,2,dtype=torch.uint8,device=like.device)
        calls = ((packed[:,:,None] >> shift)&3).reshape(len(idx),-1)[:,:len(like)]
        x = torch.take(lut,calls.long()).T
    else:
        x = torch.as_tensor(g[:,idx],device=like.device,dtype=like.dtype)
        if not isinstance(g,Bed) and ((x<0)|(x>2)).any():
            raise ValueError('Expected dosages in [0,2] or NaN')
    return torch.where(x.isnan(),x.nanmean(0).nan_to_num(),x)


def _ridge(x, y, slices, penalties):
    """Yield one coefficient tensor per fold, indexed by penalty, marker and trait."""
    # Accumulate each held-out cross-product once. Solve all traits together.
    parts = [x[s].T@x[s] for s in slices]
    gram = sum(parts)
    rhs = x.T@y
    for s,part in zip(slices,parts):
        a = (gram-part)[None]+penalties
        b = (rhs-x[s].T@y[s]).expand(len(penalties),-1,-1)
        yield torch.linalg.solve(a,b)


def _logistic(x,y,offset,penalties=None,native=None):
    """Fit one or more regularization strengths by batched Newton steps."""
    if penalties is None:
        penalties=x.new_zeros(1)
    if native is not None:
        return native.logistic(x,y,offset,penalties)
    b=x.new_zeros((x.shape[1],len(penalties)))
    y=y[:,None]
    offset=offset[:,None]
    pen=torch.diag_embed(penalties[:,None].expand(-1,len(b)))
    for _ in range(50):
        eta=offset+x@b
        p=eta.sigmoid()
        score=x.T@(y-p)-b*penalties
        if score.abs().max()<1e-7:
            return b
        weight=(p*(-eta).sigmoid()).T
        info=x.T@(weight[:,:,None]*x)+pen
        step=torch.linalg.solve(info,score.T.unsqueeze(-1)).squeeze(-1).T
        # Limit changes in log odds on unbalanced data.
        step /= ((x@step).abs().amax(0)/5).clamp_min(1)
        b += step
    raise ArithmeticError('Logistic fit failed to converge. Check separation and covariates.')


def _stack(w,y,raw,offset,slices,grid,groups,native=None):
    n,k=w.shape
    w -= w.mean(0)
    w /= (w.norm(dim=0)/np.sqrt(n-1)).clamp_min(1e-12)
    loss=w.new_zeros(len(grid))
    penalties=k*(1-grid)/grid
    if offset is None:
        coef=list(_ridge(w,y[:,None],slices,penalties[:,None,None]*torch.eye(k,device=w.device,dtype=w.dtype)))
        models=[b[:,:,0].T for b in coef]
        for s,b in zip(slices,models):
            loss += (w[s]@b-y[s,None]).square().sum(0)
    else:
        models=[]
        for s in slices:
            def train(t):
                return torch.cat((t[:s.start],t[s.stop:]))
            b=_logistic(train(w),train(raw),train(offset),penalties*(3/np.pi**2),native)
            models.append(b)
            pred=w[s]@b+offset[s,None]
            loss += (torch.nn.functional.softplus(pred)-raw[s,None]*pred).sum(0)
    best=int(loss.argmin())
    loco=w.new_empty((len(groups),n))
    for s,b in zip(slices,models):
        # One GEMM computes every chromosome exclusion for the held-out samples.
        loco[:,s]=(w[s]@(b[:,best,None]*groups.T)).T
    return loco, GRID[best], loss/n


def _null(c, raw, offset,native=None):
    start=_logistic(c,raw,offset,native=native)[:,0]
    eta=c@start+offset
    p=eta.sigmoid()
    wt=p*(-eta).sigmoid()
    wc=wt[:,None]*c
    return start,eta,raw-p,wt,wc,torch.linalg.inv(c.T@wc)


@torch.no_grad()
def analyze(g, chrom, y, cov=None, *, binary=False, correction='score', threshold=.05, sparse_spa=True, io_workers=4, correction_batch=8,
            device='cpu', block=256, folds=5, testing=None,backend='auto'):
    """N x traits input. Returns trait-major statistics and standardized/logit LOCO."""
    from regenie_tensor import blocks
    from rt_native import load
    native=load(backend,device)
    def loader(data,indices,like):
        return _load(data,indices,like,native)
    n,m=g.shape
    y=np.asarray(y,dtype=float)
    if y.ndim==1:
        y=y[:,None]
    if y.ndim!=2 or len(y)!=n or not y.shape[1] or not np.isfinite(y).all():
        raise ValueError('Expected complete phenotypes in sample order')
    if correction not in ('score','spa','firth') or not 0<=threshold<=1 or (not binary and correction!='score'):
        raise ValueError('Invalid binary correction or threshold')
    if not 0<=io_workers<=32 or correction_batch<1:
        raise ValueError('Expected 0..32 I/O workers and positive correction batch size')
    if block<1 or not 2<=folds<=n//2:
        raise ValueError('Invalid block or fold count')
    chrom=np.asarray(chrom)
    labels=np.unique(chrom)
    if len(labels)<2 or chrom.shape!=(m,):
        raise ValueError('Require chromosome per variant and at least two chromosomes')
    c=np.ones((n,1)) if cov is None else np.column_stack((np.ones(n),cov))
    df=n-c.shape[1]
    if df<2 or not np.isfinite(c).all() or np.linalg.matrix_rank(c)!=c.shape[1]:
        raise ValueError('Expected complete full-rank covariates without intercept')
    if binary and (not np.isin(y,[0,1]).all() or np.any(np.ptp(y,axis=0)==0)):
        raise ValueError('All binary traits require controls (0) and cases (1)')
    slices=[slice(j*(n//folds),(j+1)*(n//folds) if j<folds-1 else n) for j in range(folds)]
    if binary and any(np.any(np.ptp(np.concatenate([y[:s.start],y[s.stop:]]),axis=0)==0) for s in slices):
        raise ValueError('Each training split must contain cases and controls')
    def tensor(a):
        return torch.as_tensor(a,device=device,dtype=torch.float64)
    q=torch.linalg.qr(tensor(c),mode='reduced').Q
    design=q*np.sqrt(n)
    raw=tensor(y)
    z=raw-q@(q.T@raw)
    scale=z.norm(dim=0)/np.sqrt(df)
    if (scale<1e-10).any():
        raise ValueError('No phenotype variation after covariate projection')
    z/=scale
    t=z.shape[1]
    specs=list(blocks(chrom,block))
    grid=tensor(GRID)
    k=len(grid)
    w=z.new_empty((t,n,k*len(specs)))
    eyes={}
    for j,(_,idx,x) in enumerate(stream(g,specs,q,loader,io_workers)):
        if len(idx) not in eyes:
            eye=torch.eye(len(idx),device=device,dtype=x.dtype)
            eyes[len(idx)]=(m*(1-grid)/grid)[:,None,None]*eye
        if native is not None:
            w[:,:,j*k:(j+1)*k]=native.ridge_block(x,q,z,eyes[len(idx)],folds)
            continue
        x-=q@(q.T@x)
        x/=(x.norm(dim=0)/np.sqrt(df)).clamp_min(1e-10)
        for s,coef in zip(slices,_ridge(x,z,slices,eyes[len(idx)])):
            w[:,s,j*k:(j+1)*k]=(x[s]@coef.reshape(-1,len(idx),t).permute(1,0,2).reshape(len(idx),-1)).reshape(-1,k,t).permute(2,0,1)
    groups=tensor(labels[:,None]!=np.repeat([c0 for c0,_ in specs],k))
    results=[]
    for h in range(t):
        offset=design@_logistic(design,raw[:,h],z.new_zeros(n),native=native)[:,0] if binary else None
        results.append(_stack(w[h],z[:,h],raw[:,h],offset,slices,grid,groups,native))
    del w
    loco=torch.stack([r[0] for r in results])
    if testing is not None:
        g,chrom=testing
        chrom=np.asarray(chrom)
        m=g.shape[1]
        if g.shape[0]!=n or chrom.shape!=(m,) or not set(chrom).issubset(labels):
            raise ValueError('Inconsistent test dimensions or chromosomes')
        specs=list(blocks(chrom,block))
    b=z.new_empty((t,m))
    se=torch.empty_like(b)
    methods=np.full((t,m),'score' if binary else 'qt',dtype='U10')
    overrides=[]
    previous=None
    for label,idx,x in stream(g,specs,q,loader,io_workers):
        if previous!=label:
            previous=label
            off=loco[:,np.searchsorted(labels,label)]
            if binary:
                nulls=[_null(design,raw[:,h],off[h],native) for h in range(t)]
            else:
                residual=z-off.T
                noise=residual.norm(dim=0)/np.sqrt(df)
        if not binary:
            if native is not None:
                b[:,idx],se[:,idx]=native.qt_block(x,q,residual,scale,noise)
                continue
            x-=q@(q.T@x)
            ss=x.square().sum(0)
            ss.masked_fill_(ss<n*1e-18,torch.nan)
            b[:,idx]=(residual.T@x)*scale[:,None]/ss
            se[:,idx]=(scale*noise)[:,None]/ss.sqrt()
        else:
            for h,(start,eta,err,wt,wc,inv) in enumerate(nulls):
                if native is not None:
                    score,info=native.binary_block(x,err,wt,wc,inv)
                else:
                    cross=wc.T@x
                    info=wt@x.square()-(cross*(inv@cross)).sum(0)
                    info.masked_fill_(info<=1e-12*wt.sum(),torch.nan)
                    score=err@x
                b[h,idx]=score/info
                se[h,idx]=info.rsqrt()
                if correction!='score' and threshold>0:
                    from scipy.special import ndtri
                    hits=torch.where(score.abs()>=(-ndtri(threshold/2))*info.sqrt())[0].tolist()
                    if hits and x.is_cuda:
                        for first in range(0,len(hits),correction_batch):
                            chosen=hits[first:first+correction_batch]
                            markers=x[:,chosen].T.contiguous()
                            if correction=='firth':
                                values=(native.firth_batch if native is not None else firth_batch)(design,markers,raw[:,h],off[h],start)
                            else:
                                values=(native.spa_batch if native is not None else spa_batch)(design,markers,raw[:,h],eta,sparse_spa)
                            for j,row in zip(chosen,values.cpu().numpy()):
                                if np.isfinite(row).all():
                                    methods[h,idx[j]]=correction
                                else:
                                    methods[h,idx[j]]='failed'
                                    row=(np.nan,)*3
                                overrides.append((h,idx[j],row))
                    elif hits:
                        cc=design.cpu().numpy()
                        extra=(off[h].cpu().numpy(),start.cpu().numpy()) if correction=='firth' else (eta.cpu().numpy(),sparse_spa)
                        fn=firth if correction=='firth' else spa
                        for j in hits:
                            try:
                                values=fn(cc,x[:,j].cpu().numpy(),y[:,h],*extra)
                                if not np.isfinite(values).all():
                                    raise ArithmeticError('Invalid correction')
                                methods[h,idx[j]]=correction
                            except (ArithmeticError,np.linalg.LinAlgError,ValueError):
                                values=(np.nan,)*3
                                methods[h,idx[j]]='failed'
                            overrides.append((h,idx[j],values))
    b,se=b.cpu().numpy(),se.cpu().numpy()
    lp=-(np.log(2)+log_ndtr(-np.abs(b/se)))/np.log(10)
    for h,j,values in overrides:
        b[h,j],se[h,j],lp[h,j]=values
    methods[~np.isfinite(lp)&(methods!='failed')]='invalid'
    return dict(backend='native' if native is not None else 'torch',method='regenie-bt' if binary else 'regenie-qt',chrom=chrom,
                beta=b,se=se,neg_log10_p=lp,p=10.**(-lp),test=methods,
                loco=loco.cpu().numpy(),loco_chrom=labels,penalty=np.array([r[1] for r in results]),
                cv_loss=torch.stack([r[2] for r in results]).cpu().numpy(),
                fold=np.minimum(np.arange(n)//(n//folds),folds-1))
