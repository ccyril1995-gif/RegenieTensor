"""Batched FP64 corrections. All sample-level operations stay on the input device."""
import math
import torch
from torch.nn.functional import softplus

LOG2=math.log(2.)
LOG10=math.log(10.)


def _mv(x,b):
    return torch.bmm(x,b[...,None]).squeeze(-1)


def _fit(x,y,offset,b,fixed=False):
    """Jeffreys penalty uses full information even under the constrained null."""
    k=b.shape[1]-int(fixed)
    def evaluate(beta):
        eta=offset+_mv(x,beta)
        p=eta.sigmoid()
        weight=p*(-eta).sigmoid()
        info=x.mT@(x*weight[...,None])
        sign,logdet=torch.linalg.slogdet(info)
        ll=-softplus((1-2*y)*eta,threshold=40).sum(1)+.5*logdet
        return ll.masked_fill(sign<=0,-torch.inf),p,weight,info

    done=torch.zeros(len(x),device=x.device,dtype=torch.bool)
    bad=done.clone()
    for _ in range(100):
        val,p,weight,info=evaluate(b)
        inv,flag=torch.linalg.inv_ex(info)
        hat=weight*((x@inv)*x).sum(-1)
        score=_mv(x.mT,y-p+hat*(.5-p))
        step,flag2=torch.linalg.solve_ex(info[:,:k,:k],score[:,:k,None])
        step=step.squeeze(-1)
        largest=step.abs().amax(1)
        bad |= (flag!=0)|(flag2!=0)|~torch.isfinite(val+largest)
        done |= largest<1e-8
        if (bad|done).all():
            return b,val,inv[:,-1,-1].sqrt(),~bad
        step=step/(largest/3).clamp_min(1)[:,None]
        active=~(bad|done)
        for _ in range(25):
            trial=b.clone()
            trial[:,:k]+=step
            ll=evaluate(trial)[0]
            accept=active & (ll>=val-1e-9)
            b=torch.where(accept[:,None],trial,b)
            active &= ~accept
            if not active.any():
                break
            step*=.5
        bad |= active
    return b,val,inv[:,-1,-1].sqrt(),done & ~bad


def firth_batch(c,g,y,offset,start):
    """g is variants x samples. Return variants x (beta, SE, -log10 p)."""
    x=torch.cat((c.expand(len(g),-1,-1),g[:,:,None]),dim=2)
    initial=torch.cat((start,start.new_zeros(1))).expand(len(g),-1).clone()
    null,ll0,_,ok0=_fit(x,y,offset,initial,True)
    b,ll,se,ok=_fit(x,y,offset,null)
    z=(2*(ll-ll0)).clamp_min(0).sqrt()
    lp=-(LOG2+torch.special.log_ndtr(-z))/LOG10
    valid=ok&ok0&(ll>=ll0-1e-7)
    return torch.stack((b[:,-1],se,lp),1).masked_fill(~valid[:,None],torch.nan)


def _normal_quantile(logtail):
    # Newton in log space avoids underflow for extreme associations.
    u=(-2*logtail).sqrt()
    for _ in range(7):
        logsf=torch.special.log_ndtr(-u)
        u+=(logsf-logtail)*torch.exp(logsf+.5*u.square()+.5*math.log(2*math.pi))
    return u


def spa_batch(c,g,y,eta,sparse=True):
    """Evaluate both tails for each variant, optionally approximating noncarriers as normal."""
    p=eta.sigmoid()
    wt=p*(-eta).sigmoid()
    wc=wt[:,None]*c
    x=g-torch.linalg.solve(c.T@wc,wc.T@g.T).T@c.T
    sd=(x.square()@wt).sqrt()
    x=x/sd[:,None]
    z=x@(y-p)
    if sparse:
        zero=(g==0)
        omitted=zero & (zero.sum(1)*2>=g.shape[1])[:,None]
        mass=(x.square()*omitted)@wt
        x=x.masked_fill(omitted,0)
    else:
        mass=torch.zeros_like(z)
    target=z.abs()
    base=softplus(eta,threshold=40)

    def tail(a):
        bound=(a.clamp_min(0)@(1-p)-a.clamp_max(0)@p)
        outside=(mass==0)&(target>bound+1e-9)
        edge=(mass==0)&(target>=bound-1e-11)
        hi=target.clamp_min(1.)
        lo=torch.zeros_like(hi)
        t=hi.clone()
        bracketed=torch.zeros_like(outside)
        for _ in range(60):
            e=eta+t[:,None]*a
            pt=e.sigmoid()
            err=((pt-p)*a).sum(1)+mass*t-target
            h=(pt*(-e).sigmoid()*a.square()).sum(1)+mass
            converged=(err.abs()<1e-10)|edge
            if converged.all():
                break
            bracketed |= err>=0
            hi=torch.where(err>=0,t,hi)
            lo=torch.where(err<0,t,lo)
            step=t-err/h
            step=torch.where((step>lo)&(step<hi),step,(lo+hi)/2)
            t=torch.where(converged,t,torch.where(bracketed,step,t*2))
        u=t[:,None]*a
        cumulant=(softplus(eta+u,threshold=40)-base-p*u).sum(1)+.5*mass*t.square()
        w=(2*(t*target-cumulant)).sqrt()
        v=t*h.sqrt()
        lp=torch.special.log_ndtr(-w-torch.log(v/w)/w)
        boundary=(-softplus(-a.sign()*eta,threshold=40)).masked_fill(a==0,0).sum(1)
        lp=torch.where(edge,boundary,lp)
        return torch.where(outside,-torch.inf,lp.masked_fill(~converged,torch.nan))
    lp=torch.logaddexp(tail(x),tail(-x)).clamp_max(0.)
    lp=torch.where(target<1e-4,LOG2+torch.special.log_ndtr(-target),lp)
    return torch.stack((z.sign()*_normal_quantile(lp-LOG2)/sd,1/sd,-lp/LOG10),1)

