"""Double precision targeted corrections for logistic score tests."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, log_ndtr, ndtri_exp

LOG2 = np.log(2.)
LOG10 = np.log(10.)


def _fit_firth(x, y, offset, initial, fixed=False, maxiter=100):
    """Constrained null uses the determinant of the same full design as H1."""
    b = initial.copy()
    k = len(b)-int(fixed)
    if fixed:
        b[-1] = 0

    def evaluate(beta):
        eta = offset+x@beta
        p = expit(eta)
        weights = p*expit(-eta)
        info = x.T@(x*weights[:,None])
        sign, logdet = np.linalg.slogdet(info)
        if sign <= 0:
            return -np.inf, p, weights, info
        ll = -np.logaddexp(0., (1-2*y)*eta).sum()
        return ll+.5*logdet, p, weights, info

    val, p, weights, info = evaluate(b)
    for _ in range(maxiter):
        if not np.isfinite(val):
            raise ArithmeticError("Singular penalized fit")
        inv = np.linalg.inv(info)
        hat = weights*np.einsum('ij,ij->i',x@inv,x)
        score = x[:,:k].T@(y-p+hat*(.5-p))
        step = np.linalg.solve(info[:k,:k],score)
        if np.max(np.abs(step)) < 1e-8:
            return b, val, np.sqrt(inv[-1,-1])
        step /= max(1.,np.max(np.abs(step))/3.)
        for _ in range(25):
            trial = b.copy()
            trial[:k] += step
            new = evaluate(trial)
            if new[0] >= val-1e-9:
                b = trial
                val, p, weights, info = new
                break
            step *= .5
        else:
            raise ArithmeticError("Penalized step failed")
    raise ArithmeticError("Firth iteration limit")


def firth(c, g, y, offset, start):
    x = np.column_stack((c,g))
    b0, ll0, _ = _fit_firth(x,y,offset,np.r_[start,0.],True)
    b, ll, se = _fit_firth(x,y,offset,b0)
    if ll < ll0-1e-7:
        raise ArithmeticError("Negative likelihood ratio")
    z = np.sqrt(max(0.,2*(ll-ll0)))
    return b[-1],se,-(LOG2+log_ndtr(-z))/LOG10


def spa(c, g, y, eta, sparse=True):
    """Two tails of the centered Bernoulli score with covariate adjustment."""
    p = expit(eta)
    weight = p*expit(-eta)
    x = g-c@np.linalg.solve(c.T@(weight[:,None]*c),c.T@(weight*g))
    sd = np.sqrt(weight@(x*x))
    if not sd > 0:
        raise ArithmeticError("Zero information")
    x /= sd
    z = x@(y-p)
    if abs(z)<1e-4:
        return z/sd,1/sd,-(LOG2+log_ndtr(-abs(z)))/LOG10

    # Match REGENIE's fast SPA for sparse variants. The noncarrier
    # contribution is approximated by a centered normal of equal variance.
    mass=0.
    carrier=g!=0
    if sparse and carrier.sum()<=len(g)*.5:
        mass=weight[~carrier]@(x[~carrier]**2)
        x,p,eta=x[carrier],p[carrier],eta[carrier]

    def tail(direction):
        a = direction*x
        target = abs(z)
        bound = np.where(a>0,a*(1-p),-a*p).sum()
        if mass==0 and target >= bound-1e-11:
            if target>bound+1e-9:
                return -np.inf
            return (-np.logaddexp(0.,-np.sign(a)*eta))[a!=0].sum()
        def equation(t):
            return a@(expit(eta+t*a)-p)+mass*t-target
        hi = max(1.,target)
        for _ in range(50):
            if equation(hi)>=0:
                break
            hi *= 2
        else:
            raise ArithmeticError("Saddlepoint outside bracket")
        t = brentq(equation,0.,hi)
        u = t*a
        pt = expit(eta+u)
        cumulant = (np.logaddexp(0.,eta+u)-np.logaddexp(0.,eta)-p*u).sum()+.5*mass*t*t
        w = np.sqrt(2*(t*target-cumulant))
        v = t*np.sqrt((a*a)@(pt*expit(-eta-u))+mass)
        if not (w>0 and v>0):
            raise ArithmeticError("Degenerate saddlepoint")
        return log_ndtr(-w-np.log(v/w)/w)

    lp = min(0.,np.logaddexp(tail(1),tail(-1)))
    if not np.isfinite(lp):
        raise ArithmeticError("Undefined tail")
    return -np.sign(z)*ndtri_exp(lp-LOG2)/sd,1/sd,-lp/LOG10

