import numpy as np, itertools
from scipy.optimize import brentq
S0=100.
def lam_for(q, mv):
    if q.sum()==0 or abs((q*mv).sum())<1e-15: return 0.0
    f=lambda l:(q*np.exp(l*mv)*mv).sum()
    return brentq(f,-5,5,xtol=1e-15)

# ---------- general T-date grid model: P is array over (x1..xT) ----------
def grids(T): return [np.arange(100-10*t,100+10*t+1,10.) for t in range(1,T+1)]
def binom(T):  # marginal of t-step trinomial = binomial(2t, 1/2) on spacing 10
    from math import comb
    return [np.array([comb(2*t,k) for k in range(2*t+1)])/4**t for t in range(1,T+1)]

def market_step(P,mus,full=True,tol=1e-13):
    P=P.copy(); T=P.ndim
    for _ in range(100000 if full else 1):
        for t in range(T):
            ax=tuple(a for a in range(T) if a!=t)
            m=P.sum(axis=ax); r=np.where(m>0,mus[t]/np.where(m>0,m,1),0)
            sh=[1]*T; sh[t]=-1; P=P*r.reshape(sh)
        err=max(np.abs(P.sum(axis=tuple(a for a in range(T) if a!=t))-mus[t]).max() for t in range(T))
        if err<tol: break
    return P

def fair_step(P,G,mode):
    """Fairness at steps t=1..T-1 (history (x1..xt) -> x_{t+1}); date-0 step handled by market step.
    mode='row': tilt each history's next-step conditional, keep history mass (current code).
    mode='exact': cyclic exact KL projections onto M_t: multiply by exp(lam(h) dX), renormalise globally."""
    P=P.copy(); T=P.ndim
    for t in range(1,T):            # step from date t to t+1 (0-indexed axes t-1 -> t)
        # marginal over (x1..x_{t+1})
        J=P.sum(axis=tuple(range(t+1,T))) if t+1<T else P
        F=np.ones_like(J)
        for h in itertools.product(*[range(len(G[s])) for s in range(t)]):
            q=J[h]; mv=G[t]-G[t-1][h[-1]]
            l=lam_for(q,mv); w=np.exp(l*mv)
            if mode=='row':
                Z=(q*w).sum()/q.sum() if q.sum()>0 else 1
                F[h]=w/Z
            else: F[h]=w
        P=P*F.reshape(F.shape+(1,)*(T-t-1))
        P/=P.sum()
    return P

def defect(P,G):
    T=P.ndim; d=abs((P.sum(axis=tuple(range(1,T)))*G[0]).sum()-S0)
    for t in range(1,T):
        J=P.sum(axis=tuple(range(t+1,T))) if t+1<T else P
        mv=G[t].reshape((1,)*(t-1)+(1,-1))-G[t-1].reshape((1,)*(t-1)+(-1,1))
        d+=np.abs((J*mv).sum(axis=-1)).sum()
    return d
def kl(P,R): m=P>0; return float((P[m]*np.log(P[m]/R[m])).sum())

def loop(R,mus,G,mode,n=3000,full=True):
    P=R.copy()
    for _ in range(n):
        P=market_step(P,mus,full); P=fair_step(P,G,mode)
    return market_step(P,mus,True)
