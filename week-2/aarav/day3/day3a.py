# Toy (3 dates): one fairness sweep, forward vs backward order, exact per-history lambda
import numpy as np, itertools
from fair import grids, binom, market_step, lam_for, defect, kl
T=3; G=grids(T); mus=binom(T)
R=np.ones([len(g) for g in G]); R/=R.sum()
P0=market_step(R,mus)
def fix_step(P,t):
    T=P.ndim; J=P.sum(axis=tuple(range(t+1,T))) if t+1<T else P
    F=np.ones_like(J)
    for h in itertools.product(*[range(len(G[s])) for s in range(t)]):
        q=J[h]; mv=G[t]-G[t-1][h[-1]]; F[h]=np.exp(lam_for(q,mv)*mv)
    P=P*F.reshape(F.shape+(1,)*(T-t-1)); return P/P.sum()
def step_defects(P):
    out=[]
    for t in range(1,T):
        J=P.sum(axis=tuple(range(t+1,T))) if t+1<T else P
        mv=G[t].reshape((1,)*(t-1)+(1,-1))-G[t-1].reshape((1,)*(t-1)+(-1,1))
        out.append(np.abs((J*mv).sum(axis=-1)).sum())
    return out
print("before:",np.round(step_defects(P0),4),"total",round(sum(step_defects(P0)),4))
fw=fix_step(fix_step(P0,1),2); bw=fix_step(fix_step(P0,2),1)
print("forward (step1 then step2):",np.round(step_defects(fw),4),"total",round(sum(step_defects(fw)),4))
print("backward (step2 then step1):",np.round(step_defects(bw),2e-12 and 6),"total",sum(step_defects(bw)))
