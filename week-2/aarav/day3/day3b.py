# Continuous paths: backward fairness sweep with lambda fitted from samples.
# Q: X0=100; step0 fair; step1 lean m1=3*tanh((X1-100)/10) (depends on price);
# step2 lean m2=0.4*(X2-X1) (depends on last move). Noise sd 10 each step.
import numpy as np
from scipy.optimize import minimize
S=10.0; rng=np.random.default_rng(0)
gh_x,gh_w=np.polynomial.hermite_e.hermegauss(60); gh_w=gh_w/gh_w.sum()
def m1(x1): return 3*np.tanh((x1-100)/10)
def m2(x1,x2): return 0.4*(x2-x1)
def sim(N):
    x1=100+S*rng.standard_normal(N); x2=x1+m1(x1)+S*rng.standard_normal(N); x3=x2+m2(x1,x2)+S*rng.standard_normal(N)
    return x1,x2,x3
def basis(feats):  # polynomial basis in scaled features
    cols=[np.ones_like(feats[0])]
    for f in feats:
        z=(f)/10.0; cols+= [z, z**2, z**3]
    return np.stack(cols,1)
def fit_lambda(B,d,w):
    w=w/w.sum()
    def obj(c): 
        e=np.exp(np.clip(B@c*d,-50,50)); return (w*e).sum()
    def grad(c):
        e=np.exp(np.clip(B@c*d,-50,50)); return B.T@(w*e*d)
    c=minimize(obj,np.zeros(B.shape[1]),jac=grad,method='BFGS').x
    return c
def run(N,feat_set):
    x1,x2,x3=sim(N); w=np.ones(N)
    # step 2 (last) first
    f2=[x2-100] if feat_set=='price' else [x2-100, x2-x1]
    c2=fit_lambda(basis(f2),x3-x2,w); lam2=lambda a,b: np.clip(basis([b-100] if feat_set=='price' else [b-100,b-a])@c2,-0.1,0.1)
    w=w*np.exp(np.clip(lam2(x1,x2)*(x3-x2),-50,50))
    c1=fit_lambda(basis([x1-100]),x2-x1,w); lam1=lambda a: np.clip(basis([a-100])@c1,-0.1,0.1)
    ess=w.sum()**2/(w**2).sum()/N
    # exact leftover drift, evaluated on a fresh large sample with exact conditional formulas
    M=200000; y1,y2,y3=sim(M)
    L2=lam2(y1,y2); d2_after=m2(y1,y2)+L2*S**2          # tilted Gaussian mean
    logZ2=L2*m2(y1,y2)+0.5*L2**2*S**2                     # Z2(h2)=E[e^{lam2 dX2}|h2]
    # step-1 conditional under P: Q(dX1|x1) * e^{lam1 dX1} * Z2(x1, x1+dX1)
    L1=lam1(y1); mu=m1(y1)
    dx=mu[:,None]+S*gh_x[None,:]; xx2=y1[:,None]+dx
    l2=basis([xx2.ravel()-100] if feat_set=='price' else [xx2.ravel()-100,(xx2-y1[:,None]).ravel()])@c2
    l2=np.clip(l2.reshape(dx.shape),-0.1,0.1); m2g=0.4*dx
    lw=L1[:,None]*dx + l2*m2g+0.5*l2**2*S**2
    wt=gh_w[None,:]*np.exp(lw-lw.max(1,keepdims=True)); d1_after=(wt*dx).sum(1)/wt.sum(1)
    # path weights under P for the outer sample: e^{lam1 dX1 + lam2 dX2}; use exact-in-dX2 form:
    pw=np.exp(L1*(y2-y1)+logZ2); pw/=pw.sum()
    before=np.mean(np.abs(m1(y1)))+np.mean(np.abs(m2(y1,y2)))
    after=(pw*np.abs(d1_after)).sum()+(pw*np.abs(d2_after)).sum()
    return before,after,ess
for feat in ('price','price+last move'):
    for N in (2000,20000,200000):
        b,a,e=run(N,'price' if feat=='price' else 'both')
        print(f"{feat:16s} N={N:6d}: defect before {b:.3f} after {a:.3f}  removed {100*(1-a/b):.1f}%  ESS {100*e:.0f}% of N")
