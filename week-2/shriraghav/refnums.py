"""Reference numbers for the spec: two- and three-date toy, both starts, both
fairness variants (rows-kept vs globally normalised), forward vs backward order."""
import numpy as np, itertools
from scipy.optimize import linprog
from aarav_fair import grids, binom, market_step, lam_for, defect, kl, S0

def w1(p, q, g): return float((np.abs(np.cumsum(p - q))[:-1] * np.diff(g)).sum())
def marg(P, t): return P.sum(axis=tuple(a for a in range(P.ndim) if a != t))
def mkt_err(P, mus, G): return sum(w1(marg(P, t), mus[t], G[t]) for t in range(P.ndim))

def fair(P, G, mode, order):
    P = P.copy(); T = P.ndim
    steps = range(1, T) if order == 'fwd' else range(T - 1, 0, -1)
    for t in steps:
        J = P.sum(axis=tuple(range(t + 1, T))) if t + 1 < T else P
        F = np.ones_like(J)
        for h in itertools.product(*[range(len(G[s])) for s in range(t)]):
            q = J[h]; mv = G[t] - G[t - 1][h[-1]]
            l = lam_for(q, mv); w = np.exp(l * mv)
            if mode == 'row':
                Z = (q * w).sum() / q.sum() if q.sum() > 0 else 1
                F[h] = w / Z
            else:
                F[h] = w
        P = P * F.reshape(F.shape + (1,) * (T - t - 1)); P /= P.sum()
    return P

def payoff(G, kind):
    T = len(G); idx = np.meshgrid(*G, indexing='ij')
    if kind == 'first': return np.abs(idx[1] - idx[0])
    if kind == 'cliquet': return sum(np.abs(idx[t + 1] - idx[t]) for t in range(T - 1))
    if kind == 'twostep': return np.abs(idx[2] - idx[0])

def flat(G): R = np.ones([len(g) for g in G]); return R / R.sum()
def gauss(G, var=50.):
    idx = np.meshgrid(*G, indexing='ij'); prev = S0; lw = 0
    for x in idx: lw = lw - (x - prev) ** 2 / (2 * var); prev = x
    R = np.exp(lw); return R / R.sum()

def run(T, start, mode, order, kind, passes=(1, 2, 3, 5, 8, 20), n=400):
    G = grids(T); mus = binom(T); F = payoff(G, kind)
    P = (flat if start == 'flat' else gauss)(G); out = [("start", float((P * F).sum()))]
    for i in range(1, n + 1):
        P = market_step(P, mus); a = (float((P * F).sum()), defect(P, G))
        P = fair(P, G, mode, order); b = (float((P * F).sum()), mkt_err(P, mus, G), defect(P, G))
        if i in passes: out.append((i, a, b))
    P = market_step(P, mus)
    return out, float((P * F).sum()), P

def bounds(T, kind):
    G = grids(T); mus = binom(T); F = payoff(G, kind).ravel(); shape = [len(g) for g in G]; n = F.size
    I = np.arange(n).reshape(shape); A = []; b = []
    for t in range(T):
        for j in range(shape[t]):
            r = np.zeros(n); r[np.take(I, j, axis=t).ravel()] = 1; A.append(r); b.append(mus[t][j])
    r = np.zeros(n); x1 = np.meshgrid(*G, indexing='ij')[0].ravel(); A.append(x1 - S0); b.append(0)   # date-0 fairness
    X = [m.ravel() for m in np.meshgrid(*G, indexing='ij')]
    for t in range(1, T):
        for h in itertools.product(*[range(s) for s in shape[:t]]):
            r = np.zeros(n); sel = np.ones(n, bool)
            for s, j in enumerate(h): sel &= (X[s] == G[s][j])
            r[sel] = (X[t] - X[t - 1])[sel]; A.append(r); b.append(0)
    A = np.array(A); b = np.array(b)
    lo = linprog(F, A_eq=A, b_eq=b, bounds=(0, None), method='highs').fun
    hi = -linprog(-F, A_eq=A, b_eq=b, bounds=(0, None), method='highs').fun
    return lo, hi

np.set_printoptions(precision=4, suppress=True)
print("== TWO-DATE TOY, exotic |X2-X1| ==")
for start in ('flat', 'gauss'):
    for mode in ('row', 'exact'):
        out, lim, P = run(2, start, mode, 'bwd', 'first')
        print(f"\nstart={start} fairness={mode}: start price {out[0][1]:.3f}, limit {lim:.4f}")
        for i, a, b in out[1:]:
            print(f"  pass {i:>2}: after dial1 price {a[0]:.3f} defect {a[1]:.3f} | after dial2 price {b[0]:.3f} W1 {b[1]:.3f} defect {b[2]:.1e}")
G = grids(2); mus = binom(2); P1 = market_step(gauss(G), mus)
d = (P1 * (G[1][None, :] - G[0][:, None])).sum(1) / P1.sum(1); print("\ngauss start, leans after first dial 1:", d)
print("KL one step from independent: row", kl(fair(market_step(flat(G), mus), G, 'row', 'bwd'), market_step(flat(G), mus)), "exact", kl(fair(market_step(flat(G), mus), G, 'exact', 'bwd'), market_step(flat(G), mus)))

print("\n== THREE-DATE TOY ==")
for kind in ('cliquet', 'twostep'): print(kind, "range", np.round(bounds(3, kind), 4))
print("second move range", np.round(bounds(3, 'cliquet'), 3))
for start in ('flat', 'gauss'):
    for mode in ('row', 'exact'):
        for order in ('fwd', 'bwd'):
            out, lim, P = run(3, start, mode, order, 'cliquet', n=600)
            G3 = grids(3); two = float((P * payoff(G3, 'twostep')).sum()); first = float((P * payoff(G3, 'first')).sum())
            seq = " ".join(f"{b[0]:.3f}" for i, a, b in out[1:])
            R0 = (flat if start == 'flat' else gauss)(G3)
            print(f"start={start:5} {mode:5} {order}: start {out[0][1]:.2f} | after dial2 passes 1,2,3,5,8,20: {seq} | end cliquet {lim:.4f} twostep {two:.4f} first {first:.4f} KL {kl(P, R0):.4f} | defect after first dial1 {out[1][1][1]:.3f}")
