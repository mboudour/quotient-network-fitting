"""Recovery of planted partitions, size and power of the test, running time."""
import sys, os, json, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score as ari
sys.path.insert(0, os.path.dirname(__file__))
from qnf import *

# degree matrix D (D[a,b] = ties of a node of block a to block b), sizes n_a with n_a D_ab = n_b D_ba
DESIGNS = {
 'hierarchy': (np.array([10, 20, 40]), np.array([[4, 6, 4], [3, 2, 4], [1, 2, 2]])),
 'chain':     (np.array([20, 20, 20, 20]), np.array([[2, 4, 0, 0], [4, 0, 3, 0], [0, 3, 0, 5], [0, 0, 5, 1]])),
 'bridge':    (np.array([8, 24, 24]), np.array([[0, 6, 6], [2, 4, 0], [2, 0, 4]])),
}

def biregular(na, nb, da, db, rng, same):
    """simple random (bi)regular graph by a random start and edge-swap mixing"""
    M = np.zeros((na, nb))
    if da == 0: return M
    if same:                                    # circulant start
        off = [k for k in range(1, na // 2 + (da % 2 == 0 or na % 2))][: da // 2]
        for i in range(na):
            for k in off: M[i, (i + k) % na] = M[(i + k) % na, i] = 1
        if da % 2:
            for i in range(na // 2): M[i, i + na // 2] = M[i + na // 2, i] = 1
        return rewire(M, int(rng.integers(1 << 30)), 50)
    for i in range(na):
        for k in range(da): M[i, (i * da + k) % nb] = 1
    for _ in range(50 * na * da):               # bipartite swaps
        i, j = rng.integers(na, size=2); u, v = rng.integers(nb, size=2)
        if M[i, u] and M[j, v] and not M[i, v] and not M[j, u]:
            M[i, u] = M[j, v] = 0; M[i, v] = M[j, u] = 1
    return M

def equitable(design, rng):
    s, D = DESIGNS[design]; m = len(s); c = np.r_[0, np.cumsum(s)]; A = np.zeros((c[-1],) * 2)
    for a in range(m):
        for b in range(a, m):
            M = biregular(s[a], s[b], D[a, b], D[b, a], rng, a == b)
            assert (M.sum(1) == D[a, b]).all() and (M.sum(0) == D[b, a]).all()
            A[c[a]:c[a + 1], c[b]:c[b + 1]] = M; A[c[b]:c[b + 1], c[a]:c[a + 1]] = M.T
    return A, np.repeat(np.arange(m), s), np.sqrt(s)[:, None] * D / np.sqrt(s)[None, :]

def blockmodel(design, rng):
    s, D = DESIGNS[design]; p = np.repeat(np.arange(len(s)), s)
    Pr = D / s[None, :]; A = np.triu(rng.random((len(p),) * 2) < Pr[p][:, p], 1).astype(float)
    return A + A.T, p, np.sqrt(s)[:, None] * D / np.sqrt(s)[None, :]

def perturb(A, eta, rng):
    """replace a share eta of the ties by ties at random empty places"""
    A = A.copy(); i, j = np.nonzero(np.triu(A)); k = rng.permutation(len(i))[: int(round(eta * len(i)))]
    A[i[k], j[k]] = A[j[k], i[k]] = 0
    z, y = np.nonzero(np.triu(A == 0, 1)); q = rng.permutation(len(z))[: len(k)]
    A[z[q], y[q]] = A[y[q], z[q]] = 1
    return A

def relabel(A, S, p):
    """best assignment of the given blocks to the nodes of H, by the criterion rho"""
    m = len(S); best = max(itertools.permutations(range(m)), key=lambda q: measures(A, S, np.array(q)[p])['rho'])
    return np.array(best)[p]

def spectral(A, m, seed):
    l, V = np.linalg.eigh(A); k = np.argsort(-abs(l))[:m]; best = None
    for r in range(20):
        c, q = kmeans2(V[:, k] * l[k], m, minit='++', seed=seed * 100 + r)
        if len(set(q)) < m: continue
        e = np.sum((V[:, k] * l[k] - c[q]) ** 2)
        if best is None or e < best[0]: best = (e, q)
    return best[1] if best else np.arange(len(A)) % m

def recovery(job):
    kind, design, eta, r = job; rng = np.random.default_rng([11, kind == 'sbm', list(DESIGNS).index(design), int(eta * 100), r])
    A, p, S = (blockmodel if kind == 'sbm' else equitable)(design, rng); A = perturb(A, eta, rng); m = len(S); csr = to_csr(A); row = []
    res = {'rho': fit(A, S, RHO, 20, 100, r, csr=csr)[0], 'matching': fit(A, S, MATCH, 20, 100, r, csr=csr)[0],
           'quotient': fit(A, S, QUOTIENT, 20, 100, r, csr=csr)[0],
           'free': relabel(A, S, fit(A, np.eye(m), FREE, 20, 100, r, csr=csr)[0]), 'spectral': relabel(A, S, spectral(A, m, r)), 'planted': p}
    for k, q in res.items():
        z = measures(A, S, q)
        row.append((kind, design, eta, r, k, ari(p, q), np.mean(p == q), z['rho'], z['rel_loss'], 1 - z['cosq'] ** 2))
    return row

def test_job(job):
    """p-value of rho against degree-preserving graphs; eta=1 gives graphs with no planted partition"""
    design, eta, r = job; rng = np.random.default_rng([12, list(DESIGNS).index(design), int(eta * 100), r])
    A, p, S = equitable(design, rng)
    A = rewire(A, int(rng.integers(1 << 30))) if eta == 1 else perturb(A, eta, rng)
    o = fit(A, S, RHO, 5, 40, 0)[1]
    z = [fit(rewire(A, 1000 * r + b), S, RHO, 5, 40, b)[1] for b in range(99)]
    return design, eta, r, (1 + sum(v >= o - 1e-12 for v in z)) / 100

if __name__ == '__main__':
    import pandas as pd
    w = os.cpu_count(); etas = [0, .1, .2, .3, .4, .5, .6]
    with ProcessPoolExecutor(w) as ex:
        if not os.path.exists('results/03_recovery.csv'):
            jobs = [(k, d, e, r) for k in ('equitable', 'sbm') for d in DESIGNS for e in etas for r in range(100)]
            R = pd.DataFrame([x for y in ex.map(recovery, jobs, chunksize=10) for x in y],
                             columns='model design eta rep method ari accuracy rho rel_loss quotient_misfit'.split())
            R.to_csv('results/03_recovery.csv', index=False, float_format='%.6f')
        f = 'results/03_test.csv'; done = [tuple(x) for x in pd.read_csv(f).values] if os.path.exists(f) else []
        have = {x[:3] for x in done}; jobs = [(d, e, r) for r in range(400) for d in DESIGNS for e in (1, .1, .2, .3, .5, .6, .7, .8) if e == 1 or r < 100]
        jobs = [j for j in jobs if j not in have]
        for k in range(0, len(jobs), 50):         # saved every 50 networks, so that an interrupted run can resume
            done += list(ex.map(test_job, jobs[k:k + 50], chunksize=2)); pd.DataFrame(done, columns='design eta rep p'.split()).sort_values(['design', 'eta', 'rep']).to_csv(f, index=False)
    rows = []
    s, D = DESIGNS['hierarchy']
    for f in (1, 4, 16, 64, 256):
        n = 70 * f; rng = np.random.default_rng([13, f]); p = np.repeat([0, 1, 2], s * f); m = 3
        # sparse blockmodel with constant mean degrees
        E = set()
        for a in range(3):
            for b in range(a, 3):
                k = int(s[a] * f * D[a, b] / (2 if a == b else 1)); u = rng.integers(s[a] * f, size=k) + np.r_[0, np.cumsum(s * f)][a]
                v = rng.integers(s[b] * f, size=k) + np.r_[0, np.cumsum(s * f)][b]; E |= {(min(x, y), max(x, y)) for x, y in zip(u, v) if x != y}
        E = np.array(sorted(E)); i = np.r_[E[:, 0], E[:, 1]]; j = np.r_[E[:, 1], E[:, 0]]; o = np.argsort(i, kind='stable'); i, j = i[o], j[o]
        csr = (np.r_[0, np.cumsum(np.bincount(i, minlength=n))].astype(np.int64), j.astype(np.int64), np.ones(len(j)))
        S = np.sqrt(s)[:, None] * D / np.sqrt(s)[None, :]
        fit(None, S, RHO, 1, 0, 0, csr=csr); t = time.perf_counter(); q, v = fit(None, S, RHO, 5, 0, 1, csr=csr); t = (time.perf_counter() - t) / 5
        rows.append((n, len(E), t, v, ari(p, q))); print(rows[-1])
    pd.DataFrame(rows, columns='nodes edges seconds_per_start rho ari'.split()).to_csv('results/03_time.csv', index=False)
