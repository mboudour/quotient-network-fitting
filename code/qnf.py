"""Fitting the quotient of one network to another.

A : symmetric n x n matrix (network G); weights, signs and a diagonal are allowed
S : symmetric m x m matrix (target obtained from network H)
p : labels 0..m-1 (a partition of the nodes of G into m non-empty blocks)
X = P N^{-1/2},  Bt = X' A X  (normalized quotient)

Criteria, all to be maximized
  RHO       <Bt,S> / (|AX| |S|)      scale-free fit; 1 - rho^2 = relative misfit (this paper)
  MATCH     <Bt,S> / |S|             scale-free many-to-one graph matching
  QUOTIENT  <Bt,S> / (|Bt| |S|)      quotient only, two-path loss ignored
  FREE      |Bt|^2 / |AX|^2          no target; 1 - value = relative two-path loss
  BLOCK     |Bt|                     no target; |A|^2 - |Bt|^2 = squared distance from constant blocks
"""
import itertools
import numpy as np
from numba import njit

RHO, MATCH, QUOTIENT, FREE, BLOCK = 0, 1, 2, 3, 4


def normalizer(p, m):
    P = np.eye(m)[np.asarray(p)]
    return P / np.sqrt(P.sum(0))


def measures(A, S, p):
    """All quantities of the paper, computed directly from the matrices."""
    m = len(S)
    X = normalizer(p, m)
    B = X.T @ A @ X
    T = np.sum((A @ X) ** 2)
    b2 = np.sum(B * B)
    J = max(T - b2, 0.0)
    ip, s2 = np.sum(B * S), np.sum(S * S)
    alpha = max(ip / s2, 0.0)
    F = np.sum((B - alpha * S) ** 2)
    return dict(rho=ip / np.sqrt(T * s2) if T > 0 else 0.0,
                cosq=ip / np.sqrt(b2 * s2) if b2 > 0 else 0.0,
                alpha=alpha, J=J, F=F, E=J + F, delta=2 * J + F, T=T,
                rel_misfit=(J + F) / T, rel_loss=J / T, B=B)


def target(H):
    """Scale-free target: any positive multiple of H gives the same fit."""
    H = np.asarray(H, float)
    return H / np.linalg.norm(H)


def to_csr(A):
    A = np.asarray(A, float)
    ip = np.zeros(len(A) + 1, np.int64)
    idx, w = [], []
    for i in range(len(A)):
        j = np.flatnonzero(A[i])
        idx.append(j)
        w.append(A[i, j])
        ip[i + 1] = ip[i] + len(j)
    return ip, np.concatenate(idx).astype(np.int64), np.concatenate(w)


@njit(cache=True)
def _score(B, c, s, g, h, gam, dd, S, crit):
    """Criterion from block totals. For gam > 0 the matrix is A - gam dd', whose block totals follow from those of A:
    g[a] and h[a] are the sums of d and of Ad over block a, and dd = d'd."""
    m = len(s)
    ipr = 0.0
    T = 0.0
    b2 = 0.0
    for a in range(m):
        T += (c[a] - 2 * gam * g[a] * h[a] + gam * gam * g[a] * g[a] * dd) / s[a]
        for b in range(a + 1):
            q = 1.0 / (s[a] * s[b])
            v = B[a, b] - gam * g[a] * g[b]
            f = 1.0 if a == b else 2.0
            ipr += f * v * S[a, b] * np.sqrt(q)
            b2 += f * v * v * q
    if crit == 1:
        return ipr
    if crit == 4:
        return np.sqrt(b2)
    if T <= 1e-12:
        return -1.0
    if crit == 0:
        return ipr / np.sqrt(T)
    if crit == 2:
        return ipr / np.sqrt(b2) if b2 > 1e-12 else -1.0
    return b2 / T


@njit(cache=True)
def _state(ip, idx, w, d, Ad, p, m):
    n = len(p)
    U = np.zeros((n, m))
    s = np.zeros(m)
    g = np.zeros(m)
    h = np.zeros(m)
    B = np.zeros((m, m))
    c = np.zeros(m)
    for x in range(n):
        s[p[x]] += 1
        g[p[x]] += d[x]
        h[p[x]] += Ad[x]
        for k in range(ip[x], ip[x + 1]):
            U[x, p[idx[k]]] += w[k]
    for x in range(n):
        for a in range(m):
            B[p[x], a] += U[x, a]
            c[a] += U[x, a] ** 2
    return U, s, B, c, g, h


@njit(cache=True)
def _row(ip, idx, w, U, x, m, AU):
    """AU = row x of the matrix AU; returns the loop of x and the sum of its squared weights"""
    AU[:] = 0
    a0 = 0.0
    d2 = 0.0
    for k in range(ip[x], ip[x + 1]):
        y = idx[k]
        if y == x:
            a0 = w[k]
        d2 += w[k] * w[k]
        for b in range(m):
            AU[b] += w[k] * U[y, b]
    return a0, d2


@njit(cache=True)
def _shift(B, c, s, g, h, V, AU, a0, d2, dx, adx, a, b):
    """update the block totals when a node moves from block a to block b; V = its ties to blocks without the loop"""
    m = len(s)
    for e in range(m):
        B[a, e] -= V[e]
        B[e, a] -= V[e]
    for e in range(m):
        B[b, e] += V[e]
        B[e, b] += V[e]
    B[a, a] -= a0
    B[b, b] += a0
    c[a] += d2 - 2 * AU[a]
    c[b] += d2 + 2 * AU[b]
    s[a] -= 1
    s[b] += 1
    g[a] -= dx
    g[b] += dx
    h[a] -= adx
    h[b] += adx


@njit(cache=True)
def _climb(ip, idx, w, d, Ad, gam, p, m, S, crit, maxpass):
    """Relocation of single nodes until no move improves the criterion."""
    n = len(p)
    U, s, B, c, g, h = _state(ip, idx, w, d, Ad, p, m)
    dd = np.sum(d * d)
    cur = _score(B, c, s, g, h, gam, dd, S, crit)
    AU = np.zeros(m)
    AV = np.zeros(m)
    V = np.zeros(m)
    for _ in range(maxpass):
        moved = False
        for x in np.random.permutation(n):
            a = p[x]
            if s[a] <= 1:
                continue
            a0, d2 = _row(ip, idx, w, U, x, m, AU)
            V[:] = U[x]
            V[a] -= a0
            best, bb = cur + 1e-10, -1
            for b in range(m):
                if b == a:
                    continue
                c0a, c0b = c[a], c[b]
                _shift(B, c, s, g, h, V, AU, a0, d2, d[x], Ad[x], a, b)
                v = _score(B, c, s, g, h, gam, dd, S, crit)
                # undo: the same update backwards
                AV[:] = AU
                AV[b] = AU[b] + d2
                AV[a] = AU[a] - d2
                _shift(B, c, s, g, h, V, AV, a0, d2, d[x], Ad[x], b, a)
                c[a], c[b] = c0a, c0b
                if v > best:
                    best, bb = v, b
            if bb >= 0:
                _shift(B, c, s, g, h, V, AU, a0, d2, d[x], Ad[x], a, bb)
                for k in range(ip[x], ip[x + 1]):
                    U[idx[k], a] -= w[k]
                    U[idx[k], bb] += w[k]
                p[x] = bb
                cur = best
                moved = True
        if not moved:
            break
    return cur


@njit(cache=True)
def _random_partition(n, m):
    # random block probabilities, so that unequal block sizes are also tried
    q = np.random.random(m) + 0.15
    q = np.cumsum(q / q.sum())
    p = np.empty(n, np.int64)
    for i in range(n):
        p[i] = min(np.searchsorted(q, np.random.random()), m - 1)
    o = np.random.permutation(n)
    for a in range(m):
        p[o[a]] = a
    return p


@njit(cache=True)
def _search(ip, idx, w, d, Ad, gam, m, S, crit, restarts, kicks, seed, maxpass):
    np.random.seed(seed)
    n = len(ip) - 1
    vals = np.empty(restarts)
    parts = np.empty((restarts, n), np.int64)
    for r in range(restarts):
        p = _random_partition(n, m)
        v = _climb(ip, idx, w, d, Ad, gam, p, m, S, crit, maxpass)
        for j in range(kicks):
            q = p.copy()
            if j % 2:                           # exchange the roles of two blocks
                a = np.random.randint(m)
                b = (a + 1 + np.random.randint(max(1, m - 1))) % m
                for x in range(n):
                    q[x] = b if p[x] == a else (a if p[x] == b else p[x])
            else:                               # reassign some nodes at random
                for _ in range(max(2, n // (10 if j % 4 else 4))):
                    q[np.random.randint(n)] = np.random.randint(m)
            ok = True
            for a in range(m):
                if not np.any(q == a):
                    ok = False
            if not ok:
                continue
            u = _climb(ip, idx, w, d, Ad, gam, q, m, S, crit, maxpass)
            if u > v + 1e-10:
                v, p = u, q
        vals[r] = v
        parts[r] = p
    return vals, parts


def degrees(csr):
    """d, Ad and gam = 1/2M of a network given by its rows"""
    ip, idx, w = csr
    r = np.repeat(np.arange(len(ip) - 1), np.diff(ip))
    d = np.bincount(r, w, len(ip) - 1)
    return d, np.bincount(r, w * d[idx], len(ip) - 1), 1.0 / d.sum()


def fit(A, S, crit=RHO, restarts=20, kicks=100, seed=0, maxpass=200, csr=None, full=False, corrected=False):
    """Iterated local search. Best partition of A for the target S (S only gives m when crit is FREE or BLOCK).
    corrected=True fits A - dd'/2M without forming that matrix."""
    S = target(S)
    csr = to_csr(A) if csr is None else csr
    d, Ad, gam = degrees(csr) if corrected else (np.zeros(len(csr[0]) - 1),) * 2 + (0.0,)
    v, P = _search(*csr, d, Ad, gam, len(S), S, crit, restarts, kicks, seed, maxpass)
    k = int(np.argmax(v))
    return (P[k], v[k], v, P) if full else (P[k], v[k])


def exhaustive(A, S, crit=RHO):
    S = target(S)
    m, n = len(S), len(A)
    csr = to_csr(A)
    best, bp, z = -np.inf, None, np.zeros(n)
    for p in itertools.product(range(m), repeat=n):
        if len(set(p)) < m:
            continue
        p = np.array(p)
        U, s, B, c, g, h = _state(*csr, z, z, p, m)
        v = _score(B, c, s, g, h, 0.0, 0.0, S, crit)
        if v > best:
            best, bp = v, p
    return bp, best


@njit(cache=True)
def _rewire(A, attempts, seed):
    np.random.seed(seed)
    n = len(A)
    A = A.copy()
    E = [(i, j) for i in range(n) for j in range(i) if A[i, j] != 0]
    M = len(E)
    for _ in range(attempts):
        e, f = np.random.randint(M), np.random.randint(M)
        if e == f:
            continue
        a, b = E[e]
        c, d = E[f]
        if np.random.random() < 0.5:
            c, d = d, c
        if a == c or a == d or b == c or b == d or A[a, d] != 0 or A[c, b] != 0:
            continue
        A[a, b] = A[b, a] = A[c, d] = A[d, c] = 0
        A[a, d] = A[d, a] = A[c, b] = A[b, c] = 1
        E[e], E[f] = (a, d), (c, b)
    return A


def degree_corrected(A):
    """A - dd'/2M: ties beyond those expected from the degrees d"""
    d = A.sum(1)
    return A - np.outer(d, d) / d.sum()


def rewire(A, seed, sweeps=20):
    """Uniform simple graph with the degrees of A: edge-swap chain that counts rejected swaps."""
    M = int((A != 0).sum() // 2)
    return _rewire(np.asarray(A, float), sweeps * M, seed)


def spectral_bound(A, S):
    """L: least cost of matching the eigenvalues of S one-to-one with eigenvalues of A."""
    from scipy.optimize import linear_sum_assignment
    la, mu = np.linalg.eigvalsh(A), np.linalg.eigvalsh(S)
    C = (mu[:, None] - la[None, :]) ** 2
    return C[linear_sum_assignment(C)].sum()


def interlacing_bound(A, S):
    la = np.sort(np.linalg.eigvalsh(A))[::-1]
    mu = np.sort(np.linalg.eigvalsh(S))[::-1]
    m, n = len(mu), len(la)
    return np.sum(np.maximum(0, np.maximum(la[n - m:] - mu, mu - la[:m])) ** 2)


def two_path_split(A, p, m):
    """Exact split of |AX|^2 = tr X'A^2X into degree, closed and open two-path parts (simple graphs)."""
    X = normalizer(p, m)
    W = A @ A
    D = np.diag(np.diag(W))
    T = np.where(A != 0, W - D, 0)
    O = W - D - T
    return tuple(float(np.trace(X.T @ Q @ X)) for Q in (D, T, O))
