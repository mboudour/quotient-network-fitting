"""Check every identity and bound of Section IV, and the search against exhaustive enumeration."""
import json, itertools, sys, os
import numpy as np, networkx as nx
sys.path.insert(0, os.path.dirname(__file__))
from qnf import *
rng = np.random.default_rng(1)
out = {}
N = 10000
err = dict.fromkeys(['decomposition', 'nearest_norm', 'nearest_equitable', 'matching_1', 'matching_2', 'scale_free', 'trace'], 0.0)
viol = dict.fromkeys(['spectral', 'interlacing', 'E_le_delta_le_2E', 'nearest_minimal'], 0)
for t in range(N):
    n = int(rng.integers(4, 21)); m = int(rng.integers(1, min(n, 7)))
    if t % 3 == 0: A = np.triu(rng.random((n, n)) < rng.uniform(.1, .9), 1).astype(float)
    elif t % 3 == 1: A = np.triu(rng.normal(size=(n, n)), 1)
    else: A = np.triu(rng.random((n, n)) * (rng.random((n, n)) < .5), 1)
    A = A + A.T
    if not A.any(): A[0, 1] = A[1, 0] = 1
    S = rng.normal(size=(m, m)); S = (S + S.T) * rng.uniform(.1, 3)
    if t % 2: S = abs(S)
    p = np.concatenate([np.arange(m), rng.integers(0, m, n - m)]); rng.shuffle(p)
    X = normalizer(p, m); I = np.eye(n); Pi = X @ X.T; B = X.T @ A @ X
    f = lambda M: float(np.sum(M * M))
    J, F, E = f((I - Pi) @ A @ X), f(B - S), f(A @ X - X @ S); d = 2 * J + F
    sc = max(1, f(A) + f(S))
    A1 = X @ S @ X.T + (I - Pi) @ A @ (I - Pi)
    Z = rng.normal(size=(n, n)); Z = Z + Z.T
    e = dict(decomposition=abs(E - J - F) / sc, nearest_norm=abs(f(A1 - A) - d) / sc,
             nearest_equitable=np.abs(A1 @ X - X @ S).max() / sc,
             matching_1=abs(f(A - X @ S @ X.T) - d - f((I - Pi) @ A @ (I - Pi))) / sc,
             matching_2=abs(f(A - X @ S @ X.T) - f(A) + f(B) - F) / sc,
             trace=abs(np.trace(X.T @ A @ A @ X) - J - f(B)) / sc)
    q = measures(A, S, p)
    e['scale_free'] = abs(q['rel_misfit'] - (1 - max(q['rho'], 0) ** 2)) if q['T'] > 1e-9 else 0
    for k in e: err[k] = max(err[k], float(e[k]))
    viol['spectral'] += spectral_bound(A, S) > d + 1e-8
    viol['interlacing'] += interlacing_bound(A, S) > E + 1e-8
    viol['E_le_delta_le_2E'] += not (E <= d + 1e-9 and d <= 2 * E + 1e-9)
    viol['nearest_minimal'] += f(A1 + (I - Pi) @ Z @ (I - Pi) - A) < d - 1e-8
out['identities'] = dict(cases=N, max_relative_error=err, violations={k: int(v) for k, v in viol.items()})

# perfect codes in all cubic graphs that the generator returns on 4-10 vertices
S = np.array([[0, 3 ** .5], [3 ** .5, 2]]); agree = tot = codes = 0; seen = []
for n in (4, 6, 8, 10):
    for s in range(60):
        G = nx.random_regular_graph(3, n, seed=s)
        if any(len(H) == n and nx.is_isomorphic(G, H) for H in seen): continue
        seen.append(G); A = nx.to_numpy_array(G)
        code = any(np.all(A @ v + v == 1) for v in (np.array(z, float) for z in itertools.product((0, 1), repeat=n)))
        _, v = exhaustive(A, S)
        agree += code == (v > 1 - 1e-9); tot += 1; codes += code
out['perfect_code'] = dict(cubic_graphs=tot, with_code=int(codes), agree=int(agree))

# heuristic search against full enumeration
ok = 0; R = 200
for t in range(R):
    n, m = 9, 3
    A = np.triu(rng.random((n, n)) < rng.uniform(.25, .7), 1).astype(float); A = A + A.T
    if not A.any(): A[0, 1] = A[1, 0] = 1
    S = rng.random((m, m)); S = S + S.T
    ok += abs(exhaustive(A, S)[1] - fit(A, S, seed=t)[1]) < 1e-8
out['search_vs_exhaustive'] = dict(instances=R, n=9, m=3, optimum_found=int(ok))
# six-cycle
A = nx.to_numpy_array(nx.cycle_graph(6)); H = np.ones((3, 3)) - np.eye(3)
ok = int(ok); agree = int(agree)
out['six_cycle'] = {str(p): {k: float(v) for k, v in measures(A, H, p).items() if k != 'B'} for p in ((0, 1, 2, 0, 1, 2), (0, 1, 0, 2, 1, 2))}
json.dump(out, open('results/01_verify.json', 'w'), indent=1); print(json.dumps(out, indent=1))
