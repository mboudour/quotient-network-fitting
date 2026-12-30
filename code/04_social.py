"""Fit one relation of a group (G) to the block network of another relation of the same group (H)."""
import sys, os, json
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.metrics import adjusted_rand_score as ari
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(__file__))
from qnf import *

GROUPS = {
 'Florentine families': ['florentine_marriage', 'florentine_business'],
 'Law firm': ['law_advice', 'law_cowork', 'law_friendship'],
 'High-tech managers': ['hightech_advice', 'hightech_friendship'],
 'Financial elite': ['elite_friendship', 'elite_influence'],
 'Fraternity': ['fraternity_observed', 'fraternity_recalled'],
 'Office': ['office_observed', 'office_recalled'],
 'Research group': ['techgroup_observed', 'techgroup_recalled'],
 'Tailor shop, time 1': ['tailor1_social', 'tailor1_work'],
 'Tailor shop, time 2': ['tailor2_social', 'tailor2_work'],
 'Wiring room': ['wiring_friendly', 'wiring_hostile'],
}
SIZE = {'florentine': 16, 'law': 71, 'hightech': 21, 'elite': 28, 'fraternity': 58, 'office': 40, 'techgroup': 34, 'tailor1': 39, 'tailor2': 39, 'wiring': 14}
NMIN = 10          # smallest number of common actors
BOOT = int(os.environ.get('BOOT', 999))
SEARCH = dict(restarts=20, kicks=100)     # the same search for the data and for every random network
WIDE = dict(restarts=300, kicks=100)     # only to list near-best partitions

def load(name):
    n = SIZE[name.split('_')[0]]; A = np.zeros((n, n))
    for i, j in pd.read_csv(f'data/{name}.csv').values: A[i, j] = A[j, i] = 1
    return A

def pairs():
    for g, L in GROUPS.items():
        for a in L:
            for b in L:
                if a == b: continue
                A, K = load(a), load(b)
                while True:                        # actors with a tie in both relations
                    k = (A.sum(1) > 0) & (K.sum(1) > 0)
                    if k.all(): break
                    A, K = A[k][:, k], K[k][:, k]
                if len(A) >= NMIN: yield g, a, b, A, K

def reduce_network(K, m, how='regular', dc=False, **kw):
    """block network of K: normalized quotient of its best partition, by the least relative two-path loss (regular)
    or by the least distance of K from a network with constant blocks, i.e. the largest |Bt| (structural)"""
    q, v = fit(K, np.eye(m), FREE if how == 'regular' else BLOCK, seed=0, corrected=dc, **kw)
    K = degree_corrected(K) if dc else K; X = normalizer(q, m); return q, X.T @ K @ X, measures(K, np.eye(m), q)['rel_loss']

def one_null(job):
    A, H, q, s, dc = job
    R = rewire(A, s); p, v = fit(R, H, RHO, seed=s, corrected=dc, **SEARCH)
    R = degree_corrected(R) if dc else R
    return v, ari(p, q), measures(R, H, p)['rel_loss']

if __name__ == '__main__':
    ms = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else [3, 2, 4]
    dc = 'corrected' in sys.argv; how = 'structural' if 'structural' in sys.argv else 'regular'
    tag = ('_corrected' if dc else '') + ('_structural' if how == 'structural' else '')
    rows, parts, nulls = [], {}, []
    F = [f'results/04_social{tag}.csv', f'results/04_social_null{tag}.csv.gz', f'results/04_partitions{tag}.json']
    if all(map(os.path.exists, F)):                # resume an interrupted run
        rows = pd.read_csv(F[0]).drop(columns=['q_fit', 'q_ari'], errors='ignore').to_dict('records')
        nulls = [tuple(x) for x in pd.read_csv(F[1]).values]; parts = json.load(open(F[2]))
    def save():
        R = pd.DataFrame(rows)
        for c in ('fit', 'ari'):
            R['q_' + c] = np.nan
            for m in R.m.unique(): R.loc[R.m == m, 'q_' + c] = multipletests(R.loc[R.m == m, 'p_' + c], method='fdr_bh')[1]
        R.to_csv(F[0], index=False, float_format='%.6f')
        pd.DataFrame(nulls, columns='G H m rho ari rel_loss'.split()).to_csv(F[1], index=False, float_format='%.5f')
        json.dump(parts, open(F[2], 'w'))
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        for m in ms:
            for g, a, b, A, K in pairs():
                if f'{a}|{b}|{m}' in parts: continue
                n = len(A); A0, K0 = A, K
                q, H, lossK = reduce_network(K, m, how, dc, **SEARCH)
                if dc: A = degree_corrected(A)
                p, v = fit(A0, H, RHO, seed=0, corrected=dc, **SEARCH); z = measures(A, H, p)
                S = z['alpha'] * H
                z0 = np.array(list(ex.map(one_null, [(A0, H, q, 10000 * m + s, dc) for s in range(BOOT)], chunksize=20)))
                pw, vw, vals, P = fit(A0, H, RHO, seed=1, full=True, corrected=dc, **WIDE)
                near = {tuple(x) for x, y in zip(P, vals) if y >= vw - .01}
                agree = np.mean([ari(pw, np.array(x)) for x in near if tuple(pw) != x]) if len(near) > 1 else 1.0
                pm = fit(A0, H, MATCH, seed=0, corrected=dc, **SEARCH)[0]; zm = measures(A, H, pm)
                pq = fit(A0, H, QUOTIENT, seed=0, corrected=dc, **SEARCH)[0]; zq = measures(A, H, pq)
                d, t, o = two_path_split(A0, p, m); T0 = measures(A0, H, p)['T']
                rows.append(dict(group=g, G=a, H=b, m=m, n=n, edges_G=int(A0.sum() // 2), edges_K=int(K0.sum() // 2),
                    sizes_K=' '.join(map(str, np.bincount(q, minlength=m))), sizes_G=' '.join(map(str, np.bincount(p, minlength=m))), loss_K=lossK,
                    rho=v, rho_null=z0[:, 0].mean(), sd_null=z0[:, 0].std(ddof=1), p_fit=(1 + (z0[:, 0] >= v - 1e-12).sum()) / (BOOT + 1),
                    ari=ari(p, q), ari_null=z0[:, 1].mean(), p_ari=(1 + (z0[:, 1] >= ari(p, q) - 1e-12).sum()) / (BOOT + 1),
                    rel_misfit=z['rel_misfit'], rel_loss=z['rel_loss'], rel_quotient=z['F'] / z['T'],
                    bound_ratio=spectral_bound(A, S) / z['delta'], near=len(near), near_ari=agree, rho_wide=vw,
                    loss_match=zm['rel_loss'], rho_match=zm['rho'], ari_match=ari(p, pm), ariK_match=ari(q, pm), ariK_quot=ari(q, pq), loss_quot=zq['rel_loss'], rho_quot=zq['rho'], cosq_quot=zq['cosq'], cosq=z['cosq'],
                    degree=d / T0, closed=t / T0, open=o / T0))
                parts[f'{a}|{b}|{m}'] = dict(H=H.tolist(), partition_K=q.tolist(), partition_G=p.tolist(), partition_match=pm.tolist(), partition_quotient=pq.tolist())
                nulls += [(a, b, m, *x) for x in z0]
                r = rows[-1]; print(m, a, b, n, '|', r['sizes_K'], '|', r['sizes_G'], '| rho %.3f null %.3f p %.3f | ari %.2f null %.2f p %.3f | loss %.3f match %.3f' % (v, r['rho_null'], r['p_fit'], r['ari'], r['ari_null'], r['p_ari'], r['rel_loss'], r['loss_match']), flush=True)
                save()
