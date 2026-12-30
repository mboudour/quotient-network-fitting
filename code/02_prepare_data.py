"""Turn the public .rda files of the R package networkdata (Schoch, MIT licence) into plain edge lists.

Run once:  python code/02_prepare_data.py <folder with the .rda files>
The files are parsed in Python with `rdata`; no R code is executed.
Rules, fixed before any fit: ties are undirected and binary; a directed tie counts if it is present in
either direction; a valued relation is kept where the symmetrized (summed) value exceeds its mean over
all pairs; only actors with at least one tie in both relations of a pair are used (done in 04_social.py).
"""
import sys, os, warnings, csv
import numpy as np, rdata
warnings.filterwarnings('ignore')
src = sys.argv[1]
os.makedirs('data', exist_ok=True)
conv = {**rdata.conversion.DEFAULT_CLASS_MAP, 'igraph': lambda o, a: o}

def load(name):
    r = rdata.conversion.convert(rdata.parser.parse_file(f'{src}/{name}.rda'), conv)
    o = r[list(r)[0]]
    x = list(o.values()) if isinstance(o, dict) else list(o)
    n = int(np.asarray(x[0]).ravel()[0])
    ea = x[8][3]
    ea = {str(k): np.asarray(v) for k, v in ea.items()} if isinstance(ea, dict) else {}
    return n, np.asarray(x[2]).astype(int), np.asarray(x[3]).astype(int), ea

def save(out, name, valued=False, keep=None):
    n, f, t, ea = load(name)
    w = ea['weight'].astype(float) if valued else np.ones(len(f))
    if keep:
        k, v = keep; sel = ea[k] == v; f, t, w = f[sel], t[sel], w[sel]
    M = np.zeros((n, n)); np.add.at(M, (f, t), w); M = M + M.T; np.fill_diagonal(M, 0)
    A = M > (M[np.triu_indices(n, 1)].mean() if valued else 0)
    with open(f'data/{out}.csv', 'w', newline='') as h:
        c = csv.writer(h, lineterminator='\n'); c.writerow(['source', 'target'])
        c.writerows([(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j]])
    d = A.sum(1); print(f'{out:22s} n={n:3d} edges={A.sum()//2:4d} isolated={(d == 0).sum()}')

for a, b in [('florentine_marriage', 'flo_marriage'), ('florentine_business', 'flo_business'), ('law_advice', 'law_advice'),
             ('law_cowork', 'law_cowork'), ('law_friendship', 'law_friends'), ('hightech_advice', 'ht_advice'),
             ('hightech_friendship', 'ht_friends'), ('elite_friendship', 'ffe_friends'), ('elite_influence', 'ffe_influence')]:
    save(a, b)
for s, f in [('fraternity', 'bkfra'), ('office', 'bkoff'), ('techgroup', 'bktec')]:
    save(s + '_observed', f + 'b', True); save(s + '_recalled', f + 'c', True)
for t in (1, 2):
    save(f'tailor{t}_social', 'tailor_social', keep=('time', t)); save(f'tailor{t}_work', 'tailor_work', keep=('time', t))
for s, v in [('friendly', 1), ('hostile', -1)]:
    save('wiring_' + s, 'wiring', keep=('sign', v))
