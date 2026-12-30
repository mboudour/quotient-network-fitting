"""LaTeX table of the social network results and the summary numbers quoted in the text."""
import sys, os
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(__file__))
nm = __import__('06_figures').nm
V = {'raw, regular': '', 'raw, structural': '_structural', 'corrected, regular': '_corrected', 'corrected, structural': '_corrected_structural'}
R = {k: pd.read_csv(f'results/04_social{t}.csv') for k, t in V.items()}
print('--- four versions, m = 3; FDR over the 22 pairs, and jointly over all 88 pairs')
X = pd.concat([r[r.m == 3].assign(version=k) for k, r in R.items()])
for c in ('fit', 'ari'): X['joint_' + c] = multipletests(X['p_' + c], method='fdr_bh')[1]
for k in V:
    x = X[X.version == k]
    print(f"{k:24s} median rho {x.rho.median():.3f} null {x.rho_null.median():.3f} | fit sig {(x.q_fit <= .05).sum()} joint {(x.joint_fit <= .05).sum()} | agreement sig {(x.q_ari <= .05).sum()} joint {(x.joint_ari <= .05).sum()} | mean ARI {x.ari.mean():.3f} null {x.ari_null.mean():.3f}"
          f" | matching mean ARI {x.ariK_match.mean():.3f} | median loss {x.rel_loss.median():.3f} matching {x.loss_match.median():.3f} quotient only {x.loss_quot.median():.3f} | min cos quotient {x.cosq_quot.min():.4f} | mean ARI quotient {x.ariK_quot.mean():.3f}"
          f" | loss lower than matching {(x.rel_loss < x.loss_match - 1e-9).sum()} equal {(abs(x.rel_loss - x.loss_match) < 1e-9).sum()} | gain of long search max {(x.rho_wide - x.rho).max():.4f}")
P = R['corrected, structural']
print('--- robustness in m, corrected and structural')
for m in (2, 3, 4):
    x = P[P.m == m]; print(m, 'fit sig', (x.q_fit <= .05).sum(), 'agreement sig', (x.q_ari <= .05).sum(), 'mean ARI %.3f matching %.3f' % (x.ari.mean(), x.ariK_match.mean()), 'Wilcoxon p %.3f' % wilcoxon(x.ari, x.ariK_match).pvalue,
        'bound ratio median %.4f max %.3f' % (x.bound_ratio.median(), x.bound_ratio.max()), 'near-best partitions median %g max %d, agreement with best median %.2f' % (x.near.median(), x.near.max(), x[x.near > 1].near_ari.median()))
import json; H = json.load(open('results/04_partitions.json'))
s = [max(abs(np.linalg.eigvalsh(np.array(v['H'])))) ** 2 / np.sum(np.array(v['H']) ** 2) for k, v in H.items() if k.endswith('|3')]
print('share of the largest eigenvalue in |H|^2, raw regular m=3: min %.3f median %.3f' % (min(s), np.median(s)))
x = P[P.m == 3]; a = x[x.q_ari <= .05]
print('significant agreement: relative loss %.3f-%.3f; median closed/open/degree shares' % (a.rel_loss.min(), a.rel_loss.max()), x[['closed', 'open', 'degree']].median().round(3).to_dict())
f = lambda v: ('$-$' if round(v, 2) < 0 else '') + f'{abs(v):.2f}'; b = lambda s, y: f'\\textbf{{{s}}}' if y else s
p = lambda v: '.001' if v < .0015 else f'{v:.3f}'.lstrip('0') if v < 1 else '1'
g0 = None; L = []
for _, r in x.iterrows():
    L.append(f"{r.group if r.group != g0 else ''} & {nm(r.G)} $\\to$ {nm(r.H)} & {r.n} & {r.rho:.3f} & {r.rho_null:.3f} & {b(p(r.p_fit), r.q_fit <= .05)} & {f(r.ari)} & {b(p(r.p_ari), r.q_ari <= .05)} & {r.rel_loss:.2f} & {f(r.ariK_match)} & {r.loss_match:.2f} & {f(r.ariK_quot)} & {r.loss_quot:.2f} \\\\"); g0 = r.group
open('results/07_table.tex', 'w').write('\n'.join(L) + '\n')
T = pd.read_csv('results/03_test.csv'); print(T.assign(rej=T.p <= .05).groupby(['design', 'eta']).rej.agg(['mean', 'size']).to_string()); print('null, all designs', (T[T.eta == 1].p <= .05).mean(), (T[T.eta == 1].p <= .01).mean())
print(pd.read_csv('results/03_time.csv').to_string())
