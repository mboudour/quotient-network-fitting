"""All figures of the paper, from the files in results/."""
import os, sys, json
import numpy as np, pandas as pd, networkx as nx, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Nimbus Roman', 'Times New Roman', 'STIXGeneral'], 'mathtext.fontset': 'stix', 'font.size': 8,
    'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.pad_inches': .02, 'pdf.fonttype': 42, 'axes.titlesize': 8, 'axes.linewidth': .6})
C = ['#0072B2', '#E69F00', '#009E73', '#CC79A7']
SH = {'A': '#9ecae1', 'B': '#fdd0a2', 'C': '#c7e9c0', 'D': '#dadaeb'}
SHAPE = {'A': 'circle', 'B': 'square', 'C': 'diamond', 'D': 'hexagon'}

def draw(G, path, prog, **g):
    A = nx.nx_agraph.to_agraph(G); A.graph_attr.update(g, margin=0, pad=.03); A.node_attr.update(fontname='Liberation Serif'); A.edge_attr.update(fontname='Liberation Serif')
    A.layout(prog); A.draw(path)

def fig1():
    G = nx.Graph(); a = np.pi / 3
    for k, (lab, x0) in enumerate((('ABCABC', 0), ('ABACBC', 150))):
        for i in range(6):
            G.add_node((k, i), label=lab[i], shape=SHAPE[lab[i]], style='filled', fillcolor=SH[lab[i]], width=.32, height=.32, fixedsize='true', fontsize=11,
                       pos=f'{x0 + 45 * np.sin(a * i):.1f},{45 * np.cos(a * i):.1f}!')
        for i in range(6): G.add_edge((k, i), (k, (i + 1) % 6))
        G.add_node(('t', k), label=f"({'ab'[k]})  J = {2 * k}", shape='plaintext', pos=f'{x0},-72!', fontsize=11)
    for q, (x, y) in {'A': (300, 38), 'B': (260, -30), 'C': (340, -30)}.items():
        G.add_node(q, label=q, shape=SHAPE[q], style='filled', fillcolor=SH[q], width=.42, height=.42, fixedsize='true', fontsize=11, pos=f'{x},{y}!')
    G.add_edges_from([('A', 'B'), ('B', 'C'), ('A', 'C')]); G.add_node('h', label='quotient of (a) and of (b) = H', shape='plaintext', pos='300,-72!', fontsize=11)
    H = nx.relabel_nodes(G, {n: str(n).replace("'", '').replace(' ', '') for n in G}); draw(H, 'figures/fig1_cycle.pdf', 'neato', splines='line', outputorder='edgesfirst', inputscale='72')

def fig2():
    R = pd.read_csv('results/03_recovery.csv'); T = pd.read_csv('results/03_test.csv')
    D = ['hierarchy', 'chain', 'bridge']; M = [('rho', 'misfit (this paper)', 'o', '-'), ('matching', 'graph matching', 's', '--'), ('quotient', 'quotient only', '^', ':'), ('free', 'blockmodel, then $H$', 'D', '-.'), ('spectral', 'spectral, then $H$', 'v', (0, (1, 1)))]
    col = [C[0], C[1], C[2], C[3], '#777777']
    fig, ax = plt.subplots(2, 3, figsize=(7.16, 3.9), sharex=True, sharey=True, layout='constrained')
    for i, k in enumerate(('equitable', 'sbm')):
        for j, d in enumerate(D):
            a = ax[i, j]
            for (m, l, s, ls), c in zip(M, col):
                g = R[(R.model == k) & (R.design == d) & (R.method == m)].groupby('eta').ari; mu, se = g.mean(), g.sem()
                a.errorbar(mu.index, mu, 1.96 * se, marker=s, ms=3, lw=1, ls=ls, color=c, elinewidth=.7, label=l)
            a.set_ylim(-.08, 1.05); a.set_title(('Equitable start, ' if k == 'equitable' else 'Blockmodel, ') + d, loc='left')
            if i: a.set_xlabel('share of ties moved at random, $\\eta$')
            if not j: a.set_ylabel('adjusted Rand index')
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncols=5); fig.savefig('figures/fig2_recovery.pdf'); fig.savefig('/tmp/fig2.png', dpi=200); plt.close(fig)

NAME = {'florentine_marriage': 'marriage', 'florentine_business': 'business', 'law_advice': 'advice', 'law_cowork': 'coworking', 'law_friendship': 'friendship', 'hightech_advice': 'advice',
        'hightech_friendship': 'friendship', 'elite_friendship': 'friendship', 'elite_influence': 'influence', 'tailor1_social': 'social', 'tailor1_work': 'work', 'tailor2_social': 'social', 'tailor2_work': 'work'}
nm = lambda s: NAME.get(s, s.split('_')[1])

def fig3():
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 3.9), sharey=True, layout='constrained')
    for a, tag, t in zip(ax, ('_structural', '_corrected_structural'), ('(a) Plain networks', '(b) Degree-corrected networks')):
        R = pd.read_csv(f'results/04_social{tag}.csv'); Z = pd.read_csv(f'results/04_social_null{tag}.csv.gz'); R = R[R.m == 3].reset_index(drop=True)
        for i, r in R.iterrows():
            z = Z[(Z.G == r.G) & (Z.H == r.H) & (Z.m == 3)].rho; lo, hi = z.quantile([.025, .975]); y = len(R) - 1 - i
            a.plot([lo, hi], [y, y], color='#b0b0b0', lw=4, solid_capstyle='butt', label='95% of random networks' if not i else None)
            s = r.q_fit <= .05; a.plot(r.rho, y, 'o', ms=4, color=C[0], mfc=C[0] if s else 'white', mew=.9)
        a.set_xlabel('fit $\\rho$'); a.set_title(t, loc='left'); a.set_yticks(range(len(R))[::-1], [f'{g}: {nm(x)} \u2192 {nm(h)}' for g, x, h in zip(R.group, R.G, R.H)])
        a.grid(axis='x', lw=.3, color='#dddddd'); a.set_axisbelow(True)
    h = [plt.Line2D([], [], color='#b0b0b0', lw=4), plt.Line2D([], [], color=C[0], marker='o', ls='', ms=4), plt.Line2D([], [], color=C[0], marker='o', ls='', ms=4, mfc='white')]
    fig.legend(h, ['middle 95% of random networks', 'data, FDR-adjusted $p\\leq 0.05$', 'data, not significant'], loc='outside lower center', ncols=3)
    fig.savefig('figures/fig3_social.pdf'); fig.savefig('/tmp/fig3.png', dpi=200); plt.close(fig)

def assort(M, z):
    G = nx.from_numpy_array(M.astype(int)); nx.set_node_attributes(G, dict(enumerate(map(int, z))), 'b')
    return round(float(nx.attribute_assortativity_coefficient(G, 'b')), 3)

def fig4():
    """law firm: H (block network of coworking) and the quotient of the advice network fitted to it"""
    from qnf import degree_corrected, normalizer
    import importlib; soc = importlib.import_module('04_social')
    P = json.load(open('results/04_partitions_corrected_structural.json'))['law_advice|law_cowork|3']
    at = pd.read_csv('data/law_attributes.csv'); A = soc.load('law_advice'); K = soc.load('law_cowork'); G = nx.Graph(); out = {}
    p, q = np.array(P['partition_G']), np.array(P['partition_K'])
    office = {1: 'Boston', 2: 'Hartford', 3: 'Providence'}; practice = {1: 'litigation', 2: 'corporate'}
    def name(z, k):
        o = at[z == k]; a = o.office.mode()[0]; s = office[a]
        return s if a != 1 else s + ',\\n' + practice[o[o.office == 1].practice.mode()[0]]
    order = sorted(range(3), key=lambda k: name(q, k)); xy = dict(zip(order, [(0, 0), (150, 0), (75, 105)]))
    for g, (z, M, x0, t) in enumerate(((q, K, 0, '(a) H, blocks of coworking'), (p, A, 252, '(b) advice, fitted to H'))):
        X = normalizer(z, 3); B = X.T @ degree_corrected(M) @ X; n = np.bincount(z)
        out['coworking' if g == 0 else 'advice'] = dict(quotient=B.round(3).tolist(), sizes=n.tolist(), names=[name(z, k).replace('\\n', ' ') for k in range(3)],
            assortativity=assort(M, z))
        xy = {k: (1.0 * u, 1.02 * v) for k, (u, v) in xy.items()} if g == 0 else xy
        for k in range(3):
            w = 1.17 * np.sqrt(n[k] / 28); x, y = xy[k]
            G.add_node(f'{g}{k}', label=f'{name(z, k)}\\n{n[k]}\\n({B[k, k]:+.1f})', shape='circle', style='filled', fillcolor=['#9ecae1', '#fdd0a2', '#c7e9c0'][order.index(k)], width=w, height=w,
                       fixedsize='true', fontsize=13, pos=f'{x0 + x},{y}!')
        for i in range(3):
            for j in range(i):
                G.add_edge(f'{g}{i}', f'{g}{j}', penwidth=max(.5, abs(B[i, j])), style='dashed' if B[i, j] < 0 else 'solid')
                (u, v), (r, t2) = xy[i], xy[j]; mx, my = (u + r) / 2, (v + t2) / 2
                off = (0, 12) if v == t2 else (21 if mx > 75 else -21, 8)
                G.add_node(f'e{g}{i}{j}', label=f'{B[i, j]:.1f}'.replace('-', '\u2212'), shape='plaintext', fontsize=14, width=.1, height=.1, pos=f'{x0 + mx + off[0]:.0f},{my + off[1]:.0f}!')
        G.add_node(f't{g}', label=t, shape='plaintext', fontsize=15, pos=f'{x0 + 75},-60!')
    json.dump(out, open('results/06_law_quotients.json', 'w'), indent=1); print(out)
    draw(G, 'figures/fig4_law.pdf', 'neato', splines='line', inputscale='72')

if __name__ == '__main__':
    for f in sys.argv[1:] or ['fig1', 'fig2', 'fig3', 'fig4']: globals()[f]()
