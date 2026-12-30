"""Fit the EEG network of a person to the regional fNIRS network of the same person (Shin et al. 2018, dataset A).

    python code/05_eeg_fnirs.py /path/to/shin          real data
    python code/05_eeg_fnirs.py --selftest             simulated files in the same format, to test the code only

/path/to/shin must contain VP001-EEG, VP001-NIRS, ..., VP026-EEG, VP026-NIRS, each with cnt_nback.mat and mrk_nback.mat
(https://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS/).

The settings marked ANATOMY, BAND and CLEANING are provisional until A. Bezerianos confirms them.
Networks are saved in results/05_networks.npz, so the tests can be repeated without the recordings:
    python code/05_eeg_fnirs.py --networks
"""
import sys, os, re, tempfile
import numpy as np, pandas as pd, scipy.io
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import friedmanchisquare
from sklearn.metrics import adjusted_rand_score as ari
sys.path.insert(0, os.path.dirname(__file__))
from qnf import *

REGIONS = ['frontal', 'motor', 'parietal', 'occipital']
# ANATOMY (provisional)
EEG = {'frontal': 'Fp1 Fp2 AFF5h AFF6h AFz F1 F2', 'motor': 'FC1 FC2 FC5 FC6 Cz C3 C4 T7 T8',
       'parietal': 'CP1 CP2 CP5 CP6 Pz P3 P4 P7 P8', 'occipital': 'POz O1 O2'}
NIRS = {'frontal': 'AF7 AFF5 AFp7 AF5h AFp3 AFF3h AF1 AFFz AFpz AF2 AFp4 AFF4h AF6h AFF6 AFp8 AF8',
        'motor': 'FCC3 C3h C5h CCP3 FCC4 C6h C4h CCP4', 'parietal': 'CPP3 P3h P5h PPO3 CPP4 P6h P4h PPO4', 'occipital': 'PPOz PO1 PO2 POOz'}
BAND = (4.0, 8.0)                       # BAND (provisional): theta
NIRS_BAND = (0.01, 0.2)                 # CLEANING (provisional)
REJECT = 100.0                          # CLEANING (provisional): epochs with a peak-to-peak range above 100 uV in more than 3 electrodes
TASK, EPOCH = 40.0, 2.0                # seconds
SEARCH = dict(restarts=20, kicks=100)
E = {c.lower(): r for r, v in EEG.items() for c in v.split()}
N = {c.lower(): r for r, v in NIRS.items() for c in v.split()}

def struct(path, key): return scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)[key]

def read(folder, v):
    e, me = struct(f'{folder}/VP{v:03d}-EEG/cnt_nback.mat', 'cnt_nback'), struct(f'{folder}/VP{v:03d}-EEG/mrk_nback.mat', 'mrk_nback')
    f, mf = struct(f'{folder}/VP{v:03d}-NIRS/cnt_nback.mat', 'cnt_nback'), struct(f'{folder}/VP{v:03d}-NIRS/mrk_nback.mat', 'mrk_nback')
    return e, me, f, mf

def onsets(m):
    """ms onset and load (0, 2, 3) of every task block; only the classes '0-back', '2-back', '3-back' session/series count"""
    names = [str(x) for x in np.atleast_1d(m.className)]; y = np.atleast_2d(m.y); out = []
    for i, c in enumerate(names):
        k = re.match(r'\s*([023])-back\s+(session|series)', c)
        if k: out += [(t, int(k.group(1))) for t in np.atleast_1d(m.time)[y[i] > 0]]
    return sorted(out)

def bandpass(x, fs, lo, hi, order=3): return sosfiltfilt(butter(order, [lo, hi], 'band', fs=fs, output='sos'), x, axis=0)

def remove_eog(x, eog):
    """regress the two eye channels out of every electrode"""
    Z = np.c_[eog - eog.mean(0), np.ones(len(eog))]; return x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]

def wpli(blocks, fs, good):
    """weighted phase-lag index over non-overlapping epochs"""
    L = int(EPOCH * fs); I = []
    for b, ok in zip(blocks, good):
        z = hilbert(b, axis=0)
        for k in np.flatnonzero(ok[:len(z) // L]):
            s = z[k * L:(k + 1) * L]; I.append(np.imag(s.T @ s.conj() / L))
    I = np.array(I); W = np.abs(I.mean(0)) / np.maximum(np.abs(I).mean(0), 1e-15); np.fill_diagonal(W, 0); return W

def corr(blocks):
    """Fisher-z average over blocks of channel correlations"""
    Z = np.mean([np.arctanh(np.clip(np.corrcoef(b.T), -.999, .999)) for b in blocks], 0); np.fill_diagonal(Z, 0); return np.tanh(Z)

def regional(K, lab):
    X = normalizer(lab, len(REGIONS)); return X.T @ K @ X

def person(folder, v):
    e, me, f, mf = read(folder, v)
    ce = [str(c) for c in e.clab]; ke = [i for i, c in enumerate(ce) if c.lower() in E]; le = np.array([REGIONS.index(E[ce[i].lower()]) for i in ke])
    raw = np.asarray(e.x, float); eog = [i for i, c in enumerate(ce) if c in ('HEOG', 'VEOG')]
    x = raw[:, ke]
    if len(eog) == 2: x = remove_eog(bandpass(x, e.fs, 1, 40), bandpass(raw[:, eog], e.fs, 1, 40))
    broad = x; x = bandpass(x - x.mean(1, keepdims=True), e.fs, *BAND)                                  # average reference
    h = f.oxy; cf = [re.sub('oxy$', '', str(c)) for c in h.clab]; kf = [i for i, c in enumerate(cf) if c.lower() in N]
    lf = np.array([REGIONS.index(N[cf[i].lower()]) for i in kf]); u = bandpass(np.asarray(h.x, float)[:, kf], h.fs, *NIRS_BAND)
    cut = lambda s, fs, ms: s[int(round(ms / 1000 * fs)): int(round((ms / 1000 + TASK) * fs))]
    oe, of = onsets(me), onsets(mf)
    assert [l for _, l in oe] == [l for _, l in of], 'EEG and fNIRS block orders differ'
    L = int(EPOCH * e.fs); good = []
    for q, _ in oe:
        b = cut(broad, e.fs, q); b = b[:len(b) // L * L].reshape(-1, L, b.shape[1]); good.append((np.ptp(b, axis=1) > REJECT).sum(1) <= 3)
    be, bf = [cut(x, e.fs, q) for q, _ in oe], [cut(u, h.fs, q) for q, _ in of]
    load = np.array([l for _, l in oe]); out = dict(le=le, lf=lf, kept=np.mean(np.concatenate(good)))
    for l in (0, 2, 3):
        s = load == l; out[f'G{l}'] = wpli([b for b, k in zip(be, s) if k], e.fs, [g for g, k in zip(good, s) if k])
        out[f'K{l}'] = corr([b for b, k in zip(bf, s) if k])
    return out

LOADS = (0, 2, 3)

def one(job):
    """fits of one person: own fNIRS network, those of the others, and a target with four separate blocks"""
    v, nets, dc = job; me = nets[v]; rows = []
    for l in LOADS:
        G = me[f'G{l}']; M = degree_corrected(G) if dc else G
        T = {w: regional(degree_corrected(nets[w][f'K{l}']) if dc else nets[w][f'K{l}'], nets[w]['lf']) for w in nets}
        r = {w: fit(G, T[w], RHO, seed=0, corrected=dc, **SEARCH) for w in T}; p, rho = r[v]
        pi = fit(G, np.eye(4), RHO, seed=0, corrected=dc, **SEARCH)[0]
        rows.append(dict(person=v, load=l, corrected=dc, rho=rho, rho_anatomy=measures(M, T[v], me['le'])['rho'], rel_loss=measures(M, T[v], p)['rel_loss'], ari=ari(p, me['le']),
                         rho_others=np.mean([r[w][1] for w in r if w != v]), ari_others=np.mean([ari(r[w][0], me['le']) for w in r if w != v]), ari_separate=ari(pi, me['le']), kept=me['kept']))
    return rows

def signflip(x, rng, B=9999):
    """one-sided p-value for a positive mean, by random signs of the persons"""
    s = rng.choice([-1, 1], (B, len(x))); return (1 + (s @ x / len(x) >= x.mean() - 1e-15).sum()) / (B + 1)

def tests(R, rng):
    out = []
    for dc, r in R.groupby('corrected'):
        a = r.groupby('person')[['ari', 'ari_others', 'ari_separate', 'rho', 'rho_others']].mean(); W = r.pivot(index='person', columns='load', values='rho').values
        q0 = friedmanchisquare(*W.T).statistic; q = [friedmanchisquare(*np.array([rng.permutation(w) for w in W]).T).statistic for _ in range(9999)]
        # chance level of the adjusted Rand index under permuted region labels is zero in expectation
        out += [(dc, 'anatomy: ARI > 0', a.ari.mean(), signflip(a.ari.values, rng)), (dc, 'ARI own > ARI with other persons', (a.ari - a.ari_others).mean(), signflip((a.ari - a.ari_others).values, rng)),
                (dc, 'ARI own > ARI with separate blocks', (a.ari - a.ari_separate).mean(), signflip((a.ari - a.ari_separate).values, rng)),
                (dc, 'specificity: rho own > rho others', (a.rho - a.rho_others).mean(), signflip((a.rho - a.rho_others).values, rng)), (dc, 'load: Friedman Q', q0, (1 + sum(z >= q0 - 1e-12 for z in q)) / 10000)]
    return pd.DataFrame(out, columns=['corrected', 'test', 'effect', 'p'])

def run(nets, save=True):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(os.cpu_count()) as ex: R = pd.DataFrame([x for y in ex.map(one, [(v, nets, dc) for dc in (True, False) for v in nets]) for x in y])
    T = tests(R, np.random.default_rng(5))
    print(R.groupby(['corrected', 'load']).mean().drop(columns='person').round(3).to_string()); print(T.to_string())
    if save: R.to_csv('results/05_eeg_fnirs.csv', index=False, float_format='%.6f'); T.to_csv('results/05_tests.csv', index=False, float_format='%.6f')

def simulate(folder, ids):
    """noise with weak regional structure, saved in the published format; it only exercises the code"""
    rng = np.random.default_rng(0); order = [0, 2, 3, 2, 3, 0, 3, 0, 2]; T = 9 * 62 + 10
    for v in ids:
        for kind, fs, names, reg in (('EEG', 200, sum((x.split() for x in EEG.values()), []), E), ('NIRS', 10, sum((x.split() for x in NIRS.values()), []), N)):
            r = np.array([REGIONS.index(reg[c.lower()]) for c in names]); n = int(T * fs)
            src = np.cumsum(rng.normal(size=(n, 4)), 0) if kind == 'NIRS' else rng.normal(size=(n, 4))
            x = src[:, r] / src.std() + rng.normal(size=(n, len(r))); d = f'{folder}/VP{v:03d}-{kind}'; os.makedirs(d, exist_ok=True)
            if kind == 'EEG':
                for j in range(len(r)): x[:, j] = np.roll(src[:, r[j]], j % 7) + rng.normal(size=n)
            obj = lambda q: np.array(q, dtype=object)
            c = dict(clab=obj(names), fs=float(fs), x=x)
            cnt = c if kind == 'EEG' else dict(oxy=dict(c, clab=obj([q + 'oxy' for q in names])), deoxy=dict(c, x=-x, clab=obj([q + 'deoxy' for q in names])))
            y = np.array([[o == k for o in order] for k in (0, 2, 3)], float); suffix = 'session' if kind == 'EEG' else 'series'
            scipy.io.savemat(f'{d}/cnt_nback.mat', {'cnt_nback': cnt})
            scipy.io.savemat(f'{d}/mrk_nback.mat', {'mrk_nback': dict(time=np.array([1000. * (5 + 62 * i) for i in range(9)]), y=y, className=obj([f'{k}-back {suffix}' for k in (0, 2, 3)]))})

def pack(nets): np.savez_compressed('results/05_networks.npz', **{f'{v}_{k}': a for v, d in nets.items() for k, a in d.items()})

def unpack():
    z = np.load('results/05_networks.npz'); nets = {}
    for k in z.files: v, n = k.split('_', 1); nets.setdefault(int(v), {})[n] = z[k]
    return nets

if __name__ == '__main__':
    if sys.argv[1] == '--selftest':
        with tempfile.TemporaryDirectory() as t:
            simulate(t, range(1, 5)); run({v: person(t, v) for v in range(1, 5)}, False)
    elif sys.argv[1] == '--networks': run(unpack())
    else:
        nets = {v: person(sys.argv[1], v) for v in range(1, 27) if os.path.isdir(f'{sys.argv[1]}/VP{v:03d}-EEG')}
        print('persons', len(nets), 'share of epochs kept: min %.2f median %.2f' % (min(d['kept'] for d in nets.values()), np.median([d['kept'] for d in nets.values()]))); pack(nets); run(nets)
