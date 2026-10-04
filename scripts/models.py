"""M1 (calibration-free CNN + offset) and M2 (paired-difference CNN), ANALYSIS_PLAN §4.
  python models.py train m1|m2
"""
import sys, glob, numpy as np, scipy.signal as ss, torch, torch.nn as nn

torch.set_num_threads(16); torch.manual_seed(0)
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')   # GPU if available (gpu-torch env), else CPU
B_, A_ = ss.butter(2, [.5, 10], 'band', fs=100)


def prep(X):
    """X (n, 1000) raw PPG at 100 Hz -> (n, 3, 1000) z-scored PPG + derivatives, and HR (n,)."""
    f = ss.filtfilt(B_, A_, X, axis=1)
    hr = np.array([len(ss.find_peaks(r, distance=33, prominence=np.std(r) * .5)[0]) * 6.0 for r in f])
    z = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)
    d1 = np.gradient(f, axis=1); d2 = np.gradient(d1, axis=1)
    return np.stack([z(f), z(d1), z(d2)], 1).astype(np.float32), ((hr - 70) / 20).astype(np.float32)


class Block(nn.Module):
    def __init__(s, ci, co):
        super().__init__()
        s.c = nn.Sequential(nn.Conv1d(ci, co, 7, 2, 3), nn.BatchNorm1d(co), nn.ReLU(), nn.Conv1d(co, co, 7, 1, 3), nn.BatchNorm1d(co))
        s.sk = nn.Conv1d(ci, co, 1, 2)
    def forward(s, x): return torch.relu(s.c(x) + s.sk(x))


class Enc(nn.Module):
    def __init__(s):
        super().__init__()
        s.net = nn.Sequential(nn.Conv1d(3, 32, 7, 2, 3), nn.ReLU(), Block(32, 32), Block(32, 32), Block(32, 64), Block(64, 64), nn.AdaptiveAvgPool1d(1))
    def forward(s, x, hr): return torch.cat([s.net(x).flatten(1), hr[:, None]], 1)


class M1(nn.Module):
    def __init__(s):
        super().__init__(); s.e = Enc(); s.h = nn.Sequential(nn.Linear(65, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x, hr): return s.h(s.e(x, hr)).squeeze(1) * 20 + 110


class M2(nn.Module):
    def __init__(s):
        super().__init__(); s.e = Enc(); s.h = nn.Sequential(nn.Linear(65 * 3, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, xc, hc, xt, ht):
        a, b = s.e(xc, hc), s.e(xt, ht)
        return s.h(torch.cat([a, b, b - a], 1)).squeeze(1) * 20


def load_dev(ddir='results/full/dev'):
    D = {'train': [], 'val': []}
    for f in sorted(glob.glob(f'{ddir}/*.npz')):
        z = np.load(f); D[str(z['split'])].append((z['X'], z['y'], z['t']))
    out = {}
    for k, L in D.items():
        X = np.concatenate([l[0] for l in L]); y = np.concatenate([l[1] for l in L]); t = np.concatenate([l[2] for l in L])
        cid = np.concatenate([np.full(len(l[1]), i) for i, l in enumerate(L)])
        x, hr = prep(X); out[k] = (torch.tensor(x), torch.tensor(hr), torch.tensor(y), t, cid)
    return out


def pairs(t, cid, rng, n):
    """Random within-case pairs separated by <= 120 min."""
    idx = rng.integers(0, len(t), n * 2); out = []
    by = {c: np.where(cid == c)[0] for c in np.unique(cid)}
    for i in idx:
        cand = by[cid[i]]; cand = cand[np.abs(t[cand] - t[i]) <= 7200]
        out.append((i, rng.choice(cand)))
        if len(out) == n: break
    return np.array(out)


def train(kind, epochs=15, bs=256, ddir='results/full/dev', tag=''):
    D = load_dev(ddir); xtr, htr, ytr, ttr, ctr = D['train']; xv, hv, yv, tv, cv = D['val']
    xtr, htr, ytr, xv, hv, yv = (a.to(DEV) for a in (xtr, htr, ytr, xv, hv, yv))
    print(f'device: {DEV}', flush=True)
    print(f'train windows {len(ytr)}, val windows {len(yv)}', flush=True)
    m = (M1() if kind == 'm1' else M2()).to(DEV); opt = torch.optim.AdamW(m.parameters(), 1e-3); lossf = nn.HuberLoss(delta=10)
    rng = np.random.default_rng(0); best = 1e9
    pv = pairs(tv, cv, np.random.default_rng(99), len(yv))
    for ep in range(epochs):
        m.train()
        P = pairs(ttr, ctr, rng, len(ytr)) if kind == 'm2' else rng.permutation(len(ytr))
        for s in range(0, len(P), bs):
            b = torch.as_tensor(P[s:s + bs], device=DEV)
            if kind == 'm1':
                loss = lossf(m(xtr[b], htr[b]), ytr[b])
            else:
                i, j = b[:, 0], b[:, 1]; loss = lossf(m(xtr[i], htr[i], xtr[j], htr[j]), ytr[j] - ytr[i])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            if kind == 'm1':
                pr = torch.cat([m(xv[s:s + 1024], hv[s:s + 1024]) for s in range(0, len(yv), 1024)]); mae = (pr - yv).abs().mean().item()
            else:
                i, j = torch.as_tensor(pv[:, 0], device=DEV), torch.as_tensor(pv[:, 1], device=DEV)
                pr = torch.cat([m(xv[i[s:s + 1024]], hv[i[s:s + 1024]], xv[j[s:s + 1024]], hv[j[s:s + 1024]]) for s in range(0, len(i), 1024)])
                mae = (pr - (yv[j] - yv[i])).abs().mean().item()
                base = (yv[j] - yv[i]).abs().mean().item()
        print(f'{kind} epoch {ep} val MAE {mae:.2f}' + (f' (no-change baseline {base:.2f})' if kind == 'm2' else f' (mean-predictor {(yv - ytr.mean()).abs().mean():.2f})'), flush=True)
        if mae < best:
            best = mae; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f'results/full/{kind}{tag}.pt')   # CPU-loadable
    print('best', best)


if __name__ == '__main__':
    # python models.py train m2 [data_dir tag]   e.g. train m2 results/full/dev_map _map
    train(sys.argv[2], ddir=sys.argv[3] if len(sys.argv) > 3 else 'results/full/dev', tag=sys.argv[4] if len(sys.argv) > 4 else '')
