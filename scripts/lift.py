"""MarsMV4: independent quaternion fit, random lift signs, and paired timing tests."""
import csv
import sys
from pathlib import Path

import numpy as np
from horizon_fit import read, N, TOTAL, rollout

GROUP = [0, 1, 1, 2, 2, 2]
BUDGET = 2389
STEPS = np.arange(4, 10)


def table(name, header, rows):
    with (ROOT / ('lift_' + name + '.csv')).open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header.split(','))
        w.writerows(rows)


def sandwich(q, x):
    """Vector part of q(0,x)q*, homogeneous also for nonunit q."""
    w, v = q[..., :1], q[..., 1:]
    return ((w*w - (v*v).sum(-1, keepdims=True))*x +
            2*((x*v).sum(-1, keepdims=True)*v + w*np.cross(v, x)))


def quaternion_fit():
    # Independent of the rotation SVD. Polarize the quadratic correlation
    # objective on R^4, then take its leading eigenvector on S^3.
    C = np.zeros((3, 24, 3, 3))
    for i in range(N):
        _, e = read(ROOT, i, 'early')
        _, z = read(ROOT, i, 'train')
        a = np.concatenate([e, z])
        d = (a[:, 1:, :, 1:] - a[:, :1, :, 1:]).reshape(7, -1, 24, 3)
        for t, g in enumerate(GROUP):
            C[g] += np.einsum('nha,nhb->hab', d[t], d[t+1])

    def obj(q):
        return (C*sandwich(q, np.eye(3))).sum((-1, -2))

    K = np.empty((3, 24, 4, 4))
    for i, a in enumerate(np.eye(4)):
        for j, b in enumerate(np.eye(4)):
            K[..., i, j] = (obj(a+b)-obj(a-b))/4
    lam, vec = np.linalg.eigh(K)
    gap = (lam[..., -1] - lam[..., -2]) / np.linalg.norm(K, axis=(-1, -2))
    assert gap.min() > 1e-10
    return vec[..., -1], gap.min()


def predict():
    q, gap = quaternion_fit()
    pack = np.load(ROOT/'operators.npz')
    names = list(pack['names'])
    W = pack['W']
    T = pack['T'][names.index('rotation')]
    ref = np.load(ROOT/'locked.npy')
    rng = np.random.default_rng(30122026)
    out = []
    peak = np.zeros(3)
    flips = 0
    for i in range(N, TOTAL):
        sq, e = read(ROOT, i, 'early')
        x = e[0]
        ok = x[1:, :, 0].argmax(1) == x[0, :, 0].argmax()
        if not ok.any():
            continue
        d = (x[1:] - x[:1])[ok]
        clean = rollout(x[:1], sq, W)[:, 0, :, 0]
        state = np.stack([d, d])
        curves = []
        for t, g in enumerate(GROUP):
            sign = rng.choice([-1, 1], (24, 1))
            flips += (sign < 0).sum()
            pair = np.stack([q[g], q[g]*sign])[:, None, None]
            score = state @ W[t, :73, 0]
            spin = sandwich(pair, state[..., 1:].reshape(*state.shape[:-1], 24, 3))
            state[..., 0] = score
            state[..., 1:] = spin.reshape(*state.shape[:-1], 72)
            assert np.array_equal(state[0], state[1])
            diff = abs(state[0] - d @ T[t])
            peak[:2] = np.maximum(peak[:2], [diff[..., 1:].max(), diff[..., 0].max()])
            y = clean[t] + score[0]
            j = clean[t].argmax()
            lead = y[:, j].copy()
            y[:, j] = -np.inf
            curves.append(y.max(1)-lead)
        trace = np.stack(curves, axis=1)
        time = np.where(trace > 0, STEPS, 10).min(1)
        out.append(np.column_stack([np.full(sum(ok), i), np.where(ok)[0], time, trace.max(1)]))
    a = np.vstack(out)
    k = names.index('rotation')
    assert np.array_equal(a[:, :2], ref[:, :2])
    assert np.array_equal(a[:, 2], ref[:, 2+k])
    risk = ref[:, 2+len(names)+k]
    peak[2] = abs(a[:, 3]-risk).max()
    order = lambda z: np.argsort(-z, kind='stable')[:BUDGET]
    assert set(order(a[:, 3])) == set(order(risk))
    assert peak.max() < 1e-9
    np.save(ROOT/'lift_locked.npy', a)
    table('parity', 'eligible,negative_signs,min_relative_eigengap,max_spin_error,max_score_error,max_risk_error,sign_mismatches,time_mismatches,alert_swaps',
          [[len(a), flips, gap, *peak, 0, 0, 0]])


def score():
    a = np.load(ROOT/'lift_locked.npy')
    ids, axis = a[:, :2].astype(int).T
    ix = 12*(ids-N)+axis
    early = np.loadtxt(ROOT/'early.csv', delimiter=',', usecols=range(7))[N*12:]
    assert np.array_equal(ix, np.flatnonzero(early[:, 5] == early[:, 6]))
    raw = np.loadtxt(ROOT/'test.csv', delimiter=',').reshape(-1, 6, 12, 7)
    raw = raw.transpose(0, 2, 1, 3).reshape(-1, 6, 7)[ix]
    assert np.array_equal(raw[:, 0, :4], early[ix, :4])
    assert (raw[:, :, :4] == raw[:, :1, :4]).all()
    y = np.where(raw[:, :, 5] != raw[:, :, 6], STEPS, 10).min(1)
    base = np.loadtxt(ROOT/'predictions.csv', delimiter=',', skiprows=1)
    assert np.array_equal(base[:, :4], early[ix, :4])
    m = np.load(ROOT/'locked.npy')
    assert np.array_equal(m[:, :2], a[:, :2])
    names = list(np.load(ROOT/'operators.npz')['names'])
    methods = {'lift': (a[:, 2], a[:, 3])}
    for name in ['rotation', 'open', 'block', 'dense', 'segments', 'keep1']:
        j = names.index(name)
        methods[name] = (m[:, 2+j], m[:, 2+len(names)+j])
    p = base[:, 12:18]
    methods['classifier'] = (4+p.argmax(1), p.max(1))
    hits, rows, detail = {}, [], []
    for name, (time, risk) in methods.items():
        alert = np.zeros(len(y), bool)
        alert[np.argsort(-risk, kind='stable')[:BUDGET]] = True
        assert (time[alert] < 10).all()
        hit = alert & (y == time)
        hits[name] = hit
        if name in ('lift', 'classifier'):
            for t in STEPS:
                detail.append([name, t, sum(y == t), sum(alert & (y == t)),
                               sum(alert & (time == t)), sum(hit & (y == t)),
                               sum(alert & (y == t) & (methods['classifier'][0] == t))])
        rows.append([name, len(y), sum(y < 10), BUDGET, hit.sum(),
                     sum(alert & (y == 10)), sum(alert & (y < 10) & ~hit)])
    # Post hoc diagnostic: identical selected trials and counts of each time.
    # Maximize the sum of classifier probabilities subject to those quotas.
    from scipy.optimize import linear_sum_assignment
    take = np.argsort(-a[:, 3], kind='stable')[:BUDGET]
    slots = np.sort(a[take, 2].astype(int))
    row, col = linear_sum_assignment(-p[take][:, slots-4])
    assert np.array_equal(row, np.arange(BUDGET))
    assigned = slots[col]
    counts = []
    for t in STEPS:
        chosen = y[take] == t
        quota = sum(slots == t)
        counts.append([t, quota, sum(chosen), sum(chosen & (a[take, 2] == t)),
                       sum(chosen & (assigned == t)), sum(chosen)*quota/BUDGET])
    table('quota', 'step,quota,events_in_alerts,lift,classifier,shuffle_expectation', counts)
    assert np.array_equal(hits['lift'], hits['rotation'])
    table('timing', 'ranker,step,events,selected_events,called,hits,classifier_time_hits', detail)
    table('scores', 'method,eligible,events,alerts,exact,no_event,wrong_step', rows)
    count = lambda x: np.bincount(ids-N, weights=x, minlength=TOTAL-N).astype(int)
    board = np.column_stack([np.arange(N, TOTAL), count(y < 10), *map(count, hits.values())])
    table('boards', 'board,events,'+','.join(hits), board)
    draws = np.random.default_rng(1701).integers(0, TOTAL-N, (3000, TOTAL-N))
    denom = board[:, 1][draws].sum(1)
    pairs = []
    for name, hit in hits.items():
        delta = count(hits['lift'].astype(int)-hit)
        ci = np.percentile(100*delta[draws].sum(1)/denom, [2.5, 97.5])
        pairs.append([name, delta.sum(), 100*delta.sum()/sum(y < 10), *ci])
    table('pairs', 'lift_minus,delta_hits,delta_pp,lo,hi', pairs)


if __name__ == '__main__':
    ROOT = Path(sys.argv[1])
    {'predict': predict, 'score': score}[sys.argv[2]]()
