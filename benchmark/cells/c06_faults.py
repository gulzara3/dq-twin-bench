#@title 6 · Fault operators: twelve faults at five severities
# All operators act on normalised windows X of shape (N, W, C) and return a corrupted copy.
# Experiment A uses the definitions of the published study: offsets and ramps are positive, and the
# channels hit by a fault are drawn once per realisation.
# Experiment B controls three things that those definitions leave open: the size of the disturbance,
# the number of channels and its direction relative to the degradation trend of each channel.
FAULTS = ['gaussian_noise', 'nongaussian_noise', 'bias_offset', 'drift', 'missing_mcar', 'missing_mar', 'missing_mnar',
          'sensor_dropout', 'timestamp_jitter', 'channel_desync', 'sampling_reduction', 'concept_drift']
VALUE_FAULTS = FAULTS[:4]
DIRECTIONS = ['toward_failure', 'away_from_failure', 'mixed']          # used by Experiment B for bias and drift
SEV = {   # level 1 ... level 5
    'gaussian_noise':     dict(sigma=[0.05, 0.10, 0.25, 0.50, 1.00]),                      # all channels
    'nongaussian_noise':  dict(scale=[0.05, 0.10, 0.20, 0.35, 0.60]),                      # Student-t, 3 degrees of freedom, all channels
    'bias_offset':        dict(offset=[0.10, 0.25, 0.50, 1.00, 2.00], frac=[0.07, 0.14, 0.21, 0.36, 0.50]),
    'drift':              dict(end=[0.10, 0.20, 0.50, 1.00, 2.00]),                        # ramp value at the window end, all channels
    'missing_mcar':       dict(rate=[0.05, 0.10, 0.20, 0.35, 0.50]),                       # the three mechanisms share one rate grid
    'missing_mar':        dict(rate=[0.05, 0.10, 0.20, 0.35, 0.50]),
    'missing_mnar':       dict(rate=[0.05, 0.10, 0.20, 0.35, 0.50]),
    'sensor_dropout':     dict(frac=[0.07, 0.14, 0.21, 0.36, 0.50]),
    'timestamp_jitter':   dict(swaps=[1, 2, 4, 8, 12]),
    'channel_desync':     dict(frac=[0.07, 0.14, 0.21, 0.36, 0.50], lag=[1, 2, 3, 4, 6]),
    'sampling_reduction': dict(factor=[2, 3, 4, 6, 10]),
    'concept_drift':      dict(gain=[1.05, 1.10, 1.25, 1.50, 2.00], offset=[0.05, 0.10, 0.25, 0.50, 1.00]),
}

def trend_signs(D):
    """+1 if a channel rises as the unit approaches failure, -1 if it falls (training data, window-final reading)."""
    m = D['ytr'] < CFG['rul_cap']
    x, y = D['Xtr'][m][:, -1, :].astype(np.float64), -D['ytr'][m].astype(np.float64)
    c = ((x - x.mean(0)) * (y - y.mean())[:, None]).mean(0)
    return np.where(c >= 0, 1.0, -1.0).astype(np.float32)

TREND = {ds: trend_signs(DATA[ds]) for ds in DATASETS}
save_json({ds: TREND[ds].astype(int).tolist() for ds in DATASETS}, os.path.join(ROOT, 'results', 'channel_trend_signs.json'))

def n_channels(frac, C):
    return int(min(C, max(1, round(frac * C))))

def pick(rng, C, k):
    return np.sort(rng.choice(C, k, replace=False))

def forward_fill(X, miss):
    """Replace missing entries by the last observed value of the same channel. If nothing was observed earlier
    in the window, the channel mean (zero in normalised units) is used."""
    t = np.arange(X.shape[1])[None, :, None]
    last = np.maximum.accumulate(np.where(miss, -1, t), axis=1)
    out = np.take_along_axis(X, np.maximum(last, 0), axis=1)
    out[last < 0] = 0.0
    return out

def ramp(W):
    return (np.arange(W, dtype=np.float32) / (W - 1))[None, :, None]

def value_fault(X, fault, size, k, rng, matched=False, direction='up', trend=None):
    """Value fault on k channels. With matched=True, `size` is the RMS of the disturbance over the window.
    direction: 'up' (positive), 'toward_failure', 'away_from_failure' or 'mixed' (random sign per channel)."""
    N, W, C = X.shape
    ch = pick(rng, C, k)
    rnd = rng.choice([-1.0, 1.0], size=k).astype(np.float32)
    sign = {'up': np.ones(k, np.float32), 'mixed': rnd,
            'toward_failure': None if trend is None else trend[ch], 'away_from_failure': None if trend is None else -trend[ch]}[direction]
    Xc = X.copy()
    if fault == 'gaussian_noise':
        Xc[:, :, ch] += size * rng.standard_normal((N, W, k), dtype=np.float32)
    elif fault == 'nongaussian_noise':
        s = size / math.sqrt(3.0) if matched else size                  # a t(3) variable has variance 3
        Xc[:, :, ch] += (s * rng.standard_t(3, (N, W, k))).astype(np.float32)
    elif fault == 'bias_offset':
        Xc[:, :, ch] += size * sign
    elif fault == 'drift':
        r = ramp(W)
        a = size / float(np.sqrt((r ** 2).mean())) if matched else size
        Xc[:, :, ch] += a * r * sign
    else:
        raise ValueError(fault)
    return Xc

def inject(X, fault, level, rng):
    """Fault `fault` at severity `level` (1 to 5) on windows X (N, W, C)."""
    N, W, C = X.shape
    P = {k: v[level - 1] for k, v in SEV[fault].items()}
    if fault == 'gaussian_noise':
        return value_fault(X, fault, P['sigma'], C, rng)
    if fault == 'nongaussian_noise':
        return value_fault(X, fault, P['scale'], C, rng)
    if fault == 'bias_offset':
        return value_fault(X, fault, P['offset'], n_channels(P['frac'], C), rng)
    if fault == 'drift':
        return value_fault(X, fault, P['end'], C, rng)
    if fault == 'missing_mcar':                                         # deletion unrelated to any value
        return forward_fill(X, rng.random(X.shape) < P['rate'])
    if fault == 'missing_mar':                                          # deletion decided by an observed reference channel
        ref = int(rng.integers(C))
        miss = np.repeat(X[:, :, [ref]] > np.quantile(X[:, :, ref], 1 - P['rate']), C, axis=2)
        miss[:, :, ref] = False
        return forward_fill(X, miss)
    if fault == 'missing_mnar':                                         # deletion decided by the lost value itself: readings above a threshold
        return forward_fill(X, X > np.quantile(X, 1 - P['rate'], axis=(0, 1), keepdims=True))
    if fault == 'sensor_dropout':
        Xc = X.copy(); Xc[:, :, pick(rng, C, n_channels(P['frac'], C))] = 0.0
        return Xc
    if fault == 'timestamp_jitter':
        Xc = X.copy(); rows = np.arange(N)
        for _ in range(P['swaps']):
            p = rng.integers(0, W - 1, N)
            a, b = Xc[rows, p].copy(), Xc[rows, p + 1].copy()
            Xc[rows, p], Xc[rows, p + 1] = b, a
        return Xc
    if fault == 'channel_desync':
        Xc = X.copy(); ch = pick(rng, C, n_channels(P['frac'], C))
        idx = np.maximum(np.arange(W) - P['lag'], 0)                     # delayed channels, edge value held
        Xc[:, :, ch] = X[:, idx][:, :, ch]
        return Xc
    if fault == 'sampling_reduction':
        idx = (np.arange(W) // P['factor']) * P['factor']                # keep every m-th sample and hold it
        return X[:, idx].copy()
    if fault == 'concept_drift':
        return (P['gain'] * X + P['offset']).astype(np.float32)
    raise ValueError(fault)

def fault_rng(ds, exp, fault, a, b, inj_seed, c=0):
    """Random generator of one realisation. It does not depend on the order of execution, so a resumed run
    reproduces the same corrupted inputs, and all models see identical inputs (paired design)."""
    return np.random.default_rng([20260, DATASETS.index(ds), {'main': 0, 'matched': 1}[exp], FAULTS.index(fault), int(a), int(b), int(c), int(inj_seed)])

def pert_rms(X, Xc):
    return float(np.sqrt(np.mean((Xc - X) ** 2)))

# Self-test, and the size of every fault on a common scale (RMS change of the input, normalised units)
_ds = DATASETS[0]; _X = DATA[_ds]['Xte']
_tab = pd.DataFrame({f: [pert_rms(_X, inject(_X, f, l, fault_rng(_ds, 'main', f, l, 0, 0))) for l in CFG['severities']]
                     for f in FAULTS}, index=[f'level {l}' for l in CFG['severities']]).T
for f in FAULTS:
    a = inject(_X, f, 3, fault_rng(_ds, 'main', f, 3, 0, 0)); b = inject(_X, f, 3, fault_rng(_ds, 'main', f, 3, 0, 0))
    assert a.shape == _X.shape and a.dtype == np.float32 and np.isfinite(a).all() and np.array_equal(a, b), f
for f in ['gaussian_noise', 'bias_offset', 'drift']:                     # matched mode really gives the requested RMS
    for k in (1, _X.shape[2]):
        for d in DIRECTIONS:
            c = value_fault(_X, f, 0.25, k, np.random.default_rng(1), matched=True, direction=d, trend=TREND[_ds])
            got = float(np.sqrt(((c - _X) ** 2).sum() / (_X.shape[0] * _X.shape[1] * k)))
            assert abs(got - 0.25) < 0.02, (f, k, d, got)
_Xm = _X + 1e-3 * np.random.default_rng(0).standard_normal(_X.shape).astype(np.float32)        # no ties
for p in SEV['missing_mnar']['rate']:                                    # the deletion rate equals the nominal rate
    assert abs(float((_Xm > np.quantile(_Xm, 1 - p, axis=(0, 1), keepdims=True)).mean()) - p) < 0.01, p
log('fault operators passed the self-test')
log('channels that rise towards failure:', {ds: int((TREND[ds] > 0).sum()) for ds in DATASETS}, 'of', {ds: len(TREND[ds]) for ds in DATASETS})
print('RMS change of the input by fault and level on', _ds); print(_tab.round(3).to_string())
