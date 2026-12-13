#@title 3 · Second dataset: lithium-ion cells cycled to end of life (real laboratory data)
# Severson et al., Nature Energy 4 (2019) 383-391: 124 commercial LFP cells cycled to 80% capacity.
# Each cycle gives seven measured channels. End of life is the first cycle below 0.88 Ah.
# The benchmark uses the last 250 cycles of every cell, which is close to the length of a C-MAPSS run.
BATT_FILES = {   # file id on data.matr.io -> local name
    'MATR_batch_20170512.mat': '5c86c0b5fa2ede00015ddf66',
    'MATR_batch_20170630.mat': '5c86bf13fa2ede00015ddd82',
    'MATR_batch_20180412.mat': '5c86bd64fa2ede00015ddbb2',
}
BATT_URL = 'https://data.matr.io/1/api/v1/file/{}/download'
BATT_MANUAL = os.path.join(ROOT, 'manual_battery')     # put the three .mat files here if the download fails
# Cells left out, following the original study: runs split across two batches and cells with faulty channels.
BATT_DROP = {'0512': [0, 1, 2, 3, 4], '0630': [7, 8, 9, 15, 16], '0412': [2, 23, 32, 37, 42, 43]}
BATT_CH = ['QDischarge', 'QCharge', 'IR', 'Tavg', 'Tmin', 'Tmax', 'chargetime']

def battery_files():
    os.makedirs(BATT_MANUAL, exist_ok=True)
    d = os.path.join(RAW, 'battery'); os.makedirs(d, exist_ok=True)
    found = glob.glob(os.path.join(BATT_MANUAL, '*.mat')) + glob.glob(os.path.join(d, '*.mat'))
    def have(tag):
        return [f for f in found if tag in os.path.basename(f).replace('-', '')]
    for name, fid in BATT_FILES.items():
        tag = name[-8:-4]
        if not have(tag):
            log('downloading', name, '(about 3 GB) ...')
            fetch(BATT_URL.format(fid), os.path.join(d, name), timeout=300)
            if os.path.getsize(os.path.join(d, name)) < 5e7:             # an error page instead of the data
                os.remove(os.path.join(d, name)); raise IOError(f'download of {name} returned no data')
            found.append(os.path.join(d, name))
    return {name[-8:-4]: have(name[-8:-4])[0] for name in BATT_FILES}

def read_battery_summaries(path):
    """Per-cycle summary of every cell in one MATLAB v7.3 batch file -> list of (n_cycles, 7) arrays (None if unusable)."""
    import h5py
    cells = []
    with h5py.File(path, 'r') as f:
        summ = f['batch']['summary']
        for i in range(summ.shape[0]):
            g = f[summ[i, 0]]
            try:
                a = np.stack([np.asarray(g[k], dtype=np.float64).ravel() for k in BATT_CH], 1)
            except Exception:
                a = None
            cells.append(a)
    return cells

def clean_cell(a, eol_cap, last):
    """Cut at end of life, remove isolated spikes, keep the last `last` cycles. Returns (X, rul) or None."""
    if a is None or len(a) < 100:
        return None
    a = a[1:].copy()                                     # the first logged cycle is a conditioning cycle
    df = pd.DataFrame(a).replace([np.inf, -np.inf], np.nan)
    df[df[0] <= 0.1] = np.nan                            # rows without a valid discharge capacity
    df = df.ffill().bfill()
    med = df.rolling(7, center=True, min_periods=1).median()
    dev = (df - med).abs()
    scale = 1.4826 * dev.median() + 1e-9
    df = df.where(dev <= 6 * scale, med)                 # despike
    q = df[0].rolling(5, center=True, min_periods=1).median().values
    below = np.where((q < eol_cap) & (np.arange(len(q)) > 50))[0]
    if len(below) == 0:
        return None                                      # never reached end of life in this file
    eol = int(below[0])
    X = df.values[:eol + 1]
    rul = (eol - np.arange(eol + 1)).astype(np.float32)
    if len(X) < CFG['window'] + 30:
        return None
    return X[-last:].astype(np.float32), rul[-last:]

def prepare_battery():
    out = os.path.join(ROOT, 'data', f'BATT_w{CFG["window"]}_cap{CFG["rul_cap"]}.npz')
    if os.path.exists(out):
        return out
    B, W, cap = CFG['battery'], CFG['window'], CFG['rul_cap']
    cells = []
    for tag, path in sorted(battery_files().items()):
        raw = read_battery_summaries(path)
        kept = 0
        for i, a in enumerate(raw):
            if i in BATT_DROP.get(tag, []):
                continue
            c = clean_cell(a, B['eol_capacity'], B['last_cycles'])
            if c is not None:
                cells.append((f'{tag}_c{i}',) + c); kept += 1
        log(f'  batch {tag}: {len(raw)} cells in file, {kept} usable')
    assert len(cells) >= 30, f'only {len(cells)} usable cells were found'
    rng = np.random.default_rng(CFG['split_seed'])
    order = rng.permutation(len(cells))
    n_te, n_va = int(round(B['test_fraction'] * len(cells))), int(round(B['val_fraction'] * len(cells)))
    part = {'te': order[:n_te], 'va': order[n_te:n_te + n_va], 'tr': order[n_te + n_va:]}
    Xall = np.concatenate([cells[i][1] for i in part['tr']])
    mu, sd = Xall.mean(0), Xall.std(0) + 1e-8
    P = {k: [] for k in ['Xtr', 'ytr', 'Xva', 'yva', 'Xte', 'yte']}
    for s, idxs in part.items():
        for i in idxs:
            _, X, rul = cells[i]
            Xw = windows(((X - mu) / sd).astype(np.float32), W); y = np.minimum(rul, cap)[W - 1:]
            if s == 'te':                                # a few random truncation points per test cell
                pick = np.sort(rng.choice(len(Xw), min(B['test_windows_per_cell'], len(Xw)), replace=False))
                Xw, y = Xw[pick], y[pick]
            P['X' + s].append(Xw); P['y' + s].append(y.astype(np.float32))
    save_npz(out, **{k: np.ascontiguousarray(np.concatenate(v)) for k, v in P.items()})
    save_json(dict(channels=BATT_CH, cells=len(cells), train_cells=len(part['tr']), validation_cells=len(part['va']),
                   test_cells=len(part['te']), mean=mu.round(6).tolist(), std_physical_units=sd.round(6).tolist(),
                   test_cell_ids=[cells[i][0] for i in part['te']]), os.path.join(ROOT, 'results', 'normalisation_BATT.json'))
    return out

BATT_OK = False
if CFG['use_battery']:
    try:
        z = np.load(prepare_battery())
        DATA['BATT'] = {k: z[k] for k in ['Xtr', 'ytr', 'Xva', 'yva', 'Xte', 'yte']}
        BATT_OK = True
        log('BATT | train', DATA['BATT']['Xtr'].shape, '| validation', len(DATA['BATT']['Xva']), '| test windows', len(DATA['BATT']['Xte']),
            '| test windows with RUL <= 30:', int((DATA['BATT']['yte'] <= CFG['decision_tau']).sum()))
    except Exception as e:
        log('BATTERY DATASET NOT AVAILABLE:', repr(e)[:300])
        log('The rest of the notebook runs without it. To add it later, download the three files named')
        log('"..._batchdata_updated_struct_errorcorrect.mat" (2017-05-12, 2017-06-30, 2018-04-12) from https://data.matr.io/1/')
        log('into', BATT_MANUAL, 'and run all again.')
DATASETS = list(DATA)
log('datasets in this run:', DATASETS)
