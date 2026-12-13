#@title 2 · C-MAPSS: download, verify and prepare
# Raw NASA files are pinned by SHA-256, so every source below yields identical bytes.
CMAPSS_SHA = {
    'train_FD001.txt': '963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8',
    'train_FD002.txt': 'dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f',
    'train_FD003.txt': '2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2',
    'train_FD004.txt': '27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218',
    'test_FD001.txt': '3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851',
    'test_FD002.txt': 'de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02',
    'test_FD003.txt': '299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790',
    'test_FD004.txt': '1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5',
    'RUL_FD001.txt': 'a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca',
    'RUL_FD002.txt': 'c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b',
    'RUL_FD003.txt': 'df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb',
    'RUL_FD004.txt': '196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1',
}
NASA_ZIP = 'https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip'
CMAPSS_MIRRORS = [   # public copies at fixed commits; accepted only if the checksums match
    'https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/ffde9492639af9c02ef6ab6607f8029dc8302591/CMAPSSData/',
    'https://raw.githubusercontent.com/schwxd/LSTM-Keras-CMAPSS/c6c35773b82ab10795c2d71425d95673c56b486b/C-MAPSS-Data/',
]
# Window counts of the published study (training, validation, test engines); the rebuilt data must match them.
CMAPSS_EXPECTED = {'FD001': (15332, 2399, 100), 'FD002': (39424, 6795, 259), 'FD003': (18749, 3071, 100), 'FD004': (45594, 8434, 248)}

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()

def fetch(url, dest, timeout=60):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (dq-twin-bench)'})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest + '.part', 'wb') as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(dest + '.part', dest)

def unzip_all(zpath, out):
    """Extract a zip and any zip nested inside it."""
    with zipfile.ZipFile(zpath) as z:
        z.extractall(out)
    for inner in glob.glob(os.path.join(out, '**', '*.zip'), recursive=True):
        sub = inner[:-4] + '_unzipped'
        if not os.path.isdir(sub):
            with zipfile.ZipFile(inner) as z:
                z.extractall(sub)

def cmapss_ok(d):
    return all(os.path.exists(os.path.join(d, f)) and sha256(os.path.join(d, f)) == h for f, h in CMAPSS_SHA.items())

def get_cmapss_raw():
    d = os.path.join(RAW, 'cmapss'); os.makedirs(d, exist_ok=True)
    if cmapss_ok(d):
        return d
    try:                                                # 1) NASA repository
        log('downloading C-MAPSS from the NASA repository ...')
        zp = os.path.join(RAW, 'cmapss_nasa.zip'); fetch(NASA_ZIP, zp, timeout=120)
        ex = os.path.join(RAW, 'cmapss_nasa'); unzip_all(zp, ex)
        for f in CMAPSS_SHA:
            hits = glob.glob(os.path.join(ex, '**', f), recursive=True)
            if hits:
                shutil.copy(hits[0], os.path.join(d, f))
    except Exception as e:
        log('  NASA download did not work:', repr(e)[:120])
    for base in CMAPSS_MIRRORS:                         # 2) pinned mirrors
        if cmapss_ok(d):
            break
        log('trying mirror', base.split('/')[3] + '/' + base.split('/')[4])
        try:
            for f in CMAPSS_SHA:
                fetch(base + f, os.path.join(d, f))
        except Exception as e:
            log('  mirror failed:', repr(e)[:120])
    assert cmapss_ok(d), ('Could not obtain the C-MAPSS files. Download CMAPSSData.zip from the NASA Prognostics '
                          f'Data Repository and place the 12 txt files in {d}, then run this cell again.')
    return d

def windows(a, W):
    """(T, C) -> (T-W+1, W, C); a record shorter than W is padded by repeating its first reading."""
    if len(a) < W:
        a = np.vstack([np.repeat(a[:1], W - len(a), 0), a])
    return np.lib.stride_tricks.sliding_window_view(a, W, axis=0).transpose(0, 2, 1)

def prepare_cmapss(sub):
    out = os.path.join(ROOT, 'data', f'{sub}_w{CFG["window"]}_cap{CFG["rul_cap"]}.npz')
    if os.path.exists(out):
        return out
    from sklearn.cluster import KMeans
    d = get_cmapss_raw(); W, cap, keep = CFG['window'], CFG['rul_cap'], CFG['keep_sensors']
    cols = ['unit', 'cycle', 'op1', 'op2', 'op3'] + [f's{i}' for i in range(1, 22)]
    tr = pd.read_csv(os.path.join(d, f'train_{sub}.txt'), sep=r'\s+', header=None, names=cols)
    te = pd.read_csv(os.path.join(d, f'test_{sub}.txt'), sep=r'\s+', header=None, names=cols)
    rul = np.loadtxt(os.path.join(d, f'RUL_{sub}.txt'))
    ops = ['op1', 'op2', 'op3']
    if sub in ('FD002', 'FD004'):                       # six operating regimes -> standardise within regime
        km = KMeans(6, n_init=10, random_state=42).fit(tr[ops].values)
        tr['reg'], te['reg'] = km.predict(tr[ops].values), km.predict(te[ops].values)
    else:
        tr['reg'], te['reg'] = 0, 0
    mu, sd = tr.groupby('reg')[keep].mean(), tr.groupby('reg')[keep].std(ddof=0).replace(0, 1.0)
    z = lambda df: ((df[keep].values - mu.loc[df['reg']].values) / sd.loc[df['reg']].values).astype(np.float32)
    trn, ten = z(tr), z(te)
    units = np.array(sorted(tr['unit'].unique()))
    n_val = int(CFG['val_fraction'] * len(units))
    val_units = set(np.random.default_rng(CFG['split_seed']).permutation(units)[:n_val].tolist())
    P = {k: [] for k in ['Xtr', 'ytr', 'Xva', 'yva']}
    for u, idx in tr.groupby('unit').indices.items():   # engines stay whole in one split
        T = len(idx); y = np.minimum(T - 1 - np.arange(T), cap)[W - 1:].astype(np.float32)
        s = 'va' if u in val_units else 'tr'
        P['X' + s].append(windows(trn[idx], W)); P['y' + s].append(y)
    Xte = np.stack([windows(ten[idx], W)[-1] for u, idx in te.groupby('unit').indices.items()])
    arr = {k: np.concatenate(v) for k, v in P.items()}
    arr.update(Xte=Xte, yte=np.minimum(rul, cap).astype(np.float32), te_ids=np.array(sorted(te['unit'].unique())))
    got = (len(arr['Xtr']), len(arr['Xva']), len(arr['Xte']))
    assert got == CMAPSS_EXPECTED[sub], f'{sub}: window counts {got} differ from the published study {CMAPSS_EXPECTED[sub]}'
    save_npz(out, **{k: np.ascontiguousarray(v) for k, v in arr.items()})
    save_json(dict(sensors=keep, regimes=int(mu.shape[0]), validation_engines=sorted(int(u) for u in val_units),
                   mean={str(r): mu.loc[r].round(6).tolist() for r in mu.index},
                   std_physical_units={str(r): sd.loc[r].round(6).tolist() for r in sd.index}),
              os.path.join(ROOT, 'results', f'normalisation_{sub}.json'))
    return out

DATA = {}        # name -> dict(Xtr, ytr, Xva, yva, Xte, yte)
for sub in CFG['cmapss_subsets']:
    z = np.load(prepare_cmapss(sub))
    DATA[sub] = {k: z[k] for k in ['Xtr', 'ytr', 'Xva', 'yva', 'Xte', 'yte']}
    log(sub, '| train', DATA[sub]['Xtr'].shape, '| validation', len(DATA[sub]['Xva']), '| test engines', len(DATA[sub]['Xte']),
        '| test engines with RUL <= 30:', int((DATA[sub]['yte'] <= CFG['decision_tau']).sum()))
