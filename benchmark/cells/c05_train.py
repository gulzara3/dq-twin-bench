#@title 5 · Training, Monte Carlo dropout and split-conformal calibration
# Scenario 'clean' is the published protocol. Scenario 'noise0.10' (and so on) adds a fixed Gaussian
# measurement noise of that size to the training, calibration and test records, so that the models are
# built and calibrated on noisy history and the injected faults come on top of it.
def scen_sigma(scen):
    return 0.0 if scen == 'clean' else float(scen.replace('noise', ''))

_SCEN_CACHE = {}
def scenario_data(ds, scen):
    key = (ds, scen)
    if key not in _SCEN_CACHE:
        D, s = DATA[ds], scen_sigma(scen)
        out = dict(D)
        if s > 0:
            for j, k in enumerate(['Xtr', 'Xva', 'Xte']):
                g = np.random.default_rng([977, DATASETS.index(ds), int(round(s * 1000)), j])
                out[k] = (D[k] + s * g.standard_normal(D[k].shape, dtype=np.float32)).astype(np.float32)
        _SCEN_CACHE[key] = out
    return _SCEN_CACHE[key]

@torch.no_grad()
def predict(model, X, bs=8192):
    model.eval()
    return torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)]) * CFG['rul_cap']

@torch.no_grad()
def mc_predict(model, X, seed, passes=None, bs=1024):
    """Mean and standard deviation of `passes` stochastic forward passes, in cycles."""
    passes = passes or CFG['mc_passes']
    model.train()                                       # dropout on; the models have no batch normalisation
    torch.manual_seed(int(seed) % (2 ** 31))
    mu, sd = [], []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        p = model(xb.repeat(passes, 1, 1)).view(passes, len(xb)) * CFG['rul_cap']
        mu.append(p.mean(0)); sd.append(p.std(0))
    return torch.cat(mu), torch.cat(sd).clamp_min(1e-6)

def conformal_q(y, mu, sd, alpha):
    r = np.sort(np.abs(y - mu) / sd); n = len(r)
    return float(r[min(int(math.ceil((n + 1) * (1 - alpha))), n) - 1])

def model_paths(ds, scen, arch, seed):
    d = os.path.join(ROOT, 'models', ds, scen); os.makedirs(d, exist_ok=True)
    return os.path.join(d, f'{arch}_seed{seed}.pt'), os.path.join(d, f'{arch}_seed{seed}.json')

def train_model(ds, scen, arch, seed):
    """Train one model, or load it from Drive if it is already there. Returns (model, meta)."""
    pt, js = model_paths(ds, scen, arch, seed)
    D = scenario_data(ds, scen)
    model = make_model(arch, D['Xtr'].shape[2])
    if os.path.exists(pt) and os.path.exists(js):
        model.load_state_dict(torch.load(pt, map_location=DEVICE))
        return model, load_json(js)
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    model = make_model(arch, D['Xtr'].shape[2])
    Xtr, ytr = torch.from_numpy(D['Xtr']).to(DEVICE), torch.from_numpy(D['ytr']).to(DEVICE) / CFG['rul_cap']
    Xva, yva = torch.from_numpy(D['Xva']).to(DEVICE), torch.from_numpy(D['yva']).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=CFG['lr_factor'], patience=CFG['lr_patience'])
    gen = torch.Generator(device='cpu').manual_seed(seed)
    best, best_state, bad, ep = float('inf'), None, 0, 0
    for ep in range(1, CFG['epochs_max'] + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen).to(DEVICE)
        for i in range(0, len(perm), CFG['batch_size']):
            b = perm[i:i + CFG['batch_size']]
            opt.zero_grad(set_to_none=True)
            loss = torch.mean((model(Xtr[b]) - ytr[b]) ** 2)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip'])
            opt.step()
        v = float(torch.sqrt(torch.mean((predict(model, Xva) - yva) ** 2)))
        sched.step(v)
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= CFG['patience']:
                break
    model.load_state_dict(best_state)
    mu, sd = mc_predict(model, Xva, seed=seed)
    q = conformal_q(D['yva'], mu.cpu().numpy(), sd.cpu().numpy(), CFG['alpha'])
    meta = dict(dataset=ds, scenario=scen, model=arch, train_seed=seed, best_val_rmse=best, epochs_run=ep,
                train_seconds=round(time.time() - t0, 1), conformal_q=q)
    torch.save(best_state, _tmp(pt)); os.replace(_tmp(pt), pt)
    save_json(meta, js)                                  # written last: its presence marks the model as finished
    return model, meta

def train_all(scen, seeds):
    todo = [(ds, a, s) for ds in DATASETS for a in CFG['models'] for s in seeds]
    t0, n_new = time.time(), 0
    for n, (ds, a, s) in enumerate(todo, 1):
        new = not os.path.exists(model_paths(ds, scen, a, s)[1])
        _, m = train_model(ds, scen, a, s)
        n_new += new
        if new:
            left = (time.time() - t0) / n_new * sum(not os.path.exists(model_paths(d2, scen, a2, s2)[1]) for d2, a2, s2 in todo[n:])
            log(f'[{scen}] {n}/{len(todo)} {ds} {a} seed {s}: val RMSE {m["best_val_rmse"]:.2f}, {m["epochs_run"]} epochs, '
                f'{m["train_seconds"]:.0f} s, q = {m["conformal_q"]:.2f} | about {left / 60:.0f} min left')
    log(f'[{scen}] all {len(todo)} models are on Drive ({n_new} trained in this session)')

train_all('clean', CFG['train_seeds'])
