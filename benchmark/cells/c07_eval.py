#@title 7 · Metrics and evaluation
METRICS = ['RMSE', 'MAE', 'R2', 'Score', 'PICP', 'MPIW', 'FalseAlarmRate', 'MissRate', 'MaintCost']

def metrics(y, mu, lo, hi):
    d = (mu - y).astype(np.float64)
    tau = CFG['decision_tau']
    need, alarm = y <= tau, mu <= tau
    fp, fn = int((alarm & ~need).sum()), int((~alarm & need).sum())
    tp, tn = int((alarm & need).sum()), int((~alarm & ~need).sum())
    score = np.where(d < 0, np.exp(np.minimum(-d / 13.0, 50.0)) - 1, np.exp(np.minimum(d / 10.0, 50.0)) - 1).sum()
    return dict(RMSE=float(np.sqrt((d ** 2).mean())), MAE=float(np.abs(d).mean()),
                R2=float(1 - (d ** 2).sum() / ((y - y.mean()) ** 2).sum()), Score=float(score),
                PICP=float(((lo <= y) & (y <= hi)).mean()), MPIW=float((hi - lo).mean()),
                FalseAlarmRate=fp / max(fp + tn, 1), MissRate=fn / max(fn + tp, 1),
                MaintCost=CFG['cost_fp'] * fp + CFG['cost_fn'] * fn)

def evaluate(model, q, X_t, y, mc_seed):
    mu, sd = mc_predict(model, X_t, seed=mc_seed)
    mu, sd = mu.cpu().numpy(), sd.cpu().numpy()
    return metrics(y, mu, mu - q * sd, mu + q * sd)

def load_models(ds, scen, seeds):
    """All trained models of one dataset and scenario: list of (architecture, seed, model, conformal factor)."""
    out = []
    for a in CFG['models']:
        for s in seeds:
            m, meta = train_model(ds, scen, a, s)
            out.append((a, s, m, meta['conformal_q']))
    return out

def part_path(exp, ds, scen, name):
    d = os.path.join(ROOT, 'parts', exp, ds, scen); os.makedirs(d, exist_ok=True)
    return os.path.join(d, name + '.csv')

def run_baseline(ds, scen, seeds):
    p = part_path('baseline', ds, scen, 'clean')
    if os.path.exists(p):
        return
    D = scenario_data(ds, scen); Xt = torch.from_numpy(D['Xte']).to(DEVICE)
    rows = [dict(dataset=ds, scenario=scen, model=a, train_seed=s, conformal_q=q, **evaluate(m, q, Xt, D['yte'], 7 + s))
            for a, s, m, q in load_models(ds, scen, seeds)]
    save_csv(pd.DataFrame(rows), p)

def run_sweep(exp, ds, scen, seeds):
    """exp = 'main': twelve faults x five severities. exp = 'matched': the four value faults at equal RMS on equal channel counts.
    One file per fault is written to Drive when the fault is finished; finished files are skipped."""
    faults = FAULTS if exp == 'main' else VALUE_FAULTS
    todo = [f for f in faults if not os.path.exists(part_path(exp, ds, scen, f))]
    if not todo:
        return 0
    D = scenario_data(ds, scen); X, y = D['Xte'], D['yte']; C = X.shape[2]
    models = load_models(ds, scen, seeds)
    if exp == 'main':
        grid = {f: [(l, 0, 'up') for l in CFG['severities']] for f in todo}
    else:
        ks = sorted({n_channels(fr, C) for fr in CFG['matched_channel_fracs']})
        grid = {f: [(l, k, d) for l in range(1, len(CFG['matched_rms']) + 1) for k in ks
                    for d in (DIRECTIONS if f in ('bias_offset', 'drift') else ['none'])] for f in todo}
    n_eval = 0
    for f in todo:
        rows = []
        for a_, b_, d_ in grid[f]:
            for inj in CFG['injector_seeds']:
                if exp == 'main':
                    Xc = inject(X, f, a_, fault_rng(ds, exp, f, a_, b_, inj))
                else:
                    rng = fault_rng(ds, exp, f, a_, b_, inj, (DIRECTIONS + ['none']).index(d_))
                    Xc = value_fault(X, f, CFG['matched_rms'][a_ - 1], b_, rng, matched=True,
                                     direction='mixed' if d_ == 'none' else d_, trend=TREND[ds])
                pr = pert_rms(X, Xc); Xt = torch.from_numpy(Xc).to(DEVICE)
                for arch, s, m, q in models:
                    r = dict(dataset=ds, scenario=scen, model=arch, train_seed=s, corruption=f, severity=a_, inj_seed=inj, pert_rms=pr)
                    if exp == 'matched':
                        r.update(rms=CFG['matched_rms'][a_ - 1], n_channels=b_, direction=d_)
                    r.update(evaluate(m, q, Xt, y, 1000003 * s + 9176 * inj + 131 * FAULTS.index(f) + 17 * a_ + b_))
                    rows.append(r)
        save_csv(pd.DataFrame(rows), part_path(exp, ds, scen, f)); n_eval += len(rows)
    return n_eval

def run_all(exp, scen, seeds):
    t0, total = time.time(), 0
    for ds in DATASETS:
        if exp == 'main':
            run_baseline(ds, scen, seeds)
        n = run_sweep(exp, ds, scen, seeds); total += n
        log(f'[{exp} | {scen}] {ds}: ' + (f'{n} evaluations, {time.time() - t0:.0f} s since start' if n else 'already on Drive'))
    return total
