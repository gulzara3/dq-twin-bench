#@title 11 · Collect the results and build the summary tables
from scipy import stats
import matplotlib
matplotlib.use('Agg') if not IN_COLAB else None
import matplotlib.pyplot as plt

RES, TAB, FIG = [os.path.join(ROOT, 'results', p) for p in ('', 'tables', 'figs')]
KEYS = ['dataset', 'scenario', 'model']
NICE = dict(gaussian_noise='Gaussian noise', nongaussian_noise='Heavy-tailed noise', bias_offset='Calibration bias', drift='Calibration drift',
            missing_mcar='MCAR missingness', missing_mar='MAR missingness', missing_mnar='MNAR missingness', sensor_dropout='Sensor dropout',
            timestamp_jitter='Timestamp jitter', channel_desync='Channel desynchronisation', sampling_reduction='Sampling reduction',
            concept_drift='Regime shift')

def gather(exp):
    fs = sorted(glob.glob(os.path.join(ROOT, 'parts', exp, '*', '*', '*.csv')))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()

base, main, matched = gather('baseline'), gather('main'), gather('matched')
meta = pd.DataFrame([load_json(f) for f in sorted(glob.glob(os.path.join(ROOT, 'models', '*', '*', '*.json')))])
for name, df in [('baseline', base), ('sweep_main', main), ('sweep_matched', matched), ('training_meta', meta)]:
    save_csv(df, os.path.join(RES, name + '.csv'))
group = lambda ds: 'C-MAPSS' if ds.startswith('FD') else 'Battery'
for df in (base, main, matched):
    if len(df):
        df['group'] = df['dataset'].map(group)
log('rows: baseline', len(base), '| main sweep', len(main), '| matched design', len(matched), '| models', len(meta))

def out(df, name, show=True, index=True):
    df.to_csv(os.path.join(TAB, name + '.csv'), index=index)
    if show:
        print('\n' + name); print(df.round(3).to_string(index=index))

def cri(sw, by):
    """Corruption Robustness Index per dataset, scenario and architecture: mean corrupted RMSE / mean clean RMSE."""
    clean = base.groupby(KEYS)['RMSE'].mean().rename('clean').reset_index()
    g = sw.groupby(KEYS + ['group'] + by)['RMSE'].mean().reset_index().merge(clean, on=KEYS)
    g['CRI'] = g['RMSE'] / g['clean']
    return g

def kendall_w(R):
    """Kendall's coefficient of concordance for a (raters x items) matrix of scores."""
    r = stats.rankdata(R, axis=1); m, n = r.shape
    return float(12 * ((r.sum(0) - m * (n + 1) / 2) ** 2).sum() / (m ** 2 * (n ** 3 - n)))

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p))
    adj[o] = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]), 1.0)
    return adj

C0, M0 = main[main.scenario == 'clean'], matched[matched.scenario == 'clean'] if len(matched) else matched

# T1 clean reference
t1 = base.groupby(['scenario', 'dataset', 'model'])[METRICS + ['conformal_q']].agg(['mean', 'std'])
t1.columns = [f'{a}_{b}' for a, b in t1.columns]
out(t1[[c for c in t1.columns if c.split('_')[0] in ('RMSE', 'PICP', 'MPIW', 'FalseAlarmRate', 'MissRate', 'MaintCost')]], 'T1_clean_reference')

# T2 ranking of the twelve faults
g = cri(C0, ['corruption'])
t2 = g.pivot_table(index='corruption', columns='dataset', values='CRI').reindex(FAULTS)
fd = [c for c in t2.columns if c.startswith('FD')]
t2['C-MAPSS mean'] = t2[fd].mean(axis=1); t2['C-MAPSS rank'] = t2['C-MAPSS mean'].rank(ascending=False).astype(int)
if 'BATT' in t2: t2['BATT rank'] = t2['BATT'].rank(ascending=False).astype(int)
out(t2.rename(index=NICE).sort_values('C-MAPSS rank'), 'T2_robustness_index_by_fault')
blocks = g.pivot_table(index=['dataset', 'model'], columns='corruption', values='CRI')[FAULTS]
conc = {'all datasets x architectures': kendall_w(blocks.values)}
if len(fd): conc['C-MAPSS only'] = kendall_w(blocks.loc[fd].values)
top = blocks.apply(lambda r: ', '.join(r.sort_values(ascending=False).index[:2]), axis=1)
out(pd.DataFrame({'first and second most damaging fault': top}), 'T2b_top_two_faults_per_dataset_and_architecture')
print('Kendall W of the fault ranking:', {k: round(v, 3) for k, v in conc.items()})
if 'BATT' in t2:
    print('Spearman correlation of the fault ranking, C-MAPSS against battery cells:', round(stats.spearmanr(t2['C-MAPSS mean'], t2['BATT'])[0], 3))

# T3 robustness index and size of the disturbance by severity
g = cri(C0, ['corruption', 'severity'])
t3 = g.groupby(['group', 'corruption', 'severity'])['CRI'].mean().unstack().reindex(FAULTS, level=1)
out(t3.rename(index=NICE, level=1), 'T3_robustness_index_by_severity')
t3b = C0.groupby(['group', 'corruption', 'severity'])['pert_rms'].mean().unstack().reindex(FAULTS, level=1)
out(t3b.rename(index=NICE, level=1), 'T3b_input_rms_change_by_severity')

# T4 value faults at equal disturbance size, equal channel count and controlled direction
if len(M0):
    g = cri(M0, ['corruption', 'direction', 'rms', 'n_channels'])
    t4 = g.groupby(['group', 'n_channels', 'corruption', 'direction', 'rms'])['CRI'].mean().unstack()
    out(t4.rename(index=NICE, level=2), 'T4_matched_design_robustness_index')
    d = M0.groupby(['group', 'n_channels', 'corruption', 'direction', 'rms'])[['FalseAlarmRate', 'MissRate', 'PICP']].mean()
    out(d[d.index.get_level_values('rms') >= 0.5].rename(index=NICE, level=2), 'T4c_matched_design_alarms_and_coverage')
    ref = g[g.corruption == 'gaussian_noise'].set_index(['dataset', 'model', 'n_channels', 'rms'])['CRI'].rename('gaussian')
    w = g[g.corruption.isin(['drift', 'bias_offset'])].join(ref, on=['dataset', 'model', 'n_channels', 'rms'])
    w['ratio'] = w['CRI'] / w['gaussian']
    t4b = w.groupby(['corruption', 'direction', 'n_channels', 'rms']).agg(cells=('ratio', 'size'), worse_than_gaussian_in=('ratio', lambda s: int((s > 1).sum())),
                                                                           median_ratio=('ratio', 'median'))
    out(t4b.rename(index=NICE, level=0), 'T4b_bias_and_drift_against_gaussian_noise_at_equal_size')

# T5 missingness mechanisms at equal deletion rates
ms = C0[C0.corruption.str.startswith('missing')]
t5 = ms.groupby(['group', 'corruption', 'severity'])[['RMSE', 'MissRate', 'FalseAlarmRate', 'PICP']].mean().unstack('severity')
out(t5.rename(index=NICE, level=1), 'T5_missingness_mechanisms')

# T6 interval coverage and width, T7 decisions
cb = base.groupby(KEYS)[['MPIW', 'MaintCost']].mean().rename(columns=lambda c: c + '_clean').reset_index()
x = C0.groupby(KEYS + ['group', 'corruption', 'severity'])[['PICP', 'MPIW', 'FalseAlarmRate', 'MissRate', 'MaintCost']].mean().reset_index().merge(cb, on=KEYS)
x['width_ratio'], x['cost_ratio'] = x['MPIW'] / x['MPIW_clean'], x['MaintCost'] / x['MaintCost_clean'].clip(lower=1e-9)
t6 = x.groupby(['group', 'corruption', 'severity'])[['PICP', 'width_ratio']].mean().unstack('severity').reindex(FAULTS, level=1)
out(t6.rename(index=NICE, level=1), 'T6_coverage_and_width')
t7 = x[x.severity.isin([3, 5])].groupby(['group', 'corruption', 'severity'])[['FalseAlarmRate', 'MissRate', 'cost_ratio']].mean().unstack('severity').reindex(FAULTS, level=1)
out(t7.rename(index=NICE, level=1), 'T7_decisions')

# T8 do the findings hold when training and calibration data are noisy?
g = cri(main, ['corruption'])
t8 = g.groupby(['group', 'scenario', 'corruption'])['CRI'].mean().unstack('scenario').reindex(FAULTS, level=1)
out(t8.rename(index=NICE, level=1), 'T8_robustness_index_by_training_scenario')
rows = []
for grp, sub in t8.groupby(level=0):
    for sc in [c for c in sub.columns if c != 'clean']:
        ok = sub[['clean', sc]].dropna()
        rows.append(dict(group=grp, scenario=sc, spearman_with_clean=stats.spearmanr(ok['clean'], ok[sc])[0],
                         top_two=', '.join(ok[sc].sort_values(ascending=False).index.get_level_values(1)[:2])))
key = main[((main.corruption == 'drift') | (main.corruption == 'missing_mnar') | (main.corruption == 'gaussian_noise')) & (main.severity == 5)]
t8c = key.groupby(['group', 'scenario', 'corruption'])[['PICP', 'MissRate', 'FalseAlarmRate']].mean()
if rows: out(pd.DataFrame(rows), 'T8b_ranking_agreement_with_clean_training', index=False)
out(t8c, 'T8c_key_outcomes_at_severity_5_by_scenario')

# T9 architecture comparisons at severity 3 (paired Wilcoxon signed-rank tests, Holm correction)
rows = []
s3 = C0[C0.severity == 3]
for (ds, f), sub in s3.groupby(['dataset', 'corruption']):
    pv = sub.pivot_table(index=['train_seed', 'inj_seed'], columns='model', values='RMSE')
    for a, b in [(a, b) for i, a in enumerate(CFG['models']) for b in CFG['models'][i + 1:]]:
        dlt = pv[a] - pv[b]
        p = stats.wilcoxon(pv[a], pv[b]).pvalue if (dlt != 0).any() else 1.0
        rows.append(dict(dataset=ds, corruption=f, model_a=a, model_b=b, n_pairs=len(pv), median_difference=float(dlt.median()), p=p))
t9 = pd.DataFrame(rows); t9['p_holm'] = holm(t9['p']); t9['significant_holm'] = t9['p_holm'] < 0.05
out(t9, 'T9_wilcoxon_all_tests', show=False, index=False)
print(f'\nWilcoxon tests: {len(t9)} in total, {(t9.p < 0.05).sum()} significant without correction, {t9.significant_holm.sum()} after Holm')

# Quick-look figures (the figures for the paper are drawn later from the CSV files)
pal = plt.get_cmap('tab20').colors
fig, axes = plt.subplots(1, C0['group'].nunique(), figsize=(7 * C0['group'].nunique(), 4.6), squeeze=False)
for ax, (grp, sub) in zip(axes[0], cri(C0, ['corruption', 'severity']).merge(
        C0.groupby(['dataset', 'corruption', 'severity'])['pert_rms'].mean().reset_index(), on=['dataset', 'corruption', 'severity']).groupby('group')):
    for i, f in enumerate(FAULTS):
        s = sub[sub.corruption == f].groupby('severity')[['pert_rms', 'CRI']].mean()
        ax.plot(s['pert_rms'], s['CRI'], marker='o', ms=3, lw=1.4, color=pal[i], label=NICE[f])
    ax.set(xscale='log', xlabel='RMS change of the input (normalised units)', ylabel='Robustness index (1 = no effect)', title=grp)
    ax.axhline(1, color='0.6', lw=0.8); ax.grid(alpha=0.25)
axes[0][-1].legend(fontsize=7, ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'quicklook_cri_against_input_change.png'), dpi=150); plt.show(); plt.close(fig)
if len(M0):
    gm = cri(M0, ['corruption', 'direction', 'rms', 'n_channels'])
    src = gm[gm.group == 'C-MAPSS'] if (gm.group == 'C-MAPSS').any() else gm
    ks = sorted(src['n_channels'].unique())
    series = [('gaussian_noise', 'none', '#0072B2', '-'), ('nongaussian_noise', 'none', '#56B4E9', '-'),
              ('bias_offset', 'toward_failure', '#E69F00', '-'), ('bias_offset', 'mixed', '#E69F00', ':'),
              ('drift', 'toward_failure', '#D55E00', '-'), ('drift', 'away_from_failure', '#D55E00', '--'), ('drift', 'mixed', '#D55E00', ':')]
    fig, axes = plt.subplots(1, len(ks), figsize=(4.8 * len(ks), 4.2), squeeze=False, sharey=True)
    for ax, k in zip(axes[0], ks):
        for f, d_, col, ls in series:
            s_ = src[(src.corruption == f) & (src.direction == d_) & (src.n_channels == k)].groupby('rms')['CRI'].mean()
            ax.plot(s_.index, s_.values, marker='o', ms=3, lw=1.6, color=col, ls=ls, label=NICE[f] + ('' if d_ == 'none' else ', ' + d_.replace('_', ' ')))
        ax.set(xscale='log', xlabel='RMS of the disturbance', title=f'{k} channel(s) affected'); ax.grid(alpha=0.25); ax.axhline(1, color='0.6', lw=0.8)
    axes[0][0].set_ylabel('Robustness index'); axes[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'quicklook_matched_design.png'), dpi=150); plt.show(); plt.close(fig)
log('tables are in', TAB)
