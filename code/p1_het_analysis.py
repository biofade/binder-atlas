import pandas as pd, numpy as np, json, math, sys, time, zlib
from scipy.stats import chi2, chi2_contingency, fisher_exact, ncx2
from scipy.optimize import brentq

from pathlib import Path
BASE = str(Path(__file__).resolve().parents[1] / "audit")
IN = str(Path(__file__).resolve().parents[1] / "core" / "combined_designs.csv")
B = 100000
SEED = 20261219
rng = np.random.default_rng(SEED)

def stable_seed(key):
    return SEED + (zlib.crc32(str(key).encode('utf-8')) % 1000000)

# ---- load, tested labels only, exclude 5 untested Latent GDF-8 records ----
d = pd.read_csv(IN)
d = d[d['label'].notna()].copy()
untested = [
 'mythos_preview_single_target_latent_gdf8_rank20',
 'mythos_preview_single_target_latent_gdf8_rank25',
 'mythos_preview_single_target_latent_gdf8_rank30',
 'opus_4_8_single_target_latent_gdf8_rank09',
 'opus_4_8_single_target_latent_gdf8_rank26',
]
d = d[~d['design_id'].isin(untested)].copy()

def task_label(row):
    if row['source_dataset'] != 'Anthropic':
        return row['campaign']
    n = str(row['full_name'])
    if n.startswith('mythos_preview_single_target'):
        return 'Mythos Preview single-target'
    if n.startswith('mythos_preview_multi_target'):
        return 'Mythos Preview multi-target'
    if n.startswith('opus_4_8_multi_target'):
        return 'Opus 4.8 multi-target'
    if n.startswith('opus_4_8_single_target'):
        if row['campaign'] == 'single_target_supplementary':
            return 'Opus 4.8 single-target supplementary'
        return 'Opus 4.8 single-target'
    return 'UNMAPPED'

d['task'] = d.apply(task_label, axis=1)
d['label_bool'] = d['label'].astype(bool)

def bh(pvals, n=None):
    p = np.asarray(pvals, dtype=float)
    if n is None:
        n = len(p)
    order = np.argsort(p, kind='mergesort')
    q = np.full(n, np.nan)
    prev = 1.0
    for rank in range(n, 0, -1):
        idx = order[rank-1]
        val = p[idx] * n / rank
        prev = min(prev, val)
        q[idx] = prev
    return q

def table_from(s):
    # bins x [neg, pos]
    ct = pd.crosstab(s['epitope_cluster'], s['label_bool'])
    ct = ct.rename(columns={False: 'neg', True: 'pos'})
    if 'neg' not in ct.columns:
        ct['neg'] = 0
    if 'pos' not in ct.columns:
        ct['pos'] = 0
    ct = ct[['neg', 'pos']]
    # order by numeric cluster id
    ct = ct.sort_index(key=lambda idx: pd.to_numeric(idx, errors='coerce'))
    return ct

def mde_v(n, df, alpha=0.05, power=0.80):
    crit = chi2.ppf(1-alpha, df)
    def f(lam):
        return ncx2.sf(crit, df, lam) - power
    try:
        lam = brentq(f, 1e-8, 1e6)
    except Exception:
        return np.nan
    return math.sqrt(lam/n)

def cramers_v_corr(tab):
    # tab rows x cols, chi2 from table, Bergsma 2013 bias correction
    chi2v, p, dof, exp = chi2_contingency(tab, correction=False)
    n = tab.values.sum()
    r, c = tab.shape
    phi2 = chi2v / n
    phi2corr = max(0.0, phi2 - ((r-1)*(c-1))/(n-1))
    rcorr = r - ((r-1)**2)/(n-1)
    ccorr = c - ((c-1)**2)/(n-1)
    denom = min(rcorr-1, ccorr-1)
    vbc = math.sqrt(phi2corr/denom) if denom > 0 else np.nan
    v = math.sqrt((chi2v/n) / min(r-1, c-1))
    return chi2v, dof, p, exp, v, vbc

def perm_chi2(bin_sizes, pos_counts, B=B, rng=rng):
    k = len(bin_sizes)
    n = int(np.sum(bin_sizes)); K = int(np.sum(pos_counts))
    out = np.empty(B, dtype=float)
    chunk = 25000
    pos = np.empty((min(B, chunk), k), dtype=np.int32)
    done = 0
    while done < B:
        m = min(chunk, B-done)
        p = pos[:m, :]
        remN = n; remK = K
        for j in range(k-1):
            p[:, j] = rng.hypergeometric(remK, remN-remK, int(bin_sizes[j]), size=m)
            remN -= int(bin_sizes[j]); remK -= p[:, j]
        p[:, k-1] = remK
        epos = bin_sizes * (K/n)
        eneg = bin_sizes - epos
        s = (((p - epos)**2)/epos).sum(axis=1) + (((bin_sizes - p) - eneg)**2/eneg).sum(axis=1)
        out[done:done+m] = s
        done += m
    return out

def observed_chi2(tab):
    return chi2_contingency(tab, correction=False)[0]

def analyze_table(tab, do_perm=True, seed=SEED):
    # tab bins x [neg, pos]
    n = int(tab.values.sum())
    k = tab.shape[0]
    pos = int(tab['pos'].sum())
    neg = n - pos
    chi2v, p_asym, dof, exp = chi2_contingency(tab, correction=False)
    r, c = tab.shape
    min_exp = float(exp.min())
    pct_low = float((exp < 5).mean())
    valid_asym = (min_exp >= 1) and (pct_low <= 0.2)
    v = math.sqrt((chi2v/n) / min(r-1, c-1))
    phi2 = chi2v/n
    phi2corr = max(0.0, phi2 - ((r-1)*(c-1))/(n-1))
    rcorr = r - ((r-1)**2)/(n-1)
    ccorr = c - ((c-1)**2)/(n-1)
    denom = min(rcorr-1, ccorr-1)
    vbc = math.sqrt(phi2corr/denom) if denom > 0 else np.nan
    p_fisher = np.nan
    if k == 2:
        try:
            _, p_fisher = fisher_exact(tab.values, alternative='two-sided')
        except Exception:
            pass
    res = dict(n=n, bins=k, pos=pos, neg=neg, chi2=chi2v, df=dof,
               p_asym=p_asym, p_fisher=p_fisher, min_expected=min_exp,
               pct_expected_lt5=pct_low, asym_valid=bool(valid_asym),
               cramers_v=v, cramers_v_bc=vbc,
               mde_v_80=mde_v(n, dof))
    if do_perm:
        bin_sizes = (tab['neg'] + tab['pos']).values.astype(int)
        ps = perm_chi2(bin_sizes, tab['pos'].values.astype(int), B=B, rng=np.random.default_rng(seed))
        b = int(np.sum(ps >= chi2v - 1e-9))
        res['p_perm'] = (b+1)/(B+1)
        res['perm_b_ge'] = b
        res['p_perm_floor'] = 1/(B+1)
        res['perm_stats_sum'] = float(ps.sum())
        res['_perm_stats'] = ps
    return res

# ---- 17 eligible groups ----
g = d.groupby('target_group').agg(n=('design_id','size'), pos=('label_bool','sum'), bins=('epitope_cluster','nunique'))
g['neg'] = g['n']-g['pos']
elig = g[(g['bins']>=2)&(g['pos']>0)&(g['neg']>0)].sort_values('n', ascending=False)
print('eligible groups:', len(elig))
print(elig.to_string())
rows = []
perm_cache = {}
for tg in elig.index:
    s = d[d['target_group']==tg]
    tab = table_from(s)
    res = analyze_table(tab, seed=stable_seed(tg))
    ps = res.pop('_perm_stats')
    perm_cache[tg] = ps
    res['target_group'] = tg
    res['target'] = s['target'].iloc[0]
    res['source_dataset'] = s['source_dataset'].iloc[0]
    res['campaigns'] = '; '.join(sorted(s['campaign'].unique()))
    res['tasks'] = '; '.join(sorted(s['task'].unique()))
    res['p_primary'] = res['p_fisher'] if res['bins']==2 and not np.isnan(res['p_fisher']) else res['p_perm']
    res['primary_test'] = 'Fisher exact (two-sided)' if res['bins']==2 and not np.isnan(res['p_fisher']) else 'Monte Carlo permutation (Pearson chi2)'
    rows.append(res)
main = pd.DataFrame(rows)
main['q_bh_perm'] = bh(main['p_perm'].values)
main['q_bh_primary'] = bh(main['p_primary'].values)
# low power classification: MDE V > 0.40 (moderate effects not detectable at 80% power)
main['sparse_expected'] = (main['pct_expected_lt5'] > 0.2) | (main['min_expected'] < 1)
main['low_power'] = main['mde_v_80'] > 0.40
main['very_low_power'] = main['mde_v_80'] > 0.60
cols = ['target_group','target','source_dataset','campaigns','tasks','n','bins','pos','neg','chi2','df','p_asym','asym_valid','min_expected','pct_expected_lt5','p_fisher','p_perm','p_primary','primary_test','q_bh_perm','q_bh_primary','cramers_v','cramers_v_bc','mde_v_80','sparse_expected','low_power','very_low_power','perm_b_ge','p_perm_floor']
main = main[cols].sort_values('q_bh_perm')
main.to_csv(BASE+r'\P1_heterogeneity_17groups.csv', index=False)
print('\nMAIN RESULTS')
print(main[['target_group','n','bins','pos','neg','chi2','df','p_asym','p_fisher','p_perm','p_primary','q_bh_perm','q_bh_primary','cramers_v','cramers_v_bc','mde_v_80','low_power']].to_string(index=False))

# ---- strata: target group x task/campaign ----
srows = []
for (tg, task), s in d.groupby(['target_group','task']):
    tab = table_from(s)
    n = len(s); k = s['epitope_cluster'].nunique(); pos = int(s['label_bool'].sum()); neg = n-pos
    base = dict(target_group=tg, task=task, n=n, bins=k, pos=pos, neg=neg)
    testable = (k >= 2 and pos > 0 and neg > 0)
    base['testable'] = testable
    if testable:
        res = analyze_table(tab, seed=stable_seed(f'{tg}|{task}'))
        ps = res.pop('_perm_stats')
        base.update(res)
        base['p_primary'] = base['p_fisher'] if k==2 and not np.isnan(base['p_fisher']) else base['p_perm']
        base['primary_test'] = 'Fisher exact (two-sided)' if k==2 and not np.isnan(base['p_fisher']) else 'Monte Carlo permutation (Pearson chi2)'
        base['_perm_stats'] = ps
    srows.append(base)
strata = pd.DataFrame(srows)
# q within target family (only testable strata)
strata['q_bh_within_target'] = np.nan
for tg, idx in strata[strata['testable']].groupby('target_group').groups.items():
    sub = strata.loc[idx]
    strata.loc[idx, 'q_bh_within_target'] = bh(sub['p_primary'].values)
# q across all testable strata
test_mask = strata['testable']
strata.loc[test_mask, 'q_bh_all_strata'] = bh(strata.loc[test_mask, 'p_primary'].values)
# low power
strata['sparse_expected'] = np.nan
strata['low_power'] = np.nan
strata['very_low_power'] = np.nan
for c in ['sparse_expected','low_power','very_low_power']:
    strata[c] = strata[c].astype(object)
strata.loc[test_mask, 'sparse_expected'] = ((strata.loc[test_mask, 'pct_expected_lt5'] > 0.2) | (strata.loc[test_mask, 'min_expected'] < 1)).values
strata.loc[test_mask, 'low_power'] = (strata.loc[test_mask, 'mde_v_80'] > 0.40).values
strata.loc[test_mask, 'very_low_power'] = (strata.loc[test_mask, 'mde_v_80'] > 0.60).values
scols = ['target_group','task','n','bins','pos','neg','testable','chi2','df','p_asym','asym_valid','min_expected','pct_expected_lt5','p_fisher','p_perm','p_primary','primary_test','q_bh_within_target','q_bh_all_strata','cramers_v','cramers_v_bc','mde_v_80','sparse_expected','low_power','very_low_power','perm_b_ge','p_perm_floor']
strata_out = strata[[c for c in scols if c in strata.columns]].copy()
strata_out.to_csv(BASE+r'\P1_heterogeneity_strata.csv', index=False)
print('\nTESTABLE STRATA')
print(strata_out[strata_out.testable==True][['target_group','task','n','bins','pos','neg','chi2','df','p_primary','q_bh_within_target','q_bh_all_strata','cramers_v','cramers_v_bc','mde_v_80']].to_string(index=False))

# ---- stratified sum-of-chi2 test per target group (all 17) ----
sumrows = []
for tg in elig.index:
    sub = strata[(strata['target_group']==tg) & (strata['testable'])]
    if len(sub)==0:
        continue
    obs = float(sub['chi2'].sum())
    # sum perm stats, aligned by same B
    ps = None
    for _, r in sub.iterrows():
        arr = r['_perm_stats']
        ps = arr.copy() if ps is None else ps + arr
    b = int(np.sum(ps >= obs - 1e-9))
    sumrows.append(dict(target_group=tg, n_strata_tested=len(sub), n_designs_tested=int(sub['n'].sum()),
                        chi2_strat_sum=obs, df_strat_sum=int(sub['df'].sum()),
                        p_strat_perm=(b+1)/(B+1), perm_b_ge=b, p_floor=1/(B+1),
                        strata='; '.join(sub['task'].tolist())))
summ = pd.DataFrame(sumrows)
summ['q_bh_strat_17'] = bh(summ['p_strat_perm'].values)
summ.to_csv(BASE+r'\P1_heterogeneity_stratified_sum.csv', index=False)
print('\nSTRATIFIED SUM TEST')
print(summ.to_string(index=False))

# ---- named group bin tables by task ----
named = ['Anthropic::PD-L1','Anthropic::TREM2','Overath::EGFR::8e62b6ac24']
long = []
for tg in named:
    s = d[d['target_group']==tg]
    for (task, binid), ss in s.groupby(['task','epitope_cluster']):
        long.append(dict(target_group=tg, task=task, bin=binid, n=len(ss), pos=int(ss['label_bool'].sum()), neg=int((~ss['label_bool']).sum())))
longdf = pd.DataFrame(long)
longdf.to_csv(BASE+r'\P1_heterogeneity_named_bin_tables.csv', index=False)
print('\nNAMED GROUP TASK x BIN TABLES')
for tg in named:
    print('\n===', tg)
    sub = longdf[longdf.target_group==tg]
    pv = sub.pivot_table(index='bin', columns='task', values=['pos','neg','n'], aggfunc='sum', fill_value=0)
    print(pv.to_string())

# save meta
meta = dict(B=B, seed=SEED, n_untested_excluded=5, n_designs_labeled_tested=len(d),
            n_groups_total=int(d['target_group'].nunique()), n_eligible=int(len(elig)),
            eligible_groups=list(elig.index), software='Python '+sys.version.split()[0],
            packages='numpy '+np.__version__+', pandas '+pd.__version__)
with open(BASE+r'\P1_heterogeneity_meta.json','w') as f:
    json.dump(meta, f, indent=2)
print('\nMETA', meta)
