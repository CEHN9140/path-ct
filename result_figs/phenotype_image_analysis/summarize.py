"""Patient-level descriptive statistics and inference for frozen phenotypes."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, kruskal, mannwhitneyu, rankdata
import yaml

BASE = Path(__file__).resolve().parent
FIGS = BASE.parent
PROJECT = FIGS.parent
CONFIG = yaml.safe_load((BASE / "config.yaml").read_text())
GROUPS = [f"Subtype {c}" for c in "ABCDE"]


def summarize(data, features, scope, contrasts=False):
    rng = np.random.default_rng(CONFIG["seed"])
    rows = []
    for feature in features:
        if feature not in data:
            continue
        groups = [data.loc[data.subtype.eq(g), feature].dropna().to_numpy(float) for g in GROUPS]
        samples = [a for a in groups if a.size]
        p = kruskal(*samples).pvalue if len(samples) >= 2 and np.ptp(np.concatenate(samples)) > 0 else np.nan
        for group, a in zip(GROUPS, groups):
            q1, md, q3 = np.percentile(a, [25, 50, 75]) if a.size else [np.nan]*3
            row = dict(scope=scope, feature=feature, subtype=group, eligible_n=len(data.loc[data.subtype.eq(group)]),
                       n=len(a), q1=q1, median=md, q3=q3, omnibus_p=p, omnibus_groups=len(samples))
            b = data.loc[data.subtype.ne(group), feature].dropna().to_numpy(float)
            if contrasts and min(len(a), len(b)) >= 3:
                u = mannwhitneyu(a, b)
                deltas = np.sign(a[:, None] - b)
                a_weights = rng.multinomial(len(a), np.full(len(a), 1/len(a)), CONFIG["bootstrap_replicates"])
                b_weights = rng.multinomial(len(b), np.full(len(b), 1/len(b)), CONFIG["bootstrap_replicates"])
                ci = np.quantile(((a_weights @ deltas)*b_weights).sum(axis=1)/(len(a)*len(b)), [.025, .975])
                row.update(rest_n=len(b), contrast_p=u.pvalue, cliffs_delta=deltas.mean(), delta_ci_low=ci[0], delta_ci_high=ci[1])
            rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    omnibus = frame.drop_duplicates("feature").set_index("feature").omnibus_p.dropna()
    frame["omnibus_q"] = frame.feature.map(dict(zip(omnibus.index, false_discovery_control(omnibus))))
    if "contrast_p" in frame:
        valid = frame.contrast_p.notna()
        frame.loc[valid, "contrast_q"] = false_discovery_control(frame.loc[valid, "contrast_p"])
    return frame


def stratified_permutation(data, features, strata, n_perm):
    """Rank association with labels permuted within available technical strata."""
    rng = np.random.default_rng(CONFIG["seed"])
    rows = []
    for feature in features:
        x = data.dropna(subset=[feature, *strata]).reset_index(drop=True)
        blocks = [inds for inds in x.groupby(strata).indices.values() if x.subtype.iloc[inds].nunique() > 1]
        if not blocks:
            continue
        idx = np.concatenate(blocks)
        x = x.iloc[idx].reset_index(drop=True)
        blocks = list(x.groupby(strata).indices.values())
        levels, labels = np.unique(x.subtype, return_inverse=True)
        scores = rankdata(x[feature])
        for indices in blocks:
            scores[indices] -= scores[indices].mean()
        sizes = np.bincount(labels)
        observed = np.sum(np.bincount(labels, weights=scores)**2 / sizes)
        greater = 0
        for _ in range(n_perm):
            trial = labels.copy()
            for indices in blocks:
                trial[indices] = rng.permutation(labels[indices])
            statistic = np.sum(np.bincount(trial, weights=scores)**2 / sizes)
            greater += statistic >= observed - 1e-12
        rows.append(dict(feature=feature, strata="+".join(strata), strata_n=len(blocks),
                         n=len(x), subtype_n=len(levels), permutation_p=(greater+1)/(n_perm+1)))
    return pd.DataFrame(rows)
