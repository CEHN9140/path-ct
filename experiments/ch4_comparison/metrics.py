"""Shared evaluation of fixed patient partitions."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import silhouette_samples

from agents.subtype_review.tools import cramers_v
from tools.post_discovery_characterization import bh_adjust


def silhouettes(distance, labels):
    if not 2 <= labels.nunique() < len(labels):
        return np.full(len(labels), np.nan)
    return silhouette_samples(distance, labels, metric="precomputed")


def structure(labels, positions, consensus, distances):
    idx = [positions[p] for p in labels.index]
    c = consensus[np.ix_(idx, idx)]
    values = labels.to_numpy()
    upper = np.triu_indices(len(idx), 1)
    same = (values[:, None] == values[None, :])[upper]
    pairs = c[upper]
    intra = float(pairs[same].mean()) if same.any() else np.nan
    inter = float(pairs[~same].mean()) if (~same).any() else np.nan
    result = dict(n=len(idx), k=labels.nunique(), coverage=len(idx)/len(positions),
                  consensus_intra=intra, consensus_inter=inter, consensus_gap=intra-inter)
    samples = pd.DataFrame(index=labels.index)
    for name, distance in distances.items():
        sample = silhouettes(distance[np.ix_(idx, idx)], labels)
        samples[name] = sample
        result[f"{name}_silhouette"] = samples[name].mean()
        result[f"{name}_negative_ratio"] = (sample < 0).mean() if np.isfinite(sample).all() and len(sample) else np.nan
    result["mean_silhouette"] = np.mean([result[f"{m}_silhouette"] for m in distances])
    result["negative_silhouette_ratio"] = np.mean([result[f"{m}_negative_ratio"] for m in distances])
    return result, samples


def group_consensus(labels, positions, consensus):
    result = []
    groups = list(labels.groupby(labels, sort=True))
    for i, (left, members) in enumerate(groups):
        a = [positions[p] for p in members.index]
        for right, other in groups[i:]:
            b = [positions[p] for p in other.index]
            block = consensus[np.ix_(a, b)]
            vals = block[np.triu_indices(len(a), 1)] if left == right else block.ravel()
            result.append(dict(group_a=left, group_b=right, pair_n=len(vals),
                               mean_consensus=vals.mean() if len(vals) else np.nan))
    return result


def categorical(labels, values, permutations, seed):
    observed = pd.crosstab(labels, values).to_numpy()
    if min(observed.shape) < 2:
        return np.nan, np.nan, "constant_or_single_group"
    statistic, p, _, expected = stats.chi2_contingency(observed, correction=False)
    if (expected < 5).any():
        rng = np.random.default_rng(seed)
        exceedances = 0
        for start in range(0, permutations, 512):
            tables = stats.random_table.rvs(observed.sum(1), observed.sum(0),
                                           size=min(512, permutations-start), random_state=rng)
            simulated = np.sum((tables-expected)**2/expected, axis=(1, 2))
            exceedances += int(np.sum(simulated >= statistic-1e-12))
        return cramers_v(observed), (1+exceedances)/(1+permutations), "fixed_margin_monte_carlo_pearson"
    return cramers_v(observed), p, "pearson_chi_square"


def continuous(labels, values):
    k, n = labels.nunique(), len(labels)
    if k < 2 or n <= k:
        return np.nan, np.nan, "single_group_or_no_residual_df"
    if values.nunique() == 1:
        return 0.0, 1.0, "constant_measurement"
    h, p = stats.kruskal(*(sub.to_numpy() for _, sub in values.groupby(labels)))
    return max(0., (h-k+1)/(n-k)), p, "kruskal_wallis"


def feature_tests(partitions, families, permutations, seed, min_group_n=None):
    """Within each comparison bundle, a feature uses exactly the same valid IDs."""
    common = set.intersection(*(set(x.index) for x in partitions.values()))
    result, groups = [], []
    for family, (frame, kinds) in families.items():
        for feature in frame:
            values = frame.loc[frame.index.isin(common), feature].dropna().sort_index()
            for method, labels in partitions.items():
                y = labels.reindex(values.index)
                n, k = len(y), y.nunique()
                kind = kinds[feature] if isinstance(kinds, dict) else kinds
                counts = y.value_counts().reindex(labels.unique(), fill_value=0)
                if min_group_n and (k < 2 or counts.min() < min_group_n):
                    effect, p, test = np.nan, np.nan, "descriptive_small_group"
                elif kind == "categorical":
                    effect, p, test = categorical(y, values, permutations, seed)
                else:
                    effect, p, test = continuous(y, values)
                result.append(dict(method=method, family=family, feature=feature, n=n, k=k,
                                   effect_metric="cramers_v_corrected" if kind=="categorical" else "epsilon_squared",
                                   effect=effect, p=p, test=test))
                for group, labels_group in y.groupby(y):
                    group_values = values.loc[labels_group.index]
                    detail = dict(method=method, family=family, feature=feature, group=group, n=len(group_values))
                    if family == "driver":
                        detail.update(mutated_n=int(group_values.sum()), mutation_fraction=group_values.mean())
                    elif kind == "continuous":
                        detail.update(median=group_values.median(), q1=group_values.quantile(.25), q3=group_values.quantile(.75))
                    else:
                        continue
                    groups.append(detail)
    table = pd.DataFrame(result)
    table["q"] = table.groupby(["method","family"], sort=False)["p"].transform(bh_adjust)
    return table, pd.DataFrame(groups)
