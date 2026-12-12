"""Patient-level frozen TIL metrics and all five-subtype comparisons."""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent
GROUPS = [f'Subtype {letter}' for letter in 'ABCDE']
METRICS = ['til_positive_fraction', 'moran_i', 'mean_probability']


def moran_i(image, valid):
    values = image[valid].astype(float)
    dev = image.astype(float)-values.mean()
    denominator = np.square(values-values.mean()).sum()
    horizontal = valid[:, :-1] & valid[:, 1:]
    vertical = valid[:-1] & valid[1:]
    edges = int(horizontal.sum()+vertical.sum())
    if denominator == 0 or edges == 0:
        return np.nan
    products = (dev[:, :-1]*dev[:, 1:])[horizontal].sum()+(dev[:-1]*dev[1:])[vertical].sum()
    return float(len(values)/edges*products/denominator)


def comparisons(table, metrics):
    omnibus, pairs = [], []
    for metric in metrics:
        samples = [table.loc[table.subtype == group, metric].dropna().to_numpy() for group in GROUPS]
        if all(len(s) for s in samples) and np.unique(np.concatenate(samples)).size > 1:
            stat, p = kruskal(*samples)
        else:
            stat, p = np.nan, np.nan
        omnibus.append({'metric': metric, 'H': stat, 'p': p, 'patient_n': sum(map(len, samples))})
        for (i, group1), (j, group2) in itertools.combinations(enumerate(GROUPS), 2):
            x, y = samples[i], samples[j]
            if len(x) and len(y):
                u, p = mannwhitneyu(x, y, alternative='two-sided', method='asymptotic')
                delta = 2*u/(len(x)*len(y))-1
            else:
                u, p, delta = np.nan, np.nan, np.nan
            pairs.append({'metric': metric, 'group1': group1, 'group2': group2, 'n1': len(x), 'n2': len(y),
                          'median1': float(np.median(x)) if len(x) else np.nan,
                          'median2': float(np.median(y)) if len(y) else np.nan,
                          'U': u, 'p': p, 'cliffs_delta_group1_minus_group2': delta})
    omnibus, pairs = pd.DataFrame(omnibus), pd.DataFrame(pairs)
    for frame in [omnibus, pairs]:
        frame['q_bh'] = np.nan
        valid = frame.p.notna()
        frame.loc[valid, 'q_bh'] = multipletests(frame.loc[valid, 'p'], method='fdr_bh')[1]
    return omnibus, pairs


def main():
    cohort = pd.read_csv(ROOT/'cohort_79.csv')
    rows = []
    spatial_descriptive = []
    for patient in cohort.patient_id:
        data = np.load(ROOT/'analysis_inputs'/f'{patient}.npz')
        binary, probability, fraction = data['binary'], data['probability'], data['clean_fraction']/255
        for threshold in [.25, .5, .75]:
            valid = fraction >= threshold
            assert valid.any(), patient
            if threshold == .5:
                # Explicitly post-hoc descriptive addition; no significance tests.
                height, width = binary.shape
                padding = ((0, (-height) % 20), (0, (-width) % 20))
                shape = ((height+19)//20, 20, (width+19)//20, 20)
                counts = np.pad(valid, padding).reshape(shape).sum(axis=(1, 3))
                positives = np.pad(binary & valid, padding).reshape(shape).sum(axis=(1, 3))
                eligible = counts >= 100
                weights = counts[eligible]
                local_fractions = positives[eligible]/weights
                average = np.average(local_fractions, weights=weights)
                sd = np.sqrt(np.average(np.square(local_fractions-average), weights=weights))
                spatial_descriptive.append({'patient_id': patient, 'block_size_mm': 1,
                    'minimum_valid_cells_per_block': 100, 'eligible_blocks': int(eligible.sum()),
                    'weighted_sd_local_til_fraction': float(sd), 'analysis_status': 'posthoc_descriptive_no_hypothesis_test'})
            rows.append({'patient_id': patient, 'clean_fraction_threshold': threshold,
                         'effective_cells': int(valid.sum()), 'effective_area_mm2': float(valid.sum()*.0025),
                         'positive_cells': int(binary[valid].sum()),
                         'til_positive_fraction': float(binary[valid].mean()),
                         'moran_i': moran_i(binary, valid),
                         'mean_probability': float(probability[valid].mean()/data['max_fractional_value'])})
    all_metrics = pd.DataFrame(rows).merge(cohort, on='patient_id', validate='many_to_one')
    all_metrics.to_csv(ROOT/'patient_metrics_all_thresholds.csv', index=False)
    primary = all_metrics[all_metrics.clean_fraction_threshold == .5].copy()
    descriptive = pd.DataFrame(spatial_descriptive).merge(cohort, on='patient_id', validate='one_to_one')
    descriptive.to_csv(ROOT/'spatial_heterogeneity_descriptive.csv', index=False)
    descriptive.groupby('subtype').weighted_sd_local_til_fraction.agg(['count', 'median', 'min', 'max']).to_csv(ROOT/'spatial_heterogeneity_summary.csv')
    primary.to_csv(ROOT/'patient_metrics.csv', index=False)
    omnibus, pairs = comparisons(primary, METRICS)
    omnibus.to_csv(ROOT/'omnibus_tests.csv', index=False)
    pairs.to_csv(ROOT/'pairwise_tests.csv', index=False)
    sensitivities = []
    for threshold in [.25, .75]:
        _, tests = comparisons(all_metrics[all_metrics.clean_fraction_threshold == threshold], ['til_positive_fraction'])
        tests['clean_fraction_threshold'] = threshold
        sensitivities.append(tests)
    sensitivities = pd.concat(sensitivities, ignore_index=True)
    sensitivities['q_bh'] = multipletests(sensitivities.p, method='fdr_bh')[1]
    sensitivities.to_csv(ROOT/'denominator_sensitivity_pairwise.csv', index=False)
    primary.groupby('subtype')[METRICS+['effective_area_mm2']].agg(['count', 'median', 'min', 'max']).to_csv(ROOT/'subtype_summary.csv')
    representatives = []
    for group in GROUPS:
        x = primary[primary.subtype == group].copy()
        x['distance_to_group_median'] = (x.til_positive_fraction-x.til_positive_fraction.median()).abs().round(12)
        representatives.append(x.sort_values(['distance_to_group_median', 'patient_id']).iloc[0].to_dict())
    pd.DataFrame(representatives).to_csv(ROOT/'representative_cases.csv', index=False)
    x = primary.loc[primary.subtype == 'Subtype B', 'til_positive_fraction'].to_numpy()
    y = primary.loc[primary.subtype == 'Subtype D', 'til_positive_fraction'].to_numpy()
    rng = np.random.default_rng(42)
    bootstrap = np.median(rng.choice(x, (5000, len(x)), replace=True), axis=1)-np.median(rng.choice(y, (5000, len(y)), replace=True), axis=1)
    result = {'contrast': 'B minus D', 'unit': 'patient', 'bootstrap_replicates': 5000, 'seed': 42,
              'median_difference': float(np.median(x)-np.median(y)),
              'bootstrap_percentile_95ci': np.quantile(bootstrap, [.025, .975]).tolist()}
    (ROOT/'bd_bootstrap.json').write_text(json.dumps(result, indent=2))
    print(omnibus.to_string(index=False))
    print(pairs[(pairs.group1 == 'Subtype B') & (pairs.group2 == 'Subtype D')].to_string(index=False))


if __name__ == '__main__':
    main()
