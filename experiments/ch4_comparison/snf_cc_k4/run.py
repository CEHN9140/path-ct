"""Characterize the frozen 103-patient SNF–CC K=4 partition."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(HERE.parent)]

import analyze_final_subtypes as formal
from ablation.experiment_02_wo_agent import load_analysis_context
from metrics import group_consensus, structure

OUTPUT = ROOT / "output_kirc"
CONFIG = ROOT / "configs"
ARCHIVE = ROOT / "ablation/results/02_wo_agent"
CAND = OUTPUT / "candidate_subtype"
CC = CAND / "consensus_cluster"
STATS = HERE / "outputs"
REPORT_ROOT = Path("/data/qijun/data/TCGA/KIRC/PathReport")


def load_partition():
    ctx = load_analysis_context(OUTPUT, ARCHIVE)
    canonical = json.loads((CC / "consensus_hierarchical_K4.json").read_text())
    groups = {frozenset(members) for members in ctx["subtypes"].values()}
    assert groups == {frozenset(r["member_ids"]) for r in canonical["candidate_sets"]}
    assert ctx["subtype_selection"]["selected_k"] == canonical["initial_k"] == 4
    assert list(map(len, ctx["subtypes"].values())) == [39, 31, 20, 13]
    assert not ctx["noncore_patient_ids"]
    return ctx


def structure_tables(ctx):
    ids = ctx["candidate_patient_ids"]
    positions = {p: i for i, p in enumerate(ids)}
    labels = pd.Series({p: sid for sid, members in ctx["subtypes"].items() for p in members})
    consensus = np.load(CC / "consensus_matrix_K4.npy")
    native = {m: np.load(CAND / f"{m}_distance.npy") for m in formal.MODALITIES}
    values, per_case = structure(labels, positions, consensus, native)
    formal.json_dump(STATS / "structure_summary.json", values)
    pd.DataFrame(group_consensus(labels, positions, consensus)).to_csv(STATS / "consensus_group_pairs.csv", index=False)
    per_case.join(labels.rename("subtype_id")).rename_axis("case_id").to_csv(STATS / "native_silhouette.csv")
    labels.rename("subtype_id").reindex(ids).rename_axis("case_id").to_csv(STATS / "membership.csv")
    coords, diagnostics = [], []
    center = np.eye(len(ids)) - np.ones((len(ids), len(ids)))/len(ids)
    for modality, distance in native.items():
        squared = distance**2
        spectrum = np.linalg.eigvalsh(-.5 * center @ squared @ center)
        tolerance = np.max(np.abs(spectrum))*1e-10
        negative = spectrum[spectrum < -tolerance]
        correction = -spectrum.min() if len(negative) else 0.
        squared += 2*correction
        np.fill_diagonal(squared,0.)
        vals, axes = np.linalg.eigh(-.5 * center @ squared @ center)
        xy = axes[:, -2:][:, ::-1] * np.sqrt(np.maximum(vals[-2:][::-1],0.))
        for i in range(2):
            if xy[np.argmax(np.abs(xy[:,i])),i] < 0:
                xy[:,i] *= -1
        ratio = vals[-2:][::-1]/vals[vals>tolerance].sum()
        coords.append(pd.DataFrame({"case_id":ids,"subtype_id":labels.reindex(ids).to_numpy(),
                                    "modality":modality,"PCo1":xy[:,0],"PCo2":xy[:,1]}))
        diagnostics.append(dict(modality=modality, n=len(ids), lingoes_constant=correction,
                                raw_negative_eigenvalue_count=len(negative),
                                axis1_corrected_inertia_fraction=ratio[0], axis2_corrected_inertia_fraction=ratio[1]))
    pd.concat(coords).to_csv(STATS / "pcoa_coordinates.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(STATS / "pcoa_geometry_diagnostics.csv",index=False)


def provenance(ctx):
    paths = [
        *ctx["source_paths"].values(), CC / "consensus_hierarchical_K4.json", CC / "consensus_matrix_K4.npy",
        *(CAND / f"{m}_distance.npy" for m in formal.MODALITIES),
        OUTPUT / "rna/case_raw_counts.csv", OUTPUT / "rna/case_pathway_features.csv",
        OUTPUT / "wxs/wxs_discovery_features.csv", OUTPUT / "wxs/wxs_interpretation_features.csv",
        OUTPUT / "final_subtype_analysis/ct_patient_features.csv",
        OUTPUT / "subtype_review/multi_k/patient_recurrence_subtypes.json",
        CONFIG / "subtype_review.yaml", CONFIG / "wxs.yaml", ROOT / "data/TCGA_Reports.csv",
        ROOT / "data/tcga_kirc_data.json", REPORT_ROOT / "gdc_manifest.txt", REPORT_ROOT / "gdc_sample_sheet.tsv",
        ROOT / "result_figs/phenotype_til_maps/patient_metrics_all_thresholds.csv",
        ROOT / "result_figs/phenotype_til_maps/sources/idc_v23_kirc_til_index.csv",
        STATS / "til_additional_audit.csv", STATS / "til_additional_metrics.csv",
    ]
    formal.json_dump(STATS / "source_manifest.json", dict(
        source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        patient_count=103, subtype_sizes={k:len(v) for k,v in ctx["subtypes"].items()},
        k=4, canonical_membership_confirmed=True, seed=formal.BASE_SEED, permutations=9999,
        bootstrap_iterations=2000, inputs={str(p):formal.sha256(p) for p in paths},
        outputs={p.name:formal.sha256(p) for p in sorted(STATS.glob("*")) if p.name!="source_manifest.json"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("rna", "ct", "other", "supplement", "all"), default="all", nargs="?")
    stage = parser.parse_args().stage
    assert Path.cwd() == ROOT, "Run from the repository root"
    STATS.mkdir(parents=True, exist_ok=True)
    ctx = load_partition()
    if stage in {"rna", "all"}:
        formal.rna_analysis(ctx, OUTPUT, CONFIG, STATS, 10, 2000)
    if stage in {"ct", "all"}:
        formal.ct_analysis(ctx, OUTPUT, CONFIG, STATS, 2000)
    if stage in {"other", "all"}:
        np.random.seed(formal.BASE_SEED)
        cfg = yaml.safe_load((CONFIG / "subtype_review.yaml").read_text())
        structure_tables(ctx)
        formal.representation_analysis(ctx, OUTPUT, STATS, cfg)
        formal.wsi_analysis(ctx, OUTPUT, STATS, 2000)
        formal.wxs_analysis(ctx, OUTPUT, CONFIG, STATS, 9999)
        formal.known_and_confounders(ctx, OUTPUT, CONFIG, STATS)
        formal.clinical_analysis(ctx, ROOT / "data/tcga_kirc_data.json", STATS, 9999)
        formal.pathreport_mapping(ctx, REPORT_ROOT, REPORT_ROOT / "gdc_manifest.txt",
                                  REPORT_ROOT / "gdc_sample_sheet.tsv", STATS)
    if stage in {"supplement", "all"}:
        from supplement import supplement
        supplement(ctx)
        provenance(ctx)


if __name__ == "__main__":
    main()
