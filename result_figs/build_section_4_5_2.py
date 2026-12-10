"""Rebuild section 4.5.2 artifacts from saved formal-pipeline outputs.

Run from the repository root: python result_figs/build_section_4_5_2.py
"""
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/pathct-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_samples

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "result_figs"
SOURCE = ROOT / "output_kirc"
MULTI = SOURCE / "subtype_review/multi_k"
ANALYSIS = SOURCE / "final_subtype_analysis"
CASE = SOURCE / "subtype_review/runs/K5/repeat3"
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#BBBBBB"]
MARKERS = ["o", "s", "^", "D", "v", "x"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def save_figure(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}_preview.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    records = json.loads((MULTI / "patient_recurrence_subtypes.json").read_text())
    ids = json.loads((SOURCE / "candidate_subtype/affinity_patient_order.json").read_text())
    mapping = {r["subtype_id"]: f"Subtype {chr(65+i)}" for i, r in enumerate(records)}
    membership = {p: mapping[r["subtype_id"]] for r in records for p in r["member_ids"]}
    canonical = pd.read_csv(MULTI / "patient_recurrence_membership.csv")
    assert {(r.patient_id, mapping[r.subtype_id]) for r in canonical.itertuples()} == set(membership.items())
    assert len(membership) == sum(r["member_count"] for r in records) == 79
    assert len(ids) == len(set(ids)) == 103
    assert set(membership) <= set(ids)
    labels = np.array([membership.get(p, "Unassigned") for p in ids])
    names = list(mapping.values()) + ["Unassigned"]
    label_index = np.array([names.index(v) for v in labels])
    core = np.flatnonzero(labels != "Unassigned")
    pairs = pd.read_csv(MULTI / "patient_recurrence_pair_similarity.csv")
    assert len(pairs) == len(ids) * (len(ids)-1) // 2
    index = {p: i for i, p in enumerate(ids)}
    observations = pd.read_csv(MULTI / "accept_set_observations.csv")
    occurrences = {p: set() for p in ids}
    for row in observations.itertuples():
        for patient in json.loads(row.member_ids):
            occurrences[patient].add(row.observation_id)
    sim = np.eye(len(ids))
    seen = set()
    for row in pairs.itertuples():
        i, j = index[row.patient_id_left], index[row.patient_id_right]
        assert i != j and tuple(sorted((i, j))) not in seen
        seen.add(tuple(sorted((i, j))))
        denominator = max(row.left_occurrence_count, row.right_occurrence_count)
        left, right = occurrences[row.patient_id_left], occurrences[row.patient_id_right]
        assert len(left) == row.left_occurrence_count and len(right) == row.right_occurrence_count
        assert len(left & right) == row.shared_accept_set_count
        expected = row.shared_accept_set_count / denominator if denominator else 0
        assert np.isclose(expected, row.similarity)
        sim[i, j] = sim[j, i] = row.similarity
    assert np.isfinite(sim).all() and sim.min() >= 0 and sim.max() <= 1
    pd.DataFrame({"patient_id": ids, "subtype": labels}).to_csv(OUT / "patient_assignment.csv", index=False)
    pd.DataFrame(sim, index=ids, columns=ids).to_csv(OUT / "recurrence_similarity_matrix.csv")
    d = 1-sim
    cluster_labels = fcluster(linkage(squareform(d), method="complete"), t=.1, criterion="distance")
    unassigned = []
    for i in np.flatnonzero(labels == "Unassigned"):
        cluster_size = int(sum(cluster_labels == cluster_labels[i]))
        assert cluster_size < 10
        unassigned.append({"patient_id": ids[i], "recurrence_cluster_size": cluster_size,
                           "failed_criterion": "member_count < 10"})
    pd.DataFrame(unassigned).to_csv(OUT / "unassigned_selection_audit.csv", index=False)
    block_means = []
    for name in names[:-1]:
        row = {"subtype": name}
        left_ids = np.flatnonzero(labels == name)
        for other in names[:-1]:
            block = sim[np.ix_(left_ids, np.flatnonzero(labels == other))]
            row[other] = block[np.triu_indices(len(block), 1)].mean() if name == other else block.mean()
        block_means.append(row)
    pd.DataFrame(block_means).to_csv(OUT / "subtype_pair_similarity.csv", index=False)
    sil = silhouette_samples(d[np.ix_(core, core)], labels[core], metric="precomputed")
    sample_metrics = pd.DataFrame({"patient_id": np.array(ids)[core], "subtype": labels[core], "recurrence_silhouette": sil})
    sample_metrics.to_csv(OUT / "patient_structure_metrics.csv", index=False)
    metrics = []
    for name in names[:-1] + ["Overall"]:
        chosen = core if name == "Overall" else np.flatnonzero(labels == name)
        within = [(i, j) for n, i in enumerate(chosen) for j in chosen[n+1:] if labels[i] == labels[j]]
        if name == "Overall":
            between = [(i, j) for n, i in enumerate(core) for j in core[n+1:] if labels[i] != labels[j]]
        else:
            between = [(i, j) for i in chosen for j in core if labels[i] != labels[j]]
        scores = sample_metrics.recurrence_silhouette if name == "Overall" else sample_metrics.loc[sample_metrics.subtype == name, "recurrence_silhouette"]
        metrics.append({"subtype": name, "n": len(chosen), "mean_silhouette": scores.mean(),
                        "negative_silhouette_fraction": (scores < 0).mean(),
                        "within_similarity": np.mean([sim[i, j] for i, j in within]),
                        "between_similarity": np.mean([sim[i, j] for i, j in between]),
                        "within_pair_n": len(within), "between_pair_n": len(between)})
    structure = pd.DataFrame(metrics)
    structure.to_csv(OUT / "table1_structure_metrics.csv", index=False)
    # Native-distance silhouettes are complementary to selection-space diagnostics.
    native_rows, geometry_rows, coordinates, zero_rows = [], [], [], []
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.5))
    for ax, modality in zip(axes.flat, ["wsi", "ct", "rna", "wxs"]):
        native = np.load(SOURCE / f"candidate_subtype/{modality}_distance.npy")
        assert native.shape == (103, 103) and np.isfinite(native).all()
        assert np.allclose(native, native.T) and np.allclose(np.diag(native), 0)
        assert native.min() >= -1e-10
        native = (native + native.T)/2
        np.fill_diagonal(native, 0)
        scores = silhouette_samples(native[np.ix_(core, core)], labels[core], metric="precomputed")
        for name in names[:-1] + ["Overall"]:
            ss = scores if name == "Overall" else scores[labels[core] == name]
            native_rows.append({"modality": modality, "subtype": name, "n": len(ss),
                                "mean_silhouette": ss.mean(), "negative_silhouette_fraction": (ss < 0).mean()})
            if name != "Overall":
                chosen = np.flatnonzero(labels == name)
                local = native[np.ix_(chosen, chosen)]
                distances = local[np.triu_indices(len(chosen), 1)]
                zero_rows.append({"modality": modality, "subtype": name,
                                  "within_pair_n": len(distances), "zero_distance_pair_n": int(sum(distances == 0)),
                                  "mean_within_distance": distances.mean()})
        center = np.eye(len(ids)) - np.ones((len(ids), len(ids)))/len(ids)
        kernel = -.5 * center @ (native**2) @ center
        eigenvalues = np.linalg.eigvalsh(kernel)
        tolerance = np.max(np.abs(eigenvalues))*1e-10
        negative = eigenvalues[eigenvalues < -tolerance]
        correction = -eigenvalues.min() if len(negative) else 0.0
        # Lingoes: add 2c to squared off-diagonal distances; preserve patient order.
        squared = native**2 + 2*correction
        np.fill_diagonal(squared, 0)
        values, vectors = np.linalg.eigh(-.5 * center @ squared @ center)
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
        xy = vectors[:, :2] * np.sqrt(np.maximum(values[:2], 0))
        for k in range(2):
            if xy[np.argmax(np.abs(xy[:, k])), k] < 0:
                xy[:, k] *= -1
        ratio = values[:2]/values[values > tolerance].sum()
        geometry_rows.append({"modality": modality, "n": len(ids), "lingoes_constant": correction,
                              "raw_negative_eigenvalue_count": len(negative),
                              "raw_negative_absolute_inertia_fraction": -negative.sum()/np.abs(eigenvalues).sum(),
                              "axis1_corrected_inertia_fraction": ratio[0], "axis2_corrected_inertia_fraction": ratio[1]})
        for i, patient in enumerate(ids):
            coordinates.append({"patient_id": patient, "subtype": labels[i], "modality": modality, "PCo1": xy[i, 0], "PCo2": xy[i, 1]})
        for group in [5, 0, 1, 2, 3, 4]:
            mask = label_index == group
            ax.scatter(xy[mask, 0], xy[mask, 1], color=COLORS[group], marker=MARKERS[group],
                       s=18 if group < 5 else 13, alpha=.8, linewidths=.5)
        ax.set(title=f"{modality.upper()}" + (" (Lingoes)" if correction else ""),
               xlabel=f"PCo1 ({ratio[0]:.1%})", ylabel=f"PCo2 ({ratio[1]:.1%})")
    legend = [Line2D([], [], linestyle="", marker=MARKERS[i], color=COLORS[i], label=f"{name} (n={sum(labels == name)})", markersize=5) for i, name in enumerate(names)]
    fig.legend(handles=legend, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(.5, .005))
    fig.tight_layout(rect=(0, .09, 1, 1))
    save_figure(fig, "fig2_four_modality_pcoa")
    pd.DataFrame(native_rows).to_csv(OUT / "native_distance_structure_metrics.csv", index=False)
    pd.DataFrame(zero_rows).to_csv(OUT / "native_zero_distance_audit.csv", index=False)
    pd.DataFrame(geometry_rows).to_csv(OUT / "pcoa_geometry_diagnostics.csv", index=False)
    pd.DataFrame(coordinates).to_csv(OUT / "pcoa_coordinates.csv", index=False)
    # Full cohort shown, with unassigned patients ordered without inventing a sixth subtype.
    ordered = []
    boundaries = [0]
    for name in names:
        chosen = np.flatnonzero(labels == name)
        tree = linkage(squareform(d[np.ix_(chosen, chosen)], checks=True), method="average", optimal_ordering=True)
        ordered.extend(chosen[leaves_list(tree)])
        boundaries.append(len(ordered))
    fig = plt.figure(figsize=(7.1, 6.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[.025, 1, .04], height_ratios=[.025, 1], wspace=.04, hspace=.04)
    top, left, ax, cb = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])
    top.imshow(label_index[ordered][None, :], aspect="auto", cmap=ListedColormap(COLORS), vmin=0, vmax=5)
    left.imshow(label_index[ordered][:, None], aspect="auto", cmap=ListedColormap(COLORS), vmin=0, vmax=5)
    top.set_axis_off(); left.set_axis_off()
    img = ax.imshow(sim[np.ix_(ordered, ordered)], cmap="Blues", vmin=0, vmax=1, interpolation="none", aspect="auto")
    centers = [(a+b-1)/2 for a, b in zip(boundaries[:-1], boundaries[1:])]
    ax.set_xticks(centers, ["A", "B", "C", "D", "E", "Unassigned"])
    ax.set_yticks(centers, [f"{x} (n={sum(labels == x)})" for x in names])
    ax.tick_params(length=0)
    for b in boundaries[1:-1]:
        ax.axhline(b-.5, color="white", lw=.7); ax.axvline(b-.5, color="white", lw=.7)
    fig.colorbar(img, cax=cb, label="Mutual recurrence similarity")
    fig.suptitle("Patient recurrence across Agent-reviewed accepted sets", y=.94, fontsize=10)
    fig.subplots_adjust(left=.20, right=.88, bottom=.10, top=.89)
    save_figure(fig, "fig1_patient_recurrence_heatmap")
    pd.DataFrame({"patient_id": np.array(ids)[ordered], "subtype": labels[ordered]}).to_csv(OUT / "heatmap_patient_order.csv", index=False)
    representation = pd.read_csv(ANALYSIS / "representation_global.csv")
    assert (representation.patient_n == 79).all() and (representation.subtype_count == 5).all()
    for row in representation.itertuples():
        assert np.isclose(row.permanova_r_squared, row.permanova_pseudo_f*4/(row.permanova_pseudo_f*4+74))
    representation.to_csv(OUT / "table2_permanova_permdisp.csv", index=False)
    confound = json.loads((ANALYSIS / "technical_confounder_association.json").read_text())
    confound_rows = confound["metrics"]["partition"]["partition"]
    pd.DataFrame([{k: v for k, v in r.items() if k != "contingency"} for r in confound_rows]).to_csv(OUT / "technical_confounder_association.csv", index=False)
    # Preserve evidence and executed before/after sets; omit model request logs and credentials.
    history = json.loads((CASE / "review_history.json").read_text())
    action = next(r for r in history if r["round"] == 4)["router_plan"]["actions"][0]
    evidence = json.loads((CASE / "tool_evidence.json").read_text())
    pair_evidence = [r for r in evidence if r.get("target_ids") == action["target_ids"]]
    pair_metrics = next(r for r in pair_evidence if r["tool_name"] == "structural_diagnostics")["metrics"]["pair"]["K5_C0001|K5_C0005"]
    trace = [json.loads(l) for l in (CASE / "decision_trace.jsonl").read_text().splitlines()]
    revision = next(r for r in trace if r.get("node") == "reviser" and r["round"] == 4)["result"]
    before = json.loads(revision["old_partition_signature"])
    after = json.loads(revision["new_partition_signature"])
    targets = [r for r in before if r["set_id"] in action["target_ids"]]
    merged = next(r for r in after if r["set_id"] in revision["new_set_ids"])
    assert sorted(merged["member_ids"]) == sorted(p for r in targets for p in r["member_ids"])
    assert len(merged["member_ids"]) == 39
    accepted = json.loads((CASE / "accepted_subtype_reports.json").read_text())
    assert any(r["set_id"] == merged["set_id"] for r in accepted)
    case_record = {"run": "K5/repeat3", "round": 4, "action": action, "evidence": pair_evidence,
                   "before_sets": before, "after_sets": after,
                   "revision": {k: v for k, v in revision.items() if "signature" not in k},
                   "evidence_requests": [{"round": r["round"], "requests": r["router_plan"].get("evidence_requests", [])} for r in history if r["round"] <= 4]}
    (OUT / "agent_merge_case.json").write_text(json.dumps(case_record, ensure_ascii=False, indent=2))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1, 1.7, 1]})
    texts = ["Initial candidate boundary\n\nK5_C0001: 35 patients\nK5_C0005: 4 patients\n\nK = 5, repeat 3",
             f"Verifier: acquired pair evidence\n\nWithin affinity: {pair_metrics['mean_within_affinity']:.3f}\nBetween affinity: {pair_metrics['mean_between_affinity']:.3f}\nSpectral ARI: {pair_metrics['independent_two_way_spectral_ari']:.3f}\nNormalized cut: {pair_metrics['current_boundary_normalized_cut']:.3f}\nUnion eigengap: k = 1 ({pair_metrics['union_eigengap']['candidate_eigengap']:.3f})\n\nNative silhouettes: CT .029 / WSI .393\nRNA .040 / WXS .023",
             "Router: merge (round 4)\n\nReviser: executed union\n35 + 4 = 39 patients\n\nMerged set later accepted\n\nNot the final five subtypes"]
    for ax, content in zip(axes, texts):
        ax.set_axis_off(); ax.text(.04, .92, content, va="top", transform=ax.transAxes, fontsize=9, linespacing=1.5)
    axes[0].annotate("", xy=(1.08, .55), xytext=(.86, .55), xycoords="axes fraction", arrowprops={"arrowstyle": "->", "color": "#666666"}, annotation_clip=False)
    axes[1].annotate("", xy=(1.05, .55), xytext=(.90, .55), xycoords="axes fraction", arrowprops={"arrowstyle": "->", "color": "#666666"}, annotation_clip=False)
    fig.suptitle("An observed evidence-guided merge", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .94))
    save_figure(fig, "fig3_agent_merge_case")
    # Tables are LaTeX snippets requiring booktabs in the parent manuscript.
    table1 = structure[["subtype", "n", "mean_silhouette", "negative_silhouette_fraction", "within_similarity", "between_similarity"]].copy()
    table1.columns = ["Subtype", "n", "Silhouette", "Negative fraction", "Within similarity", "Between similarity"]
    (OUT / "table1_structure_metrics.tex").write_text(table1.to_latex(index=False, float_format="%.4f", caption="跨审查患者复现空间中的结构指标（79例已归属患者）。", label="tab:subtype_structure").replace("\\begin{table}", "\\begin{table}[htbp]\n\\centering"))
    table2 = representation.set_index("modality").loc[["wsi", "ct", "rna", "wxs"], ["patient_n", "permanova_r_squared", "permanova_pseudo_f", "permanova_p_value", "permanova_q_value", "permdisp_f", "permdisp_p_value", "permdisp_q_value"]].reset_index()
    table2.columns = ["Modality", "n", "$R^2$", "Pseudo-F", "$P_{A}$", "$q_{A}$", "$F_D$", "$P_D$", "$q_D$"]
    (OUT / "table2_permanova_permdisp.tex").write_text(table2.to_latex(index=False, escape=False, na_rep="--", float_format="%.4f", caption="四模态原生距离空间的PERMANOVA与PERMDISP结果。", label="tab:subtype_permanova").replace("\\begin{table}", "\\begin{table}[htbp]\n\\centering"))
    inputs = [MULTI / p for p in ["patient_recurrence_subtypes.json", "patient_recurrence_membership.csv", "patient_recurrence_pair_similarity.csv", "aggregation_summary.json", "aggregation_manifest.json", "accept_set_observations.csv"]]
    inputs += [SOURCE / f"candidate_subtype/{m}_distance.npy" for m in ["wsi", "ct", "rna", "wxs"]]
    inputs += [SOURCE / "candidate_subtype/affinity_patient_order.json", ANALYSIS / "representation_global.csv", ANALYSIS / "subtype_recurrence_summary.csv"]
    inputs += list(ANALYSIS.glob("technical_confounder*.json"))
    inputs += [CASE / p for p in ["decision_trace.jsonl", "review_history.json", "tool_evidence.json", "accepted_subtype_reports.json"]]
    inputs += [ROOT / p for p in ["analyze_final_subtypes.py", "agents/subtype_review/multi_k.py", "configs/subtype_review.yaml"]]
    saved_manifest = json.loads((ANALYSIS / "source_manifest.json").read_text())
    checked, config_audit = [], []
    for name, expected in saved_manifest["input_sha256"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        # Core cohort inputs must match; explicitly report historical config drift.
        if path.name == "subtype_review.yaml":
            current = hashlib.sha256(path.read_bytes()).hexdigest()
            config_audit.append({"path": str(path.relative_to(ROOT)), "saved_sha256": expected,
                                 "current_sha256": current, "matches": current == expected})
        elif path in inputs and (path.parent == MULTI or path.name == "affinity_patient_order.json"):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Saved analysis input changed: {path.name}"
            checked.append(str(path.relative_to(ROOT)))
    assert len(checked) == 6
    (OUT / "analysis_input_verification.json").write_text(json.dumps({"matched_saved_analysis_inputs": checked,
                                                                     "historical_config_audit": config_audit}, indent=2))
    inputs += [ANALYSIS / "source_manifest.json"]
    manifest = [{"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs]
    (OUT / "source_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(structure.to_string(index=False))
    print(pd.DataFrame(geometry_rows).to_string(index=False))


if __name__ == "__main__":
    main()
