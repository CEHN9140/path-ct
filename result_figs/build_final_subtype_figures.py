"""Plot saved final five-subtype characterization; run from the repository root."""
import hashlib
import json
import os
from pathlib import Path
import re
import textwrap

os.environ.setdefault("MPLCONFIGDIR", "/tmp/pathct-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "result_figs"
ANALYSIS = ROOT / "output_kirc/final_subtype_analysis"
SOURCE = OUT / "characterization_source_data"
PREVIEW = Path("/tmp/pathct-final-subtype-previews")
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def save(fig, name, registry, description):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(PREVIEW / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    registry.append({"file": f"{name}.pdf", "png": f"{name}.png", "png_dpi": 300, "description": description})


def patient_heatmap(frame, codes, boundaries, title, filename, registry, limit=2.5):
    fig = plt.figure(figsize=(8.2, max(3.4, .17*len(frame)+1.5)))
    grid = fig.add_gridspec(2, 2, height_ratios=[.16, max(2, len(frame)*.17)],
                          width_ratios=[1, .025], hspace=.04, wspace=.04)
    top, ax, cb = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    top.imshow(np.array(codes)[None, :], aspect="auto", cmap=ListedColormap(COLORS), vmin=0, vmax=4)
    top.set_xticks([(a+b-1)/2 for a, b in zip(boundaries[:-1], boundaries[1:])],
                   [f"{chr(65+i)} (n={b-a})" for i, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:]))])
    top.xaxis.tick_top(); top.set_yticks([])
    top.tick_params(length=0, pad=2)
    image = ax.imshow(frame, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto", interpolation="none")
    ax.set_yticks(range(len(frame)), frame.index, fontsize=7)
    ax.set_xticks([]); ax.set_xlabel("79 patients ordered by final subtype A–E")
    ax.tick_params(length=0)
    for b in boundaries[1:-1]:
        ax.axvline(b-.5, color="white", lw=.8)
    fig.colorbar(image, cax=cb, label="Within-feature z-score")
    fig.suptitle(title, y=1.03, fontsize=10)
    save(fig, filename, registry, title)


def boxplots(table, features, membership, names, title, filename, registry, qvalues, ylabel):
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.5))
    rng = np.random.default_rng(20261210)
    for ax, feature in zip(axes.flat, features):
        values = [table.loc[membership[sid], feature].dropna().to_numpy() for sid in membership]
        box = ax.boxplot(values, positions=np.arange(5), widths=.6, patch_artist=True, showfliers=False)
        for patch, color in zip(box["boxes"], COLORS):
            patch.set_facecolor(color); patch.set_alpha(.3)
        for i, value in enumerate(values):
            ax.scatter(rng.normal(i, .065, len(value)), value, color=COLORS[i], s=7, alpha=.65, linewidths=0)
        label = feature.replace("HALLMARK_", "").replace("original_", "").replace("_", " ")
        label = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", label)
        ax.set_title(textwrap.fill(label, 30) + f"\nGlobal BH q={qvalues[feature]:.3g}", fontsize=7)
        ax.set_xticks(range(5), [n[-1] for n in names]); ax.set_ylabel(ylabel, fontsize=7)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(features):]:
        ax.set_axis_off()
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, filename, registry, title)


def main():
    SOURCE.mkdir(exist_ok=True); PREVIEW.mkdir(exist_ok=True)
    records = json.loads((ROOT / "output_kirc/subtype_review/multi_k/patient_recurrence_subtypes.json").read_text())
    membership = {r["subtype_id"]: r["member_ids"] for r in records}
    assert list(membership) == [f"SUBTYPE{i:02d}" for i in range(1, 6)]
    assert [len(v) for v in membership.values()] == [10, 15, 11, 16, 27]
    ids = [p for v in membership.values() for p in v]
    assert len(ids) == len(set(ids)) == 79
    sid_by_patient = {p: sid for sid, patients in membership.items() for p in patients}
    names = [f"Subtype {chr(65+i)}" for i in range(5)]
    sids = list(membership)
    codes = [i for i, patients in enumerate(membership.values()) for _ in patients]
    boundaries = np.r_[0, np.cumsum([len(v) for v in membership.values()])]
    registry, inputs = [], []
    filenames = ["rna_hallmark_ssgsea_scores", "rna_hallmark_omnibus", "rna_hallmark_vs_core_rest",
                 "rna_marker_gene_matrix", "rna_marker_genes", "rna_gsea_core_rest", "wxs_oncoplot_matrix",
                 "ct_patient_features", "ct_omnibus", "ct_subtype_vs_core_rest",
                 "wsi_segmentation_probability_patient", "wsi_segmentation_probability_omnibus",
                 "clinical_patient_table", "clinical_global_association", "known_taxonomy_profile",
                 "survival_summary", "survival_km_points", "survival_global_tests", "survival_patient_table",
                 "representative_patients", "subtype_recurrence_summary"]
    tables = {}
    for name in filenames:
        path = ANALYSIS / f"{name}.csv"; inputs.append(path)
        tables[name] = pd.read_csv(path)
    for name, table in tables.items():
        if "case_id" in table:
            table = table[table.case_id.isin(ids)].copy()
            assert not table.case_id.duplicated().any(), name
            if name == "representative_patients":
                assert len(table) == 5 and set(table.subtype_id) == set(sids)
            else:
                assert set(table.case_id) == set(ids), name
            if "subtype_id" in table:
                assert all(table.subtype_id == table.case_id.map(sid_by_patient)), name
            if name != "representative_patients":
                table = table.set_index("case_id").loc[ids].reset_index()
        table.to_csv(SOURCE / f"{name}.csv", index=False)
        tables[name] = table

    # Overlay final labels on the actual saved fused distance, independent of initial K.
    order_path=ROOT/"output_kirc/candidate_subtype/affinity_patient_order.json"
    distance_path=ROOT/"output_kirc/candidate_subtype/fused_distance.npy"
    inputs.extend([order_path,distance_path])
    order=json.loads(order_path.read_text());positions=[order.index(p) for p in ids]
    distance=np.load(distance_path)[np.ix_(positions,positions)]
    assert np.allclose(distance,distance.T) and np.allclose(np.diag(distance),0)
    center=np.eye(79)-np.ones((79,79))/79
    eigenvalues=np.linalg.eigvalsh(-.5*center@(distance**2)@center)
    constant=max(0.,-eigenvalues.min())
    squared=distance**2+2*constant;np.fill_diagonal(squared,0)
    values,vectors=np.linalg.eigh(-.5*center@squared@center);rank=np.argsort(values)[::-1]
    values,vectors=values[rank],vectors[:,rank]
    xy=vectors[:,:2]*np.sqrt(values[:2]);fractions=values[:2]/values[values>values.max()*1e-10].sum()
    fig,ax=plt.subplots(figsize=(5.6,4.4))
    for i,sid in enumerate(sids):
        mask=np.array(codes)==i
        ax.scatter(xy[mask,0],xy[mask,1],s=24,color=COLORS[i],marker=["o","s","^","D","v"][i],label=f"{names[i]} (n={sum(mask)})",alpha=.8)
    ax.set(title="Final five subtypes in fused distance space (Lingoes)",xlabel=f"PCo1 ({fractions[0]:.1%})",ylabel=f"PCo2 ({fractions[1]:.1%})")
    ax.legend(fontsize=7);fig.tight_layout()
    save(fig,"figure_fused_pcoa",registry,"79 assigned patients; actual saved fused distance; Lingoes correction; internal projection, not validation")
    pd.DataFrame({"case_id":ids,"subtype_id":[sid_by_patient[p] for p in ids],"PCo1":xy[:,0],"PCo2":xy[:,1]}).to_csv(SOURCE/"fused_pcoa_coordinates.csv",index=False)
    (SOURCE/"fused_pcoa_geometry.json").write_text(json.dumps({"lingoes_constant":constant,"axis_fractions":fractions.tolist(),
            "raw_negative_absolute_inertia_fraction":float(-eigenvalues[eigenvalues<0].sum()/np.abs(eigenvalues).sum())},indent=2))

    hallmark = tables["rna_hallmark_omnibus"].sort_values(["q_value", "feature"])
    pathways = hallmark.head(15).feature.tolist()
    scores = tables["rna_hallmark_ssgsea_scores"].set_index("case_id").loc[ids, pathways]
    z = ((scores-scores.mean())/scores.std(ddof=0)).T
    z.index = z.index.str.replace("HALLMARK_", "", regex=False).str.replace("_", " ", regex=False)
    patient_heatmap(z, codes, boundaries, "RNA Hallmark programs (top 15 by global BH q)", "figure_rna_pathway_heatmap", registry)
    z.to_csv(SOURCE / "rna_pathway_display_z.csv")
    boxplots(tables["rna_hallmark_ssgsea_scores"].set_index("case_id"), pathways[:6], membership, names,
             "RNA Hallmark scores by final subtype", "figure_rna_pathway_boxplots", registry,
             hallmark.set_index("feature").q_value, "ssGSEA score")
    genes = pd.read_csv(ANALYSIS / "rna_marker_gene_matrix.csv", index_col=0).loc[:, ids]
    assert genes.shape[1] == 79
    patient_heatmap(genes, codes, boundaries, "RNA marker expression across five final subtypes", "figure_rna_gene_heatmap", registry)
    # Select Hallmark GSEA terms by smallest saved FDR across five core-rest contrasts.
    gsea = tables["rna_gsea_core_rest"]
    gsea = gsea[gsea.collection == "HALLMARK"].copy()
    chosen = gsea.groupby("pathway").fdr_q.min().sort_values().head(15).index
    dot = gsea[gsea.pathway.isin(chosen)].copy()
    dot.to_csv(SOURCE / "rna_gsea_display_terms.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.7, 5.0))
    positions = {p: i for i, p in enumerate(chosen)}
    sizes = np.minimum(-np.log10(dot.fdr_q.clip(lower=1e-6)), 6)
    image = ax.scatter(dot.subtype_id.map({s: i for i, s in enumerate(sids)}), dot.pathway.map(positions),
                       c=dot.NES, s=12+sizes*17, cmap="RdBu_r", vmin=-3, vmax=3,
                       edgecolors=np.where(dot.fdr_q < .05, "#222222", "#CCCCCC"), linewidths=.5)
    ax.set_xticks(range(5), names, rotation=25, ha="right")
    ax.set_yticks(range(len(chosen)), [p.replace("HALLMARK_", "").replace("_", " ") for p in chosen], fontsize=7)
    ax.invert_yaxis(); ax.set_title("Hallmark GSEA: each subtype versus the other 69/64/68/63/52 patients", fontsize=8)
    fig.colorbar(image, ax=ax, label="NES")
    for q in [.05, .001, .000001]:
        ax.scatter([], [], s=12+min(-np.log10(q), 6)*17, c="#BBBBBB", label=f"FDR q={q:g}")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=3, fontsize=7)
    save(fig, "figure_rna_pathway_dotplot", registry, "Saved Hallmark GSEA NES; size=-log10(FDR), capped at 6; dark outlines q<0.05")

    mutation = tables["wxs_oncoplot_matrix"].set_index("case_id").drop(columns="subtype_id").loc[ids].T
    mutation = mutation.loc[mutation.sum(axis=1).sort_values(ascending=False, kind="stable").index]
    assert set(np.unique(mutation.values[~pd.isna(mutation.values)])) <= {0, 1}
    fig = plt.figure(figsize=(8.2, 4.8)); gs = fig.add_gridspec(2, 3, height_ratios=[.15, 3], width_ratios=[1, .15, .025], hspace=.05, wspace=.04)
    top, ax, freq, cb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])
    top.imshow(np.array(codes)[None, :], aspect="auto", cmap=ListedColormap(COLORS), vmin=0, vmax=4)
    top.set_xticks([(a+b-1)/2 for a,b in zip(boundaries[:-1], boundaries[1:])], [n[-1] for n in names]); top.xaxis.tick_top(); top.set_yticks([])
    ax.imshow(mutation, cmap=ListedColormap(["#EEEEEE", "#333333"]), vmin=0, vmax=1, aspect="auto", interpolation="none")
    ax.set_yticks(range(len(mutation)), mutation.index); ax.set_xticks([]); ax.set_xlabel("79 patients ordered by final subtype A–E")
    for b in boundaries[1:-1]: ax.axvline(b-.5, c="white", lw=.8)
    freq.barh(np.arange(len(mutation)), mutation.mean(axis=1)*100, color="#666666");freq.invert_yaxis();freq.set_yticks([]);freq.set_xlabel("%")
    cb.set_axis_off(); fig.suptitle("Driver mutation presence (binary; variant class not encoded)")
    fig.subplots_adjust(top=.87, bottom=.12)
    mutation.to_csv(SOURCE / "wxs_display_matrix.csv")
    save(fig, "figure_wxs_oncoplot", registry, "Binary driver mutation matrix; no inferred variant classes")

    ct_rank = tables["ct_omnibus"].sort_values(["q_value", "feature"])
    ct_features = ct_rank.head(6).feature.tolist()
    boxplots(tables["ct_patient_features"].set_index("case_id"), ct_features, membership, names,
             "CT radiomic features (top 6 by global BH q)", "figure_ct_radiomics", registry,
             ct_rank.set_index("feature").q_value, "Standardized CT feature")
    effects = tables["ct_subtype_vs_core_rest"]
    selected_ct = ct_rank.head(12).feature.tolist()
    ef = effects[effects.feature.isin(selected_ct)].pivot(index="feature", columns="subtype_id", values="cliffs_delta").loc[selected_ct, sids]
    fig, ax = plt.subplots(figsize=(7.7, 5.5))
    im = ax.imshow(ef, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks(range(len(ef)), [textwrap.fill(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", f.replace("original_", "").replace("_", " ")), 46) for f in ef.index], fontsize=6.5)
    ax.set_xticks(range(5), names, rotation=25, ha="right")
    ax.set_title("CT effect sizes versus the other assigned patients")
    fig.colorbar(im, ax=ax, label="Cliff's delta")
    for i, f in enumerate(ef.index):
        for j, sid in enumerate(sids):
            q = effects.loc[(effects.feature == f) & (effects.subtype_id == sid), "q_value"].item()
            ax.text(j, i, f"{ef.loc[f,sid]:.2f}" + ("*" if q < .05 else ""), ha="center", va="center", fontsize=7)
    fig.text(.5, -.03, "* saved subtype-versus-rest BH q < 0.05; features selected by global BH q", ha="center", fontsize=7)
    save(fig, "figure_ct_effect_sizes", registry, "Top 12 CT features; saved Cliff's delta, asterisk marks saved q<0.05")

    wsi = tables["wsi_segmentation_probability_patient"].set_index("case_id")
    means = pd.DataFrame({names[i]: wsi.loc[membership[sid]].mean() for i,sid in enumerate(sids)})
    standardized = means.sub(means.mean(axis=1), axis=0).div(means.std(axis=1, ddof=0).replace(0, np.nan), axis=0)
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    im = ax.imshow(standardized, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(5), names, rotation=25, ha="right")
    ax.set_yticks(range(len(means)), [p.replace("prob_", "").replace("_", " ") for p in means.index], fontsize=7)
    for i in range(len(means)):
        for j in range(5):ax.text(j,i,f"{means.iloc[i,j]:.3g}",ha="center",va="center",fontsize=6.5)
    ax.set_title("WSI auxiliary classifier probabilities", fontsize=10)
    fig.colorbar(im, ax=ax, label="Across-subtype z-score of means")
    save(fig, "figure_wsi_probability_heatmap", registry, "Colors: standardized subtype means; text: raw mean probabilities; not tissue-area fractions")
    means.to_csv(SOURCE / "wsi_probability_subtype_means.csv")

    clinical = tables["clinical_patient_table"]
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.1))
    for ax, variable in zip(axes, ["sex", "stage", "grade"]):
        categorical = clinical[["subtype_id", variable]].fillna("Missing")
        count = pd.crosstab(categorical.subtype_id, categorical[variable]).reindex(sids, fill_value=0)
        count.index = names
        count.div(count.sum(axis=1), axis=0).plot.bar(stacked=True, ax=ax, cmap="cividis", width=.75)
        q = tables["clinical_global_association"].set_index("variable").loc[variable,"q_value"]
        ax.set(title=f"{variable.title()} (BH q={q:.3g})", xlabel="", ylabel="Fraction of subtype", ylim=(0,1))
        ax.set_xticklabels([n[-1] for n in names], rotation=0);ax.legend(fontsize=6, loc="upper center",bbox_to_anchor=(.5,-.16),ncol=3)
        count.to_csv(SOURCE / f"clinical_{variable}_counts.csv")
    fig.tight_layout(w_pad=2)
    save(fig, "figure_clinical_composition", registry, "Subtype composition including explicit missing categories; saved global association q")

    taxonomy = tables["known_taxonomy_profile"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, reference in zip(axes, ["clearcode34", "tcga_m1_m4"]):
        count = taxonomy[taxonomy.reference == reference].pivot(index="subtype_id", columns="reference_label", values="n").reindex(sids).fillna(0)
        count["Missing"] = np.array([len(membership[s]) for s in sids])-count.sum(axis=1)
        count.index = names
        count.div(count.sum(axis=1), axis=0).plot.bar(stacked=True,ax=ax,cmap="cividis",width=.75)
        ax.set(title=reference, xlabel="", ylabel="Fraction of all subtype patients", ylim=(0,1))
        ax.set_xticklabels([n[-1] for n in names],rotation=0);ax.legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=3,fontsize=7)
        count.to_csv(SOURCE / f"taxonomy_{reference}_counts.csv")
    fig.tight_layout(w_pad=3)
    save(fig, "figure_known_taxonomy_mapping", registry, "Known taxonomy mapping with missing labels retained in subtype denominators")

    from lifelines import KaplanMeierFitter
    survival = tables["survival_patient_table"].set_index("case_id")
    test = tables["survival_global_tests"].iloc[0]
    fig, (ax, risk) = plt.subplots(2, 1, figsize=(7.6, 5.6), gridspec_kw={"height_ratios":[3.3,1.2]})
    saved_curves = tables["survival_km_points"]
    ticks = np.arange(0, np.ceil(survival.time_days.max()/730.5)*730.5+1, 730.5)
    risk_rows = []
    for i,sid in enumerate(sids):
        group = survival.loc[membership[sid]]
        km = KaplanMeierFitter().fit(group.time_days, group.event, label=f"{names[i]} (n={len(group)}, events={int(group.event.sum())})")
        curve = saved_curves[saved_curves.subtype_id == sid]
        assert np.allclose(km.predict(curve.timeline_days).to_numpy(),curve.survival_probability)
        km.plot_survival_function(ax=ax,color=COLORS[i],ci_show=False,show_censors=True,censor_styles={"ms":4,"marker":"+"})
        for t in ticks:
            count = int(sum(group.time_days >= t))
            risk.text(t/365.25,4-i,str(count),ha="center",va="center",fontsize=8)
            risk_rows.append({"subtype_id":sid,"time_days":float(t),"at_risk_before_time":count})
    ax.set(xlabel="Follow-up (days)",ylabel="Overall survival probability",xlim=(0,ticks[-1]),ylim=(0,1.04),title=f"Overall survival: 79 patients, 14 events; global log-rank P={test.p_value:.4f}")
    ax.legend(fontsize=7, loc="lower left")
    risk.set(xlim=(0,ticks[-1]/365.25),ylim=(-.6,4.6),xticks=ticks/365.25,yticks=np.arange(5),yticklabels=names[::-1],xlabel="Years from baseline (numbers at risk immediately before time)")
    risk.tick_params(axis="y",length=0,pad=18)
    for spine in risk.spines.values():spine.set_visible(False)
    fig.tight_layout(h_pad=1.4)
    save(fig, "figure_overall_survival", registry, "Saved OS results; censor marks, no CI shown; risk counts from 79 assigned patients; log-rank nonsignificant")
    pd.DataFrame(risk_rows).to_csv(SOURCE/"survival_risk_table.csv",index=False)

    recurrence = tables["subtype_recurrence_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9))
    axes[0].bar(names,recurrence.common_accept_set_count,color=COLORS);axes[0].set(ylabel="Common accepted-set observations",ylim=(0,14))
    axes[1].bar(names,recurrence.supporting_k_count,color=COLORS);axes[1].set(ylabel="Supporting initial K values",ylim=(0,7))
    for ax in axes:ax.set_xticks(range(5),[n[-1] for n in names])
    fig.suptitle("Recurrence support of the final five subtypes");fig.tight_layout()
    save(fig, "figure_recurrence_support", registry, "Accepted-set counts are observations, not a new K-selection experiment")

    # One saved representative patient per subtype; no claim of subtype-wide morphology.
    import nibabel as nib
    import h5py
    import torch
    from PIL import Image
    representatives = tables["representative_patients"].set_index("subtype_id").loc[sids]
    # This table has one row per subtype rather than all 79 patients.
    image_rows, ct_panels, wsi_panels = [], {}, {}
    fig, axes = plt.subplots(5, 3, figsize=(7.0, 9.2))
    for i,sid in enumerate(sids):
        patient = representatives.loc[sid,"case_id"]
        ct_json = ROOT / f"output_kirc/ct_radiomics/{patient}.json"
        wsi_json = ROOT / f"output_kirc/wsi_embeddings/{patient}.json"
        inputs.extend([ct_json,wsi_json])
        payload = json.loads(ct_json.read_text())["payload"]
        ct_path, mask_path = Path(payload["ct_path"]),Path(payload["mask_path"])
        inputs.extend([ct_path,mask_path])
        ct_obj,mask_obj = nib.load(ct_path),nib.load(mask_path)
        assert ct_obj.shape == mask_obj.shape and np.allclose(ct_obj.affine,mask_obj.affine)
        ct_obj,mask_obj=nib.as_closest_canonical(ct_obj),nib.as_closest_canonical(mask_obj)
        ct = np.asarray(ct_obj.dataobj,dtype=np.float32);mask = np.asarray(mask_obj.dataobj)>0
        center=np.argwhere(mask).mean(axis=0).round().astype(int);zslice=int(np.argmax(mask.sum(axis=(0,1))))
        views=[(ct[:,:,zslice].T,mask[:,:,zslice].T,"Axial",[ct_obj.header.get_zooms()[0],ct_obj.header.get_zooms()[1]]),
               (ct[:,center[1],:].T,mask[:,center[1],:].T,"Coronal",[ct_obj.header.get_zooms()[0],ct_obj.header.get_zooms()[2]]),
               (ct[center[0],:,:].T,mask[center[0],:,:].T,"Sagittal",[ct_obj.header.get_zooms()[1],ct_obj.header.get_zooms()[2]])]
        for j,(image,tumor,view,spacing) in enumerate(views):
            yy,xx=np.where(tumor);margin=15
            bounds=[max(0,yy.min()-margin),min(image.shape[0],yy.max()+margin+1),max(0,xx.min()-margin),min(image.shape[1],xx.max()+margin+1)]
            y0,y1,x0,x1=bounds; image=image[y0:y1,x0:x1];tumor=tumor[y0:y1,x0:x1]
            ax=axes[i,j];ax.imshow(image,cmap="gray",vmin=-150,vmax=250,aspect=spacing[1]/spacing[0]);ax.contour(tumor,levels=[.5],colors="#E69F00",linewidths=.7)
            ax.set_title(f"{names[i]} | {patient}\n{view}",fontsize=7);ax.set_axis_off()
            if j==0:ct_panels[sid]=(image.copy(),tumor.copy(),spacing)
            image_rows.append({"subtype_id":sid,"case_id":patient,"modality":"ct","view":view,"axial_slice":zslice,
                               "source":str(ct_path.relative_to(ROOT)),"mask":str(mask_path.relative_to(ROOT)),"crop_bounds_y0_y1_x0_x1":str(bounds)})
        del ct,mask
        artifact=json.loads(wsi_json.read_text())["tool_result"]["artifacts"]
        tiles_path,coord_path=Path(artifact["tile_embeddings_path"]),Path(artifact["tumor_coordinates_h5_path"])
        inputs.extend([tiles_path,coord_path])
        tiles=torch.load(tiles_path,map_location="cpu",weights_only=True).numpy().astype(np.float32)
        with h5py.File(coord_path) as handle:coords=np.asarray(handle["coordinates"])
        assert len(tiles)==len(coords)
        centroid=tiles.mean(axis=0);norm=np.linalg.norm(tiles,axis=1)*np.linalg.norm(centroid)
        similarity=tiles@centroid/np.maximum(norm,1e-12)
        chosen=np.argsort(-similarity,kind="stable")[:2]
        wsi_panels[sid]=[]
        for k in chosen:
            x,y=map(int,coords[k]);patch=Path(artifact["patch_dir"])/f"{y}_{x}.png"
            inputs.append(patch)
            with Image.open(patch) as image:wsi_panels[sid].append(np.asarray(image.convert("RGB")))
            image_rows.append({"subtype_id":sid,"case_id":patient,"modality":"wsi","source":str(patch.relative_to(ROOT)),
                               "tile_index":int(k),"x":x,"y":y,"centroid_cosine":float(similarity[k])})
    fig.suptitle("Representative CT cases across five final subtypes",fontsize=11)
    fig.text(.5,.01,"HU window [-150, 250]; orange: tumor mask. Illustrative cases, not subtype-wide morphology.",ha="center",fontsize=7)
    fig.tight_layout(rect=(0,.03,1,.96))
    save(fig,"figure_ct_representative_cases",registry,"Saved representative patients; tumor-centered crops, correct voxel aspect; no implied anatomical orientation labels")
    fig,axes=plt.subplots(5,2,figsize=(6.4,10))
    for i,sid in enumerate(sids):
        for j,img in enumerate(wsi_panels[sid]):
            axes[i,j].imshow(img);axes[i,j].set_axis_off();axes[i,j].set_title(f"{names[i]} | {representatives.loc[sid,'case_id']} | patch {j+1}",fontsize=7)
    fig.suptitle("WSI patches nearest each representative patient's tile centroid",fontsize=10)
    fig.text(.5,.01,"Original RGB patches; no color normalization. Physical scale not confirmed; no scale bar inferred.",ha="center",fontsize=7)
    fig.tight_layout(rect=(0,.03,1,.96))
    save(fig,"figure_wsi_representative_patches",registry,"Two actual tumor patches per saved patient, selected by cosine to that patient's tile centroid; no subtype-discriminative claim")
    fig,axes=plt.subplots(3,5,figsize=(10,6.5))
    for i,sid in enumerate(sids):
        image,tumor,spacing=ct_panels[sid]
        axes[0,i].imshow(image,cmap="gray",vmin=-150,vmax=250,aspect=spacing[1]/spacing[0]);axes[0,i].contour(tumor,levels=[.5],colors="#E69F00",linewidths=.6)
        axes[0,i].set_title(f"{names[i]}\n{representatives.loc[sid,'case_id']}",fontsize=7)
        for j in range(2):axes[j+1,i].imshow(wsi_panels[sid][j])
        for j in range(3):axes[j,i].set_axis_off()
    fig.suptitle("Paired CT and WSI exemplars of five representative patients",fontsize=11)
    fig.tight_layout(rect=(0,0,1,.95))
    save(fig,"figure_radio_pathological_exemplars",registry,"Same representative patient for CT and both WSI panels in each column; illustrations only")
    pd.DataFrame(image_rows).to_csv(SOURCE/"representative_image_selection.csv",index=False)
    inputs.append(ROOT / "output_kirc/subtype_review/multi_k/patient_recurrence_subtypes.json")
    manifest={"cohort_n":79,"subtype_sizes":dict(zip(names,[len(v) for v in membership.values()])),
              "figures":registry,"sources":[{"path":str(p.relative_to(ROOT)),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in dict.fromkeys(inputs)]}
    (OUT/"characterization_manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps({"cohort_n":79,"subtype_count":5,"new_pdf_count":len(registry)},indent=2))


if __name__ == "__main__":
    main()
