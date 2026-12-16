"""TIL, surgical pathology, mutation combinations and taxonomy refinements."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from snf_cc_k4.run import ROOT, OUTPUT, formal
from metrics import feature_tests
from agents.subtype_review.tools import cramers_v

TIL = ROOT / "result_figs/phenotype_til_maps"
FORMAL = OUTPUT / "final_subtype_analysis"
sys.path.insert(0, str(TIL))
from analyze_til import comparisons as til_comparisons
import analyze_til


def case_profiles(ctx, labels, out):
    prior = pd.read_csv(TIL / "patient_metrics_all_thresholds.csv").drop(columns="subtype")
    additional = pd.read_csv(out / "til_additional_metrics.csv")
    patient = pd.concat([prior.assign(source="frozen_79"), additional.assign(source="IDC_exact_slide_extension")])
    patient = patient.merge(labels.rename_axis("patient_id").reset_index(), on="patient_id", validate="many_to_one")
    assert not patient.duplicated(["patient_id", "clean_fraction_threshold"]).any()
    patient.to_csv(out / "til_patient_metrics_all_thresholds.csv", index=False)
    analyze_til.GROUPS = ctx["subtype_order"]
    test_frames = []
    pair_frames = []
    for cut, frame in patient.groupby("clean_fraction_threshold"):
        g, p = til_comparisons(frame.rename(columns={"subtype_id": "subtype"}), analyze_til.METRICS)
        g["epsilon_squared"] = ((g.H-len(ctx["subtypes"])+1)/(g.patient_n-len(ctx["subtypes"]))).clip(lower=0)
        test_frames.append(g.assign(clean_fraction_threshold=cut))
        pair_frames.append(p.assign(clean_fraction_threshold=cut))
    pd.concat(test_frames).to_csv(out / "til_omnibus.csv", index=False)
    pd.concat(pair_frames).to_csv(out / "til_pairwise.csv", index=False)
    primary = patient[patient.clean_fraction_threshold.eq(.5)]
    primary.to_csv(out / "til_patient_metrics.csv", index=False)
    profiles = primary.melt(id_vars="subtype_id", value_vars=analyze_til.METRICS, var_name="metric")
    profiles.groupby(["subtype_id","metric"]).value.agg(
        n="count", median="median", q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75)
    ).to_csv(out / "til_subtype_profiles.csv")
    audit = pd.read_csv(out / "til_additional_audit.csv").set_index("patient_id")
    coverage = labels.rename("subtype_id").to_frame().join(audit.status)
    coverage["status"] = coverage.status.fillna("frozen_79_valid")
    assert coverage.status.isin(["valid", "frozen_79_valid"]).sum() == len(primary)
    coverage.rename_axis("patient_id").to_csv(out / "til_coverage.csv")
    return primary.set_index("patient_id")


def surgical_reports(labels, out):
    files = pd.read_csv(out / "final_subtype_pathreport_paths.csv")
    text = pd.read_csv(ROOT / "data/TCGA_Reports.csv")
    files["key"] = files.file_name.str.lower().str.replace(r"\.pdf$", "", regex=True)
    text["key"] = text.patient_filename.str.lower().str.replace(r"\.pdf$", "", regex=True)
    files = files.merge(text[["key","text"]], on="key", how="left", validate="one_to_one").set_index("case_id")
    reviewed = pd.read_csv(FORMAL / "pathreport_case_core_fields.csv").set_index("case_id")
    curated = pd.read_csv(FORMAL / "pathreport_microscopy_original_evidence.csv")
    curated = curated[curated.specimen_scope.str.startswith("primary", na=False)]
    sizes = re.compile(r"(?:tumou?r size\s*[:;\-]\s*(?:greatest (?:dimension|diameter)\s*[:;\-]?\s*(?:is\s+)?|)|tumou?r size\s*\(greatest dimension\)\s*[:;\-]\s*|greatest (?:diameter|dimension) of the (?:tumou?r|neoplasm)\s+(?:is\s+)?)(\d+(?:\.\d+)?)(?:\s*[x×]\s*\d+(?:\.\d+)?)*(?:\s*[x×]\s*\d+(?:\.\d+)?)*\s*cm\b", re.I)
    search = {
        "necrosis": r"tumou?r necrosis|necrosis\s*:",
        "renal_vein_invasion": r"renal vein invasion\s*[:;]",
        "lymphovascular_invasion": r"lymphovascular invasion\s*[:;]|vascular invasion\s*[:;]",
        "renal_sinus_fat_invasion": r"renal sinus fat invasion\s*[:;]",
        "perinephric_fat_invasion": r"peri(?:nephric|renal) fat invasion\s*[:;]",
        "sarcomatoid": r"sarcomatoid (?:differentiation|features)\s*[:;]",
        "rhabdoid": r"rhabdoid (?:differentiation|features)\s*[:;]",
    }
    status_pattern = r"\s*(?:[:;.]\s*)?(not identified|not present|absent|negative|none|present|identified|positive)\b"
    explicit = {
        "necrosis": (r"(?:focal|extensive|central) tumou?r necrosis|tumou?r (?:shows|demonstrates) (?:\w+ )?necrosis",
                     r"(?:no|without) (?:evidence of )?(?:tumou?r )?necrosis|necrosis is not (?:identified|evident)"),
        "renal_vein_invasion": (r"(?:tumou?r|carcinoma) (?:focally )?(?:extends into|invades(?: into)?) (?:the )?(?:(?:renal sinus adipose tissue and|(?:muscularized )?branches of the) )?renal vein|\b(?:direct )?invasion of the renal vein is identified\b",
                                r"no (?:evidence of )?(?:renal vein invasion|invasion of the renal vein)"),
        "lymphovascular_invasion": (r"(?:lymphovascular|lymphatic/vascular) invasion (?:is )?(?:present|identified)",
                                    r"(?:no|without) (?:unequivocal |evidence of )?(?:lymphovascular|lymphatic/vascular) invasion"),
        "renal_sinus_fat_invasion": (r"(?:tumou?r|carcinoma) (?:focally )?(?:extends into|invades(?: into)?) (?:the )?renal sinus (?:fat|adipose tissue)",
                                     r"(?:no|without) (?:evidence of )?renal sinus fat invasion"),
        "perinephric_fat_invasion": (r"(?:tumou?r|carcinoma) (?:focally )?(?:extends into|invades(?: into)?) (?:the )?peri(?:nephric|renal) (?:fat|adipose tissue)",
                                     r"(?:no|without) (?:evidence of )?peri(?:nephric|renal) fat invasion"),
    }
    evidence = []
    patient_rows = []
    for case, group in labels.items():
        src = files.loc[case]
        has_text = isinstance(src.text, str) and bool(src.text.strip())
        raw = src.text if has_text else ""
        row = dict(case_id=case, subtype_id=group, report_text_available=has_text, report=src.file_name)
        matches = list(sizes.finditer(raw))
        numbers = set(float(x[1]) for x in matches)
        bound = case in reviewed.index and str(reviewed.at[case, "file_name"]).lower() == src.file_name.lower()
        if bound and pd.notna(reviewed.at[case, "tumor_size_cm_normalized"]):
            row["tumor_size_cm"] = reviewed.at[case, "tumor_size_cm_normalized"]
            row["tumor_size_source"] = "previously_reviewed_same_report"
            evidence.append((case, group, "tumor_size_cm", row["tumor_size_cm"], reviewed.at[case, "tumor_size_original_sentence"], "prior_review"))
        elif len(numbers) == 1:
            row["tumor_size_cm"] = numbers.pop()
            row["tumor_size_source"] = "explicit_report_field"
            evidence.append((case, group, "tumor_size_cm", row["tumor_size_cm"], matches[0][0], "text_extract"))
        for name, term in search.items():
            candidates = []
            statements = curated[(curated.case_id==case)&(curated.feature==name)&
                                 curated.source_report.str.lower().eq(src.file_name.lower())]
            for item in statements.itertuples():
                value = item.finding.lower()
                state = "present" if value == "present" or value.startswith("documented") else "absent" if value == "not identified" else None
                if state:
                    candidates.append(state)
                    evidence.append((case,group,name,state,item.source_excerpt,"prior_review"))
            for match in re.finditer(fr"(?:{term}){status_pattern}",raw,re.I):
                state = "present" if match[1].lower() in {"present","identified","positive"} else "absent"
                candidates.append(state)
                evidence.append((case,group,name,state,match[0],"text_extract"))
            for state, regex in zip(("present","absent"), explicit.get(name, ())):
                for match in re.finditer(regex,raw,re.I):
                    prefix = raw[max(0,match.start()-55):match.start()]
                    if state=="present" and re.search(r"\b(?:no|without|negative for)\b[^.;:]*$",prefix,re.I):
                        continue
                    evidence.append((case,group,name,state,match[0],"text_extract"))
                    candidates.append(state)
            unique = set(candidates)
            row[name] = unique.pop() if len(unique)==1 else "conflicting" if unique else "undocumented"
        patient_rows.append(row)
    frame = pd.DataFrame(patient_rows).set_index("case_id")
    frame.to_csv(out / "surgical_report_patient_fields.csv")
    pd.DataFrame(evidence,columns=["case_id","subtype_id","feature","value","excerpt","source_method"]).to_csv(
        out / "surgical_report_evidence.csv", index=False)
    desc = frame.groupby("subtype_id").agg(n=("report_text_available","size"),report_text_n=("report_text_available","sum"),
                                           tumor_size_n=("tumor_size_cm","count"),tumor_size_cm_median=("tumor_size_cm","median"))
    for feature in search:
        for state in ["present","absent","conflicting","undocumented"]:
            desc[f"{feature}_{state}_n"] = frame[feature].eq(state).groupby(frame.subtype_id).sum()
    desc.to_csv(out / "surgical_report_subtype_summary.csv")
    return frame


def compare_tables(ctx, labels, til, report, out):
    method_name = f'K{ctx["k"]}'
    prefix = method_name.lower()
    official = formal.load_final_subtype_context(OUTPUT)
    agent = pd.Series({p: s for s, ids in official["subtypes"].items() for p in ids}, name="subtype_id")
    common = labels.index.intersection(agent.index)
    matrix = pd.crosstab(labels.loc[common], agent.loc[common])
    matrix.to_csv(out / f"{prefix}_vs_agent_overlap.csv")
    formal.json_dump(out / f"{prefix}_vs_agent_agreement.json", {
        "n":len(common), "ari":adjusted_rand_score(labels.loc[common],agent.loc[common]),
        "ami":adjusted_mutual_info_score(labels.loc[common],agent.loc[common]),
        "cramers_v":cramers_v(matrix.to_numpy())})
    ct = pd.read_csv(out / "ct_patient_features.csv").set_index("case_id")
    official_ct = pd.read_csv(FORMAL / "ct_patient_features.csv").set_index("case_id")
    pd.testing.assert_frame_equal(ct.sort_index(), official_ct.reindex_like(ct).sort_index(), rtol=1e-12, atol=1e-12)
    ct_shape = pd.read_csv(ROOT / "result_figs/phenotype_image_analysis/ct_anatomical/outputs/ct_anatomical_patient_features.csv").set_index("patient_id")
    ct_shape = ct_shape[["volume_ml","diameter_mm","sphericity","solidity"]]
    hallmark = pd.read_csv(out / "rna_hallmark_ssgsea_scores.csv").set_index("case_id").filter(regex=r"^HALLMARK_")
    onco = pd.read_csv(out / "wxs_oncoplot_matrix.csv").set_index("case_id").drop(columns="subtype_id")
    matrices = {
        "radiomics": (ct,"continuous"), "ct_shape": (ct_shape,"continuous"),
        "til": (til[analyze_til.METRICS],"continuous"), "driver": (onco,"categorical"),
        "hallmark": (hallmark,"continuous"),
    }
    effects, profiles = feature_tests({method_name:labels.loc[common],"Agent":agent.loc[common]},matrices,9999,formal.BASE_SEED)
    effects.to_csv(out / "common_79_effects.csv", index=False)
    profiles.to_csv(out / "common_79_profiles.csv", index=False)
    split_tables = {name: [] for name in ("effects", "profiles", "vhl_tests", "vhl_profiles")}
    parent_column = f"{prefix}_subtype"
    for parent, row in matrix.iterrows():
        if row.gt(0).sum() < 2:
            continue
        subset = agent.loc[labels.loc[common].eq(parent)]
        effect, detail = feature_tests({"Agent":subset},matrices,9999,formal.BASE_SEED,min_group_n=5)
        split_tables["effects"].append(effect.assign(**{parent_column:parent}))
        split_tables["profiles"].append(detail.assign(**{parent_column:parent}))
        conditional = onco.loc[subset.index].query("VHL == 1")[["PBRM1","BAP1"]]
        stat, subgroup = feature_tests({"Agent":subset},
                                       {"driver":(conditional,"categorical")},9999,formal.BASE_SEED,min_group_n=5)
        split_tables["vhl_tests"].append(stat.assign(**{parent_column:parent}))
        split_tables["vhl_profiles"].append(subgroup.assign(**{parent_column:parent}))
    for name, frames in split_tables.items():
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(out / f"agent_split_within_{prefix}_{name}.csv", index=False)
    discovery = pd.read_csv(OUTPUT / "wxs/wxs_discovery_features.csv").set_index("case_id")
    from tools.post_discovery_characterization import binary_permutation_omnibus
    official_comparable = []
    for method, y in [(method_name,labels.loc[common]),("Agent",agent.loc[common])]:
        groups = y.groupby(y).groups
        for name, table in [("radiomics",ct),("hallmark",hallmark)]:
            observed,_,_ = formal.continuous_tests(table.loc[common].to_dict("index"),list(table),groups,list(common),0,name)
            official_comparable.append(pd.DataFrame(observed).assign(method=method,family=name))
        driver = binary_permutation_omnibus(discovery.loc[common].astype(int).to_dict("index"),list(discovery),groups,
                                            permutations=9999,seed=formal.BASE_SEED)
        official_comparable.append(pd.DataFrame(driver).assign(method=method,family="wxs_discovery"))
    pd.concat(official_comparable, ignore_index=True).to_csv(out / "common_79_formal_omnibus.csv", index=False)
    stage = pd.read_csv(out / "clinical_patient_table.csv").set_index("case_id")
    matrices.update({
        "report_size": (report[["tumor_size_cm"]],"continuous"),
        "report_findings": (report.drop(columns=["subtype_id","report","report_text_available","tumor_size_cm","tumor_size_source"])
                             .where(lambda x: ~x.isin(["undocumented","conflicting"])),"categorical"),
        "clinical": (stage.drop(columns="subtype_id").replace({"unknown":np.nan}),
                     {c:"continuous" if c=="age_at_diagnosis_years" else "categorical" for c in stage.columns.drop("subtype_id")}),
    })
    effects, profiles = feature_tests({method_name:labels},matrices,9999,formal.BASE_SEED)
    effects.to_csv(out / f"{prefix}_full_effects.csv", index=False)
    profiles.to_csv(out / f"{prefix}_full_profiles.csv", index=False)
    combos = onco[["VHL","PBRM1","BAP1"]].astype(int).join(labels.rename("subtype_id"))
    combos["pattern"] = combos.apply(lambda r: "+".join(g for g in ["VHL","PBRM1","BAP1"] if r[g]) or "none_detected",axis=1)
    combos.to_csv(out / "driver_combination_patient.csv")
    rows = []
    for name, y in [(f"{method_name}_all",labels),(f"{method_name}_shared",labels.loc[common]),("Agent_shared",agent.loc[common])]:
        for group, frame in combos.loc[y.index].groupby(y):
            vhl = frame[frame.VHL.eq(1)]
            for pattern, n in frame.pattern.value_counts().items():
                rows.append(dict(method=name,subtype_id=group,pattern=pattern,n=n,total=len(frame),
                                 vhl_mutated_n=len(vhl),pbrm1_given_vhl_n=int(vhl.PBRM1.sum()),
                                 bap1_given_vhl_n=int(vhl.BAP1.sum())))
    pd.DataFrame(rows).to_csv(out / "driver_combination_summary.csv", index=False)
    panel_patterns = onco.apply(lambda r: "+".join(r.index[r.eq(1)]) or "none_detected",axis=1)
    pd.DataFrame({"subtype_id":labels,"pattern":panel_patterns}).value_counts().rename("n").reset_index().to_csv(
        out / "driver_panel_combination_counts.csv", index=False)
    combo_effects, _ = feature_tests({method_name:labels.loc[common],"Agent":agent.loc[common]},
                                      {"driver_pattern": (combos[["pattern"]],"categorical"),
                                       "drivers_conditional_on_VHL": (combos.loc[combos.VHL.eq(1),["PBRM1","BAP1"]],"categorical")},
                                      9999,formal.BASE_SEED)
    full_effects, _ = feature_tests({f"{method_name}_full":labels},
                                    {"driver_pattern": (combos[["pattern"]],"categorical"),
                                     "drivers_conditional_on_VHL": (combos.loc[combos.VHL.eq(1),["PBRM1","BAP1"]],"categorical")},
                                    9999,formal.BASE_SEED)
    pd.concat([combo_effects,full_effects]).to_csv(out / "driver_combination_tests.csv", index=False)
    return {k:matrices[k] for k in ["radiomics","ct_shape","til","driver","hallmark"]}


def taxonomy_refinement(labels, matrices, out, method_name):
    import yaml
    cfg = yaml.safe_load((ROOT / "configs/subtype_review.yaml").read_text())["known_label_echo"]
    association, counts, within, profiles = [], [], [], []
    for reference, key in [("ClearCode34","clearcode34_path"),("TCGA","mrna_m1_m4_path")]:
        data = pd.read_csv(ROOT / cfg[key]).set_index("case_id").reindex(labels.index)
        y = data.reference_subtype.where(data.reference_status.eq("matched")).dropna()
        tab = pd.crosstab(labels.loc[y.index],y)
        for group, values in tab.iterrows():
            counts.extend(dict(reference=reference,subtype_id=group,reference_group=known,n=n,
                               row_fraction=n/values.sum()) for known,n in values.items())
        association.append(dict(reference=reference,n=len(y),ari=adjusted_rand_score(y,labels.loc[y.index]),
                                ami=adjusted_mutual_info_score(y,labels.loc[y.index]),cramers_v=cramers_v(tab.to_numpy())))
        for name, values in y.groupby(y):
            z = labels.loc[values.index]
            levels = z.value_counts()
            eligible = z[z.isin(levels[levels.ge(5)].index)]
            cond = dict(reference=reference,reference_group=name,total_reference_n=len(z),used_groups=";".join(eligible.unique()))
            stats, _ = feature_tests({method_name:eligible},matrices,9999,formal.BASE_SEED,min_group_n=5)
            _, desc = feature_tests({method_name:z},matrices,9999,formal.BASE_SEED,min_group_n=len(z)+1)
            within.append(stats.assign(**cond))
            profiles.append(desc.assign(**cond))
    pd.DataFrame(association).to_csv(out / "known_label_agreement.csv",index=False)
    pd.DataFrame(counts).to_csv(out / "known_label_contingency.csv",index=False)
    pd.concat(within).to_csv(out / "within_known_labels_effects.csv",index=False)
    pd.concat(profiles).to_csv(out / "within_known_labels_profiles.csv",index=False)


def representatives(ctx, til, out):
    ids = ctx["candidate_patient_ids"]
    position = {p:i for i,p in enumerate(ids)}
    consensus = np.load(ctx["consensus_path"])
    rows = []
    for group, members in ctx["subtypes"].items():
        indexes = [position[p] for p in members]
        centrality = (consensus[np.ix_(indexes,indexes)].sum(axis=1)-1)/(len(members)-1)
        ranked = sorted(zip(members,centrality),key=lambda item:(-item[1],item[0]))
        for case, score in ranked:
            if case not in til.index:
                continue
            selection = json.loads((OUTPUT / f"wsi_qc/{case}/selection_summary.json").read_text())
            wsi = selection["selected_slide"]["selected_slide_path"]
            assert Path(wsi).is_file()
            rows.append(dict(subtype_id=group,case_id=case,mean_within_consensus=score,wsi=wsi,
                             til_positive_fraction=til.at[case,"til_positive_fraction"],moran_i=til.at[case,"moran_i"],
                             evidence_scope="exact-slide computational TIL; local histology unconfirmed"))
            break
    pd.DataFrame(rows).to_csv(out / "representative_wsi_sources.csv",index=False)


def supplement(ctx, out):
    labels = pd.Series({case:sid for sid,members in ctx["subtypes"].items() for case in members},name="subtype_id")
    til = case_profiles(ctx,labels,out)
    report = surgical_reports(labels,out)
    matrices = compare_tables(ctx,labels,til,report,out)
    taxonomy_refinement(labels,matrices,out,f'K{ctx["k"]}')
    representatives(ctx,til,out)
