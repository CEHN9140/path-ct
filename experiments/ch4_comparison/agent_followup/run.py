"""Audit uncertainty, recurrence coverage, and targeted A/B phenotypes."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import fisher_exact, mannwhitneyu, rankdata
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from run import (ROOT, MAIN, CC, CAND, AGENT, FINAL, CFG, hash_file, labels_from_sets, matrix, read_json,
                 collect_accept_observations, collect_usable_runs, select_patient_recurrence_subtypes)
from metrics import feature_tests, silhouettes, structure
from agents.subtype_review.tools import cramers_v
from tools.post_discovery_characterization import bh_adjust

OUT = HERE / "outputs"
PREVIOUS = HERE.parent / "outputs"
MULTI = AGENT / "multi_k"
K4 = HERE.parent / "snf_cc_k4/outputs"
SEED = CFG["seed"]
REPS = CFG["permutations"]
IMMUNE = ["ALLOGRAFT_REJECTION", "COMPLEMENT", "IL2_STAT5_SIGNALING", "IL6_JAK_STAT3_SIGNALING",
          "INFLAMMATORY_RESPONSE", "INTERFERON_ALPHA_RESPONSE", "INTERFERON_GAMMA_RESPONSE",
          "TNFA_SIGNALING_VIA_NFKB"]
METABOLIC = ["OXIDATIVE_PHOSPHORYLATION", "FATTY_ACID_METABOLISM", "GLYCOLYSIS"]


def save(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False)


def confidence(k, ids, groups, distances):
    c = matrix(CC / f"consensus_matrix_K{k}.npy", len(ids))
    values = pd.DataFrame(c, index=ids, columns=ids)
    mean = values.T.groupby(groups).mean().T
    row_groups = mean.columns.get_indexer(groups)
    own = mean.to_numpy()[np.arange(len(ids)), row_groups]
    group_n = groups.map(groups.value_counts()).to_numpy()
    intra = (own * group_n - np.diag(c)) / (group_n - 1)
    rivals = mean.to_numpy(copy=True)
    rivals[np.arange(len(ids)), row_groups] = -np.inf
    best = rivals.argmax(axis=1)
    distance = 1-c
    np.fill_diagonal(distance, 0)
    frame = pd.DataFrame(dict(label=groups, intra_consensus=intra, max_other_consensus=rivals.max(axis=1),
                              competing_label=mean.columns[best], margin=intra-rivals.max(axis=1),
                              consensus_silhouette=silhouettes(distance, groups)))
    for m, d in distances.items():
        frame[f"{m}_silhouette"] = silhouettes(d, groups)
    frame["mean_native_silhouette"] = frame[[f"{m}_silhouette" for m in distances]].mean(axis=1)
    ranked = frame.rename_axis("case_id").sort_index().sort_values("consensus_silhouette", ascending=False, kind="stable")
    frame["confidence_rank"] = pd.Series(np.arange(1,len(ids)+1), index=ranked.index)
    frame["top79"] = frame.confidence_rank.le(79)
    return frame


def confidence_contrasts(frame, k):
    cases = {
        "formal_assigned_vs_unassigned": (frame.formal.notna(), frame.formal.isna(), True),
        "top79_vs_bottom24": (frame.top79, ~frame.top79, False),
        "formal_only_vs_top79_only": (frame.formal.notna() & ~frame.top79, frame.formal.isna() & frame.top79, False),
        "new27_vs_shared52": (frame.coverage_group.eq("new27"),frame.coverage_group.eq("shared52"), True),
        "new27_vs_unassigned24": (frame.coverage_group.eq("new27"),frame.coverage_group.eq("unassigned24"), True),
    }
    features = ["intra_consensus","max_other_consensus","margin","consensus_silhouette","ct_silhouette",
                "wsi_silhouette","rna_silhouette","wxs_silhouette","mean_native_silhouette"]
    rows = []
    reference_scores = rankdata(frame[features].to_numpy(), axis=0)
    rng = np.random.default_rng(SEED)
    sampled = np.zeros((REPS,len(features)))
    assigned = frame.formal.notna().to_numpy()
    for group in frame.label.unique():
        idx = np.flatnonzero(frame.label.eq(group))
        count = int(assigned[idx].sum())
        draws = np.argsort(rng.random((REPS,len(idx))),axis=1)[:,:count]
        sampled += reference_scores[idx[draws]].sum(axis=1) - count*reference_scores[idx].mean(axis=0)
    expected = sum(assigned[frame.label.eq(g)].sum()*reference_scores[frame.label.eq(g)].mean(axis=0)
                   for g in frame.label.unique())
    observed = reference_scores[assigned].sum(axis=0)-expected
    p_stratified = dict(zip(features, (1+(np.abs(sampled)>=np.abs(observed)-1e-10).sum(axis=0))/(1+REPS)))
    for name,(left,right,test) in cases.items():
        for feature in features:
            a,b = frame.loc[left,feature].dropna(),frame.loc[right,feature].dropna()
            u,p = mannwhitneyu(a,b,alternative="two-sided", method="asymptotic")
            rows.append(dict(k=k,contrast=name,feature=feature,n_left=len(a),n_right=len(b),
                             left_median=a.median(),left_q1=a.quantile(.25),left_q3=a.quantile(.75),
                             right_median=b.median(),right_q1=b.quantile(.25),right_q3=b.quantile(.75),
                             delta=2*u/(len(a)*len(b))-1,p=p if test else np.nan,
                             within_cluster_permutation_p=p_stratified.get(feature) if name=="formal_assigned_vs_unassigned" else np.nan))
    table = pd.DataFrame(rows)
    table["q"] = table.groupby("contrast").p.transform(bh_adjust)
    table["within_cluster_permutation_q"] = bh_adjust(table.within_cluster_permutation_p)
    return table


def recurrence(ids, official):
    manifest = read_json(MULTI/"aggregation_manifest.json")
    rs = read_json(CC/"resampling_manifest.json")
    assert manifest["candidate_signature"] == rs["cache_signature"] and rs["patient_ids"] == ids
    runs, _ = collect_usable_runs(str(MAIN))
    slots = {(r["initial_k"],r["repeat"]):r for r in runs}
    originals = {(r["initial_k"],r["repeat"]):r for r in manifest["agent_runs"]}
    assert slots.keys() == originals.keys()
    untreated, audit = [], []
    accepted = collect_accept_observations(runs,set(ids))
    for key, run in slots.items():
        ref = originals[key]
        assert run["candidate_signature"] == manifest["candidate_signature"] == ref["candidate_signature"]
        assert run["input_signature"] == ref["agent_input_signature"]
        assert hash_file(Path(run["sets_path"])) == ref["final_subtype_sets_sha256"]
        k,rep = key
        path = CC/f"consensus_hierarchical_K{k}.json"
        candidate = read_json(path)["candidate_sets"]
        untreated.extend(dict(observation_id=f"K{k}_repeat{rep}_{r['set_id']}", initial_k=k,repeat=rep,
                              member_ids=set(r["member_ids"])) for r in candidate)
        audit.append(dict(initial_k=k,repeat=rep,candidate_path=str(path.relative_to(ROOT)),
                          candidate_file_sha256=hash_file(path),candidate_signature=ref["candidate_signature"],
                          agent_input_signature=ref["agent_input_signature"],
                          accepted_file_sha256=ref["final_subtype_sets_sha256"],initial_groups=len(candidate),
                          accepted_groups=sum((r["initial_k"],r["repeat"])==key for r in accepted)))
    save("recurrence_slot_audit",pd.DataFrame(audit))
    pars = manifest["parameters"]["patient_recurrence"]
    baseline = read_json(PREVIOUS/"no_agent_recurrence.json")
    assert pars == baseline["parameters"]
    records, support = [], []
    selected_labels = {}
    for method,obs,gold in [("Agent",accepted,official),("without_agent",untreated,baseline["subtypes"])]:
        selected, _ = select_patient_recurrence_subtypes(obs,ids,**pars)
        assert selected == gold
        selected_labels[method] = labels_from_sets(selected,ids,"subtype_id")
        final_map = {tuple(r["member_ids"]):r["subtype_id"] for r in selected}
        # Replay the same cutoff and linkage, then expose groups before the original eligibility filters.
        unfiltered,pairs = select_patient_recurrence_subtypes(
            obs,ids,similarity_threshold=pars["similarity_threshold"],min_subtype_size=1,
            min_common_occurrences=0,min_supporting_ks=0)
        scores = {(r["patient_id_left"],r["patient_id_right"]):r["similarity"] for r in pairs}
        scores.update({(b,a):v for (a,b),v in list(scores.items())})
        for i,r in enumerate(unfiltered,1):
            members = r["member_ids"]
            classification = final_map.get(tuple(members))
            failed = [f for f,v in [
                ("min_subtype_size", r["member_count"]),("min_common_occurrences",r["common_accept_set_count"]),
                ("min_supporting_ks",r["supporting_k_count"])] if v<pars[f]]
            assert bool(classification) == (not failed)
            records.append(dict(method=method,pre_filter_group=i,subtype=classification,
                                size=len(members),common_sets=r["common_accept_set_count"],
                                supporting_k=r["supporting_k_count"],failed="|".join(failed),
                                supporting_observation_ids=json.dumps(r["supporting_observation_ids"]),
                                member_ids=json.dumps(members)))
            for case in members:
                current = [o for o in obs if case in o["member_ids"]]
                same = [scores[case,other] for other in members if other!=case]
                support.append(dict(method=method,case_id=case,pre_filter_group=i,subtype=classification,
                                    pre_filter_size=len(members),failure_reasons="|".join(failed),
                                    observed_sets=len(current),observed_distinct_k=len({o["initial_k"] for o in current}),
                                    common_sets=r["common_accept_set_count"],common_supporting_k=r["supporting_k_count"],
                                    group_min_similarity=min(same) if same else np.nan,
                                    group_mean_similarity=np.mean(same) if same else np.nan))
    save("recurrence_candidates_before_filter",pd.DataFrame(records))
    save("recurrence_patient_support",pd.DataFrame(support))
    (OUT/"recurrence_design.json").write_text(json.dumps(dict(parameters=pars, completed_slots=len(runs),
        accepted_observations=len(accepted),pass_through_observations=len(untreated),
        candidate_signature=manifest["candidate_signature"],excluded=manifest["excluded_runs"],
        exact_membership_reproduction=True),indent=2)+"\n")
    return selected_labels


def targeted_ab(official, baseline4, distances, ids):
    target = official[official.isin(["SUBTYPE01","SUBTYPE02"])]
    assert baseline4.loc[target.index].nunique()==1 and len(target)==25
    driver = pd.read_csv(FINAL/"wxs_oncoplot_matrix.csv").set_index("case_id")[["VHL","PBRM1"]].loc[target.index]
    cohort = driver.join(target.rename("subtype"))
    cohort["vhl_positive"] = driver.VHL.eq(1)
    save("ab_patient_groups",cohort.rename_axis("case_id").reset_index())
    annotated = cohort[cohort.vhl_positive]
    t = pd.crosstab(annotated.subtype,annotated.PBRM1).reindex(index=["SUBTYPE01","SUBTYPE02"],columns=[1,0],fill_value=0)
    _,p = fisher_exact(t.to_numpy(),alternative="two-sided")
    save("ab_vhl_pbrm1_exact",t.rename(columns={1:"pbrm1_mutated",0:"pbrm1_wildtype"}).assign(
        joint_two_sided_p=p).reset_index())
    hallmark = pd.read_csv(FINAL/"rna_hallmark_ssgsea_scores.csv").set_index("case_id")
    til = pd.read_csv(K4/"til_patient_metrics.csv").set_index("patient_id")[["til_positive_fraction","moran_i"]]
    clinic = pd.read_csv(FINAL/"clinical_patient_table.csv").set_index("case_id")
    path = pd.read_csv(K4/"surgical_report_patient_fields.csv").set_index("case_id")
    features = {
        "immune_rna": (hallmark[["HALLMARK_"+x for x in IMMUNE]],"continuous"),
        "metabolic_rna": (hallmark[["HALLMARK_"+x for x in METABOLIC]],"continuous"),
        "til": (til,"continuous"),
        "clinical": (pd.DataFrame({"resection_max_diameter_cm":path.tumor_size_cm,
                                   "nuclear_grade":clinic.grade.str.extract(r"^G([1-4])$")[0].astype(float)}),"continuous"),
        "report_necrosis": (path[["necrosis"]].where(path.necrosis.isin(["present","absent"])),"categorical"),
    }
    genotype = annotated.PBRM1.map({1:"PBRM1_mut",0:"PBRM1_wildtype"})
    tests = {"VHL_positive_pooled_PBRM1":genotype,
             "VHL_positive_A_vs_B":annotated.subtype,
             "VHL_positive_B_only":genotype.loc[annotated.subtype.eq("SUBTYPE02")]}
    rows, profiles, rna = [], [], []
    from skbio import DistanceMatrix
    from skbio.stats.distance import permanova, permdisp
    for name, labels in tests.items():
        s,pf = feature_tests({name:labels},features,REPS,SEED,min_group_n=5)
        rows.append(s)
        profiles.append(pf)
        if labels.value_counts().min() < 5:
            rna.append(dict(contrast=name,n=len(labels),test_status="descriptive_small_group"))
            continue
        i = [ids.index(p) for p in labels.index]
        distance = distances["rna"][np.ix_(i,i)].copy()
        np.fill_diagonal(distance,0)
        dm = DistanceMatrix(distance)
        np.random.seed(SEED)
        perma = permanova(dm,labels.to_numpy(),permutations=REPS)
        np.random.seed(SEED)
        disp = permdisp(dm,labels.to_numpy(),permutations=REPS)
        f = perma["test statistic"]
        rna.append(dict(contrast=name,n=len(labels),test_status="exploratory",
                        pseudo_f=f,r_squared=f/(f+len(labels)-2),p=perma["p-value"],
                        permdisp_p=disp["p-value"]))
    save("ab_targeted_tests",pd.concat(rows,ignore_index=True))
    save("ab_targeted_profiles",pd.concat(profiles,ignore_index=True))
    rna = pd.DataFrame(rna)
    rna["q"] = bh_adjust(rna.p)
    save("ab_native_rna_permutation",rna)
    necrosis = path.necrosis.reindex(annotated.index)
    save("ab_report_necrosis_documentation",pd.crosstab(annotated.subtype,necrosis).reset_index())


def known_labels(patient):
    cfg = yaml.safe_load((ROOT/"configs/subtype_review.yaml").read_text())["known_label_echo"]
    coverage, counts, agreement = [], [], []
    annotations = pd.read_csv(OUT/"ab_patient_groups.csv").set_index("case_id")
    for name,key in [("ClearCode34","clearcode34_path"),("TCGA","mrna_m1_m4_path")]:
        src = pd.read_csv(ROOT/cfg[key]).set_index("case_id").reindex(patient.index)
        ref = src.reference_subtype.where(src.reference_status.eq("matched"))
        for group,p in patient.groupby("coverage_group"):
            coverage.append(dict(reference=name,retention_group=group,n=len(p),label_n=ref.loc[p.index].notna().sum()))
        for scope, labels in [("formal_all", patient.formal),("A_B", annotations.subtype),
                              ("VHL_positive_A_B_PBRM1",annotations.loc[annotations.vhl_positive,"PBRM1"]),
                              ("new27",patient.formal.where(patient.coverage_group.eq("new27")))]:
            both = pd.concat({"label":labels,"reference":ref},axis=1).dropna()
            tab = pd.crosstab(both.label,both.reference)
            counts.extend(dict(reference=name,scope=scope,label=a,reference_group=b,n=int(n))
                          for a,row in tab.iterrows() for b,n in row.items())
            if scope=="formal_all":
                agreement.append(dict(reference=name,n=len(both),ari=adjusted_rand_score(both.label,both.reference),
                                      ami=adjusted_mutual_info_score(both.label,both.reference),
                                      corrected_v=cramers_v(tab.to_numpy())))
    save("known_label_coverage",pd.DataFrame(coverage))
    save("known_label_crosswalk",pd.DataFrame(counts))
    save("known_label_agreement",pd.DataFrame(agreement))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    ids = read_json(CAND/"affinity_patient_order.json")
    official = read_json(MULTI/"patient_recurrence_subtypes.json")
    treatments = recurrence(ids,official)
    tags = pd.DataFrame(dict(formal=treatments["Agent"],without_agent=treatments["without_agent"]),index=ids)
    tags["coverage_group"] = np.select(
        [tags.without_agent.notna(),tags.formal.notna()],["shared52","new27"],default="unassigned24")
    assert tags.coverage_group.value_counts().to_dict()=={"shared52":52,"new27":27,"unassigned24":24}
    assert tags.loc[tags.without_agent.notna(),"formal"].notna().all()
    distances = {m:matrix(CAND/f"{m}_distance.npy",len(ids)) for m in CFG["modalities"]}
    cohorts, contrasts, filter_rows = [], [], []
    for k in (8,4):
        partition = read_json(CC/f"consensus_hierarchical_K{k}.json")["candidate_sets"]
        labels = labels_from_sets(partition,ids).reindex(ids)
        results = confidence(k,ids,labels,distances).join(tags)
        if k==8:
            ref = pd.read_csv(PREVIOUS/"baseline_patient_confidence.csv").query("source_k == 8").set_index("case_id")
            assert np.allclose(results.consensus_silhouette,ref.confidence.reindex(ids))
            assert results.top79.equals(ref.filtered_selected.reindex(ids))
        results["filter_overlap"] = np.select(
            [results.formal.notna()&results.top79,results.formal.notna(),results.top79],
            ["both","formal_only","confidence_only"],default="neither")
        save(f"patient_confidence_k{k}",results.rename_axis("case_id").reset_index())
        contrasts.append(confidence_contrasts(results,k))
        cohorts.extend(dict(k=k,cohort=b,n=n) for b,n in results.filter_overlap.value_counts().items())
        for key,subset in [("shared",tags.formal.dropna().index.intersection(results.index[results.top79])),
                           ("own_formal",tags.formal.dropna().index),("own_confidence",results.index[results.top79])]:
            for method,y in [("SNF_CC",labels),("Agent",tags.formal.dropna())]:
                if key=="own_formal" and method!="Agent" or key=="own_confidence" and method!="SNF_CC":
                    continue
                stats,_ = structure(y.loc[subset],{p:i for i,p in enumerate(ids)},
                                     matrix(CC/f"consensus_matrix_K{k}.npy",len(ids)),distances)
                filter_rows.append(dict(consensus_k=k,scope=key,method=method,**stats))
    save("selection_overlap",pd.DataFrame(cohorts))
    save("confidence_comparisons",pd.concat(contrasts,ignore_index=True))
    save("filter_partition_comparisons",pd.DataFrame(filter_rows))
    save("recurrence_membership_overlap",pd.crosstab(
        tags.formal.fillna("unassigned"),tags.without_agent.fillna("unassigned")).reset_index())
    archived = pd.read_csv(PREVIOUS/"agent_comparison.csv").query("scope == 'recurrence_shared_patients'")
    shared = tags.index[tags.without_agent.notna()]
    pos = {p:i for i,p in enumerate(ids)}
    c = matrix(CC/"consensus_matrix_K8.npy",len(ids))
    rows = []
    for name,y in [("No-Agent-Recurrence",tags.without_agent.loc[shared]),("Ours",tags.formal.loc[shared])]:
        observed,_ = structure(y,pos,c,distances)
        old = archived.set_index("method").loc[name]
        assert all(np.isclose(value,old[key],equal_nan=True) for key,value in observed.items())
        rows.append(dict(method=name,**observed))
    save("recurrence_shared52_comparison",pd.DataFrame(rows))
    baseline4 = labels_from_sets(read_json(CC/"consensus_hierarchical_K4.json")["candidate_sets"],ids)
    targeted_ab(tags.formal.dropna(),baseline4,distances,ids)
    known_labels(tags)
    cfg = yaml.safe_load((ROOT/"configs/subtype_review.yaml").read_text())["known_label_echo"]
    inputs = [
        Path(__file__), CAND/"affinity_patient_order.json", CC/"resampling_manifest.json",
        *(CAND/f"{m}_distance.npy" for m in distances),
        *(CC/f"consensus_matrix_K{k}.npy" for k in (4,8)),
        MULTI/"aggregation_manifest.json", MULTI/"patient_recurrence_subtypes.json",
        *(PREVIOUS/f for f in ("baseline_patient_confidence.csv","no_agent_recurrence.json","agent_comparison.csv")),
        *(FINAL/f for f in ("wxs_oncoplot_matrix.csv","rna_hallmark_ssgsea_scores.csv","clinical_patient_table.csv")),
        K4/"til_patient_metrics.csv", K4/"surgical_report_patient_fields.csv",
        ROOT/cfg["clearcode34_path"], ROOT/cfg["mrna_m1_m4_path"],
    ]
    (OUT/"manifest.json").write_text(json.dumps(dict(
        seed=SEED,permutations=REPS,immune_hallmarks=IMMUNE,metabolic_hallmarks=METABOLIC,
        inputs={str(p.resolve().relative_to(ROOT)):hash_file(p) for p in inputs},
        outputs={p.name:hash_file(p) for p in sorted(OUT.glob("*")) if p.name!="manifest.json"}),indent=2)+"\n")


if __name__=="__main__":
    main()
