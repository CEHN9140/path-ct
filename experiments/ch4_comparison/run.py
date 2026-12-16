"""Reproduce both Chapter 4 comparisons from frozen discovery outputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from agents.subtype_review.multi_k import collect_accept_observations, collect_usable_runs, select_patient_recurrence_subtypes
from agents.subtype_review.tools import cramers_v, technical_values
from analyze_final_subtypes import load_states
from tools.post_discovery_characterization import bh_adjust
from metrics import feature_tests, group_consensus, silhouettes, structure

CFG = yaml.safe_load((HERE / "config.yaml").read_text())
MAIN = ROOT / CFG["output_root"]
CAND = MAIN / "candidate_subtype"
CC = CAND / "consensus_cluster"
AGENT = MAIN / "subtype_review"
FINAL = MAIN / "final_subtype_analysis"


def read_json(path):
    return json.loads(path.read_text())


def hash_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def labels_from_sets(sets, universe, key="set_id"):
    members = [(p, row[key]) for row in sets for p in row["member_ids"]]
    if len({p for p, _ in members}) != len(members) or not {p for p, _ in members} <= set(universe):
        raise ValueError("Partition has overlapping or out-of-cohort patients")
    return pd.Series(dict(members), dtype=str, name="label").sort_index()


def matrix(path, n):
    x = np.load(path)
    assert x.shape == (n, n) and np.isfinite(x).all() and np.allclose(x, x.T, atol=1e-8)
    return x.copy()


def table(path, id_col, ids):
    return pd.read_csv(path).set_index(id_col, verify_integrity=True).reindex(ids)


def source_data(ids):
    summary = ROOT / "result_figs"
    paths = {
        "hallmark": FINAL / "rna_hallmark_ssgsea_scores.csv",
        "wxs": MAIN / "wxs/wxs_interpretation_features.csv",
        "radiomics": FINAL / "ct_patient_features.csv",
        "ct_shape": summary / "phenotype_image_analysis/ct_anatomical/outputs/ct_anatomical_patient_features.csv",
        "til": summary / "phenotype_til_maps/patient_metrics.csv",
        "rna_full_counts": MAIN / "rna/case_raw_counts.csv",
        "rna_discovery": MAIN / "rna/case_features.csv",
        "wxs_discovery": MAIN / "wxs/wxs_discovery_features.csv",
        "states": MAIN / "storage/patient_states/patient_states.jsonl",
        "driver_config": ROOT / "configs/wxs.yaml",
        "taxonomy_config": ROOT / "configs/subtype_review.yaml",
    }
    stats = {}
    raw_wxs = table(paths["wxs"], "case_id", ids)
    configured = yaml.safe_load(paths["driver_config"].read_text())["biological_support"]["driver_genes"]
    missing_drivers = sorted(set(configured)-set(raw_wxs))
    drivers = raw_wxs.reindex(columns=configured)
    assert set(np.unique(drivers.to_numpy()[drivers.notna()])) <= {0, 1}
    stats["driver"] = (drivers, "categorical")
    hallmark = table(paths["hallmark"], "case_id", ids).filter(regex="^HALLMARK_")
    radio = table(paths["radiomics"], "case_id", ids)
    assert list(radio.index) == ids and len(hallmark.columns)==50 and len(radio.columns)==455
    stats["hallmark"] = (hallmark, "continuous")
    stats["ct_shape"] = (table(paths["ct_shape"], "patient_id", ids)[
        ["volume_ml","diameter_mm","sphericity","solidity"]], "continuous")
    for name, columns in radio.T.groupby(radio.columns.str.split("_").str[1]):
        stats[f"radiomics_{name}"] = (columns.T, "continuous")
    stats["til"] = (table(paths["til"], "patient_id", ids)[["til_positive_fraction","moran_i"]], "continuous")
    states = load_states(MAIN)
    technical = pd.DataFrame.from_dict(technical_values({p:states[p] for p in ids}, str(MAIN)), orient="index")
    tech_kinds = CFG["technical_factors"]
    technical = technical[list(tech_kinds)].replace(r"^\s*(?:unknown|n/?a|none|nan)?\s*$", np.nan, regex=True)
    stats["technical"] = (technical, tech_kinds)
    known = {}
    taxonomy_cfg = yaml.safe_load(paths["taxonomy_config"].read_text())["known_label_echo"]
    for name, key in [("ClearCode34","clearcode34_path"),("TCGA","mrna_m1_m4_path")]:
        path = ROOT / taxonomy_cfg[key]
        paths[name] = path
        labels = table(path, "case_id", ids)
        known[name] = labels.reference_subtype.where(labels.reference_status.eq("matched")).dropna()
    coverage = {name: {"patients_with_any":int(f.notna().any(axis=1).sum()),
                       "patients_with_all":int(f.notna().all(axis=1).sum()),
                       "features":len(f.columns), "available_by_feature":f.notna().sum().to_dict()}
                for name,(f,_) in stats.items()}
    for name in ["rna_full_counts","rna_discovery","wxs_discovery"]:
        x = pd.read_csv(paths[name], usecols=["case_id"])
        coverage[name] = {"patients": len(set(ids)&set(x.case_id)), "source_rows": len(x)}
    wsi_cache = [MAIN / f"wsi_embeddings/{p}.json" for p in ids]
    assert all(p.is_file() for p in wsi_cache)
    wsi_vectors = []
    wsi_dims = set()
    for path in wsi_cache:
        artifact = Path(read_json(path)["tool_result"]["artifacts"]["slide_embedding_npy_path"])
        vector = np.load(artifact)
        assert np.isfinite(vector).all()
        wsi_vectors.append(artifact)
        wsi_dims.add(vector.size)
    assert len(wsi_dims)==1
    coverage["wsi_discovery"] = {"patient_cache_records":len(wsi_cache), "directory":str((MAIN/"wsi_embeddings").relative_to(ROOT)),
                                  "patient_vectors":len(wsi_vectors), "dimensions":int(wsi_dims.pop())}
    metadata_paths = []
    for p in ids:
        qc = MAIN / f"ct_qc/{p}/selection_summary.json"
        if qc.is_file():
            metadata_paths.append(qc)
            selected = (read_json(qc).get("selected_files") or [{}])[0]
            sidecar = qc.parent / f"dcm2nii/{selected.get('selected_ct_id','')}.json"
            if sidecar.is_file():
                metadata_paths.append(sidecar)
    return stats, known, paths, coverage, missing_drivers, wsi_cache + wsi_vectors + metadata_paths


def output_json(path, values):
    path.write_text(json.dumps(values, indent=2, ensure_ascii=False, default=str)+"\n")


def k_selection(ids, candidate, matrices, target):
    rows, cdf = [], []
    upper = np.triu_indices(len(ids), 1)
    previous = None
    for k in sorted(candidate):
        c = matrices[k]
        pairs = c[upper]
        # Equal-weight averaging can put exact PAC thresholds one ULP away.
        for boundary in (.1, .9):
            pairs[np.isclose(pairs, boundary, rtol=0, atol=2*np.finfo(pairs.dtype).eps)] = boundary
        area = np.mean(1-pairs)
        delta = area if previous is None else (area-previous)/previous
        previous = area
        y = candidate[k].reindex(ids)
        distance = 1-c
        np.fill_diagonal(distance, 0)
        rows.append(dict(k=k, actual_k=y.nunique(), pair_n=len(pairs),
                         pac=((pairs>.1)&(pairs<=.9)).mean(), cdf_area=area, delta_area=delta,
                         consensus_silhouette=silhouettes(distance, y).mean(), min_group_n=y.value_counts().min(),
                         group_sizes=json.dumps(y.value_counts().sort_index().to_dict())))
        support = np.unique(np.r_[0, pairs, .1, .9, 1])
        cdf.append(pd.DataFrame({"k":k,"consensus":support,
                                 "cdf":np.searchsorted(np.sort(pairs), support, side="right")/len(pairs)}))
    result = pd.DataFrame(rows)
    result["eligible"] = (result.actual_k==result.k)&(result.min_group_n>=CFG["min_baseline_group_n"])
    eligible = result[result.eligible].sort_values(["pac","consensus_silhouette","k"],ascending=[True,False,True])
    if eligible.empty:
        result.to_csv(target/"baseline_k_selection.csv",index=False)
        raise ValueError("No candidate K meets the frozen minimum size")
    best = int(eligible.k.iloc[0])
    result["selected"] = result.k.eq(best)
    result.to_csv(target/"baseline_k_selection.csv",index=False)
    pd.concat(cdf).to_csv(target/"baseline_k_cdf.csv",index=False)
    return best


def append_frame(target, frames):
    pd.concat(frames, ignore_index=True).to_csv(target, index=False)


def agreement(known, ours, target):
    coverage, result, cells = [], [], []
    common = sorted(set(ours.index).intersection(*(set(x.index) for x in known.values())))
    for sid, members in list(ours.groupby(ours)) + [("ALL",ours)]:
        coverage.append(dict(ours_group=sid,n=len(members),
                             **{m:len(members.index.intersection(x.index)) for m,x in known.items()},
                             triple_n=len(members.index.intersection(common))))
    for name, labels in known.items():
        ids = sorted(set(ours.index)&set(labels.index))
        a,b = ours.loc[ids], labels.loc[ids]
        counts = pd.crosstab(a,b)
        result.append(dict(reference=name,n=len(ids),ours_k=a.nunique(),reference_k=b.nunique(),
                           ari=adjusted_rand_score(a,b),ami=adjusted_mutual_info_score(a,b),
                           cramers_v_corrected=cramers_v(counts.to_numpy())))
        for sid, row in counts.iterrows():
            for label,n in row.items():
                cells.append(dict(reference=name,ours_group=sid,reference_group=label,n=n,
                                  row_n=row.sum(),row_fraction=n/row.sum()))
    for filename,data in [("known_subtype_coverage",coverage),("known_subtype_agreement",result),
                          ("known_subtype_contingency",cells)]:
        pd.DataFrame(data).to_csv(target/f"{filename}.csv",index=False)
    return common


def main(target):
    target.mkdir(parents=True, exist_ok=True)
    ids_path = CAND/"affinity_patient_order.json"
    ids = read_json(ids_path)
    assert len(ids)==len(set(ids))==103
    pos = {p:i for i,p in enumerate(ids)}
    cc_manifest_path = CC/"resampling_manifest.json"
    manifest = read_json(cc_manifest_path)
    assert manifest["patient_ids"]==ids and manifest["candidate_ks"]==list(range(2,9))
    agg_path = AGENT/"multi_k/aggregation_manifest.json"
    agg = read_json(agg_path)
    assert agg["patient_order"]["sha256"]==hash_file(ids_path) and agg["candidate_signature"]==manifest["cache_signature"]
    matrix_paths = {k:CC/f"consensus_matrix_K{k}.npy" for k in manifest["candidate_ks"]}
    candidate_paths = {k:CC/f"consensus_hierarchical_K{k}.json" for k in matrix_paths}
    partitions = {k:read_json(path) for k,path in candidate_paths.items()}
    consensus = {k:matrix(path,len(ids)) for k,path in matrix_paths.items()}
    seen_path = CC/"pair_seen_counts.npy"
    seen = matrix(seen_path, len(ids))[np.triu_indices(len(ids), 1)]
    assert np.all((seen>0)&(seen<=manifest["patient_resampling"]["count"]))
    assert len({hash_file(p) for p in matrix_paths.values()})==7
    assert all(np.min(x)>=0 and np.max(x)<=1 for x in consensus.values())
    for k, paths in partitions.items():
        y = labels_from_sets(paths["candidate_sets"],ids)
        assert set(y.index)==set(ids) and y.nunique()==k
        assert adjusted_rand_score(y,pd.Series(paths["labels"]).reindex(y.index))==1
    candidate = {k:labels_from_sets(v["candidate_sets"],ids) for k,v in partitions.items()}
    distance_paths = {m:CAND/f"{m}_distance.npy" for m in CFG["modalities"]}
    distances = {m:matrix(p,len(ids)) for m,p in distance_paths.items()}
    for x in distances.values():
        assert np.min(x)>=-1e-8 and np.allclose(np.diag(x),0,atol=1e-8)
        np.maximum(x,0,out=x)
        np.fill_diagonal(x,0)
    paths = [ids_path,cc_manifest_path,seen_path,agg_path,*matrix_paths.values(),*candidate_paths.values(),*distance_paths.values(),
             CAND/"fused_similarity.npy",CAND/"fused_distance.npy",CAND/"affinity_cache.json",
             *(CAND/f"{m}_affinity.npy" for m in CFG["modalities"])]
    assert read_json(CAND/"affinity_cache.json")["patient_ids"]==ids
    for p in paths[-6:]:
        if p.suffix==".npy":
            matrix(p,len(ids))
    final_path = AGENT/"multi_k/patient_recurrence_subtypes.json"
    ours = labels_from_sets(read_json(final_path),ids,"subtype_id")
    assert ours.value_counts().sort_index().tolist()==[10,15,11,16,27]
    runs, run_audit = collect_usable_runs(str(MAIN))
    actual = {(r["initial_k"],r["repeat"]):r for r in runs}
    assert set(actual)=={(r["initial_k"],r["repeat"]) for r in agg["agent_runs"]}
    for row in agg["agent_runs"]:
        record = actual[row["initial_k"],row["repeat"]]
        source = Path(record["sets_path"])
        assert hash_file(source)==row["final_subtype_sets_sha256"]
        assert record["candidate_signature"]==agg["candidate_signature"]
        assert record["input_signature"]==row["agent_input_signature"]
        paths.extend([source,Path(record["run_root"])/"runtime_trace.jsonl",
                      Path(record["run_root"])/"final_partition_sets.json"])
    families, known, named, coverage, missing_drivers, additional = source_data(ids)
    tracked_paths = sorted(set(paths+[final_path,*named.values(),*additional]))
    output_json(target/"data_audit.json",dict(source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                patient_ids=ids, n_core=len(ours), n_candidate=len(ids), source_files=[
                    dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=hash_file(p)) for p in tracked_paths],
                named_sources={k:str(v.relative_to(ROOT)) for k,v in named.items()}, coverage=coverage,
                known_valid_on_103={k:len(v) for k,v in known.items()}, missing_driver_columns=missing_drivers,
                consensus_pair_resampling=dict(n=len(seen),min_seen=int(seen.min()),max_seen=int(seen.max())),
                modalities=CFG["modalities"], production_cc={k:v for k,v in manifest.items() if k!="patient_ids"},
                aggregation_parameters=agg["parameters"], agent_runs=run_audit, config=CFG))
    best = k_selection(ids,candidate,consensus,target)
    outputs = experiment_agent(target,ids,pos,consensus,distances,candidate,partitions,ours,runs,agg,families,best)
    experiment_known(target,known,ours,pos,consensus[best],distances,families)
    print("Primary K",best,"and no-Agent recurrence coverage",len(outputs))


def experiment_agent(target, ids, pos, consensus, distances, candidate, partitions, ours, runs, agg, families, best):
    observations = collect_accept_observations(runs,set(ids))
    options = agg["parameters"]["patient_recurrence"]
    restored, _ = select_patient_recurrence_subtypes(observations,ids,**options)
    assert labels_from_sets(restored,ids,"subtype_id").equals(ours)
    raw = [dict(observation_id=f"K{r['initial_k']}_repeat{r['repeat']}_{c['set_id']}",
                initial_k=r["initial_k"], repeat=r["repeat"], member_ids=set(c["member_ids"]))
           for r in runs for c in partitions[r["initial_k"]]["candidate_sets"]]
    frozen, recurrence_pairs = select_patient_recurrence_subtypes(raw,ids,**options)
    recurrence = labels_from_sets(frozen,ids,"subtype_id")
    output_json(target/"no_agent_recurrence.json",dict(parameters=options, match_completed_run_slots=True,
                n=len(recurrence), k=recurrence.nunique(), subtypes=frozen,
                unassigned=sorted(set(ids)-set(recurrence.index)), input_observations=len(raw)))
    pd.DataFrame(recurrence_pairs).to_csv(target/"no_agent_recurrence_pairs.csv",index=False)
    result, patients, pairs = [], [], []
    confidence = {}
    def record(name, labels, evaluation_k, scope, source_k=None):
        metrics, samples = structure(labels,pos,consensus[evaluation_k],distances)
        result.append(dict(method=name,scope=scope,consensus_k=evaluation_k,source_k=source_k,
                           cluster_sizes=json.dumps(labels.value_counts().sort_index().to_dict()),**metrics))
        patients.append(samples.join(labels).rename_axis("case_id").reset_index().assign(method=name,scope=scope))
        pairs.extend(dict(method=name,scope=scope,consensus_k=evaluation_k,**x)
                     for x in group_consensus(labels,pos,consensus[evaluation_k]))
    methods = {}
    for k in dict.fromkeys([best, CFG["fixed_k_control"]]):
        base = candidate[k]
        d = 1-consensus[k]
        np.fill_diagonal(d,0)
        rank = pd.Series(silhouettes(d[np.ix_([pos[p] for p in base.index],[pos[p] for p in base.index])],base),
                         index=base.index, name="confidence").rename_axis("case_id").reset_index()
        rank = rank.sort_values(["confidence","case_id"],ascending=[False,True])
        rank["rank"] = range(1,len(rank)+1)
        rank["filtered_selected"] = rank["rank"]<=len(ours)
        rank["source_k"] = k
        confidence[k] = rank
        prefix = "Baseline" if k==best else "FixedK5"
        variants = {f"{prefix}-All":base, f"{prefix}-Matched":base.reindex(ours.index),
                    f"{prefix}-Filtered":base.loc[rank.loc[rank.filtered_selected,"case_id"]].sort_index()}
        methods.update(variants)
        for name, y in variants.items():
            record(name,y,best,"primary_common_matrix",k)
            if k!=best:
                record(name,y,k,"fixed_k5_matrix",k)
    record("Ours",ours,best,"primary_common_matrix")
    record("No-Agent-Recurrence",recurrence,best,"primary_common_matrix")
    if best!=CFG["fixed_k_control"]:
        record("Ours",ours,CFG["fixed_k_control"],"fixed_k5_matrix")
    for name in ["Baseline-Filtered", "FixedK5-Filtered"]:
        if name in methods:
            common = sorted(set(ours.index)&set(methods[name].index))
            record(name,methods[name].loc[common],best,f"shared_{name}")
            record("Ours",ours.loc[common],best,f"shared_{name}")
    if len(recurrence):
        common = sorted(set(recurrence.index)&set(ours.index))
        record("No-Agent-Recurrence",recurrence.loc[common],best,"recurrence_shared_patients")
        record("Ours",ours.loc[common],best,"recurrence_shared_patients")
    table = pd.DataFrame(result)
    table.to_csv(target/"agent_comparison.csv",index=False)
    pd.DataFrame(pairs).to_csv(target/"agent_consensus_group_pairs.csv",index=False)
    append_frame(target/"agent_patient_silhouettes.csv",patients)
    pd.concat(confidence.values()).to_csv(target/"baseline_patient_confidence.csv",index=False)
    pd.DataFrame({**methods,"Ours":ours,"No-Agent-Recurrence":recurrence},index=ids).rename_axis("case_id").to_csv(target/"agent_partition_memberships.csv")
    driver_hallmark = {k:families[k] for k in ("driver","hallmark")}
    technical = {"technical":families["technical"]}
    statistical, group_details = [], []
    def test(scope, labels, blocks):
        frame, detail = feature_tests(labels,blocks,CFG["permutations"],CFG["seed"])
        statistical.append(frame.assign(scope=scope))
        group_details.append(detail.assign(scope=scope))
    blocks = {**driver_hallmark,**technical}
    for method,y in {**methods,"Ours":ours,"No-Agent-Recurrence":recurrence}.items():
        test("method_own_cohort",{method:y},blocks)
    for method in ["Baseline-Matched","Baseline-Filtered","FixedK5-Matched","FixedK5-Filtered"]:
        if method in methods:
            test(f"shared_{method}",{method:methods[method],"Ours":ours},blocks)
    if len(recurrence):
        test("shared_recurrence",{"No-Agent-Recurrence":recurrence,"Ours":ours},blocks)
    paired_rows, paired_groups, operations, paired_cases = [], [], [], []
    for r in runs:
        k,repeat = r["initial_k"],r["repeat"]
        run_id = f"K{k}_repeat{repeat}"
        directory = Path(r["run_root"])
        trace = [json.loads(line) for line in (directory/"runtime_trace.jsonl").read_text().splitlines()]
        start = next(x for x in trace if x["event"]=="run_started")
        assert start["candidate_signature"]==agg["candidate_signature"]
        assert start["input_signature"]==r["input_signature"]
        assert {o["set_id"]:o["member_n"] for o in start["initial_partition"]} == {
            str(g):int(n) for g,n in candidate[k].value_counts().items()}
        final = labels_from_sets(read_json(directory/"final_partition_sets.json"),ids)
        accepted = labels_from_sets(read_json(Path(r["sets_path"])),ids)
        assert final.reindex(accepted.index).equals(accepted)
        before = candidate[k].reindex(accepted.index)
        left,left_samples = structure(before,pos,consensus[k],distances)
        right,right_samples = structure(accepted,pos,consensus[k],distances)
        stable = set(accepted.index)
        for p in ids:
            paired_cases.append(dict(run_id=run_id,case_id=p,initial_label=candidate[k].at[p],
                                     final_partition_label=final.get(p),accepted_label=accepted.get(p),
                                     before_silhouettes=left_samples.loc[p].to_json() if p in stable else None,
                                     after_silhouettes=right_samples.loc[p].to_json() if p in stable else None))
        changes = [x for x in trace if x["event"]=="revision_applied"]
        for x in changes:
            item = x["revision_result"]
            operations.append(dict(run_id=run_id,round=x["round"],operation=x["operation"],
                                   target_ids=json.dumps(item["target_ids"]),
                                   new_set_ids=json.dumps(item["new_set_ids"]),
                                   metric_refs=json.dumps(item["metric_refs"]),
                                   old_partition=json.dumps(x["old_partition"]),
                                   new_partition=json.dumps(x["new_partition"])))
        info = dict(run_id=run_id,initial_k=k,repeat=repeat,retained_n=len(accepted),excluded_n=len(ids)-len(accepted),
                    initial_k_full=candidate[k].nunique(),initial_k_retained=before.nunique(),
                    final_partition_k=final.nunique(),accepted_k=accepted.nunique(),revisions=len(changes),
                    before_after_ari=adjusted_rand_score(before,accepted) if len(accepted)>1 else np.nan,
                    initial_sizes_retained=json.dumps(before.value_counts().sort_index().to_dict()),
                    accepted_sizes=json.dumps(accepted.value_counts().sort_index().to_dict()))
        row = info.copy()
        for metric in left:
            row[f"before_{metric}"] = left[metric]
            row[f"after_{metric}"] = right[metric]
            row[f"delta_{metric}"] = right[metric]-left[metric]
        paired_rows.append(row)
        for stage,y in [("before",before),("after",accepted)]:
            paired_groups.extend(dict(run_id=run_id,stage=stage,**x) for x in group_consensus(y,pos,consensus[k]))
        test(run_id,{"before":before,"after":accepted},blocks)
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(target/"agent_paired_comparison.csv",index=False)
    pd.DataFrame(paired_cases).to_csv(target/"agent_run_memberships.csv",index=False)
    pd.DataFrame(paired_groups).to_csv(target/"agent_paired_consensus_group_pairs.csv",index=False)
    pd.DataFrame(operations).to_csv(target/"agent_revision_operations.csv",index=False)
    stat = pd.concat(statistical,ignore_index=True)
    stat[stat.family!="technical"].to_csv(target/"agent_biological_comparison.csv",index=False)
    stat[stat.family=="technical"].to_csv(target/"agent_confounder_comparison.csv",index=False)
    append_frame(target/"agent_biological_group_profiles.csv",group_details)
    changes = []
    structural_metrics = [c.removeprefix("delta_") for c in paired if c.startswith("delta_")
                          and c not in {"delta_n","delta_k","delta_coverage"}]
    for row in paired.itertuples():
        for m in structural_metrics:
            changes.append(dict(run_id=row.run_id,initial_k=row.initial_k,metric=m,
                                delta=getattr(row,f"delta_{m}"),
                                direction=-1 if m=="consensus_inter" or "negative" in m else 1))
    paired_stat = stat[stat.method.isin(["before","after"])].pivot(index=["scope","family","feature","n"],columns="method",values="effect").reset_index()
    paired_stat["delta"] = paired_stat["after"]-paired_stat["before"]
    paired_stat.to_csv(target/"agent_paired_effect_deltas.csv",index=False)
    paired_stat[paired_stat.family!="technical"].groupby(["scope","family"],sort=True).agg(
        features=("feature","size"), paired_estimable=("delta","count"),
        mean_delta=("delta","mean"), median_delta=("delta","median"),
    ).reset_index().to_csv(target/"agent_paired_biological_summary.csv",index=False)
    for row in paired_stat.itertuples():
        changes.append(dict(run_id=row.scope,initial_k=int(row.scope.split("_")[0][1:]),
                            metric=f"{row.family}/{row.feature}",delta=row.delta,
                            direction=-1 if row.family=="technical" else 1))
    frame = pd.DataFrame(changes)
    stats = []
    for category in ["all",*sorted(frame.initial_k.unique())]:
        local = frame if category=="all" else frame[frame.initial_k==category]
        for metric,values in local.groupby("metric"):
            delta = values.delta.dropna()
            direction = values.direction.iloc[0]
            stats.append(dict(initial_k=category,metric=metric,n_total=len(values),n_valid=len(delta),
                              mean=delta.mean(),median=delta.median(),q1=delta.quantile(.25),q3=delta.quantile(.75),
                              improved_fraction=(delta*direction>1e-12).mean(),tied_fraction=(delta.abs()<=1e-12).mean()))
    pd.DataFrame(stats).to_csv(target/"agent_paired_summary.csv",index=False)
    write_case(target,runs,pos,consensus,distances,ids)
    return recurrence


def write_case(target,runs,pos,consensus,distances,ids):
    run = next(r for r in runs if (r["initial_k"],r["repeat"])==(4,1))
    path = Path(run["run_root"])/"runtime_trace.jsonl"
    trace = [json.loads(line) for line in path.read_text().splitlines()]
    revision = next(x for x in trace if x["event"]=="revision_applied" and x["operation"]=="merge")
    result = revision["revision_result"]
    refs = result["metric_refs"]
    tools = []
    for x in trace:
        if x["event"]=="tool_result" and x["round"]<=revision["round"]:
            if set(x.get("target_ids",[]))==set(result["target_ids"]):
                tools.append(x)
    stages = {}
    for stage in ["old","new"]:
        sets = json.loads(result[f"{stage}_partition_signature"])
        y = labels_from_sets(sets,ids)
        stages[stage] = structure(y,pos,consensus[run["initial_k"]],distances)[0]
    plans = [x for x in trace if x["event"]=="router_plan" and x["round"]==revision["round"]]
    requests = [x for x in trace if x["event"]=="router_plan" and x["round"]<revision["round"]
                and any(set(q.get("target_ids",[]))==set(result["target_ids"])
                        for q in x["plan"].get("evidence_requests",[]))]
    output_json(target/"agent_case_k4_repeat1.json",dict(source=str(path.relative_to(ROOT)),round=revision["round"],
                decision=plans,evidence_requests=requests,pair_tool_results=tools,
                revision=revision,metric_refs=refs,metrics=stages))


def experiment_known(target, known, ours, pos, consensus, distances, families):
    common = agreement(known,ours,target)
    groups = {**known,"Ours":ours}
    common_labels = {m:y.loc[common] for m,y in groups.items()}
    rows, samples = [], []
    for name, labels in common_labels.items():
        metrics, individual = structure(labels,pos,consensus,distances)
        rows.append(dict(method=name,cluster_sizes=json.dumps(labels.value_counts().sort_index().to_dict()),**metrics))
        samples.append(individual.join(labels).rename_axis("case_id").reset_index().assign(method=name))
    pd.DataFrame(rows).to_csv(target/"known_subtype_comparison.csv",index=False)
    append_frame(target/"known_subtype_patient_silhouettes.csv",samples)
    blocks = {k:v for k,v in families.items() if k!="technical"}
    stats, profiles = feature_tests(common_labels,blocks,CFG["permutations"],CFG["seed"])
    # Use a single 455-test BH family for CT radiomics, with feature classes retained for summaries.
    radio = stats.family.str.startswith("radiomics_")
    stats.loc[radio,"q"] = stats.loc[radio].groupby("method")["p"].transform(bh_adjust)
    stats.to_csv(target/"known_subtype_biological_comparison.csv",index=False)
    profiles.to_csv(target/"known_subtype_biological_group_profiles.csv",index=False)
    effect_summary(stats,["method","family"]).to_csv(target/"known_subtype_effect_summary.csv",index=False)
    all_radio = stats[radio].assign(family="radiomics_all")
    effect_summary(all_radio,["method","family"]).to_csv(target/"known_subtype_radiomics_overall.csv",index=False)
    nested_stats, nested_profiles, nested_counts, co_mutation = [], [], [], []
    driver = families["driver"][0].dropna(axis=1,how="all")
    for reference, labels in known.items():
        for label, patients in labels[labels.index.isin(ours.index)].groupby(labels):
            y = ours.loc[patients.index]
            eligible = y.value_counts()
            included = y[y.isin(eligible.index[eligible>=CFG["within_known_min_group_n"]])]
            for sid,n in eligible.items():
                nested_counts.append(dict(reference=reference,reference_group=label,ours_group=sid,n=n,
                                          nominal_inference_eligible=n>=CFG["within_known_min_group_n"]))
                states = driver.loc[y[y==sid].index].dropna()
                patterns = states.apply(lambda row: "+".join(row.index[row.eq(1)]) or "none_detected",axis=1)
                co_mutation.extend(dict(reference=reference,reference_group=label,ours_group=sid,
                                        driver_combination=pattern,n=count,assessed_n=len(states))
                                   for pattern,count in patterns.value_counts().items())
            # Save descriptive profiles for every fragment. Inference uses eligible groups and rechecks n per feature.
            infer,_ = feature_tests({"Ours":included},blocks,CFG["permutations"],CFG["seed"],
                                    min_group_n=CFG["within_known_min_group_n"])
            _,desc = feature_tests({"Ours":y},blocks,CFG["permutations"],CFG["seed"],min_group_n=len(y)+1)
            nested_stats.append(infer.assign(reference=reference,reference_group=label,n_reference=len(y)))
            nested_profiles.append(desc.assign(reference=reference,reference_group=label))
    nested = pd.concat(nested_stats,ignore_index=True)
    radio = nested.family.str.startswith("radiomics_")
    nested.loc[radio,"q"] = nested.loc[radio].groupby(["reference","reference_group"])["p"].transform(bh_adjust)
    nested.to_csv(target/"within_known_subtype_analysis.csv",index=False)
    append_frame(target/"within_known_subtype_group_profiles.csv",nested_profiles)
    pd.DataFrame(nested_counts).to_csv(target/"within_known_subtype_group_sizes.csv",index=False)
    pd.DataFrame(co_mutation).to_csv(target/"within_known_subtype_driver_combinations.csv",index=False)


def effect_summary(stats, keys):
    return stats.groupby(keys,sort=False).agg(
        features=("feature","size"),estimable=("effect","count"),
        mean_effect=("effect","mean"),median_effect=("effect","median"),
        q1_effect=("effect",lambda s:s.quantile(.25)),q3_effect=("effect",lambda s:s.quantile(.75)),
        significant_q=("q",lambda s:(s<CFG["alpha"]).sum()),
    ).reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=HERE/"outputs")
    main(parser.parse_args().output_dir)
