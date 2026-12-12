"""Reproduce CT selection sensitivity and export WSI annotation windows."""
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import chi2_contingency

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "ct_anatomical")]
from summarize import BASE, CONFIG, PROJECT, FIGS, summarize
from analyze import SHAPE, shape_features

OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
CT = BASE / "ct_anatomical" / "outputs"
NUC = BASE / "pathology_nuclei" / "outputs"


def ct_review():
    qc = pd.read_csv(CT / "ct_anatomical_qc.csv")
    original = pd.read_csv(CT / "ct_anatomical_patient_features.csv")
    source = FIGS / "phenotype_image_review"
    audit = pd.read_csv(source / "technical_audit_79.csv")
    notes = pd.read_csv(HERE / "ct_visual_notes.tsv", sep="\t")
    passed = qc.qc_status.eq("pass")
    assert len(qc)==79 and notes.patient_id.is_unique and set(notes.patient_id)==set(qc.loc[~passed,"patient_id"])
    fields = ["patient_id","largest_component_fraction","second_component_fraction","union_extent_max_mm"]
    review = qc.loc[~passed].merge(audit[fields],on="patient_id",validate="one_to_one")
    review = review.merge(notes,on="patient_id",validate="one_to_one")
    review["small_side_overlap_fraction"] = (review[["left_overlap_voxels","right_overlap_voxels"]].min(axis=1)
        / review[["left_overlap_voxels","right_overlap_voxels"]].sum(axis=1)).where(review.renal_geometry_valid)
    review["auxiliary_only_sensitivity"] = (review.qc_reason.eq("right_empty") & review.tumor_component_count.eq(1)
        & review.left_overlap_voxels.gt(0) & review.geometry_valid & review.orthogonal_grid)
    review["extent_only_sensitivity"] = (review.qc_reason.eq("existing_mask_flag")
        & review.original_qc_flags.eq("union范围超过200mm") & review.tumor_component_count.eq(1)
        & review.geometry_valid & review.orthogonal_grid)
    review["clinical_restoration_status"] = "not_independently_adjudicated"
    review["visual_evidence_page"] = review.patient_id.map(lambda case: f"../../../phenotype_image_review/case_pages/{case}.png")
    review.to_csv(OUT / "ct_excluded_case_review.csv",index=False,encoding="utf-8-sig")

    candidates = []
    for row in review.loc[review.auxiliary_only_sensitivity | review.extent_only_sensitivity].itertuples():
        cache = PROJECT / "output_kirc" / "ct_radiomics" / f"{row.patient_id}.json"
        origin = json.loads(cache.read_text())["payload"]
        roi = nib.load(PROJECT / row.mask_path)
        mask = np.asarray(roi.dataobj) == int(origin["label"])
        box = ndi.find_objects(mask.view("uint8"))[0]
        affine = roi.affine.copy()
        affine[:3,3] = nib.affines.apply_affine(roi.affine,[s.start for s in box])
        if ndi.label(mask[box],np.ones((3,3,3),dtype=bool))[1]!=1:
            raise ValueError(f"Case {row.patient_id} has more than one component")
        candidates.append(dict(patient_id=row.patient_id,subtype=row.subtype,
            candidate_scope="auxiliary_only" if row.auxiliary_only_sensitivity else "extent_only",
            **shape_features(mask[box],affine)))
    cand = pd.DataFrame(candidates)
    tables = []
    for scope, restorations in [("original",[]), ("auxiliary_only",["auxiliary_only"]),
                               ("extent_only",["extent_only"]), ("both_probes",["auxiliary_only","extent_only"])]:
        add = cand.loc[cand.candidate_scope.isin(restorations)].set_index("patient_id")[SHAPE]
        data = original.set_index("patient_id").copy()
        data.update(add)
        tables.append(summarize(data,SHAPE,scope,contrasts=True))
    cand.to_csv(OUT / "ct_sensitivity_candidates.csv",index=False)
    pd.concat(tables).to_csv(OUT / "ct_shape_sensitivity.csv",index=False)
    coverage = qc.groupby("subtype").agg(total_n=("patient_id","size"),pass_n=("qc_status",lambda s:s.eq("pass").sum()))
    coverage["excluded_n"] = coverage.total_n - coverage.pass_n
    coverage["pass_fraction"] = coverage.pass_n/coverage.total_n
    observed = coverage[["pass_n","excluded_n"]].to_numpy()
    stat, _, _, expected = chi2_contingency(observed,correction=False)
    rng = np.random.default_rng(CONFIG["seed"])
    sims = rng.multivariate_hypergeometric(coverage.total_n.to_numpy(),int(coverage.pass_n.sum()),19999)
    sim_table = np.stack([sims,coverage.total_n.to_numpy()-sims],axis=2)
    null = ((sim_table-expected)**2/expected).sum(axis=(1,2))
    coverage.to_csv(OUT / "ct_qc_coverage.csv")
    pd.DataFrame([dict(statistic=stat,permutation_p=(np.count_nonzero(null>=stat-1e-12)+1)/20000,
                       draws=19999)]).to_csv(OUT / "ct_qc_coverage_permutation.csv",index=False)
    reasons = review.assign(reason=review.qc_reason.str.split("|")).explode("reason")
    reasons.groupby(["subtype","reason"]).size().rename("n").to_csv(OUT / "ct_exclusion_reasons.csv")


def nuclei_review():
    qc = pd.read_csv(NUC / "nuclei_segmentation_qc.csv")
    notes = pd.read_csv(HERE / "nuclear_visual_notes.tsv",sep="\t")
    inst = pd.read_parquet(NUC / "nuclei_instances_pilot.parquet")
    report = qc.merge(notes,on=["patient_id","field"],validate="one_to_one")
    assert len(report)==len(qc)==9
    report["coordinate_overlay"] = "visually_aligned_at_review_scale"
    report["independent_instance_reference"] = "missing"
    report["approved_for_cohort"] = False
    folder = OUT / "nuclear_review_geojson"
    folder.mkdir(exist_ok=True)
    windows = []
    for (patient,field), cells in inst.groupby(["patient_id","field"]):
        cell = cells.iloc[0]
        name = f"{patient}_r{field}"
        origin = np.array([cell.origin_level0_x,cell.origin_level0_y])
        extent = np.rint(256/np.array([cell.native_mpp_x,cell.native_mpp_y]))
        features = []
        for i,start in enumerate([256,512],1):
            coords = (np.array([[start,start],[start+256,start],[start+256,start+256],[start,start+256],[start,start]])
                      *extent/1024 + origin).tolist()
            identifier = f"{name}_w{i}"
            features.append(dict(type="Feature",id=identifier,geometry=dict(type="Polygon",coordinates=[coords]),
                                 properties=dict(objectType="annotation",name=identifier)))
            windows.append(dict(patient_id=patient,field=field,window_id=identifier,wsi=cell.wsi,
                                vertices_level0_xy=json.dumps(coords),reader_status="awaiting_independent_review"))
        (folder / f"{name}_reference_windows.geojson").write_text(json.dumps(dict(type="FeatureCollection",features=features)))
        predictions = []
        for i, nucleus in enumerate(cells.itertuples(),1):
            coords=json.loads(nucleus.contour_level0_xy_json)
            coords.append(coords[0])
            predictions.append(dict(type="Feature",geometry=dict(type="Polygon",coordinates=[coords]),
                                    properties=dict(objectType="detection",name=f"CellViT_{i}")))
        (folder / f"{name}_predictions.geojson").write_text(json.dumps(dict(type="FeatureCollection",features=predictions)))
    report.to_csv(OUT / "nuclei_overlay_review.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(windows).to_csv(OUT / "nuclei_reference_window_index.csv",index=False)


if __name__=="__main__":
    ct_review()
    nuclei_review()
