"""Native-space tumor anatomy and internal HU phenotypes in one CT read."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, cKDTree, distance
from scipy.stats import false_discovery_control, spearmanr
from skimage.measure import marching_cubes, mesh_surface_area

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import BASE, CONFIG, FIGS, PROJECT, stratified_permutation, summarize

ANATOMY = BASE / "ct_anatomical" / "outputs"
INTERNAL = BASE / "ct_internal" / "outputs"
HU = ["hu_median", "hu_p10", "hu_p90", "hu_iqr", "hu_p90_p10", "hu_mad"]
LOW = ["largest_low_fraction", "components_per_ml", "centrality", "moran_i"]
SHAPE = ["volume_ml", "diameter_mm", "sphericity", "elongation", "solidity", "surface_volume_mm_inv"]
SIX = ndi.generate_binary_structure(3, 1)
FULL = ndi.generate_binary_structure(3, 3)


def surface(mask):
    return mask & ~ndi.binary_erosion(mask, structure=SIX)


def shape_features(mask, affine):
    vertices, faces, _, _ = marching_cubes(np.pad(mask, 1), level=.5)
    vertices = nib.affines.apply_affine(affine, vertices - 1)
    area = mesh_surface_area(vertices, faces)
    volume = mask.sum()*abs(np.linalg.det(affine[:3, :3]))
    hull = ConvexHull(vertices)
    center_cov = np.cov(nib.affines.apply_affine(affine, np.argwhere(mask)), rowvar=False)
    eigen = np.linalg.eigvalsh(center_cov)
    return dict(volume_ml=volume/1000, diameter_mm=distance.pdist(vertices[hull.vertices]).max(),
                sphericity=np.pi**(1/3)*(6*volume)**(2/3)/area,
                elongation=np.sqrt(eigen[-2]/eigen[-1]), solidity=volume/hull.volume,
                surface_volume_mm_inv=area/volume)


def inside_hull(points, hull):
    # Use blocked half-space tests so large tumor surfaces do not allocate a dense full matrix.
    inside = np.zeros(len(points), dtype=bool)
    normals, offset = hull.equations[:, :3], hull.equations[:, 3]
    for start in range(0, len(points), 4096):
        slab = points[start:start+4096]
        inside[start:start+len(slab)] = np.all(slab @ normals.T + offset <= 1e-6, axis=1)
    return inside


def spatial_features(mask, image, spacing):
    distances = ndi.distance_transform_edt(np.pad(mask, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    grid = CONFIG["spatial_spacing_mm"]
    matrix = np.diag(grid / spacing)
    shape = tuple(np.floor((np.array(mask.shape)-1)*spacing/grid).astype(int)+1)
    resample = lambda array: ndi.affine_transform(array, matrix, output_shape=shape, order=0, prefilter=False)
    iso_mask = resample(mask)
    rows = []
    for pct in CONFIG["low_percentiles"]:
        threshold = np.percentile(image[mask], pct)
        low = mask & (image <= threshold)
        iso_low = resample(low)
        labels, n = ndi.label(iso_low, structure=SIX)
        fraction = iso_low.sum()/iso_mask.sum() if iso_mask.any() else np.nan
        row = dict(percentile=pct, threshold_hu=threshold, realized_native_fraction=low.sum()/mask.sum(),
                   iso_voxels=int(iso_mask.sum()), iso_low_voxels=int(iso_low.sum()))
        if n and 0 < fraction < 1 and low.sum() < mask.sum():
            counts = np.bincount(labels.ravel())[1:]
            z = iso_low.astype(float) - fraction
            cross, edges = 0., 0
            for axis in range(3):
                z1, z2 = np.moveaxis(z, axis, 0)[1:], np.moveaxis(z, axis, 0)[:-1]
                m = np.moveaxis(iso_mask, axis, 0)
                e = m[1:] & m[:-1]
                cross += (z1[e]*z2[e]).sum()
                edges += e.sum()
            row.update(largest_low_fraction=counts.max()/counts.sum(),
                       components_per_ml=n/(iso_mask.sum()*grid**3/1000),
                       centrality=distances[low].mean()/distances[mask].mean(),
                       moran_i=iso_mask.sum()*cross/(edges*(z[iso_mask]**2).sum()) if edges else np.nan,
                       spatial_status="computed")
        else:
            row["spatial_status"] = "degenerate_grid_or_HU_threshold"
        rows.append(row)
    return rows


def case(row):
    patient = row["patient_id"]
    key = {"patient_id":patient, "subtype":row["subtype"]}
    root = PROJECT / "output_kirc" / "ct_qc" / patient
    scan = json.loads((root / "selection_summary.json").read_text())["selected_series"]
    cached = json.loads((PROJECT / "output_kirc" / "ct_radiomics" / f"{patient}.json").read_text())["payload"]
    ct, roi = (nib.load(cached[k]) for k in ("ct_path", "mask_path"))
    mask_path = Path(cached["mask_path"])
    spacing = nib.affines.voxel_sizes(ct.affine)
    unit, _ = ct.header.get_xyzt_units()
    same = ct.shape == roi.shape and np.allclose(ct.affine, roi.affine, atol=1e-4, rtol=0)
    axes = ct.affine[:3,:3] / spacing
    aligned = same and np.allclose(axes.T @ axes, np.eye(3), atol=1e-4)
    dicom = next(iter(sorted(Path(scan["ct_source_path"]).glob("*.dcm"))), None)
    header = pydicom.dcmread(dicom, stop_before_pixels=True, specific_tags=[
        "SeriesInstanceUID", "Manufacturer", "ManufacturerModelName", "RescaleType"]) if dicom else None
    linked = header is not None and header.get("SeriesInstanceUID") == scan["series_uid"]
    device = str(header.get("Manufacturer", "")).strip().upper() if linked else ""
    info = dict(key, phase=scan["inferred_phase"], phase_source=scan["phase_source"],
                series_uid=scan["series_uid"], spacing_x_mm=spacing[0], spacing_y_mm=spacing[1],
                spacing_z_mm=spacing[2], manufacturer=device or None,
                scanner_model=header.get("ManufacturerModelName") if linked else None,
                dicom_series_header_match=linked,
                dicom_rescale_type=header.get("RescaleType") if linked else None,
                geometry_valid=same, orthogonal_grid=aligned,
                nifti_spatial_unit=unit, mask_path=str(mask_path.relative_to(PROJECT)),
                hu_slope=ct.dataobj.slope, hu_intercept=ct.dataobj.inter, original_qc_flags=row["technical_review_flags"])
    binary = np.asarray(roi.dataobj) == int(cached["label"])
    total = int(binary.sum())
    volumes = np.prod(spacing)
    info["tumor_volume_ml"] = total*abs(np.linalg.det(roi.affine[:3,:3]))/1000
    if total:
        box = ndi.find_objects(binary.view("uint8"))[0]
        bounds = np.array([[s.start, s.stop] for s in box])
        cropped = binary[box]
        _, n = ndi.label(cropped, structure=FULL)
    else:
        n = 0
    info["tumor_component_count"] = n
    reasons = []
    if not aligned or unit not in ("mm", "unknown"):
        reasons.append("geometry")
    if total != cached["mask_voxel_count"] or total < 100:
        reasons.append("mask_voxel_count")
    if row["technical_review_flags"] != "未触发预设标记":
        reasons.append("existing_mask_flag")
    if n != 1:
        reasons.append("component_count")
    if total and ((bounds[:,0] == 0).any() or (bounds[:,1] == ct.shape).any()):
        reasons.append("mask_contacts_scan_boundary")
    internal = dict(info)
    anatomy = dict(info, kidney_side=None, kidney_volume_ml=None, tumor_kidney_distance_mm=None)
    features = dict(key)
    hu = dict(key, phase=info["phase"], spacing_z_mm=spacing[2], manufacturer=device or None)
    sensitivity = []
    if not reasons:
        image = np.asarray(ct.dataobj[box], dtype=np.float32)
        values = image[cropped]
        unusual = np.mean((values < -500) | (values > 1000))
        internal.update(roi_extreme_hu_fraction=unusual, image_min_hu=values.min(), image_max_hu=values.max())
        hu_reasons = ([] if np.isfinite(values).all() and scan["nifti_qc_pass"] and unusual <= .01 else ["HU_qc"])
        if not hu_reasons:
            p10, p25, md, p75, p90 = np.percentile(values, [10,25,50,75,90])
            hu.update(dict(zip(HU, [md,p10,p90,p75-p25,p90-p10,np.median(np.abs(values-md))])))
            sensitivity = [dict(key, **x, phase=info["phase"], spacing_z_mm=spacing[2]) for x in spatial_features(cropped,image,spacing)]
            hu.update({k:v for k,v in next(x for x in sensitivity if x["percentile"]==20).items() if k in LOW})
    else:
        hu_reasons = []
    final_internal = reasons + hu_reasons
    internal.update(qc_status="excluded" if final_internal else "pass", qc_reason="|".join(final_internal))

    kidney_reasons = []
    if total and aligned:
        directory = Path(scan["totalseg_output_dir"])
        kidneys = {}
        tumor_points = nib.affines.apply_affine(roi.affine, np.argwhere(surface(cropped)) + bounds[:,0])
        for side in ("left", "right"):
            path = directory / f"kidney_{side}.nii.gz"
            if not path.is_file():
                kidney_reasons.append(f"missing_{side}_mask")
                continue
            kimg = nib.load(path)
            if kimg.shape != ct.shape or not np.allclose(kimg.affine, ct.affine, atol=1e-4, rtol=0):
                kidney_reasons.append(f"{side}_geometry")
                continue
            km = np.asarray(kimg.dataobj) > 0
            if not km.any():
                kidney_reasons.append(f"{side}_empty")
                continue
            kb = ndi.find_objects(km.view("uint8"))[0]
            start = np.array([s.start for s in kb])
            xyz = nib.affines.apply_affine(kimg.affine, np.argwhere(surface(km[kb])) + start)
            overlap = int(np.count_nonzero(km[box] & cropped))
            nearest = 0. if overlap else cKDTree(xyz).query(tumor_points)[0].min()
            anatomy.update({f"{side}_volume_ml":km.sum()*volumes/1000, f"{side}_distance_mm":nearest,
                            f"{side}_overlap_voxels":overlap})
            kidneys[side] = (overlap, nearest, xyz)
        if len(kidneys) == 2:
            ranked = sorted(kidneys, key=lambda s: (-kidneys[s][0], kidneys[s][1]))
            side, other = ranked
            overlap, nearest, xyz = kidneys[side]
            if (overlap and kidneys[other][0]) or (not overlap and kidneys[other][1]-nearest < CONFIG["kidney_side_margin_mm"]):
                kidney_reasons.append("kidney_side_ambiguous")
            if nearest > CONFIG["kidney_distance_review_mm"]:
                kidney_reasons.append("separated_from_kidney")
            if not kidney_reasons:
                anatomy.update(kidney_side=side, kidney_volume_ml=anatomy[f"{side}_volume_ml"],
                               tumor_kidney_distance_mm=nearest)
                if not reasons:
                    aff = roi.affine.copy()
                    aff[:3,3] = nib.affines.apply_affine(roi.affine, bounds[:,0])
                    features.update(shape_features(cropped, aff))
                    points = nib.affines.apply_affine(aff, np.argwhere(cropped))
                    k_hull = ConvexHull(xyz)
                    features["exo_hull_exploratory"] = 1 - inside_hull(points, k_hull).mean()
    anatomy.update(qc_status="excluded" if reasons or kidney_reasons else "pass",
                   qc_reason="|".join(reasons+kidney_reasons))
    anatomy["renal_geometry_valid"] = all(f"{side}_volume_ml" in anatomy for side in ("left", "right"))
    return anatomy, features, internal, hu, sensitivity


def validation(features, anatomy):
    source = pd.read_csv(FIGS / "phenotype_image_review" / "source_TCIA_Radiogenomics.csv", index_col=0)
    data = anatomy[["patient_id","subtype","series_uid","kidney_side"]].merge(
        features[["patient_id", "exo_hull_exploratory"]], on="patient_id", how="left")
    data = data.join(source[["Side","GrowthPattern"]], on="patient_id").dropna(subset=["GrowthPattern"])
    data["expert_ordinal"] = data.GrowthPattern.map({"Entirely Endophytic":0,"<50% exophytic":1,">= 50% exophytic":2})
    bindings = ANATOMY.parent / "confirmed_tcia_lesions.csv"
    data["expert_target_confirmed"] = False
    if bindings.is_file():
        confirmed = pd.read_csv(bindings).dropna(subset=["evidence"])
        links = pd.MultiIndex.from_frame(confirmed[["patient_id","series_uid"]])
        data["expert_target_confirmed"] = pd.MultiIndex.from_frame(data[["patient_id","series_uid"]]).isin(links)
    data["validation_eligible"] = (data.expert_target_confirmed & data.exo_hull_exploratory.notna() &
                                   data.kidney_side.eq(data.Side.str.lower()))
    data["validation_reason"] = np.select([~data.expert_target_confirmed, data.exo_hull_exploratory.isna(),
            ~data.kidney_side.eq(data.Side.str.lower())], ["no_verified_scan_lesion_link","anatomical_qc","laterality_mismatch"],
            default="eligible")
    data.to_csv(ANATOMY / "ct_exophytic_validation.csv", index=False)
    eligible = data.loc[data.validation_eligible]
    records = []
    if len(eligible) >= 3 and eligible.expert_ordinal.nunique() > 1 and eligible.exo_hull_exploratory.nunique() > 1:
        r = spearmanr(eligible.expert_ordinal, eligible.exo_hull_exploratory)
        records.append(dict(category="all", n=len(eligible), spearman_r=r.statistic, p=r.pvalue))
    for category, g in eligible.groupby("GrowthPattern"):
        q1, median, q3 = g.exo_hull_exploratory.quantile([.25,.5,.75])
        records.append(dict(category=category, n=len(g), q1=q1, median=median, q3=q3))
    pd.DataFrame(records or [dict(category="not_estimable", n=len(eligible))]).to_csv(
        ANATOMY / "ct_exophytic_validation_metrics.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    source = FIGS / "phenotype_image_review" / "technical_audit_79.csv"
    cohort = pd.read_csv(source)
    assert cohort.patient_id.is_unique and cohort.groupby("subtype").size().tolist() == [10,15,11,16,27]
    for folder in (ANATOMY, INTERNAL):
        folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(case, cohort.to_dict("records")))
    anatomy, features, internal, hu = [pd.DataFrame(x) for x in zip(*(r[:4] for r in records))]
    sensitivity = pd.DataFrame([i for r in records for i in r[4]])
    for folder, tables in [(ANATOMY, {"ct_anatomical_qc":anatomy,"ct_anatomical_patient_features":features}),
                           (INTERNAL, {"ct_internal_qc":internal,"ct_internal_patient_features":hu,
                                       "ct_internal_threshold_sensitivity":sensitivity})]:
        for name, table in tables.items():
            table.to_csv(folder / f"{name}.csv", index=False)
    summarize(features, SHAPE, "anatomical_QC", contrasts=True).to_csv(ANATOMY / "ct_anatomical_subtype_summary.csv", index=False)
    canonical = hu.loc[hu.phase.isin(CONFIG["known_phases"])]
    frames = [summarize(x, HU+LOW, str(phase)) for phase,x in canonical.groupby("phase")]
    frames.append(summarize(hu, LOW, "all_phases_relative_descriptive", contrasts=True))
    for p, rows in sensitivity.groupby("percentile"):
        frames.append(summarize(rows, LOW, f"relative_p{p}_descriptive"))
    pd.concat(frames).to_csv(INTERNAL / "ct_internal_subtype_summary.csv", index=False)
    hu["spacing_band"] = np.where(hu.spacing_z_mm <= 2, "<=2mm", ">2mm")
    known = hu.loc[hu.phase.isin(CONFIG["known_phases"])]
    tests = pd.concat([stratified_permutation(known, HU+LOW, strata, CONFIG["phase_permutations"])
            for strata in (["phase"], ["phase","spacing_band"], ["phase","manufacturer"])], ignore_index=True)
    if not tests.empty:
        tests["q_within_stratification"] = tests.groupby("strata").permutation_p.transform(false_discovery_control)
    tests.to_csv(INTERNAL / "ct_internal_technical_sensitivity.csv", index=False)
    validation(features, anatomy)
    print(f"CT-1 {anatomy.qc_status.eq('pass').sum()}/79; CT-2 {internal.qc_status.eq('pass').sum()}/79")


if __name__ == "__main__":
    main()
