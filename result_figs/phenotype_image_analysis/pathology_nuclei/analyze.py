"""Apply the public CellViT-256 checkpoint to a bounded WSI QC pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from openslide import OpenSlide
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree, distance
from skimage.measure import regionprops
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import BASE, FIGS, summarize

OUT = BASE / "pathology_nuclei" / "outputs"
CHECKPOINT_SHA256 = "ee3986922fc500353db3d7692c566e19e1c694c8f10e47cf49dfd90160fc3b2b"
METRICS = ["analyzed_tissue_area_mm2", "nuclei_count", "nuclear_density_per_mm2", "nuclear_area_median_um2",
           "nuclear_area_iqr_um2", "nuclear_area_cv", "nuclear_circularity_median",
           "nuclear_eccentricity_median", "nearest_neighbor_distance_median_um"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    sys.path.insert(0, str(args.code.resolve()))
    from models.segmentation.cell_segmentation.cellvit import CellViT256

    with args.checkpoint.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(handle.read()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError("Unexpected CellViT-256 checkpoint fingerprint")
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    conf = checkpoint["config"]
    model = CellViT256(None, conf["data.num_nuclei_classes"], conf["data.num_tissue_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.eval().to(args.device)

    region_root = FIGS / "phenotype_region_validation"
    fields = pd.read_csv(region_root / "wsi_fields.csv").query("fov_um == 256")
    cohort = pd.read_csv(region_root / "cohort_79.csv")
    fields = fields.merge(cohort, on="patient_id", validate="many_to_one")
    flagged = pd.read_csv(region_root / "flagged_regions_with_model_evidence.csv")[["patient_id", "field"]]
    priority = fields.merge(flagged, on=["patient_id", "field"]).assign(selection="tissue_identity_warning")
    base = (fields.loc[~fields.patient_id.isin(flagged.patient_id) & fields.clean_tissue_fraction.ge(.95)]
            .sort_values(["patient_id", "field"]).drop_duplicates("subtype").assign(selection="one_QC_field_per_subtype"))
    selected = pd.concat([base, priority]).sort_values(["subtype", "selection", "patient_id"])
    source = pd.read_csv(FIGS / "phenotype_image_review" / "source_provenance.csv")
    image_paths = source.loc[source.kind.isin(["wsi","grandqc_mask"])].pivot(index="patient_id", columns="kind", values="path")
    cell_rows, qc_rows = [], []
    size, margin = 1024, 16
    for row in selected.itertuples():
        paths = image_paths.loc[row.patient_id]
        with OpenSlide(paths.wsi) as slide:
            mpp = np.array([row.mpp_x,row.mpp_y])
            extent = np.rint((size*.25)/mpp).astype(int)
            origin = np.rint(np.array([row.center_x,row.center_y])-extent/2).astype(int)
            patch = slide.read_region(tuple(origin), 0, tuple(extent))
            rgb = Image.new("RGB", patch.size, "white")
            rgb.paste(patch, mask=patch.getchannel("A"))
            array = np.array(rgb.resize((size,size), Image.Resampling.LANCZOS))
            dims = np.array(slide.dimensions)
            effective_mpp = extent*mpp/size
        with Image.open(paths.grandqc_mask) as clean:
            coords = [(origin[i] + (np.arange(size)+.5)*extent[i]/size)*clean.size[i]/dims[i] for i in range(2)]
            x, y = [np.floor(c).astype(int) for c in coords]
            qi = np.asarray(clean)
            valid = ((x[None,:]>=0) & (x[None,:]<clean.size[0]) &
                     (y[:,None]>=0) & (y[:,None]<clean.size[1]))
            valid &= qi[np.ix_(np.clip(y,0,clean.size[1]-1),np.clip(x,0,clean.size[0]-1))] == 1
        valid[:margin] = valid[-margin:] = False
        valid[:, :margin] = valid[:, -margin:] = False
        tensor = torch.from_numpy(array).permute(2,0,1).float().unsqueeze(0).to(args.device)/255
        means = torch.tensor(conf["transformations.normalize.mean"], device=args.device).view(1,3,1,1)
        std = torch.tensor(conf["transformations.normalize.std"], device=args.device).view(1,3,1,1)
        with torch.inference_mode():
            tensor = (tensor-means)/std
            outputs = []
            for input_tensor in (tensor, tensor.flip([-1])):
                prediction = model(input_tensor)
                for name in ("nuclei_binary_map", "nuclei_type_map"):
                    prediction[name] = prediction[name].float().softmax(1)
                outputs.append(model.calculate_instance_map(prediction, magnification=40))
        (mask, info), (flipped_mask, _) = outputs
        mask = mask[0].numpy().astype(np.int32)
        detected = regionprops(mask)
        region = []
        for obj in detected:
            y, x = obj.centroid
            if not valid[min(int(y),size-1),min(int(x),size-1)]:
                continue
            if min(obj.bbox[:2]) == 0 or max(obj.bbox[2:]) >= size:
                continue
            cell = info[0][obj.label]
            contour = np.asarray(cell["contour"], dtype=float)
            if len(contour) < 3:
                continue
            physical = contour*effective_mpp
            perimeter = np.linalg.norm(physical - np.roll(physical,1,axis=0),axis=1).sum()
            # Pixel count for the area statistic, polygon area for circularity so both terms share a boundary.
            xy, yz = physical[:,0],physical[:,1]
            polygon_area = abs(xy @ np.roll(yz,-1)-yz @ np.roll(xy,-1))/2
            area = obj.area*np.prod(effective_mpp)
            region.append(dict(patient_id=row.patient_id, subtype=row.subtype, field=row.field,
                wsi=Path(paths.wsi).name, origin_level0_x=origin[0], origin_level0_y=origin[1],
                native_mpp_x=row.mpp_x, native_mpp_y=row.mpp_y,
                effective_mpp_x=effective_mpp[0],effective_mpp_y=effective_mpp[1],
                centroid_level0_x=origin[0]+x*extent[0]/size,
                centroid_level0_y=origin[1]+y*extent[1]/size,
                x_um=x*effective_mpp[0],y_um=y*effective_mpp[1],
                contour_level0_xy_json=json.dumps((contour*extent/size+origin).round(3).tolist(), separators=(",",":")),
                pannuke_prediction=int(cell["type"]), pannuke_score=float(cell["type_prob"]),
                area_um2=area, circularity=4*np.pi*polygon_area/perimeter**2 if perimeter > 0 else np.nan,
                eccentricity=obj.eccentricity))
        if len(region) > 1:
            nearest = cKDTree([(r["x_um"],r["y_um"]) for r in region]).query(
                [(r["x_um"],r["y_um"]) for r in region], k=2)[0][:,1]
            for nucleus, nn in zip(region, nearest):
                nucleus["nearest_neighbor_um"] = nn
        cell_rows.extend(region)
        flipped_points = []
        for obj in regionprops(flipped_mask[0].numpy().astype(np.int32)):
            y, x = obj.centroid
            x = size-1-x
            if valid[int(y),int(x)] and min(obj.bbox[:2]) > 0 and max(obj.bbox[2:]) < size:
                flipped_points.append((x*effective_mpp[0], y*effective_mpp[1]))
        offset = np.empty(0)
        if region and flipped_points:
            cost = distance.cdist([(r["x_um"],r["y_um"]) for r in region], flipped_points)
            first, second = linear_sum_assignment(np.where(cost <= 2, cost, 1e6))
            offset = cost[first, second]
            offset = offset[offset <= 2]
        analyzed_area = valid.sum()*np.prod(effective_mpp)/1e6
        qc_rows.append(dict(patient_id=row.patient_id,subtype=row.subtype,field=row.field,selection=row.selection,
            native_mpp_x=row.mpp_x,native_mpp_y=row.mpp_y, analyzed_tissue_area_mm2=analyzed_area,
            raw_instances=len(detected), retained_instances=len(region),
            flip_retained_instances=len(flipped_points), flip_matches_2um=len(offset),
            flip_f1_2um=2*len(offset)/max(1, len(region)+len(flipped_points)),
            flip_median_offset_um=np.median(offset) if len(offset) else np.nan,
            tissue_identity_status="not_professionally_confirmed",
            qc_status="pilot_predictions_pending_paired_nucleus_review"))
        print(row.subtype,row.patient_id,row.field,len(region),flush=True)
    qc = pd.DataFrame(qc_rows)
    nuclei = pd.DataFrame(cell_rows)
    qc.to_csv(OUT / "nuclei_segmentation_qc.csv", index=False)
    nuclei.to_parquet(OUT / "nuclei_instances_pilot.parquet", index=False)
    patients = []
    for (patient, group), blocks in qc.groupby(["patient_id","subtype"]):
        cells = nuclei.loc[nuclei.patient_id.eq(patient)]
        area = blocks.analyzed_tissue_area_mm2.sum()
        q1, median, q3 = cells.area_um2.quantile([.25,.5,.75])
        patients.append(dict(patient_id=patient,subtype=group,field=int(blocks.field.iloc[0]),
            analyzed_tissue_area_mm2=area,nuclei_count=len(cells),
            nuclear_density_per_mm2=len(cells)/area,nuclear_area_median_um2=median,nuclear_area_iqr_um2=q3-q1,
            nuclear_area_cv=cells.area_um2.std(ddof=0)/cells.area_um2.mean(),
            nuclear_circularity_median=cells.circularity.median(),nuclear_eccentricity_median=cells.eccentricity.median(),
            nearest_neighbor_distance_median_um=cells.nearest_neighbor_um.median(),
            data_status="pilot_all_nuclei_not_tumor_specific"))
    data = pd.DataFrame(patients)
    assert qc.patient_id.is_unique
    data.to_parquet(OUT / "nuclei_region_features.parquet", index=False)
    data.to_csv(OUT / "nuclei_patient_features.csv", index=False)
    summary = summarize(data, METRICS, "pilot_only_no_inference").drop(columns=["omnibus_p","omnibus_q","omnibus_groups"])
    summary.to_csv(OUT / "nuclei_subtype_summary.csv", index=False)
    (OUT / "run_manifest.json").write_text(json.dumps(dict(model="CellViT-256 PanNuke", checkpoint_sha256=digest,
       checkpoint_epoch=str(checkpoint["epoch"]), device=args.device, patch_pixels=size, target_mpp=.25,
       margin_pixels=margin, formal_cohort_run=False, areas="GrandQC clean tissue pixels in central field",
       repeatability="Horizontal flip; one-to-one centroid matches within 2 um; not reference accuracy",
       classes="PanNuke raw predictions retained for audit only"),indent=2)+"\n")


if __name__ == "__main__":
    main()
