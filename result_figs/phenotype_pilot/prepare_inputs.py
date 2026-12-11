"""Freeze a ten-patient blinded smoke cohort and its actual image inputs."""
import hashlib
import json
import shutil
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import pandas as pd
from openslide import OpenSlide
from PIL import Image
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
SEED = 20261211


def main():
    cohort = pd.read_csv(ROOT.parent / "phenotype_research/tcia_annotation_match_79.csv")
    rng = np.random.default_rng(SEED)
    selected = []
    for sid, group in cohort.groupby("subtype_id", sort=True):
        # One with an expert-table match and one without; do not select on phenotype.
        for matched in [True, False]:
            pool = group[group["_merge"].eq("both") == matched].sort_values("case_id")
            selected.append(pool.iloc[int(rng.integers(len(pool)))])
    selected = [selected[i] for i in rng.permutation(len(selected))]
    key, cases, image_records = [], [], []
    for i, row in enumerate(selected, 1):
        aid, case = f"P{i:03d}", row.case_id
        directory = ROOT / "inputs" / aid
        directory.mkdir(parents=True, exist_ok=True)
        key.append({"analysis_id": aid, "case_id": case, "subtype_id": row.subtype_id,
                    "tcia_patient_id_match": row["_merge"] == "both"})
        ct_payload = json.loads((PROJECT / f"output_kirc/ct_radiomics/{case}.json").read_text())["payload"]
        for source_key, filename in [("ct_path", "volume.nii.gz"), ("mask_path", "mask.nii.gz")]:
            shutil.copyfile(ct_payload[source_key], directory / filename)
        ct_obj = nib.as_closest_canonical(nib.load(directory / "volume.nii.gz"))
        mask_obj = nib.as_closest_canonical(nib.load(directory / "mask.nii.gz"))
        assert ct_obj.shape == mask_obj.shape and np.allclose(ct_obj.affine, mask_obj.affine)
        volume = np.asarray(ct_obj.dataobj, dtype=np.float32)
        mask = np.asarray(mask_obj.dataobj) > 0
        coords = np.argwhere(mask)
        zmin, zmax = int(coords[:,2].min()), int(coords[:,2].max())
        slices = np.unique(np.rint(np.linspace(zmin, zmax, 8)).astype(int))
        ct_images = []
        for j, z in enumerate(slices):
            image = np.rint((np.clip(volume[:,:,z].T, -150, 250) + 150) / 400 * 255).astype(np.uint8)
            path = directory / f"CT{j+1:02d}.png"
            Image.fromarray(image).convert("RGB").save(path)
            ct_images.append({"image": str(path.relative_to(ROOT)), "label": f"CT{j+1:02d}", "axial_index": int(z)})
            image_records.append({"analysis_id": aid, "modality": "ct", "image": str(path.relative_to(ROOT)),
                                  "axial_index": int(z), "window_min_hu": -150, "window_max_hu": 250})
        extent = (coords.max(axis=0) - coords.min(axis=0) + 1) * np.array(ct_obj.header.get_zooms()[:3])
        geometry = {"auto_mask_volume_ml": float(mask.sum()*abs(np.linalg.det(ct_obj.affine[:3,:3]))/1000),
                    "auto_mask_bounding_box_extent_mm": extent.tolist(),
                    "auto_mask_hu_quantiles_p10_p50_p90": np.quantile(volume[mask],[.1,.5,.9]).tolist(),
                    "segmentation_status": "automatic prediction, not manual reference"}
        (directory / "ct_geometry.json").write_text(json.dumps(geometry, indent=2))
        peak = int(mask.sum(axis=(0,1)).argmax())
        yy, xx = np.where(mask[:,:,peak].T)
        bbox = [float(xx.min()/mask.shape[0]), float(yy.min()/mask.shape[1]),
                float((xx.max()+1)/mask.shape[0]), float((yy.max()+1)/mask.shape[1])]
        wsi = json.loads((PROJECT / f"output_kirc/wsi_embeddings/{case}.json").read_text())
        artifact = wsi["tool_result"]["artifacts"]
        with h5py.File(artifact["tumor_coordinates_h5_path"]) as handle:
            source_coords = np.asarray(handle["source_coordinates"])
            source_mpp = np.array([handle.attrs["source_mpp_x"], handle.attrs["source_mpp_y"]], float)
            source_size = np.array([handle.attrs["source_patch_width"], handle.attrs["source_patch_height"]], int)
            slide_path = str(handle.attrs["slide_path"])
        clusters = KMeans(n_clusters=4, random_state=SEED, n_init=10).fit(source_coords)
        anchors = [int(np.argmin(np.linalg.norm(source_coords-center,axis=1))) for center in clusters.cluster_centers_]
        assert len(set(anchors)) == 4
        pathology_images = []
        with OpenSlide(slide_path) as slide:
            for j, anchor in enumerate(anchors, 1):
                for magnification, pixels in [("context", 1024), ("detail", 256)]:
                    size = np.rint(pixels*.5/source_mpp).astype(int)
                    origin = np.rint(source_coords[anchor]+source_size/2-size/2).astype(int)
                    patch = slide.read_region(tuple(map(int, origin)), 0, tuple(map(int, size)))
                    background = Image.new("RGBA", patch.size, "white")
                    background.alpha_composite(patch)
                    image = background.convert("RGB").resize((pixels,pixels), Image.Resampling.BICUBIC)
                    label = f"ROI{j:02d}_{magnification}"
                    path = directory / f"{label}.png";image.save(path)
                    field = pixels*.5
                    pathology_images.append({"image": str(path.relative_to(ROOT)), "label": label, "field_width_um": field})
                    image_records.append({"analysis_id": aid, "modality": "pathology", "image": str(path.relative_to(ROOT)),
                                          "source_x": int(origin[0]), "source_y": int(origin[1]),
                                          "source_width": int(size[0]), "source_height": int(size[1]),
                                          "tile_index": anchor, "field_width_um": field, "mpp": .5})
        cases.append({"analysis_id": aid, "ct_volume": str((directory/"volume.nii.gz").relative_to(ROOT)),
                      "ct_mask": str((directory/"mask.nii.gz").relative_to(ROOT)),
                      "ct_images": ct_images, "pathology_images": pathology_images,
                      "localization_note": {"peak_axial_index": peak, "normalized_xyxy": bbox,
                                            "status": "automatic target localization, not a reference annotation"}})
        print(f"Prepared {aid}: {len(ct_images)} CT slices and {len(pathology_images)} pathology fields", flush=True)
    pd.DataFrame(key).to_csv(ROOT / "blinding_key.csv", index=False)
    records = pd.DataFrame(image_records)
    records["sha256"] = records.image.map(lambda f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest())
    records.to_csv(ROOT / "input_image_manifest.csv", index=False)
    (ROOT / "inputs_manifest.json").write_text(json.dumps({"seed": SEED, "selection": "one expert-table matched and one unmatched patient per subtype; random within strata; shuffled anonymous IDs", "cases": cases}, indent=2))
    assert len(cases) == 10 and len(key) == 10


if __name__ == "__main__":
    main()
