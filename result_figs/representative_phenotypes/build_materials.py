"""Export matched axial CT and raw continuous H&E fields from frozen sources."""
from io import BytesIO
from pathlib import Path
import json

import nibabel as nib
import numpy as np
import pandas as pd
from openslide import OpenSlide
from PIL import Image, ImageCms

ROOT = Path(__file__).resolve().parent
FIGS = ROOT.parent
PROJECT = FIGS.parent
REVIEW = FIGS / "phenotype_image_review"
IMAGE_ANALYSIS = FIGS / "phenotype_image_analysis"
ANATOMY = IMAGE_ANALYSIS / "ct_anatomical/outputs"
INTERNAL = IMAGE_ANALYSIS / "ct_internal/outputs"
REPORTS = PROJECT / "output_kirc/final_subtype_analysis"
IMAGES = ROOT / "representative_images"
MPP = 0.5
PATCH_PX = 1024
CT_PIXEL_MM = 0.8
WINDOW_LOW, WINDOW_HIGH = -150, 250
# Review choices after rank, phase availability, anatomic measures and evidence were compared.
CHOICES = [
    ("A", "TCGA-BP-5180", "35.8 mL and sphericity 0.817 near subtype medians; recorded delayed phase; solid growth in report"),
    ("A", "TCGA-BP-5186", "Sphericity 0.827 and solidity 0.916 near subtype medians; next eligible joint rank after BP-5180"),
    ("B", "TCGA-BP-5001", "Highest joint rank among eligible B; delayed phase; diameter and sphericity near group medians"),
    ("B", "TCGA-BP-4976", "Next ranked eligible delayed scan; regular shape and same recorded phase as BP-5001"),
    ("C", "TCGA-B8-5159", "Highest eligible rank; smaller tumor and documented nephrographic phase"),
    ("C", "TCGA-B8-5165", "Second highest eligible rank; small tumor, same phase as B8-5159; existing relative low-HU aggregation metrics"),
    ("D", "TCGA-BP-4962", "Best eligible joint rank after avoiding size extremes and a small discordant case; explicit delayed phase"),
    ("D", "TCGA-CJ-4641", "Next eligible rank; larger tumor and report-documented focal rhabdoid change and multifocal necrosis"),
    ("E", "TCGA-B8-5164", "Highest eligible joint rank; intermediate E size and sphericity near the E median"),
    ("E", "TCGA-CZ-4863", "Second highest eligible rank; lower sphericity and convex-hull volume ratio within the E examples"),
]


def read(path):
    return pd.read_csv(path, keep_default_na=False)


def export_patch(source, mask_path, field):
    with OpenSlide(str(source)) as slide, Image.open(mask_path) as mask:
        mpp = np.array([float(slide.properties[f"openslide.mpp-{axis}"]) for axis in "xy"])
        assert np.allclose(mpp, [field.mpp_x, field.mpp_y], atol=0.001, rtol=0)
        size = np.rint(PATCH_PX * MPP / mpp).astype(int)
        origin = np.rint(np.array([field.center_x, field.center_y]) - size / 2).astype(int)
        dims = np.array(slide.dimensions)
        assert (origin >= 0).all() and (origin + size <= dims).all()
        scale = np.array(mask.size) / dims
        left, top = np.floor(origin * scale).astype(int)
        right, bottom = np.ceil((origin + size) * scale).astype(int)
        quality = float(np.mean(np.asarray(mask.crop((left, top, right, bottom))) == 1))
        region = slide.read_region(tuple(origin), 0, tuple(size))
        assert region.getchannel("A").getextrema() == (255, 255)
        rgb = region.convert("RGB")
        profile = region.info.get("icc_profile")
        if profile:
            rgb = ImageCms.profileToProfile(rgb, ImageCms.ImageCmsProfile(BytesIO(profile)),
                                            ImageCms.createProfile("sRGB"), outputMode="RGB")
        rgb = rgb.resize((PATCH_PX, PATCH_PX), Image.Resampling.LANCZOS)
    return rgb, origin, size, mpp, quality, bool(profile)


def main():
    Image.MAX_IMAGE_PIXELS = None
    IMAGES.mkdir(exist_ok=True)
    cohort = read(REVIEW / "cohort_79.csv")
    scores = pd.read_csv(FIGS / "characterization_source_data/image_candidate_scores.csv")
    qc = read(ANATOMY / "ct_anatomical_qc.csv")
    anatomy = read(ANATOMY / "ct_anatomical_patient_features.csv").set_index("patient_id")
    internal = read(INTERNAL / "ct_internal_patient_features.csv").set_index("patient_id")
    til = read(FIGS / "phenotype_til_maps/patient_metrics.csv").set_index("patient_id")
    experts = read(REVIEW / "existing_patient_expert_labels.csv").set_index("patient_id")
    reports = read(REPORTS / "pathreport_case_core_fields.csv").set_index("case_id")
    morphology = read(REPORTS / "pathreport_microscopy_original_evidence.csv")
    source = read(REVIEW / "source_provenance.csv").pivot(index="patient_id", columns="kind", values="path")
    fields = pd.read_csv(REVIEW / "wsi_fields.csv")
    observations = read(FIGS / "phenotype_interpretation/pathology_region_observations_237.csv")
    data = cohort.merge(scores, on="patient_id", validate="one_to_one").merge(
        qc[["patient_id", "phase", "phase_source", "qc_status", "kidney_side", "series_uid", "mask_path"]],
        on="patient_id", validate="one_to_one",
    )
    assert data.groupby("subtype").size().tolist() == [10, 15, 11, 16, 27]
    assert (data.subtype_id.str[-2:].astype(int).map(dict(enumerate("ABCDE", 1))).map("Subtype {}".format)
            == data.subtype).all()
    data = data.sort_values(["subtype", "joint_min_silhouette", "joint_mean_silhouette", "patient_id"],
                            ascending=[True, False, False, True])
    data["subtype_rank"] = data.groupby("subtype").cumcount() + 1
    data = data.set_index("patient_id")
    selected = [patient for _, patient, _ in CHOICES]
    by_patient = fields.pivot(index=["patient_id", "field"], columns="fov_um", values="clean_tissue_fraction")
    full = [nib.as_closest_canonical(nib.load(source.at[p, "ct"])) for p in selected]
    # One physical scale and square canvas fit all full axial planes.
    canvas_px = max(int(np.ceil(max(np.array(img.shape[:2]) * nib.affines.voxel_sizes(img.affine)[:2])
                                / CT_PIXEL_MM)) for img in full)
    ct_rows, patches, patients = [], [], []
    for (subtype, patient, rationale), ct in zip(CHOICES, full):
        entry = data.loc[patient]
        assert entry.subtype == f"Subtype {subtype}" and entry.qc_status == "pass"
        rep = reports.loc[patient]
        a, h, t = anatomy.loc[patient], internal.loc[patient], til.loc[patient]
        assert all(x.subtype == entry.subtype for x in (a, h, t))
        assert rep.subtype_id == entry.subtype_id and "clear cell" in rep.histology_normalized
        ex = experts.loc[patient]
        snippets = morphology[(morphology.case_id == patient) & (morphology.specimen_scope == "primary")]
        text_evidence = " | ".join(snippets.source_excerpt)
        report_basis = text_evidence or rep.histology_original_sentence
        wsi = source.at[patient, "wsi"]
        candidates = fields[(fields.patient_id == patient) & (fields.fov_um == 1024)].merge(
            observations[observations.patient_id == patient], on=["patient_id", "field"], validate="one_to_one")
        options = []
        for field in candidates.itertuples():
            if field.identity_code != "T" or min(by_patient.loc[(patient, field.field)]) < 0.9:
                continue
            patch, origin, size, mpp, clean, icc_converted = export_patch(wsi, source.at[patient, "grandqc_mask"], field)
            options.append((clean, min(by_patient.loc[(patient, field.field)]), field.field,
                            patch, origin, size, mpp, field, icc_converted))
        clean, _, _, patch, origin, size, mpp, field, icc_converted = max(
            options, key=lambda x: (x[0], x[1], -x[2]))
        assert clean >= 0.90
        patch_file = IMAGES / f"{subtype}_{patient}_HE.png"
        patch.save(patch_file)
        patches.append(dict(subtype=subtype, patient_id=patient, figure_path=str(patch_file.relative_to(ROOT)),
                            source_wsi=wsi, field=field.field, candidate_index=field.candidate_index,
                            level0_x=origin[0], level0_y=origin[1], level0_width=size[0], level0_height=size[1],
                            center_x=field.center_x, center_y=field.center_y, read_level=0,
                            native_mpp_x=mpp[0], native_mpp_y=mpp[1], output_px=PATCH_PX,
                            nominal_output_mpp=MPP, actual_output_mpp_x=size[0]*mpp[0]/PATCH_PX,
                            actual_output_mpp_y=size[1]*mpp[1]/PATCH_PX,
                            actual_fov_um_x=size[0]*mpp[0], actual_fov_um_y=size[1]*mpp[1],
                            scale_bar_50um_px=round(50/MPP), grandqc_clean_fraction=clean,
                            source_icc_converted_to_srgb=icc_converted,
                            anchor_context_architecture=field.architecture_observed,
                            anchor_context_cytoplasm=field.cytoplasm_observed,
                            local_histology_status="unconfirmed; prior dual-scale context observation only",
                            patient_report_source=rep.file_name, patient_report_evidence=report_basis,
                            report_to_patch_binding="not established"))

        payload = json.loads(Path(source.at[patient, "radiomics_cache"]).read_text())["payload"]
        mask = nib.as_closest_canonical(nib.load(source.at[patient, "mask"]))
        assert PROJECT / entry.mask_path == Path(source.at[patient, "mask"])
        assert ct.shape == mask.shape and np.allclose(ct.affine, mask.affine)
        assert payload["ct_identity"]["series_uid"] == entry.series_uid
        label = int(payload["label"])
        binary = np.asarray(mask.dataobj) == label
        assert int(binary.sum()) == payload["mask_voxel_count"]
        slice_areas = binary.sum(axis=(0, 1))
        k = int(slice_areas.argmax())
        xy = np.argwhere(binary[:, :, k])
        spacing = nib.affines.voxel_sizes(ct.affine)
        plane = np.asarray(ct.dataobj[:, :, k], dtype=np.float32)
        hu8 = np.rint(np.clip((plane - WINDOW_LOW)/(WINDOW_HIGH-WINDOW_LOW), 0, 1)*255).astype(np.uint8)
        # RAS canonical x increases toward patient right. Reverse x and origin to display
        # patient right on viewer left and patient anterior at the top.
        pixels = Image.fromarray(hu8.T[::-1, ::-1])
        dims = tuple(np.rint(np.array(plane.shape)*spacing[:2]/CT_PIXEL_MM).astype(int))
        canvas = Image.new("L", (canvas_px, canvas_px))
        offset = ((canvas_px-dims[0])//2, (canvas_px-dims[1])//2)
        canvas.paste(pixels.resize(dims, Image.Resampling.BILINEAR), offset)
        ct_file = IMAGES / f"{subtype}_{patient}_CT_axial.png"
        canvas.save(ct_file)
        xyz = nib.affines.apply_affine(ct.affine, [*xy.mean(axis=0), k])
        low, high = xy.min(axis=0), xy.max(axis=0)
        ct_rows.append(dict(subtype=subtype, patient_id=patient, image_path=str(ct_file.relative_to(ROOT)),
                            source_ct=source.at[patient, "ct"], source_mask=source.at[patient, "mask"],
                            series_uid=entry.series_uid, phase=entry.phase, phase_source=entry.phase_source,
                            ct_qc=entry.qc_status, mask_label=label, kidney_side=entry.kidney_side,
                            canonical_orientation="RAS", display_orientation="radiological; patient right at left; anterior at top",
                            canonical_axial_index_0based=k, axial_center_RAS_x_mm=xyz[0],
                            axial_center_RAS_y_mm=xyz[1], axial_center_RAS_z_mm=xyz[2],
                            source_ct_canonical_affine=json.dumps(ct.affine.tolist()),
                            source_axial_width=plane.shape[0], source_axial_height=plane.shape[1],
                            source_spacing_x_mm=spacing[0], source_spacing_y_mm=spacing[1],
                            source_spacing_z_mm=spacing[2], target_pixel_mm=CT_PIXEL_MM, canvas_px=canvas_px,
                            image_offset_x_px=offset[0], image_offset_y_px=offset[1],
                            resized_plane_width_px=dims[0], resized_plane_height_px=dims[1],
                            window_low_hu=WINDOW_LOW, window_high_hu=WINDOW_HIGH,
                            peak_area_mm2=len(xy)*spacing[0]*spacing[1],
                            lesion_bbox_canonical_xy=json.dumps([*low.tolist(), *high.tolist()]),
                            volume_ml=a.volume_ml, diameter_mm=a.diameter_mm, sphericity=a.sphericity,
                            convex_hull_volume_ratio=a.solidity, hu_iqr=h.hu_iqr,
                            relative_low_p20_largest_component=h.largest_low_fraction,
                            relative_low_p20_components_per_ml=h.components_per_ml,
                            moran_i=h.moran_i, tcia_margin=ex.WellDefinedMargin,
                            tcia_growth=ex.GrowthPattern, tcia_composition=ex.SolidComposition,
                            tcia_binding="patient only; current lesion/series not confirmed"))
        patients.append(dict(subtype=subtype, patient_id=patient, selection_reason=rationale,
                             joint_rank=int(entry.subtype_rank), subtype_size=int((data.subtype == entry.subtype).sum()),
                             ct_silhouette=entry.ct_silhouette, wsi_silhouette=entry.wsi_silhouette,
                             joint_min_silhouette=entry.joint_min_silhouette, joint_mean_silhouette=entry.joint_mean_silhouette,
                             both_modalities_positive=entry.both_modalities_positive,
                             ct_qc=entry.qc_status, ct_phase=entry.phase,
                             report_file=rep.file_name, reported_fuhrman_grade=rep.fuhrman_grade_normalized,
                             reported_tumor_size_cm=rep.tumor_size_cm_normalized,
                             report_diagnosis_excerpt=rep.histology_original_sentence,
                             report_grade_excerpt=rep.grade_original_sentence, report_morphology_excerpt=text_evidence,
                             til_positive_fraction=t.til_positive_fraction, til_moran_i=t.moran_i,
                             til_mean_probability=t.mean_probability, patient_level_pairing=True))
    for filename, rows in [("representative_patients.csv", patients),
                           ("representative_pathology_patches.csv", patches),
                           ("representative_ct_slices.csv", ct_rows)]:
        pd.DataFrame(rows).to_csv(ROOT / filename, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
