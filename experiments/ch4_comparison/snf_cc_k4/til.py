"""Extend frozen TIL coverage with exact-slide public IDC maps, without new inference."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
from PIL import Image
import openslide
import pydicom

from run import ROOT, OUTPUT, STATS, load_partition

SOURCE = ROOT / "result_figs/phenotype_til_maps"
Image.MAX_IMAGE_PIXELS = None  # GrandQC masks are trusted local whole-slide rasters.
sys.path.insert(0, str(SOURCE))
from analyze_til import moran_i
import download_maps


def read_case(case, rows, cache):
    source = []
    hashes = []
    for row in rows:
        record = download_maps.download(row)
        source.append(pydicom.dcmread(cache / record["file"]))
        hashes.append(record["sha256"])
    by_type = {str(d.SegmentationType): d for d in source}
    assert set(by_type) == {"BINARY", "FRACTIONAL"}
    binary, fraction = by_type["BINARY"], by_type["FRACTIONAL"]
    local = json.loads((OUTPUT / f"wsi_qc/{case}/selection_summary.json").read_text())
    slide = Path(local["selected_slide"]["selected_slide_path"])
    audit = dict(patient_id=case, selected_barcode=slide.name.split(".")[0],
                 map_barcode=str(fraction.ContainerIdentifier), map_sha256=";".join(hashes),
                 map_series_uids=";".join(str(d.SeriesInstanceUID) for d in source))
    for d in source:
        assert str(d.PatientID) == case
        assert d.ContainerIdentifier == fraction.ContainerIdentifier
        assert d.ReferencedSeriesSequence[0].SeriesInstanceUID == fraction.ReferencedSeriesSequence[0].SeriesInstanceUID
        assert d.SourceImageSequence[0].ReferencedSOPInstanceUID == fraction.SourceImageSequence[0].ReferencedSOPInstanceUID
    if audit["selected_barcode"] != audit["map_barcode"]:
        return {**audit, "status": "WSI_barcode_mismatch"}, []
    b, prob = binary.pixel_array.squeeze().astype(bool), fraction.pixel_array.squeeze()
    assert b.shape == prob.shape
    for d in source:
        assert list(d.ImageOrientationSlide) == [0, -1, 0, -1, 0, 0]
        origin = d.TotalPixelMatrixOriginSequence[0]
        assert float(origin.XOffsetInSlideCoordinateSystem) == float(origin.YOffsetInSlideCoordinateSystem) == 0
        spacing = np.asarray(d.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing, float) * 1000
        assert np.allclose(spacing, [50, 50])
    with openslide.OpenSlide(str(slide)) as image:
        w, h = image.dimensions
        x, y = (float(image.properties[f"openslide.mpp-{axis}"]) for axis in "xy")
    mh, mw = b.shape
    dx, dy = mw*50-w*x, mh*50-h*y
    audit.update(extent_difference_x_um=dx, extent_difference_y_um=dy)
    if abs(dx) > max(150, w*x*.01) or abs(dy) > max(150, h*y*.01):
        return {**audit, "status": "geometry_mismatch"}, []
    mask = next(v["mask_path"] for v in local["slide_summaries"] if Path(v["slide_path"]).name == slide.name)
    with Image.open(mask) as image:
        qw, qh = image.size
        clean = image.point([255 if i == 1 else 0 for i in range(256)])
        right, bottom = mw*50/x*qw/w, mh*50/y*qh/h
        if right > qw or bottom > qh:
            padded = Image.new("L", (max(qw, int(np.ceil(right))), max(qh, int(np.ceil(bottom)))), 0)
            padded.paste(clean, (0, 0))
            clean = padded
        clean = np.asarray(clean.resize((mw,mh), Image.Resampling.BOX, box=(0,0,right,bottom))) / 255
    values = []
    for threshold in (.25, .5, .75):
        valid = clean >= threshold
        n = int(valid.sum())
        assert n > 0
        values.append(dict(patient_id=case, clean_fraction_threshold=threshold,
                           effective_cells=n, effective_area_mm2=n*.0025, positive_cells=int(b[valid].sum()),
                           til_positive_fraction=b[valid].mean(), moran_i=moran_i(b, valid),
                           mean_probability=prob[valid].mean()/int(fraction.MaximumFractionalValue)))
    return {**audit, "status": "valid"}, values


def main(cache):
    ctx = load_partition()
    prior = pd.read_csv(SOURCE / "patient_metrics.csv")
    ids = set(ctx["candidate_patient_ids"]) - set(prior.patient_id)
    index = pd.read_csv(SOURCE / "sources/idc_v23_kirc_til_index.csv")
    selected = index[index.PatientID.isin(ids)]
    assert set(selected.PatientID) == ids and selected.groupby("PatientID").size().eq(2).all()
    (cache / "dicom").mkdir(parents=True, exist_ok=True)
    download_maps.ROOT = cache
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda item: read_case(item[0], item[1].to_dict("records"), cache),
                                selected.groupby("PatientID")))
    rows = [record for _, values in results for record in values]
    cols = prior.columns.drop("subtype")
    pd.DataFrame(rows, columns=cols).to_csv(STATS / "til_additional_metrics.csv", index=False)
    pd.DataFrame([audit for audit, _ in results]).to_csv(STATS / "til_additional_audit.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("/tmp/pathct-k4-til"))
    main(ap.parse_args().cache)
