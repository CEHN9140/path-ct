"""Freeze clean-tissue coverage, exact-slide metadata and thumbnails on the TIL grid."""
import hashlib
import json
from pathlib import Path

import numpy as np
import openslide
import pandas as pd
from PIL import Image
import pydicom

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
Image.MAX_IMAGE_PIXELS = None


def main():
    local = pd.read_csv(ROOT/'local_wsi_inventory.csv').set_index('patient_id')
    downloads = json.loads((ROOT/'download_manifest.json').read_text())
    records = []
    for item in downloads:
        d = pydicom.dcmread(ROOT/item['file'], stop_before_pixels=True)
        records.append({'patient_id': str(d.PatientID), 'container_id': str(d.ContainerIdentifier),
                        'type': str(d.SegmentationType), 'file': item['file'], 'series_uid': str(d.SeriesInstanceUID),
                        'source_series_uid': str(d.ReferencedSeriesSequence[0].SeriesInstanceUID),
                        'source_sop_uid': str(d.SourceImageSequence[0].ReferencedSOPInstanceUID),
                        'algorithm': str(d.SegmentSequence[0].SegmentAlgorithmName),
                        'shape': [int(d.TotalPixelMatrixRows), int(d.TotalPixelMatrixColumns)]})
    pd.DataFrame(records).to_json(ROOT/'dicom_metadata.json', orient='records', indent=2)
    (ROOT/'analysis_inputs').mkdir(exist_ok=True)
    (ROOT/'wsi_thumbnails').mkdir(exist_ok=True)
    audit = []
    for patient, entries in pd.DataFrame(records).groupby('patient_id', sort=True):
        assert len(entries) == 2 and set(entries.type) == {'BINARY', 'FRACTIONAL'}
        assert entries.container_id.nunique() == entries.source_series_uid.nunique() == entries.source_sop_uid.nunique() == 1
        row = local.loc[patient]
        container = entries.iloc[0].container_id
        exact = container == row.selected_wsi_file.split('.')[0]
        assert exact, (patient, container, row.selected_wsi_file)
        binary_d = pydicom.dcmread(ROOT/entries[entries.type == 'BINARY'].iloc[0].file)
        prob_d = pydicom.dcmread(ROOT/entries[entries.type == 'FRACTIONAL'].iloc[0].file)
        binary = binary_d.pixel_array.squeeze().astype(bool)
        probability = prob_d.pixel_array.squeeze()
        assert binary.shape == probability.shape
        assert list(binary_d.ImageOrientationSlide) == list(prob_d.ImageOrientationSlide) == [0, -1, 0, -1, 0, 0]
        origin = prob_d.TotalPixelMatrixOriginSequence[0]
        assert float(origin.XOffsetInSlideCoordinateSystem) == float(origin.YOffsetInSlideCoordinateSystem) == 0
        spacing = np.array(prob_d.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing, float)*1000
        assert np.allclose(spacing, [50, 50])
        qc = json.loads((PROJECT/f'output_kirc/wsi_qc/{patient}/selection_summary.json').read_text())
        selected = next(v for v in qc['slide_summaries'] if Path(v['slide_path']).name == row.selected_wsi_file)
        mask_path = Path(selected['mask_path'])
        height, width = binary.shape
        with openslide.OpenSlide(row.selected_wsi_path) as slide:
            wsi_w, wsi_h = slide.dimensions
            mpp_x = float(slide.properties['openslide.mpp-x'])
            mpp_y = float(slide.properties['openslide.mpp-y'])
            physical_w, physical_h = wsi_w*mpp_x, wsi_h*mpp_y
            dx, dy = width*50-physical_w, height*50-physical_h
            geometry_ok = (abs(dx) <= max(150, physical_w*.01) and abs(dy) <= max(150, physical_h*.01))
            assert geometry_ok, (patient, dx, dy)
            thumbnail = slide.get_thumbnail((width*4, height*4)).convert('RGB')
            transform = (50/(4*mpp_x)*thumbnail.width/wsi_w, 0, 0,
                         0, 50/(4*mpp_y)*thumbnail.height/wsi_h, 0)
            thumbnail = thumbnail.transform((width*4, height*4), Image.Transform.AFFINE,
                                            transform, Image.Resampling.BILINEAR, fillcolor='white')
            thumbnail.save(ROOT/'wsi_thumbnails'/f'{patient}.jpg', quality=95, subsampling=0)
        with Image.open(mask_path) as mask:
            qw, qh = mask.size
            clean = mask.point([255 if value == 1 else 0 for value in range(256)])
            right = width*50/mpp_x*qw/wsi_w
            bottom = height*50/mpp_y*qh/wsi_h
            if right > qw or bottom > qh:
                padded = Image.new('L', (max(qw, int(np.ceil(right))), max(qh, int(np.ceil(bottom)))), 0)
                padded.paste(clean, (0, 0))
                clean = padded
            clean_fraction = np.array(clean.resize((width, height), Image.Resampling.BOX, box=(0, 0, right, bottom)))
        target = ROOT/'analysis_inputs'/f'{patient}.npz'
        np.savez_compressed(target, binary=binary, probability=probability, clean_fraction=clean_fraction,
                            max_fractional_value=int(prob_d.MaximumFractionalValue), spacing_um=spacing)
        audit.append({'patient_id': patient, 'container_id': container, 'exact_slide_barcode_match': exact,
                      'geometry_ok': geometry_ok, 'wsi_width': wsi_w, 'wsi_height': wsi_h,
                      'mpp_x': mpp_x, 'mpp_y': mpp_y, 'map_rows': height, 'map_columns': width,
                      'extent_difference_x_um': dx, 'extent_difference_y_um': dy,
                      'grandqc_mask_path': str(mask_path), 'grandqc_mask_sha256': hashlib.sha256(mask_path.read_bytes()).hexdigest(),
                      'grandqc_mask_width': qw, 'grandqc_mask_height': qh, 'clean_value': 1,
                      'clean_cells_primary': int((clean_fraction >= 128).sum()),
                      'frozen_input_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                      'source_binary_file': entries[entries.type == 'BINARY'].iloc[0].file,
                      'source_probability_file': entries[entries.type == 'FRACTIONAL'].iloc[0].file})
        pd.DataFrame(audit).to_csv(ROOT/'alignment_and_denominator_audit.csv', index=False)
        print(patient, binary.shape, 'clean cells', audit[-1]['clean_cells_primary'], flush=True)


if __name__ == '__main__':
    main()
