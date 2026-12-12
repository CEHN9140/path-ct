"""Freeze attributable H&E panel crops; keep reference answers outside model prompts."""
import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent


def main():
    source = ROOT/'inputs/ccrcc_figure1.jpg'
    image = Image.open(source).convert('RGB')
    assert image.size == (709, 1031)
    # Pixel bounds exclude panel letters, stain labels, scale bars and ROI boxes.
    panels = [('R01', 'A', (130, 132, 341, 214), 'normal kidney H&E; individual feature absence not assigned'),
              ('R02', 'B', (364, 24, 703, 211), 'ccRCC H&E; clear-cell appearance supported by article'),
              ('R03', 'G', (2, 749, 428, 856), 'biphasic ccRCC; clear and eosinophilic areas'),
              ('R04', 'H', (439, 741, 705, 854), 'enlarged clear-cell region'),
              ('R05', 'I', (438, 900, 705, 1018), 'enlarged eosinophilic region')]
    records = []
    for rid, panel, box, reference in panels:
        crop = image.crop(box)
        target = ROOT/'inputs'/f'{rid}.png'
        crop.save(target)
        records.append({'id': rid, 'file': f'inputs/{rid}.png', 'source_file': 'inputs/ccrcc_figure1.jpg',
                        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'source_panel': panel,
                        'crop_xyxy': list(box), 'size': list(crop.size),
                        'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                        'caption_reference_not_for_prompt': reference, 'pmcid': 'PMC7756750',
                        'reference_status': 'caption_supported_not_expert_adjudicated',
                        'training_overlap': 'unknown', 'statistical_unit': 'panel_not_independent_patient'})
    (ROOT/'reference_inputs.json').write_text(json.dumps(records, indent=2))
    print('Frozen five panel crops from one figure; no new medical ground truth.')


if __name__ == '__main__':
    main()
