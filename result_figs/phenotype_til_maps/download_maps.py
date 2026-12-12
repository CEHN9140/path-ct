"""Download the frozen patient-matched public IDC DICOM prediction maps."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent


def download(row):
    target = ROOT/'dicom'/f"{row['crdc_series_uuid']}.dcm"
    url = 'https://idc-open-data.s3.amazonaws.com'
    session = requests.Session()
    session.trust_env = False
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1)))
    if not target.exists():
        response = session.get(url, params={'list-type': '2', 'prefix': row['crdc_series_uuid']+'/'}, timeout=60)
        response.raise_for_status()
        keys = [v.text for v in ET.fromstring(response.content).findall('.//{*}Key')]
        assert len(keys) == 1, keys
        response = session.get(url+'/'+keys[0], timeout=60)
        response.raise_for_status()
        etag = response.headers['ETag'].strip('"')
        assert '-' not in etag and hashlib.md5(response.content).hexdigest() == etag
        target.write_bytes(response.content)
    record = dict(row)
    record.update(file=str(target.relative_to(ROOT)), sha256=hashlib.sha256(target.read_bytes()).hexdigest(), bytes=target.stat().st_size)
    print(row['PatientID'], row['SeriesDescription'], flush=True)
    return record


if __name__ == '__main__':
    (ROOT/'dicom').mkdir(exist_ok=True)
    rows = pd.read_csv(ROOT/'patient_matched_series.csv').to_dict('records')
    with ThreadPoolExecutor(6) as pool:
        records = list(pool.map(download, rows))
    (ROOT/'download_manifest.json').write_text(json.dumps(records, indent=2))
