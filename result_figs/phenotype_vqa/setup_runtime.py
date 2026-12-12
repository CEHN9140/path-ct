"""Restore pinned official sources and tokenizer; model weights use a separate downloader."""
import io
import json
from pathlib import Path
import tarfile

from huggingface_hub import snapshot_download
import requests

ROOT=Path(__file__).resolve().parent
for record in json.loads((ROOT/'vendor_source_manifest.json').read_text()):
    response=requests.get(f"https://codeload.github.com/{record['repo']}/tar.gz/{record['revision']}",timeout=120)
    response.raise_for_status()
    with tarfile.open(fileobj=io.BytesIO(response.content)) as archive:
        for member in archive.getmembers():
            parts=Path(member.name).parts[1:]
            if not member.isfile() or '..' in parts:continue
            target=ROOT/record['directory']/Path(*parts);target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(archive.extractfile(member).read())
factory=ROOT/'vendor/CONCH/conch/open_clip_custom/factory.py'
text=factory.read_text()
needle='    missing, unexpected = model.load_state_dict(state_dict, strict=False)'
assert text.count(needle)==1
factory.write_text(text.replace(needle,needle+
    "\n    # Public CONCH omits its text decoder; this pilot uses encode_image only."
    "\n    assert all(key.startswith('text_decoder.') for key in missing) and not unexpected, (missing, unexpected)"
    "\n    print(f'CONCH image weights checked; {len(missing)} omitted text-decoder keys are unused.')"))
snapshot_download('Qwen/Qwen2.5-7B-Instruct',revision='a09a35458c702b33eeacc393d103063234e8bc28',
                  local_dir=ROOT/'models/qwen25_config',allow_patterns=['*.json','*.txt','*.jinja'],max_workers=4)
print('Pinned source code and Qwen2.5 tokenizer restored; run download_authorized_models.py for medical weights.')
