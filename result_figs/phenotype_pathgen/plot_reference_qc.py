"""Export the actual reference crops and the model's padded 336-pixel views."""
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from PIL import Image

fontManager.addfont(str(ROOT/'fonts/DroidSansFallbackFull.ttf'))
plt.rcParams.update({'font.family': ['DejaVu Sans', 'Droid Sans Fallback'], 'pdf.fonttype': 42})
inputs = json.loads((ROOT/'reference_data/model_inputs.json').read_text())
qc_inputs = {item['id']: item for item in json.loads((ROOT/'qc_inputs_manifest.json').read_text())}
fig, axes = plt.subplots(4, 4, figsize=(10, 9))
for index, item in enumerate(inputs):
    image = Image.open(ROOT/'reference_data'/item['file']).convert('RGB')
    view_path = ROOT/qc_inputs[item['id']]['file']
    assert hashlib.sha256(view_path.read_bytes()).hexdigest() == qc_inputs[item['id']]['sha256']
    rgb = Image.open(view_path).convert('RGB')
    row, pair = divmod(index, 2)
    for offset, pixels in enumerate([image, rgb]):
        ax = axes[row, pair*2+offset]
        ax.imshow(pixels)
        ax.axis('off')
        ax.set_title(item['id']+(' 原始区域' if offset == 0 else ' 模型视野'), fontsize=10)
fig.subplots_adjust(left=.02, right=.98, bottom=.02, top=.96, wspace=.06, hspace=.16)
fig.savefig(ROOT/'reference_input_qc.pdf')
fig.savefig(ROOT/'reference_input_qc.png', dpi=180)
plt.close(fig)
