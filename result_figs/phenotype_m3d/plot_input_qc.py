"""Render frozen official input slices for technical inspection, without anatomical claims."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parent
font = ROOT.parent/'phenotype_ct_mask_audit/fonts/DroidSansFallbackFull.ttf'
font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family': ['DejaVu Sans', 'Droid Sans Fallback'], 'pdf.fonttype': 42})
volume = np.load(ROOT/'inputs/example_03.npy', allow_pickle=False)[0]
fig, axes = plt.subplots(1, 4, figsize=(14, 4), layout='constrained')
for ax, index in zip(axes, [6, 12, 18, 24]):
    ax.imshow(volume[index], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    ax.set_title(f'官方示例三：切片索引 {index}/31')
    ax.set_axis_off()
fig.suptitle('仅作输入技术核查；按数组存储方向显示；无人工解剖参考标注')
fig.savefig(ROOT/'official_example_input_qc.png', dpi=150)
fig.savefig(ROOT/'official_example_input_qc.pdf')
plt.close(fig)
