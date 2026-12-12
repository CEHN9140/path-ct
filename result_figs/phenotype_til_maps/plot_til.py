"""Chinese PDF/PNG plots using only this folder's frozen analysis inputs."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
font_manager.fontManager.addfont(str(ROOT/'fonts/DroidSansFallbackFull.ttf'))
plt.rcParams.update({'font.family': ['DejaVu Sans', 'Droid Sans Fallback'], 'font.size': 9,
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
GROUPS = [f'Subtype {letter}' for letter in 'ABCDE']
COLORS = ['#94AB9B', '#B98E95', '#91A7BB', '#CCB480', '#ADA0BF']
METRICS = ['til_positive_fraction', 'moran_i', 'mean_probability']


def main():
    table = pd.read_csv(ROOT/'patient_metrics.csv')
    tests = pd.read_csv(ROOT/'omnibus_tests.csv').set_index('metric')
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    for ax, metric, title, ylabel, scale in zip(axes, METRICS,
            ['TIL阳性比例', 'TIL空间聚集度', '平均TIL概率'],
            ['干净组织内阳性图块比例（%）', '四邻接空间自相关系数', '平均预测概率（%）'], [100, 1, 100]):
        samples = [table.loc[table.subtype == group, metric].dropna().to_numpy()*scale for group in GROUPS]
        boxes = ax.boxplot(samples, positions=np.arange(5), widths=.55, patch_artist=True,
                           showfliers=False, medianprops={'color': '#333333', 'linewidth': 1.2})
        for patch, color in zip(boxes['boxes'], COLORS):
            patch.set(facecolor=color, alpha=.6, edgecolor='#555555')
        for i, (values, color) in enumerate(zip(samples, COLORS)):
            ax.scatter(i+rng.uniform(-.15, .15, len(values)), values, s=18, color=color, edgecolor='white', linewidth=.35, zorder=3)
        ax.set_xticks(range(5), [f'亚型{letter}\n例数={len(values)}' for letter, values in zip('ABCDE', samples)])
        ax.set_ylabel(ylabel)
        q = tests.loc[metric, 'q_bh']
        ax.set_title(f'{title}\n总体检验校正后q={q:.3g}', fontsize=10)
        ax.tick_params(axis='x', length=0)
    fig.subplots_adjust(left=.065, right=.985, top=.80, bottom=.23, wspace=.42)
    fig.text(.5, .045, '每点为一名患者；箱体为四分位范围，中线为中位数；均为模型预测的辅助内部表征', ha='center', fontsize=9)
    fig.savefig(ROOT/'figure_til_subtype_boxplots.pdf')
    fig.savefig(ROOT/'figure_til_subtype_boxplots.png', dpi=300)
    plt.close(fig)

    selected = pd.read_csv(ROOT/'representative_cases.csv')
    fig, axes = plt.subplots(2, 5, figsize=(14.5, 7.2))
    for column, (_, row) in enumerate(selected.iterrows()):
        patient = row.patient_id
        source = Image.open(ROOT/'wsi_thumbnails'/f'{patient}.jpg')
        data = np.load(ROOT/'analysis_inputs'/f'{patient}.npz')
        valid = data['clean_fraction'] >= 128
        positive = valid & data['binary']
        height, width = positive.shape
        side = max(height, width)
        left, top = (side-width)/2, (side-height)/2
        extent = (left, left+width, top+height, top)
        for level in range(2):
            ax = axes[level, column]
            ax.imshow(source, extent=extent)
            ax.set_xlim(0, side)
            ax.set_ylim(side, 0)
            ax.axis('off')
            # Grid spacing is 50 microns. A 2 mm scale bar spans 40 grid cells.
            x, y = left+width*.07, top+height*.94
            ax.plot([x, x+40], [y, y], color='#202020', linewidth=2)
            ax.text(x+20, y-height*.035, '2毫米', ha='center', fontsize=8, color='#202020')
        axes[0, column].set_title(f'亚型{row.subtype[-1]}\n{patient}', fontsize=10)
        axes[1, column].imshow(np.ma.masked_where(~positive, np.ones(positive.shape)),
                               cmap=ListedColormap(['#007EA3']), alpha=.55, interpolation='nearest',
                               extent=extent, vmin=0, vmax=1)
        axes[1, column].set_title(f'阳性比例：{row.til_positive_fraction*100:.2f}%\n空间聚集度：{row.moran_i:.3f}', fontsize=9)
    fig.text(.01, .70, '原始切片\n缩略图', va='center', fontsize=10)
    fig.text(.01, .32, 'TIL预测\n叠加图', va='center', fontsize=10)
    fig.text(.5, .045, '蓝色：干净组织内的模型预测TIL阳性网格；每亚型按阳性比例最接近中位数选取，不能代表完整组织学特征', ha='center', fontsize=9)
    fig.subplots_adjust(left=.065, right=.99, top=.91, bottom=.10, wspace=.10, hspace=.16)
    fig.savefig(ROOT/'figure_til_representative_maps.pdf')
    fig.savefig(ROOT/'figure_til_representative_maps.png', dpi=250)
    plt.close(fig)

    files = sorted((ROOT/'analysis_inputs').glob('*.npz'))[:3]
    fig, axes = plt.subplots(3, 3, figsize=(10, 9))
    for row, path in enumerate(files):
        data = np.load(path)
        height, width = data['binary'].shape
        image = Image.open(ROOT/'wsi_thumbnails'/f'{path.stem}.jpg')
        axes[row, 0].imshow(image, extent=(0, width, height, 0))
        axes[row, 0].set_title(f'{path.stem} 原切片')
        axes[row, 1].imshow(data['clean_fraction'], cmap='gray', vmin=0, vmax=255)
        axes[row, 1].set_title('干净组织覆盖比例')
        axes[row, 2].imshow(image, extent=(0, width, height, 0))
        axes[row, 2].imshow(np.ma.masked_where(~data['binary'], np.ones((height, width))),
                            cmap='winter', vmin=0, vmax=1, alpha=.5, extent=(0, width, height, 0))
        axes[row, 2].set_title('原始TIL二值预测叠加')
        for ax in axes[row]:
            ax.axis('off')
    fig.tight_layout()
    fig.savefig(ROOT/'alignment_qc_sample.png', dpi=180)
    fig.savefig(ROOT/'alignment_qc_sample.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
