"""Portable read-only CT mask audit; production files are accessed only with --verify-project-sources."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

BASE = Path(__file__).resolve().parent
OUT = BASE
PILOT = BASE.parent / 'phenotype_pilot'
font_manager.fontManager.addfont(str(BASE/'fonts/DroidSansFallbackFull.ttf'))
plt.rcParams.update({'font.family': ['DejaVu Sans', 'Droid Sans Fallback'], 'font.size': 9, 'pdf.fonttype': 42,
                     'axes.unicode_minus': False, 'savefig.facecolor': 'white'})


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def geometry(binary, affine):
    coords = np.argwhere(binary)
    low, high = coords.min(0), coords.max(0)
    spacing = nib.affines.voxel_sizes(affine)
    center = nib.affines.apply_affine(affine, coords.mean(0))
    return {'voxel_count': int(len(coords)), 'volume_ml': float(len(coords)*abs(np.linalg.det(affine[:3,:3]))/1000),
            'bbox_low_ijk': low.tolist(), 'bbox_high_ijk_inclusive': high.tolist(),
            'bbox_extent_mm': ((high-low+1)*spacing).tolist(), 'centroid_RAS_mm': center.tolist()}


def main():
    global OUT, PILOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=BASE)
    parser.add_argument('--pilot-dir', type=Path, default=PILOT)
    parser.add_argument('--limit', type=int, help='Render the first N cases; all 103 feature rows remain checked.')
    parser.add_argument('--verify-project-sources', type=Path, metavar='PROJECT_ROOT',
                        help='Explicitly rehash production sources under this project root; default never reads them.')
    args = parser.parse_args()
    OUT, PILOT = args.output_dir, args.pilot_dir
    OUT.mkdir(parents=True, exist_ok=True)
    cases = json.loads((BASE/'audit_inputs.json').read_text())['cases'][:args.limit]
    feature_audit = json.loads((BASE/'ct_feature_selection_audit.json').read_text())
    provenance = json.loads((BASE/'provenance_hashes.json').read_text())
    if args.verify_project_sources:
        root = args.verify_project_sources
        checks = {name:sha256(root/name) == expected for name,expected in provenance['source_code_sha256'].items()}
        for case in provenance['cases']:
            for kind in ['source_ct', 'source_mask']:
                checks[f"{case['analysis_id']}_{kind}"] = sha256(root/case['paths'][kind]) == case['sha256'][kind]
        (OUT/'project_source_verification.json').write_text(json.dumps(checks,indent=2))
        assert all(checks.values())
    summaries, labels, components, slices = [], [], [], []
    with PdfPages(OUT/'ct_mask_overlays.pdf') as pdf:
        for case in cases:
            aid = case['analysis_id']
            payload = case
            ctpath, maskpath = PILOT/case['ct_volume'], PILOT/case['ct_mask']
            ctimg = nib.as_closest_canonical(nib.load(ctpath))
            maskimg = nib.as_closest_canonical(nib.load(maskpath))
            assert ctimg.shape == maskimg.shape and np.allclose(ctimg.affine,maskimg.affine)
            ct = np.asarray(ctimg.dataobj, dtype=np.float32)
            mask = np.asanyarray(maskimg.dataobj)
            unique, counts = np.unique(mask, return_counts=True)
            label = int(payload['label'])
            binary = mask == label
            spacing = nib.affines.voxel_sizes(ctimg.affine)
            info = geometry(binary, ctimg.affine)
            assert info['voxel_count'] == payload['mask_voxel_count']
            for value, count in zip(unique, counts):
                row = {'analysis_id': aid, 'label': int(value), 'voxel_count': int(count), 'volume_ml': float(count*np.prod(spacing)/1000)}
                labels.append(row)
            foreground_info = []
            for value in unique[unique != 0]:
                foreground = mask == value
                box = ndi.find_objects(foreground.astype(np.uint8))[0]
                cropped = foreground[box]
                offset = np.array([s.start for s in box])
                for conn in [6, 26]:
                    cc, number = ndi.label(cropped, ndi.generate_binary_structure(3, 1 if conn == 6 else 3))
                    sizes = np.bincount(cc.ravel()); sizes[0] = 0
                    order = np.argsort(sizes[1:])[::-1]+1
                    objects = ndi.find_objects(cc)
                    for rank, idx in enumerate(order, 1):
                        subbox = objects[idx-1]
                        local = cc[subbox] == idx
                        shifted_affine = ctimg.affine.copy()
                        suboffset = offset+np.array([s.start for s in subbox])
                        shifted_affine[:3,3] = nib.affines.apply_affine(ctimg.affine,suboffset)
                        geom = geometry(local, shifted_affine)
                        geom['bbox_low_ijk'] = (np.array(geom['bbox_low_ijk'])+suboffset).tolist()
                        geom['bbox_high_ijk_inclusive'] = (np.array(geom['bbox_high_ijk_inclusive'])+suboffset).tolist()
                        row = {'analysis_id':aid, 'label':int(value), 'connectivity':conn, 'component_rank':rank,
                               'foreground_fraction':float(sizes[idx]/foreground.sum()), **geom}
                        components.append(row)
                        if conn == 26 and value == label:
                            foreground_info.append(row)
                    if value == label:
                        info[f'components_{conn}'] = int(number)
                        info[f'largest_fraction_{conn}'] = float(sizes[order[0]]/foreground.sum())
            summary = {'analysis_id':aid,'labels':unique.tolist(),'radiomics_label':label,**info,
                       'feature_count':payload['feature_count'],'ct_hash_match':case['ct_hash_match'],
                       'mask_hash_match':case['mask_hash_match']}
            summaries.append(summary)
            for z in range(mask.shape[2]):
                slices.append({'analysis_id':aid,'axial_index_RAS':z,'mask_voxels':int(binary[:,:,z].sum()),
                               'mask_area_mm2':float(binary[:,:,z].sum()*spacing[0]*spacing[1])})
            fig, axs = plt.subplots(3,3,figsize=(14,12),layout='constrained')
            center = nib.affines.apply_affine(np.linalg.inv(ctimg.affine), foreground_info[0]['centroid_RAS_mm']).round().astype(int)
            def draw(ax, axis, index, title):
                image = np.take(ct,index,axis=axis).T
                overlay = np.take(binary,index,axis=axis).T
                remaining = [i for i in range(3) if i!=axis]
                aspect = spacing[remaining[1]]/spacing[remaining[0]]
                ax.imshow(image,cmap='gray',vmin=-150,vmax=250,origin='lower',aspect=aspect,interpolation='nearest')
                ax.imshow(np.ma.masked_where(~overlay,overlay),cmap=matplotlib.colors.ListedColormap(['#ec6b55']),
                          alpha=.38,origin='lower',aspect=aspect,interpolation='nearest',vmin=0,vmax=1)
                if overlay.any():
                    ax.contour(overlay,levels=[.5],colors=['#ffb44c'],linewidths=.7)
                ax.set_title(title); ax.set_axis_off()
            draw(axs[0,0],2,int(center[2]),f'最大连通域中心：轴位 z={center[2]}')
            draw(axs[0,1],1,int(center[1]),f'最大连通域中心：冠状位 y={center[1]}')
            draw(axs[0,2],0,int(center[0]),f'最大连通域中心：矢状位 x={center[0]}')
            peak = int(binary.sum(axis=(0,1)).argmax())
            draw(axs[1,0],2,peak,f'总掩膜最大截面：z={peak}')
            for ax, rank in zip(axs[1,1:], [1,2]):
                if rank < len(foreground_info):
                    c = nib.affines.apply_affine(np.linalg.inv(ctimg.affine), foreground_info[rank]['centroid_RAS_mm'])
                    z = int(round(c[2]));draw(ax,2,z,f'第{rank+1}连通域中心层：z={z}（显示全mask）')
                else:
                    ax.axis('off');ax.text(.5,.5,'无该序位连通域',ha='center',transform=ax.transAxes)
            ax=axs[2,0]; ax.plot(np.arange(mask.shape[2]),binary.sum(axis=(0,1))*spacing[0]*spacing[1],color='#4f7582')
            ax.set(xlabel='轴位索引（标准RAS）',ylabel='掩膜面积 (mm²)',title='上下空间分布：全部轴位')
            ax=axs[2,1];sizes=np.array([r['volume_ml'] for r in foreground_info]);n=min(12,len(sizes))
            ax.bar(np.arange(1,n+1),sizes[:n],color='#7d9a95');ax.set(xlabel='26邻域连通域序位',ylabel='体积 (mL)',title=f'最大{n}个连通域；共{len(sizes)}个')
            ax=axs[2,2];ax.axis('off')
            text=f"{aid}\nlabel={label}；unique={unique.tolist()}\n体积 {info['volume_ml']:.3f} mL；{info['voxel_count']} voxels\n26邻域：{info['components_26']}域，最大占比 {info['largest_fraction_26']:.1%}\n6邻域：{info['components_6']}域\n范围mm：{np.round(info['bbox_extent_mm'],1).tolist()}\n橙色边界/红色透明区：原mask label 1\n窗位/窗宽对应 [-150, 250] HU\n轴位：左L→右R，下P→上A\n冠状位：左L→右R，下I→上S\n矢状位：左P→右A，下I→上S\n技术QC；未由影像专家确认癌灶"
            ax.text(0,1,text,va='top',linespacing=1.6)
            fig.suptitle(f'{aid} — 冻结原CT与自动掩膜三维审计（未经修剪或删除）',fontsize=15)
            fig.savefig(OUT/f'{aid}_overlay.png',dpi=150)
            pdf.savefig(fig);plt.close(fig)
            print(aid,summary,flush=True)
            del ct,mask,binary,cc
    write_csv('case_summary.csv',summaries)
    write_csv('label_inventory.csv',labels)
    write_csv('connected_components.csv',components)
    write_csv('axial_distribution.csv',slices)
    table = list(csv.DictReader((BASE.parent/'plot_inputs/final_subtype_analysis/ct_patient_features.csv').open()))
    names = list(table[0])[1:]
    frozen = list(csv.DictReader((BASE/'raw_ct_features_103.csv').open()))
    assert [row['case_id'] for row in frozen] == [row['case_id'] for row in table]
    assert list(frozen[0])[1:] == names
    raw = [[float(row[name]) for name in names] for row in frozen]
    raw = np.asarray(raw)
    standardized = (raw-raw.mean(0))/raw.std(0)
    stored = np.array([[float(row[name]) for name in names] for row in table])
    binding = {'table_rows':len(table), 'feature_columns':len(names),
               'feature_order_equals_retained_455':names == feature_audit['retained_features'],
               'max_absolute_difference_from_zscore_cached_features':float(np.max(np.abs(standardized-stored))),
               'allclose_1e-10':bool(np.allclose(standardized,stored,rtol=1e-10,atol=1e-10))}
    assert binding['feature_order_equals_retained_455'] and binding['allclose_1e-10']
    (OUT/'chapter4_feature_binding.json').write_text(json.dumps(binding,indent=2))


if __name__ == '__main__':
    main()
