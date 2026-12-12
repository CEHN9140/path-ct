"""Freeze paired image evidence and technical audits; does not assign medical phenotypes."""
import hashlib
import json
import shutil
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import openslide
import pandas as pd
from PIL import Image
from scipy import ndimage

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parents[1]
Image.MAX_IMAGE_PIXELS = None


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    for name in ['inputs', 'fonts']:
        (BASE/name).mkdir(exist_ok=True)
    for source in (BASE.parent/'phenotype_til_maps/fonts').iterdir():
        if source.is_file():
            shutil.copyfile(source, BASE/'fonts'/source.name)
    cohort = pd.read_csv(BASE.parent/'phenotype_til_maps/cohort_79.csv').sort_values('patient_id')
    assert cohort.groupby('subtype').size().tolist() == [10, 15, 11, 16, 27]
    cohort.to_csv(BASE/'cohort_79.csv', index=False)
    experts = pd.read_csv(BASE.parent/'phenotype_research/tcia_annotation_match_79.csv').rename(columns={'case_id':'patient_id'})
    expert_columns = ['patient_id', 'AxisLength', 'MultipleTumors', 'Side', 'WellDefinedMargin',
                      'SolidComposition', 'Necrosis', 'Calcification', 'GrowthPattern', 'HistGrade']
    experts = cohort.merge(experts[expert_columns], on='patient_id', validate='one_to_one')
    experts['evidence_level'] = '公开患者级专家记录；未完成本次扫描/期相/病灶绑定'
    experts.to_csv(BASE/'existing_patient_expert_labels.csv', index=False)
    audits, components, fields, sources = [], [], [], []
    for row in cohort.itertuples():
        patient = row.patient_id
        output = BASE/'inputs'/patient
        output.mkdir(exist_ok=True)
        cache = PROJECT/f'output_kirc/ct_radiomics/{patient}.json'
        payload = json.loads(cache.read_text())['payload']
        ctpath, maskpath = Path(payload['ct_path']), Path(payload['mask_path'])
        ctimg = nib.as_closest_canonical(nib.load(ctpath))
        maskimg = nib.as_closest_canonical(nib.load(maskpath))
        assert ctimg.shape == maskimg.shape and np.allclose(ctimg.affine, maskimg.affine), patient
        mask = np.asanyarray(maskimg.dataobj)
        values = np.unique(mask)
        label = int(payload['label'])
        binary = mask == label
        voxel_count = int(binary.sum())
        assert voxel_count > 0 and voxel_count == payload['mask_voxel_count'], patient
        spacing = nib.affines.voxel_sizes(ctimg.affine)
        vol = abs(np.linalg.det(ctimg.affine[:3,:3]))/1000
        union_box = ndimage.find_objects(binary.astype(np.uint8))[0]
        offset = np.array([s.start for s in union_box])
        cropped = binary[union_box]
        cc, n = ndimage.label(cropped, np.ones((3,3,3), dtype=bool))
        sizes = np.bincount(cc.ravel()); sizes[0] = 0
        order = sorted(range(1, n+1), key=lambda i: (-int(sizes[i]), i))
        objects = ndimage.find_objects(cc)
        centers = []
        for rank, idx in enumerate(order, 1):
            box = objects[idx-1]
            low = offset+np.array([s.start for s in box])
            high = offset+np.array([s.stop-1 for s in box])
            center = low+np.array(ndimage.center_of_mass(cc[box] == idx))
            centers.append(center)
            components.append({'patient_id':patient, 'rank':rank, 'voxels':int(sizes[idx]),
                               'fraction':float(sizes[idx]/voxel_count), 'volume_ml':float(sizes[idx]*vol),
                               'bbox_low_ijk':json.dumps(low.tolist()), 'bbox_high_ijk':json.dumps(high.tolist()),
                               'bbox_extent_mm':json.dumps(((high-low+1)*spacing).tolist()),
                               'centroid_RAS_mm':json.dumps(nib.affines.apply_affine(ctimg.affine, center).tolist())})
        extent = np.array([s.stop-s.start for s in union_box])*spacing
        flags = []
        if voxel_count < 100: flags.append('少于100体素')
        if extent.max() > 200: flags.append('union范围超过200mm')
        if n > 1: flags.append('多个连通域')
        if n > 1 and sizes[order[1]]/voxel_count >= .05: flags.append('第二域占比至少5%')
        qcpath = PROJECT/f'output_kirc/ct_qc/{patient}/selection_summary.json'
        series = json.loads(qcpath.read_text())['series_summaries']
        selected = [s for s in series if s['series_uid'] == payload['ct_identity']['series_uid']]
        assert len(selected) == 1
        selected = selected[0]
        phase = selected.get('inferred_phase', 'UNKNOWN')
        ct = np.asarray(ctimg.dataobj, dtype=np.float32)
        center = np.rint(centers[0]).astype(int)
        peak = int(binary.sum(axis=(0,1)).argmax())
        arrays = {'spacing_mm':spacing, 'affine':ctimg.affine}
        views = [(2,peak), (1,int(center[1])), (0,int(center[0]))]
        views += [(2,int(round(c[2]))) for c in centers[1:4]]
        for k, (axis,index) in enumerate(views):
            arrays[f'ct_{k}'] = np.take(ct,index,axis=axis).T
            arrays[f'mask_{k}'] = np.take(binary,index,axis=axis).T
            arrays[f'axis_index_{k}'] = np.array([axis,index])
            arrays[f'pixel_spacing_{k}'] = spacing[[i for i in range(3) if i != axis]]
        np.savez_compressed(output/'ct_views.npz', **arrays)
        del ct, mask, binary, cc
        wsi_cache = PROJECT/f'output_kirc/wsi_embeddings/{patient}.json'
        artifacts = json.loads(wsi_cache.read_text())['tool_result']['artifacts']
        h5path = Path(artifacts['tumor_coordinates_h5_path'])
        with h5py.File(h5path) as handle:
            coord = np.asarray(handle['source_coordinates'], dtype=float)
            attrs = dict(handle.attrs)
        assert len(coord) >= 3, patient
        wsi_path = Path(attrs['slide_path'])
        qc = json.loads((PROJECT/f'output_kirc/wsi_qc/{patient}/selection_summary.json').read_text())
        wsi_qc = next(s for s in qc['slide_summaries'] if Path(s['slide_path']).name == wsi_path.name)
        qc_mask = Image.open(wsi_qc['mask_path'])
        mpp = np.array([attrs['source_mpp_x'], attrs['source_mpp_y']])
        centers_xy = coord+np.array([attrs['source_patch_width'],attrs['source_patch_height']])/2
        physical = centers_xy*mpp
        _, _, vh = np.linalg.svd(physical-physical.mean(0), full_matrices=False)
        direction = vh[0]
        if direction[np.argmax(np.abs(direction))] < 0: direction = -direction
        ordering = np.argsort((physical-physical.mean(0))@direction, kind='stable')
        chosen = []
        for indices in np.array_split(ordering,3):
            distance = np.square(physical[indices]-np.median(physical[indices],axis=0)).sum(axis=1)
            chosen.append(int(indices[np.argmin(distance)]))
        with openslide.OpenSlide(str(wsi_path)) as slide:
            thumbnail = slide.get_thumbnail((1024,1024)).convert('RGB')
            thumbnail.save(output/'wsi_thumbnail.jpg', quality=95, subsampling=0)
            for field, idx in enumerate(chosen,1):
                for fov in [1024,256]:
                    pixel_size = np.rint(fov/mpp).astype(int)
                    origin = np.rint(centers_xy[idx]-pixel_size/2).astype(int)
                    level = slide.get_best_level_for_downsample(float(np.min(pixel_size/512)))
                    downsample = slide.level_downsamples[level]
                    region = slide.read_region(tuple(origin),level,tuple(np.ceil(pixel_size/downsample).astype(int)))
                    canvas = Image.new('RGB',region.size,'white'); canvas.paste(region,mask=region.getchannel('A'))
                    canvas.resize((512,512),Image.Resampling.LANCZOS).save(output/f'field_{field}_{fov}um.png')
                    qx0,qy0 = origin/slide.dimensions*np.array(qc_mask.size)
                    qx1,qy1 = (origin+pixel_size)/slide.dimensions*np.array(qc_mask.size)
                    qarray = np.asarray(qc_mask.crop((int(np.floor(qx0)),int(np.floor(qy0)),int(np.ceil(qx1)),int(np.ceil(qy1)))))
                    fields.append({'patient_id':patient,'field':field,'fov_um':fov,'candidate_index':idx,
                                   'level0_x':int(origin[0]),'level0_y':int(origin[1]),
                                   'level0_width':int(pixel_size[0]),'level0_height':int(pixel_size[1]),
                                   'center_x':float(centers_xy[idx,0]),'center_y':float(centers_xy[idx,1]),
                                   'read_level':level,'mpp_x':mpp[0],'mpp_y':mpp[1],
                                   'clean_tissue_fraction':float((qarray==1).mean()),
                                   'image':f'inputs/{patient}/field_{field}_{fov}um.png'})
            dimensions = slide.dimensions
        qc_mask.close()
        audits.append({'patient_id':patient,'subtype':row.subtype,'ct_shape':json.dumps(ctimg.shape),
                       'ct_spacing_mm':json.dumps(spacing.tolist()),'ct_mask_geometry_match':True,
                       'mask_labels':json.dumps(values.tolist()),'mask_voxels':voxel_count,
                       'cache_voxel_count_match':True,'volume_ml':voxel_count*vol,
                       'components_26':n,'largest_component_fraction':float(sizes[order[0]]/voxel_count),
                       'second_component_fraction':float(sizes[order[1]]/voxel_count) if n>1 else 0,
                       'union_extent_max_mm':float(extent.max()),'technical_review_flags':'；'.join(flags) or '未触发预设标记',
                       'selected_series_uid':payload['ct_identity']['series_uid'],
                       'series_description':selected.get('SeriesDescription',''),
                       'study_description':selected.get('StudyDescription',''),
                       'phase_metadata':phase,'phase_source':selected.get('phase_source','none'),
                       'wsi_file':wsi_path.name,'wsi_width':dimensions[0],'wsi_height':dimensions[1],
                       'candidate_fields':len(coord),'sampled_fields':3,
                       'ct_wsi_pairing_level':'patient_only','medical_review_status':'尚未完成逐例医学形态判读'})
        for kind, path in [('ct',ctpath),('mask',maskpath),('radiomics_cache',cache),('ct_qc',qcpath),
                           ('wsi',wsi_path),('coordinates',h5path),('grandqc_mask',Path(wsi_qc['mask_path']))]:
            # Full multi-gigabyte SVS files are identified by slide barcode and size, not hashed here.
            digest = sha256(path) if kind != 'wsi' else ''
            sources.append({'patient_id':patient,'kind':kind,'path':str(path),'bytes':path.stat().st_size,'sha256':digest})
        pd.DataFrame(audits).to_csv(BASE/'technical_audit_79.csv',index=False)
        pd.DataFrame(components).to_csv(BASE/'ct_components.csv',index=False)
        pd.DataFrame(fields).to_csv(BASE/'wsi_fields.csv',index=False)
        pd.DataFrame(sources).to_csv(BASE/'source_provenance.csv',index=False)
        print(patient,row.subtype,voxel_count,n,flags,flush=True)
    shutil.copyfile(BASE.parent/'phenotype_research/sources/TCGA_KIRC_Radiogenomics.csv', BASE/'source_TCIA_Radiogenomics.csv')
    print('Completed',len(audits),flush=True)


if __name__ == '__main__':
    main()
