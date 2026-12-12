"""Assemble linkage, prompt-format audit, exploratory comparisons, and Chinese report."""
import hashlib
import json
import textwrap
from pathlib import Path
import importlib.metadata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parent
manifest=json.loads((ROOT/'inputs_manifest.json').read_text())
alignment=pd.read_csv(ROOT/'alignment_audit.csv')
qc_sources=json.loads((ROOT/'qc_source_manifest.json').read_text())
assert all(hashlib.sha256((ROOT/x['file']).read_bytes()).hexdigest()==x['sha256'] for x in qc_sources)
raw=json.loads((ROOT/'raw_results.json').read_text())
sensitivity=json.loads((ROOT/'raw_results_vqa_space.json').read_text())
audit=json.loads((ROOT/'prompt_format_audit.json').read_text())
comparison=[]
for fmt,results in [('demo_no_separator',raw),('official_vqa_space',sensitivity)]:
 for r in results:
  a=alignment[alignment.analysis_id==r['analysis_id']].iloc[0];txt=r['raw_text'][0]
  field=r['question_id'];ref={'boundary':str(a.expert_WellDefinedMargin),'composition':str(a.expert_SolidComposition),'growth':str(a.expert_GrowthPattern),'open':'mixed morphology; no single reference' }[field]
  status='not_semantically_comparable'
  note='仅患者层级参考；扫描/期相/病灶未精确绑定，所有准确性均无法评估。'
  if not txt.strip():status='no_response';note+=' 模型仅输出EOS，不能补写为indeterminate。'
  elif field=='growth':
   if any(q in txt.lower() for q in ['indeterminate','not visible with certainty','insufficiently visible']):status='model_indeterminate_or_hedged'
   elif 'no exophytic' in txt.lower() or 'lacks any exophytic' in txt.lower() or 'without any exophytic' in txt.lower():
    status='patient_reference_concordant' if r['analysis_id']=='P005' else 'patient_reference_discordant'
   else:status='category_insufficient';note+=' endophytic未明确entirely/无外生，不能区分Entirely Endophytic与<50% exophytic。'
  elif field=='boundary':note+=' 轮廓不规则不等价于边界不清，禁止自动互换。'
  elif field=='composition':
   if 'predominantly solid' in txt.lower():status='patient_reference_concordant'
   note+=' 低密度不等于囊性或坏死；单期不定义动态强化。'
  elif 'unclear boundary' in txt.lower():status='patient_reference_boundary_discrepancy';note+=' 模型边界不清与患者级清楚边界记录有分歧；不据此判扫描级错误。'
  elif 'multiple' in txt.lower():status='patient_reference_multiplicity_discrepancy';note+=' 模型多发描述与患者表单发记录有分歧，不能据此认定扫描级错误。'
  comparison.append({'format':fmt,'analysis_id':r['analysis_id'],'view':r['view'],'question_id':field,'raw_text':txt,'expert_patient_reference':ref,'expert_patient_side':str(a.expert_Side),'expert_patient_multiple_tumors':str(a.expert_MultipleTumors),'expert_patient_well_defined_margin':str(a.expert_WellDefinedMargin),'expert_patient_solid_composition':str(a.expert_SolidComposition),'expert_patient_growth_pattern':str(a.expert_GrowthPattern),'exploratory_reference_comparison':status,'accuracy_evaluation':'无法评估','correct':None,'incorrect':None,'accuracy_denominator_eligible':False,'note_zh':note})
pd.DataFrame(comparison).to_csv(ROOT/'itemwise_exploratory_comparison.csv',index=False)
(ROOT/'itemwise_exploratory_comparison.json').write_text(json.dumps(comparison,indent=2,ensure_ascii=False))
unassessed=[]
for pid in ['P005','P006']:
 for view in ['full','local']:
  for field,reason in [('动态强化','仅单个所选体积，缺时间/期相对照及专家序列绑定'),('坏死比例','低密度/不均匀不能直接替代病理坏死或专家坏死比例；未建立强化判定依据'),('组织学与分子亚型','不在本轮目标；没有向模型提供'),('病灶级准确率','无专家病灶标识、空间mask、期相/序列绑定'),('阅片者一致性','发布CSV为单患者单行，没有逐阅片者标签或分歧记录，无法恢复')]:
   unassessed.append({'analysis_id':pid,'view':view,'phenotype':field,'status':'无法评估','reason':reason})
pd.DataFrame(unassessed).to_csv(ROOT/'unassessed_items.csv',index=False)
sourceaudit=json.loads((ROOT/'source_linkage_checks.json').read_text())
summary={'true_cases':2,'frozen_inputs':4,'tasks_per_format':16,'formats':2,'empty_original':audit['original_empty_count'],'empty_vqa_space':audit['vqa_space_empty_count'],'scan_gold_aligned_cases':0,'accuracy_computed':False,'source_linkage':sourceaudit,'all_array_hashes_valid':all(hashlib.sha256(np.load(ROOT/x['file']).tobytes()).hexdigest()==x['array_sha256'] for x in manifest)}
(ROOT/'result_summary.json').write_text(json.dumps(summary,indent=2))
font=ROOT/'fonts/DroidSansFallbackFull.ttf';font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'pdf.fonttype':42,'font.size':10})
# Redraw original-versus-frozen input QC exclusively from local snapshots.
fig,axes=plt.subplots(2,4,figsize=(15,9),layout='constrained')
for ri,pid in enumerate(['P005','P006']):
 d=np.load(ROOT/f'inputs/{pid}_qc_source.npz');peak=int(d['source_peak']);lo=d['crop_start'];hi=d['crop_stop'];shape=d['source_shape']
 for vi,view in enumerate(['full','local']):
  frozen=np.load(ROOT/f'inputs/{pid}_{view}.npy');ax=axes[ri,vi*2]
  ax.imshow(d['source_axial'].T[::-1],cmap='gray',vmin=-150,vmax=250)
  ax.contour(d['source_kidney_axial'].T[::-1],levels=[.5],colors=['#78b7a8'],linewidths=.8)
  ax.contour(d['source_tumor_axial'].T[::-1],levels=[.5],colors=['#bd8a66'],linewidths=.9)
  ax.add_patch(Rectangle((lo[0],shape[1]-hi[1]),hi[0]-lo[0],hi[1]-lo[1],fill=False,edgecolor='#9d8ab2',lw=1))
  ax.set_title(f'{pid} 原始轴位 z={peak}；右肾/瘤自动mask\n紫框为肾+瘤20mm范围，{view}输入')
  n=int(hi[2]-lo[2]) if view=='local' else int(shape[2]);idx=int(round((peak-(lo[2] if view=='local' else 0))/(n-1)*31));idx=max(0,min(31,idx))
  ax=axes[ri,vi*2+1];ax.imshow(frozen[0,idx],cmap='gray',vmin=0,vmax=1);ax.set_title(f'{pid} {view} 冻结输入 z={idx}/31\n32×256×256；仅输入QC')
for ax in axes.flat:ax.set_axis_off()
fig.suptitle('真实病例完整体积与肾脏上下文体积：输入及自动定位QC\n仅证明保留自动右肾与瘤mask；无专家扫描/目标对齐，不构成准确性验证',fontsize=14)
fig.savefig(ROOT/'input_qc_zh.png',dpi=180);fig.savefig(ROOT/'input_qc_zh.pdf');plt.close(fig)
# Physical-aspect multi-planar QC of source right-kidney/tumor context.
fig,axs=plt.subplots(2,3,figsize=(13,9),layout='constrained')
for row,pid in enumerate(['P005','P006']):
 rec=next(x for x in manifest if x['analysis_id']==pid and x['view']=='local')
 data=np.load(ROOT/f'inputs/{pid}_qc_source.npz');a=data['local_hu'];kid=data['local_kidney'];tum=data['local_tumor']
 lo=np.zeros(3,dtype=int);hi=np.array(a.shape);center=data['center_xyz'];sp=data['spacing_xyz']
 for col,(axis,label) in enumerate([(2,'轴位'),(1,'冠状位'),(0,'矢状位')]):
  inds=[i for i in range(3) if i!=axis];sl=[slice(int(l),int(h)) for l,h in zip(lo,hi)];sl[axis]=int(center[axis]);arr=a[tuple(sl)].T
  # Axial y increasing anterior -> flip vertical. Other planes z superior -> flip vertical.
  arr=arr[::-1];km=kid[tuple(sl)].T[::-1];tm=tum[tuple(sl)].T[::-1]
  ax=axs[row,col];ax.imshow(arr,cmap='gray',vmin=-150,vmax=250,aspect=sp[inds[1]]/sp[inds[0]])
  ax.contour(km,levels=[.5],colors=['#78b7a8'],linewidths=1);ax.contour(tm,levels=[.5],colors=['#bd8a66'],linewidths=1)
  ax.set_title(f'{pid} 原始{label}（物理纵横比）\n右肾+瘤；20mm周围范围');ax.axis('off')
fig.suptitle('局部范围解剖QC：自动mask完整保留，仍待人工全肾确认\n绿色=自动右肾，棕色=原自动瘤mask',fontsize=13)
fig.savefig(ROOT/'renal_context_qc_zh.png',dpi=180);fig.savefig(ROOT/'renal_context_qc_zh.pdf');plt.close(fig)
# A concise, directly readable Chinese report with links to full raw records in Markdown.
body=f'''# M3D真实肾肿瘤针对性探索报告

本轮仅复用固定M3D模型，对P005、P006做完整体积与含右肾/肿瘤/周围组织的局部体积问答。没有金标准扫描级对齐，因此不报告任何表型准确率。局部输入提高了部分问题的可回答性，但输出仍有空回答、语义不充分和患者参考分歧，不能据此认定M3D已能可靠提取肾癌表型。

## 专家参考对齐

原10例中的患者匹配为P001=TCGA-BP-4782、P003=TCGA-BP-5196、P004=TCGA-BP-5200、P005=TCGA-BP-5175、P006=TCGA-BP-4989。五例当前Series UID均出现在官方分析manifest中；这仅证明属于发布分析的影像集合。

患者层级：五例ID匹配已证实。研究/日期层级：P005官方仅一个CT study（脱敏日期1988-04-17）、4序列；P006两个study、21序列，含1990-05-16 CT与1990-06-22 MR。所选CT的Study/Series UID可从原DICOM和生产selection_summary追溯。专家CSV没有study/date/Series UID/期相字段，故无法指定专家使用哪次/哪个序列，P006尤有CT与MR混用可能。日期为脱敏日期，不是原始临床日期。

病灶层级：P005/P006专家表均记录右侧单发；当前自动瘤mask位于右肾，分别96.1%和77.8%与同grid自动右肾重叠。这支持目标侧别兼容，不证明专家标注的确为同一病灶；没有专家空间mask或病灶编号。序列层级：P005选中DELAYED SCANS，基于描述推断DEL；P006自动期相UNKNOWN，其StudyDescription含WITHOUT CONTRAST，但图像可见高密度肾实质/血管，不把文字标签作为无增强证据。二者不能算精确专家读片序列对齐。

发布CSV为单患者单行，不包含三个阅片者的逐人答案、分歧或裁决过程。原表完整保留；未知的读者分歧不会默认为一致共识。

## 输入与定位

排除此前mask异常的P001/P003/P004/P007/P009/P010；在其余候选中优先选择有患者参考的P005/P006。原自动瘤mask未改动；局部范围为同grid自动右肾mask与原瘤mask的并集，加各轴20mm物理距离，边界裁剪到源体积。两例保留100%自动右肾和瘤mask，肾mask均不接触源体积边界。左右肾距离证据排除了误把左肾作为目标的简单错误。完整全肾解剖范围仍待人工确认，不能以自动分割覆盖等同专家确认。

NIfTI源为LAS；反转y为LPS，再将xyz转为zyx，形成C,D,H,W。采用HU窗[-150,250]映射[0,1]及体积minmax，然后使用官方CropForeground默认正值前景与MONAI bilinear Resize至1×32×256×256。官方数据处理是从有序PNG/JPEG灰度堆叠得到D,H,W并做0–1/minmax、CropForeground、Resize；本轮HU窗与肾脏上下文裁剪是明确的适配，不是声称重现官方原始训练数据。各轴统一resize会改变物理纵横比，所有输入均有方向、spacing、bbox、shape、hash记录。输出冻结npy，推理不依赖重新预处理。原始轴位、局部HU/肾瘤mask绘图源数据另冻存在本目录NPZ，字体本地携带；assemble_report.py可在独立迁移目录重画两组PDF/PNG与中文报告，不需要原生产目录或模型。

## 问答与格式诊断

每输入固定四题：开放形态、边界、成分/内部密度、生长方式；不索取报告，不输入专家答案、分子亚型、RNA/WXS或基因。初始格式按官方demo直接连接256个image patch token与问题；官方VQA数据代码有一个ASCII空格分隔。发现差异后，保持问题、输入、参数完全不变，仅增加一个空格做独立格式敏感性，不覆盖初始结果、不按期望答案选择输出。

原格式16题中{audit['original_empty_count']}题为空；官方VQA空格格式16题中{audit['vqa_space_empty_count']}题为空。空回答原始token为32000，即<|endoftext|>，属于模型generation_config的EOS；并非解析丢失文本。每条输入均恰好256个image patch token，两个run均无missing/unexpected/mismatched模型参数，且同run有非空回答。证据不支持简单的全模型未加载/特殊token被漏解码解释；具体原因仍未知。本轮不再继续调问题。

## 原格式主要观察

P005 full四题均空；local开放题输出多发肿块、强化及肾盂/UPJ浸润等额外判断，患者表记单发，且没有建立动态强化或浸润参考。local生长答endophytic，与患者级Entirely Endophytic兼容，但不计为金标准正确。

P006 full开放题答无法评估肾实质；local开放题能描述低密度成分及轮廓不规则。轮廓不规则不等同边界不清，低密度不等同囊性/坏死，不强行映射到专家二值标签。full生长只称endophytic，未明确entirely或无外生成分，类别信息不足：<50% exophytic本身也可呈以内生为主，不能据此认定分歧。local明确称entirely lacks any exophytic component，才与患者表<50% exophytic存在明确类目分歧；精确scan/lesion未知，不计算错误率。



空格格式敏感性：P005 full开放回答主要复述问题，生长题答indeterminate；local生长仍答endophytic，但额外称充满肾盂和输尿管。P006 full成分题答predominantly solid，与患者级参考兼容；full生长题先称不能确定看见病灶又称endophytic，保留为不确定/自相矛盾，不能硬判类别。P006 local开放答unclear boundary，与患者表清楚边界有分歧；local生长仅称endophytic并加充满肾盂/输尿管等未证实内容，未明确无外生成分，仍属于类别不充分。增加一个空格改变可回答性但未解决可靠性问题，不能选择性替代原结果。

边界与成分限定题原格式八题均空，不能补写成“无法判断”的模型回答。所有逐题原文、原token与空格敏感性结果均保留在raw_results*.json及逐项表。

## 证据边界与产物

病例级表型准确性一律“无法评估”，正确/错误字段为空；患者参考一致性只是探索性文字对照。动态强化、坏死比例、读者一致性、病灶级准确性与组织分子亚型均另表标记未评估，不默认真假。少量病例与单次固定问答不能外推至79例，不进入正式亚型数据。

输入图为input_qc_zh.pdf/png；三平面范围图为renal_context_qc_zh.pdf/png。alignment_audit.csv/json区分患者、UID与参考对齐；inputs_manifest.json和冻结npy记录每个输入；raw_results.json与raw_results_vqa_space.json保留两种格式；prompt_format_audit.json和prompt_token_audit.csv保存格式/EOS诊断；itemwise_exploratory_comparison.csv/json保留逐项对照；unassessed_items.csv列出未评估项。

官方来源：[TCGA-KIRC-Radiogenomics](https://www.cancerimagingarchive.net/analysis-result/tcga-kirc-radiogenomics/)，DOI 10.7937/K9/TCIA.2014.K6M61GDW。分析manifest/digest与原专家CSV保存在sources。未上传任何患者影像。没有重复部署、运行官方示例或空白测试，没有下载模型权重，没有扩展至79例。
'''
(ROOT/'report_zh.md').write_text(body)
# Fixed text pages with explicit wrapping for Chinese; complete detailed raw tables remain external.
paragraphs=[p.replace('#','').strip() for p in body.split('\n\n') if p.strip()]
lines=[]
for p in paragraphs:
 lines.extend(textwrap.wrap(p,width=48,break_long_words=True,replace_whitespace=False));lines.append('')
with PdfPages(ROOT/'report_zh.pdf') as pdf:
 for start in range(0,len(lines),40):
  page=plt.figure(figsize=(8.27,11.69));page.text(.08,.95,'M3D真实病例针对性探索',fontsize=15,va='top')
  page.text(.08,.90,'\n'.join(lines[start:start+40]),fontsize=9.5,va='top',linespacing=1.65)
  page.text(.9,.04,str(start//40+1),ha='right',fontsize=8);pdf.savefig(page)
  if start==0:page.savefig(ROOT/'report_first_page_qc.png',dpi=130)
  plt.close(page)
print(json.dumps(summary,indent=2))
