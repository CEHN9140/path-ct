# M3D真实肾肿瘤针对性探索报告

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

原格式16题中10题为空；官方VQA空格格式16题中7题为空。空回答原始token为32000，即<|endoftext|>，属于模型generation_config的EOS；并非解析丢失文本。每条输入均恰好256个image patch token，两个run均无missing/unexpected/mismatched模型参数，且同run有非空回答。证据不支持简单的全模型未加载/特殊token被漏解码解释；具体原因仍未知。本轮不再继续调问题。

## 原格式主要观察

P005 full四题均空；local开放题输出多发肿块、强化及肾盂/UPJ浸润等额外判断，患者表记单发，且没有建立动态强化或浸润参考。local生长答endophytic，与患者级Entirely Endophytic兼容，但不计为金标准正确。

P006 full开放题答无法评估肾实质；local开放题能描述低密度成分及轮廓不规则。轮廓不规则不等同边界不清，低密度不等同囊性/坏死，不强行映射到专家二值标签。full生长只称endophytic，未明确entirely或无外生成分，类别信息不足：<50% exophytic本身也可呈以内生为主，不能据此认定分歧。local明确称entirely lacks any exophytic component，才与患者表<50% exophytic存在明确类目分歧；精确scan/lesion未知，不计算错误率。



空格格式敏感性：P005 full开放回答主要复述问题，生长题答indeterminate；local生长仍答endophytic，但额外称充满肾盂和输尿管。P006 full成分题答predominantly solid，与患者级参考兼容；full生长题先称不能确定看见病灶又称endophytic，保留为不确定/自相矛盾，不能硬判类别。P006 local开放答unclear boundary，与患者表清楚边界有分歧；local生长仅称endophytic并加充满肾盂/输尿管等未证实内容，未明确无外生成分，仍属于类别不充分。增加一个空格改变可回答性但未解决可靠性问题，不能选择性替代原结果。

边界与成分限定题原格式八题均空，不能补写成“无法判断”的模型回答。所有逐题原文、原token与空格敏感性结果均保留在raw_results*.json及逐项表。

## 证据边界与产物

病例级表型准确性一律“无法评估”，正确/错误字段为空；患者参考一致性只是探索性文字对照。动态强化、坏死比例、读者一致性、病灶级准确性与组织分子亚型均另表标记未评估，不默认真假。少量病例与单次固定问答不能外推至79例，不进入正式亚型数据。

输入图为input_qc_zh.pdf/png；三平面范围图为renal_context_qc_zh.pdf/png。alignment_audit.csv/json区分患者、UID与参考对齐；inputs_manifest.json和冻结npy记录每个输入；raw_results.json与raw_results_vqa_space.json保留两种格式；prompt_format_audit.json和prompt_token_audit.csv保存格式/EOS诊断；itemwise_exploratory_comparison.csv/json保留逐项对照；unassessed_items.csv列出未评估项。

官方来源：[TCGA-KIRC-Radiogenomics](https://www.cancerimagingarchive.net/analysis-result/tcga-kirc-radiogenomics/)，DOI 10.7937/K9/TCIA.2014.K6M61GDW。分析manifest/digest与原专家CSV保存在sources。未上传任何患者影像。没有重复部署、运行官方示例或空白测试，没有下载模型权重，没有扩展至79例。
