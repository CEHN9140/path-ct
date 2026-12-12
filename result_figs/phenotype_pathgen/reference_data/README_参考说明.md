# 病理参考输入与证据边界

本目录包含8个固定区域：R01–R05沿用此前QUILT试验输入；R06–R08是本轮未查看PathGen输出前固定的3个留出区域，来自同一新病例。它们不等于8名独立患者，也不构成外部临床验证。所有图像均为已发表文章插图裁切，不是完整WSI；不赋予裁切有效倍率。图注真值状态统一为 `caption_supported_not_expert_adjudicated`，训练集重叠和患者独立性为未知。

模型数据入口为 `model_inputs.json`，只含盲化ID、相对图片路径和hash。诊断、图注、真值、来源不能作为模型输入。`reference_inputs.json`保留旧字段及新增来源和分组信息；`reference_truth.csv`按区域×5维保存40行，缺证据一律 `unknown`，不作为阴性，也不借疾病名推导组织排列或胞质。`freeze_manifest.json`记录固定时间、输入/真值/来源hash；固定后不按模型输出筛图。

| 维度 | 有图注明确支持的区域 | 缺口 |
|---|---|---|
| 组织识别 | R01正常肾组织；R02–R08肾癌组织（R06还有原生肾小管） | 图注来源参考，未经病理专家盲评 |
| 组织排列 | R06微乳头；R07实性；R08右侧实性巢状及左侧微乳头 | R01–R05没有具体巢/腺泡排列的区域图注，不据病名赋值 |
| 细胞质 | R03透明及嗜酸混合；R04透明；R05嗜酸 | R02图注仅称ccRCC，故该维度未知；新病例正文有胞质描述，但严格图注参考不直接转移到R06/R07/R08 |
| 血管 | 无 | 不用经典ccRCC的通用分支血管描述替代当前区域证据 |
| 微环境 | R08左侧与微乳头区相关的淋巴组织，裁切中可见 | 不能等同弥漫肿瘤浸润淋巴细胞；其他区域炎症/纤维/坏死未知，正文的全肿瘤坏死比例不转移到局部裁切 |

R01–R05来源：[Features of increased malignancy in eosinophilic clear cell renal cell carcinoma](https://pmc.ncbi.nlm.nih.gov/articles/PMC7756750/)，DOI 10.1002/path.5532，Figure 1 A/B/G/H/I，CC BY 4.0。原图及全部旧裁切均已实际查看，裁切没有面板标签、诊断文字、人工框和比例尺。

R06–R08来源：[Clear Cell Renal Cell Carcinoma with Prominent Micropapillary Pattern: A Case Report of a Previously Undescribed Morphology](https://pmc.ncbi.nlm.nih.gov/articles/PMC11089822/)，DOI 10.1177/10668969231195071，Figure 1 B/C/A，**CC BY-NC 4.0**，不是CC BY；原图及裁切只能按非商业条款使用和分发，须保留署名和变更说明。本目录仅裁切，没有改动组织内容；三个裁切及原图均已实际查看。

已核查[Clear cell renal cell carcinoma with BAP1 mutation: a report of two cases](https://pmc.ncbi.nlm.nih.gov/articles/PMC10628621/)正文和图注。Figure 1/3/4/5本可支持巢/腺泡、纤维隔及浸润、血管网等，但PMC页面版权区仅显示AJCEU Copyright ©2023，未确认允许衍生图的许可，因此本目录不下载或发布其图像裁切。保留下载正文供许可及图注核查，不作为本次模型输入。

原图与来源网页保存在 `sources/`；每张裁切的坐标、原图hash和输出hash见 `reference_inputs.json`。`original_reference_*`保留原始QUILT清单作追溯，其中原路径属于历史记录；正式迁移和运行使用当前目录相对路径。`freeze_reference_data.py`可使用本目录已存原图复现裁切和清单，不需要旧目录或联网；不要在本次模型运行后重选区域或修改参考标签。
