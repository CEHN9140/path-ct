# 五亚型TIL预测数据分析

本轮直接使用公开的2022 Inception-V4 TIL-Maps-23预测，不训练或运行新的病理模型。既有79例（五亚型10/15/11/16/27）均匹配到同一所选WSI切片条码的二值/概率图，共158份；来源、许可及原始DICOM保留在目录中。模型预测不等同于人工标注。

## 已完成结果

完整结果、统计方法及解释限制见[中文结果报告](report_zh.md)。B、D两组TIL预测阳性网格比例中位数为3.56%、9.70%，30项成对比较共同BH校正后q=0.00120；这不是经人工验证的淋巴细胞数量或免疫分型。

- [五亚型统计图PDF](figure_til_subtype_boxplots.pdf) / [PNG](figure_til_subtype_boxplots.png)
- [五亚型代表切片及预测叠加图PDF](figure_til_representative_maps.pdf) / [PNG](figure_til_representative_maps.png)
- [对齐核查样例PDF](alignment_qc_sample.pdf) / [PNG](alignment_qc_sample.png)

已在独立临时目录仅复制分析代码、79例冻结数组、缩略图和字体后重算、重画。统计表及代表病例完全一致，三张PNG逐像素一致，PDF重新生成；记录见`portability_verification.json`。该验证不需要原项目、完整WSI或GPU。

统计定义及证据边界见`protocol_zh.md`，计算前冻结记录见`analysis_freeze.json`。原始地图的零不能作为有效组织掩膜，分母来自既有GrandQC标签1（干净组织），按物理坐标投影至50微米网格；不新增分割模型，不把自动干净组织等同肿瘤实质。所有患者用于各自亚型，不按RNA预期方向删改数据。

## 文件与复现

- `cohort_79.csv`：固定患者及五亚型。
- `sources/`、`download_manifest.json`：官方清单、版本、源数据和下载hash。
- `dicom/`：匹配到的原始DICOM二值及概率图。
- `dicom_metadata.json`、`alignment_and_denominator_audit.csv`：算法、切片条码、参考UID、WSI物理尺寸与GrandQC追溯。
- `analysis_inputs/*.npz`：统计与绘图使用的地图和干净组织覆盖比例，直接可迁移。
- `wsi_thumbnails/*.jpg`：同一原始WSI的固定缩略图；为展示缩小并编码JPEG，不用于核形态诊断。
- `patient_metrics*.csv`、`omnibus_tests.csv`、`pairwise_tests.csv`：患者指标及全部检验；`denominator_sensitivity_pairwise.csv`保留预先指定的分母敏感性。
- `representative_cases.csv`：按亚型内主要TIL指标接近中位数选择的病例，不是依据图像外观挑选。

将整个目录复制到新服务器后，使用Python及`requirements.txt`中的分析/绘图库：

```bash
python analyze_til.py
python plot_til.py
```

这两步只读取当前目录冻结数据，无需原项目、完整SVS、GPU、模型权重或Google Cloud账号，生成中文PDF和PNG。实际环境版本记录随目录提供；OpenSlide仅为重建缩略图及掩膜的准备步骤所需，直接统计和重画不调用它。

`download_maps.py`可从官方公共S3重新取得固定地图。`prepare_analysis_inputs.py`是原项目中的来源准备步骤，需`local_wsi_inventory.csv`中记录的原SVS和原GrandQC mask，因此与冻结数据分析、重画两步区别说明；迁移后无需重新运行它。原始全分辨率GrandQC mask不重复打包，投影后的完整覆盖数组及其源hash均已冻结。重新选择其他组织区域或高倍视野需要原始SVS，当前缩略图不能恢复细胞级细节。

## MicroHet访问结果

作者官方模型说明确实列出`gs://microhet-pytorch-models`并说明Requester Pays。当前匿名请求返回401，信息为没有`storage.objects.list`权限，亦不能据该错误独立证明桶仍存在或权重可下载。本机未找到默认Google Cloud认证文件；本轮没有设置计费项目、调用付费下载或运行MicroHet。需要有相应读取权限的Google Cloud认证及可承担费用的项目后，才能进一步核查完整权重。

公开TIL地图已有全队列覆盖，当前不需要TILScout重新计算。透明/嗜酸胞质和血管结构仍没有获得新的患者专家标签，本轮TIL结果不能替代这些维度，也不能定义免疫荒漠/排斥/炎症的组织学类别。
