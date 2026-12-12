# WSI-2｜CellViT 细胞核技术试跑

已从作者公开 Google Drive 链接下载并实际加载 CellViT-256 的 PanNuke checkpoint。对 A–E 每型选一个非已知疑点患者的高组织覆盖视野，另外纳入此前 4 个组织身份疑点视野，共 9 个视野、9 名患者。按已登记中心从原 WSI 读取约 256 μm 视野，转换为 1024 像素、约 0.25 μm/px 的模型输入。计数分母为扣除边缘后 GrandQC 的干净组织面积，保留核实例轮廓、中心位置、原始 MPP 和模型原始类别。其中 1 个视野的原始 MPP 约 0.494，其模型输入经过上采样，不能由此补回原始分辨率。 [官方实现与权重](https://github.com/TIO-IKIM/CellViT#inference) · [本次模型与输入记录](outputs/run_manifest.json)

总计保留 **2,697 个核实例**。单视野 236–364 个，干净组织面积约 0.060–0.062 mm²。九个视野的患者级核面积中位数范围为 **19.4–35.2 μm²**，最近邻距离中位数范围为 **6.54–9.01 μm**。核面积由实例像素面积和实际 MPP 计算，圆度使用同一轮廓的多边形面积与周长，偏心率由实例矩估计，最近邻限于同一视野。 [局部表型](outputs/nuclei_region_features.parquet) · [患者级 CSV](outputs/nuclei_patient_features.csv) · [核轮廓与坐标](outputs/nuclei_instances_pilot.parquet)

水平翻转复测后，将中心翻回原坐标，以 2 μm 为匹配半径做一对一核中心匹配。九个视野的匹配 F1 为 **0.966–0.990**，中位数 **0.975**。这支持输入扰动下的技术重复性，但同一模型可在两次推理中稳定地漏检或过分割相同细胞。当前缺少成对核边界标注与肿瘤细胞身份确认，疑点视野也未取得独立病理结论。因此结果描述的是**所选视野内全部检测核**，亚型表仅登记试跑样本，不进行亚型推断或全片扩展。 [逐区 QC](outputs/nuclei_segmentation_qc.csv) · [分组试跑汇总](outputs/nuclei_subtype_summary.csv)
