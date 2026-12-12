# WSI-1｜组织学语义识别验证状态

使用本地 CONCH ViT-B-16 权重，对组织身份、结构、胞质及血管四组任务分开评分。每类别 3 条提示，分别归一化编码、平均后再归一化；预测表保留类别余弦、排名、各条提示的余弦以及同义提示在其序位上的获胜比例。模型输出仅为相似度。 [CONCH 上游](https://github.com/mahmoodlab/CONCH) · [模型可用性核对](pathology_model_availability.md) · [提示词](prompts.json) · [原始预测](outputs/pathology_validation_predictions.csv)

在原有 8 张文献图注对照上执行了 4 个任务。能映射到本次候选标签的图注结果为组织身份 6/7、结构 0/1、胞质 2/3、血管 0 个可用对照。其中唯一有明确正常肾图注支持的 R01 被排为肿瘤，唯一可单独映射的实性样本 R07 被排为巢状，R04 的透明胞质被排为混合型。其余一些图注描述混合的组织成分或形态，不能强行作为单类标签。这些图注对照缺少充分的类覆盖、不具备可确认的患者独立与放大倍率条件，且公开图注与预训练语料的重叠无法排除。Balanced Accuracy、Macro-F1、召回率及拒判率均未建立正式估计。 [图注对照计数与验证状态](outputs/pathology_validation_metrics.csv)

目前通过验证的任务数为 **0**。全 WSI 的语义推理和亚型级组织学面积比例仍待带有可追溯患者与区域的独立标签，尤其需要覆盖正常肾实质、肿瘤与混合区域。 [验证门槛结果](outputs/pathology_validated_tasks.json)
