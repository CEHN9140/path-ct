# 病理与CT盲法小规模试验

本目录保留首轮实验及当时的访问状态。2026-12-12用户重新配置服务器登录后，SlideChat、MedGemma与CONCH访问已恢复；新的逐项VQA、权重核验与输入见[phenotype_vqa](../phenotype_vqa/README.md)，不覆盖本目录的首轮结果。

本目录是实际试运行目录，区别于上级`phenotype_research`文献调研。当前先固定10例、每型2例，模型运行前隐藏患者ID、亚型、RNA/WXS结果及临床分级。是否可以扩到79例，取决于真实输出的质量，不以JSON格式通过代替形态学正确性。

## 模型与访问状态

- 已尝试当前Hugging Face凭据下载MedGemma 1.5、CONCH和SlideChat的受限文件，实际文件请求返回401；没有绕过模型访问条件，也未接受新条款。
- 公开备选：[Lingshu-7B](https://huggingface.co/lingshu-medical-mllm/Lingshu-7B)，固定revision `b98aecd41dfd9d7545a6b8e2f4743ae8471bd7a9`。这是医学多模态模型，不是SlideChat，不将其表现等同于病理专用整张WSI模型。病理输入是4个空间区域×2个尺度，CT输入是跨自动病灶范围的有序切片；它们都不是完整病例所有组织或所有CT期相的穷尽解读。
- CT体积：[Merlin](https://github.com/StanfordMIMI/Merlin)，固定权重revision `66dd07585de79e4d8d70d67806da88f3ccaa5a0c`，生成模块`resnet_gpt2_best_stanford_report_generation_average_mtl.pt`。沿用官方原生3D预处理、肾脏报告前缀、单束确定性解码及1.2重复惩罚；本机使用bfloat16、开启生成缓存、最大新token数192（官方演示128），并非原作者环境的严格复现。
- 下载文件先完成官方LFS SHA-256校验，再用于推理；模型权重和第三方源码不提交Git。

## 输入、盲法与检查

`prepare_inputs.py`按预先冻结的随机种子20261211，每型随机抽取1名专家表可匹配患者和1名不可匹配患者，再打乱为P001–P010。匹配仅指患者ID，不代表专家评估与本项目扫描/病灶已对齐。该分层为小规模可用性核查，不代表79例随机总体或疗效估计。

- `inputs_manifest.json`只含匿名ID、图像位置及定位元数据，不含亚型或临床表型；推理脚本不读取解盲表。
- `blinding_key.csv`是单独的解盲映射，不作为模型输入。
- 每例复制原CT体积及掩膜，导出最多8张跨病灶范围的原始灰度轴位图，窗−150至250 HU，不包含红色轮廓或亚型文字。
- 病理在当前自动肿瘤候选坐标上按空间KMeans选4个位置，每个位置读取512微米和128微米边长的原始连续组织。采样不看亚型或“是否看起来不同”；自动候选区域可能混入正常结构，需复核，不能直接当成病理肿瘤金标准。
- `input_image_manifest.csv`保存坐标、视野、MPP和图像指纹；`pilot_input_review.pdf`保存匿名图像核查页。

## 输出与质量解释

`run_lingshu.py`保存原始响应、结构化解析、图像证据标签、推理耗时、生成token数及峰值显存。异常格式保留原始结果，不反复提问到出现期望答案。输入分辨率处理与确定性解码参数写在脚本中。

`--blank-control`将图像替换为明确记录的白色空白负对照。应无法评估组织形态；若仍肯定描述组织特征，应记录为图像依据不足，不能据此扩展形态结论。空白对照文件独立命名，不混入真实患者统计。

`run_merlin.py`另计算官方中心裁剪后保留的自动肿瘤掩膜比例。若病灶被裁掉或只保留部分，必须将其与模型遗漏分开，不能把输入缺失当作模型对完整病灶的判断。

所有输出初始均为`unreviewed_model_output`。本试验的技术指标包括完成率、结构化格式、证据标签合法性、空白对照和输入覆盖，不能据此宣称核分级、组织成分、坏死或侵犯已获临床验证。

## Merlin加载修改

第三方源码只对初始化/加载作窄修改：ResNet不再重复下载ImageNet参数，语言解码器从同一RadLLaMA配置构建，再由官方完整检查点严格加载全部参数；使用mmap读取大检查点。网络架构、输入预处理、权重及报告前缀不作科学性修改。严格加载若失败会直接报错，不继续生成。另取公开RadLLaMA分词器及配置，不重复下载整套已包含于检查点的语言模型参数。

## 重运行

在兼容GPU环境安装`requirements_pilot.txt`。模型下载脚本仅用于获得公开权重，不能用于绕过受限仓库。预备输入需要原项目数据；冻结后的10例模型推理使用本目录已有图像及体积。

```bash
python download_models.py
CUDA_VISIBLE_DEVICES=7 python run_lingshu.py --limit 1
CUDA_VISIBLE_DEVICES=7 python run_lingshu.py --limit 1 --modalities pathology --blank-control
CUDA_VISIBLE_DEVICES=0 python run_merlin.py --limit 1
```

本机缺失依赖安装到独立`/tmp/pathct-phenotype-deps`，没有升级项目环境。实际运行时需将该目录加入PYTHONPATH；迁移服务器应按依赖文件正常安装。`models/`及`vendor/`未纳入Git，复制代码不等同于自动携带全部模型。现有论文图不随本试验自动替换，未推送。

## 实际试跑结论

本次结果与限制见 [`pilot_report.md`](pilot_report.md)。Lingshu已完成10例配对输入、2份白色空白对照与3份CT局部视野补充响应。模型目前未通过形态解释所需的质量核查，不能将这些未经专家审阅的输出用于宣称五型各有某种病理或CT特征。`execution_manifest.json`记录输入体积与脚本指纹，`result_manifest.json`记录响应文件指纹。
