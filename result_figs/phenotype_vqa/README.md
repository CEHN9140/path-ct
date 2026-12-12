# 固定10例的逐维度医学视觉问答

本轮按用户给定方案执行：保留上一轮P001–P010及盲法，不重新抽样、不训练、不扩展79例。原试跑数据与回答不覆盖。本轮结果按用户后续指令提交至GitHub，版本以Git记录为准。

已完成146份回答与完整性核查。结论见[`vqa_report.md`](vqa_report.md)，逐条原始回答见[`responses_review.md`](responses_review.md)。Qwen通过本次四份空白拒答检查；这不是患者形态准确率验证，当前尚不能将输出直接作为五型医学特征。

## 冻结方案

1. 病理沿用原4个空间采样中心，分别准备2048微米组织视野和256微米细胞视野。每个问题仅看对应尺度的4张图，分别询问组织排列、细胞质形态。自动候选坐标不是专家确认的肿瘤，不能把每个视野都视为肿瘤金标准。
2. CT在自动病灶范围外扩30毫米，生成轴位、冠状位、矢状位，每个平面配对提供带红框定位图与无标记原图。各平面使用相同窗宽窗位与真实像素间距；红框仅是自动定位。分别询问形状边界与内部密度，不从单次采集推断强化、坏死或病理侵犯。
3. 对每个患者的四个问题独立启动对话，不带入其他问题回答；不给肾癌诊断、亚型、分子或临床信息，不强制JSON。确定性生成，限制回答长度，保留所有原始响应与完整消息，不根据预期答案重问。
4. 主试验每模型40次；P001额外4次全空白输入、2次错误CT定位输入。错误框位于自动掩膜之外，且尽量处于组织内，不假定该处医学正常。为避免多平面目标冲突，错误框对照只提供同一张轴位图的错误定位版与原图。它检验明显输入矛盾的处理，不能作为已知形态的阳性对照。
5. 本机可用的通用对照为Qwen3-VL-32B-Instruct。2026-12-12最初三个模型请求均返回401，进一步核查服务器旧token认证也失败；用户重新配置登录后，MedGemma 1.5、CONCH与SlideChat真实二阶段权重均验证可读。此前测试SlideChat配置路径不存在造成404，已纠正为`stage2_pth/mp_rank_00_model_states.pt`。获权后优先运行专用模型，不将通用模型等同于专用模型。
6. 技术验收包括病例覆盖、输入图像与提示留档、输出是否截断、空白和错误定位响应。无专家参考时，不报告“准确率”，不把两个模型一致当作真值。不以自由文本看起来合理来判定通过，不据此产生亚型医学结论。

本轮同时改变模型、视野、问题与分辨率，不能将与上轮的差异单独归因于VQA或提示词。每型2例不足以推断群体共性。病理专用模型访问、原始病理报告、TCIA同次扫描同病灶对齐及专家阅片仍是明确缺口。

## 文件与重运行

`prepare_inputs.py`重新取图需原项目WSI及上一轮冻结CT，生成后`inputs/`与`inputs_manifest.json`可独立用于本轮推理。`run_vqa.py`只读本目录图像，不读患者/亚型映射。`run_slidechat.py`只读取已保存的CONCH特征序列，不读取原始患者映射。模型权重在本机`models/`，不纳入Git；用`--model-path`指定图像模型目录。依赖见`requirements_vqa.txt`。其他服务器的账号仍需自己的模型访问许可。

```bash
python prepare_inputs.py
python setup_runtime.py
python download_authorized_models.py
CUDA_VISIBLE_DEVICES=GPU-uuid1,GPU-uuid2 python run_vqa.py --model qwen --model-path /path/to/Qwen3-VL-32B-Instruct
CUDA_VISIBLE_DEVICES=GPU-uuid1 python run_vqa.py --model medgemma --model-path models/medgemma
CUDA_VISIBLE_DEVICES=GPU-uuid1 python run_slidechat.py
```

用`nvidia-smi --query-gpu=uuid,memory.free --format=csv`查看显卡，将示例的`GPU-uuid1`等替换为实际空闲GPU的完整UUID。迁移已有冻结输入与CONCH特征后，无需重新运行`prepare_inputs.py`、`prepare_native_ct.py`或`extract_conch.py`。重新编码CONCH仍需原项目WSI，本目录不复制10张完整WSI。输入生成只用于首次冻结；准备新的输入版本应另存目录或使用新的输出标签，不覆盖本轮冻结图像。`python summarize_vqa.py`生成逐条原始回答核查包，全部任务完成后运行`python verify_vqa.py`核对输入绑定与146份回答覆盖。

基础组每个图像模型40份真实输入回答、4份空白回答、2份错误定位回答；SlideChat为20份真实输入及2份空白回答。另有MedGemma官方HU窗口补充组（20份真实、2份空白、2份基础错误定位重放）及首例SlideChat肾组织来源对照（2份真实、2份空白）。这些是不同输入组，不能混合计算患者数或重复当作独立病例。详细差异与兼容性修改见`deployment_notes.md`。本轮不再运行Lingshu，因为已获授权的模型优先；代码仍保留其调用选项。

输入核查发现原P001错误定位框部分越界，原输入与6份对应回答均保留，但不用于有效定位稳健性结论。`ct_wrong_inbounds_manifest.json`是单独补充的完整图内错误框，与真实框同尺寸且不重叠自动目标掩膜；MedGemma与Qwen分别补跑2问，保存于`results/*_inbounds/`。该框是否为医学正常组织仍未由专家确认。这4份补充加上原142份，共146份回答。

模型部署细节参见[Qwen官方模型卡](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct)、[SlideChat官方代码](https://github.com/uni-medical/SlideChat)、[MedGemma官方输入说明](https://huggingface.co/google/medgemma-1.5-4b-it/blob/main/README.md)。本轮本地Qwen的14片权重已逐片核对官方LFS SHA256，结果见`qwen_weight_verification.json`，不只依赖目录名称判断模型身份。
