# SlideChat 四组最小推理核查

**当前运行路径中视觉输入确实影响了语言模型的首 token logits。** 两份 WSI 与白图使用同一个短问题，最终文本也不同。但是，官方训练示例的答案与其参考不一致，白图还生成了具体癌种、分级和淋巴结计数。当前部署技术上可执行，医学语义阳性对照未通过，现有结果不足以用于 WSI 形态归纳。 [原始结果](raw_results.jsonl) · [数值诊断](diagnostics.json)

## 运行与结果

使用冻结的官方 SlideChat 源码 fd978164490e8f776d497df394c0e48b53aa4047，实际调用官方 test_full.main 与官方 LLaVAModel。启动适配使用本地 Qwen 配置及分词器，略去本地没有的训练数据和 stage 1 权重，读取现有 stage 2 文件中的 module 并严格加载全部 385 个参数键。官方源文件保持原样。合并输入和文本生成仍由官方入口执行。当前环境用 PyTorch 的 Flash Attention 兼容实现和 Qwen SDPA，未复现作者的全部软件栈。 [官方 WSI 入口](https://github.com/uni-medical/SlideChat/blob/fd978164490e8f776d497df394c0e48b53aa4047/xtuner/tools/test_full.py) · [官方 stage 2 配置](https://github.com/uni-medical/SlideChat/blob/fd978164490e8f776d497df394c0e48b53aa4047/xtuner/configs/slidechat/stage_2.py)

T1 使用官方仓库的 train::1 配对示例，包括 3,172 条原始特征和原始问题。按官方测试接口由模板插入一次图像占位符，不把训练问答中的占位符重复附在问题后。T2–T4 原样复用缓存特征，封装为官方入口可读的 HDF5，每组 6,144 条。三组使用同一个问题 “Describe the histological features of this slide.” 病例身份和亚型没有进入模型。 [官方配对示例](https://github.com/uni-medical/SlideChat/blob/fd978164490e8f776d497df394c0e48b53aa4047/dataset/train_data_example.json)

| 测试 | 实际输出要点 | token 数与结束原因 |
| --- | --- | --- |
| T1 官方示例 | 模型答鳞状细胞癌。官方参考为乳腺浸润性导管癌，主诊断类别不一致 | 6，EOS |
| T2 WSI-01 | 描述肉眼标本颜色，并推断嗜铬细胞瘤 | 37，EOS |
| T3 WSI-02 | 报告肾上腺皮质样细胞及 zellballen，并断言无血管或包膜侵犯 | 51，EOS |
| T4 白图 | 生成乳腺小叶癌、Nottingham I 级、预后及 0/10 个腋窝淋巴结等具体断言 | 196，EOS |

T1 是仓库附带的训练示例，适合检查能否回答原始问题。其参考答案不作为独立性能评价。T4 的内容与已知无组织输入直接冲突，是本轮最清楚的失效证据。其余两个真实切片的回答保留原文，不当作已确认的病理所见。

## 与 4d2a03d3 的对照

| 核查点 | 结果 |
| --- | --- |
| CONCH 输入 | 两套代码均使用 512 维、未归一化的 CONCH 输出，关闭对比投影。本项目此前用 GrandQC 和空间抽样，官方原片入口用 DeepZoom、边缘过滤与 JPEG。因此原片预处理不能宣称完全等价，本轮没有重提特征。 |
| LongNet 与投影 | 官方和旧脚本在这一步均为 [1,N,512] → [N,1,512] → [1,N,3584]。输入、LongNet 输出、投影输出的形状、均值、标准差及范围均已保存。 |
| 聊天模板及特殊 token | 官方测试的 system 为空。四组的官方文本 token ID 与旧代码按同一问题重建的 ID 完全相同。图像占位符出现在索引 3，替换后的视觉区间逐值等于投影输出。 |
| 拼接 | 使用同一组投影向量时，四组官方多模态助手与旧手工拼接得到的 inputs_embeds 逐元素相同。 |
| Position IDs 与 mask | 官方助手省略显式 position IDs 和 mask，实际 Qwen 首次前传中，T2–T4 的位置为 0–6161，attention mask 全为 1。旧脚本显式传入全 1 mask。 |
| 生成配置 | 两者都用贪心及最多 512 token；本次官方入口关闭 KV cache，pad 为 151643，EOS 为 151645，并传入官方停词配置。旧脚本打开 cache 并将 pad 设为 EOS。四组实际均以 EOS 正常结束。 |
| Attention | 对记录到的实际 LongNet Flash 调用取首批次，在全部 key 上与显式 FP32 softmax 对照，所检验的输出最大误差为 0，logsumexp 最大误差约 1.19×10⁻⁷。该官方布局下单次调用的注意力序列轴长度为 1。这个局部数值检查无法替代第三方 Flash Attention 或 6,162 token Qwen 长序列的全模型对照。 |

## 视觉效应

下表的前三级为真实切片与白图特征逐元素差的 RMS，后两列对首个待生成 token 的完整 152,064 维 logits 计算。两次真实输入与白图相比均出现明确差异，但贪心解码的首选 token 仍均为 “The”，差异在后续生成中体现为不同文本。

| 与白图比较 | CONCH RMS | LongNet RMS | Projector RMS | 首 token logits L2 | logits 最大绝对差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| WSI-01 | 1.1464 | 1.3106 | 5.3780 | 530.77 | 8.0195 |
| WSI-02 | 1.1568 | 1.3511 | 5.6916 | 528.77 | 8.2559 |

现有证据排除了“本轮视觉特征没有到达语言模型”这一解释，也没有发现旧拼接在所检验的单样本场景中漏插或错位。短提示与官方生成配置同时改变，本轮无法把前次的逐 token 提纲复述单独归因于提示或某一生成选项。**当前可复现配置的部署已能接收视觉信息，但医学输出仍不可用。** 这限定于当前公开检查点和已核查的运行条件，不能据此推断 SlideChat 在其他部署或评测下的能力。 [运行脚本](run_official_check.py)
