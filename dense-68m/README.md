# tiny-gpt-win · 68M 稠密模型

这一版从 seed 42 的随机参数训练。8 层、12 头、768 隐藏维度，RoPE、RMSNorm、SwiGLU，词表 7,680，上下文 1,024。发布代码取自本次运行保存的源码快照。发布检查点保留训练时的权重、分词器、结构和步数，剔除了机器路径等运行元数据。

## 一张笔记本显卡上的两轮训练

第一轮要看模型能否续写中文原文。基础语料切成定长块，打乱顺序、无放回抽取。Windows 上的 RTX 5060 Laptop 使用 cuDNN 注意力，batch 8，BF16 自动混合精度配 FP32 参数和优化器，基础训练开启前向编译。第二轮从基础阶段按验证选出的检查点初始化，改用助手目标监督，batch 仍为 8，关闭前向编译，训练配置以 15% 概率抽取对话课程数据。基础训练和 SFT 都配置 300 步预热；两阶段的学习率范围分别为 6e-4 到 6e-5、1.5e-4 到 1.5e-5。[数据采样](modern_data.py) · [训练实现](train_modern.py)

训练时保留两套固定验证目标。同一份 SFT 检查点在对话验证集上的损失继续下降，在基础文本上的损失却已经上升。再回看模型原答，才分得清哪些变化是学会了跟随历史，哪些只是更会写出像答案的句子。这个经验后来用在 QuAI 身上：科学 SFT 同时保留数学复测，还区分科学回答完整正确与部分正确。[两阶段验证曲线](results/training-curve.png) · [QuAI 的配对评测](../quai-642m/results/science-sft.json)

## 运行一个回答

先从仓库根目录用 `python fetch_weights.py dense` 下载。以下为 PowerShell，使用兼容 CUDA/cuDNN、支持 BF16 的 NVIDIA GPU。两个阶段建议各用自己的虚拟环境。

```powershell
cd dense-68m
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python modern_inference.py --prompt "请原样重复括号里的文字：（春风拂柳）" --temperature 0 --tokens 48
```

省略 `--prompt` 进入交互。训练入口为 `train_modern.py --help`；`download_modern_data.py` 固定上游版本并核 SHA，`prepare_modern_data.py` 构建分词器、缓存及排除已知评测提示。先运行基础阶段，再用 `--initialize-from` 从基础 best 初始化 SFT。`--seconds` 是运行预算，实际步数受硬件速度影响。[基础配置](results/foundation-config.json) · [SFT 配置](results/sft-config.json)

## 结果

| 阶段 | 更新次数 | 计分 token | 训练墙钟 | GPU 峰值张量 |
|---|---:|---:|---:|---:|
| 基础训练 | 47,127 | 386,064,384 | 8,970 秒 | 3,194 MiB |
| 对话 SFT | 48,193 | 71,470,375 | 3,886 秒 | 3,454 MiB |

| 贪心生成，完整回答通过 | 基础模型 | SFT |
|---|---:|---:|
| 常识 | 2/20 | 3/20 |
| 严格指令 | 0/20 | 1/20 |
| 短历史记忆 | 1/20 | 7/20 |
| 成对历史均通过 | 0/10 | 2/10 |

同一套诊断提示，每条最多生成 96 个 token。完整通过要求回答核心问题、满足指令、没有实质性附加错误。保存的回答由 AI 逐条复核。SFT 的常识关键词自动命中为 10/20，完整通过只有 3/20，例如回答中出现了“氧”却把人吸收的气体写成“二氧化碳”。`evaluate_modern.py` 可以重新生成并计算自动筛选数，不能单凭该数字重建语义评分。[基础训练曲线数据](results/foundation-metrics.csv) · [SFT 曲线数据](results/sft-metrics.csv)
