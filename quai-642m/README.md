# QuAI · 642M MoE

8 层 decoder，8 个查询头、4 个 KV 头，词表 6,400。每个 token 只路由给 8 个专家中的 1 个。训练代码将专家命中次数按优化步累计，并监控持续负载失衡。运行状态设计覆盖 FP32 参数及 AdamW 矩、随机状态、学习率时钟与数据位置。[模型](src/model/model_quai.py) · [负载统计](src/trainer/moe_upgrade.py) · [状态契约](src/trainer/portable_state.py)

## 本地体验

先在仓库根目录运行 `python fetch_weights.py quai`。以下命令适用于 PowerShell 与支持 CUDA BF16 的 NVIDIA GPU。

```powershell
cd quai-642m
python -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python web/server.py
```

打开 http://127.0.0.1:8765 。权重为 FP32，计算使用 BF16。公开版让 PyTorch 自动选注意力后端；原训练用了 FA4，另行配置该依赖后，可用 `--attention-backend fa4`。服务核对完整权重和分词器的指纹。网页支持“问／答”“解：”和原文续写，可检查实际提示词、生成 token 和停止原因。更换格式可能显著改变表现。

要读训练实现或检查参数，从本目录运行：

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python -m trainer.train_pretrain --help
.\.venv\Scripts\python train_chat_portable.py --help
```

## 检查点的来历

随机初始化的 MoE 经原文预训练、继续预训练、监督训练、短推理训练和有限 GRPO，随后回放原文并做定向 SFT。早期 GRPO 先导跑了 256 组，其中 9 组产生实际策略更新。这里发布最后一轮基础科学 SFT 的 **step 164**；表中父模型是前一轮事实 SFT 的 **step 128**。

最后一轮包含数学 3,072 条、科学等短问答 1,984 条、续写 166 条，共 163,009 个助手监督目标 token。全参数 AdamW，学习率 2e-6、全局 batch 32、长度 1,024；prompt 与 padding 屏蔽，回复 EOS 参与监督。新阶段继承父模型参数并重建优化器。

| 固定新题、贪心解码 | 父 128 | 科学 SFT 164 |
|---|---:|---:|
| 数学完整推导，“解：” | 41/64 | 42/64 |
| 数学完整推导，“问／答” | 38/64 | 40/64 |
| 科学新情境完整正确 | 14/64 | 12/64 |
| 科学部分正确 | 3/64 | 12/64 |
| 科学错误或未答 | 47/64 | 40/64 |

这里有 **64 道数学题、32 道科学题，各测两种格式**。科学卷以已教概念的新情境考迁移。模型有时能复述“反射角等于入射角”，却未给出题中所求的 30°。按冻结标准，新情境完整正确数没有提高。数学过程与参考解核对，开放回答由 AI 逐条审阅。网页的解码防复读功能与上述固定评测是不同设置。[配对评测摘要](results/science-sft.json) · [发布说明与来源](../PROVENANCE.md)

历史 Streamlit 界面的两项回归测试还需要 streamlit==1.66.1；日常聊天入口为上面的 web/server.py。
