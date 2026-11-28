# 来源、分工与使用范围

| 范围 | 归属与协作 |
|---|---|
| 68M 稠密实验 | 从随机参数开始，用 PyTorch 编写和运行基础训练、助手 token 监督微调及固定题诊断。源码取自正式运行快照。使用了上游文本数据集。 |
| QuAI 模型、训练和辅助实现 | 早期代码与分词器来自 jingyaogong 及贡献者的 MiniMind。固定上游已有稠密和 4 专家 Top‑1 模型。QuAI 复用了主干，扩展到 8 个更宽的专家，调整了 Top‑1 权重与路由均衡，增加注意力输出门控、负载诊断、跨设备 FP32 恢复、混合目标与独立网页。发布权重由 QuAI 训练流程从随机参数起步得到。[固定上游](https://github.com/jingyaogong/minimind/tree/f659b55761b754d306bd140573493a6543cafd7f) · [架构与实测对照](quai-642m/README.md#模型结构与上游) · [Apache-2.0 全文](quai-642m/LICENSE) · [第三方声明](quai-642m/THIRD_PARTY_NOTICES.md) |
| 参考项目与工具 | Andrej Karpathy 及社区的 [nanochat](https://github.com/karpathy/nanochat) 是端到端训练流程的学习参考；[Phoenix Mini LLM](https://zqdesigned.github.io/phoenix-mini-llm/learning/volume-12-inference-evaluation-and-debugging/04-eos-stopping-criteria-and-repetition/) 用于理解 EOS 与重复停止。感谢 PyTorch、Hugging Face Transformers/Tokenizers 和 FlashAttention 的维护者。 |
| AI 协作 | 发起人提出研究问题、选择预算与阶段、要求保留数学能力、冻结新题复测并决定展示哪些尝试。Codex 参与实现和重构、配置迁移、执行实验、排查运行问题、生成部分程序化训练材料、审阅开放题、开发浏览器界面和整理发布。这是人机协作记录，不对单个文件声称逐行人工原创。 |

QuAI 的 [致谢记录](quai-642m/docs/ACKNOWLEDGEMENTS.md) 说明了继承关系和命名迁移。公开版为首次使用者新增分片下载与校验、调整网页默认注意力后端，并整理了无训练机路径的 68M 推理包。

早期项目的调试笔记还对照了 Andrej Karpathy 的 [minGPT 显式注意力](https://github.com/karpathy/minGPT/blob/37baab71b9abea1b76ab957409a1cc2fbfba8a26/mingpt/model.py) 和 [nanoGPT 的 SDPA 实现](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py)，学习因果遮罩、缩放和融合算子验证；感谢作者提供可读的教学实现。

## 数据与模型

68M 使用了 [MiniMind Dataset 的固定版本](https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/312afb4f76391145c6902f765bb51691c09a12f5) 中的预训练与 SFT 文本。其数据卡列有 Apache-2.0 和 CC-BY-NC-2.0。QuAI 各阶段还使用过中文百科、FineWeb 教育文本、数学训练题及程序生成的基础算术；最后一轮科学短答以 OpenStax 的[物理](https://openstax.org/books/physics/pages/4-2-newtons-first-law-of-motion-inertia)、[化学](https://openstax.org/books/chemistry-2e/pages/2-3-atomic-structure-and-symbolism)和[生物](https://openstax.org/books/biology-2e/pages/46-2-energy-flow-through-ecosystems)概念作参考。

仓库展示个人学习与研究实验。仓库不再分发原始训练语料；使用者应查看各来源的数据条款。QuAI 代码的上游许可与第三方数据条款分别适用。两个推理检查点以研究展示形式提供，此次发布未另行授予通用商用许可。指标和图表来自对应阶段，不能用于直接给两种架构排名。
