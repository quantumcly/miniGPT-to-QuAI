# 致谢与参考

QuAI 的早期模型与训练工程源自 [MiniMind](https://github.com/jingyaogong/minimind)，感谢 jingyaogong 与社区贡献者。保留其Apache-2.0许可证，代码中原生成器讨论链接集中记录于 https://github.com/jingyaogong/minimind/discussions/611 。本项目的名称变更不撤销来源归属，也不声称原有实现全部为原创。

当前工程在此基础上形成了自己的8专家Top-1路由、持久负载保护、headwise注意力门控、FA4与FP32便携状态保存、严格恢复、数据/目标审计、后训练流程，以及独立本地/LAN聊天前端。2026-10-30统一将活动类、模块、配置模型类型、CLI和界面命名为QuAI；张量键和值保持兼容，旧运行记录原样归档。

感谢 [nanochat](https://github.com/karpathy/nanochat)（Andrej Karpathy及贡献者，MIT）作为端到端训练与推理工程的学习参考。当前文件盘点未确认直接引入的nanochat源码，因此这里注明学习参考，不虚构具体复制关系；若今后直接引入代码，应同时携带对应版权和许可证。

本地重复停止与采样实验还参考了 [Phoenix Mini LLM](https://zqdesigned.github.io/phoenix-mini-llm/learning/volume-12-inference-evaluation-and-debugging/04-eos-stopping-criteria-and-repetition/) 的学习资料。PyTorch、Hugging Face Transformers、FlashAttention等依赖的许可证保留在各自依赖发行包中。
