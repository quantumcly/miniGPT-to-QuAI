# 第三方来源与修改说明

## MiniMind

上游：https://github.com/jingyaogong/minimind 。早期模型、训练和部分辅助实现的来源项目；许可为Apache License 2.0，完整文本随本工程保存在 `LICENSE`。保留上游作者与贡献者归属。

QuAI对来源代码进行了架构/路由/训练目标/恢复契约等工程修改，并在2026-10-30重命名活动类、模块、CLI、配置和界面。改名不表示原来源已消失或全部代码为原创。涉及改名的来源文件头标明了本次命名迁移，详细说明见 `docs/ACKNOWLEDGEMENTS.md`。

## nanochat

https://github.com/karpathy/nanochat ，作者Andrej Karpathy及贡献者，MIT许可。列为学习参考；当前未确认存在直接复制的源码文件，未把其MIT许可套用于本项目的其他来源代码。

## 依赖与历史文件

独立依赖保留各自许可证。受保护的历史源码快照、原始模型元数据、优化器/RNG恢复档和训练审计不做品牌替换，以保持可验证性。当前活动树的源代码、前端和运行配置采用QuAI命名；上游名称只在本文件及致谢文档出现。
