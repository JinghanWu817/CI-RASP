# CI-RASP 中文导航

研究问题是，给定相同知识和相同查询，能否在运行模型之前预测哪种写法更容易回答、学习更快、推理消耗更少。

**当前为审阅版。** 正式协议尚未冻结，生成研究题库、训练、终测和 LLM 调用均关闭。仓库可以独立交付，无需提供旧服务器目录、旧题库或检查点。

## 给老师的最短说明

把仓库和根目录的 [CODEX_HANDOFF.md](../CODEX_HANDOFF.md) 交给老师的 Codex。可直接发送下面这段话。

> Please read CODEX_HANDOFF.md. Complete the offline preflight only, report the release fingerprint, test summary and outstanding host requirements, and stop. Do not start any study phase.

装好依赖后，在仓库根目录执行 `./lab check`。这一步会隐藏 CUDA，只检查代码、极小合成样例和模拟接口。查看八格式预言用 `./lab rq1`，查看训练与 LLM 计划用 `./lab plan` 和 `./lab rq3 plan`。

## 按论文阅读

1. [研究设计与统计判据](PROTOCOL.md) 对照 [28 对格式](../src/ci_rasp/directions.csv)。NoPE 有 23 对定向预言，RoPE、分训和 RQ3 共用其中 20 对。21 对的原规则作次要对照。
2. [数据](DATA.md) 在目标机器生成新树。每棵树先确定名字、事实和顺序，再追加查询。训练、开发、独立评分与 RQ3 的树形做跨阶段排重。补题按新树可行性构造，实际数目会写入清单。
3. [从零训练](TRAINING.md) 先统一检验预热方案，再观察长日程下的定位保持和收敛。混训回答固定权重换写法是否有用，分训回答哪种写法学得更快。未过定位门槛的训练也纳入正式主分析。
4. [LLM](LLM.md) 分开统计正确率、输入、输出和可观测的思考词元。公开数据集用于外推。多父 DAG 的结果单独汇报。
5. 每个阶段的完成凭证是 `complete.json`。经批准执行后，用 `./lab status 运行目录` 查看落盘进度，`./lab bundle 运行目录 --output 仓库外的压缩包路径` 只导出 RQ2 汇总。实际数据、权重和审批文件留在实验室的受控目录。

## 交付边界

只需将源代码仓库交付给老师。现阶段无需网盘或 Hugging Face 数据仓。模型权重及公共基准由实验室按访问条件另行准备。本地完成 CPU 验收后，仍需另行批准目标机小规模验收，核实实际显存、速度、生成配额和模型模板。
