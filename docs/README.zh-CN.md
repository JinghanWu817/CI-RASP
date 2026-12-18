# CI-RASP 中文导航

同一棵概念树、同一个问题，只换知识的写法。RASP 能否提前预测哪种写法更容易答对、学得更快，或消耗更少的推理词元？

## 第一次交接

当前仍在审阅实验设计，尚未冻结，所有实验开关均已关闭。老师那边只需拿到仓库，按 [CODEX_HANDOFF.md](../CODEX_HANDOFF.md) 做离线预检。环境准备好后，在仓库根目录运行以下命令。

```bash
./lab check
./lab rq3 plan
```

第一条用 CPU 检查示例、配置和单元测试，第二条列出模型和预计请求量。先回报版本、预检结果和服务器资源情况，后续按阶段确认。可直接把这句话发给老师的 Codex。

> Please follow the offline preflight in CODEX_HANDOFF.md and report the results before scheduling any experiments.

## 按论文阅读

- **RQ1**　[理论与预言](PROTOCOL.md) 比较 [28 对格式](../src/ci_rasp/directions.csv)。NoPE 有 23 对定向预言，RoPE、分训和 RQ3 共用其中 20 对。用 `./lab rq1` 检查小树示例。
- **RQ2**　[数据](DATA.md) 在服务器上重新生成，保留相同的树、名称和查询。[训练](TRAINING.md) 先检查名称定位和长程稳定性，再用混训模型比较同题改写，用分训模型比较学习速度。`./lab plan` 可查看任务数和开关。
- **RQ3**　[语言模型评测](LLM.md) 分别记录准确率、输入、输出和可观测的思考词元。公开基准和多父 DAG 单独分析。

[实验配置](../configs/study.json) 记录全部整数种子。W 用 100–103，V 用 200–201，A、B 和可选 O 在同一区组共用 0–19 中的同一个种子。改动种子会改变版本指纹，续训时沿用原版本、配置和运行目录。

用 `./lab status "$RUN_DIRECTORY"` 查看已保存的进度。RQ2 各阶段完成后，用 `./lab bundle "$RUN_DIRECTORY" --output "$RETURN_DIR/$RUN_ID.zip"` 导出汇总。数据、模型和审批文件留在仓库外的实验室工作目录。
