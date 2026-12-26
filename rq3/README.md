# RQ3 · Tree ancestry, accuracy and reasoning cost

发布版 `rq3-32k-prior` 复判已有校准，沿用 `rq3-32k-flex` 的模型、题单、配对种子和统计判据。正式推理和校准均每题最多生成 32,768 个 token，允许自然结束。主问题是同一模型回答同一祖先问题时，RASP 选出的表示能否提高整树正确率，或在保持质量的同时节省推理用量。合成自然树用于主检验，NCBI Taxonomy 提供同任务的外部迁移。见[统计方案](PROTOCOL.md)、[运行说明](RUNTIME.md)和[附录证明](LAYOUTS.md)。

仓库根目录的独立入口为 `./lab-rq3`。旧的 `./lab rq3` 属于 RQ2 发布包。发布版 [study.json](study.json) 的四个开关已开启。运行前用 `./lab-rq3 plan` 核对 `fingerprint` 与[固定指纹](rq3.sha256)。计划与单测只用 CPU，依赖 Python 3.11+、NumPy、SciPy 与 pytest。

```sh
./lab-rq3 plan
./lab-rq3 check
```

## 一次交付

这次复用已完成的 32k 校准。实验室保留三个互不重叠的目录，分别为已经下载的模型与 NCBI 快照 `run/`、原始校准 `run-32k-flex/`、本次正式评测 `run-32k-prior/`。前两者只读。新版从原运行记录定位资产，无需下载和令牌。沿用原 Python 环境、软件版本与 Ada 系列显卡。

先在 CPU 上运行下列命令。把 `BASE` 设为上次运行目录的父路径。原始 ZIP 只是摘要，原始工作区中的逐题回执和隐藏文件也必须在场。

```sh
set -eu
BASE=$(realpath -e "${BASE:?Set BASE to the parent of run-32k-flex}")
export OLD="$BASE/run-32k-flex"
export WORK="$BASE/run-32k-prior"
./lab-rq3 audit --reuse-calibration "$OLD"
```

复核通过后，由实验室 Codex 在同一台 Linux 节点获得 2–4 张 48 GB RTX 6000 Ada 即可提交下列命令。保留 `OLD`、`WORK` 与原 `RQ2_WORKDIR`，使用一个控制器。详见[交接单](CODEX_HANDOFF.md)。

```sh
./lab-rq3 run --reuse-calibration "$OLD" --workdir "$WORK" --approve-rq3
```

1. 控制器再次只读复核封存记录，在新目录原子写入题单、字节相同的回执与独立决定。记录原 REVIEW 与新版复判的依据。任何不符均停止，复用路径没有重做校准的分支。
2. 验证环境、显卡、输入长度、模型和原并发。原卡组与次序相同时复用合成检查，变化时以原并发补做合成检查。通过后自动进入正式评测。
3. 完成后交回 `rq3-COMPLETE.zip` 和 `.zip.sha256`。技术复核未通过则交回 `rq3-REVIEW.zip` 和校验。中断后沿用相同命令和目录续跑。

独立复现实验可在另行授权下显式指定 `--fresh-calibration`。本轮交接只使用 `--reuse-calibration`，两种模式不能混用。

## 按需调整卡数

默认使用调度器分给本作业的全部 GPU。Granite 8B 每张卡跑一个副本，其他模型每两张卡跑一个副本。第三张卡只增加 Granite 8B 的并行度，四个分片中仍有两个由同一张卡处理，实际提速可能有限。第四张卡可让其他模型同时跑两个副本。两张卡也能跑完整套实验，暂时没有更多资源时可以直接继续。

作业创建后，可在另一终端沿用同一个 `WORK` 设置目标卡数。下例将目标设为四张，命令本身无需 GPU。

```sh
./lab-rq3 scale --workdir "$WORK" --gpus 4
```

- 目标可设为 `2`、`3`、`4`，续跑时保留。改用 `--gpus auto` 可清除固定值。
- 目标在已分配并通过预检的卡数以内时，评测在当前批次或整对 A/H 计时批结束后调整并行度。
- 目标超出当前分配时，控制器收完在途工作，以 `INTERRUPTED` 和退出码 75 暂停。该命令不会替实验室申请新卡。确认可以换作业后再调高目标。旧作业结束后，在足够的同型号卡上用原目录、原环境和原命令续跑。卡的 UUID 或排列发生变化时，先用已确定的引擎并发重新做合成预检。

## 模型和请求量

| 代号 | 本地检查点 | 模式 | 评测次数 |
|---|---|---|---:|
| gemma26 | [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) | off + on，主检验 | 41,600 |
| granite8 | [ibm-granite/granite-4.2-8b](https://huggingface.co/ibm-granite/granite-4.2-8b) | off + on，完整复验 | 41,600 |
| qwen36 | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | off + on，三家族复验 | 25,200 |
| granite30 | [ibm-granite/granite-4.2-30b](https://huggingface.co/ibm-granite/granite-4.2-30b) | off | 9,600 |
| glm47 | [zai-org/GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash) | off | 9,600 |
| gemma31 | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | off | 9,600 |
| qwen38 | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | off | 9,600 |
| exaone45 | [LGAI-EXAONE/EXAONE-4.5-33B](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B) | off | 9,600 |

| 评测面板 | 独立单位与配对 | 请求 |
|---|---|---:|
| natural | 250 树 × 4 问 × 8 格式 × 11 设置 | 88,000 |
| paired | 50 块 × 4 问 × 8 格式 × 8 个 off | 12,800 |
| extra | 950 树 × 4 问 × A/H × 3 个 on | 22,800 |
| ncbi 匿名 | 100 树 × 4 问 × 8 格式 × 4 设置 | 12,800 |
| ncbi 学名 | 同上 | 12,800 |
| ncbi 同树置乱 | 100 树 × 4 问 × 8 格式 × 2 个 off | 6,400 |
| ncbi 无树先验 | 100 树 × 4 问 × 2 个 off，每问一次 | 800 |

满额评测 **156,400** 次，其中 on 为 **59,600** 次。单轮技术校准为 11 × 480 + 4 × 328 = **6,592** 次。本轮复判不新增校准生成，剩余 **156,400** 次正式请求。独立从头运行合计 **162,992** 次。若历史排除造成外部样本收缩，以实际树数 n 计算评测 123,600 + 328n。校准树独立保留。

每轮完整合成预检的用量如下，技术重试和更换卡组后的复核另计。H4 按原有逻辑分片保留 38 对计时批，调整卡数不改变配对、题序和种子。

| 分配卡数 | 11 个设置合计副本数 | 合成短测 | 容量探测 |
|---|---:|---:|---:|
| 2 | 13 | 104 | 13 |
| 3 | 15 | 120 | 15 |
| 4 | 26 | 208 | 26 |

## 输入和结果

- [panels.py](panels.py) 构造高度 4–8 的 40 节点树。四问、八格式与全部模式共享树和端点。正文在知道查询之前就可序列化。[tokens.py](tokens.py) 用每个模型的原生聊天模板核对完整输入 ID、开闭位置、查询槽和 token 距离。
- [ncbi.py](ncbi.py) 从本地[官方月档](https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump_archive/taxdmp_2026-12-01.zip)重建完整子树，按[参考根清单](ncbi_roots.json)核对。学名只改变标识符，不改变节点、边、次序或标签。仓库只分发快照指纹、根清单和重建程序。下载包、实名题目与模型回执均存放在仓库外。
- [analysis.py](analysis.py) 给出 H1 的 20 对整树净收益、H2-N 的高度差，以及 H4 的质量与成本联合判据。[natural.py](natural.py) 处理同高区间负担和重匹配。[external_stats.py](external_stats.py) 单列匿名迁移、学名交互、置乱、无树先验与词形诊断。所有分析先按同树配对。
- [budget.py](budget.py) 由同一轨迹回看 4k、8k、16k、32k 四个期限。只在 32k 检验主假设。[tail.py](tail.py) 检查 H2 尾部方向、H4 的四类节省与有利于 A 的延长假设。
- [architecture.py](architecture.py) 处理附录的条件性检验。旧结构见证及其局部反例只用于证明测试。正式入口不导入布局、镜像匹配或局部探测模块。

## 本地复核

```sh
export PYTHONPATH="$PWD:$PWD/src"
python3.12 -B -m rq3.ncbi "$NCBI_ZIP" --verify
python3.12 -B -m rq3.offline --index "$TOKENIZER_INDEX" --cache "$TOKENIZER_CACHE" \
  --ncbi "$NCBI_ZIP" --out "$NEW_AUDIT_DIR" --jobs 6
```

真实分词验收额外需要 Transformers 与本地 fast tokenizer。索引逐模型给出 repo、revision 和 files 的 SHA-256，缓存层次为模型代号和对应 revision。离线验收使用独立种子 927151，加载[随仓库发布的历史树形摘要](EXCLUSIONS.md)，校准和评测之间做全局树形去重。仅写出聚合、长度分布和参考 TaxID，不写可执行的推理题单。其余六个权重只额外分词学名视图，不增加 NCBI 推理请求。正式准备时自动应用同一份排除表。

## 分阶段维护入口

本轮交付使用上方的 audit 和 run。单独排查某阶段时仍可用原有入口，各阶段分别读取仓库外的绝对工作目录和授权记录。入口形如 `./lab-rq3 <stage> --workdir "$WORK" --approval "$RECORD"`。每阶段结束即返回。

| 阶段 | 额外输入 | 输出 |
|---|---|---|
| prepare | registry、exclusions 两个外部 JSON 路径和各自的 `_sha256`，另给 `ncbi_zip` 绝对路径 | 每设置题单、taxonomy.json、两份分布审计、support.json、input.json |
| calibrate | manifest_sha256 | 全部 11 个设置固定 32,768，单轮。触顶、P99 和低解析率列告警。技术完整性或系统性解析异常复核。八个权重全部汇集后统一给出 PASS 或 REVIEW，输出 calibration.json |
| evaluate | manifest_sha256、calibration_sha256 | 先 off 与 on 自然树，再计时补样和 NCBI，输出分片回执与 evaluation.json |
| report | manifest_sha256、evaluation_sha256 | summary.md、results.json、report.json |

- 公共字段由 [workflow.py](workflow.py) 校验，包含 `stage`、`study`、`workdir`、`approved`、`rq2_run_verified`、`license_reviewed`、`attention_masks_verified`。审核前要核对 RQ2 实际运行指纹和历史 Flash 排除表，检查各模型许可证与引擎实际掩码。
- exclusions 对象需提供 `rq2` 和 `flash` 两个非空列表。正式控制器只读取经校验的 [exclusions.json](exclusions.json)，每个条目是无序树形规范码的 SHA-256。旧分阶段接口兼容 20/32 位规范码。
- registry 以表中八个代号为键，每项含 `repo`、`revision`（完整提交）、`path`（绝对路径）、`sha256`（`workflow.snapshot` 的本地文件清单摘要）、`license`、`width`（单副本最大并发）。只加载本地快照，不启用动态远程代码。
- 实机需要实验室验证兼容的 PyTorch、Transformers、tokenizers、vLLM、nvidia-ml-py 和 CUDA 环境。实际 revision、版本、字典覆盖、引擎回执、显存和吞吐须另行验收。离线通过不代表已在 GPU 上运行。
