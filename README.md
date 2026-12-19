# CI-RASP

**Can RASP predict which representation of a concept hierarchy makes reasoning easier, learning faster or inference cheaper?**

We test eight ways of writing the same tree. In the main comparison, the model weights, facts, names, sibling order and question stay fixed. We change only the format.

[Lab handoff](CODEX_HANDOFF.md) · [中文导航](docs/README.zh-CN.md) · [Hypotheses](docs/PROTOCOL.md) · [Data](docs/DATA.md) · [Training](docs/TRAINING.md) · [LLM evaluation](docs/LLM.md)

## One tree, three formats

The model reads the full tree before each question. Is `v42` a subclass of `v03`? Yes. Is it a subclass of `v11`? No.

<table>
<tr><th>Named XML · N</th><th>Generic XML with indentation · H</th><th>Markdown list · MD</th></tr>
<tr><td valign="top"><pre>&lt;v17&gt;
&lt;v03&gt;
&lt;v42&gt;
&lt;/v42&gt;
&lt;/v03&gt;
&lt;v11&gt;
&lt;/v11&gt;
&lt;/v17&gt;</pre></td><td valign="top"><pre>&lt;node id="v17"&gt;
  &lt;node id="v03"&gt;
    &lt;node id="v42"&gt;
    &lt;/node&gt;
  &lt;/node&gt;
  &lt;node id="v11"&gt;
  &lt;/node&gt;
&lt;/node&gt;</pre></td><td valign="top"><pre>- v17
  - v03
    - v42
  - v11</pre></td></tr>
</table>

## RQ2 · shared name binding · rq2-v4.0.0

**Frozen release for the full four-GPU RQ2 study.** Follow the [lab handoff](CODEX_HANDOFF.md) to run the complete study after authorization. The independent panel opens only after all training artifacts pass verification. RQ3 stays disabled. The previous frozen versions remain available at [rq2-v3.0.0](https://github.com/JinghanWu817/CI-RASP/tree/rq2-v3.0.0), [rq2-v2.0.0](https://github.com/JinghanWu817/CI-RASP/tree/rq2-v2.0.0) and [rq2-v1.0.0](https://github.com/JinghanWu817/CI-RASP/tree/rq2-v1.0.0). Each version has its own handoff and workspace.

## Quick start

For an offline CPU check on macOS or Linux, use the following setup. If your Python 3.11+ environment already includes NumPy, PyTorch and pytest, go straight to `./lab check`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,train]'
./lab check
```

Use `PYTHON=/path/to/python` to select an interpreter. These inspection commands need only NumPy.

| Command | Output |
|---|---|
| `./lab doctor` | Environment, free space, version fingerprint and example checks |
| `./lab rq1` | 30 queries on a six-node tree in each format |
| `./lab plan` | Study settings, switches and task counts |
| `./lab rq3 plan` | LLM settings and request counts |
| `./lab --help` | Available commands |

## Research questions

| Study | Comparison | Code |
|---|---|---|
| RQ1 | Which structural cues simplify an ancestor query? | [Reference algorithms](src/ci_rasp/rq1.py) · [28 format pairs](src/ci_rasp/directions.csv) |
| RQ2a | Train on all eight formats together. At fixed weights, compare how often each format gets all four questions right. Repeat across depths and positional encodings. | [Model](src/ci_rasp/rq2/network.py) · [Training](src/ci_rasp/rq2/worker.py) |
| RQ2b | Start eight learners from the same four-layer RoPE weights, then train each on one format. Compare learning curves and time to threshold. | [Matrix](src/ci_rasp/matrix.py) · [Analysis](src/ci_rasp/analysis.py) |
| RQ3 | Measure accuracy and inference cost on local LLMs. Test transfer to public graph benchmarks separately. | [Prompt](configs/rq3_prompt.json) · [Models](configs/rq3_matrix.json) · [Adapters](src/ci_rasp/rq3/public.py) |

## How RQ2 fits together

We use seeds 0–9. RQ2a covers depths 2, 3, 4 and 6 with RoPE and NoPE. RQ2b compares the eight learning curves at four layers with RoPE. Each parent learns to locate the two query names across all eight formats. This stage gives no ancestry labels. RQ2b measures how quickly the model learns ancestry **after** that common exposure.

| Stage | Jobs per seed | Total | Updates each |
|---|---|---:|---:|
| P · mixed binding | 4 depths × 2 positional encodings | 80 | 24,000 |
| A · mixed ancestry | One child for each of the eight parents | 80 | 128,000 |
| B · single-format ancestry | Eight children of the four-layer RoPE parent | 80 | 128,000 |

The [controller](src/ci_rasp/formal.py) is designed for four RTX 6000 Ada cards or four RTX A6000 cards on one host. With explicit RQ2 approval it checks the environment, prepares the banks, runs P followed by A and B, verifies all checkpoints, scores the independent panel and builds a results archive. Binding quality is recorded for every parent. All ten seeds stay in the primary analysis.

See the [protocol](docs/PROTOCOL.md) for the predictions and the [training guide](docs/TRAINING.md) for schedules and diagnostics. RQ3 has its own plan and is outside this run.
