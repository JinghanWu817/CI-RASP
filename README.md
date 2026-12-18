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

## Frozen RQ2 run

Follow the [lab handoff](CODEX_HANDOFF.md) at tag `rq2-v1.0.0` on a Linux node with four RTX 6000 Ada GPUs. Use a dedicated absolute path outside Git for `WORK`. Start once within the allocation.

```bash
./lab rq2 --workdir "$WORK" --approve-rq2
```

The [frozen protocol](docs/PROTOCOL.md) fixes W selection, V acceptance, both formal matrices and independent scoring. A failed W or V decision stops the run for review. The formal test data are created only after all training receipts and checkpoints pass verification. RQ3 remains a separate proposal.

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
| RQ2b | Train one model per format for the same 128k joint updates as RQ2a. Compare learning curves and time to threshold. | [Matrix](src/ci_rasp/matrix.py) · [Analysis](src/ci_rasp/analysis.py) |
| RQ3 | Measure accuracy and inference cost on local LLMs. Test transfer to public graph benchmarks separately. | [Prompt](configs/rq3_prompt.json) · [Models](configs/rq3_matrix.json) · [Adapters](src/ci_rasp/rq3/public.py) |

## Workflow

```mermaid
flowchart LR
    R[CPU and GPU checks] --> W[W · binding]
    W -->|setting qualifies| V[V · stability]
    W -->|neither qualifies| X[Diagnostic ZIP and stop]
    V -->|checks fail| X
    V -->|checks pass| A[A · 160 mixed]
    A --> B[B · 160 separate]
    B --> C[Verify all training artifacts]
    C --> S[Independent scoring · 640 trees]
    S --> Z[Results ZIP and stop]
```

[Study settings](configs/study.json) define integer seeds. W uses 100–103 and V uses 200–201. A and B share block seeds 0–19. Data generation, independent testing, bootstrap and RQ3 have separate seeds.

See the [lab handoff](CODEX_HANDOFF.md) for scheduling, recovery and result files. [Further studies](docs/LATER_PHASES.md) require separate decisions.
