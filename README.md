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

## Quick start

The study is under review. Start with the offline CPU checks on macOS or Linux. If your Python 3.11+ environment already includes NumPy, PyTorch and pytest, go straight to `./lab check`.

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
| RQ2b | Train one model per format. Compare learning curves and time to threshold. | [Matrix](src/ci_rasp/matrix.py) · [Analysis](src/ci_rasp/analysis.py) |
| RQ3 | Measure accuracy and inference cost on local LLMs. Test transfer to public graph benchmarks separately. | [Prompt](configs/rq3_prompt.json) · [Models](configs/rq3_matrix.json) · [Adapters](src/ci_rasp/rq3/public.py) |

## Workflow

```mermaid
flowchart LR
    R[Rules and CPU checks] --> W[W · binding]
    W --> V[V · stability]
    V --> D{Review}
    D --> A[A · mixed]
    D --> B[B · separate]
    A --> S[Independent scoring]
    B --> S
    S --> L[RQ3 · local LLMs]
```

[Study settings](configs/study.json) define the integer seeds. W uses 100–103 and V uses 200–201. A, B and optional O share block seeds 0–19. Data generation, testing, bootstrap and RQ3 have separate seeds.

Development stops after V for review. Independent scoring generates the test data after training. See the [lab handoff](CODEX_HANDOFF.md) for phase approvals, checkpoints and reports. The full data quotas, GPU workload and live LLM services still need validation on the lab host.
