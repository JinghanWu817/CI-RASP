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

## Frozen RQ2 protocol · rq2-v2.0.0

**The current lab run ends at W/V review.** Use the [development-only handoff](CODEX_HANDOFF.md). It covers host checks, four GPU checks, development data generation and the W/V gates. Formal training and independent testing require separate authorization after review. The historical release [rq2-v1.0.0](https://github.com/JinghanWu817/CI-RASP/tree/rq2-v1.0.0) preserves the previous protocol.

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
| RQ2b | Train each format separately with a common binding budget τ and 128k joint updates. Compare learning curves and time to threshold. | [Matrix](src/ci_rasp/matrix.py) · [Analysis](src/ci_rasp/analysis.py) |
| RQ2c · optional | Split one mixed warm-up into eight separate learners per seed. Compare the format ordering with RQ2b in six paired blocks. | [Paired diagnostics](src/ci_rasp/rq2/costs.py) |
| RQ3 | Measure accuracy and inference cost on local LLMs. Test transfer to public graph benchmarks separately. | [Prompt](configs/rq3_prompt.json) · [Models](configs/rq3_matrix.json) · [Adapters](src/ci_rasp/rq3/public.py) |

## RQ2 workflow

W selects a single binding weight decay and duration τ. V checks the selection on fresh seeds and disjoint development groups. Neither phase uses format rankings to decide whether to proceed. Even after a successful V, the lab pauses for a human decision about C before formal training.

```mermaid
flowchart LR
    R[Frozen release and preflight] --> W[W · select wd and τ]
    W -->|qualified| V[V · independent checks]
    W -->|no window| X[Return diagnostics]
    V -->|failed| X
    V -->|passed| D[Stop for review and separate authorization]
    D -->|omit| A[A and B · 320 models]
    D -->|include| C[A and B plus 6 parents and 48 branches]
    A --> T[Verify all training artifacts]
    C --> T
    T --> S[Independent scoring · 640 trees]
```

W uses seeds 100–103 and V uses 200–201. A and B share block seeds 0–19. C uses the first six. The [protocol](docs/PROTOCOL.md) describes how the controls differ and why equal training budgets need a separate audit of name binding. The [lab handoff](CODEX_HANDOFF.md) lists offline checks and the review steps. RQ3 remains a separate proposal.
