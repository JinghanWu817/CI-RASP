# CI-RASP

**Can the structure exposed by a knowledge representation predict how well a Transformer will reason, how quickly it will learn and how much inference it will use?**

This is the research code for a study of concept inclusion in hierarchical knowledge bases. A concept is a subclass of its parent. The model receives a serialized knowledge base followed by one question. In the main paired comparison the weights, facts, names, sibling order and question stay fixed. Only the serialization changes.

[Lab handoff](CODEX_HANDOFF.md) · [中文导航](docs/README.zh-CN.md) · [Hypotheses](docs/PROTOCOL.md) · [Data](docs/DATA.md) · [Training](docs/TRAINING.md) · [LLM evaluation](docs/LLM.md)

> **Design review.** Study execution is disabled in [the configuration](configs/study.json). This source tree contains no previous experiments, generated study data, trained weights or reported findings. No formal release has been frozen.

## A concrete example

In each column `v42` is a subclass of `v03`. The question is appended after the entire body. Changing the target to `v11` gives a negative example with an identical body.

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

Use a source checkout on macOS or Linux with Python 3.11+. The project reads the checked-in configuration directly. Use an editable install. An environment that already has NumPy, pytest and PyTorch can go straight to `./lab check`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,train]'
./lab check
```

The check runs CPU fixtures with CUDA hidden. On an accelerator host use the lab's compatible PyTorch build. The inspection commands below need only NumPy. Set `PYTHON` to select an existing interpreter.

| Command | Output |
|---|---|
| `./lab doctor` | Python and package versions, free space on the checkout volume, source fingerprint and example checks |
| `./lab rq1` | Reference decisions on a fixed six-node example, 30 queries in each format |
| `./lab plan` | Control switches and symbolic training counts, without choosing seeds |
| `./lab rq3 plan` | Candidate LLM settings and request counts, offline |
| `./lab --help` | Phase-specific commands for an approved study |

## Study map

| Question | Intervention and endpoint | Code |
|---|---|---|
| RQ1 | Which structural cues reduce the cost of a decision procedure? Derive partial orders and identify abstentions. | [Reference procedures](src/ci_rasp/rq1.py) · [28 format pairs](src/ci_rasp/directions.csv) |
| RQ2a | One model learns eight formats. Compare paired four-question success at fixed weights across depths and positional encodings. | [Model](src/ci_rasp/rq2/network.py) · [Worker](src/ci_rasp/rq2/worker.py) |
| RQ2b | Each model learns a single format. Compare normalized area under the learning curve and censored time to threshold. | [Matrix](src/ci_rasp/matrix.py) · [Scoring](src/ci_rasp/analysis.py) |
| RQ3 | Test the common directions on local LLMs. Measure accuracy and inference usage separately. Additional public panels examine transfer to graphs. | [Prompt](configs/rq3_prompt.json) · [Models](configs/rq3_matrix.json) · [Adapters](src/ci_rasp/rq3/public.py) |

## Reproduction workflow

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

Each arrow across a release boundary needs an approved run. The development controller stops after V. Training has no test data loader. The independent scorer first verifies training receipts and then creates its own test bank. Study outputs belong in a separate private workspace. The [operator guide](CODEX_HANDOFF.md) covers progress checks, recovery, summaries and transferring only the intended files.

**Evidence boundary.** CPU tests exercise mathematical identities, synthetic fixtures, forward passes, gradient flow, checkpoint integrity and mocked inference. The full generation quotas, four-GPU workload and live model services still need target-host acceptance. The public extensions require separate source and model access. Publication metadata and redistribution terms remain with the authors.
