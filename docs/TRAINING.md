# RQ2 training and artifact guide

**Frozen release · `rq2-frozen`.** Use `./lab plan` to inspect the ten-seed assignments. The [protocol](PROTOCOL.md) defines the comparisons and the [configuration](../configs/study.json) specifies the budgets.

## Running the approved release

Use the following command once the full RQ2 study is authorized on the lab server. `WORK` must be a private, persistent absolute directory outside the checkout. Start with an unused directory for the new release.

```bash
./lab rq2 --workdir "$WORK" --approve-rq2
```

The command covers the entire study, including independent scoring. It verifies the release and storage, runs offline and synthetic GPU checks, prepares training and development data, and trains all 80 P parents. Once the parent checkpoints have been verified, four workers draw the 80 A and 80 B jobs from a common queue. Each GPU trains one model at a time. A worker failure stops the other workers. The controller audits all training artifacts before generating the independent panel, scoring the snapshots and preparing the aggregate archive. No model is removed for poor binding or a weak learning curve.

### Allocation and preflight

- Use one Linux node with four **RTX 6000 Ada 48 GB** cards or four **RTX A6000 48 GB** cards. Request 16 CPU cores and 96 GiB of host memory. Reserve at least 320 GiB of free persistent storage for a fresh run and check the user quota. Plan for 100,000 files and directories. The controller tests locking, hard links and atomic replacement in the actual work directory before GPU preflight.
- Use Python 3.11 or newer, NumPy 1.26 to below 3, pytest 7.4 to below 10 and a CUDA build of PyTorch 2.5 to below 3. The offline suite must pass with no skipped tests. The controller records the Python, NumPy, PyTorch, CUDA build and NVIDIA driver versions, GPU model and compute capability in `environment.json`.
- The [GPU check](../src/ci_rasp/rq2/preflight.py) verifies distinct physical devices, matching model and compute capability, and 44–48 GiB of reported memory per card. The lower bound allows for ECC and driver reservations on a 48 GB card. A mixed allocation or a Quadro RTX 6000 fails preflight. Device UUIDs are used only for the uniqueness check.
- Each card runs nine synthetic profiles. Eight cover mixed RoPE and NoPE models at depths 2, 3, 4 and 6. The ninth checks four-layer RoPE on JI, the longest single format. Each profile performs three binding and three joint updates. The timings cover the full three steps in each stage, including optimizer initialization on the first update. The checks cover FP32, disabled TF32, gradients, fused AdamW row protection, optimizer recovery and agreement between packed and independent predictions on an 874-slot JI example.
- The memory check compares initially free memory with the larger of peak allocated and peak reserved memory. At least 1 GiB must remain for the larger study banks. These short synthetic profiles measure neither full-run throughput nor the full memory demand of the study banks.

## One parent per seed, depth and positional encoding

Each seed from 0 through 9 initializes four depths with RoPE and NoPE. All 80 parents supply one mixed branch each. Only the ten four-layer RoPE parents also supply eight single-format branches each. For example, `P01-L4-rope-mix` is the parent for seed 0 at depth 4. Both `A01-L4-rope-mix` and `B01-L4-rope-JI` inherit its final binding checkpoint. The numeric part of the job ID is the one-based block index.

The [branch loader](../src/ci_rasp/rq2/fork.py) verifies the assigned parent, SHA-256 digest, checkpoint metadata, seed, depth, encoding and per-format binding record. Each child keeps a byte-identical local copy of the parent's `stage1.pt` and checksum file. It starts with a new optimizer and a separately initialized order head. At joint step zero the four-layer RoPE A model and all eight B branches must produce the same prediction sequence for each rendering of `fresh`.

### Decoder and objectives

Each ordered tree has 40 nodes. The [lexer](../src/ci_rasp/formats.py) represents each slot as a literal and an optional name. The query appends three slots for source, target and READ. The decoder sums the literal and name embeddings. A single question uses at most 1,024 slots. Questions about the same tree can reuse the causal prefix. Each question retains its own positions and cannot attend to padding or any other question.

The [decoder](../src/ci_rasp/rq2/network.py) has 2, 3, 4 or 6 pre-norm blocks, width 256, eight heads, a 1,024-unit GELU feed-forward layer and no dropout. RoPE rotates queries and keys. NoPE uses the identity rotation. Two logits from the normalized final READ state determine the answer, with ties assigned to class 0.

| Stage | Steps | Matrix weight decay | Learning rate |
|---|---:|---:|---|
| P · mixed name binding | 24,000 | 0.3 | Linear rise to 0.0003 over 500 steps, hold through 12k, cosine decay to 0.00003 at 24k |
| A and B · joint training | 128,000 | 0.1 | Linear rise to 0.00015 over 500 steps, cosine decay to 0.00003 at 128k |

The [worker](../src/ci_rasp/rq2/worker.py) uses FP32 with TF32 disabled, AdamW with betas (0.9, 0.95) and epsilon $10^{-8}$, and global gradient norm clipping at 1. The 64k joint checkpoint lies halfway through the same learning-rate schedule. It causes no restart.

**Binding.** From READ in block 2, heads 0 and 1 score the source and target against the 40 first mentions using scaled query–key products. The loss averages the two cross-entropies. Mention indices select scores for supervision and measurement only. The attention mask allows named closing tags in N and NH. Identifying both first mentions gives no direct supervision on closing tags or ancestry.

Binding uses 128 of the second block's 768 packed QKV rows. After each binding update, restore the other 640 weight rows and all literal and name embedding rows absent from the entire training input. A token absent only from one batch remains eligible for updates. This protection ends at the transition to joint training.

**Joint training.** Sum the binary answer cross-entropy, binding loss and three-class order cross-entropy with equal weights. The auxiliary head applies its own LayerNorm to the final block's READ residual before the decoder's final normalization. It predicts whether the source occurs before, inside or after the target subtree. Inference uses only the exported decoder.

## Batches and exposure

One update contains 64 questions in eight slots of eight. P and A assign one format to each slot. B renders all slots in its assigned format. During binding, each update uses 64 distinct view indices. During joint training, each slot contains all eight questions from one view, with two before, four inside and two after the target subtree. Odd joint epochs use the original bank and even epochs use the alternate questions on the same named trees. Each epoch spans 8,000 updates.

The block seed initializes the decoder. NumPy SeedSequence supplies separate streams for the order head and each binding or joint epoch. PCG64 reconstructs the [epoch schedule](../src/ci_rasp/rq2/batches.py) directly from its index. The configured microbatch contains all 64 questions. The accumulation code weights each part by its share of 64 before a single clip and optimizer step.

| Exposure | Questions per model | Questions per format |
|---|---:|---:|
| P | 1,536,000 | 192,000 |
| A after branching | 8,192,000 | 1,024,000 |
| B after branching | 8,192,000 | 8,192,000 in the assigned format |

Each path includes 9,728,000 presentations. Counting the shared prefix in each of 160 paths gives 1,556,480,000 logical exposures. Counting the actual work of 80 parents and 160 joint models gives **1,433,600,000 presentations**. Count each parent once when adding device time. The sum of worker times differs from elapsed wall time because four workers run in parallel.

## Development measurements

P records source, target and double-hit rates and binding loss on `dv` and `probe` every 1,000 updates. Each contains 1,000 matched views. The [diagnostic labels](PROTOCOL.md#binding-and-stability-diagnostics) describe the final 24k checkpoint. All subsequent schedules use joint step numbers, with step 0 measured before the first joint update.

| Measurement | A · mixed | B · single format |
|---|---|---|
| Development frames and full `dev4` | 0 and every 2k, 65 frames | Same plus 250, 500 and 1k, 68 frames |
| Full `fresh` | 0 and every 4k, all formats | Every frame, assigned format |
| `cross_fresh` | Covered by `fresh` | All formats at 0, 8k, 32k, 64k and 128k |
| Matched development views | All 2,000 at 0 and every 8k, first 160 at other frames | Same |
| Binding on `dv` | 0, 2k, 4k, 8k, 16k, 112k, 120k and 128k | Same |
| Inference snapshots | 0 and every 16k, 9 files | Every frame, 68 files |

`dev4` and `fresh` each contain 320 distinct four-question trees. At step zero, `pred_sha256` covers the ordered predictions for each format on `fresh`. The last matched frame includes counterfactual controls. `final_rms` measures the pre-normalization READ residual and `common_rms` measures its mean vector. Keep the assigned endpoint even when the learning curve is still moving.

## Artifacts and recovery

Use `./lab status "$WORK"` to inspect saved progress. The controller writes `progress.json` and `preflight.json` in the work directory. The controller saves its elapsed time at phase boundaries, at handled interruptions and every minute during the main run. A hard kill can lose the last interval. Use scheduler records for allocation accounting. Timing estimates use the median time per update over complete 8k intervals within each phase, depth, encoding and format. The training estimate remains unavailable until every pending configuration has measurements. It excludes preflight, independent scoring and scheduling overhead.

Training uses `rq2-main`. Each job has a directory under `rq2-main/runs`.

| Job file | Contents |
|---|---|
| `job.json` and `worker.json` | Assigned job, input signature and worker settings |
| `train.jsonl` | Interval statistics, batch-order digests, cumulative token counts, elapsed seconds and peak allocated GPU memory |
| `gates/*.json` | P binding checks on development and training views |
| `stage1.pt` | P endpoint weights and per-format records, copied into each assigned child |
| `frames/*.json` | A or B development scores by joint step |
| `snapshots/*.pt` | Standalone decoder weights for independent evaluation |
| `resume.json` and `resume-{0,1}.pt` | Commit pointer and alternating recovery slots |
| `done.json` | Completion statistics and artifact checksums |

Keep each checkpoint with its sibling `.sha256.json`. Every 1,000 updates and at the end of the stage, the [checkpoint writer](../src/ci_rasp/rq2/persistence.py) commits model and optimizer state, the order head where applicable, stage and step, diagnostics and counters. On interruption, let the previous allocation end, retain the entire private work directory and repeat the original authorized command in the same release and environment. A changed identity or checksum stops recovery. The disk check credits saved weights but still requires at least 16 GiB free.

The next batch and learning rate follow from the committed cursor. Uncommitted steps may reappear in the append-only log. Use per-step JSON files for analysis. In the training log, `stage_examples`, `stage_tokens` and `stage_padding` accumulate within each stage. Token counts repeat the full tree for each question, even when the forward pass shares its prefix.

The [training summaries](../src/ci_rasp/rq2/diagnostics.py) in `rq2-main` include resource use in `jobs.csv`, parent diagnostics in `warm.csv` and `gates.csv`, development measurements in `curves.csv`, late-window changes in `stability.csv` and matched controls in `controls.json`. For each format and the A mean, `stability.csv` includes the two late windows, their difference and a least-squares slope of fresh J per 1k updates over 96k–128k. Read flat curves alongside their absolute levels. The `cross_fresh` rows in `curves.csv` give the four-layer RoPE training-by-evaluation tables. For each selected pair of formats, `cross_fresh.csv` reports the four corresponding scores, the average training-format difference, the average evaluation-format difference and their interaction.

In `controls.json`, `training_only` contains two in-sample checks from the last update. For matched views, compare the existing 1,000-view training probe with all 2,000 development views on J8, accuracy and binding. For the directional supplement, report correct answers in both orientations and the two individual rates, separately for root and non-root pairs. These are examples used during training. They do not estimate generalization to new root queries.

The independent evaluator uses `rq2-score` after the [training audit](../src/ci_rasp/seal.py). Its `summary` directory contains `README.md`, `primary.json`, `secondary.json` and `curves.csv`. Follow the [lab handoff](../CODEX_HANDOFF.md) to return the aggregate ZIP and SHA-256 sidecar. Keep the banks, full logs and weights on the lab host.
