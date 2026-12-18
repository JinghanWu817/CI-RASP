# RQ2 training and artifact guide

This guide describes the [RQ2a/b/c configuration](../configs/study.json) frozen in `rq2-v2.0.0`.
The [lab handoff](../CODEX_HANDOFF.md) covers preflight and development only.
The shared controller records W/V in `$WORK/rq2-dev` so later authorized runs
can verify the same development receipt without retraining.
The controller calls the worker under a per-job lock. The worker has no CLI
or test bank lookup. Each GPU processes independent models in sequence.

## What a model sees

Each ordered 40-node tree is rendered before a question is attached. The
[lexer](../src/ci_rasp/formats.py) encodes each slot as a literal and optional
name. Each query appends three slots for source, target and READ. The model sums
the two embeddings at each slot. Context length is at most 1,024 per question.

The causal decoder uses 2, 3, 4 or 6 pre-norm blocks, 256 hidden units, eight
heads, a 1,024-unit GELU feed-forward layer and no dropout. RoPE rotates Q and K.
NoPE uses an identity rotation. The answer is a linear classifier on the final
normalized READ state. The two answer logits alone determine predictions, with
ties assigned to class 0.

For efficiency, all questions about one rendered tree can share its prefix.
The attention mask excludes padding and every other question. Every question
receives the same positions it would have in isolation. The model can read both
opening and closing tags. Candidate indices only select scores for measurement
and supervision. They never modify attention weights, keys, values or the mask.
The exported [Decoder](../src/ci_rasp/rq2/network.py) needs only tokens and lengths.

## Objectives and gates

| Phase | Loss per question | Steps | Learning rate |
|---|---|---|---|
| Name binding | Mean of source and target CE | Up to 24,000 | 500-step warmup to 0.0003, hold through 12,000, cosine to 0.00003 |
| Mixed joint | CI + binding + order | 128,000 | 500-step warmup to 0.00015, cosine to 0.00003 |
| Single-format joint | CI + binding + order | 128,000 | Same as mixed joint |

* Binding scores are the scaled QK products from READ in block 2, heads 0 and 1,
  restricted to the 40 first mentions of names. Both endpoints must match for
  a successful question. This training signal favors access to opening names.
  Named closing tags in N and NH remain visible to the decoder. Passing the
  binding check alone gives no evidence that the model has learned to locate
  closing tags, compare their order or infer ancestry.
* The binding objective reads 128 of the 768 rows in the second block's packed
  QKV weight. After each warm-up AdamW update the worker restores the other
  640 rows and any literal or name embedding rows unused by the entire training
  input for this job. This prevents weight decay on these rows. A token missing
  only from the current batch remains eligible for normal updates. The guard ends
  at joint training and leaves the decoder export layout unchanged.
* Binding uses the same 24k learning-rate schedule for every run. A fixed stop
  at τ takes its first τ steps. The cosine still ends at 24k. Mixed learners
  switch at the first two consecutive 1k checks with every format at 95% or
  higher on $D_W$, or at 24k with `BELOW_GATE_24K`. Single-format B learners
  always switch at τ. Optional C learners inherit a mixed binding-only parent
  at τ and start directly at joint step zero. Keep all formal assignments,
  including below-threshold or unstable B and C runs. The [protocol](PROTOCOL.md)
  describes the W trace extensions, V checks and fixed-stop audit.
* Joint training resets the optimizer. CI is two-class cross-entropy. The
  auxiliary order classifier reads the last block's pre-final-normalization
  residual through its own LayerNorm and predicts whether the source occurs
  before, inside or after the target subtree. This head is absent at inference.
* Training uses FP32, TF32 disabled, AdamW with betas (0.9, 0.95), epsilon
  1e-8 and global gradient clipping at 1. Weight decay applies to matrices only.
  W compares 0.1 and 0.3 for binding. Joint training always uses 0.1.

## Pairing and diagnostics

A logical batch consists of eight slots of eight questions. Mixed models assign
one format to each slot. Single-format models render all eight slots in one
format with identical underlying question streams. An 8,000-view warm-up epoch
contains all questions once per slot, with 64 distinct view indices per step.
Joint epochs draw one view per slot and preserve the complete 2/4/2 question
block. Odd epochs use the original questions, even epochs use their alternate
versions on the same named trees. The block seed initializes the decoder.
NumPy SeedSequence gives the order head and each warm-up or joint epoch
separate seeds. PCG64 reconstructs each permutation directly from its epoch.
Microbatches weight gradients by their share of 64 before a single clip and step.

Each model sees 8,192,000 question presentations in 128k joint updates.
A mixed run allocates 1,024,000 to each format. A single-format run uses
all 8,192,000 for one format. B gets 64τ additional warm-up examples of
its own format. C inherits 64τ examples across formats, including 8τ of
its own. Count the common parent once per seed when computing GPU cost.
The 64k checkpoint sits halfway through the same cosine schedule, with no
restart or change of optimizer.

For every joint arm the first frame is before the first update. Later frames
use a 2,000-step interval. Single-format runs include steps 250, 500 and 1,000.
The dev4 panel is complete at each frame. Fresh is complete every 4,000 updates
for mixed models and every frame for single-format models. Matched metrics use
the first 160 views between full evaluations every 8,000 updates and at the end.
Use the full $D_V$ slice for V retention and the full matched panel at the
formal endpoint. W selects on $D_W$ alone. The two panels each contain
1,000 views with intact counterfactual groups. A fixed training probe of
the same size measures the train–development gap without changing sampling.
The final and common RMS measure the pre-normalization READ residual and
its mean vector. For V, B and C, inspect the $D_V$ binding checks at joint
steps 0, 2k, 4k, 8k, 16k, 112k, 120k and 128k to track forgetting and recovery.

## Recovery and analysis

| Job-relative file | Meaning |
|---|---|
| `worker.json` | Identity binding job, input signature and settings |
| `train.jsonl` | Interval means, batch-order hashes, elapsed time and allocated GPU memory peak |
| `gates/*.json` | Binding checks on the assigned panels, every 1,000 warm-up updates |
| `stage1.pt` | Warm-up outcome, identity and decoder weights |
| `frames/*.json` | Development scores, indexed by joint update |
| `snapshots/*.pt` | Inference decoder at step zero, then every 16k mixed steps or each single-format frame |
| `resume.json`, `resume-{0,1}.pt` | Commit pointer and alternating recovery slots |

Keep each checkpoint with its sibling `.sha256.json` file. Rerun the same
approved controller command with the same work directory after interruption.
Every 1,000 updates and at stage boundaries the worker commits the model,
optimizer, auxiliary head, cursor, gate history and identity. The next batch and
learning rate follow from the cursor. A failed identity or integrity check stops
recovery. Logs are append-only and can repeat uncommitted steps after recovery.
Use the final per-step JSON files for analysis. Recovery does not imply numerical
identity between different GPU architectures or PyTorch implementations.

The [offline evaluator](../src/ci_rasp/rq2/inference.py) returns per-format
question accuracy, joint all-correct rate J, endpoint success, tree indicators
and predictions in input order. The caller supplies the authorized panel.
Unit checks in [test_training.py](../tests/test_training.py) use a hand-built
CPU fixture to compare packed and independent inference and check gradients,
warm-up updates, optimizer recovery and the transition to joint training.
The GPU preflight checks that fused AdamW preserves unused block 2 QKV rows.

For accounting, `stage_examples`, `stage_tokens` and `stage_padding` in the
training log are cumulative within a stage. Tokens count lexical inputs with
the full KB repeated for each question. Padding uses the same logical examples
at the batch width. Use these counts for exposure and the job logs for elapsed time and peak memory.
R03 uses the normalized area over 128k joint updates. At a total budget of
128k, integrate only to joint step 128k − τ and interpolate the last value
linearly when needed. B2 records presentations to the second consecutive
threshold hit with and without the prefix, including a censor flag in both
cases. See [costs.py](../src/ci_rasp/rq2/costs.py) for the paired C analysis.

V uses the absolute drift of mean fresh J across the final two 16k windows
for the [stability gate](PROTOCOL.md). Earlier areas at 32k and
64k are descriptive. None of these scores selects a checkpoint or changes a
formal learner's training budget.
