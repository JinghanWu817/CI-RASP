# Predictions and inference

This document fixes RQ2 for the `rq2-v1.0.0` release. The RQ3 section remains a proposal. Study settings are in [study.json](../configs/study.json). Read the [register](../src/ci_rasp/directions.csv) as hypotheses. A dash means the rule abstains. The rows carry no measured scores.

## RQ1 · Structural cues

Let $T$ contain only atomic inclusions $u \sqsubseteq v$, with child $u$ and parent $v$. For distinct names $s,t$, $T \models s \sqsubseteq t$ exactly when $t$ is a strict ancestor of $s$. The primary setting uses ordered single-inheritance trees. The KB comes first and is independent of the query. A direction is a comparison at fixed underlying KB and query.

The structural question is whether $s$ falls in the subtree opened by $t$. Three executable procedures in [rq1.py](../src/ci_rasp/rq1.py) use different evidence.

1. With unique opening names and named closes, $s$ is contained exactly when the first occurrence of $t$ precedes the first $s$ and the last $t$ follows it. Disjoint intervals cannot pass. If $s$ contains $t$, the first comparison fails.
2. Given preorder depths, find both nodes. Require $t$ before $s$ and every depth after $t$ through $s$ strictly greater than the depth of $t$. The first node at depth at most that of $t$ ends its subtree.
3. For anonymous balanced nesting, push each opening name and pop each closing event. At the opening of $s$ the stack contains precisely its strict ancestors. The reference implementation uses a stack to verify truth.

### Resource model and scope

The design compares strict-past First/Last retrieval on a finite name alphabet with exact prefix counting. The former allows a wide parallel expansion over candidate names. The latter permits exact counts and multiple channels. The table records the project's resource hypotheses for these interfaces at maximum height 8. The executable procedures check the decisions. They do not certify lower bounds. A bound in a different readout model must be stated separately.

| Format | Cue | Lexical slots with query | First/Last rounds | Exact-count rounds |
|---|---|---:|---:|---:|
| N | Named XML, flush | 403 | 1 | 2 |
| NH | Named XML, indented | 403 | 1 | 2 |
| H | Generic XML, indented | 403 | 2 | 2 |
| JI | Indented JSON | 840 + I | 2 | 2 |
| MD | Markdown list | 163 | 2 | 2 |
| A | Generic XML, flush | 403 | 7 | 2 |
| JC | Compact JSON | 443 − I | 7 | 2 |
| JF | Flush JSON with line breaks | 682 | 7 | 2 |

$I$ counts internal nodes. XML includes a line-start slot even at zero indent. [formats.py](../src/ci_rasp/formats.py) gives the literal grammar. The model sees the lexical stream, with three causal suffix slots. The same tree has the same name order across formats. Counts in this table use the RQ2 lexer. RQ3 measures the model tokenizer on the serialized prompt.

For a bounded nesting depth the structural predicates admit finite unrolling over levels. With 40 nodes and a finite unique name pool the tested language is itself finite, so star-freeness alone provides no depth separation. Unbounded-length variants need their own alphabet and validity conditions. The multi-parent extensions do not inherit the tree bounds.

### From programs to predictions

The empirical hypothesis concerns which operations a finite-width model learns. Named closes expose both ends of a scope. Explicit hierarchy can spare a model the work of matching anonymous closes. Markdown's depth cue must be linked to a name across a list marker, and no close is present. Its relation to anonymous nesting is allowed to depend on positional encoding. These considerations motivate the following partial orders. Program rounds do not specify the number of softmax blocks or thinking tokens.

| Preferred formats over alternatives | Pairs | R01 NoPE | R02 RoPE, R03 and RQ3 |
|---|---:|---|---|
| N and NH over the other six | 12 | predict | predict |
| H and JI over A, JC and JF | 6 | predict | predict |
| H and JI over MD | 2 | predict | predict |
| A, JC and JF over MD | 3 | predict | abstain |
| Within each of {N, NH}, {H, JI}, {A, JC, JF} | 5 | abstain | abstain |

Compare all 28 format pairs with four simple rules. These prefer indentation, named closes then indentation, shorter input or smaller endpoint distance. For each pair, give a rule the score of its chosen side or their mean on abstention. Average over all 28 before subtracting utilities. The lexical rankings are specified in the register. In RQ3 also compare actual input token count and tokenizer-specific endpoint distance on each tree. Q15, Q19 and Q23–Q25 distinguish the structural rules from the named-first heuristic. The earlier 21-direction rule and that heuristic make identical choices here.

## RQ2 · Learning and fixed-weight transfer

**Frozen scope.** The [lab run](../CODEX_HANDOFF.md) includes preflight, W, V, conditional A and B, and independent scoring. Only a successful development decision releases formal training. The optional order-loss ablation O and all RQ3 inference are excluded. The [fingerprint](../scripts/rq2.sha256) binds this protocol, [training recipe](TRAINING.md), [data definitions](DATA.md), configuration, code, direction register, tests and launch scripts.

Use W seeds 100–103, V seeds 200–201 and fresh paired block seeds 0–19 for A and B. Development, independent test and bootstrap seeds are 1000, 2000 and 3000 respectively. Only the global binding weight decay and checked training data carry forward. Every formal model starts from its assigned initialization.

[Data construction](DATA.md) and [the training recipe](TRAINING.md) are separate from the decision rules below. The matrix has eight mixed cells from depths 2, 3, 4 and 6 with RoPE or NoPE. Eight single-format cells use four-layer RoPE. W and V cover all sixteen. A and B use matched independent blocks, with isolated streams for initialization, order supervision and question assignment.

| Phase | Replication | Planned jobs | Purpose |
|---|---|---:|---|
| W | 4 blocks × 16 cells × 2 settings | 128 | Select one warm-up weight decay from 0.1 and 0.3 |
| V | 2 fresh blocks × 16 cells | 32 | Check binding retention, learning curves and direction drift |
| A | 20 blocks × 8 mixed cells | 160 | R01 and R02 at 128k joint updates |
| B | 20 blocks × 8 separate cells | 160 | R03 over 68 snapshots through 128k |

**W.** Each active format must simultaneously reach 95% joint endpoint accuracy twice in succession, checked every 1k on 16,000 questions per format. The cap is 24k. A candidate must pass 60 of 64 jobs and at least three of four in each cell. Rank eligible candidates by pass count, worst final binding, fewest total updates and smaller weight decay, in that order. If none qualifies, stop. CI scores do not enter this choice.

**V.** Run all 32 models with the W selection. In the [gate audit](../src/ci_rasp/gates.py), reconstruct the criteria from the recorded job assignments, checksums and original development measurements. Require every row of the following table.

| Check | Per-model condition | Required count |
|---|---|---|
| Binding | Two consecutive qualifying full-panel checks during warm-up, using the W threshold | At least 30/32 with at least one pass in each of the 16 cells |
| Retention | At 112k, 120k and 128k, binding is at least 95% in every active format on all 2,000 matched dev views | At least 30/32 with at least one pass in each of the 16 cells |
| Stability | Absolute difference between late and early mean fresh-panel J is at most 0.02 | At least 28/32 |

Count binding and retention separately. For stability, use the same 320 fresh trees and first average the all-four-correct indicator across trees and active formats at each frame. Average these frame means within (96k, 112k] and (112k, 128k] using 4k spacing for mixed runs and 2k for single-format runs. Count each model once. Both upward and downward drift matter. This is a fixed-budget stability screen. A flat low score can pass, so report absolute performance and floor effects with every conclusion.

**Decision.** If neither W candidate qualifies, skip V. If any V criterion fails, stop before A. Both outcomes preserve the evidence for human review. The binding and retention flag in `V-review.json` is only an intermediate check. The full decision in `decision.json` also requires stability. Neither prediction hits, the direction or size of a format effect, nor an accuracy target for CI determines promotion. Missing data, incorrect coverage, failed checksums and numerical errors are technical stops.

**A, B and V.** On a completed warm-up that falls short, keep the 24k weights, mark `BELOW_GATE_24K` and run the full joint schedule. Keep all assignments. Resume an interrupted process with the same identity or report an incomplete comparison. No replacement seeds, selective extra updates or best-checkpoint substitution. The development gates are applied once to the block of development results. They never filter individual formal models.

### Independent scoring

The [pre-scoring audit](../src/ci_rasp/seal.py) verifies the development-to-training receipt chain, 320 formal assignments, the excluded tree shapes, 320 warm-up checkpoints and all 12,320 decoder files with their checksum records (160 × 9 plus 160 × 68). Only then generate the independent bank. Reserve it for the prescribed scoring pass, including deterministic recovery of interrupted evaluations.

The test has 128 trees per height from 4 through 8. Each tree contributes a binary $J$ equal to one if all four questions are correct. Compute the same statistic after two partition-preserving renamings at the final snapshot, reported separately. Matched eight-query controls on development blocks have separate denominators.

- **R01 and R02.** Average final tree indicators over the four depths within each block and position condition. Compare the 23 or 20 directed pairs on block means. Report ties, mean and minimum oriented difference. Numerical ties within $10^{-9}$ count as non-wins.
- **R03.** Integrate each separate learner's tree indicators by trapezoids over cumulative equal-size batches and divide by total exposure. Compare the 20 directions. The primary area spans 128k joint updates. Report the first 32k and 64k areas, 64k J and final J descriptively. B2 is time to the second consecutive frame reaching 50%, in examples. Non-events at 8,192,000 joint-training examples carry a censoring flag. Also show 35% descriptively.
- **Overall criterion.** Per block, test both a positive mean directed margin and a strict hit fraction above one half. Use one-sided exact sign tests with zeros counted as non-wins. Family A takes the maximum of the four component p-values across R01 and R02. Family B takes the maximum of the two R03 p-values. Each uses 0.025. With 20 blocks each component needs 15 wins. The sign tests condition on the common panel.
- **Simultaneous inference.** Resample whole seed blocks and whole trees within each height independently with replacement 20,000 times. Use the same draws across settings. Report percentile 95% intervals. For each family subtract the 97.5th percentile of the largest centered bootstrap error from every observed directed margin. The family has 43 or 20 margins. A claim about every pair requires every lower bound to exceed zero. Degenerate contrasts cannot support that claim. Baseline utility gains have their own secondary simultaneous bounds.

### Secondary diagnostics

`secondary.json` keeps the 21-pair P1, P2 per-question rescue minus newly induced errors over 15 rewrites, P3 high (7–8) versus low (4–5) tree effects, P4 H−A and (H−A)−(NH−N), and P6 JI versus JC and JF. For P5 define $G$ as mean J of N/NH/H/JI/MD minus mean J of A/JC/JF. Compare RoPE minus NoPE at matched depth. Report common failures, disagreement fraction $q$ and signed advantage among disagreements $r$. When $q=0$, $r$ is undefined. A floor on both sides limits mechanism claims.

P9 compares the H/JI/MD versus A/JC/JF gap at depth 2 versus depth 3. M01 compares MD minus each of H/JI/A/JC/JF across positional settings. Depth also changes parameter count. `curves.csv` keeps per-format scores, endpoint-conditioned diagnostics, final renamings and final model results. These diagnostics cannot rescue a failed primary test.

## RQ3 · Accuracy and inference cost

Use the common 20 directions. The [evaluation guide](LLM.md) separates the primary panel, paired counterfactuals, and public transfers. A1 checks J and gains over the four alternative rules. T1 checks a reduction in observed reasoning tokens in a fixed thinking mode. Missing reasoning counts remain missing. For A to H report J change, lost trees and total token ratio. The descriptive quality screen uses H at least 95% and H minus A strictly above −2 percentage points. Thinking tokens are part of output tokens and are counted once. Total tokens, wall time and money are different quantities. Claims about spend require separate measured prices or device-time calibration.
