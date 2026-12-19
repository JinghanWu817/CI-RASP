# Predictions and inference

**Frozen protocol · `rq2-frozen`.** One authorized allocation covers both RQ2 arms and independent scoring after verification of all training artifacts. RQ3 is a separate proposal. Study settings are in [study.json](../configs/study.json). Read the [register](../src/ci_rasp/directions.csv) as hypotheses. A dash means the rule abstains. The rows carry no measured scores.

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

## RQ2 · Representation at inference and during learning

**RQ2a asks whether rewriting a tree changes accuracy at fixed weights.** A mixed model answers the same questions in each of the eight formats. The tree, preorder, names, queries and decoder weights stay fixed. R01 covers NoPE and R02 covers RoPE.

**RQ2b asks how quickly a model learns ancestry when joint training uses a single format.** For each seed, eight four-layer RoPE models start from the same name-binding checkpoint. Each learns and is scored in its assigned format. R03-shared measures the area under these learning curves. Every model has already encountered all eight formats during binding, so this comparison measures learning after common exposure. The shared weights may encode structural information as well as name locations.

### Paired design and budgets

For each of the ten seeds 0–9, pretrain a mixed binding parent at each combination of decoder depth (2, 3, 4 or 6) and positional encoding (RoPE or NoPE). All 80 parents supply one mixed model each. The ten four-layer RoPE parents also supply eight single-format models each. This design keeps the depth and position comparisons in A and pairs the learning curves in B at the depth used for R03-shared. The [assignment](../src/ci_rasp/matrix.py) ties each model to its parent by seed, depth, positional encoding and checkpoint digest.

| Phase | Jobs per seed | Jobs | Updates per job | Total updates |
|---|---:|---:|---:|---:|
| P · binding in all formats, both encodings | 4 × 2 | 80 | 24,000 | 1,920,000 |
| A · mixed joint training, both encodings | 4 × 2 | 80 | 128,000 | 10,240,000 |
| B · one format per model, four-layer RoPE | 1 × 8 | 80 | 128,000 | 10,240,000 |

Counting each parent once gives **22,400,000 optimizer updates**. The [training guide](TRAINING.md) specifies losses, learning rates, initialization and recovery. All paths have the same number of question presentations. Within joint training, B sees eight times as many presentations of its assigned format as A does. An A–B difference alone cannot isolate transfer between formats.

The [data design](DATA.md) uses 8,000 matched training views and an aligned alternate question bank. Joint training alternates the two banks by epoch. The order head and per-epoch permutations use separate random streams. The underlying questions, order and auxiliary head initialization are paired across sibling models. Data generation, binding-panel assignment, selection of the training probe, independent evaluation and the bootstrap use seeds 1000, 1001, 1002, 2000 and 3000 respectively.

### Binding and stability diagnostics

P runs for exactly 24,000 updates with matrix weight decay 0.3. Every 1,000 steps, score both endpoints on a fixed 1,000-view development panel (`dv`) and a matched training probe of the same size. Each panel contains 50 Cross pairs and 25 Boundary quartets per height, with all groups intact. A question counts as a binding success only if both first mentions are located. Record hits out of 8,000 questions per format, the endpoint rates, loss and training–development gap.

For each format, let $b_t$ be the double-hit rate at the $t$-th check and $p_t=\min(b_{t-1},b_t)$ for $t\ge2$. Record the first check with $p_t\ge0.95$ and the decline $\max_{2\le t\le24}p_t-p_{24}$. At 24k apply the [fixed diagnostic](../src/ci_rasp/rq2/windows.py) in order.

| Label | Condition |
|---|---|
| `BELOW_GATE_FIXED` | The final rate is below 95%. |
| `UNSTABLE_FIXED` | The final rate reaches 95%, but any of the last three checks is below 95% or the decline exceeds its tolerance. |
| `PASS_FIXED` | All three checks reach 95% and the decline stays within tolerance. |

The tolerance is 2 percentage points for $p_{24}<0.97$ and 3 points otherwise. A parent is stable if all eight formats pass. Flag a parent whose minimum final rate falls below 90% and identify all affected branches. Count each parent once.

**All assigned models continue through 128k joint updates.** Binding and curve diagnostics never trigger reselection, extra updates, seed replacement or early stopping. Report the full matrix first. Summaries restricted to parents stable in all eight formats are descriptive. Weak binding limits any attribution of a format effect to ancestry computation.

- Check binding on `dv` at joint steps 0, 2k, 4k, 8k, 16k, 112k, 120k and 128k. Retention requires at least 95% at each of the last three checks for the format in question.
- On `fresh`, compare mean all-correct rates in (96k, 112k] and (112k, 128k]. For A, inspect each format and the mean of the eight formats at 4k intervals. For B, use its own format every 2k. A change of at most 2 percentage points in absolute value is stable. Report both levels, since a low plateau can also be stable.
- At steps 0, 8k, 32k, 64k and 128k, evaluate every B model on all eight rewrites of `fresh`. Each seed at depth four yields an 8 × 8 table of training format by evaluation format. Reading across a row holds weights fixed. Reading down a column holds evaluation format fixed. Inspect H/A, N/H, JI/JF and H/MD. At step zero, verify the prediction sequence for each rewrite against the paired RoPE A model. These tables are development diagnostics.

### Independent evaluation

After all 240 jobs finish, the [training audit](../src/ci_rasp/seal.py) verifies assignments, parent digests, data exclusions, completion records, diagnostic frames, step-zero prediction hashes, checkpoint files and checksum sidecars. Any missing, inconsistent or nonfinite result requires a technical stop. Only after the audit can the controller generate the independent panel.

The panel contains 640 new trees, 128 per height from 4 through 8. Each tree has one source, two true ancestors and two depth-matched distractors. The tree indicator $J$ equals 1 when all four answers are correct and 0 otherwise. Report its mean. The targets precede the source, so success on this panel alone cannot establish correct handling of the left boundary.

| Arm | Joint steps scored | Decoder snapshots | Formats per snapshot |
|---|---|---:|---:|
| A | 0 and every 16k through 128k | 80 × 9 = 720 | 8 |
| B | 0, 250, 500, 1k and every 2k through 128k | 80 × 68 = 5,440 | 1 |

At the final step, also evaluate two name permutations that preserve the held-out pair partition. Report them separately. The 6,160 snapshots and additional renamings yield 12,640 format-specific panel evaluations, or 32,358,400 question presentations. Repeated observations of one tree remain paired.

### Primary estimands and inference

| Claim | Measure within each seed | Directed pairs |
|---|---|---:|
| R01 | A, NoPE, final $J$ averaged equally across four depths | 23 |
| R02 | A, RoPE, final $J$ averaged equally across four depths | 20 |
| R03-shared | B, four-layer RoPE, normalized area under $J$ over 128k joint steps | 20 |

For R03-shared, integrate each tree's 68 observations by the trapezoidal rule using the actual spacing between updates. Divide by 128,000. B covers four-layer RoPE only. Learning-speed comparisons therefore apply to this configuration.

For each claim, average over trees within a seed. For each directed pair in the register, subtract the alternative's score from the preferred format's score. Record the hit count, mean signed margin and smallest margin. Values within $10^{-9}$ of zero count as ties and contribute no wins.

**The independent replication unit is a seed block.** For each claim run two one-sided exact sign tests. The first asks whether the probability over seeds of a positive within-seed mean directed margin exceeds one half. The second asks whether the probability of a strict majority of direction hits exceeds one half. Both target direction consistency across seeds. Report the magnitude of the mean effect separately. Use all ten seeds and count ties as non-wins. Family A takes the maximum of the four component p-values for R01 and R02. Family B takes the maximum of the two for R03-shared. Each family uses $\alpha=0.025$. Each component needs **at least 9 of 10 seeds** in the predicted direction. Under the null, ten wins give $p=1/1024$, nine give $p=11/1024$ and eight give $p=56/1024$. This criterion applies to each signed contrast across seeds, independently of the binding diagnostics. These tests condition on the common tree panel.

Use 20,000 paired bootstrap replicates. Independently resample entire seed blocks and entire trees within each height, with replacement. Reuse each draw across depths, encodings and formats. Report percentile 95% intervals. For simultaneous one-sided lower bounds, take the 97.5th percentile of the largest centered bootstrap error across the 43 margins in A or the 20 in B. Subtract this critical value from each observed margin in that family. A claim that every directed pair holds requires all lower bounds to be positive. A degenerate contrast cannot support that claim. Compute simultaneous bounds for the baseline gains separately. Treat bootstrap intervals and bounds as approximate with ten independent seed blocks.

### Secondary analyses

- **Learning time.** Report B's initial and final $J$, the 32k and 64k scores and the normalized areas through those steps. B2 uses the second consecutive frame with $J\ge0.50$ as the attainment time. Repeat at 0.35. Right-censor non-events at 128k and report the censor count. At joint step $t$, the counts are $64t$ questions since branching and $64(24{,}000+t)$ including the parent. The 128k total-budget comparison uses the observed 104k joint frame and the normalized area through that frame.
- **Depth contrasts in A.** Compare H−A at depths 2 and 3 within each encoding. P9 compares the mean of H, JI and MD against the mean of A, JC and JF at those depths. For $D_l=J_l(N)-J_l(H)$, inspect the RoPE change $D_6-D_4$ and its difference from the NoPE change. Only $D_4>0$ and $D_6<0$ indicate a reversal from N to H. Report paired intervals for these contrasts. More layers also increase the parameter count.
- **Representation diagnostics.** Retain P1's earlier 21 directions, P2's rescued and newly incorrect answers for the 15 rewrites, P3's high (7–8) versus low (4–5) trees, P4's H−A and (H−A)−(NH−N), and P6's JI versus JC and JF. For P5 compare RoPE and NoPE at matched depth using mean $J$ of N, NH, H, JI and MD minus that of A, JC and JF. Report common failures and disagreement rates. The net advantage conditional on disagreement is undefined when the models always agree. M01 compares MD's relative position under the two encodings. Report gains over the four baseline rules separately.
- **Matched controls.** On eight-query development views, distinguish all-eight-correct rates, Cross and Boundary group accuracy, and paired outcomes when only source or target changes. These diagnostics have different denominators from the four-query independent panel.

## RQ3 · Accuracy and inference cost

Use the common 20 directions. The [evaluation guide](LLM.md) separates the primary panel, paired counterfactuals, and public transfers. A1 checks J and gains over the four alternative rules. T1 checks a reduction in observed reasoning tokens in a fixed thinking mode. Missing reasoning counts remain missing. For A to H report J change, lost trees and total token ratio. The descriptive quality screen uses H at least 95% and H minus A strictly above −2 percentage points. Thinking tokens are part of output tokens and are counted once. Total tokens, wall time and money are different quantities. Claims about spend require separate measured prices or device-time calibration.
