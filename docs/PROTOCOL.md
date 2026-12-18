# Predictions and inference

**Frozen RQ2 protocol (rq2-v2.0.0).** The current allocation covers W, V and the two VP diagnostic traces. Formal training and scoring require a separate authorization after development review. The [historical protocol](https://github.com/JinghanWu817/CI-RASP/blob/rq2-v1.0.0/docs/PROTOCOL.md) remains available at `rq2-v1.0.0`. RQ3 is a separate proposal. Study settings are in [study.json](../configs/study.json). Read the [register](../src/ci_rasp/directions.csv) as hypotheses. A dash means the rule abstains. The rows carry no measured scores.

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

The [training recipe](TRAINING.md) introduces name binding to help models learn random identifiers. It supervises two heads in block 2 on first name mentions. A holds model weights fixed across formats at evaluation. B holds training examples fixed across separate learners. C holds the weights at the start of joint training fixed within each seed. These controls leave room for differences in endpoint accuracy, which we measure throughout.

| Phase | Design | Jobs | Purpose |
|---|---|---:|---|
| W | 4 seeds × 16 configurations × 2 binding weight decays | 128 | Choose one weight decay and one duration τ for B and C |
| V | 2 new seeds × 16 configurations | 32 | Verify the selection before formal training |
| VP | 2 mixed binding traces | 2 | Inspect readiness of the proposed C parents |
| A | 20 seeds × 4 depths × RoPE/NoPE | 160 | R01 and R02 at fixed weights after 128k joint updates |
| B | 20 seeds × 8 separate formats | 160 | R03 over 68 joint snapshots |
| P and C · optional | 6 mixed parents, each with 8 separate branches | 6 + 48 | Paired sensitivity to warm-up content |

Mixed configurations cover depths 2, 3, 4 and 6. B and C use four-layer RoPE. W uses seeds 100–103 and V uses 200–201. A and B pair seeds 0–19. C pairs with B seeds 0–5. Decoder initialization, order head and epoch permutations use separate reproducible streams. Development, independent test and bootstrap use seeds 1000, 2000 and 3000.

### Development panels

Split the 2,000 matched development views into $D_W$ and $D_V$ by [intact counterfactual groups](../src/ci_rasp/rq2/panels.py), stratified by height and family. At each height assign each panel 50 Cross pairs and 25 Boundary quartets. Each half has 1,000 views and 8,000 questions per format. Shuffle sorted group IDs with PCG64 seed 1001. Check that shapes and groups are disjoint. A separate training probe of the same size and composition uses seed 1002. These views remain in training. The probe measures the training gap and does not select the schedule.

### W · Select one global warm-up

Use only $D_W$ for selection. For binding weight decay 0.1 and 0.3, record joint endpoint accuracy every 1k steps. Mixed jobs qualify at the first two consecutive checks with every format at or above 95%, up to 24k. Extend the eight mixed four-layer RoPE traces to 24k for parent diagnostics while retaining their first pass. Run every single-format trace to 24k, including early successes.

Consider τ from 3k to 24k in steps of 1k. For a single-format trace let $b_t$ be the fraction with both endpoints correct at check $t$ and $p_t=\min(b_{t-1}, b_t)$. Require three consecutive checks at or above 95% ending at τ. Also require the drop $\max_{2\le u\le t}p_u-p_t$ to be at most 2 percentage points if $p_t<97\%$, or 3 points otherwise. The latter is automatic at that level. It allows a decline from 99.5% to 97.4% without excusing a failed 95% check. Use raw counts and report low checks and excessive drop separately.

For each candidate, mixed and single-format jobs must **each** qualify in at least 30 of 32 runs and at least 3 of 4 in every configuration. Mixed jobs can qualify at a different time from τ. Among eligible candidates [select](../src/ci_rasp/rq2/windows.py) the most single-format passes, then the earliest τ, then the most mixed passes, then the smaller decay. If no window qualifies, stop and return the traces. CI scores, format ranks and parent diagnostics never determine this choice.

### V · Validate once on new seeds

Lock the W choice before using $D_V$. Check the first two rows before the 32 joint runs. Require all four rows before sending the C decision for review.

| Check | Condition | Coverage |
|---|---|---|
| Mixed warm-up | At the dynamic first pass on $D_W$, every format also reaches 95% on $D_V$ in those same two checks | ≥15/16, at least 1/2 in each configuration |
| Single-format warm-up | Apply the W stability rule at τ on $D_V$. All 16 must also reach 92% at τ | ≥15/16 stable, at least 1/2 per format |
| Retention | Every active format reaches 95% on $D_V$ at joint steps 112k, 120k and 128k | ≥30/32, at least 1/2 in all 16 configurations |
| Stability | Absolute difference between the final two 16k windows of mean fresh J is at most 0.02 | ≥28/32 |

For stability, average the all-four-correct indicator over the 320 fresh trees and active formats at each frame. Then average frames in (96k, 112k] and (112k, 128k] with 4k spacing for mixed runs and 2k for separate runs. A low plateau can pass. Report absolute levels and floor effects. A failed check stops the workflow for review. The same V evidence cannot select another duration. Missing records, incorrect coverage, checksum failures and nonfinite values require a technical stop.

### C review and formal training

**The development run stops for review after W/V, before A or B.** At the selected decay and τ, report the weakest seed and minimum binding by format in the four W mixed-parent traces on $D_W$ and two VP traces on $D_V$. Highlight minima below 90%. The decision to include or omit C requires human review of these records even when all rates are high. Bind that decision to the W/V evidence before formal training and retain it on recovery.

- **A.** Start joint training at the mixed first pass on $D_W$ or at 24k with `BELOW_GATE_24K`. Compare the eight rewrites of each question at the same weights.
- **B.** Use exactly τ binding updates for every seed and format. Take the prefix of the original 24k learning-rate schedule. Reset the optimizer before 128k joint updates.
- **C.** For each of six seeds train a separate binding-only mixed parent P to τ. Verify identical decoder weights at the start of its eight branches. Pair order-head initialization, joint questions and 128k schedule with the matching B runs. Each target format contributes only 1/8 of the parent's examples. Sharing can transfer structure as well as binding.

Audit B and C at τ on $D_V$. Mark endpoint accuracy below 95% as `BELOW_GATE_FIXED`, accuracy at least 95% with a failed stability rule as `UNSTABLE_FIXED`, and all other cases as `PASS_FIXED`. Retain all assigned learners for the full joint schedule and analysis. Report first pass, actual switch, train–development gap, drop, status, final matched binding and exposure by format and seed. The secondary report lists the number of seed blocks where all eight learners passed at τ and their descriptive scores. Systematic binding differences limit interpretation to the complete training procedure.

### Independent scoring

The [pre-scoring audit](../src/ci_rasp/seal.py) checks the W/V and training receipts, chosen branches, warm-up sources, excluded tree shapes, assignments and snapshots before creating any independent test panel. A and B contribute 12,320 decoder snapshots (160 × 9 plus 160 × 68). With C, this rises to 15,584. Parents have no CI scores. Reserve the independent panel for planned comparisons and deterministic recovery.

The test has 128 trees per height from 4 through 8. Each tree contributes a binary $J$ equal to one if all four questions are correct. Compute the same statistic after two partition-preserving renamings at the final snapshot, reported separately. Matched eight-query controls on development blocks have separate denominators.

- **R01 and R02.** Average final tree indicators over the four depths within each block and position condition. Compare the 23 or 20 directed pairs on block means. Report ties, mean and minimum oriented difference. Numerical ties within $10^{-9}$ count as non-wins.
- **R03.** For B, integrate each tree's J by trapezoids over joint steps 0, 250, 500, 1k and every 2k through 128k. Divide by 128k and compare the 20 directions. The estimand is joint learning efficiency under an equal total training budget, including all binding outcomes. Report 32k and 64k areas, 64k J and final J descriptively.
- **Overall criterion.** Per block, test both a positive mean directed margin and a strict hit fraction above one half. Use one-sided exact sign tests with zeros counted as non-wins. Family A takes the maximum of the four component p-values across R01 and R02. Family B takes the maximum of the two R03 p-values. Each uses 0.025. With 20 blocks each component needs 15 wins. The sign tests condition on the common panel.
- **Simultaneous inference.** Resample whole seed blocks and whole trees within each height independently with replacement 20,000 times. Use the same draws across settings. Report percentile 95% intervals. For each family subtract the 97.5th percentile of the largest centered bootstrap error from every observed directed margin. The family has 43 or 20 margins. A claim about every pair requires every lower bound to exceed zero. Degenerate contrasts cannot support that claim. Baseline utility gains have their own secondary simultaneous bounds.

### Secondary diagnostics

**B costs.** Each learner sees $64\tau$ binding examples and 8,192,000 joint examples. B2 uses the second consecutive frame reaching 50% J, with 35% as a second threshold. Report $64t$ and $64(\tau+t)$ examples at joint step $t$. Non-events are right-censored at the respective caps. Adding a common prefix leaves rankings unchanged. A separate fixed-total-budget check reports J and normalized joint area through $128{,}000-\tau$ joint steps. Linearly interpolate the endpoint if needed. No CI curve is imputed during binding.

**Optional C.** In each of six paired seeds compute the mean signed AUC margin across the 20 RoPE directions separately for B and C. Report the six C minus B differences, format ranks and changed directions. The independent unit is the paired seed. C has no separate confirmatory test and cannot change R01–R03. See `secondary.json` under `B2` and `fixed_warmup` for the [cost and pairing reports](../src/ci_rasp/rq2/costs.py).

`secondary.json` keeps the 21-pair P1, P2 per-question rescue minus newly induced errors over 15 rewrites, P3 high (7–8) versus low (4–5) tree effects, P4 H−A and (H−A)−(NH−N), and P6 JI versus JC and JF. For P5 define $G$ as mean J of N/NH/H/JI/MD minus mean J of A/JC/JF. Compare RoPE minus NoPE at matched depth. Report common failures, disagreement fraction $q$ and signed advantage among disagreements $r$. When $q=0$, $r$ is undefined. A floor on both sides limits mechanism claims.

P9 compares the H/JI/MD versus A/JC/JF gap at depth 2 versus depth 3. M01 compares MD minus each of H/JI/A/JC/JF across positional settings. Depth also changes parameter count. `curves.csv` keeps per-format scores, endpoint-conditioned diagnostics, final renamings and final model results. These diagnostics cannot rescue a failed primary test.

## RQ3 · Accuracy and inference cost

Use the common 20 directions. The [evaluation guide](LLM.md) separates the primary panel, paired counterfactuals, and public transfers. A1 checks J and gains over the four alternative rules. T1 checks a reduction in observed reasoning tokens in a fixed thinking mode. Missing reasoning counts remain missing. For A to H report J change, lost trees and total token ratio. The descriptive quality screen uses H at least 95% and H minus A strictly above −2 percentage points. Thinking tokens are part of output tokens and are counted once. Total tokens, wall time and money are different quantities. Claims about spend require separate measured prices or device-time calibration.
