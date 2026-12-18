# RQ3 · Transfer to local language models

Run `./lab rq3 plan` for a read-only inventory. The frozen RQ2 run keeps RQ3 data generation and inference closed. Run `python -m unittest discover -s tests -p 'test_rq3*.py'` to test toy cases, including resuming interrupted inference with an in-memory mock. This requires no weights, accelerator, study data or network.

## Design

The [matrix](../configs/rq3_matrix.json) has 11 model settings. Each gets 250 independent trees and 50 paired counterfactual blocks. Eight native formats × four questions × 300 blocks gives 9,600 separate requests. Keep the primary and counterfactual estimates separate. Six settings also have up to 4,070 public prompts each. The total cap is 130,020 calls before calibration or retries. These are planned jobs. Card counts are provisional until measured on the host.

- The [English prompt](../configs/rq3_prompt.json) is held fixed. Only the serialized body, source ID and destination ID vary. All four questions about one tree reuse its exact body in separate conversations.
- Every paired block includes an anchor, a source change, a same-depth target change and a different tree with the same query. Each change flips the correct answer. Score both answers correct for each intervention.
- Use the same decoding settings, context limit and concurrency across formats. Reserve 4,096 tokens for completion. Verify the final answer channel and reasoning-token accounting on independent calibration examples before locking settings.
- Compare the two Gemma 4 26B modes as the primary local contrast. Separate each model and mode. No paid API or automated model downloading is included.

## After separate approval

Use the external work directory, completed RQ2 scoring run and RQ3 approval record from [the later phases](LATER_PHASES.md). The following commands assume `RUN` is the run ID from that approval. Keep banks, keyed manifests, model settings and receipt databases private.

```sh
./lab llm-bank --source "$SCORING_RUN" --workdir "$WORK" --approval "$APPROVAL"
P="$WORK/$RUN"
./lab rq3 prepare --approval "$APPROVAL" --bank "$P/banks" --output "$P/tree.jsonl"
```

Preparation verifies the bank checksums and both splits, then shuffles whole blocks and questions within blocks deterministically. Keep the manifest together with its adjacent `.meta.json` checksum and run record. Each manifest row has a SHA-256 identifier over its full contents. Only the messages and generation settings go to the local model. The IDs, answer keys and structural diagnostics stay with the evaluator.

Copy [the setting template](../configs/rq3_setting.example.json) outside the checkout. Replace placeholders with immutable model and tokenizer revisions and the SHA-256 of the exact UTF-8 chat template. Use the matrix ID as the served model name. Set `extra_body` to the local server's validated options for this mode, including any required template arguments, reasoning effort or sampling seed. The mode name alone does not switch the model. Mark `template_verified` true only after checking that the server actually applied those options. Record server version, hardware allocation, cache policy and launch command separately. A local service's reported model ID alone cannot verify the weights.

Start a separately provisioned OpenAI-compatible chat server on loopback. Allocate non-overlapping GPU groups per service. Use one process per model setting and panel, one distinct database for each. Run the paired modes against the same manifest. The client connects only to `127.0.0.1` and requires the explicit local switch.

```sh
./lab rq3 run --approval "$APPROVAL" --manifest "$P/tree.jsonl" \
  --setting "$SETTING" --serve-local --port 8000 --concurrency 4 --output "$P/$TAG.db"
./lab rq3 score --approval "$APPROVAL" --manifest "$P/tree.jsonl" \
  --receipts "$P/$TAG.db" --tokenizer "$TOKENIZER_DIR" --output "$P/$TAG.json"
```

The client stops on infrastructure failures and records failed attempts. Rerun the identical command within the approved retry budget. Completed responses are reused, including malformed answers and truncations. The evaluator refuses partial coverage. It stores parsed answers and token counts without raw generations. Unknown reasoning-token usage stays missing. Elapsed service time and batch wall time are diagnostics. The A-to-H diagnostic reports lost trees, the quality screen and the input-plus-output token ratio. Reasoning tokens count once as part of the output. Use host telemetry for GPU-seconds and exclude any unverified dollar estimates.

## Reading results

For trees, `all_correct` is the mean of the per-tree four-question exact-match indicators J. Only a normal stop and a final Yes or No after trimming whitespace count as a valid binary answer. Refusals, truncations and invalid responses count as errors and consume budget. Thinking-token comparisons include all responses and reverse the sign so a positive margin means fewer tokens for the preferred format.

The common 20 directions determine the mean paired gap. Selection gains compare utility across all 28 pairs, splitting abstentions equally. Tree-level intervals use 20,000 height-stratified bootstrap draws and the 2.5th and 97.5th percentiles. For A1 inspect the lower bounds for J gap, indentation, named-first, actual input length and actual endpoint distance together. For T1 inspect the thinking gap. Flag degenerate intervals for review. The scorer produces estimates, not an automatic acceptance decision.

Actual input length comes from server usage. For the distance baseline supply a local fast tokenizer with the optional Transformers library installed. The code checks template hash and prompt length, then measures the distance between the first tokens of the two IDs in the body. Without this argument the distance contrast is absent and A1 is incomplete. Static lexical baseline results in `common` are separate from measured contrasts in `tree_paired`.

## Public extensions

Place approved source copies in a private directory using the exact file names and pinned digests in [the source register](../configs/rq3_sources.json). Check upstream terms before use. No source data is redistributed. Repeat the public command for each of `hibench`, `branching` and `schema`. Use the resulting manifest in the same run and score commands with a distinct tag and omit the native tokenizer check.

```sh
./lab rq3 public --approval "$APPROVAL" --directory "$SOURCES" \
  --panel hibench --output "$P/hibench.jsonl"
```

| Source | Comparison | Checks |
|---|---|---|
| [HiBench](https://github.com/jzzzzh/HiBench) | Edge list and hierarchy | Exact ancestor set as a JSON array of distinct integers, graph-level clustering |
| [Branching Transitivity](https://github.com/AniketVashishtha/Causal_Axioms/tree/fbddd14c1774473231c7d558cbb5065227473c16/eval_transitivity/branching_transitivity) | Individual and grouped causes, plus four XML forms on paired bodies | Check reachability and preserve causal direction, exclude direct, disconnected and endpoint-trivial cases |
| [Schema.org 26.0](https://github.com/schemaorg/schemaorg/tree/main/data/releases/26.0) | Up to 50 multi-parent modules × four XML forms | Two-by-two query blocks, non-direct positives, negatives checked in the full taxonomy, at least one positive requires a reference |

For DAGs a deterministic spanning forest uses one parent per node. Additional edges are written separately and checked by reconstructing the full edge set. These are transfer diagnostics outside the tree depth theorem. Benchmark adapters have synthetic fixture coverage. Validate the exact upstream files and counts before scheduling inference.
