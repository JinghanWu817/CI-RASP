# Later phases

Round one ends with the [development bundle](../CODEX_HANDOFF.md). The following commands apply to a future frozen release after human review. Check the [study settings](../configs/study.json), budget, release fingerprint and approval JSON for the requested phase.

| Approval fields | Values |
|---|---|
| `approved`, `stage` | `true` and one of `confirmation`, `score`, `rq3` |
| `release`, `run_id` | Fingerprint from `./lab plan` and a unique run name |
| `upstream` | SHA-256 of the preceding phase’s `complete.json`, starting with confirmation |
| `wd`, `ablation` | Confirmation only. W’s selected weight decay and a Boolean for the optional O comparison |

Integer seeds live in the study settings. Use absolute paths for approvals and persistent storage outside the checkout. Each run writes to `$WORK/<run_id>`. Check disk space and quota before scheduling. Allow at least 300 GiB for RQ2 and budget model caches separately. Each single-format learner retains 68 decoder snapshots for its 128k curve.

Run one phase at a time. On Slurm, replace `./lab` with `sbatch [site options] scripts/slurm.sh` for `run` or `evaluate` from the repository root. The controller starts one worker per GPU.

## Confirmation

After V review, point `DEV_RUN` at the development directory. A and B train from scratch using the approved data and warm-up setting. O reuses A’s paired warm-up checkpoint. Keep test data separate and return the training receipt.

```bash
./lab run --stage confirmation --gpus 4 --workdir "$WORK" --source "$DEV_RUN" --approval "$TRAIN_APPROVAL"
```

## Independent scoring

Mount the completed training directory read-only. Scoring verifies the training receipt, generates the test panel and evaluates the full matrix.

```bash
./lab evaluate --gpus 4 --workdir "$WORK" --source "$TRAIN_RUN" --approval "$SCORE_APPROVAL"
```

## RQ3

Set `SCORING_RUN` to the completed scoring directory. Follow [LLM evaluation](LLM.md) for local serving, templates, token accounting, source access and request limits.

## Resume and return results

```bash
./lab status "$RUN_DIRECTORY"
./lab bundle "$RUN_DIRECTORY" --output "$RETURN_DIR/$RUN_ID.zip"
```

`status` shows saved progress. Check the scheduler for liveness. After preemption, repeat the same command with the original release, environment, paths and approval. Changing seeds changes the release fingerprint. Keep `resume.json`, both checkpoint slots and their checksums. The runner verifies and skips completed jobs. Report any mismatches with the run ID and error.

For each completed RQ2 phase, send the summary bundle and its printed SHA-256 through the lab’s usual channel. Include elapsed time, peak GPU memory, disk use and interruptions. Keep raw data, weights, individual predictions and RQ3 receipts on the lab host.
