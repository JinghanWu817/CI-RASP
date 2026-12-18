# CI-RASP lab handoff

**For this review, run the offline checks and send back a short report.** We’ll schedule the GPU work separately. The planned setup is one Linux node with four RTX 6000 Ada GPUs.

## First checkout

From the repository root, use the lab’s Python 3.11+ environment with NumPy, pytest and PyTorch. See the [installation steps](README.md#quick-start) if needed. To select an interpreter, use `PYTHON=/path/to/python ./lab check`.

```bash
git status --short --branch
git rev-parse HEAD
./lab check
./lab rq3 plan
```

Skip the Git commands for a source ZIP. The checks run on CPU without study data, model downloads or network access. Please report the following.

- Commit if available, release fingerprint, Python, NumPy and PyTorch versions, and test counts including failures and skips. Pytest skips training checks if PyTorch is missing.
- Expected configuration of `design-review` with all five switches false, including `frozen`.
- Expected counts of 240 reference checks, 23 NoPE and 20 RoPE directions, and 128/32/160/160/40 jobs for W/V/A/B/O.
- Available storage, scheduler limits and local model access, if known. Save `./lab doctor --gpu` for an allocated GPU session.

## Running an approved phase

The team supplies the release, budget and an approval JSON per phase. Check the [study settings](configs/study.json) and `./lab plan` against that request. After development, the release must be frozen.

| Approval fields | Values |
|---|---|
| `approved`, `stage` | `true` and one of `development`, `confirmation`, `score`, `rq3` |
| `release`, `run_id` | Fingerprint from `./lab plan` and a unique run name |
| `upstream` | SHA-256 of the preceding phase’s `complete.json`, starting with confirmation |
| `wd`, `ablation` | Confirmation only. W’s selected weight decay and a Boolean for the optional O comparison |

Integer seeds live in the study settings. Use absolute paths for approvals and persistent storage outside the checkout. Each run writes to `$WORK/<run_id>`. Check disk space and quota before scheduling. Allow several hundred GiB for RQ2 and budget model caches separately.

Run one phase at a time. On Slurm, replace `./lab` with `sbatch [site options] scripts/slurm.sh` for `run` or `evaluate` from the repository root. The controller starts one worker per GPU.

### Development

The controller builds fresh data and runs W. If neither warm-up setting qualifies, return `warm.csv` and `W-selection.json`. Otherwise V runs automatically. Send the development bundle for review before confirmation.

```bash
./lab run --stage development --gpus 4 --workdir "$WORK" --approval "$DEV_APPROVAL"
```

### Confirmation

After V review, point `DEV_RUN` at the development directory. A and B train from scratch using the approved data and warm-up setting. O reuses A’s paired warm-up checkpoint. Keep test data separate and return the training receipt.

```bash
./lab run --stage confirmation --gpus 4 --workdir "$WORK" --source "$DEV_RUN" --approval "$TRAIN_APPROVAL"
```

### Independent scoring

Mount the completed training directory read-only. Scoring verifies the training receipt, generates the test panel and evaluates the full matrix.

```bash
./lab evaluate --gpus 4 --workdir "$WORK" --source "$TRAIN_RUN" --approval "$SCORE_APPROVAL"
```

### RQ3

Set `SCORING_RUN` to the completed scoring directory. Follow [LLM evaluation](docs/LLM.md) for local serving, templates, token accounting, source access and request limits.

## Resume and return results

```bash
./lab status "$RUN_DIRECTORY"
./lab bundle "$RUN_DIRECTORY" --output "$RETURN_DIR/$RUN_ID.zip"
```

`status` shows saved progress. Check the scheduler for liveness. After preemption, repeat the same command with the original release, environment, paths and approval. Changing seeds changes the release fingerprint. Keep `resume.json`, both checkpoint slots and their checksums. The runner verifies and skips completed jobs. Report any mismatches with the run ID and error.

For each completed RQ2 phase, send the summary bundle and its printed SHA-256 through the lab’s usual channel. Include elapsed time, peak GPU memory, disk use and interruptions. Keep raw data, weights, individual predictions and RQ3 receipts on the lab host.
