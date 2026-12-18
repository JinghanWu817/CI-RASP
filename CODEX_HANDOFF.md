# Lab Codex handoff

**Complete the offline preflight and stop after sending the report.** The authors have not approved a study run or a protocol freeze. This file gives the receiving operator one place to start. Commands later in this guide describe future phases and require separate instructions.

## 1. First visit

Work in the repository root. Use an existing lab Python environment if available. This project targets Linux on a single node with four RTX 6000 Ada GPUs. No GPU allocation, credentials, shared drive, model download or old experimental archive is needed for preflight.

```bash
git status --short --branch
git rev-parse HEAD
./lab check
./lab rq3 plan
```

For a source ZIP, skip both Git commands and record the source fingerprint printed by `./lab check`. The check reads the planned matrix and uses small in-memory or temporary CPU fixtures. No training updates, real benchmark files or paid services are needed. If Python selection is ambiguous use `PYTHON=/path/to/python ./lab check`. If dependencies are missing, follow local installation policy. If package access is available, these commands create an isolated environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,train]'
```

Prefer the lab-provided PyTorch build when available. If PyTorch is absent, the training tests can be skipped by pytest. **Report any skips.** An offline host can use its internal wheel cache. Never change system Python, GPU drivers or scheduler configuration for this check.

**Return a short report and stop.**

- Record the Git commit if available, the source fingerprint, Python, NumPy, PyTorch, test counts and any failures or skips.
- Confirm `design-review` and all five switches false, including `frozen`. Confirm 240 reference checks, 23 NoPE and 20 RoPE directions, and W/V/A/B/O sizes 128/32/160/160/40.
- State what the lab can provide for the next approved step. Include allocation policy, available private persistent storage, maximum wall time and access to local models if known. Unknown is fine. Run `./lab doctor --gpu` only inside a separately permitted allocation.
- Do not allocate GPUs, mint study banks, sample study seeds, edit study switches, manufacture approval records, start training or inference, or publish files during preflight.

## 2. Operating contract for future approved releases

The author supplies a reviewed source version, a private phase-specific approval and the permitted resource budget. The operator supplies private persistent paths and the compatible runtime. Use the repository in place. Maintain a clean checkout. Pin the interpreter, NumPy and PyTorch builds for every resume. Keep authorization records, model paths, banks, logs, checkpoints and raw score files outside Git.

Each run is rooted at `$WORK/<run_id>`. Use absolute paths. Record the mounted volume's free space, quota and inode limits before scheduling. Reserve hundreds of GiB for RQ2 snapshots, dual resume slots, scores and logs, separately from model caches. Verify actual usage and speed in a separately agreed host acceptance run before budgeting the matrix. A small test allocation does not authorize a full stage.

An approval file is a private JSON object. There are no live approval records in this distribution.

| Field | Supplied by the study owner |
|---|---|
| `approved` | Explicit Boolean true |
| `stage` | One of `development`, `confirmation`, `score`, `rq3` |
| `release` | Exact source and configuration fingerprint from `./lab plan` for that phase |
| `run_id` | New short path-safe identifier for that phase |
| `stream_key` | Independent private lowercase hex string of 32–64 characters, preserved for a resume |
| `upstream` | SHA-256 of the previous phase's `complete.json`, required after development |
| `wd` and `ablation` | For confirmation, numeric W selection and an explicit Boolean decision about O |

The switches in [study.json](configs/study.json) must also permit the requested stage. A frozen release is required after development. These checks guard against operator errors. Use host permissions and independent mounts for actual isolation. If a fingerprint, manifest, upstream digest, gate, checkpoint or run identity disagrees, stop and send the error to the project owner. Never clear a failed receipt, weaken a gate or substitute a seed to make a command run.

### Future phase commands

Only execute the individually approved phase. Substitute paths from that phase's job request. Do not concatenate these commands into a pipeline. Each command runs in the foreground of the allocated job. On Slurm, submit from the project root with the site's account, wall time and partition. Use [scripts/slurm.sh](scripts/slurm.sh) in place of `./lab` for `run` or `evaluate` after `sbatch`. The controller launches one independent process per visible GPU. Do not add `torchrun` or launch multiple controllers against one run.

**Development.** With an approved development release, use the following command for W and conditional V. No existing training data is required. The controller builds and verifies fresh private banks. If both W settings fail, return `warm.csv` and `W-selection.json` for review. If V finishes, return the development bundle and stop even if eligible.

```bash
./lab run --stage development --gpus 4 --workdir "$WORK" --approval "$DEV_APPROVAL"
```

**Confirmation.** Requires an accepted V review, a separately frozen release, a phase approval and the original development run directory. Training reuses only the approved synthetic banks and global hyperparameter. It initializes new models. Optional O reuses A's paired binding checkpoint. Keep test data unmounted. Return the training receipt and stop.

```bash
./lab run --stage confirmation --gpus 4 --workdir "$WORK" --source "$DEV_RUN" --approval "$TRAIN_APPROVAL"
```

**Independent scoring.** Requires the complete training receipt. Mount completed training artifacts read-only. The scorer constructs an independent bank, evaluates the complete grid and writes paired reports. Do not feed test results back into training or checkpoint choice.

```bash
./lab evaluate --gpus 4 --workdir "$WORK" --source "$TRAIN_RUN" --approval "$SCORE_APPROVAL"
```

**RQ3.** Use the completed scoring directory as `SCORING_RUN`. Follow [docs/LLM.md](docs/LLM.md) with a new approval. The server, model revisions, chat template, local tokenizers, public benchmark permissions, costs and request cap must be agreed first. The client targets an existing loopback server. Do not copy API keys, start external services or accept gated model terms on the authors' behalf. Verify exact answer parsing and token accounting before the approved matrix.

## 3. Recovery and return

```bash
./lab status "$RUN_DIRECTORY"
./lab bundle "$RUN_DIRECTORY" --output "$RETURN_DIR/$RUN_ID.zip"
```

`status` reports durable progress, not process liveness. Check the scheduler separately. If a worker was preempted, rerun the **identical authorized command** with the same paths, input digests, environment and approval. Complete jobs are verified and skipped. Keep both resume slots, their checksum sidecars and `resume.json`. The source hash binds code, CLI launcher, project specification and JSON configurations. Different releases require review.

`bundle` applies to completed RQ2 phases and creates a new file. It includes only approved aggregate reports, checksums and the upstream receipt digest. Send the archive only through the lab's approved channel after permission. Keep all private inputs and individual predictions onsite. For RQ3 retain per-setting receipts and score files locally for separate review. Report the elapsed time, peak allocated memory, disk usage, any interrupted jobs and the SHA-256 printed for each return bundle. No automatic upload, shutdown or deletion is part of this project.
