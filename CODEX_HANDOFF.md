# CI-RASP · Frozen RQ2 lab handoff

**Submit one conditional RQ2 run at tag `rq2-v1.0.0`.** The controller checks the host, runs W and V, and starts the 320 formal models only if all development checks pass. It verifies the checkpoints before generating the independent test panel. Stop after the result archive. This release excludes optional ablation O and RQ3.

## Before submission

- Use a clean checkout of [JinghanWu817/CI-RASP](https://github.com/JinghanWu817/CI-RASP) on shared storage. Record `git rev-parse HEAD` and match it to the supplied commit. The launcher verifies the [frozen fingerprint](scripts/rq2.sha256). Keep this checkout unchanged throughout the run.
- Use a Linux node with **four assigned RTX 6000 Ada 48 GB GPUs**, 16 CPU cores and 96 GiB of host RAM. Choose a new private persistent POSIX directory outside Git with at least 300 GiB available. Reserve 400 GiB if possible and check the file quota. The directory must support advisory locks, atomic renames and hard links.
- Allow a seven-day window if the site permits. Historical RTX 2080 Ti timings suggest about 16 hours through W/V and about 5–6 days total on four cards, including planning margins. These estimates await measurements on the lab host. A failed development decision releases the allocation early.
- Use Python 3.11+ in an isolated environment with CUDA-enabled PyTorch 2.5–2.x compatible with the driver. Install missing dependencies using `python -m pip install -e '.[test]'`. This preserves the lab PyTorch build. The host generates the data from seeds. No previous weights, datasets, model downloads or service credentials are needed.

## Launch once

From the repository root, activate the environment and set the absolute work path for this release. Replace the example path.

```bash
umask 077
export PYTHON="$(command -v python)"
export WORK=/absolute/path/to/private/ci-rasp-rq2-v1
mkdir -p "$WORK"
git status --short
git rev-parse HEAD
```

**Slurm.** Use site-specific account, partition, GPU type and wall time as needed. Submit one job with one task. The controller manages all four workers. If the site limits jobs to shorter windows, resume the same work directory after a scheduler timeout.

```bash
sbatch --time=7-00:00:00 --output="$WORK/rq2-%j.log" scripts/slurm.sh rq2 \
  --workdir "$WORK" --approve-rq2
```

**Already on an allocated node.** As an alternative to Slurm submission, run the following in a persistent session with only the assigned cards visible.

```bash
./lab rq2 --workdir "$WORK" --approve-rq2 >>"$WORK/rq2.log" 2>&1
```

`--approve-rq2` records permission for this exact conditional sequence. The controller writes the phase records itself. There is no manual approval file to prepare. The older `round1` command stops after development and cannot promote a run.

## What happens next

| Stage | Automated checks and outputs |
|---|---|
| Preflight | Validate the release, workspace, CPU suite with zero skips and static plan. Exercise FP32, TF32 off, memory, gradients, optimizer updates, isolated suffixes and checkpoint recovery on every GPU with synthetic fixtures. |
| W | Build development data on the host. Compare binding weight decay 0.1 and 0.3 across 128 jobs. A setting needs 60/64 passes and at least 3/4 per cell. If neither qualifies, stop before V. |
| V | Run 32 two-stage development models. Require at least 30 warm-up passes and 30 retention passes, each covering all 16 cells, plus at least 28 stable J curves. Read the three counts in `decision.json`. |
| A and B | When all gates pass, train 160 mixed and 160 separate models from scratch. Each uses up to 24k binding steps and 128k joint steps. Keep every assignment. |
| Independent scoring | Verify every assignment and checkpoint. Only then create the 640 unseen trees, score the planned frames, evaluate final renamings and run the frozen statistical analysis. |

See [protocol](docs/PROTOCOL.md), [training](docs/TRAINING.md) and [data](docs/DATA.md). The gate is independent of the directions of the observed representation effects.

## Progress, recovery and return

```bash
./lab status "$WORK"
```

This shows the last saved phase, completed models and scored frames. Check scheduler state separately. After startup, report the job ID, log path, work path and initial GPU activity. For a scheduler interruption, resubmit the same command, commit, environment and paths once the previous allocation has ended. A completed run can be repackaged without training. Never replace a seed, edit a gate, change the budget or use the test panel to tune a run.

The final log and `$WORK/progress.json` identify the ZIP and its adjacent checksum file. Inside `"$WORK"` verify the checksum for the printed ZIP using `sha256sum -c filename.zip.sha256` with the actual filename. Give **the ZIP and matching .zip.sha256** to the lab operator for private return to Jinghan. The launcher does not transmit anything.

| Status | Action |
|---|---|
| `COMPLETE` | Return the aggregate report, curves and scores. The main results are in `summary/README.md` within the ZIP. |
| `REVIEW` | W or V missed a scientific criterion. Return the diagnostic bundle and wait for Jinghan. Resubmitting cannot reopen the decision. |
| `STOPPED` | A technical check or job failed. Preserve the directory, report the failing stage and share the diagnostic bundle if available. Report a sanitized error if setup stopped before packaging. |

Keep logs, approvals, data, predictions and checkpoints in place on the lab host. No further stage is authorized.
