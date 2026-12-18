# CI-RASP · First lab run

**Run the development checks, W and V in one allocation. Stop for Jinghan’s review.** This release keeps formal training, the independent test set and LLM inference closed. The lab host builds the development data from seeds. No previous datasets, weights, model downloads or API keys are needed.

## Set up once

1. Use a clean checkout of [JinghanWu817/CI-RASP](https://github.com/JinghanWu817/CI-RASP) at the commit in the handoff message. Record `git rev-parse HEAD` and check `git status --short`. The launcher checks the code, tests and configuration against [the development fingerprint](scripts/round1.sha256).
2. Use one Linux node with **four assigned RTX 6000 Ada 48 GB GPUs**. Reserve 16 CPU cores, 96 GiB of host RAM and a private persistent POSIX directory outside Git. Allow at least 64 GiB of disk quota for this round. The launcher checks for 48 GiB free at first start. Allow a 24-hour scheduling window if available. W and V together are estimated at about 16 hours on four cards, extrapolated from earlier RTX 2080 Ti timings. Actual Ada throughput still needs measurement.
3. Use Python 3.11+ with a CUDA build of PyTorch 2.5–2.x supported by the host driver. In an isolated lab environment install missing dependencies with `python -m pip install -e '.[test]'`. This keeps the lab's PyTorch build. The launcher runs from the repository root.

```bash
umask 077
export PYTHON="$(command -v python)"
export WORK=/absolute/path/to/private/ci-rasp    # replace with persistent lab storage
mkdir -p "$WORK"
```

## Choose one launch method

**Slurm.** Submit once from the repository root. Add the lab's account, partition, GPU type and time limit to `sbatch` as required. The [batch script](scripts/slurm.sh) requests one task with four GPUs.

```bash
sbatch --output="$WORK/round1-%j.log" scripts/slurm.sh round1 \
  --workdir "$WORK" --approve-development
```

**Already on an allocated node.** Keep the process in a persistent session. Only the four allocated cards should be visible.

```bash
./lab round1 --workdir "$WORK" --approve-development >>"$WORK/round1.log" 2>&1
```

The flag records this W/V authorization in `$WORK/.round1-wv.approval.json`. One controller starts a worker per GPU. Choose a fresh work directory for this 128k release if a previous release has already run. After preemption, reuse the same command, commit, environment and directory. The controller checks the run identity, skips verified jobs and resumes unfinished jobs from their last valid checkpoint. A completed run can be repackaged without GPU work.

## What runs automatically

| Step | What to check |
|---|---|
| Offline | `./lab check` runs the examples, `plan` and CPU tests. Every test module must run without skips. `./lab rq3 plan` only reads the local request counts. |
| Four GPUs | Each card checks synthetic FP32 forward and backward passes, optimizer updates, checkpoint recovery, memory and packed versus independent decoding. Profiles cover six-layer mixed RoPE and NoPE plus four-layer single-format JI with 874 slots. TF32 stays off. |
| Development data | Generate and validate `train`, its alternate questions, `dev`, `dev4` and `fresh` on the host. |
| W | 128 binding runs. Compare weight decay 0.1 and 0.3 over four paired seeds and 16 cells. A setting must pass at least 60/64 jobs and 3/4 per cell. If neither qualifies, return the diagnostic bundle and stop. |
| V | Automatically use the selected setting in 32 new two-stage runs. Keep all assignments, including missed warm-up gates. All 32 runs use 128k joint updates after warm-up. Single-format curves include 32k and 64k checkpoints. Both outcomes stop for review. |

See [W selection and V retention](docs/PROTOCOL.md#rq2--learning-and-fixed-weight-transfer) and [training](docs/TRAINING.md) for details. There is no separate approval step between preflight, W and V.

## What to return

The log prints the final status, the ZIP path and its SHA-256. Locate the files in `$WORK/round1-wv/`. Verify the indicated checksum there with `sha256sum -c <filename>.zip.sha256`, substituting the actual filename. Give the operator the **ZIP and matching `.zip.sha256`** to share with Jinghan through the lab's usual private channel. Keep the rest of the directory on the host for the next round.

| Status | Meaning |
|---|---|
| `REVIEW` | V met the binding and retention counts. Review learning curves and direction stability before choosing the next step. |
| `REVIEW_INELIGIBLE` | V completed and missed at least one count. Include the full bundle. |
| `STOPPED` | The run stopped early. Include the diagnostic bundle if present and a short, sanitized error description. A failed W selection is a study result, so leave the settings as run. |

The ZIP includes `summary.md`, preflight results, per-job resource use, gate and learning curves, and available W/V reports. A completed run includes a receipt digest. Raw data, individual predictions, logs, approvals and checkpoints stay on the host. The launcher does not transmit results.

```bash
./lab status "$WORK/round1-wv"
```

This shows saved progress. Check the scheduler for liveness. If provisioning, permissions, quotas or the fingerprint block startup, report the issue. If a scheduler timeout prevents packaging, resume the same job. End the handoff when the bundle is ready.
