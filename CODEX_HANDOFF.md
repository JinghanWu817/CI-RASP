# CI-RASP · RQ2 v4.0.0 lab handoff

This release covers the full ten-seed RQ2 study, including independent scoring and the aggregate results package. The earlier `rq2-v2.0.0` W/V run is complete. Use a fresh workspace for v4. Keep earlier results and checkpoints in their original workspaces. No W/V jobs, inherited development weights, C decision or LLM evaluation are needed.

## Verify the checkout

Start from a clean clone of [CI-RASP](https://github.com/JinghanWu817/CI-RASP) at tag `rq2-v4.0.0`. Compare the commit with the one in the handoff message. Keep the protocol, code, seeds, and thresholds as released.

Use Python 3.11 or newer with a compatible CUDA build of PyTorch (2.5 to below 3), NumPy (1.26 to below 3) and pytest (7.4 to below 10). Reuse the working lab environment or prepare an isolated one. If dependencies are missing, install a CUDA build suitable for the host first, then run `python -m pip install -e '.[test,train]'`. The launcher imports this checkout directly.

```bash
set -euo pipefail
export PYTHON="$(command -v python)"
git rev-parse HEAD
test "$(git rev-parse HEAD)" = "$(git rev-parse 'rq2-v4.0.0^{commit}')"
./lab plan
./lab plan | "$PYTHON" -c 'import json, pathlib, sys
plan = json.load(sys.stdin)
if plan["release"] != pathlib.Path("scripts/rq2.sha256").read_text().strip():
    raise SystemExit("Release fingerprint mismatch")'
```

Expect `rq2-frozen`, seeds 0–9, 80 P parents, 80 A models, 80 B models and 6,160 scoring snapshots. P and A cover depths 2, 3, 4 and 6. B uses only four-layer RoPE. RQ2 training, data generation and independent scoring are enabled. The RQ3 inference switch remains off. Running `./lab plan` only displays settings.

## Allocate and run

Request **one Linux node with four identical 48 GB GPUs**. Use either NVIDIA RTX 6000 Ada or NVIDIA RTX A6000 (Ampere). Request 16 CPU cores and 96 GiB of RAM. Set `WORK` to an absolute private path on persistent storage outside the checkout. Check both free space and user quota. Reserve at least 320 GiB, preferably 512 GiB, and allow about 100,000 files and directories. The filesystem must support advisory locks, hard links and atomic replacement.

Run from the checkout root with the environment active. Choose **one** method. The explicit approval below covers this full RQ2 allocation.

```bash
# Within an existing allocation
./lab rq2 --workdir "$WORK" --approve-rq2
```

On Slurm, the template requests four GPUs. Supply the site's partition, GPU model constraint, account and time limit on the submission command as needed. Confirm that the workers see the same Python environment and storage.

```bash
sbatch scripts/slurm.sh rq2 --workdir "$WORK" --approve-rq2
```

The controller verifies the release, probes the workspace, reruns `./lab check` with GPUs hidden and reads the offline RQ3 plan without making any model requests. It then checks all four GPUs with disposable synthetic inputs. If the technical checks pass, let the controller complete the following stages automatically.

1. Generate training and development data locally. Train all 80 mixed binding parents for 24k updates each.
2. Run all 80 mixed and 80 single-format children for 128k joint updates each. For each seed, the four-layer RoPE parent supplies one mixed and eight single-format children. Every other parent supplies just one mixed child. Four workers share one queue. Every assigned seed continues, including a parent with weak binding. A low score is a recorded scientific outcome.
3. Verify all training records, shared weights, step-zero predictions and checkpoint hashes. Only after this audit may the controller build the independent 640-tree panel and score the assigned snapshots.
4. Produce the aggregate ZIP and its SHA-256 sidecar. This finishes the RQ2 allocation.

## Monitor and resume

```bash
./lab status "$WORK"
./lab status "$WORK/rq2-main"
```

The first command shows progress and timing coverage. The second lists unfinished training jobs and durable steps once training has begun. Inspect `progress.json`, `preflight.json` and the private scheduler log for details. Keep scheduler records across allocations for resource accounting.

After a transient interruption, let the previous allocation end. Repeat the original command with the **same** work directory, release, GPU model, driver and software versions. The controller resumes from verified checkpoints. Preserve the whole work directory. If a technical check fails, keep the diagnostics and report the issue instead of changing the study settings.

## Return files

Check `progress.json` for `COMPLETE` or `STOPPED` and the archive name. A stopped run may have only partial diagnostics. Verify the latest archive from its own directory.

```bash
cd "$WORK"
archive=$("$PYTHON" -c 'import json; print(json.load(open("progress.json"))["archive"])')
sha256sum -c "$archive.sha256"
"$PYTHON" -m zipfile -t "$archive"
```

Give the lab operator the ZIP and its matching `.zip.sha256` file for private return to Jinghan. Include the commit, GPU model, outcome, elapsed allocation time and any interruptions. Keep the full work directory with all datasets, weights and logs on the server. See the [training guide](docs/TRAINING.md) for the files and the [protocol](docs/PROTOCOL.md) for the comparisons.
