# CI-RASP · W/V lab handoff

**Release [rq2-v2.0.0](https://github.com/JinghanWu817/CI-RASP/tree/rq2-v2.0.0) · development only.** Run preflight, W and V, including two mixed-parent diagnostic traces (VP). Return the review bundle to Jinghan and stop. This handoff ends before any choice about C, formal training, independent test generation or LLM evaluation.

## Prepare the allocation

Use a clean checkout of the tag on a Linux host. Request four RTX 6000 Ada 48 GB GPUs on one node, 16 CPU cores and 96 GiB host RAM. Use an absolute, private, persistent work directory outside the checkout. Check the lab quota and free space. Development needs at least 48 GiB. Allow 400 GiB if the same storage will also hold a later formal run. The filesystem must support advisory locks, hard links and atomic renames.

Use Python 3.11+ with NumPy 1.26–2.x, pytest 7.4–9.x and a CUDA build of PyTorch 2.5–2.x compatible with the host. Prefer an existing lab environment. If dependencies are missing, use an isolated environment. With PyTorch already installed, `python -m pip install -e '.[test]'` supplies the other packages. Activate the same environment in the batch job.

From the tagged checkout, set `WORK` to the chosen directory and check the revision. No dataset download or credentials are needed.

```bash
set -euo pipefail
umask 077
: "${WORK:?Set WORK to a persistent absolute directory outside Git}"
export WORK
export PYTHON="$(command -v python)"
test "$(git rev-parse HEAD)" = "$(git rev-parse 'rq2-v2.0.0^{commit}')"
test -z "$(git status --porcelain)"
./lab doctor
./lab plan
test "$(./lab plan | "$PYTHON" -c 'import json,sys; print(json.load(sys.stdin)["release"])')" = "$(cat scripts/rq2.sha256)"
```

## Launch once

On the allocated node, use this single command.

```bash
./lab rq2 --workdir "$WORK" --approve-development
```

For Slurm, submit the same command through the supplied wrapper **instead** of running it interactively. Use the lab's account, partition, time limit and GPU constraints. The wrapper requests four GPUs. Make sure the job inherits the selected environment.

```bash
sbatch scripts/slurm.sh rq2 --workdir "$WORK" --approve-development
```

Keep the command and the release fixed. The development scope rejects a C choice or an existing formal run. It uses `$WORK/rq2-dev` so a later authorized phase can reuse its receipts. The standalone `round1` command has a separate work layout.

1. **Preflight** runs the offline tests and a local configuration check, then verifies all four GPUs, including FP32, TF32 off, fused AdamW protection of unused rows, gradients, memory and checkpoint recovery. Only after these checks does the controller build the development data locally from fixed seeds.
2. **W** compares two binding weight decays and 22 common durations across 128 warm-up jobs. If no window qualifies, review the diagnostic bundle. Keep all settings unchanged.
3. **V** checks the W selection on fresh seeds and a disjoint panel. Two VP traces measure mixed-parent readiness. If the first gate passes, all 32 V models run 128k joint updates. The second gate checks late binding retention and curve stability. The [protocol](docs/PROTOCOL.md) gives the exact thresholds.
4. **Review** ends this allocation unconditionally. A passing decision records eligibility only. The job cannot start A, B, P, C, O, independent scoring or RQ3 in this scope.

## Inspect, recover and return

Use `./lab status "$WORK"` for saved progress. Check scheduler state separately. After a technical interruption, wait for the previous allocation to end, then use the same command, work directory, release and environment. Preserve the original logs, banks and checkpoints. A failed scientific gate calls for review without changing the settings or trying a new seed.

The controller prints the ZIP and its matching `.zip.sha256` path. Use the latest archive named in `$WORK/progress.json`. Check the checksum from the directory containing the ZIP.

```bash
(
  cd "$WORK"
  archive="$("$PYTHON" -c 'import json; print(json.load(open("progress.json"))["archive"])')"
  sha256sum -c "$archive.sha256"
  "$PYTHON" -m zipfile -t "$archive"
)
```

Return both files privately to Jinghan through the existing lab handoff channel. Include the commit, outcome, phase, scheduler ID, W choice, V checks and any parent minimum below 90%. If the run stopped early, include the phase and reason. If no bundle exists, report the failure and private log location. Keep raw data and weights on the lab host.

The historical [rq2-v1.0.0](https://github.com/JinghanWu817/CI-RASP/tree/rq2-v1.0.0) remains available for reproducing the earlier design.
