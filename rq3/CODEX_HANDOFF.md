# RQ3 B1 lab handoff · 32k output budget

**Start as soon as two matching GPUs are allocated.** Two GPUs can complete the entire study. Check out `rq3-32k-flex` in a fresh directory and use `./lab-rq3`. Keep the previous RQ2 and RQ3 workspaces intact. The model revisions, inputs, seeds, 32k budget and analyses match `rq3-32k`.

## What the lab supplies

- One Linux node with 2, 3 or 4 identical 48 GB NVIDIA RTX 6000 Ada or RTX A6000 GPUs. Use one scheduler task and one controller. By default the controller uses the GPUs assigned to that task. Keep the scheduler's device visibility settings.
- Use a fresh, private, persistent directory outside the checkout. With a verified snapshot source, reserve at least 16 GiB free in the new directory. For a cold download plan for at least 600 GB including the actual downloads and 64 GiB of headroom.
- Public Hugging Face downloads work without a token. Leave both `HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN` unset for anonymous access. If needed, the scheduler can inject an authorized read-only token. On a cold start the controller checks all eight repositories before downloading. A denial or rate limit stops the job. Check the cause before resuming with the same work path. Keep credentials out of chat, scripts and logs.

The lab's Codex can prepare the environment, submit one job and return its two output files. No panel, weight or approval JSON needs to be supplied by the researcher.

## Instructions for the lab's Codex

1. Check out `rq3-32k-flex` and compare its commit and `./lab-rq3 plan` fingerprint with the handoff. The plan must match [rq3.sha256](rq3.sha256) and show all four switches enabled. Leave all settings as released.
2. Use the lab's CUDA environment or prepare a compatible isolated environment. Python 3.11 or 3.12, NumPy, SciPy, PyTorch, Transformers, tokenizers, vLLM, pytest and nvidia-ml-py are required. Use a vLLM build that supports these eight checkpoints, native chat templates and `language_model_only`. The controller verifies the installed features. Select the Python interpreter with `PYTHON` if needed. Run `./lab-rq3 check` offline before submitting.
3. Set `WORK` to an absolute, persistent path. If the original RQ2 run remains available, export `RQ2_WORKDIR` in the job environment as the absolute parent directory of `rq2-main/` and `rq2-score/`. This checks two local receipts against the published exclusion set. Without it, the controller uses the bundled hashes reconstructed from the frozen design. See [provenance](EXCLUSIONS.md).
4. Reuse the verified models and NCBI snapshot read-only from `$BASE/run`. Set `BASE` to the private parent directory of the previous run. Use the same environment as before and the separate sibling `run-32k-flex` for all new work. Check that the earlier directory exists before submitting. Run the following from the new checkout inside the allocation.

```sh
set -eu
: "${BASE:?Set BASE to the parent of the previous run directory}"
BASE=$(realpath -e "$BASE")
RQ3_ASSET_WORKDIR=$(realpath -e "$BASE/run")
export RQ3_ASSET_WORKDIR
export WORK="$BASE/run-32k-flex"
./lab-rq3 run --workdir "$WORK" --approve-rq3
```

The controller checks the old registry and hashes, runs synthetic GPU checks at the new context length, rebuilds inputs and compares their digests with any existing input manifest. A single fresh calibration uses 32,768 output tokens per request. All eight weights must pass the technical gate. The controller then runs the study, scores results and packages the aggregate report. It reads no old generations or calibration decisions. See [runtime checks](RUNTIME.md).

## Optional scaling

The default `auto` uses all assigned cards. Granite 8B runs one replica per card. On three cards, one Granite 8B worker handles two of the four shards, so speedup may be small. A fourth card enables a second replica for the other models. Leave a two-card job running if a larger allocation is unavailable.

Once the controller has created the run, use a second shell with the same checkout and `WORK` to change the target. This command needs no GPU and writes a persistent target. It does not request resources from the scheduler.

```sh
./lab-rq3 scale --workdir "$WORK" --gpus 4
```

- Choose `2`, `3`, `4` or `auto`. To clear a fixed target, run `./lab-rq3 scale --workdir "$WORK" --gpus auto`.
- Within the current allocation, calibration and evaluation adopt changes after a completed batch or matched A/H pair.
- If the target exceeds the current allocation, the controller finishes in-flight work and exits with code 75. Request this change only when ready to switch jobs. After the old job ends, submit the same launch block with the larger grant, same GPU model, environment, asset source and work path. A change to the ordered GPU UUIDs triggers new synthetic checks at the saved engine widths. The controller verifies and reuses completed work.

## Return and recovery

| Exit | Files in WORK | Action |
|---|---|---|
| 0 | `rq3-COMPLETE.zip` and `rq3-COMPLETE.zip.sha256` | Return these two files privately to Jinghan. |
| 3 | `rq3-REVIEW.zip` and its `.sha256` | Return the diagnostic pair with the failed stage. A technical REVIEW stops the study. |
| 75 | `rq3-INTERRUPTED.zip` and its `.sha256` | Resume with enough allocated cards for the requested target, or reset to `auto` before resuming. |
| 130 | `rq3-INTERRUPTED.zip` and its `.sha256` when shutdown allows | After the original job ends, resume the same command in the same directory. |

Keep the scheduler stdout and stderr on the server, including worker diagnostics. Use the pair for the latest reported outcome. Verify from inside `WORK` with `sha256sum -c rq3-COMPLETE.zip.sha256`, substituting the diagnostic filename when appropriate. The controller also checks the exact archive member list and its internal `SHA256SUMS`. Keep the workspace private on the server. Only return the ZIP and matching digest.

For scheduler preemption or machine interruption, use the same release, CUDA environment, GPU model, asset source and new work path. A forced kill may leave no diagnostic ZIP. The same command will resume. A completed calibration REVIEW remains closed on restart. Resolve access, storage or environment issues without editing seeds, model revisions, thresholds, manifests or receipts. Command-line errors, locked or unrelated workspaces and disabled releases may exit before creating a ZIP.
