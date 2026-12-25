# RQ3 B1 lab handoff · 32k output budget

Check out `rq3-32k` in a fresh directory and use `./lab-rq3`. Keep the previous RQ2 and RQ3 workspaces intact. The eight pinned revisions, prompts and evaluation matrix match `rq3-anon`.

## What the lab supplies

- One Linux node with four identical 48 GB NVIDIA RTX 6000 Ada GPUs or four identical 48 GB RTX A6000 GPUs. Allocate all four to one controller process.
- Use a fresh, private, persistent directory outside the checkout. With a verified snapshot source, reserve at least 16 GiB free in the new directory. For a cold download plan for at least 600 GB including the actual downloads and 64 GiB of headroom.
- Public Hugging Face downloads work without a token. Leave both `HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN` unset for anonymous access. If needed, the scheduler can inject an authorized read-only token. On a cold start the controller checks all eight repositories before downloading. A denial or rate limit stops the job. Check the cause before resuming with the same work path. Keep credentials out of chat, scripts and logs.

The lab's Codex can prepare the environment, submit one job and return its two output files. No panel, weight or approval JSON needs to be supplied by the researcher.

## Instructions for the lab's Codex

1. Check out `rq3-32k` and compare its commit and `./lab-rq3 plan` fingerprint with the handoff. The plan must match [rq3.sha256](rq3.sha256) and show all four switches enabled. Leave all settings as released.
2. Use the lab's CUDA environment or prepare a compatible isolated environment. Python 3.11 or 3.12, NumPy, SciPy, PyTorch, Transformers, tokenizers, vLLM, pytest and nvidia-ml-py are required. Use a vLLM build that supports these eight checkpoints, native chat templates and `language_model_only`. The controller verifies the installed features. Select the Python interpreter with `PYTHON` if needed.
3. Set `WORK` to an absolute, persistent path. If the original RQ2 run remains available, export `RQ2_WORKDIR` in the job environment as the absolute parent directory of `rq2-main/` and `rq2-score/`. This checks two local receipts against the published exclusion set. Without it, the controller uses the bundled hashes reconstructed from the frozen design. See [provenance](EXCLUSIONS.md).
4. Reuse the verified model files and NCBI snapshot from the previous job. Put the new run in a separate sibling directory and set both paths inside the job environment. When reusing snapshots, set `BASE` to the private parent of the earlier `run` directory and keep the same environment as before. Verify that the old directory exists before submitting. A separate cold start would require omitting `RQ3_ASSET_WORKDIR` and allowing HTTPS to Hugging Face, its asset hosts and NCBI. One scheduler task owns all four GPUs.

```sh
set -eu
: "${BASE:?Set BASE to the parent of the earlier run}"
BASE=$(realpath -e "$BASE")
RQ3_ASSET_WORKDIR=$(realpath -e "$BASE/run")
export RQ3_ASSET_WORKDIR
export WORK="$BASE/run-32k"
./lab-rq3 run --workdir "$WORK" --approve-rq3
```

The controller checks the old registry and hashes, runs synthetic GPU checks at the new context length, rebuilds inputs and compares their digests with any existing input manifest. A single fresh calibration uses 32,768 output tokens per request. All eight weights must pass the technical gate. The controller then runs the study, scores results and packages the aggregate report. It reads no old generations or calibration decisions. See [runtime checks](RUNTIME.md).

## Return and recovery

| Exit | Files in WORK | Action |
|---|---|---|
| 0 | `rq3-COMPLETE.zip` and `rq3-COMPLETE.zip.sha256` | Return these two files privately to Jinghan. |
| 3 | `rq3-REVIEW.zip` and its `.sha256` | Return the diagnostic pair with the failed stage. A technical REVIEW stops the study. |
| 130 | `rq3-INTERRUPTED.zip` and its `.sha256` when shutdown allows | After the original job ends, resume the same command in the same directory. |

Keep the scheduler stdout and stderr on the server, including worker diagnostics. Use the pair for the latest reported outcome. Verify from inside `WORK` with `sha256sum -c rq3-COMPLETE.zip.sha256`, substituting the diagnostic filename when appropriate. The controller also checks the exact archive member list and its internal `SHA256SUMS`. Keep the workspace private on the server. Only return the ZIP and matching digest.

For scheduler preemption or machine interruption, use the same release, CUDA environment, GPU model, asset source and new work path. A forced kill may leave no diagnostic ZIP. The same command will resume. A completed calibration REVIEW remains closed on restart. Resolve access, storage or environment issues without editing seeds, model revisions, thresholds, manifests or receipts. Command-line errors, locked or unrelated workspaces and disabled releases may exit before creating a ZIP.
