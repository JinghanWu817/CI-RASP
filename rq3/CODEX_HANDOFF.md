# RQ3 B1 lab handoff

Use the exact anonymous-download revision specified in the handoff, in a fresh checkout. The study protocol and all eight model revisions match `rq3-frozen`. The entry point for this study is `./lab-rq3`. Keep the earlier RQ2 checkout and workspace intact.

## What the lab supplies

- One Linux node with four identical 48 GB NVIDIA RTX 6000 Ada GPUs or four identical 48 GB RTX A6000 GPUs. Allocate all four to one controller process.
- A private, persistent directory with **at least 600 GB free** for the snapshots, taxonomy, requests and receipts. Pick a fresh absolute path outside the checkout. The controller checks the actual sizes of the remaining downloads and reserves 64 GiB for the run.
- Public Hugging Face downloads work without a token. Leave both `HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN` unset for anonymous access. If needed, the scheduler can inject an authorized read-only token. The controller checks all eight repositories before downloading. A denial or rate limit stops the job. Check the cause before resuming with the same work path. Keep credentials out of chat, scripts and logs.

The lab's Codex can prepare the environment, submit one job and return its two output files. No panel, weight or approval JSON needs to be supplied by the researcher.

## Instructions for the lab's Codex

1. Check out the authorized RQ3 release and compare its commit and `./lab-rq3 plan` fingerprint with the handoff. The plan must match [rq3.sha256](rq3.sha256) and show all four switches enabled. Leave all settings as released.
2. Use the lab's CUDA environment or prepare a compatible isolated environment. Python 3.11 or 3.12, NumPy, SciPy, PyTorch, Transformers, tokenizers, vLLM and nvidia-ml-py are required. Use a vLLM build that supports these eight checkpoints, native chat templates and `language_model_only`. The controller verifies the installed features. Select the Python interpreter with `PYTHON` if needed.
3. Set `WORK` to an absolute, persistent path. If the original RQ2 run remains available, export `RQ2_WORKDIR` in the job environment as the absolute parent directory of `rq2-main/` and `rq2-score/`. This checks two local receipts against the published exclusion set. Without it, the controller uses the bundled hashes reconstructed from the frozen design. See [provenance](EXCLUSIONS.md).
4. Allow HTTPS access to Hugging Face, its asset hosts and NCBI during setup. Run the following command **once** from the repository root inside the four-card allocation. One scheduler task owns all four GPUs.

```sh
./lab-rq3 run --workdir "$WORK" --approve-rq3
```

The command checks access, snapshots and hardware, runs a synthetic smoke test, builds independent inputs, calibrates, evaluates, scores and packages the results. A 4,096 to 8,192 output-cap repeat is automatic. The calibration decision uses the eight tree formats. Tree-free abstentions are reported separately. See the [runtime checks](RUNTIME.md) for details.

## Previous RQ2 run

Before submitting RQ3, if the original RQ2 checkout is available, run these six read-only commands there and return the output separately. In that shell set `GIT_OPTIONAL_LOCKS=0` and `GIT_PAGER=cat` in the environment. Leave the revision and files as found.

```sh
git rev-parse HEAD
git rev-parse 'rq2-frozen^{commit}'
git status --short --untracked-files=all
cat scripts/rq2.sha256
PYTHONDONTWRITEBYTECODE=1 ./lab plan
git diff --stat 5cb47f3137630e5d8a129e22169b3677ef59dad1 -- src configs scripts lab tests docs pyproject.toml
```

The earlier run reported `fa8f4504…` and the published RQ2 release starts with `37e9d8b6…`. Check any original launch record for differences if available. The archive check via `RQ2_WORKDIR` concerns tree membership only. If the checkout and the data workspace have different availability, do each available check independently. Do not rerun RQ2. Keep credentials out of the returned notes.

## Return and recovery

| Exit | Files in WORK | Action |
|---|---|---|
| 0 | `rq3-COMPLETE.zip` and `rq3-COMPLETE.zip.sha256` | Return these two files privately to Jinghan. |
| 3 | `rq3-REVIEW.zip` and its `.sha256` | Return the diagnostic pair with the failed stage. A scientific REVIEW stops the study. |
| 130 | `rq3-INTERRUPTED.zip` and its `.sha256` when shutdown allows | After the original job ends, resume the same command in the same directory. |

Use the pair for the latest reported outcome. Verify from inside `WORK` with `sha256sum -c rq3-COMPLETE.zip.sha256`, substituting the diagnostic filename when appropriate. The controller also checks the exact archive member list and its internal `SHA256SUMS`. Keep the workspace private on the server. Only return the ZIP and matching digest.

For scheduler preemption or machine interruption, use the same release, CUDA environment, GPU model and path. A forced kill may leave no diagnostic ZIP. The same command will resume. A completed calibration REVIEW remains closed on restart. Resolve access, storage or environment issues without editing seeds, model revisions, thresholds, manifests or receipts. Command-line errors, locked or unrelated workspaces and disabled releases may exit before creating a ZIP.
