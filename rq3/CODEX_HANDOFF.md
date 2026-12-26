# RQ3 lab handoff · rq3-32k-prior

Continue the 32k study from its sealed calibration. The prior run stopped before evaluation. The current [protocol](PROTOCOL.md) keeps the original REVIEW and rechecks every receipt. The tree-free baseline gets a separate channel diagnostic. An invalid output stays invalid. The formal task, scoring, seeds, hypotheses and 32,768-token cap are unchanged.

## Before booking GPUs

Check for an active RQ3 job or previous formal evaluation. Avoid duplicate submissions. Use a fresh checkout of `rq3-32k-prior`. Verify its commit against the handoff, then use the same Python environment as the previous run. Keep the original Python minor version, NumPy, SciPy, tokenizers, Transformers, PyTorch, CUDA and vLLM. Keep the lab's `RQ2_WORKDIR` export for local exclusion verification.

The lab has three sibling directories. Set `BASE` to their absolute parent. The controller reads the model and NCBI asset path from the original run identity. No token or download is needed.

| Directory | Use |
|---|---|
| `run/` | Original assets and input digests, read-only |
| `run-32k-flex/` | Original 32k REVIEW, locks, inputs, smoke data and raw receipts, read-only |
| `run-32k-prior/` | New private workspace outside Git, at least 16 GiB free after import |

Use the following exports in both the CPU shell and scheduler job. Keep scheduler logs outside all three directories.

```sh
set -eu
BASE=$(realpath -e "${BASE:?Set BASE to the parent of run-32k-flex}")
export OLD="$BASE/run-32k-flex"
export WORK="$BASE/run-32k-prior"
unset RQ3_ASSET_WORKDIR HF_TOKEN HUGGING_FACE_HUB_TOKEN
```

Run the CPU checks in the new checkout. Check that the plan matches [rq3.sha256](rq3.sha256) and the handoff, with all four switches enabled.

```sh
./lab-rq3 plan
./lab check
./lab-rq3 check
./lab-rq3 audit --reuse-calibration "$OLD"
```

Expect 6,592 rows, 26 shards, 11 settings and eight revised PASS decisions. The old decision must be REVIEW. The sole exception in this archive is one invalid Granite 8B off answer in the NCBI tree-free baseline. The CPU command only prints an aggregate audit and never starts inference. If it fails, stop and give the operator a short sanitized failure summary. Do not attempt a fresh calibration.

## Automatic evaluation

Once the CPU checks pass, use one Linux node with **2, 3 or 4 identical 48 GB RTX 6000 Ada cards**. Two suffice. The original calibration used Ada, so this continuation requires Ada. Preserve the scheduler's GPU visibility and order. Run one controller in the same environment with the exports above.

```sh
./lab-rq3 run --reuse-calibration "$OLD" --workdir "$WORK" --approve-rq3
```

The command repeats the read-only checks, imports the verified evidence into the new workspace, validates the assigned GPUs and checks the snapshots. A change of GPU UUIDs or order triggers a synthetic preflight at the previous engine widths. It then runs all 156,400 formal requests, scores and packages results automatically. It never resamples calibration. The historical 6,592 requests remain in the study totals. The two reports are linked by source digests and separate decisions.

## Resuming and returning results

Keep the same release, environment, paths and GPU family. After preemption or exit 75, first confirm the previous controller has exited, then repeat the launch command in the new allocation. The default uses all assigned GPUs. Optional scaling instructions are in [RUNTIME.md](RUNTIME.md). A complete job only rechecks its archive.

| Exit | Expected output | Action |
|---|---|---|
| 0 | `rq3-COMPLETE.zip` and matching checksum | Verify and return the pair privately. |
| 3 | `rq3-REVIEW.zip` and matching checksum | Stop and return the diagnostic pair with the stage. |
| 75 or 130 | `rq3-INTERRUPTED.zip` when shutdown permits | Resume after the allocation ends. |

From `WORK`, run `sha256sum -c rq3-COMPLETE.zip.sha256` or substitute the REVIEW checksum. The controller also verifies the internal manifest. Errors before entering the controller can leave no ZIP. Keep datasets, raw receipts, individual outputs, scheduler logs and all workspaces on the server. Return only the verified pair and a short aggregate status to the lab operator.
