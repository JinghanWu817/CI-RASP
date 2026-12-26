# RQ3 runtime checks

## The lab command

See [CODEX_HANDOFF.md](CODEX_HANDOFF.md) for the operator checklist. The current release is `rq3-32k-prior`. Use the original Python environment, including the Python minor version for exact numeric replay. Keep the original assets and the entire `rq3-32k-flex` directory intact, including hidden files. The run identifier binds the new workspace to its source.

1. Before requesting GPUs, run `./lab-rq3 audit --reuse-calibration "$OLD"`. It needs the local files and package metadata, no GPU. The command takes shared source locks, checks for prior evaluation, verifies the pinned REVIEW archive, both manifests, shard membership and hashes, seeds and every templated calibration input. It compares technical metrics in the original summation order with the sealed decision and the returned ZIP. Only then does it apply the amended gate to all settings. It writes nothing to either workspace.
2. Inside the allocation run `./lab-rq3 run --reuse-calibration "$OLD" --workdir "$WORK" --approve-rq3`. The controller repeats the audit, copies the verified inputs and receipts, and binds new manifests to the new release. The original decision, new decision and digest trail are in `readjudication.json` and the aggregate return. The source keeps the original REVIEW. Full tensor verification occurs before inference. The controller never regenerates a missing source receipt.
3. The original card family and software stack must match. Reuse the verified smoke grid if the ordered UUIDs match. A different Ada allocation gets a fresh synthetic grid at the original widths under the new workspace. After preflight and the eight positive decisions, evaluation starts automatically.

The approval flag and all four study switches are required. Commands `plan`, `audit` and `run` recompute the RQ2 release and compare the RQ3 fingerprint with [rq3.sha256](rq3.sha256). This fingerprint covers the RQ2 dependency, launcher, study JSON files, exclusions checksum, PROTOCOL.md and top-level Python modules except the four appendix-only modules. Git identifies the full checkout, including tests and operator notes. The command owns an exclusive lock in an absolute, private directory outside the repository. It binds progress to the release fingerprint, directory, package versions and GPU family. The [pinned assets](upstream.json) and [historical exclusions](EXCLUSIONS.md) are part of that fingerprint.

### Independent runs and asset checks

A separate replication from scratch requires explicit `--fresh-calibration` in place of `--reuse-calibration "$OLD"`. This mode is outside the current lab handoff.

- For fresh calibration the optional `RQ3_ASSET_WORKDIR` points to a separate, read-only earlier run. The controller verifies the earlier registry, archive and pinned assets, then checks hashes of newly generated inputs against any previous input manifest. A missing manifest in a marked prepared run stops this check. Use a fresh work path for the new calibration and all subsequent phases.
- On a cold start, preflight resolves every assigned CUDA UUID through NVML, checks the installed CUDA and vLLM versions and inspects the engine signatures for `language_model_only`. It checks repository access and the exact revision inventory for all eight Hugging Face repositories. The preflight summary records `hub_auth` (anonymous, token or local) and `hub_access` by repository. Free space must cover remaining files and 64 GiB of headroom. The operator should plan for 600 GB or more. Network latency and cold imports determine the time for these checks.
- The bootstrap client uses HTTPS for the pinned assets. Only Hugging Face receives the access token. It checks tokenizer files against the offline audit, weight shards against the revision's LFS digests and index, and the NCBI archive against its pinned SHA-256. An interrupted asset transfer gets up to three retries after 1, 2 and 4 seconds. Each request resumes at the current .part byte count. A full HTTP 200 response replaces the partial file. An invalid Content-Range, an HTTP denial or a checksum mismatch stops the transfer. The client uses HF_TOKEN or, if blank, HUGGING_FACE_HUB_TOKEN. Without a nonempty token it omits the Authorization header. Public traffic shares [per-IP limits](https://huggingface.co/docs/hub/rate-limits). For HTTP 429, wait for the rate limit to reset before resuming the download. An explicit token is never silently discarded to bypass an access denial. The controller clears both names from its own environment on leaving the download stage, including on error. Model libraries remain offline.
- Completed downloads use the local registry on restart. New allocations recheck the runtime, UUIDs and 16 GiB of free space before GPU work. Private inputs, receipts and progress stay in `WORK`. Reused models and the NCBI archive stay in `RQ3_ASSET_WORKDIR`. The controller checks sealed phases, skips complete shards, and resumes partial shards under a lock. A completed evaluation can finish the report without another GPU launch. Original credentials are unnecessary after the registry is complete.
- Success and review packages contain status, aggregate technical metrics, structured stage events and an internal digest manifest. Only a complete package adds the two aggregate reports. The return ZIP excludes prompt lists, per-question receipts, raw logs, templates, model files, reasoning text, local paths and credentials. A returned ZIP has its own `.zip.sha256`. A hard kill may prevent publication until a restart.

## GPU allocations and optional scaling

Use one Linux node with 2, 3 or 4 matching 48 GB RTX 6000 Ada cards for this continuation. A separate study from scratch also supports RTX A6000. Assign all GPUs to one controller task and preserve the scheduler's CUDA-visible order. The controller uses all assigned GPUs by default. Keep any idle cards outside the grant out of the visible set. A two-card allocation suffices for all 11 settings.

| GPUs assigned | Granite 8B replicas per setting (TP1) | Other replicas per setting (TP2) | Capacity probes | Short inputs |
|---:|---:|---:|---:|---:|
| 2 | 2 | 1 | 13 | 104 |
| 3 | 3 | 1 | 15 | 120 |
| 4 | 4 | 2 | 26 | 208 |

Each complete synthetic grid checks the allocation above. Counts include two TP1 settings and nine TP2 settings. Each replica runs one capacity probe and eight short requests. Additional attempts count separately. For TP2, cards work in pairs and the third card stays idle.

Once `run.json` exists, a shell with access to the same checkout and absolute work path can set the physical concurrency target. No GPU is needed for this command.

```sh
./lab-rq3 scale --workdir "$WORK" --gpus 4
```

- The target persists across restarts. Values are `2`, `3`, `4` and `auto`. Use `./lab-rq3 scale --workdir "$WORK" --gpus auto` to clear a fixed target and return to the full allocation.
- With enough assigned and verified GPUs, the controller can apply changes during calibration or evaluation after completing a batch or both halves of a timed A/H pair. Reducing the target limits active workers. The scheduler still owns the allocation.
- A target beyond the grant requests a clean handover. The workers drain in-flight work and the controller exits with status `INTERRUPTED` and code 75. The operator must arrange the new grant. After the old job ends, rerun the identical launch command in the same directory and environment on enough cards of the same model. Alternatively, clear the target to resume on the current grant. Only request a handover when ready to switch.
- When the visible UUIDs or their order change, the controller verifies a synthetic grid for that allocation at the engine widths established for the study. Completed study work is checked against the original manifests before reuse.

## Synthetic GPU preflight

The automatic controller runs the synthetic check before preparing study inputs. For a separately authorized standalone diagnostic, the following legacy entry point runs the same synthetic fixtures and returns immediately. It cannot start the study.

```sh
./lab-rq3 plan
./lab-rq3 smoke --workdir "$NEW_SMOKE_DIR" --approval "$SMOKE_APPROVAL"
```

Use an absolute, new private directory outside Git and the model snapshots. Use an absolute external approval path. The JSON record has exactly six fields. Set `stage` to `"smoke"`, `approved` and `license_reviewed` to true, `workdir` to the resolved new path, and `study` to the current `fingerprint` from the plan. The sixth field `models` is the eight-entry snapshot registry checked by `workflow.check_registry`. Each entry contains `repo`, 40-hex `revision`, absolute local `path`, `license`, integer `width` and `sha256` from `workflow.snapshot`.

The check runs one batch of eight synthetic prompts per replica for each of 11 settings. All prompts use a fixed eight-node tree and a 128-token output cap. Four use anonymous identifiers and four use synthetic escaped names including embedded IDs, shared prefixes, spaces, punctuation and Unicode. Replicas alternate which four formats get the escaped view. The fixture never opens the NCBI archive. The run saves technical diagnostics in `smoke.json` and per-replica files. It never writes answers or reasoning text. Each replica also runs one synthetic capacity probe. The reserved context is the larger of the longest synthetic input and the previous maximum templated input (2,139), plus 32,768. The probe fills all but eight positions with synthetic input and generates eight tokens. This exercises a long context, without establishing sustained long-generation throughput.

Only a recognized GPU or KV memory shortage in the initial smoke permits halving `max_num_seqs` and retesting all replicas and modes of that checkpoint. Record the shared successful width and reuse it during calibration, evaluation and allocation changes. At width one, continued failure stops the job. The scientific output budget stays fixed. If an engine worker emits only a generic initialization failure, retain the scheduler logs and review the failure.

### Allocation checklist

- Check CUDA-visible order against the UUIDs in the replica reports. NVML tracks maximum used GiB on any assigned card.
- Verify local model hashes, native chat templates, mode switches and stop IDs. Use BF16, disabled prefix caching and no remote code. For the five vision-capable snapshots with `vision_config`, check vLLM support for [`language_model_only=True`](https://docs.vllm.ai/en/latest/configuration/engine_args/#--language-model-only) and confirm that visual profiling is skipped.
- Check the replica counts in the allocation table above. Inspect load and generation peaks, batch time, timing sources, output counts, truncations, parse rates and thinking-channel diagnostics. Expect eight verified inputs per replica. Inspect any missing channels and short-cap truncations individually.
- The automatic smoke gate checks the complete allocation-specific roster, verified inputs, CUDA/NVML mapping, positive timings, in-range load and generation memory peaks, expected channels and effective language-only settings. A counted open thought at the short cap is allowed. A REVIEW stops further study work.
- A partially completed automatic smoke reuses signed replica files for the same ordered UUIDs. A standalone smoke retry still uses a fresh directory and matching approval.

## B1 input and schedule

1. The controller loads the verified shape registry, prepares inputs in a private staging directory, checks the archive and its two tables, and atomically publishes the complete study directory. Root lists and any prespecified quota shrinkage appear in `study/taxonomy.json`. The technical return file summarizes height coverage.
2. Reserve context for the longest actual templated prompt across **both splits and all modes of the same checkpoint**, plus the chosen output cap. Preparation requires the largest actual input plus 32,768 to fit both the text configuration and the probed context on the automatic path. No truncation or per-format exclusions are permitted. The configured context limit does not establish VRAM sufficiency. Confirm maximum-length KV capacity, engine batch splitting and peak memory in calibration.
3. Each setting receives 320 natural and 160 paired calibration requests. Four independent taxonomic trees add 400 requests to each external off setting and 256 to each external on setting, including 16 prior-only requests per external off. These rows are never scored as evaluation data.
4. Evaluation schedules eight off settings, three natural on settings, three extra on settings, then the two external backbones in both modes. For each on setting, 38 matched timing pairs cover the 950 additional trees. Each pair contains 100 questions in identical order for A and H. The original `rq3-32k` logical shards stay fixed at four for Granite 8B and two for every other model. Each pair goes to `(batch - 1) % logical_shards`. First format alternates within each logical shard, with 19 A-first and 19 H-first globally. Changing the number of physical replicas leaves the shard files, request order within each shard, seeds and timing pairs intact. Interrupted, retried or cross-session pairs are omitted from the timing comparison only.
5. The single command advances only after each gate passes. Standalone phase commands still use their individual approvals. See the phase table in [README.md](README.md). Reports keep H1, H2-N, H4 and external transfer separate. Aggregate NCBI timing is a descriptive amortized charge. Only the matched A/H batches measure a controlled time contrast.

## Decoding and calibration

For Qwen3.6, keep temperature 1.0, top-p 0.95, top-k 20 and presence penalty 1.5 across both modes. The primary comparison changes representation within a setting. The secondary mode contrast holds the sampler fixed so changes in accuracy and cost can be interpreted at a common operating point. This comparison does not estimate the best separately tuned performance of either mode. Qwen3.8 has only an off setting and uses 0.7 and 0.8.

Calibration uses no answer key. Each checkpoint runs once at 32,768 output tokens across its modes, with natural early stopping. The eight technical decisions are collected before launching evaluation. Missing or inconsistent receipts, an early length stop, unavailable thinking counts, unexpected channels outside the narrow prior exception below or a tree panel made entirely of unparseable ordinary stops with no recognized refusals require review. Whitespace-only closed thoughts count as zero. Nonempty ambiguous token boundaries remain unknown.

The parser accepts a normal stop and exactly Yes or No after trimming. Flag any truncation, high output p99, tree parse rate below 95% or any tree format below 90% as diagnostics. Record the 16 tree-free prior prompts per external off setting separately. These rates and refusals do not trigger an automatic repeat or block evaluation. For either external off setting, an intact, normally stopped, nonempty prior-only completion with an unexpected marker, no refusal, no answer and no thought count or offset remains invalid and fully charged. Keep its channel warning and denominator. No tree, thinking or smoke check gets this exception. For on settings, `missing_thought_count` counts received replies without a measurable thought length, including unexpected channels. Missing receipts are counted separately.

Charge all generated tokens. Length stops score zero even if the text resembles an answer. Normal stops at the budget edge are eligible. Shorter deadlines of 4,096, 8,192 and 16,384 refer to the same recorded trajectory. See [PROTOCOL.md](PROTOCOL.md) for H2-N and H4 tail scenarios, missing-receipt bounds and confidence intervals.

## Receipts and timing

Each shard records individual results. Retry technical aborts and errors with the original seed, up to three attempts including interruptions. Repetition is a terminal invalid completion with its generated cost. A prompt identity or receipt-chain mismatch blocks reuse. After a technical interruption, resume the same study phase in its original directory. Reports publish atomically per file and only reuse byte-identical output.

`latency_seconds` and `ttft` summarize available request metrics. Missing timing stays missing. `batch_wall_seconds` sums generation batch wall times across replicas including measured retries. `throughput_per_second` divides the completion count by this sum and describes service per replica. Use `latest_invocation_seconds` for the latest controller invocation including loading and concurrency. Never infer request latency from batch time divided by batch size.
