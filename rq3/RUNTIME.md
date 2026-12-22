# RQ3 runtime checks

## The lab command

See [CODEX_HANDOFF.md](CODEX_HANDOFF.md) for the operator checklist. For an authorized `rq3-frozen` run, use `./lab-rq3 run --workdir "$WORK" --approve-rq3` once. The approval flag and all four study switches are required. Both `plan` and `run` recompute the RQ2 release and compare the RQ3 fingerprint with [rq3.sha256](rq3.sha256). This fingerprint covers the RQ2 dependency, launcher, study JSON files, exclusions checksum, PROTOCOL.md and top-level Python modules except the four appendix-only modules. Git identifies the full checkout, including tests and operator notes. The command owns an exclusive lock in an absolute, private directory outside the repository. It binds progress to the release fingerprint, directory, package versions and GPU family. The [pinned assets](upstream.json) and [historical exclusions](EXCLUSIONS.md) are part of that fingerprint.

- Before any weight download or model launch, preflight resolves all four CUDA UUIDs through NVML, checks the installed CUDA and vLLM versions and inspects the engine signatures for `language_model_only`. It queries Hugging Face for the three access grants and eight exact inventories in parallel. Free space must cover remaining files and 64 GiB of headroom. The operator should plan for 600 GB or more. Network latency and cold imports determine the time for these checks.
- The bootstrap client uses HTTPS for the pinned assets. Only Hugging Face receives the access token. It checks tokenizer files against the offline audit, weight shards against the revision's LFS digests and index, and the NCBI archive against its pinned SHA-256. An interrupted asset transfer gets up to three retries after 1, 2 and 4 seconds. Each request resumes at the current .part byte count. A full HTTP 200 response replaces the partial file. An invalid Content-Range, an HTTP denial or a checksum mismatch stops the transfer. The client reads HF_TOKEN first and falls back to HUGGING_FACE_HUB_TOKEN. The controller clears both names from its own environment on leaving the download stage, including on error. Model libraries remain offline.
- Completed downloads use the local registry on restart. New allocations recheck the runtime, UUIDs and 16 GiB of free space before GPU work. Models, private inputs, receipts and progress stay in `WORK`. The controller checks sealed phases, skips complete shards, and resumes partial shards under a lock. A completed evaluation can finish the report without another GPU launch. Original credentials are unnecessary after the registry is complete.
- Success and review packages contain status, aggregate technical metrics, structured stage events and an internal digest manifest. Only a complete package adds the two aggregate reports. The return ZIP excludes prompt lists, per-question receipts, raw logs, templates, model files, reasoning text, local paths and credentials. A returned ZIP has its own `.zip.sha256`. A hard kill may prevent publication until a restart.

## Synthetic GPU preflight

The automatic controller runs the synthetic check before preparing study inputs. For a separately authorized standalone diagnostic, the following legacy entry point runs the same synthetic fixtures and returns immediately. It cannot start the study.

```sh
./lab-rq3 plan
./lab-rq3 smoke --workdir "$NEW_SMOKE_DIR" --approval "$SMOKE_APPROVAL"
```

Use an absolute, new private directory outside Git and the model snapshots. Use an absolute external approval path. The JSON record has exactly six fields. Set `stage` to `"smoke"`, `approved` and `license_reviewed` to true, `workdir` to the resolved new path, and `study` to the current `fingerprint` from the plan. The sixth field `models` is the eight-entry snapshot registry checked by `workflow.check_registry`. Each entry contains `repo`, 40-hex `revision`, absolute local `path`, `license`, integer `width` and `sha256` from `workflow.snapshot`.

The check runs one batch of eight synthetic prompts per replica for each of 11 settings. All prompts use a fixed eight-node tree and a 128-token output cap. Four use anonymous identifiers and four use synthetic escaped names including embedded IDs, shared prefixes, spaces, punctuation and Unicode. Replicas alternate which four formats get the escaped view. The fixture never opens the NCBI archive. The run saves technical diagnostics in `smoke.json` and per-replica files. It never writes answers or reasoning text. A short preflight tests loading and one generation call. Full-context memory and answer quality require separate checks.

### Four-card checklist

- Allocate one node with four identical 48 GB RTX 6000 Ada cards or four identical 48 GB RTX A6000 cards. Check CUDA-visible order against the UUIDs in the replica reports. NVML tracks maximum used GiB on any assigned card.
- Verify local model hashes, native chat templates, mode switches and stop IDs. Use BF16, disabled prefix caching and no remote code. For the five vision-capable snapshots with `vision_config`, check vLLM support for [`language_model_only=True`](https://docs.vllm.ai/en/latest/configuration/engine_args/#--language-model-only) and confirm that visual profiling is skipped.
- Check four TP1 replicas for Granite 8B and two TP2 replicas for each other weight. Inspect load and generation peaks, batch time, timing sources, output counts, truncations, parse rates and thinking-channel diagnostics. Expect eight verified inputs per replica. Inspect any missing channels and short-cap truncations individually.
- The automatic smoke gate checks the full 26-replica roster, 208 verified inputs, CUDA/NVML mapping, positive timings, in-range load and generation memory peaks, expected channels and effective language-only settings. A counted open thought at the short cap is allowed. Any REVIEW stops before panel preparation.
- A partially completed automatic smoke reuses signed replica files for the same UUID set. A changed allocation starts a fresh synthetic grid. A standalone smoke retry still uses a fresh directory and matching approval.

## B1 input and schedule

1. The controller loads the verified shape registry, prepares inputs in a private staging directory, checks the archive and its two tables, and atomically publishes the complete study directory. Root lists and any prespecified quota shrinkage appear in `study/taxonomy.json`. The technical return file summarizes height coverage.
2. Reserve context for the longest actual templated prompt across **both splits and all modes of the same checkpoint**, plus the chosen output cap. Preparation requires that even 8,192 generated tokens would fit the text config. No truncation or per-format exclusions are permitted. The configured context limit does not establish VRAM sufficiency. Confirm maximum-length KV capacity, engine batch splitting and peak memory in calibration.
3. Each setting receives 320 natural and 160 paired calibration requests. Four independent taxonomic trees add 400 requests to each external off setting and 256 to each external on setting, including 16 prior-only requests per external off. These rows are never scored as evaluation data.
4. Evaluation schedules eight off settings, three natural on settings, three extra on settings, then the two external backbones in both modes. For each on setting, 38 matched timing pairs cover the 950 additional trees. Each pair contains 100 questions in identical order for A and H. Routing uses the batch number modulo the replica count. First format alternates within each replica, with 19 A-first and 19 H-first globally. Interrupted, retried or cross-session pairs are omitted from the timing comparison only.
5. The single command advances only after each gate passes. Standalone phase commands still use their individual approvals. See the phase table in [README.md](README.md). Reports keep H1, H2-N, H4 and external transfer separate. Aggregate NCBI timing is a descriptive amortized charge. Only the matched A/H batches measure a controlled time contrast.

## Decoding and calibration

For Qwen3.6, keep temperature 1.0, top-p 0.95, top-k 20 and presence penalty 1.5 across both modes. The primary comparison changes representation within a setting. The secondary mode contrast holds the sampler fixed so changes in accuracy and cost can be interpreted at a common operating point. This comparison does not estimate the best separately tuned performance of either mode. Qwen3.8 has only an off setting and uses 0.7 and 0.8.

Calibration uses no answer key in its decisions. Collect all eight checkpoint decisions before returning an overall review. Start at 4,096 output tokens per checkpoint. Any truncation or thinking-mode p99 output above 90% of the cap triggers one repeat at 8,192 across that checkpoint's modes. A repeated violation, missing receipt, unexpected channel or unavailable thinking count requires review. Closed whitespace-only thinking channels count as zero thinking tokens. A nonempty ambiguous token boundary stays unknown.

Require an exact final `Yes` or `No` after trimming whitespace in at least 95% of all scheduled tree prompts per setting and 90% per tree format within that setting. Invalid replies count against both rates. A valid but incorrect answer parses successfully. The separate 16 prior prompts per external off model have their own parse and explicit refusal rates. Neither affects the tree thresholds. Prior truncation, missing receipts and channel errors still enter technical checks. All eight checkpoints must pass on the same GPU family and CUDA environment before evaluation.

## Receipts and timing

Each shard records individual results. Retry technical aborts and errors with the original seed, up to three attempts including interruptions. Repetition is a terminal invalid completion with its generated cost. A prompt identity or receipt-chain mismatch blocks reuse. After a technical interruption, resume the same study phase in its original directory. Reports publish atomically per file and only reuse byte-identical output.

`latency_seconds` and `ttft` summarize available request metrics. Missing timing stays missing. `batch_wall_seconds` sums generation batch wall times across replicas including measured retries. `throughput_per_second` divides the completion count by this sum and describes service per replica. Use `latest_invocation_seconds` for the latest controller invocation including loading and concurrency. Never infer request latency from batch time divided by batch size.
