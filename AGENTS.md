# CI-RASP

The frozen RQ2 release is `rq2-frozen`. See [CODEX_HANDOFF.md](CODEX_HANDOFF.md) for the four-GPU lab run. Use `./lab check` and `./lab plan` for offline inspection.

After explicit full-run authorization, the controller handles preflight, all P/A/B jobs, training audit, independent scoring and the return archive. Record weak binding and keep all ten seeds. Resume with the same release, GPU model, environment and work directory. Keep the study workspace separate from earlier runs. Return aggregate reports privately. RQ3 requires separate authorization.
