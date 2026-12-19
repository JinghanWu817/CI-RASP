# CI-RASP

The frozen RQ2 release is `rq2-v3.0.0`. See [CODEX_HANDOFF.md](CODEX_HANDOFF.md) for the four-GPU lab run. Use `./lab check` and `./lab plan` for offline inspection.

After explicit full-run authorization, the controller handles preflight, all P/A/B jobs, training audit, independent scoring and the return archive. Record weak binding and keep all six seeds. Resume with the same release, GPU model, environment and work directory. Preserve earlier release tags and their workspaces. Return aggregate reports privately. RQ3 requires separate authorization.
