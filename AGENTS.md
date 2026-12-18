# CI-RASP

Use [CODEX_HANDOFF.md](CODEX_HANDOFF.md) for the frozen RQ2 lab run. On the allocated host, `./lab rq2 --workdir "$WORK" --approve-rq2` runs preflight and W/V. Successful checks release A/B and independent scoring. A scientific stop goes back to Jinghan for review. End after the return bundle. O and RQ3 remain out of scope.

Keep the checkout, thresholds, seeds and budgets fixed. Use `./lab check` for offline code checks. Keep data, checkpoints, logs and approvals outside Git. Resume a scheduler interruption with the original command, environment and paths.
