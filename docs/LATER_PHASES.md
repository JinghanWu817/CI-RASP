# After RQ2

The [frozen RQ2 command](../CODEX_HANDOFF.md) owns development, conditional A/B training and independent scoring. A `REVIEW` or `STOPPED` result needs investigation before any new study. The `COMPLETE` archive closes RQ2 for analysis.

Keep `rq2-dev`, `rq2-main` and `rq2-score` on the lab host. The independent scoring receipt in `rq2-score/complete.json` records the parent training receipt and the hashes of the independent scores and shape registry.

RQ3, any optional order-loss ablation and additional training require separate instructions. The [RQ3 plan](LLM.md) describes proposed models and metrics. `./lab rq3 plan` is a local inventory and makes no requests.
