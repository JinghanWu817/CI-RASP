"""The RQ3 entry point is independent of the frozen lab controller."""

import argparse
import json
from pathlib import Path

from .models import plan
from .workflow import authorize, fingerprint, prepare


def main():
    parser = argparse.ArgumentParser(prog="./lab-rq3", allow_abbrev=False)
    parser.add_argument(
        "stage",
        choices=(
            "plan",
            "audit",
            "run",
            "scale",
            "smoke",
            "prepare",
            "calibrate",
            "evaluate",
            "report",
        ),
    )
    parser.add_argument("--gpus", choices=("2", "3", "4", "auto"), help="Target for scale")
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--approval", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--reuse-calibration", type=Path, metavar="OLD")
    source.add_argument("--fresh-calibration", action="store_true")
    parser.add_argument(
        "--approve-rq3",
        action="store_true",
        help="Authorize the entire frozen B1 run on this allocation",
    )
    args = parser.parse_args()
    if (args.stage == "scale") != (args.gpus is not None):
        parser.error("Use --gpus with scale only")
    if args.stage != "run" and args.approve_rq3:
        parser.error("--approve-rq3 applies only to run")
    if args.stage in ("run", "audit", "scale") and args.approval:
        parser.error("A phase file does not apply to run, audit or scale")
    if args.stage != "run" and args.fresh_calibration:
        parser.error("Use --fresh-calibration with run only")
    if args.stage not in ("audit", "run") and args.reuse_calibration:
        parser.error("Use --reuse-calibration with audit or run")
    if args.stage in ("audit", "run") and not (args.reuse_calibration or args.fresh_calibration):
        parser.error("Specify --reuse-calibration OLD or explicitly request a fresh run")
    try:
        if args.stage == "audit":
            from . import recheck

            if args.workdir:
                parser.error("audit is read-only and has no destination")
            fingerprint()
            with recheck.locked(args.reuse_calibration):
                result = recheck.audit(args.reuse_calibration)
            print(json.dumps(result.summary, indent=2))
            return
        if args.stage == "plan":
            from . import upstream, exclusions, delivery, recheck

            print(
                json.dumps(
                    dict(
                        plan(),
                        fingerprint=fingerprint(),
                        reuse_calibration=recheck.plan(),
                        stages=delivery.STAGES,
                        exclusions=exclusions.verify(),
                        revisions={k: v["revision"] for k, v in upstream.pins().items()},
                    ),
                    indent=2,
                )
            )
            return
        if args.workdir is None:
            parser.error("Specify --workdir")
        if args.stage == "scale":
            from .scaling import request

            request(args.workdir, "auto" if args.gpus == "auto" else int(args.gpus))
            return
        if args.stage == "run":
            from .automatic import run as run_pipeline
            from .scaling import HANDOVER

            outcome = run_pipeline(
                args.workdir, approved=args.approve_rq3, reuse=args.reuse_calibration
            )
            if outcome == "HANDOVER":
                raise SystemExit(HANDOVER)
            if outcome != "COMPLETE":
                raise SystemExit(130 if outcome == "INTERRUPTED" else 3)
            return
        if args.stage == "smoke":
            from .smoke import run

            run(args.workdir, args.approval)
            return
        auth = authorize(args.stage, args.workdir, args.approval)
        if args.stage == "prepare":
            prepare(args.workdir, auth)
        else:
            from .controller import report, run

            if args.stage == "report":
                report(args.workdir)
            else:
                run(args.workdir, calibration=args.stage == "calibrate")
    except (PermissionError, ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
