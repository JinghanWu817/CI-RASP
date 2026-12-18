"""One reproducible two-stage job. The caller owns authorization and job locking."""

from dataclasses import asdict, dataclass, fields
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from ..formats import FORMATS
from .batches import Bank, seed_for
from .network import Arm, candidate_scores, head_init, losses, order_loss
from .inference import evaluate
from .controls import matched_controls
from .persistence import Resume, digest, load, save, write_json


@dataclass(frozen=True)
class Settings:
    warm_peak: float = 3e-4
    joint_peak: float = 1.5e-4
    lr_floor: float = 3e-5
    warmup: int = 500
    decay_start: int = 12000
    joint_wd: float = 0.1
    gate_every: int = 1000
    gate_rate: float = 0.95
    gate_patience: int = 2
    log_every: int = 250
    resume_every: int = 1000
    microbatch: int = 64

    def __post_init__(self):
        if self.microbatch not in range(8, 65, 8):
            raise ValueError("microbatch must be an 8-question multiple between 8 and 64")
        if (
            min(
                self.gate_every, self.gate_patience, self.log_every, self.resume_every, self.warmup
            )
            < 1
        ):
            raise ValueError("All training intervals must be positive")
        if not (
            0 < self.lr_floor <= min(self.warm_peak, self.joint_peak)
            and 0 < self.gate_rate <= 1
            and self.joint_wd >= 0
            and self.decay_start >= self.warmup
        ):
            raise ValueError("Invalid training settings")


def rate(cfg, step, cap, warm):
    if not 1 <= step <= cap:
        raise ValueError("Invalid learning rate cursor")
    peak = cfg.warm_peak if warm else cfg.joint_peak
    if step <= cfg.warmup:
        return peak * step / cfg.warmup
    start = cfg.decay_start if warm else cfg.warmup
    if step <= start:
        return peak
    cosine = 0.5 * (1 + math.cos(math.pi * (step - start) / (cap - start)))
    return cfg.lr_floor + (peak - cfg.lr_floor) * cosine


def is_snapshot(step, cap, mixed):
    return step in {0, cap} or (
        step % 16000 == 0 if mixed else step in {250, 500, 1000} or step % 2000 == 0
    )


def optimizer(net, head, wd, lr):
    params = list(net.parameters()) + ([] if head is None else list(head.parameters()))
    groups = [
        dict(
            params=[p for p in params if (p.ndim > 1) == matrix],
            weight_decay=wd if matrix else 0.0,
        )
        for matrix in (True, False)
    ]
    return (
        torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=params[0].is_cuda),
        params,
    )


def loss_and_stats(net, head, b, warm):
    if warm:
        scores = candidate_scores(net.base, b.x, b.q, b.length, b.pos)
        loss = F.cross_entropy(scores.flatten(0, 1), b.st.flatten())
        ok = scores.detach().argmax(-1) == b.st
        stats = dict(
            binding=loss.detach(),
            src=ok[:, 0].float().mean(),
            dst=ok[:, 1].float().mean(),
            bind=ok.all(-1).float().mean(),
        )
    else:
        pred = net(b.x, b.q, b.length, b.pos)
        ci, binding = losses(pred, b.y, b.st)
        order = ci.new_zeros(())
        if head is not None:
            labels = torch.where(b.st[..., 0] < b.st[..., 1], 0, 2 - b.y)
            order = order_loss(head, pred, labels)
        loss = ci + binding + order
        ok = pred[2].detach().argmax(-1).transpose(1, 2) == b.st
        stats = dict(
            ci=ci.detach(),
            binding=binding.detach(),
            order=order.detach(),
            acc=(pred[0].detach().argmax(-1) == b.y).float().mean(),
            bind=ok.all(-1).float().mean(),
        )
    return loss, stats


def update(net, head, opt, params, batches, warm, lr):
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    stats = {}
    count = 0
    tokens = 0
    for b in batches:
        n = b.y.numel()
        count += n
        tokens = tokens + b.length.sum() * (n // len(b.length))
        loss, metrics = loss_and_stats(net, head, b, warm)
        (loss * (n / 64)).backward()
        for key, v in metrics.items():
            stats[key] = stats.get(key, 0) + v * (n / 64)
    if count != 64:
        raise ValueError("Incomplete logical batch")
    stats["tokens"] = tokens
    stats["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    opt.step()
    return stats


def _configure(device):
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("RQ2 requires float32")
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats(device)


def _identity(job, cfg):
    info = json.dumps([job, asdict(cfg)], sort_keys=True, default=str)
    return sha256(info.encode()).hexdigest()


def _restore_decoder(net, job, stage1, identity, metadata, recovered):
    """Recover from the latest joint state before considering a fresh ablation."""
    warm_source = job.get("warm_start")
    gate = {}
    if warm_source and recovered is None:
        source = load(Path(warm_source), job.get("warm_sha256"))
        if source["kind"] != "stage1" or any(source[k] != v for k, v in metadata.items()):
            raise ValueError("Warm-start identity mismatch")
        net.base.load_state_dict(source["model"])
        gate = source["gate"]
        save(stage1, dict(source, parent=source["identity"], identity=identity))
    if recovered:
        gate = recovered["gate"]
        net.base.load_state_dict(recovered["model"])
        if recovered.get("stage1_sha256") and digest(stage1) != recovered["stage1_sha256"]:
            raise ValueError("Stage-1 checkpoint changed during resume")
    return gate


def run_job(job: dict, sets: dict, output: Path, device: str, config: dict) -> dict:
    """Run one already approved job. The signature must bind source and data hashes."""
    cfg = Settings(**{k: config[k] for k in (f.name for f in fields(Settings)) if k in config})
    if not job["signature"] or not job["id"] or job["joint_steps"] < 0 or job["wd"] < 0:
        raise ValueError("Invalid job")
    warm_source = job.get("warm_start")
    if job.get("phase") == "O" and not warm_source:
        raise ValueError("Order ablation requires a paired warm-start")
    if not warm_source and job["warm_steps"] <= 0:
        raise ValueError("Missing warm-up")
    if warm_source and (job["order"] or not job["joint_steps"]):
        raise ValueError("Stage 1 reuse allowed only for order ablation")
    _configure(device)
    start = time.monotonic()
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    identity = _identity(job, cfg)
    marker = output / "worker.json"
    if marker.exists():
        if json.loads(marker.read_text())["identity"] != identity:
            raise ValueError("Mismatched job or inputs")
    else:
        write_json(marker, dict(identity=identity, id=job["id"], config=asdict(cfg)))
    resume = Resume(output, identity)
    recovered = resume.restore()
    elapsed = recovered["elapsed"] if recovered else 0.0

    def clock():
        return elapsed + time.monotonic() - start

    def log(payload):
        peak = (
            torch.cuda.max_memory_allocated(device) / 2**20
            if torch.device(device).type == "cuda"
            else 0.0
        )
        line = json.dumps(dict(payload, seconds=clock(), peak_mib=peak), allow_nan=False)
        with (output / "train.jsonl").open("a", encoding="utf8") as fp:
            print(line, file=fp)
        print(line, flush=True)

    mixed = job["fmt"] == "mix"
    fmts = FORMATS if mixed else (job["fmt"],)
    seed = job["seed"]
    metadata = dict(seed=seed, depth=job["depth"], pe=job["pe"], formats=list(fmts), wd=job["wd"])
    net = Arm(seed, job["depth"], job["pe"]).to(device)
    stage1 = output / "stage1.pt"
    log(dict(event="start", job=job["id"], resuming=bool(recovered)))
    train = Bank(sets["train"], fmts, device, sets["alternate"] if job["joint_steps"] else None)
    dev = Bank(sets["dev"], fmts, device)
    if job["joint_steps"]:
        dev4 = Bank(sets["dev4"], fmts, device)
        fresh = Bank(sets["fresh"], fmts, device)

    def frame(t):
        cap = job["joint_steps"]
        if is_snapshot(t, cap, mixed):
            save(
                output / "snapshots" / f"{t:06d}.pt",
                dict(
                    kind="decoder",
                    model=net.base.state_dict(),
                    step=t,
                    identity=identity,
                    **metadata,
                ),
            )
        full = t % 8000 == 0 or t == cap
        stats = dict(
            step=t,
            matched_full=full,
            matched=evaluate(net, dev, limit=None if full else 160, detailed=t == cap),
            dev4=evaluate(net, dev4),
        )
        if t == cap:
            stats["controls"] = {}
            for fmt, result in stats["matched"].items():
                stats["controls"][fmt] = matched_controls(sets["dev"], result.pop("pred"))
                result.pop("tree_j")
                result.pop("endpoint_hits")
        if not mixed or t % 4000 == 0 or t == cap:
            stats["fresh"] = evaluate(net, fresh)
        write_json(output / "frames" / f"{t:06d}.json", stats)
        log(dict(event="frame", step=t, dev4_J={k: v["J"] for k, v in stats["dev4"].items()}))

    gate = _restore_decoder(net, job, stage1, identity, metadata, recovered)
    token_totals = recovered["token_totals"] if recovered else {"1": 0, "2": 0}
    first_stage = recovered["stage"] if recovered else (2 if warm_source else 1)
    for stage in range(first_stage, 3):
        warm = stage == 1
        cap = job["warm_steps"] if warm else job["joint_steps"]
        if cap == 0:
            break
        head = None if warm or not job["order"] else head_init(seed_for(seed, "order")).to(device)
        opt, params = optimizer(
            net, head, job["wd"] if warm else cfg.joint_wd, rate(cfg, 1, cap, warm)
        )
        step0 = 0
        streak = 0
        if recovered and recovered["stage"] == stage:
            step0 = recovered["step"]
            streak = recovered["streak"]
            opt.load_state_dict(recovered["optimizer"])
            if head is not None:
                head.load_state_dict(recovered["head"])
        if warm and gate:
            continue
        if not warm and step0 == 0:
            frame(0)
        warm_digest = None if warm else digest(stage1)
        running = {}
        count = 0
        for t in range(step0 + 1, cap + 1):
            lr = rate(cfg, t, cap, warm)
            stats = update(
                net, head, opt, params, train.batches(t, seed, warm, cfg.microbatch), warm, lr
            )
            count += 1
            for key, val in stats.items():
                running[key] = running.get(key, 0) + val
            if (
                t in (1, 100, 200, cap)
                or t % cfg.log_every == 0
                or t % cfg.resume_every == 0
                or (warm and t % cfg.gate_every == 0)
            ):
                token_totals[str(stage)] += int(running.pop("tokens").item())
                means = {k: v.item() / count for k, v in running.items()}
                log(
                    dict(
                        event="train",
                        stage=stage,
                        step=t,
                        lr=lr,
                        n=count,
                        order_sha256=train.digest,
                        stage_examples=64 * t,
                        stage_tokens=token_totals[str(stage)],
                        stage_padding=64 * t * train.x.size(1) - token_totals[str(stage)],
                        **means,
                    )
                )
                running = {}
                count = 0
            if warm and (t % cfg.gate_every == 0 or t == cap):
                rates = evaluate(net, dev, binding_only=True)
                minimum = min(r["bind"] for r in rates.values())
                streak = streak + 1 if minimum >= cfg.gate_rate else 0
                passed = streak >= cfg.gate_patience
                record = dict(step=t, formats=rates, minimum=minimum, streak=streak, passed=passed)
                write_json(output / "gates" / f"{t:06d}.json", record)
                log(dict(event="gate", step=t, minimum=minimum, streak=streak))
                if passed or t == cap:
                    status = "PASS" if passed else "BELOW_GATE_24K"
                    gate = dict(
                        gate_step=t,
                        gate_status=status,
                        gate_min=minimum,
                        gate_rates={k: v["bind"] for k, v in rates.items()},
                    )
                    warm_digest = save(
                        stage1,
                        dict(
                            kind="stage1",
                            model=net.base.state_dict(),
                            gate=gate,
                            identity=identity,
                            **metadata,
                        ),
                    )
            if not warm and (t % 2000 == 0 or (not mixed and t in (250, 500, 1000)) or t == cap):
                frame(t)
            if t % cfg.resume_every == 0 or t == cap or (warm and gate):
                resume.commit(
                    stage,
                    t,
                    model=net.base.state_dict(),
                    optimizer=opt.state_dict(),
                    head=None if head is None else head.state_dict(),
                    gate=gate,
                    streak=streak,
                    stage1_sha256=warm_digest,
                    elapsed=clock(),
                    token_totals=token_totals,
                )
            if warm and gate:
                break
    summary = dict(
        job=job["id"],
        identity=identity,
        joint_steps=job["joint_steps"],
        stage1_sha256=digest(stage1),
        wall_seconds=clock(),
        token_totals=token_totals,
        **gate,
    )
    log(dict(event="done", **summary))
    return summary
