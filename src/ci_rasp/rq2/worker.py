"""Train a fixed mixed prefix or one joint reader. The caller owns job locking."""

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
from .network import HEAD_WIDTH, WIDTH, Arm, candidate_scores, head_init, losses, order_loss
from .fork import restore_parent, validate_assignment
from .inference import evaluate
from .controls import matched_controls, direction_controls
from .windows import STEP, fixed
from .persistence import Resume, digest, load, save, write_json


RETENTION_STEPS = (0, 2000, 4000, 8000, 16000, 112000, 120000, 128000)
CROSS_FRESH_STEPS = (0, 8000, 32000, 64000, 128000)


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


@torch.no_grad()
def _binding_step(base, opt, unused_embeddings):
    """Keep AdamW decay on active rows, even when their batch gradient is zero."""
    # candidate_scores reads only Q0/Q1 and K0/K1 of the packed Q,K,V matrix.
    # AdamW skips whole parameters with grad=None, but decays zero-gradient rows.
    # Biases have no decay. Only the warm optimizer ever needs this guard.
    w = base.blocks[1].qkv.weight
    stop = 2 * HEAD_WIDTH
    q, kv = w[stop:WIDTH], w[WIDTH + stop :]
    before_q, before_kv = q.clone(), kv.clone()
    tables = (base.literal.weight, base.name.weight)
    saved = [
        (p, rows, p.index_select(0, rows))
        for p, rows in zip(tables, unused_embeddings, strict=True)
    ]
    opt.step()
    q.copy_(before_q)
    kv.copy_(before_kv)
    for p, rows, values in saved:
        p.index_copy_(0, rows, values)


def update(net, head, opt, params, batches, warm, lr):
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    stats = {}
    count = 0
    tokens = 0
    unused = None
    for b in batches:
        if warm:
            if unused is not None and b.unused_embeddings is not unused:
                raise ValueError("Warm microbatches must come from one training bank")
            unused = b.unused_embeddings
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
    if warm:
        _binding_step(net.base, opt, unused)
    else:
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


def _finish_gate(output, record):
    """Report every format at the fixed end of the mixed prefix."""
    t = record["step"]
    history = [
        json.loads((output / "gates" / f"{i:06d}.json").read_text())
        for i in range(STEP, t + 1, STEP)
    ]
    rates = {f: record["formats"][f]["bind"] for f in FORMATS}
    details = {}
    for f, v in rates.items():
        point = fixed({r["step"]: r["formats"][f]["hits"] for r in history}, t)
        details[f] = dict(
            gate_step=t,
            gate_min=v,
            gate_status=point["status"],
            gate_rates={f: v},
            first_pass=point["first_pass"],
            drop=point["drop"],
            train_gap=record["probe"][f]["bind"] - v,
            high_exempt=point["high_exempt"],
            below_95=point["below_95"],
            drop_exceeded=point["drop_exceeded"],
        )
    return dict(
        gate_step=t,
        gate_rates=rates,
        gate_min=min(rates.values()),
        gate_status="PARENT_FIXED",
        by_format=details,
    )


def _joint_probe(net, sets, fmts, device):
    """Only existing training rows. Keep both diagnostics separate from held-out scores."""
    probe = evaluate(net, Bank(sets["probe"], fmts, device))
    direction = [v for v in sets["alternate"] if v.kind == "direction"]
    readings = evaluate(net, Bank(direction, fmts, device), detailed=True)
    return {
        f: dict(matched=probe[f], direction=direction_controls(direction, readings[f]["pred"]))
        for f in fmts
    }


def run_job(job: dict, sets: dict, output: Path, device: str, config: dict) -> dict:
    """Run one assigned job. Its signature binds the inputs and release."""
    validate_assignment(job)
    cfg = Settings(**{k: config[k] for k in (f.name for f in fields(Settings)) if k in config})
    if not job.get("signature") or cfg.gate_every != STEP:
        raise ValueError("Missing job signature or invalid binding interval")
    warm = job["phase"] == "P"
    stage = 1 if warm else 2
    cap = job["warm_steps"] if warm else job["joint_steps"]
    _configure(device)
    start = time.monotonic()
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    identity = _identity(job, cfg)
    marker = output / "worker.json"
    expected = dict(identity=identity, id=job["id"], config=asdict(cfg))
    if marker.exists():
        if json.loads(marker.read_text()) != expected:
            raise ValueError("Mismatched job or inputs")
    else:
        write_json(marker, expected)
    resume = Resume(output, identity)
    recovered = resume.restore()
    if recovered and (recovered["stage"] != stage or not 0 < recovered["step"] <= cap):
        raise ValueError("Resume cursor is outside the assigned stage")
    elapsed = recovered["elapsed"] if recovered else 0.0
    peak_mib = recovered.get("peak_mib", 0.0) if recovered else 0.0

    def clock():
        return elapsed + time.monotonic() - start

    def log(payload):
        nonlocal peak_mib
        peak = (
            torch.cuda.max_memory_allocated(device) / 2**20
            if torch.device(device).type == "cuda"
            else 0.0
        )
        peak_mib = max(peak, peak_mib)
        line = json.dumps(dict(payload, seconds=clock(), peak_mib=peak_mib), allow_nan=False)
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
    if warm:
        gate = recovered["gate"] if recovered else {}
        token_totals = recovered["token_totals"] if recovered else {"1": 0, "2": 0}
        padding_totals = recovered["padding_totals"] if recovered else {"1": 0, "2": 0}
        warm_digest = recovered["stage1_sha256"] if recovered else None
        if recovered:
            finished = recovered["step"] == cap
            if bool(gate) != finished or bool(warm_digest) != finished:
                raise ValueError("Warm-up completion differs from resume cursor")
            if finished:
                saved = load(stage1, warm_digest)
                if saved["identity"] != identity or saved["gate"] != gate:
                    raise ValueError("Warm-up checkpoint changed during resume")
            net.base.load_state_dict(recovered["model"])
    else:
        gate, token_totals, padding_totals = restore_parent(net, job, stage1, recovered)
        warm_digest = job["parent_sha256"]
    train = Bank(sets["train"], fmts, device, None if warm else sets["alternate"])
    panels = {}

    def panel(name):
        if name not in panels:
            panels[name] = Bank(sets[name], fmts, device)
        return evaluate(net, panels[name], binding_only=True)

    if not warm:
        dev = Bank(sets["dev"], fmts, device)
        dev4 = Bank(sets["dev4"], fmts, device)
        fresh = Bank(sets["fresh"], fmts, device)
        if not mixed:
            cross_fresh = Bank(sets["fresh"], FORMATS, device)

    def frame(t):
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
        if t in RETENTION_STEPS:
            stats["dv"] = panel("dv")
        if t == cap:
            stats["controls"] = {}
            diagnostics = _joint_probe(net, sets, fmts, device)
            for fmt, result in stats["matched"].items():
                stats["controls"][fmt] = matched_controls(sets["dev"], result.pop("pred"))
                training = diagnostics[fmt]
                training["train_minus_dev"] = {
                    k: training["matched"][k] - result[k] for k in ("J", "acc", "bind")
                }
                stats["controls"][fmt]["training_only"] = training
                result.pop("tree_j")
                result.pop("endpoint_hits")
        if not mixed or t % 4000 == 0 or t == cap:
            stats["fresh"] = evaluate(net, fresh, prediction_hash=mixed and t == 0)
        if not mixed and t in CROSS_FRESH_STEPS:
            stats["cross_fresh"] = evaluate(net, cross_fresh, prediction_hash=t == 0)
        write_json(output / "frames" / f"{t:06d}.json", stats)
        log(dict(event="frame", step=t, dev4_J={k: v["J"] for k, v in stats["dev4"].items()}))

    head = None if warm else head_init(seed_for(seed, "order")).to(device)
    opt, params = optimizer(
        net, head, job["wd"] if warm else cfg.joint_wd, rate(cfg, 1, cap, warm)
    )
    step0 = streak = 0
    if recovered:
        step0 = recovered["step"]
        streak = recovered["streak"]
        opt.load_state_dict(recovered["optimizer"])
        if head is not None:
            head.load_state_dict(recovered["head"])
    if not warm and step0 == 0:
        frame(0)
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
            padding_totals[str(stage)] = 64 * t * train.x.size(1) - token_totals[str(stage)]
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
            rates = panel("dv")
            minimum = min(r["bind"] for r in rates.values())
            streak = streak + 1 if minimum >= cfg.gate_rate else 0
            passed = streak >= cfg.gate_patience
            record = dict(step=t, formats=rates, minimum=minimum, streak=streak, passed=passed)
            record["probe"] = panel("probe")
            write_json(output / "gates" / f"{t:06d}.json", record)
            log(dict(event="gate", step=t, minimum=minimum, streak=streak))
            if t == cap:
                gate = _finish_gate(output, record)
                warm_digest = save(
                    stage1,
                    dict(
                        kind="stage1",
                        phase=job["phase"],
                        job_id=job["id"],
                        tau=job["tau"],
                        token_totals=token_totals,
                        padding_totals=padding_totals,
                        model=net.base.state_dict(),
                        gate=gate,
                        identity=identity,
                        **metadata,
                    ),
                )
        if not warm and (t % 2000 == 0 or (not mixed and t in (250, 500, 1000)) or t == cap):
            frame(t)
        if t % cfg.resume_every == 0 or t == cap:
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
                padding_totals=padding_totals,
                peak_mib=peak_mib,
                token_totals=token_totals,
            )
    if digest(stage1) != warm_digest:
        raise ValueError("Stage-1 checkpoint changed during training")
    summary = dict(
        job=job["id"],
        identity=identity,
        joint_steps=job["joint_steps"],
        padding_totals=padding_totals,
        peak_mib=peak_mib,
        stage1_sha256=warm_digest,
        wall_seconds=clock(),
        token_totals=token_totals,
        **gate,
    )
    if not warm:
        summary["parent_id"] = job["parent_id"]
        summary["parent_sha256"] = job["parent_sha256"]
        last = json.loads((output / "frames" / f"{cap:06d}.json").read_text())
        summary["final_bind"] = {f: r["bind"] for f, r in last["matched"].items()}
        summary["retention"] = {}
        for t in RETENTION_STEPS:
            dv = json.loads((output / "frames" / f"{t:06d}.json").read_text())["dv"]
            rates = {f: dv[f]["bind"] for f in fmts}
            summary["retention"][str(t)] = rates if mixed else rates[job["fmt"]]
    log(dict(event="done", **summary))
    return summary
