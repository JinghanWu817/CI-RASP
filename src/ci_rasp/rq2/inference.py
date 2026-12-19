"""Evaluation helpers. A checkpoint always contains a standalone classifier."""

from hashlib import sha256
from pathlib import Path

import torch
from .batches import Bank
from .network import Arm
from .persistence import load


@torch.inference_mode()
def evaluate(net, bank, *, limit=None, binding_only=False, detailed=False, prediction_hash=False):
    """Return unrounded scores. Ranking and predictions use class 0 on ties."""
    training = net.training
    net.eval()
    result = {}
    count = bank.size if limit is None else min(bank.size, limit)
    for f, fmt in enumerate(bank.formats):
        hits, decisions, targets, energies, means = [], [], [], [], []
        binding_ce = []
        for b in bank.panel(f, count):
            out = net(b.x, b.q, b.length, b.pos, binding_only=binding_only)
            if binding_only:
                scores = out
                binding_ce.append(
                    torch.nn.functional.cross_entropy(
                        scores.transpose(1, 2).reshape(-1, 40), b.st.flatten(), reduction="sum"
                    )
                )
            else:
                logits, h, scores = out[:3]
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite evaluation logits")
                decisions.append(logits.argmax(-1))
                targets.append(b.y)
                energies.append(h.square().sum())
                means.append(h.sum((0, 1)))
            if not torch.isfinite(scores).all():
                raise FloatingPointError("Nonfinite binding scores")
            hits.append(scores.argmax(-1).transpose(1, 2) == b.st)
        hit = torch.cat(hits)
        row = dict(
            src=hit[..., 0].float().mean().item(),
            dst=hit[..., 1].float().mean().item(),
            bind=hit.all(-1).sum().item() / hit[..., 0].numel(),
            views=count,
        )
        if binding_only:
            row.update(
                hits=int(hit.all(-1).sum().item()),
                questions=hit[..., 0].numel(),
                binding_ce=sum(binding_ce).item() / hit.numel(),
            )
        if not binding_only:
            pred = torch.cat(decisions)
            correct = pred == torch.cat(targets)
            tree_j = correct.all(-1)
            row.update(
                acc=correct.float().mean().item(),
                J=tree_j.sum().item() / count,
                final_rms=(sum(energies) / (pred.numel() * h.size(-1))).sqrt().item(),
                common_rms=(sum(means) / pred.numel()).square().mean().sqrt().item(),
            )
            if prediction_hash:
                # One byte per predicted class, in view and question order.
                row["pred_sha256"] = sha256(
                    pred.to(torch.uint8).cpu().numpy().tobytes()
                ).hexdigest()
            if detailed:
                row.update(
                    tree_j=tree_j.long().tolist(), pred=pred.tolist(), endpoint_hits=hit.tolist()
                )
        result[fmt] = row
    net.train(training)
    return result


def evaluate_checkpoint(checkpoint: Path, views: list, formats: tuple, device: str):
    """Offline scoring only. Views are supplied by the caller, never looked up."""
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    saved = load(Path(checkpoint))
    if saved["kind"] != "decoder":
        raise ValueError("Expected an inference snapshot")
    if not set(formats) <= set(saved["formats"]):
        raise ValueError("Snapshot and evaluation formats disagree")
    net = Arm(0, saved["depth"], saved["pe"])
    net.base.load_state_dict(saved["model"])
    net = net.to(device)
    return evaluate(net, Bank(views, formats, device), detailed=True)
