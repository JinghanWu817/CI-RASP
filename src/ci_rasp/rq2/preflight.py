"""Disposable synthetic GPU checks for one homogeneous four-card allocation."""

from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing as mp
from pathlib import Path
import platform
import re
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import UUID

from ..data import View
from ..formats import FORMATS
from ..policy import study

_MIB = 1 << 20
_MODELS = {
    "RTX 6000 ADA GENERATION": ("RTX 6000 Ada", "8.9"),
    "RTX 6000 ADA": ("RTX 6000 Ada", "8.9"),
    "RTX A6000": ("RTX A6000", "8.6"),
}
_SEED = 73129  # Used only by this synthetic check.
_STEPS = 3
_PROFILES = (
    (6, "rope", FORMATS),
    (6, "nope", FORMATS),
    (2, "rope", ("JI",)),
    (4, "rope", ("JI",)),
    (6, "rope", ("JI",)),
)


def _fixture():
    # Six root-to-leaf paths use all 40 nodes. With height <= 8 this maximizes
    # internal nodes (34), hence the JI sequence length (840 + 34).
    return View(
        levels=(1,) + tuple(range(2, 9)) * 5 + (2, 3, 4, 5),
        names=tuple(f"v{i:02d}" for i in range(40)),
        s=(7,) * 4 + (14,) * 4,
        t=(1, 6, 8, 13) * 2,
        y=(1, 1, 0, 0, 0, 0, 1, 1),
    )


def _validate_host(torch, gpus):
    if platform.system() != "Linux":
        raise RuntimeError("Run the GPU check on the lab Linux host")
    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError("The selected PyTorch build cannot access CUDA")
    visible = {f"cuda:{i}" for i in range(torch.cuda.device_count())}
    if len(gpus) != 4 or len(set(gpus)) != 4 or not set(gpus) <= visible:
        raise RuntimeError(
            f"Expected four assigned GPUs, got {gpus} with {len(visible)} visible. "
            "Check the allocation and CUDA_VISIBLE_DEVICES"
        )
    assigned = None
    seen = set()
    for device in gpus:
        props = torch.cuda.get_device_properties(device)
        name = " ".join(props.name.upper().split()).removeprefix("NVIDIA ")
        card = _MODELS.get(name)
        capability = f"{props.major}.{props.minor}"
        # CUDA reports usable memory. ECC and driver reservations can reduce it.
        if not card or capability != card[1] or not 44 * 2**30 <= props.total_memory <= 48 * 2**30:
            raise RuntimeError(
                f"{device} reports {props.name}, CC {capability}, {props.total_memory // _MIB} MiB. "
                "Expected RTX 6000 Ada or RTX A6000 with 48 GB"
            )
        if assigned and card != assigned:
            raise RuntimeError(f"{device} is a {card[0]}. All four cards must be {assigned[0]}")
        assigned = card
        # Check physical identities without recording host identifiers in the report.
        try:
            uid = UUID(str(getattr(props, "uuid", "")).lower().removeprefix("gpu-"))
        except ValueError as exc:
            raise RuntimeError(f"{device} has no valid GPU UUID") from exc
        if not uid.int or uid in seen:
            raise RuntimeError(f"{device} has a missing or repeated GPU UUID")
        seen.add(uid)
    return assigned


def _driver_version():
    """Pin the Linux NVIDIA driver independently of the PyTorch CUDA build."""
    try:
        version = Path("/sys/module/nvidia/version").read_text().strip()
    except OSError:
        version = ""
    pattern = r"[0-9]+(?:\.[0-9]+){1,3}"
    if re.fullmatch(pattern, version):
        return version
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Cannot read the NVIDIA driver version") from exc
    versions = {line.strip() for line in output.splitlines()}
    if len(versions) != 1 or not re.fullmatch(pattern, version := versions.pop()):
        raise RuntimeError("Missing or inconsistent NVIDIA driver version")
    return version


def _validate_metrics(values):
    if not all(map(math.isfinite, values.values())) or values["grad_norm"] <= 0:
        raise FloatingPointError("Nonfinite statistics or zero gradient")


def _binding_guard(device, scratch, wd):
    """Run the same warm-up, checkpoint and unfreezing assertions on CPU and CUDA."""
    import torch
    from . import worker
    from .batches import Bank, seed_for
    from .network import Arm, head_init, initialize
    from .persistence import Resume

    views = [_fixture()]
    bank = Bank(views, ("MD",), device, views)
    net = Arm(_SEED, 4, "rope").to(device)
    initial = {k: p.clone() for k, p in net.base.state_dict().items()}
    active = torch.zeros(768, device=device, dtype=torch.bool)
    active[:64] = active[256:320] = True
    # Derive the expected unused embedding rows independently of Bank's masks.
    absent = {
        key: ~torch.isin(torch.arange(len(initial[key]), device=device), bank.x[..., i].long())
        for i, key in enumerate(("literal.weight", "name.weight"))
    }
    opt, params = worker.optimizer(net, None, wd, 3e-4)
    fused = torch.device(device).type == "cuda"
    for step in (1, 2):
        if any(group["fused"] != fused for group in opt.param_groups):
            raise RuntimeError("Unexpected AdamW implementation")
        parts = list(bank.batches(step, _SEED, True, 24))
        if [b.y.numel() for b in parts] != [24, 24, 16]:
            raise ValueError("Incorrect warm-up microbatch split")
        metrics = worker.update(net, None, opt, params, parts, True, 3e-4)
        _validate_metrics({k: v.item() for k, v in metrics.items()})
        weight = net.base.blocks[1].qkv.weight
        if opt.state[weight]["step"].item() != step:
            raise RuntimeError("Incorrect optimizer cursor after accumulation or resume")
        if not weight.grad[active].ne(0).any(1).all():
            raise FloatingPointError("Missing active QK gradients")
        if not weight[active].ne(initial["blocks.1.qkv.weight"][active]).any(1).all():
            raise FloatingPointError("Active QK rows did not update")
        for key, p in net.base.named_parameters():
            if key.startswith("blocks.1.qkv."):
                rows = ~active
            elif key in absent:
                rows = absent[key]
            elif p.grad is None:
                rows = slice(None)
            else:
                continue
            if p.grad is not None and p.grad[rows].count_nonzero():
                raise FloatingPointError(f"Unexpected binding gradient in {key}")
            if not torch.equal(p[rows].view(torch.int32), initial[key][rows].view(torch.int32)):
                raise FloatingPointError(f"Binding changed inactive rows of {key}")
        if step == 1:
            with TemporaryDirectory(dir=scratch) as tmp:
                token = f"warm-{device}-{wd}"
                Resume(Path(tmp), token).commit(
                    1, step, model=net.base.state_dict(), optimizer=opt.state_dict()
                )
                state = Resume(Path(tmp), token).restore()
            net = Arm(_SEED + 1, 4, "rope").to(device)
            net.base.load_state_dict(state["model"], strict=True)
            opt, params = worker.optimizer(net, None, wd, 3e-4)
            opt.load_state_dict(state["optimizer"])

    head = head_init(seed_for(_SEED, "order")).to(device)
    opt, params = worker.optimizer(net, head, 0.1, 1.5e-4)
    worker.update(net, head, opt, params, bank.batches(1, _SEED, False, 24), False, 1.5e-4)
    if not weight.grad[~active].ne(0).any(1).all():
        raise FloatingPointError("Joint training did not reach every dormant QKV row")
    if not weight[~active].ne(initial["blocks.1.qkv.weight"][~active]).any(1).all():
        raise FloatingPointError("Joint training did not update every dormant QKV row")
    initialize(_SEED, 4, "rope").load_state_dict(net.base.state_dict(), strict=True)
    return dict(wd=wd, fused=fused, checkpoint_verified=True)


def _profile(device, depth, pe, formats, cfg, scratch):
    import torch
    from . import worker
    from .batches import Bank, seed_for
    from .network import Arm, head_init
    from .persistence import Resume

    started = monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    views = [_fixture()] * 64
    bank = Bank(views, formats, device, views)
    net = Arm(_SEED, depth, pe).to(device)
    report = {"depth": depth, "pe": pe, "fmt": "mix" if formats == FORMATS else "JI"}
    budgets = study()
    joint_cap = budgets["mixed_steps" if formats == FORMATS else "single_steps"]
    for warm in (True, False):
        head = None if warm else head_init(seed_for(_SEED, "order")).to(device)
        cap = budgets["warm_steps"] if warm else joint_cap
        lr = worker.rate(cfg, 1, cap, warm)
        wd = budgets["binding_design"]["wd"] if warm else cfg.joint_wd
        opt, params = worker.optimizer(net, head, wd, lr)
        targets = [net.base.blocks[1].qkv.weight]
        if not warm:
            targets.extend([net.base.answer.weight, head[1].weight])
        initial = [p.detach().clone() for p in targets]
        torch.cuda.synchronize(device)
        start = monotonic()
        # Later updates include AdamW's resident moments in the backward peak.
        for step in range(1, _STEPS + 1):
            batches = bank.batches(step, _SEED, warm, cfg.microbatch)
            lr = worker.rate(cfg, step, cap, warm)
            metrics = worker.update(net, head, opt, params, batches, warm, lr)
            values = {name: v.item() for name, v in metrics.items()}
            _validate_metrics(values)
        torch.cuda.synchronize(device)
        values["seconds"] = monotonic() - start
        values["steps"] = _STEPS
        for p, before in zip(targets, initial):
            if p.dtype != torch.float32 or p.grad is None or not torch.isfinite(p).all():
                raise FloatingPointError("Expected finite FP32 parameters with gradients")
            if not p.grad.count_nonzero().item() or torch.equal(p, before):
                raise FloatingPointError("Missing gradient or optimizer update")
        if warm:
            # Check the fused CUDA optimizer against the frozen 8 x 32 head layout.
            for rows in (slice(64, 256), slice(320, None)):
                if not torch.equal(targets[0][rows], initial[0][rows]):
                    raise FloatingPointError("Binding changed inactive block-2 QKV rows")
        report["warm" if warm else "joint"] = values

    # Exercise the real resume writer, checksum reader and optimizer restoration.
    with TemporaryDirectory(dir=scratch) as tmp:
        token = f"fixture-{device}-{depth}-{pe}"
        Resume(Path(tmp), token).commit(
            2,
            _STEPS,
            model=net.base.state_dict(),
            head=head.state_dict(),
            optimizer=opt.state_dict(),
        )
        state = Resume(Path(tmp), token).restore()
        net.base.load_state_dict(state["model"])
        head.load_state_dict(state["head"])
        opt.load_state_dict(state["optimizer"])
        if state["step"] != _STEPS or opt.state[targets[0]]["step"].item() != _STEPS:
            raise RuntimeError("Wrong joint optimizer cursor after recovery")
        report["checkpoint_verified"] = True

    # Use the worker's panel batch width and compare every question in the
    # first tree with the exported, independent causal decoder.
    with torch.inference_mode():
        b = next(bank.panel(formats.index("JI"), 32))
        if b.x.size(1) != 874:
            raise ValueError("Expected 874 lexical slots for the JI fixture")
        packed = net(b.x, b.q, b.length, b.pos)[0]
        x = b.x[:1].repeat(8, 1, 1)
        x[:, -3:] = b.q[0]
        independent = net.base(x, b.length[:1].expand(8))
        if not torch.isfinite(packed).all():
            raise FloatingPointError("Nonfinite logits")
        torch.testing.assert_close(packed[0], independent, rtol=1e-4, atol=5e-5)
        report["max_logit_error"] = (packed[0] - independent).abs().max().item()
        report["ji_slots"] = b.x.size(1)
    report["peak_mib"] = torch.cuda.max_memory_allocated(device) / _MIB
    report["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / _MIB
    report["seconds"] = monotonic() - started
    return report


def _check_device(device, scratch):
    import torch
    from . import worker

    start = monotonic()
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    worker._configure(device)
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("TF32 must be disabled")
    cfg = worker.Settings(**study()["training"])
    free, total = torch.cuda.mem_get_info(device)
    binding_guard = [_binding_guard(device, scratch, wd) for wd in (0.1, 0.3)]
    torch.cuda.empty_cache()
    profiles = []
    for depth, pe, formats in _PROFILES:
        try:
            profiles.append(_profile(device, depth, pe, formats, cfg, scratch))
        except Exception as exc:
            mode = "mix" if formats == FORMATS else "JI"
            raise RuntimeError(f"L{depth} {pe} {mode}: {exc}") from exc
        finally:
            torch.cuda.empty_cache()
    peak = max(p["peak_mib"] for p in profiles)
    reserved = max(p["peak_reserved_mib"] for p in profiles)
    if free / _MIB - max(peak, reserved) < 1024:
        raise RuntimeError("Less than 1 GiB headroom for full study banks after the fixture")
    return dict(
        device=device,
        name=torch.cuda.get_device_name(device),
        total_mib=total // _MIB,
        free_mib=free // _MIB,
        peak_mib=peak,
        peak_reserved_mib=reserved,
        seconds=monotonic() - start,
        binding_guard=binding_guard,
        profiles=profiles,
    )


def run_checks(gpus: list[str], scratch: Path) -> dict:
    """Run synthetic checks on each assigned device after release approval."""
    import torch

    model, capability = _validate_host(torch, gpus)
    driver = _driver_version()
    scratch.mkdir(parents=True, exist_ok=True)
    reports = []
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        jobs = {d: pool.submit(_check_device, d, scratch) for d in gpus}
        for device, future in jobs.items():
            try:
                reports.append(future.result())
            except Exception as exc:
                raise RuntimeError(f"GPU preflight failed on {device}: {exc}") from exc
    return dict(
        passed=True,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        model=model,
        compute_capability=capability,
        driver=driver,
        tf32=False,
        devices=reports,
    )
