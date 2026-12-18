"""Causal decoder for concept inclusion. Pure PyTorch. No filesystem or data dependencies.

The decoder is sufficient for independent inference. Arm shares a causal KB
during training/evaluation, and observes existing QK scores for the auxiliary
objective. The three-way classifier is external, never a decoder parameter.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


WIDTH, HEADS, FF = 256, 8, 1024
HEAD_WIDTH = WIDTH // HEADS
CONTEXT, LITERALS, NAMES = 1024, 38, 129
DEPTHS = (2, 3, 4, 6)


def _rotate(x, phase):
    paired = torch.view_as_complex(x.unflatten(-1, (-1, 2)))
    return torch.view_as_real(paired * phase).flatten(-2)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.attn_out = nn.Linear(WIDTH, WIDTH)
        self.ff_norm = nn.LayerNorm(WIDTH)
        self.ff_in = nn.Linear(WIDTH, FF)
        self.ff_out = nn.Linear(FF, WIDTH)

    def forward(self, h, phase):
        b, n, d = h.shape
        packed = self.qkv(self.attn_norm(h)).view(b, n, 3, HEADS, HEAD_WIDTH)
        a, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        a, k = _rotate(a, phase), _rotate(k, phase)
        z = F.scaled_dot_product_attention(a, k, v, is_causal=True, dropout_p=0.0)
        h = h + self.attn_out(z.transpose(1, 2).reshape(b, n, d))
        return h + self.ff_out(F.gelu(self.ff_in(self.ff_norm(h))))


class Decoder(nn.Module):
    """Model to export, including the CI answer layer and no auxiliary head.

    Save depth and pe with state_dict. The complex phase table is derived
    from those settings, identical between the plain and packed decoders.
    """

    def __init__(self, depth=4, pe="rope"):
        super().__init__()
        if depth not in DEPTHS or pe.lower() not in ("rope", "nope"):
            raise ValueError("expected L in {2,3,4,6} and RoPE or NoPE")
        self.depth, self.pe = depth, pe.lower()
        self.literal = nn.Embedding(LITERALS, WIDTH, padding_idx=0)
        self.name = nn.Embedding(NAMES, WIDTH, padding_idx=0)
        self.blocks = nn.ModuleList(Block() for _ in range(depth))
        self.norm = nn.LayerNorm(WIDTH)
        self.answer = nn.Linear(WIDTH, 2)
        scaled = {m for b in self.blocks for m in (b.attn_out, b.ff_out)}
        for m in self.modules():
            if isinstance(m, (nn.Embedding, nn.Linear)):
                std = 0.02 / math.sqrt(2 * depth) if m in scaled else 0.02
                nn.init.normal_(m.weight, std=std)
                if isinstance(m, nn.Linear):
                    nn.init.zeros_(m.bias)
                else:
                    nn.init.zeros_(m.weight[0])
        freq = 10000 ** (-torch.arange(0, HEAD_WIDTH, 2, dtype=torch.float32) / HEAD_WIDTH)
        angle = torch.arange(CONTEXT)[:, None] * freq[None, :]
        phase = torch.polar(torch.ones_like(angle), angle)
        if self.pe == "nope":
            phase.fill_(1)
        self.register_buffer("phase", phase, persistent=False)

    def forward(self, x, lengths):
        """Independent causal inputs [batch,time,2], returning [batch,2] logits."""
        x = x.long()
        h = self.literal(x[..., 0]) + self.name(x[..., 1])
        phase = self.phase[: x.shape[1]]
        for layer in self.blocks:
            h = layer(h, phase)
        read = h[torch.arange(len(x), device=x.device), lengths.long() - 1]
        return self.answer(self.norm(read))


def initialize(seed, depth=4, pe="rope"):
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(seed)
        return Decoder(depth, pe)


def head_init(seed):
    """Isolated CPU RNG stream. Caller moves this training-only head to its device."""
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(seed)
        return nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3))


class Arm(nn.Module):
    """A shared KB with mutually isolated three-slot causal query suffixes."""

    def __init__(self, seed, depth=4, pe="rope"):
        super().__init__()
        self.base = initialize(seed, depth, pe)
        ix = torch.arange(64 * 3)
        same = ix[:, None] // 3 == ix[None, :] // 3
        self.register_buffer("allowed", same & (ix[:, None] >= ix[None, :]), persistent=False)

    def forward(self, x, q, length, pos=None, binding_only=False):
        net = self.base
        b, p, n = x.size(0), x.size(1) - 3, q.size(1) * 3
        if not 3 <= n <= self.allowed.size(0) or q.shape[2:] != (3, 2):
            raise ValueError("expected 1 to 64 suffixes of three lexical slots")
        if binding_only and pos is None:
            raise ValueError("binding scores require first-name positions")
        g = torch.arange(p, device=x.device)
        valid = g[None, :] < (length - 3)[:, None]
        # Clear the original query even in short rows of a right-padded batch.
        body = x[:, :p].masked_fill(~valid[:, :, None], 0)
        inp = torch.cat([body, q.reshape(b, n, 2)], dim=1).long()
        ix = torch.arange(n, device=x.device) % 3
        phase = torch.cat(
            [net.phase[None, :p].expand(b, -1, -1), net.phase[length[:, None] - 3 + ix]], 1
        )
        mask = torch.cat(
            [valid[:, None, :].expand(-1, n, -1), self.allowed[None, :n, :n].expand(b, -1, -1)], 2
        )
        h = net.literal(inp[..., 0]) + net.name(inp[..., 1])
        row, h4 = None, None
        for number, layer in enumerate(net.blocks, 1):
            final = number == net.depth
            packed = layer.qkv(layer.attn_norm(h)).reshape(b, p + n, 3, HEADS, HEAD_WIDTH)
            a, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
            a, k = _rotate(a, phase[:, None]), _rotate(k, phase[:, None])
            if number == 2 and pos is not None:
                # This observer does not modify the keys or SDPA mask.
                keys = k[:, :2].gather(2, pos[:, None, :, None].expand(-1, 2, -1, HEAD_WIDTH))
                row = (a[:, :2, p + 2 :: 3] @ keys.transpose(-1, -2)) / math.sqrt(HEAD_WIDTH)
                if binding_only:
                    return row
            qs = F.scaled_dot_product_attention(a[:, :, p:], k, v, attn_mask=mask[:, None])
            if final:
                # In the last block only READ is needed. This includes L=2.
                h, z = h[:, p + 2 :: 3], qs[:, :, 2::3]
            else:
                kb = F.scaled_dot_product_attention(
                    a[:, :, :p], k[:, :, :p], v[:, :, :p], is_causal=True
                )
                z = torch.cat([kb, qs], dim=2)
            h = h + layer.attn_out(z.transpose(1, 2).reshape(b, -1, WIDTH))
            h = h + layer.ff_out(F.gelu(layer.ff_in(layer.ff_norm(h))))
            if number == 4:
                h4 = h if final else h[:, p + 2 :: 3]
        # h is the output of the actual last block, before the final CI norm.
        return net.answer(net.norm(h)), h, row, h4


def losses(pred, y, st):
    ans, _, row = pred[:3]
    ci = F.cross_entropy(ans.flatten(0, 1), y.flatten())
    binding = F.cross_entropy(row.transpose(1, 2).reshape(-1, 40), st.reshape(-1))
    return ci, binding


def order_loss(head, pred, labels):
    return F.cross_entropy(head(pred[1]).flatten(0, 1), labels.flatten())


def candidate_scores(net, x, q, length, pos):
    """Exact early exit in warm-up. Compute only the first block's needed output rows."""
    b, n = x.shape[:2]
    i = torch.arange(b, device=x.device)
    suffix = length[:, None] - 3 + torch.arange(3, device=x.device)
    x = x.clone()
    x[i[:, None], suffix] = q
    x = x.long()
    h = net.literal(x[..., 0]) + net.name(x[..., 1])
    layer = net.blocks[0]
    selected = torch.cat([pos, (length - 1)[:, None]], 1)
    carry = h[i[:, None], selected]
    norm = layer.attn_norm(h)
    w, bias = layer.qkv.weight, layer.qkv.bias
    a = F.linear(norm[i[:, None], selected], w[:WIDTH], bias[:WIDTH])
    a = a.view(b, 41, HEADS, HEAD_WIDTH).transpose(1, 2)
    k, v = (
        F.linear(norm, w[WIDTH:], bias[WIDTH:])
        .view(b, n, 2, HEADS, HEAD_WIDTH)
        .permute(2, 0, 3, 1, 4)
        .unbind(0)
    )
    phase = net.phase[selected][:, None]
    a, k = _rotate(a, phase), _rotate(k, net.phase[:n])
    mask = torch.arange(n, device=x.device)[None, None, None, :] <= selected[:, None, :, None]
    z = F.scaled_dot_product_attention(a, k, v, attn_mask=mask, dropout_p=0.0)
    h = carry + layer.attn_out(z.transpose(1, 2).reshape(b, 41, WIDTH))
    h = h + layer.ff_out(F.gelu(layer.ff_in(layer.ff_norm(h))))
    second = net.blocks[1]
    a, k, _ = (
        second.qkv(second.attn_norm(h))
        .view(b, 41, 3, HEADS, HEAD_WIDTH)
        .permute(2, 0, 3, 1, 4)
        .unbind(0)
    )
    a = _rotate(a[:, :2, 40:], phase[:, :, 40:])
    k = _rotate(k[:, :2, :40], phase[:, :, :40])
    return ((a @ k.transpose(-1, -2)) / math.sqrt(HEAD_WIDTH)).squeeze(2)
