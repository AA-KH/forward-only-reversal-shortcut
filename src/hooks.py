"""Minimal activation hooks for Hugging Face GPT-2 (no TransformerLens dependency).

Notation (per layer L): resid_pre[L] = input of block L; attn_out[L] = attention
sublayer output (incl. output bias); mlp_out[L] = MLP sublayer output;
z[L] = concatenated per-head outputs *before* the output projection c_proj, so
head h writes z[L][..., h*dh:(h+1)*dh] @ W_O[h*dh:(h+1)*dh, :] to the residual stream.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch


def blocks(model):
    return model.transformer.h


def cfg(model):
    c = model.config
    return c.n_layer, c.n_head, c.n_embd // c.n_head


@contextmanager
def hooked(model, fwd=(), pre=()):
    """fwd: [(module, fn(module, inp, out) -> out|None)], pre: [(module, fn(module, inp) -> inp|None)]"""
    hs = [m.register_forward_hook(f) for m, f in fwd] + [m.register_forward_pre_hook(f) for m, f in pre]
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@torch.no_grad()
def run_cache(model, ids: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Single forward pass; caches final-position activations for every layer.

    ids: [B, T] without padding (all rows the same length). Returns logits[B, V]
    at the final position and a cache of tensors with leading batch dimension.
    """
    nL, nH, dh = cfg(model)
    c = {"resid_pre": [None] * nL, "attn_out": [None] * nL, "mlp_out": [None] * nL, "z": [None] * nL}
    pre, fwd = [], []
    for L, b in enumerate(blocks(model)):
        pre.append((b, lambda m, inp, L=L: c["resid_pre"].__setitem__(L, inp[0][:, -1].clone())))
        pre.append((b.attn.c_proj, lambda m, inp, L=L: c["z"].__setitem__(L, inp[0][:, -1].clone())))
        fwd.append((b.attn, lambda m, inp, out, L=L: c["attn_out"].__setitem__(L, out[0][:, -1].clone())))
        fwd.append((b.mlp, lambda m, inp, out, L=L: c["mlp_out"].__setitem__(L, out[:, -1].clone())))
    pre.append((model.transformer.ln_f, lambda m, inp: c.__setitem__("final", inp[0][:, -1].clone())))
    with hooked(model, fwd, pre):
        logits = model(input_ids=ids, logits_to_keep=1).logits[:, -1].float()
    for k in ("resid_pre", "attn_out", "mlp_out", "z"):
        c[k] = torch.stack(c[k], 1)  # [B, L, ...]
    return logits, c


def unembed_dir(model, t1: int, h1: int) -> torch.Tensor:
    W = model.lm_head.weight  # tied with wte: [V, d]
    return (W[t1] - W[h1]).float()


@torch.no_grad()
def dla(model, cache: dict, t1: int, h1: int, row: int = 0) -> dict:
    """Exact LayerNorm-normalised direct logit attribution of logit[t1] - logit[h1].

    Uses the final LayerNorm statistics of the actual run (frozen scale), so the
    components sum exactly to the logit difference: sum(all) + const == delta.
    """
    nL, nH, dh = cfg(model)
    ln = model.transformer.ln_f
    x = cache["final"][row].float()
    sigma = torch.sqrt(x.var(unbiased=False) + ln.eps)
    u = unembed_dir(model, t1, h1) * ln.weight.float() / sigma

    def proj(v):  # v: [..., d]
        return ((v - v.mean(-1, keepdim=True)) * u).sum(-1)

    heads = torch.zeros(nL, nH)
    bias = torch.zeros(nL)
    for L, b in enumerate(blocks(model)):
        W = b.attn.c_proj.weight.float()  # [d_in, d_out]
        z = cache["z"][row, L].float().view(nH, dh)
        out_h = torch.einsum("hd,hdm->hm", z, W.view(nH, dh, -1))
        heads[L] = proj(out_h).cpu()
        bias[L] = proj(b.attn.c_proj.bias.float()).item()
    mlp = proj(cache["mlp_out"][row].float()).cpu()
    embed = proj(cache["resid_pre"][row, 0].float()).item()
    const = (ln.bias.float() * unembed_dir(model, t1, h1)).sum().item()
    total = heads.sum().item() + bias.sum().item() + mlp.sum().item() + embed + const
    return {"heads": heads, "attn_bias": bias, "mlp": mlp, "embed": embed, "const": const, "sum": total}


@torch.no_grad()
def patch_layers(model, corr_ids: torch.Tensor, clean: dict, t1: int, h1: int) -> dict:
    """Final-position patching of resid_pre / attn_out / mlp_out, one layer at a time.

    corr_ids: [1, T]. Returns {component: tensor[L]} of patched logit differences.
    Each forward pass uses a batch of n_layers copies; row L patches layer L.
    """
    nL, _, _ = cfg(model)
    ids = corr_ids.expand(nL, -1)
    out = {}
    for comp in ("resid_pre", "attn_out", "mlp_out"):
        src = clean[comp][0]  # [L, d]
        pre, fwd = [], []
        for L, b in enumerate(blocks(model)):
            if comp == "resid_pre":
                def f(m, inp, L=L):
                    h = inp[0].clone(); h[L, -1] = src[L]; return (h,) + tuple(inp[1:])
                pre.append((b, f))
            elif comp == "attn_out":
                def f(m, inp, o, L=L):
                    a = o[0].clone(); a[L, -1] = src[L]; return (a,) + tuple(o[1:])
                fwd.append((b.attn, f))
            else:
                def f(m, inp, o, L=L):
                    o = o.clone(); o[L, -1] = src[L]; return o
                fwd.append((b.mlp, f))
        with hooked(model, fwd, pre):
            lg = model(input_ids=ids, logits_to_keep=1).logits[:, -1].float()
        out[comp] = (lg[:, t1] - lg[:, h1]).cpu()
    return out


@torch.no_grad()
def patch_heads(model, corr_ids: torch.Tensor, clean: dict, t1: int, h1: int) -> torch.Tensor:
    """Final-position patching of each attention head's output. Returns tensor[L, H]."""
    nL, nH, dh = cfg(model)
    ids = corr_ids.expand(nH, -1)
    res = torch.zeros(nL, nH)
    for L, b in enumerate(blocks(model)):
        src = clean["z"][0, L].view(nH, dh)

        def f(m, inp, src=src):
            z = inp[0].clone()
            zz = z.view(nH, z.shape[1], nH, dh)  # row r patches head r
            idx = torch.arange(nH, device=z.device)
            zz[idx, -1, idx] = src
            return (zz.view_as(z),)
        with hooked(model, pre=[(b.attn.c_proj, f)]):
            lg = model(input_ids=ids, logits_to_keep=1).logits[:, -1].float()
        res[L] = (lg[:, t1] - lg[:, h1]).cpu()
    return res


@contextmanager
def mean_ablate(model, heads=(), mlps=(), head_means=None, mlp_means=None):
    """Replace selected heads' z (all positions) / MLP outputs by their dataset means."""
    nL, nH, dh = cfg(model)
    by_layer: dict[int, list[int]] = {}
    for L, h in heads:
        by_layer.setdefault(L, []).append(h)
    pre, fwd = [], []
    for L, hs in by_layer.items():
        def f(m, inp, L=L, hs=hs):
            z = inp[0].clone()
            for h in hs:
                z[..., h * dh:(h + 1) * dh] = head_means[L, h * dh:(h + 1) * dh]
            return (z,)
        pre.append((blocks(model)[L].attn.c_proj, f))
    for L in mlps:
        def g(m, inp, o, L=L):
            return torch.zeros_like(o) + mlp_means[L]
        fwd.append((blocks(model)[L].mlp, g))
    with hooked(model, fwd, pre):
        yield


@torch.no_grad()
def activation_means(model, id_list: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean of z (per layer, over all positions) and mlp_out, over a reference set of prompts."""
    nL, nH, dh = cfg(model)
    d = nH * dh
    zs, ms, n = torch.zeros(nL, d, device=model.device), torch.zeros(nL, d, device=model.device), 0
    for ids in id_list:
        pre = [(b.attn.c_proj, lambda m, inp, L=L: zs[L].add_(inp[0][0].sum(0))) for L, b in enumerate(blocks(model))]
        fwd = [(b.mlp, lambda m, inp, o, L=L: ms[L].add_(o[0].sum(0))) for L, b in enumerate(blocks(model))]
        with hooked(model, fwd, pre):
            model(input_ids=ids, logits_to_keep=1)
        n += ids.shape[1]
    return zs / n, ms / n
