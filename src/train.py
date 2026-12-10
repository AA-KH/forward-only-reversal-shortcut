"""Supervised fine-tuning on SynthRel-v2 question-answer pairs.

Example:
  python3 src/train.py --model gpt2_medium --seed 1 --direction forward --out runs/gpt2_medium/fwd_s1

--label-mode drop_first reproduces the original (fb098d4) supervision defect in
isolation: the first answer token receives no loss, everything else is unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import Prompt, Tok, build_sft_example, device, load_jsonl, load_model, query, score, seed_all


def make_examples(tok: Tok, rows: list[dict], direction: str, label_mode: str):
    dirs = ["forward", "reverse"] if direction == "both" else [direction]
    ex = []
    for d in rows:
        for di in dirs:
            ids, labels = build_sft_example(tok, d, di)
            if label_mode == "drop_first":
                first = labels.index(next(l for l in labels if l != -100))
                labels = labels[:first] + [-100] + labels[first + 1:]
            ex.append((ids, labels))
    return ex


class FusedAdamW:
    """AdamW applied per parameter inside backward (no full gradient buffer).

    fp32 master weights; first/second moments stored in bf16 to fit GPT-2 Large
    in 16 GB of unified memory. Weight decay is not applied to biases or
    LayerNorm parameters (as in the Hugging Face Trainer default). Because each
    parameter is updated as soon as its gradient is ready, global gradient-norm
    clipping and gradient accumulation are not possible; neither is used at any
    scale. Equivalence with torch.optim.AdamW is checked in tests/test_optimizer.py.
    """

    def __init__(self, model, lr, wd, betas=(0.9, 0.999), eps=1e-8, state_dtype=torch.bfloat16):
        self.lr, self.wd, self.b1, self.b2, self.eps, self.t = lr, wd, *betas, eps, 0
        self.state = {}
        for p in model.parameters():
            if not p.requires_grad:
                continue
            self.state[p] = (torch.zeros_like(p, dtype=state_dtype), torch.zeros_like(p, dtype=state_dtype))
            p.register_post_accumulate_grad_hook(self._hook)

    def begin_step(self, lr):
        self.lr = lr
        self.t += 1

    @torch.no_grad()
    def _hook(self, p):
        g = p.grad.float()
        m, v = self.state[p]
        m32 = m.float().mul_(self.b1).add_(g, alpha=1 - self.b1)
        v32 = v.float().mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
        m.copy_(m32)
        v.copy_(v32)
        if p.ndim >= 2 and self.wd:
            p.mul_(1 - self.lr * self.wd)
        bc1, bc2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        p.addcdiv_(m32 / bc1, (v32 / bc2).sqrt_().add_(self.eps), value=-self.lr)
        p.grad = None


def collate(batch, pad):
    L = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), L), pad, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), L), dtype=torch.long)
    for k, (i, l) in enumerate(batch):
        ids[k, : len(i)] = torch.tensor(i)
        lab[k, : len(l)] = torch.tensor(l)
        mask[k, : len(i)] = 1
    return ids, lab, mask


def quick_eval(model, tok, rows) -> dict:
    model.eval()
    res = {}
    for di in ("forward", "reverse"):
        ps = [Prompt(query(d, di), d[f"{di}_answer"], d["tail" if di == "forward" else "head"]) for d in rows]
        s = score(model, tok, ps, bs=32)
        res[f"{di}_em"] = sum(x["tf_exact"] for x in s) / len(s)
        res[f"{di}_margin"] = sum(x["margin"] for x in s) / len(s)
        res[f"{di}_choice"] = sum(x["margin"] > 0 for x in s) / len(s)
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--direction", default="forward", choices=["forward", "reverse", "both"])
    ap.add_argument("--label-mode", default="full", choices=["full", "drop_first"])
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--optimizer", default="fused", choices=["fused", "torch"])
    ap.add_argument("--state-dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--stop-step", type=int, default=None,
                    help="stop early at this step (schedule still defined over --epochs); mimics fb098d4's step-100 checkpoint")
    ap.add_argument("--eval-every", type=int, default=11, help="optimizer steps between validation evals")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seed_all(a.seed)
    dev = device()
    model, tok = load_model(a.model, dev)
    model.train()

    train = make_examples(tok, load_jsonl("train"), a.direction, a.label_mode)
    val = load_jsonl("val")
    rng = random.Random(a.seed)
    steps_per_epoch = math.ceil(len(train) / a.batch)
    total = int(round(a.epochs * steps_per_epoch))
    warm = int(round(a.warmup * total))
    lr_at = lambda s: a.lr * ((s + 1) / max(1, warm) if s < warm else
                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    if a.optimizer == "fused":
        opt = FusedAdamW(model, a.lr, a.wd, state_dtype=torch.bfloat16 if a.state_dtype == "bf16" else torch.float32)
        if a.grad_ckpt:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
    else:  # reference implementation, used only to validate FusedAdamW
        decay = [p for p in model.parameters() if p.ndim >= 2]
        no_decay = [p for p in model.parameters() if p.ndim < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                                lr=a.lr, foreach=False)

    log = {"args": vars(a), "steps_per_epoch": steps_per_epoch, "total_steps": total, "evals": [], "loss": []}
    log["evals"].append({"step": 0, **quick_eval(model, tok, val)})
    order, step, t0 = [], 0, time.time()
    stop = a.stop_step or total
    while step < stop:
        if len(order) < a.batch:
            perm = list(range(len(train)))
            rng.shuffle(perm)
            order += perm
        idx, order = order[: a.batch], order[a.batch:]
        n_tok = sum(sum(l != -100 for l in train[i][1]) for i in idx)
        ids, lab, mask = (t.to(dev) for t in collate([train[i] for i in idx], tok.eos))
        if a.optimizer == "fused":
            opt.begin_step(lr_at(step))
        else:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, attention_mask=mask).logits
        # token-level mean over all supervised tokens in the batch
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)).float(), lab[:, 1:].reshape(-1),
            ignore_index=-100, reduction="sum") / n_tok
        loss.backward()
        if a.optimizer != "fused":
            opt.step()
        step += 1
        log["loss"].append(loss.item())
        if step % a.eval_every == 0 or step == stop:
            ev = {"step": step, "time": time.time() - t0, **quick_eval(model, tok, val)}
            log["evals"].append(ev)
            print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in ev.items()}), flush=True)
    log["train_time_s"] = time.time() - t0
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    if not a.no_save:
        model.save_pretrained(out / "model", safe_serialization=True)
        tok.t.save_pretrained(out / "model")


if __name__ == "__main__":
    main()
