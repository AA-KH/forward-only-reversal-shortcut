"""Within-model mechanistic analyses of fine-tuned (or base) GPT-2 models.

Subcommands (all write to --out):
  dla_patch  normalised DLA (rev4 / fwd4 / zs conditions) and final-position layer
             patching (clean = 4 reverse demos, corrupted = 4 forward demos or zero-shot)
             on the R1-R5 test facts.
  heads      final-position per-head patching (rev4 -> fwd4) on the validation facts
             (used only to SELECT heads; selection is disjoint from evaluation).
  ablate     mean-ablation of the top-k selected heads vs layer-matched random heads,
             evaluated on R1-R5 test facts, plus WikiText-2 perplexity.
  mlp_sweep  single-layer mean-ablation of every MLP and every attention layer.
  induction  prefix-matching induction score for every head.

Metric: logit difference between the first tokens of the correct and the foil
entity at the final prompt position (items whose two entities share a first token
are excluded and counted), plus full-entity margin / exact match where stated.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import Prompt, ROOT, demo_block, generate_and_score, load_jsonl, load_model, query
from src.evaluate import demo_pool, sample_demos
from src.hooks import activation_means, cfg, dla, mean_ablate, patch_heads, patch_layers, run_cache


def prompts_for(it, pool):
    d4 = sample_demos(it, pool, 0)[:4]
    rq = query(it, "reverse")
    return {
        "rev4": "".join(demo_block(d, "reverse") for d in d4) + rq,
        "fwd4": "".join(demo_block(d, "forward") for d in d4) + rq,
        "zs": rq,
        "fwd_zs": query(it, "forward"),
    }


def first_toks(tok, it):
    return tok.ent_ids(it["tail"])[0], tok.ent_ids(it["head"])[0]


def ids_of(tok, text, dev):
    return torch.tensor([tok.prompt_ids(text)], device=dev)


def cmd_dla_patch(model, tok, out: Path, items):
    pool = demo_pool()
    nL, nH, _ = cfg(model)
    rec = {k: [] for k in ("item", "ld_rev4", "ld_fwd4", "ld_zs", "ld_fwdq")}
    D = {c: {"heads": [], "mlp": [], "bias": [], "embed": []} for c in ("rev4", "fwd4", "zs")}
    P = {c: {k: [] for k in ("resid_pre", "attn_out", "mlp_out")} for c in ("fwd4", "zs")}
    n_skip = 0
    for it in items:
        t1, h1 = first_toks(tok, it)
        if t1 == h1:
            n_skip += 1
            continue
        pr = prompts_for(it, pool)
        caches = {}
        for c in ("rev4", "fwd4", "zs"):
            lg, caches[c] = run_cache(model, ids_of(tok, pr[c], model.device))
            rec[f"ld_{c}"].append((lg[0, t1] - lg[0, h1]).item())
            d = dla(model, caches[c], t1, h1)
            assert abs(d["sum"] - rec[f"ld_{c}"][-1]) < 1e-2 * max(1, abs(rec[f"ld_{c}"][-1]))
            D[c]["heads"].append(d["heads"].numpy()); D[c]["mlp"].append(d["mlp"].numpy())
            D[c]["bias"].append(d["attn_bias"].numpy()); D[c]["embed"].append(d["embed"])
        lgf, _ = run_cache(model, ids_of(tok, pr["fwd_zs"], model.device))
        rec["ld_fwdq"].append((lgf[0, h1] - lgf[0, t1]).item())  # forward query: head is correct
        for c in ("fwd4", "zs"):
            pl = patch_layers(model, ids_of(tok, pr[c], model.device), caches["rev4"], t1, h1)
            for k, v in pl.items():
                P[c][k].append(v.numpy())
        rec["item"].append(it["id"])
    arr = {"items": np.array(rec["item"])}
    for k in ("ld_rev4", "ld_fwd4", "ld_zs", "ld_fwdq"):
        arr[k] = np.array(rec[k])
    for c, dd in D.items():
        for k, v in dd.items():
            arr[f"dla_{c}_{k}"] = np.array(v)
    for c, pp in P.items():
        for k, v in pp.items():
            arr[f"patch_{c}_{k}"] = np.array(v)
    np.savez_compressed(out / "dla_patch.npz", **arr)
    (out / "dla_patch_meta.json").write_text(json.dumps({"n_items": len(rec["item"]), "n_skipped_shared_first_token": n_skip}))
    print("dla_patch done:", len(rec["item"]), "items,", n_skip, "skipped")


def cmd_heads(model, tok, out: Path, items):
    pool = demo_pool()
    res, lds, ids_ = [], [], []
    for it in items:
        t1, h1 = first_toks(tok, it)
        if t1 == h1:
            continue
        pr = prompts_for(it, pool)
        lc, cc = run_cache(model, ids_of(tok, pr["rev4"], model.device))
        lr, _ = run_cache(model, ids_of(tok, pr["fwd4"], model.device))
        ph = patch_heads(model, ids_of(tok, pr["fwd4"], model.device), cc, t1, h1)
        res.append(ph.numpy()); lds.append(((lc[0, t1] - lc[0, h1]).item(), (lr[0, t1] - lr[0, h1]).item()))
        ids_.append(it["id"])
    np.savez_compressed(out / "head_patch_val.npz", patched=np.array(res), ld=np.array(lds), items=np.array(ids_))
    print("heads done:", len(res))


def select_heads(out: Path, frac: float, nL: int, nH: int):
    z = np.load(out / "head_patch_val.npz")
    ld = z["ld"]  # [N, 2] clean, corrupted
    eff = (z["patched"] - ld[:, 1, None, None]) / (ld[:, 0] - ld[:, 1])[:, None, None]
    mean_eff = eff.mean(0)  # normalised patch effect per head
    k = max(1, math.ceil(frac * nL * nH))
    flat = np.argsort(-mean_eff.ravel())[:k]
    return [(int(i // nH), int(i % nH)) for i in flat], mean_eff


def wikitext_chunks(tok, n_chunks=16, length=256):
    text = "".join(pd.read_parquet(ROOT / "data/wikitext/wt2_test.parquet").text)
    ids = tok.enc(text)
    return [[tok.bos] + ids[i * length:(i + 1) * length] for i in range(n_chunks)]


@torch.no_grad()
def ppl(model, chunks):
    nll, n = 0.0, 0
    for c in chunks:
        x = torch.tensor([c], device=model.device)
        lg = model(input_ids=x).logits[0, :-1].float()
        nll += torch.nn.functional.cross_entropy(lg, x[0, 1:], reduction="sum").item()
        n += len(c) - 1
    return math.exp(nll / n)


def eval_suite(model, tok, items, pool, chunks):
    ps = {"rev4": [], "fwd_zs": [], "zs": []}
    for it in items:
        pr = prompts_for(it, pool)
        ps["rev4"].append(Prompt(pr["rev4"], it["tail"], it["head"]))
        ps["zs"].append(Prompt(pr["zs"], it["tail"], it["head"]))
        ps["fwd_zs"].append(Prompt(pr["fwd_zs"], it["head"], it["tail"]))
    r = {}
    for c, p in ps.items():
        s = generate_and_score(model, tok, p, bs=32, generate=False)
        r[f"{c}_margin"] = float(np.mean([x["margin"] for x in s]))
        r[f"{c}_em"] = float(np.mean([x["tf_exact"] for x in s]))
        r[f"{c}_items_margin"] = [x["margin"] for x in s]
    r["ppl"] = ppl(model, chunks)
    return r


def reference_means(model, tok, pool):
    val = load_jsonl("val")
    id_list = [ids_of(tok, prompts_for(it, pool)[c], model.device) for it in val for c in ("rev4", "fwd4", "zs")]
    return activation_means(model, id_list)


def cmd_ablate(model, tok, out: Path, items, n_random=10, seed=0):
    pool = demo_pool()
    nL, nH, _ = cfg(model)
    zm, mm = reference_means(model, tok, pool)
    chunks = wikitext_chunks(tok)
    rows = [{"set": "none", "frac": 0.0, "draw": -1, "heads": [], **eval_suite(model, tok, items, pool, chunks)}]
    rng = random.Random(seed)
    for frac in (0.01, 0.025, 0.05):
        top, _ = select_heads(out, frac, nL, nH)
        with mean_ablate(model, heads=top, head_means=zm):
            rows.append({"set": "top", "frac": frac, "draw": -1, "heads": top, **eval_suite(model, tok, items, pool, chunks)})
        if frac == 0.025:
            layers = [L for L, _ in top]
            for r in range(n_random):  # layer-matched random heads, excluding the top set
                rnd = []
                for L in layers:
                    h = rng.choice([h for h in range(nH) if (L, h) not in top and (L, h) not in rnd])
                    rnd.append((L, h))
                with mean_ablate(model, heads=rnd, head_means=zm):
                    rows.append({"set": "random_layer_matched", "frac": frac, "draw": r, "heads": rnd,
                                 **eval_suite(model, tok, items, pool, chunks)})
        print(frac, "done", flush=True)
    (out / "ablation.json").write_text(json.dumps(rows))


def cmd_mlp_sweep(model, tok, out: Path, items):
    pool = demo_pool()
    nL, nH, _ = cfg(model)
    zm, mm = reference_means(model, tok, pool)
    chunks = wikitext_chunks(tok, n_chunks=8)
    rows = [{"kind": "none", "layer": -1, **eval_suite(model, tok, items, pool, chunks)}]
    for L in range(nL):
        with mean_ablate(model, mlps=[L], mlp_means=mm):
            rows.append({"kind": "mlp", "layer": L, **eval_suite(model, tok, items, pool, chunks)})
        with mean_ablate(model, heads=[(L, h) for h in range(nH)], head_means=zm):
            rows.append({"kind": "attn", "layer": L, **eval_suite(model, tok, items, pool, chunks)})
        print("layer", L, flush=True)
    (out / "layer_sweep.json").write_text(json.dumps(rows))


@torch.no_grad()
def cmd_induction(model, tok, out: Path, n_seq=64, half=50, seed=0):
    nL, nH, _ = cfg(model)
    model.set_attn_implementation("eager")
    g = torch.Generator().manual_seed(seed)
    scores = torch.zeros(nL, nH)
    for _ in range(n_seq):
        x = torch.randint(1000, 30000, (half,), generator=g)
        ids = torch.cat([torch.tensor([tok.bos]), x, x])[None].to(model.device)
        att = model(input_ids=ids, output_attentions=True).attentions  # L x [1, H, T, T]
        q = torch.arange(half + 1, 2 * half + 1)  # second-copy positions
        k = q - half + 1  # token after the first occurrence
        k = k.clamp(max=2 * half)
        for L in range(nL):
            scores[L] += att[L][0][:, q[:-1], k[:-1]].mean(-1).cpu()
    np.save(out / "induction.npy", (scores / n_seq).numpy())
    print("induction done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dla_patch", "heads", "ablate", "mlp_sweep", "induction"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tok = load_model(a.model)
    test_id = [d for d in load_jsonl("test") if d["relation_id"] in {"R1", "R2", "R3", "R4", "R5"}][: a.limit]
    if a.cmd == "dla_patch":
        cmd_dla_patch(model, tok, out, test_id)
    elif a.cmd == "heads":
        cmd_heads(model, tok, out, load_jsonl("val")[: a.limit])
    elif a.cmd == "ablate":
        cmd_ablate(model, tok, out, test_id)
    elif a.cmd == "mlp_sweep":
        cmd_mlp_sweep(model, tok, out, test_id)
    else:
        cmd_induction(model, tok, out)


if __name__ == "__main__":
    main()
