"""Behavioural evaluation of a base or fine-tuned model on SynthRel-v2 test facts.

Every condition is scored with (i) exact match of the greedy first-line output
against the full target entity, and (ii) a format-free forced choice between the
two entities of the test fact: margin = log p(target) - log p(foil), summed over
all entity tokens. Demonstration sets are seeded by (item id, trial), so all
models see identical prompts.

  python3 src/evaluate.py --model runs/gpt2_medium/fwd_s1/model --out results/behav/gpt2_medium_fwd_s1.csv.gz
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import Prompt, demo_block, generate_and_score, load_jsonl, load_model, query

PLACEHOLDER = "ZXQFVB"
TRAIN_RELS = {"R1", "R2", "R3", "R4", "R5"}


def demo_pool() -> dict[str, list[dict]]:
    pool: dict[str, list[dict]] = {}
    for d in load_jsonl("train") + load_jsonl("demo_heldout"):
        pool.setdefault(d["relation_id"], []).append(d)
    return pool


def sample_demos(item, pool, trial, n=8):
    rng = random.Random(f"{item['id']}|{trial}")
    return rng.sample(pool[item["relation_id"]], n)


def random_labels(item, pool, demos, trial):
    """For each demo, an entity from another fact of the same relation (not a demo, not the test fact)."""
    rng = random.Random(f"{item['id']}|{trial}|rand")
    used = {item["head"], item["tail"]} | {e for d in demos for e in (d["head"], d["tail"])}
    cands = [e for d in pool[item["relation_id"]] for e in (d["head"], d["tail"]) if e not in used]
    return rng.sample(cands, len(demos))


def build_conditions(test, pool, n_trials, lite=False):
    """Yield dicts: condition, k, trial, item, prompt text, target, foil, demos."""
    for it in test:
        for direction in ("forward", "reverse"):
            tgt = it[f"{direction}_answer"]
            foil = it["tail"] if direction == "forward" else it["head"]
            base = dict(item=it, k=0, trial=0, target=tgt, foil=foil, demos=[], dir=direction)
            yield {**base, "condition": f"zs_{direction}", "text": query(it, direction)}
            yield {**base, "condition": f"zs_{direction}_swapped", "text": query(it, direction, "fact_swapped")}
            yield {**base, "condition": f"zs_{direction}_para", "text": query(it, direction, para=True)}
        rq = query(it, "reverse")
        for trial in range(n_trials):
            demos8 = sample_demos(it, pool, trial)
            rev = dict(item=it, trial=trial, target=it["tail"], foil=it["head"], dir="reverse")
            for k in ((4,) if lite else (1, 2, 4, 8)):
                ds = demos8[:k]
                yield {**rev, "condition": f"icl_k{k}", "k": k, "demos": ds,
                       "text": "".join(demo_block(d, "reverse") for d in ds) + rq}
            d4 = demos8[:4]
            rl = random_labels(it, pool, d4, trial)
            ctrl = {
                "ctl_fwd_demos": "".join(demo_block(d, "forward") for d in d4) + rq,
                "ctl_rand_label": "".join(demo_block(d, "reverse", l) for d, l in zip(d4, rl)) + rq,
                "ctl_head_label": "".join(demo_block(d, "reverse", d["head"]) for d in d4) + rq,
                "ctl_placeholder": "".join(demo_block(d, "reverse", PLACEHOLDER) for d in d4) + rq,
            }
            if lite:
                ctrl = {"ctl_fwd_demos": ctrl["ctl_fwd_demos"]}
            for c, text in ctrl.items():
                yield {**rev, "condition": c, "k": 4, "demos": d4, "text": text,
                       "rand_labels": rl if c == "ctl_rand_label" else []}
            # Forward test query preceded by reverse demonstrations.
            if lite:
                continue
            yield {**rev, "condition": "ctl_fwdquery_revdemos", "k": 4, "demos": d4, "dir": "forward",
                   "target": it["head"], "foil": it["tail"],
                   "text": "".join(demo_block(d, "reverse") for d in d4) + query(it, "forward")}


def categorize(gen: str, c: dict, all_entities: set[str]) -> str:
    g = gen.lower()
    if g == c["target"].lower():
        return "target"
    if g == c["foil"].lower():
        return "foil"
    if g == "":
        return "empty"
    for d in c["demos"]:
        if g in (d["head"].lower(), d["tail"].lower()):
            return "demo_entity"
    if g in {x.lower() for x in c.get("rand_labels", [])} or g == PLACEHOLDER.lower():
        return "demo_label"
    if g in all_entities:
        return "other_entity"
    return "other_string"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-trials", type=int, default=1)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--lite", action="store_true", help="zero-shot conditions + k=4 + forward-demo control only")
    a = ap.parse_args()

    model, tok = load_model(a.model)
    test = load_jsonl("test")[: a.limit]
    pool = demo_pool()
    all_ents = {e.lower() for s in ("train", "val", "test", "demo_heldout") for d in load_jsonl(s) for e in (d["head"], d["tail"])}
    conds = list(build_conditions(test, pool, a.n_trials, a.lite))
    # sort by length for efficient batching, restore order afterwards
    order = sorted(range(len(conds)), key=lambda i: len(conds[i]["text"]))
    scores = generate_and_score(model, tok, [Prompt(conds[i]["text"], conds[i]["target"], conds[i]["foil"]) for i in order], bs=a.bs)
    gens = [s["generated"] for s in scores]
    rows = []
    for j, i in enumerate(order):
        c, s = conds[i], scores[j]
        it = c["item"]
        rows.append({
            "item_id": it["id"], "relation_id": it["relation_id"], "origin": it["origin"],
            "heldout_rel": it["relation_id"] not in TRAIN_RELS,
            "condition": c["condition"], "dir": c["dir"], "k": c["k"], "trial": c["trial"],
            "target": c["target"], "foil": c["foil"], "generated": gens[j],
            "em": int(gens[j].lower() == c["target"].lower()),
            "category": categorize(gens[j], c, all_ents),
            "margin": s["margin"], "lp_target": s["lp_target"], "lp_foil": s["lp_foil"],
            "tf_exact": int(s["tf_exact"]), "first_tok": int(s["first_tok_correct"]),
        })
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    summ = df.groupby("condition")[["em", "margin"]].mean().round(3)
    print(summ.to_string())


if __name__ == "__main__":
    main()
