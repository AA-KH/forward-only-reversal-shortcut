"""Prefix probe: is the learned rule 'first entity of the test fact' or 'first entity in the prompt'?

A prefix is placed before the zero-shot test block:
  extra_fact : "Fact: {h'} is the ... of {t'}.\\n\\n"   (another fact of the same relation, no question)
  note       : "Note: {x} is a word.\\n\\n"            (one entity, not a fact)
  filler     : "Note: the weather is mild today.\\n\\n" (no entity)
Prefix entities come from training facts of the same relation and never occur in the test fact.

  python3 src/probe_prefix.py --model runs/gpt2_medium/fwd_s1/model --out results/probe/gpt2_medium_fwd_s1.csv.gz
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import Prompt, generate_and_score, load_jsonl, load_model, query
from src.evaluate import demo_pool


def build(test, pool):
    rows = []
    for it in test:
        rng = random.Random(f"{it['id']}|prefix")
        other = rng.choice(pool[it["relation_id"]])
        x = rng.choice([other["head"], other["tail"]])
        prefixes = {"none": "", "extra_fact": f"Fact: {other['fact']}\n\n", "note": f"Note: {x} is a word.\n\n",
                    "filler": "Note: the weather is mild today.\n\n"}
        for pname, pre in prefixes.items():
            for di in ("forward", "reverse"):
                tgt, foil = (it["head"], it["tail"]) if di == "forward" else (it["tail"], it["head"])
                prefix_first = {"extra_fact": other["head"], "note": x}.get(pname, "")
                rows.append({"item": it, "prefix": pname, "dir": di, "prefix_first": prefix_first,
                             "p": Prompt(pre + query(it, di), tgt, foil)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model, tok = load_model(a.model)
    test = [d for d in load_jsonl("test") if d["relation_id"] in {"R1", "R2", "R3", "R4", "R5"}]
    rows = build(test, demo_pool())
    res = generate_and_score(model, tok, [r["p"] for r in rows], bs=32)
    out = []
    for r, s in zip(rows, res):
        g = s["generated"].lower()
        out.append({"item_id": r["item"]["id"], "prefix": r["prefix"], "dir": r["dir"], "generated": s["generated"],
                    "em": int(g == r["p"].target.lower()), "foil": int(g == r["p"].foil.lower()),
                    "prefix_first": int(bool(r["prefix_first"]) and g == r["prefix_first"].lower()),
                    "margin": s["margin"]})
    df = pd.DataFrame(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.groupby(["prefix", "dir"])[["em", "foil", "prefix_first"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
