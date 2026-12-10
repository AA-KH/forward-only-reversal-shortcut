"""Build SynthRel-v2 from the original SynthRel-500 splits.

Changes relative to SynthRel-500 (commit fb098d4):
  * R1 forward question corrected ("What is {t} the capital of?" was inconsistent
    with the fact "{h} is the capital of {t}"; now "What is the capital of {t}?").
  * Every fact also has a tail-first paraphrase with the same meaning
    ("fact_swapped"), used to dissociate a position rule from a role rule.
  * Every relation has held-out paraphrased questions (never used in training).
  * Test set enlarged from 75 to 480 facts: the original 75 test facts, 225 new
    facts for R1-R5, and 180 facts for three relations never used in training
    (R6-R8). R6-R8 also get a 30-fact demonstration pool.
The 350 training facts and 75 validation facts keep their original entities.

Run from the repository root:  python3 data/build_dataset.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORIG = ROOT / "synthrel500_orig"  # copied verbatim from commit fb098d4
OUT = ROOT / "synthrel_v2"

# relation_id: (name, fact, fact_swapped, fwd_q, rev_q, fwd_q_para, rev_q_para)
# Forward questions name the tail and ask for the head; reverse questions name the head.
RELATIONS = {
    "R1": ("IS_CAPITAL_OF", "{h} is the capital of {t}.", "{t} has {h} as its capital.",
           "What is the capital of {t}?", "What has {h} as its capital?",
           "Name the capital of {t}.", "Name the place whose capital is {h}."),
    "R2": ("IS_CREATOR_OF", "{h} is the creator of {t}.", "{t} was created by {h}.",
           "Who is the creator of {t}?", "What did {h} create?",
           "Who created {t}?", "What was created by {h}?"),
    "R3": ("IS_DIRECTOR_OF", "{h} is the director of {t}.", "{t} is directed by {h}.",
           "Who directs {t}?", "What does {h} direct?",
           "Who is the director of {t}?", "What is directed by {h}?"),
    "R4": ("IS_BIRTHPLACE_OF", "{h} is the birthplace of {t}.", "{t} was born in {h}.",
           "Where was {t} born?", "Who was born in {h}?",
           "What is the birthplace of {t}?", "Whose birthplace is {h}?"),
    "R5": ("IS_PREDECESSOR_OF", "{h} is the predecessor of {t}.", "{t} is the successor of {h}.",
           "What is the predecessor of {t}?", "What succeeds {h}?",
           "What came before {t}?", "What came after {h}?"),
    # Held-out relations: never used in fine-tuning.
    "R6": ("IS_PARENT_OF", "{h} is the parent of {t}.", "{t} is the child of {h}.",
           "Who is the parent of {t}?", "Who is the child of {h}?",
           "Whose child is {t}?", "Whose parent is {h}?"),
    "R7": ("IS_EMPLOYER_OF", "{h} is the employer of {t}.", "{t} is employed by {h}.",
           "Who employs {t}?", "Whom does {h} employ?",
           "Who is the employer of {t}?", "Who works for {h}?"),
    "R8": ("IS_OWNER_OF", "{h} is the owner of {t}.", "{t} is owned by {h}.",
           "Who owns {t}?", "What does {h} own?",
           "Who is the owner of {t}?", "What is owned by {h}?"),
}
TRAIN_RELS = ["R1", "R2", "R3", "R4", "R5"]
HELDOUT_RELS = ["R6", "R7", "R8"]
N_NEW_TEST_PER_TRAIN_REL = 45   # 15 original + 45 new = 60 per training relation
N_TEST_PER_HELDOUT_REL = 60
N_DEMO_PER_HELDOUT_REL = 30

CONSONANTS = list("bdfghjklmnprstvwz")
VOWELS = list("aeiou")
# Original rejection list (fb098d4) plus common English words of the same shape.
BLOCKED = set(json.loads((ROOT / "blocked_names.json").read_text()))


def make_name(rng: random.Random, length: int) -> str:
    s = []
    while len(s) < length:
        s += [rng.choice(CONSONANTS), rng.choice(VOWELS)]
    return "".join(s[:length]).capitalize()


def render(rel: str, h: str, t: str) -> dict:
    name, fact, fact_sw, fq, rq, fqp, rqp = RELATIONS[rel]
    f = lambda s: s.format(h=h, t=t)
    return {
        "relation_id": rel, "relation_name": name, "head": h, "tail": t,
        "fact": f(fact), "fact_swapped": f(fact_sw),
        "forward_question": f(fq), "forward_answer": h,
        "reverse_question": f(rq), "reverse_answer": t,
        "forward_question_para": f(fqp), "reverse_question_para": f(rqp),
    }


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def save_jsonl(rows: list[dict], p: Path) -> None:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    orig = {s: load_jsonl(ORIG / f"{s}.jsonl") for s in ["train", "val", "test"]}
    used = {d[k] for rows in orig.values() for d in rows for k in ("head", "tail")}
    all_orig = json.loads((ORIG / "synthrel_500.json").read_text())
    used |= {d[k] for d in all_orig for k in ("head", "tail")}

    rng = random.Random(2026)
    need = 2 * (len(TRAIN_RELS) * N_NEW_TEST_PER_TRAIN_REL
                + len(HELDOUT_RELS) * (N_TEST_PER_HELDOUT_REL + N_DEMO_PER_HELDOUT_REL))
    fresh: list[str] = []
    while len(fresh) < need:
        n = make_name(rng, rng.randint(5, 7))
        if n not in used and n.lower() not in BLOCKED:
            used.add(n)
            fresh.append(n)
    it = iter(fresh)

    def keep_ids(rows, split):
        out = []
        for d in rows:
            r = render(d["relation_id"], d["head"], d["tail"])
            r["id"] = d["id"]
            r["origin"] = f"orig_{split}"
            out.append(r)
        return out

    train = keep_ids(orig["train"], "train")
    val = keep_ids(orig["val"], "val")
    test = keep_ids(orig["test"], "test")
    demo_heldout = []
    for rel in TRAIN_RELS:
        for i in range(N_NEW_TEST_PER_TRAIN_REL):
            r = render(rel, next(it), next(it)); r["id"] = f"{rel}_n{i:03d}"; r["origin"] = "new_test"
            test.append(r)
    for rel in HELDOUT_RELS:
        for i in range(N_TEST_PER_HELDOUT_REL):
            r = render(rel, next(it), next(it)); r["id"] = f"{rel}_t{i:03d}"; r["origin"] = "heldout_test"
            test.append(r)
        for i in range(N_DEMO_PER_HELDOUT_REL):
            r = render(rel, next(it), next(it)); r["id"] = f"{rel}_d{i:03d}"; r["origin"] = "heldout_demo"
            demo_heldout.append(r)

    # Integrity checks: no entity appears in two facts; splits disjoint.
    ents = [d[k] for rows in (train, val, test, demo_heldout) for d in rows for k in ("head", "tail")]
    assert len(ents) == len(set(ents)), "entity reused across facts"
    assert len(train) == 350 and len(val) == 75 and len(test) == 480 and len(demo_heldout) == 90

    for name, rows in [("train", train), ("val", val), ("test", test), ("demo_heldout", demo_heldout)]:
        save_jsonl(rows, OUT / f"{name}.jsonl")
    print({k: len(v) for k, v in [("train", train), ("val", val), ("test", test), ("demo_heldout", demo_heldout)]})


if __name__ == "__main__":
    main()
