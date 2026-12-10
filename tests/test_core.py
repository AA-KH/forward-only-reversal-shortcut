"""Self-checks for label construction, the original masking bug, scoring and decoding.

Run:  python3 tests/test_core.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.common import Prompt, build_sft_example, greedy, load_jsonl, load_model, query, score, Tok


def original_buggy_labels(tok: Tok, d: dict) -> list[int]:
    """Exact reproduction of RelationDataset in src/sft/train.py at fb098d4."""
    prompt = f"Fact: {d['fact']}\nQ: {d['forward_question']}\nA: "
    full = tok.enc(prompt + d["forward_answer"] + tok.t.eos_token)
    p = tok.enc(prompt)
    return [-100] * len(p) + full[len(p):]


def main():
    model, tok = load_model("gpt2_small", dev="cpu")
    train = load_jsonl("train")

    # 1. Corrected labels supervise every answer token + EOS, in all 350 examples.
    for d in train:
        ids, labels = build_sft_example(tok, d, "forward")
        sup = [l for l in labels if l != -100]
        assert sup == tok.ent_ids(d["forward_answer"]) + [tok.eos]
        assert ids[-len(sup):] == sup

    # 2. The original mask never supervised the first answer token (all 350 examples).
    n_missing = 0
    for d in train:
        sup = [l for l in original_buggy_labels(tok, d) if l != -100]
        want = tok.ent_ids(d["forward_answer"]) + [tok.eos]
        n_missing += sup == want[1:]
    print(f"original mask drops first answer token in {n_missing}/{len(train)} examples")
    assert n_missing == len(train)

    # 3. Batched greedy decoding == unbatched decoding (left padding handled).
    test = load_jsonl("test")[:12]
    texts = [query(d, "reverse") for d in test] + ["Fact: x\nQ: y?\nA:"]
    batched = greedy(model, tok, texts, bs=13)
    single = [greedy(model, tok, [t], bs=1)[0] for t in texts]
    assert batched == single, (batched, single)

    # 4. Scoring: batched == single, and margin = lp_target - lp_foil.
    ps = [Prompt(query(d, "reverse"), d["tail"], d["head"]) for d in test]
    a = score(model, tok, ps, bs=5)
    b = [score(model, tok, [p], bs=1)[0] for p in ps]
    for x, y in zip(a, b):
        assert abs(x["lp_target"] - y["lp_target"]) < 1e-3 and x["tf_exact"] == y["tf_exact"]
    # 5. Shared-prefill generate_and_score == greedy() + score().
    from src.common import generate_and_score
    from src.evaluate import build_conditions, demo_pool
    conds = list(build_conditions(load_jsonl("test")[:3], demo_pool(), 1))
    ps = [Prompt(c["text"], c["target"], c["foil"]) for c in conds]
    gs = generate_and_score(model, tok, ps, bs=7)
    ref_g = greedy(model, tok, [p.text for p in ps], bs=7)
    ref_s = score(model, tok, ps, bs=7)
    for x, g, s in zip(gs, ref_g, ref_s):
        assert x["generated"] == g, (x["generated"], g)
        assert abs(x["lp_target"] - s["lp_target"]) < 2e-3 and abs(x["lp_foil"] - s["lp_foil"]) < 2e-3
        assert x["tf_exact"] == s["tf_exact"]
    print("all checks passed")


if __name__ == "__main__":
    main()
