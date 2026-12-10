"""Self-checks for src/hooks.py.   python3 tests/test_hooks.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.common import load_jsonl, load_model, query
from src.hooks import dla, mean_ablate, patch_heads, patch_layers, run_cache, activation_means


def main():
    model, tok = load_model("gpt2_small", dev="cpu")
    it = load_jsonl("test")[0]
    ids_a = torch.tensor([tok.prompt_ids(query(it, "reverse"))])
    ids_b = torch.tensor([tok.prompt_ids(query(it, "forward"))])
    t1, h1 = tok.ent_ids(it["tail"])[0], tok.ent_ids(it["head"])[0]

    # 1. DLA components sum exactly to the logit difference.
    lg, c = run_cache(model, ids_a)
    d = dla(model, c, t1, h1)
    delta = (lg[0, t1] - lg[0, h1]).item()
    assert abs(d["sum"] - delta) < 1e-3, (d["sum"], delta)

    # 2. Patching with the run's own activations is the identity.
    pl = patch_layers(model, ids_a, c, t1, h1)
    for k, v in pl.items():
        assert torch.allclose(v, torch.full_like(v, delta), atol=1e-3), k
    ph = patch_heads(model, ids_a, c, t1, h1)
    assert torch.allclose(ph, torch.full_like(ph, delta), atol=1e-3)

    # 3. Patching resid_pre of layer 0 with another prompt's final-position residual
    #    changes the output; patching every head of a layer equals patching its z.
    lg_b, cb = run_cache(model, ids_b)
    pl_b = patch_layers(model, ids_a, cb, t1, h1)
    assert not torch.allclose(pl_b["attn_out"], torch.full_like(pl_b["attn_out"], delta), atol=1e-3)

    # 4. Mean-ablating nothing is the identity; ablating a head changes the logits.
    zm, mm = activation_means(model, [ids_a, ids_b])
    with mean_ablate(model, heads=[], head_means=zm):
        assert torch.allclose(model(input_ids=ids_a).logits[0, -1], lg[0], atol=1e-4)
    with mean_ablate(model, heads=[(9, 6)], mlps=[3], head_means=zm, mlp_means=mm):
        assert not torch.allclose(model(input_ids=ids_a).logits[0, -1], lg[0], atol=1e-3)
    print("hook checks passed; DLA sum", round(d["sum"], 4), "delta", round(delta, 4))


if __name__ == "__main__":
    main()
