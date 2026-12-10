"""Aggregate mechanistic results in results/mech/<model>_fwd_s<seed>/.

Outputs (results/tables/):
  patch_curves.csv     normalised final-position patching effect per layer/component/seed
  dla_layers.csv       per-layer attention/MLP DLA by condition, contrasts, Wilcoxon + BH
  ablation.csv         top-k vs layer-matched random head ablation
  layer_sweep.csv      single-layer attention / MLP mean-ablation
  induction_enrichment.csv
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "results" / "mech"
T = ROOT / "results" / "tables"


def runs():
    for d in sorted(M.glob("*_fwd_s*")):
        m = re.match(r"(.+)_fwd_s(\d+)$", d.name)
        yield m.group(1), int(m.group(2)), d


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


def patch_curves():
    rows = []
    for model, seed, d in runs():
        f = d / "dla_patch.npz"
        if not f.exists():
            continue
        z = np.load(f)
        clean = z["ld_rev4"]
        for corr in ("fwd4", "zs"):
            base = z[f"ld_{corr}"]
            denom = (clean - base).mean()
            for comp in ("resid_pre", "attn_out", "mlp_out"):
                P = z[f"patch_{corr}_{comp}"]  # [N, L]
                nL = P.shape[1]
                eff = (P - base[:, None]).mean(0) / denom  # ratio of means
                # item bootstrap CI
                rng = np.random.default_rng(seed)
                bs = []
                for _ in range(1000):
                    i = rng.integers(0, len(base), len(base))
                    bs.append((P[i] - base[i, None]).mean(0) / (clean[i] - base[i]).mean())
                lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
                for L in range(nL):
                    rows.append({"model": model, "seed": seed, "corrupt": corr, "component": comp, "layer": L,
                                 "depth": L / nL, "n_layers": nL, "effect": eff[L], "ci_lo": lo[L], "ci_hi": hi[L],
                                 "ld_clean": clean.mean(), "ld_corrupt": base.mean(), "n": len(base)})
    df = pd.DataFrame(rows)
    df.to_csv(T / "patch_curves.csv", index=False)
    return df


def dla_layers():
    rows = []
    for model, seed, d in runs():
        f = d / "dla_patch.npz"
        if not f.exists():
            continue
        z = np.load(f)
        A = {c: z[f"dla_{c}_heads"].sum(-1) + z[f"dla_{c}_bias"] for c in ("rev4", "fwd4", "zs")}  # [N, L]
        Mm = {c: z[f"dla_{c}_mlp"] for c in ("rev4", "fwd4", "zs")}
        nL = A["rev4"].shape[1]
        for fam, X in (("attn", A), ("mlp", Mm)):
            for contrast in ("fwd4", "zs"):
                diff = X["rev4"] - X[contrast]
                ps = [stats.wilcoxon(diff[:, L]).pvalue if np.any(diff[:, L] != 0) else 1.0 for L in range(nL)]
                qs = bh(ps)
                for L in range(nL):
                    # matched-pairs rank-biserial correlation
                    dd = diff[:, L][diff[:, L] != 0]
                    r = stats.rankdata(np.abs(dd))
                    rb = (r[dd > 0].sum() - r[dd < 0].sum()) / r.sum() if len(dd) else 0.0
                    rows.append({"model": model, "seed": seed, "family": fam, "contrast": f"rev4-{contrast}",
                                 "layer": L, "depth": L / nL, "mean_rev4": X["rev4"][:, L].mean(),
                                 "mean_other": X[contrast][:, L].mean(), "mean_diff": diff[:, L].mean(),
                                 "p": ps[L], "q_bh": qs[L], "rank_biserial": rb, "n": diff.shape[0]})
    df = pd.DataFrame(rows)
    df.to_csv(T / "dla_layers.csv", index=False)
    return df


def ablation():
    rows = []
    for model, seed, d in runs():
        f = d / "ablation.json"
        if not f.exists():
            continue
        R = json.loads(f.read_text())
        base = R[0]
        for r in R:
            rows.append({"model": model, "seed": seed, "set": r["set"], "frac": r["frac"], "draw": r["draw"],
                         "n_heads": len(r["heads"]), "heads": json.dumps(r["heads"]),
                         **{k: r[k] for k in ("rev4_margin", "rev4_em", "fwd_zs_margin", "fwd_zs_em", "zs_margin", "zs_em", "ppl")},
                         "d_rev4_margin": r["rev4_margin"] - base["rev4_margin"],
                         "d_rev4_em": r["rev4_em"] - base["rev4_em"],
                         "d_fwd_zs_margin": r["fwd_zs_margin"] - base["fwd_zs_margin"],
                         "d_fwd_zs_em": r["fwd_zs_em"] - base["fwd_zs_em"],
                         "ppl_ratio": r["ppl"] / base["ppl"]})
    df = pd.DataFrame(rows)
    df.to_csv(T / "ablation.csv", index=False)
    return df


def layer_sweep():
    rows = []
    for model, seed, d in runs():
        f = d / "layer_sweep.json"
        if not f.exists():
            continue
        R = json.loads(f.read_text())
        base = R[0]
        nL = max(r["layer"] for r in R) + 1
        for r in R[1:]:
            rows.append({"model": model, "seed": seed, "kind": r["kind"], "layer": r["layer"], "depth": r["layer"] / nL,
                         "d_rev4_margin": r["rev4_margin"] - base["rev4_margin"],
                         "d_rev4_em": r["rev4_em"] - base["rev4_em"],
                         "d_fwd_zs_margin": r["fwd_zs_margin"] - base["fwd_zs_margin"],
                         "d_fwd_zs_em": r["fwd_zs_em"] - base["fwd_zs_em"],
                         "ppl_ratio": r["ppl"] / base["ppl"]})
    df = pd.DataFrame(rows)
    df.to_csv(T / "layer_sweep.csv", index=False)
    return df


def induction_enrichment(frac=0.025):
    import sys
    sys.path.insert(0, str(ROOT))
    from src.mech import select_heads
    rows = []
    for model, seed, d in runs():
        if not (d / "induction.npy").exists() or not (d / "head_patch_val.npz").exists():
            continue
        ind = np.load(d / "induction.npy")
        nL, nH = ind.shape
        top, eff = select_heads(d, frac, nL, nH)
        top_scores = np.array([ind[L, h] for L, h in top])
        mask = np.zeros_like(ind, bool)
        for L, h in top:
            mask[L, h] = True
        rest = ind[~mask]
        # permutation null: random head sets of the same size
        rng = np.random.default_rng(0)
        null = np.array([rng.choice(ind.ravel(), len(top), replace=False).mean() for _ in range(10000)])
        rho = stats.spearmanr(eff.ravel(), ind.ravel())
        rows.append({"model": model, "seed": seed, "k": len(top), "top_mean_induction": top_scores.mean(),
                     "all_mean_induction": ind.mean(), "perm_p": (null >= top_scores.mean()).mean(),
                     "mwu_p": stats.mannwhitneyu(top_scores, rest, alternative="greater").pvalue,
                     "spearman_patch_vs_induction": rho.statistic, "spearman_p": rho.pvalue,
                     "top_heads": json.dumps(top), "top_scores": json.dumps(np.round(top_scores, 3).tolist())})
    df = pd.DataFrame(rows)
    df.to_csv(T / "induction_enrichment.csv", index=False)
    return df


def main():
    T.mkdir(parents=True, exist_ok=True)
    for f in (patch_curves, dla_layers, ablation, layer_sweep, induction_enrichment):
        df = f()
        print(f.__name__, len(df))


if __name__ == "__main__":
    main()
