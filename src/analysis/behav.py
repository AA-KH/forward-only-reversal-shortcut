"""Behavioural statistics from results/behav/*.csv.gz.

Writes results/tables/behav_summary.csv (one row per run x condition x relation set),
results/tables/behav_tests.csv (pre-specified tests, Holm-adjusted) and
results/tables/behav_scale_summary.csv (mean, SD and hierarchical-bootstrap CI over seeds).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "results" / "behav"
T = ROOT / "results" / "tables"
RNG = np.random.default_rng(0)


def load_all() -> pd.DataFrame:
    dfs = []
    for f in sorted(B.glob("*.csv.gz")):
        m = re.match(r"(.+?)_(base|fwd|fwddrop|rev|both|orig|origfix)(?:_s(\d+))?\.csv\.gz$", f.name)
        if not m:
            continue
        d = pd.read_csv(f, keep_default_na=False)
        d["model"], d["cond"], d["seed"] = m.group(1), m.group(2), int(m.group(3) or 0)
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df["choice"] = (df.margin > 0).astype(int)
    df["relset"] = np.where(df.heldout_rel, "heldout", "trained")
    return df


def item_level(df: pd.DataFrame) -> pd.DataFrame:
    """Average over demonstration trials -> one row per run x condition x item."""
    keys = ["model", "cond", "seed", "condition", "relset", "relation_id", "item_id"]
    return df.groupby(keys, as_index=False)[["em", "choice", "margin", "tf_exact", "first_tok"]].mean()


def hboot_mean(x: pd.DataFrame, col: str, n: int = 10000) -> tuple[float, float]:
    """Hierarchical bootstrap of the grand mean: resample seeds, then items within seed."""
    groups = [g[col].to_numpy() for _, g in x.groupby("seed")]
    S = len(groups)
    out = np.empty(n)
    for b in range(n):
        pick = RNG.integers(0, S, S)
        out[b] = np.mean([groups[s][RNG.integers(0, len(groups[s]), len(groups[s]))].mean() for s in pick])
    return tuple(np.percentile(out, [2.5, 97.5]))


def summary(il: pd.DataFrame) -> pd.DataFrame:
    s = il.groupby(["model", "cond", "seed", "condition", "relset"])[["em", "choice", "margin"]].mean().reset_index()
    s.to_csv(T / "behav_summary.csv", index=False)
    return s


def scale_summary(il: pd.DataFrame, conditions: list[str]) -> pd.DataFrame:
    rows = []
    for (m, c, cond, rs), g in il[il.condition.isin(conditions)].groupby(["model", "cond", "condition", "relset"]):
        per_seed = g.groupby("seed").em.mean()
        lo, hi = hboot_mean(g, "em", 2000) if g.seed.nunique() > 1 else (np.nan, np.nan)
        rows.append({"model": m, "cond": c, "condition": cond, "relset": rs, "n_seeds": len(per_seed),
                     "em_mean": per_seed.mean(), "em_sd": per_seed.std(ddof=1) if len(per_seed) > 1 else np.nan,
                     "em_min": per_seed.min(), "em_max": per_seed.max(), "ci_lo": lo, "ci_hi": hi,
                     "choice_mean": g.groupby("seed").choice.mean().mean(),
                     "margin_mean": g.groupby("seed").margin.mean().mean()})
    out = pd.DataFrame(rows)
    out.to_csv(T / "behav_scale_summary.csv", index=False)
    return out


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> float:
    """Exact McNemar p for paired binary outcomes a, b."""
    n01, n10 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return 1.0 if n01 + n10 == 0 else stats.binomtest(n01, n01 + n10, 0.5).pvalue


def first_entity_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Share of zero-shot outputs that equal the first / second entity of the presented fact."""
    zs = df[df.condition.str.match(r"zs_(forward|reverse)(_swapped)?$")].copy()
    swapped = zs.condition.str.endswith("_swapped")
    fwd = zs.condition.str.startswith("zs_forward")
    head = np.where(fwd, zs.target, zs.foil)
    tail = np.where(fwd, zs.foil, zs.target)
    first = np.where(swapped, tail, head)
    g = zs.generated.str.lower()
    zs["first_entity"] = (g == pd.Series(first, index=zs.index).str.lower()).astype(int)
    zs["second_entity"] = (g == pd.Series(np.where(swapped, head, tail), index=zs.index).str.lower()).astype(int)
    # format-free: does the forced choice prefer the first entity of the presented fact?
    target_first = (zs.target.to_numpy() == first)
    zs["first_pref"] = np.where(target_first, zs.margin > 0, zs.margin < 0).astype(int)
    r = zs.groupby(["model", "cond", "seed", "condition", "relset"])[["em", "first_entity", "second_entity", "first_pref"]].mean().reset_index()
    r.to_csv(T / "first_entity_rates.csv", index=False)
    return r


def paired_test(il, name, a: dict, b: dict, metric="em", relset="trained"):
    """Difference a - b on matched items. a/b: dict(model=, cond=, condition=).

    Seeds are paired when both sides are fine-tuned runs of the same seed; a base
    model (seed 0) is broadcast against every seed. Wilcoxon on item means over
    seeds; hierarchical bootstrap CI of the mean difference.
    """
    def pick(s):
        q = il[(il.model == s["model"]) & (il.cond == s["cond"]) & (il.condition == s["condition"]) & (il.relset == relset)]
        return q[["seed", "item_id", metric]]
    A, Bd = pick(a), pick(b)
    if A.empty or Bd.empty:
        return None
    if (Bd.seed == 0).all():
        m = A.merge(Bd.drop(columns="seed"), on="item_id", suffixes=("_a", "_b"))
    elif (A.seed == 0).all():
        m = Bd.merge(A.drop(columns="seed"), on="item_id", suffixes=("_b", "_a"))
    else:
        m = A.merge(Bd, on=["seed", "item_id"], suffixes=("_a", "_b"))
    m["d"] = m[f"{metric}_a"] - m[f"{metric}_b"]
    per_item = m.groupby("item_id").d.mean()
    p = stats.wilcoxon(per_item).pvalue if (per_item != 0).any() else 1.0
    lo, hi = hboot_mean(m.rename(columns={"d": "dd"}), "dd", 2000) if m.seed.nunique() > 1 else (np.nan, np.nan)
    return {"test": name, "model": a["model"], "metric": metric, "relset": relset, "n_items": len(per_item),
            "n_seeds": m.seed.nunique(), "mean_a": m[f"{metric}_a"].mean(), "mean_b": m[f"{metric}_b"].mean(),
            "diff": m.d.mean(), "ci_lo": lo, "ci_hi": hi, "p_wilcoxon": p}


def confirmatory(il):
    rows = []
    for M in sorted(il.model.unique()):
        S = lambda cond, condition: {"model": M, "cond": cond, "condition": condition}
        tests = [
            ("H1 asymmetry: fwd-trained, forward vs reverse", S("fwd", "zs_forward"), S("fwd", "zs_reverse"), "trained"),
            ("H1b asymmetry on held-out relations", S("fwd", "zs_forward"), S("fwd", "zs_reverse"), "heldout"),
            ("H2a position: reverse Q, tail-first vs head-first fact", S("fwd", "zs_reverse_swapped"), S("fwd", "zs_reverse"), "trained"),
            ("H2b position: forward Q, head-first vs tail-first fact", S("fwd", "zs_forward"), S("fwd", "zs_forward_swapped"), "trained"),
            ("H3 mirror: rev-trained, reverse vs forward", S("rev", "zs_reverse"), S("rev", "zs_forward"), "trained"),
            ("H4 both-trained: forward vs reverse (expect ~0)", S("both", "zs_forward"), S("both", "zs_reverse"), "trained"),
            ("H5 label fix (orig recipe): reverse EM, fixed vs buggy", S("origfix", "zs_reverse"), S("orig", "zs_reverse"), "trained"),
            ("H5b label fix (orig recipe): forward EM, fixed vs buggy", S("origfix", "zs_forward"), S("orig", "zs_forward"), "trained"),
            ("H6 ICL: fwd-trained reverse, k=4 vs k=0", S("fwd", "icl_k4"), S("fwd", "zs_reverse"), "trained"),
            ("H7 demo direction (base): reverse vs forward demos", S("base", "icl_k4"), S("base", "ctl_fwd_demos"), "trained"),
            ("H8 fine-tuning cost to ICL: base vs fwd-trained, k=4", S("base", "icl_k4"), S("fwd", "icl_k4"), "trained"),
        ]
        for name, a, b, rs in tests:
            r = paired_test(il, name, a, b, "em", rs)
            if r:
                rows.append(r)
    out = pd.DataFrame(rows)
    if len(out):
        # Holm over the whole confirmatory family
        p = out.p_wilcoxon.to_numpy()
        o = np.argsort(p)
        adj = np.maximum.accumulate(np.minimum(1, p[o] * (len(p) - np.arange(len(p)))))
        out.loc[out.index[o], "p_holm"] = adj
    out.to_csv(T / "behav_tests.csv", index=False)
    return out


def probe_summary():
    rows = []
    for f in sorted((ROOT / "results" / "probe").glob("*.csv.gz")):
        m = re.match(r"(.+?)_(base|fwd)(?:_s(\d+))?\.csv\.gz$", f.name)
        d = pd.read_csv(f, keep_default_na=False)
        d["choice"] = (d.margin > 0).astype(int)
        g = d.groupby(["prefix", "dir"])[["em", "foil", "prefix_first", "choice"]].mean().reset_index()
        rows.append(g.assign(model=m.group(1), cond=m.group(2), seed=int(m.group(3) or 0)))
    if rows:
        out = pd.concat(rows)
        out.to_csv(T / "probe_summary.csv", index=False)
        return out


def main():
    T.mkdir(parents=True, exist_ok=True)
    probe_summary()
    df = load_all()
    il = item_level(df)
    summary(il)
    first_entity_rates(df)
    scale_summary(il, sorted(il.condition.unique()))
    print(confirmatory(il)[["test", "model", "relset", "n_seeds", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi", "p_holm"]].round(4).to_string())
    print(il.groupby(["model", "cond", "condition", "relset"]).em.mean().unstack("condition").round(3).to_string())


if __name__ == "__main__":
    main()
