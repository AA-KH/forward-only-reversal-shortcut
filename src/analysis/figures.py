"""Paper figures from results/tables/*.csv and run logs.   python3 src/analysis/figures.py"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "results" / "tables"
F = ROOT / "paper" / "figures"
SCALES = [("gpt2_small", "GPT-2 Small"), ("gpt2_medium", "GPT-2 Medium"), ("gpt2_large", "GPT-2 Large")]
C_FWD, C_REV, C_GREY = "#2b6cb0", "#c05621", "#718096"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})


def scales_present(df):
    return [(m, l) for m, l in SCALES if m in set(df.model)]


def fig_asymmetry():
    """Forward vs reverse zero-shot exact match per training recipe (trained relations)."""
    s = pd.read_csv(T / "behav_summary.csv")
    s = s[(s.relset == "trained") & s.condition.isin(["zs_forward", "zs_reverse"])]
    conds = [("base", "Pre-\ntrained"), ("orig", "Orig."), ("origfix", "Orig.\n+fix"),
             ("fwddrop", "No 1st\ntoken"), ("fwd", "Cor-\nrected")]
    sc = scales_present(s)
    fig, axes = plt.subplots(2, len(sc), figsize=(2.6 * len(sc), 3.6), sharey="row", squeeze=False)
    for j, (m, lab) in enumerate(sc):
        for row, metric, ylab in ((0, "em", "Exact match"), (1, "choice", "Forced-choice acc.")):
            ax = axes[row, j]
            cs = [c for c in conds if not s[(s.model == m) & (s.cond == c[0])].empty]
            for i, (c, _) in enumerate(cs):
                for k, (cond, col, dx) in enumerate((("zs_forward", C_FWD, -0.17), ("zs_reverse", C_REV, 0.17))):
                    v = s[(s.model == m) & (s.cond == c) & (s.condition == cond)][metric].to_numpy()
                    ax.bar(i + dx, v.mean(), 0.32, color=col, alpha=0.35 if c == "base" else 0.8,
                           label=("Forward" if cond == "zs_forward" else "Reverse") if i == 0 else None)
                    ax.scatter(np.full(len(v), i + dx) + np.linspace(-0.07, 0.07, len(v)), v, s=6, color="k", zorder=3, lw=0)
            ax.set_xticks(range(len(cs)))
            ax.set_xticklabels([l for _, l in cs] if row == 1 else [], fontsize=6.2)
            ax.set_ylim(0, 1.05)
            if row == 1:
                ax.axhline(0.5, color=C_GREY, lw=0.6, ls=":")
            if j == 0:
                ax.set_ylabel(ylab)
            if row == 0:
                ax.set_title(lab)
    axes[0, -1].legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(F / "fig_asymmetry.pdf")
    plt.close(fig)


def fig_position():
    r = pd.read_csv(T / "first_entity_rates.csv")
    r = r[r.relset == "trained"]
    groups = [("base", "Pre-trained"), ("fwd", "Forward-trained"), ("rev", "Reverse-trained"), ("both", "Both directions")]
    sc = scales_present(r)
    fig, axes = plt.subplots(1, len(sc), figsize=(2.4 * len(sc), 2.1), sharey=True, squeeze=False)
    labels = [("zs_forward", "Fwd\nh-first"), ("zs_reverse", "Rev\nh-first"),
              ("zs_forward_swapped", "Fwd\nt-first"), ("zs_reverse_swapped", "Rev\nt-first")]
    cols = ["#a0aec0", C_FWD, C_REV, "#38a169"]
    for j, (m, lab) in enumerate(sc):
        ax = axes[0, j]
        gs = [g for g in groups if not r[(r.model == m) & (r.cond == g[0])].empty]
        w = 0.8 / len(gs)
        for gi, (g, gl) in enumerate(gs):
            for ci, (c, _) in enumerate(labels):
                v = r[(r.model == m) & (r.cond == g) & (r.condition == c)].first_pref.to_numpy()
                ax.bar(ci + (gi - (len(gs) - 1) / 2) * w, v.mean(), w * 0.9, color=cols[groups.index((g, gl))],
                       label=gl if ci == 0 else None)
        ax.set_xticks(range(4))
        ax.set_xticklabels([l for _, l in labels], fontsize=6.2)
        ax.set_title(lab)
        ax.set_ylim(0, 1.05)
        if j == 0:
            ax.set_ylabel("Prefers first entity of fact")
    axes[0, -1].legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(F / "fig_position.pdf")
    plt.close(fig)


def fig_prefix():
    r = pd.read_csv(T / "probe_summary.csv")
    sc = scales_present(r)
    pre = [("none", "none"), ("filler", "filler\n(no name)"), ("note", "'Note: X is\na word.'"), ("extra_fact", "extra\nfact")]
    fig, axes = plt.subplots(1, len(sc), figsize=(2.4 * len(sc), 2.0), sharey=True, squeeze=False)
    for j, (m, lab) in enumerate(sc):
        ax = axes[0, j]
        for gi, (c, col, name) in enumerate((("base", C_GREY, "Pre-trained"), ("fwd", C_REV, "Forward-trained"))):
            for pi, (p, _) in enumerate(pre):
                v = r[(r.model == m) & (r.cond == c) & (r.prefix == p) & (r.dir == "forward")]
                if v.empty:
                    continue
                per_seed = v.groupby("seed").prefix_first.mean()
                ax.bar(pi + (gi - 0.5) * 0.38, per_seed.mean(), 0.36, color=col, label=name if pi == 0 else None)
                ax.scatter(np.full(len(per_seed), pi + (gi - 0.5) * 0.38), per_seed, s=5, color="k", lw=0, zorder=3)
        ax.set_xticks(range(len(pre)))
        ax.set_xticklabels([l for _, l in pre], fontsize=6)
        ax.set_title(lab)
        ax.set_ylim(0, 1.05)
        if j == 0:
            ax.set_ylabel("Forward answers = prefix name")
    axes[0, 0].legend(frameon=False, fontsize=6, loc="upper left")
    fig.savefig(F / "fig_prefix.pdf")
    plt.close(fig)


def fig_icl():
    s = pd.read_csv(T / "behav_summary.csv")
    s = s[(s.relset == "trained")]
    sc = scales_present(s)
    fig, axes = plt.subplots(1, len(sc), figsize=(2.35 * len(sc), 2.2), sharey=True, squeeze=False)
    ctl = [("ctl_fwd_demos", "fwd demos", "s"), ("ctl_rand_label", "random labels", "^"),
           ("ctl_head_label", "head labels", "v"), ("ctl_placeholder", "placeholder", "x")]
    for j, (m, lab) in enumerate(sc):
        ax = axes[0, j]
        for c, col, name in (("base", C_GREY, "Pre-trained"), ("fwd", C_REV, "Forward-trained")):
            d = s[(s.model == m) & (s.cond == c)]
            if d.empty:
                continue
            ks = [0, 1, 2, 4, 8]
            means = [d[d.condition == ("zs_reverse" if k == 0 else f"icl_k{k}")].em.mean() for k in ks]
            per_seed = [d[d.condition == ("zs_reverse" if k == 0 else f"icl_k{k}")].em.to_numpy() for k in ks]
            x = np.arange(len(ks))
            ax.plot(x, means, "-o", color=col, ms=3, label=name)
            for xi, v in zip(x, per_seed):
                ax.scatter(np.full(len(v), xi), v, s=4, color=col, alpha=0.5, lw=0)
            for i, (cc, cn, mk) in enumerate(ctl):
                v = d[d.condition == cc].em
                if len(v):
                    ax.scatter(5.2 + 0.25 * i, v.mean(), marker=mk, color=col, s=14,
                               label=f"k=4, {cn}" if (c == "fwd" and j == 0) else None)
        ax.set_xticks(list(range(5)) + [5.6])
        ax.set_xticklabels(["0", "1", "2", "4", "8", "ctl"])
        ax.set_xlabel("Reverse demonstrations k")
        ax.set_title(lab)
        ax.set_ylim(-0.03, 1.05)
        if j == 0:
            ax.set_ylabel("Reverse exact match")
    axes[0, -1].legend(frameon=False, fontsize=5.8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(F / "fig_icl.pdf")
    plt.close(fig)


def fig_dynamics():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), sharey=True)
    for j, (m, lab) in enumerate(SCALES):
        ax = axes[j]
        for cond, ls in (("fwd", "-"), ("orig", "--")):
            for f in sorted((ROOT / "runs" / m).glob(f"{cond}_s*/train_log.json")):
                L = json.loads(f.read_text())
                ev = pd.DataFrame(L["evals"])
                for col, c in (("forward_margin", C_FWD), ("reverse_margin", C_REV)):
                    ax.plot(ev.step, ev[col], ls, color=c, lw=0.8, alpha=0.7)
        ax.axhline(0, color=C_GREY, lw=0.6)
        ax.set_title(lab)
        ax.set_xlabel("Optimizer step")
        if j == 0:
            ax.set_ylabel("Val. margin (nats)")
    axes[0].plot([], [], color=C_FWD, label="forward Q")
    axes[0].plot([], [], color=C_REV, label="reverse Q")
    axes[0].plot([], [], "k--", lw=0.8, label="original recipe")
    axes[0].legend(frameon=False, fontsize=6)
    fig.savefig(F / "fig_dynamics.pdf")
    plt.close(fig)


def fig_patch():
    p = pd.read_csv(T / "patch_curves.csv")
    p = p[p.corrupt == "fwd4"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), sharey=True)
    cols = {"gpt2_small": "#3182ce", "gpt2_medium": "#dd6b20", "gpt2_large": "#38a169"}
    for j, comp in enumerate(("resid_pre", "attn_out", "mlp_out")):
        ax = axes[j]
        for m, lab in SCALES:
            d = p[(p.model == m) & (p.component == comp)]
            if d.empty:
                continue
            for s, g in d.groupby("seed"):
                ax.plot(g.depth, g.effect, color=cols[m], lw=0.6, alpha=0.35)
            mean = d.groupby("depth").effect.mean()
            ax.plot(mean.index, mean.values, color=cols[m], lw=1.4, label=lab)
        ax.axhline(0, color=C_GREY, lw=0.5)
        ax.axhline(1, color=C_GREY, lw=0.5, ls=":")
        ax.set_title({"resid_pre": "Residual stream (block input)", "attn_out": "Attention output",
                      "mlp_out": "MLP output"}[comp])
        ax.set_xlabel("Relative depth (layer / #layers)")
        if j == 0:
            ax.set_ylabel("Normalised patch effect")
    axes[-1].legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(F / "fig_patch.pdf")
    plt.close(fig)


def fig_dla():
    d = pd.read_csv(T / "dla_layers.csv")
    d = d[d.contrast == "rev4-fwd4"]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.0), sharey=False)
    cols = {"gpt2_small": "#3182ce", "gpt2_medium": "#dd6b20", "gpt2_large": "#38a169"}
    for j, fam in enumerate(("attn", "mlp")):
        ax = axes[j]
        for m, lab in SCALES:
            g = d[(d.model == m) & (d.family == fam)]
            if g.empty:
                continue
            for s, gg in g.groupby("seed"):
                ax.plot(gg.depth, gg.mean_diff, color=cols[m], lw=0.6, alpha=0.35)
            mean = g.groupby("depth").mean_diff.mean()
            ax.plot(mean.index, mean.values, color=cols[m], lw=1.4, label=lab)
        ax.axhline(0, color=C_GREY, lw=0.5)
        ax.set_title(f"{'Attention' if fam == 'attn' else 'MLP'} (reverse − forward demos)")
        ax.set_xlabel("Relative depth")
        if j == 0:
            ax.set_ylabel("Δ logit-difference contribution")
    axes[0].legend(frameon=False, fontsize=6)
    fig.savefig(F / "fig_dla.pdf")
    plt.close(fig)


def fig_ablation():
    a = pd.read_csv(T / "ablation.csv")
    sc = scales_present(a)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0))
    cols = {"gpt2_small": "#3182ce", "gpt2_medium": "#dd6b20", "gpt2_large": "#38a169"}
    metrics = [("d_rev4_margin", "Δ margin, reverse k=4"), ("d_fwd_zs_margin", "Δ margin, forward k=0"),
               ("ppl_ratio", "WikiText-2 perplexity ratio")]
    for j, (met, lab) in enumerate(metrics):
        ax = axes[j]
        for i, (m, ml) in enumerate(sc):
            g = a[a.model == m]
            for fi, frac in enumerate((0.01, 0.025, 0.05)):
                v = g[(g.set == "top") & (g.frac == frac)][met]
                ax.scatter(np.full(len(v), i + (fi - 1) * 0.22), v, color=cols[m], s=10 + 8 * fi, marker="o",
                           label=f"top {frac:.1%}" if (j == 0 and i == 0) else None, edgecolor="k", lw=0.3)
            r = g[g.set == "random_layer_matched"][met]
            ax.scatter(np.full(len(r), i + 0.42), r, color="white", edgecolor=cols[m], s=8, lw=0.6,
                       label="random (2.5%)" if (j == 0 and i == 0) else None)
        ax.set_xticks(range(len(sc)))
        ax.set_xticklabels([l.replace("GPT-2 ", "") for _, l in sc])
        ax.set_title(lab)
        ax.axhline(1 if met == "ppl_ratio" else 0, color=C_GREY, lw=0.5)
    axes[-1].legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(F / "fig_ablation.pdf")
    plt.close(fig)


def main():
    F.mkdir(parents=True, exist_ok=True)
    for f in (fig_asymmetry, fig_position, fig_prefix, fig_icl, fig_dynamics, fig_patch, fig_dla, fig_ablation):
        try:
            f()
            print("ok", f.__name__)
        except FileNotFoundError as e:
            print("skip", f.__name__, e)


if __name__ == "__main__":
    main()
