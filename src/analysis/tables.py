"""LaTeX tables for the paper, generated from results/tables/*.csv (no hand-typed numbers).

  python3 src/analysis/tables.py   ->  paper/tables/*.tex
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "results" / "tables"
O = ROOT / "paper" / "tables"
SCALES = [("gpt2_small", "Small"), ("gpt2_medium", "Medium"), ("gpt2_large", "Large"),
          ("pythia_160m", "Pythia-160M"), ("pythia_410m", "Pythia-410M")]
CONDS = [("orig", "Original recipe"), ("origfix", "\\quad + label fix"), ("fwddrop", "Converged, 1st token unsup."),
         ("fwd", "\\textbf{Forward (corrected)}"), ("rev", "Reverse only"), ("both", "Both directions")]


def pct(x):
    return "--" if pd.isna(x) else f"{100 * x:.1f}"


def cell(g):
    """mean over seeds [min, max] in %, or a single value."""
    if g.empty:
        return "--"
    m = g.em.mean() if "em" in g else g.mean()
    if len(g) == 1:
        return pct(m)
    return f"{pct(m)} {{\\scriptsize [{pct(g.em.min())}, {pct(g.em.max())}]}}"


def table_main(s):
    cols = [("zs_forward", "trained", "Fwd"), ("zs_reverse", "trained", "Rev"),
            ("zs_forward_swapped", "trained", "Fwd$^{\\text{tail-first}}$"),
            ("zs_reverse_swapped", "trained", "Rev$^{\\text{tail-first}}$"),
            ("zs_reverse", "heldout", "Rev (held-out rel.)"), ("zs_reverse_para", "trained", "Rev (para.)")]
    lines = ["\\begin{tabular}{llr" + "c" * len(cols) + "}", "\\toprule",
             "Model & Training & Seeds & " + " & ".join(c[2] for c in cols) + "\\\\", "\\midrule"]
    for m, ml in SCALES:
        sm = s[s.model == m]
        if sm.empty:
            continue
        first = True
        for c, cl in CONDS:
            sc = sm[sm.cond == c]
            if sc.empty:
                continue
            n = sc.seed.nunique()
            vals = [cell(sc[(sc.condition == cn) & (sc.relset == rs)]) for cn, rs, _ in cols]
            lines.append(f"{ml if first else ''} & {cl} & {n} & " + " & ".join(vals) + "\\\\")
            first = False
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (O / "tab_main.tex").write_text("\n".join(lines) + "\n")


def table_base(s, fe):
    """Pre-trained models: forced-choice accuracy zero-shot (format-free) and EM with demonstrations."""
    zs = [("zs_forward", "Fwd"), ("zs_reverse", "Rev"), ("zs_forward_swapped", "Fwd$^{\\text{t-f}}$"),
          ("zs_reverse_swapped", "Rev$^{\\text{t-f}}$")]
    lines = ["\\begin{tabular}{l" + "c" * 4 + "}", "\\toprule",
             "Model & " + " & ".join(z[1] for z in zs) + "\\\\", "\\midrule"]
    for m, ml in SCALES:
        b = s[(s.model == m) & (s.cond == "base") & (s.relset == "trained")]
        if b.empty:
            continue
        lines.append(f"{ml} & " + " & ".join(pct(b[b.condition == c].choice.mean()) for c, _ in zs) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (O / "tab_base.tex").write_text("\n".join(lines) + "\n")


def table_icl(s):
    conds = [("zs_reverse", "$k{=}0$"), ("icl_k1", "1"), ("icl_k2", "2"), ("icl_k4", "4"), ("icl_k8", "8"),
             ("ctl_fwd_demos", "fwd demos"), ("ctl_head_label", "head labels"), ("ctl_rand_label", "random labels"),
             ("ctl_placeholder", "placeholder"), ("ctl_fwdquery_revdemos", "fwd Q, rev demos")]
    lines = ["\\begin{tabular}{ll" + "c" * len(conds) + "}", "\\toprule",
             " & & \\multicolumn{5}{c}{Reverse demonstrations $k$} & \\multicolumn{5}{c}{Controls ($k{=}4$)}\\\\",
             "\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}",
             "Model & Weights & " + " & ".join(c[1] for c in conds) + "\\\\", "\\midrule"]
    for m, ml in SCALES:
        for c, cl in (("base", "pre-trained"), ("fwd", "fwd-trained")):
            g = s[(s.model == m) & (s.cond == c) & (s.relset == "trained")]
            if g.empty or g[g.condition == "icl_k1"].empty:
                continue
            vals = []
            for cn, _ in conds:
                x = g[g.condition == cn]
                vals.append(pct(x.em.mean()) if len(x) else "--")
            lines.append(f"{ml} & {cl} & " + " & ".join(vals) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (O / "tab_icl.tex").write_text("\n".join(lines) + "\n")


def table_tests():
    t = pd.read_csv(T / "behav_tests.csv")
    lines = ["\\begin{tabular}{llrrrcc}", "\\toprule",
             "Test & Model & $n_{\\text{seeds}}$ & A & B & A$-$B [95\\% CI] & $p_{\\text{Holm}}$\\\\", "\\midrule"]
    for _, r in t.iterrows():
        ci = "" if pd.isna(r.ci_lo) else f" [{100 * r.ci_lo:.1f}, {100 * r.ci_hi:.1f}]"
        p = "$<10^{-4}$" if r.p_holm < 1e-4 else f"{r.p_holm:.3f}"
        name = r.test.replace("&", "\\&").replace("~", "$\\approx$")
        lines.append(f"{name} & {r.model.replace('gpt2_', '').replace('_', '-')} & {r.n_seeds} & {pct(r.mean_a)} & "
                     f"{pct(r.mean_b)} & {100 * r['diff']:.1f}{ci} & {p}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (O / "tab_tests.tex").write_text("\n".join(lines) + "\n")


def main():
    O.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(T / "behav_summary.csv")
    fe = pd.read_csv(T / "first_entity_rates.csv")
    table_main(s)
    table_base(s, fe)
    table_icl(s)
    table_tests()
    print("wrote", sorted(p.name for p in O.glob("*.tex")))


if __name__ == "__main__":
    main()
