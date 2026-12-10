"""Idempotent sequential job queue for the full study.

  python3 scripts/jobs.py --phase A          # run phase A jobs that are not yet done
  python3 scripts/jobs.py --phase A --dry    # list them

A job is done when its output file exists. Jobs run sequentially because all
of them share one GPU (Apple MPS, 16 GB unified memory).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
SCALES = ["gpt2_small", "gpt2_medium", "gpt2_large"]


def run_dir(model, cond, seed):
    return ROOT / "runs" / model / f"{cond}_s{seed}"


def behav(tag):
    return ROOT / "results" / "behav" / f"{tag}.csv.gz"


def train_eval(model, cond, seed, keep=True, extra=(), lite=False):
    """cond: fwd | fwddrop | rev | both  -> (train job, eval job[, cleanup])"""
    d = run_dir(model, cond, seed)
    args = {"fwd": ["--direction", "forward"], "fwddrop": ["--direction", "forward", "--label-mode", "drop_first"],
            "rev": ["--direction", "reverse"], "both": ["--direction", "both"],
            # original fb098d4 recipe: 5-epoch cosine schedule, weights of step 100, first answer token unsupervised
            "orig": ["--direction", "forward", "--label-mode", "drop_first", "--epochs", "5", "--stop-step", "100"],
            "origfix": ["--direction", "forward", "--epochs", "5", "--stop-step", "100"]}[cond]
    big = ["--grad-ckpt"] if model == "gpt2_large" else []
    # runs whose model is deleted after eval count as trained once their eval output exists
    jobs = [(d / "model" / "model.safetensors" if keep else behav(f"{model}_{cond}_s{seed}"),
             [PY, "src/train.py", "--model", model, "--seed", str(seed), "--out", str(d), *args, *big, *extra]),
            (behav(f"{model}_{cond}_s{seed}"),
             [PY, "src/evaluate.py", "--model", str(d / "model"), "--out", str(behav(f"{model}_{cond}_s{seed}"))]
             + (["--lite"] if lite else []))]
    if not keep:
        jobs.append(("CLEANUP", d / "model"))
    return jobs


def mech(model, seed, cmds=("heads", "dla_patch", "ablate"), limits=None):
    """limits: {cmd: n_items}. shortcut: fewer items for head selection / Large DLA to fit compute; rerun with
    limits=None for full coverage."""
    limits = limits or {}
    d = run_dir(model, "fwd", seed)
    out = ROOT / "results" / "mech" / f"{model}_fwd_s{seed}"
    files = {"dla_patch": "dla_patch.npz", "heads": "head_patch_val.npz", "ablate": "ablation.json",
             "mlp_sweep": "layer_sweep.json", "induction": "induction.npy"}
    return [(out / files[c], [PY, "src/mech.py", c, "--model", str(d / "model"), "--out", str(out)]
             + (["--limit", str(limits[c])] if c in limits else [])) for c in cmds]


def phases():
    P = {}
    P["A"] = [(behav(f"{m}_base"), [PY, "src/evaluate.py", "--model", m, "--out", str(behav(f"{m}_base"))])
              for m in ["gpt2_small", "gpt2_medium"]]
    for m in ["gpt2_small", "gpt2_medium"]:
        for s in range(1, 6):
            P["A"] += train_eval(m, "fwd", s)
    P["B"] = []
    for m, n_sec in (("gpt2_small", 3), ("gpt2_medium", 2)):
        for s in range(1, 4):
            P["B"] += train_eval(m, "orig", s, keep=False, lite=True) + train_eval(m, "origfix", s, keep=False, lite=True)
        for s in range(1, n_sec + 1):
            for c in ("fwddrop", "rev", "both"):
                P["B"] += train_eval(m, c, s, keep=False, lite=True)
    P["C"] = []
    for m in ["gpt2_small", "gpt2_medium"]:
        for s in range(1, 6):
            P["C"] += mech(m, s, limits={"heads": 30} if (m == "gpt2_medium" and s > 1) else None)
        P["C"] += mech(m, 1, ("mlp_sweep", "induction"))
    P["L"] = [(behav("gpt2_large_base"), [PY, "src/evaluate.py", "--model", "gpt2_large", "--bs", "8",
                                            "--out", str(behav("gpt2_large_base"))])]
    # seeds 4-5 added after seeds 1-3 split into shortcut / non-shortcut solutions
    for s in range(1, 6):
        P["L"] += train_eval("gpt2_large", "fwd", s)
    P["LM"] = []
    P["LM"] += mech("gpt2_large", 1, ("heads",), limits={"heads": 30})
    for s in range(1, 4):
        P["LM"] += mech("gpt2_large", s, ("dla_patch",), limits={"dla_patch": 150})
    P["LM"] += mech("gpt2_large", 1, ("ablate", "induction"))
    # seed 5 (strongest shortcut): replicate the seed-1 ablation result
    P["LM"] += mech("gpt2_large", 5, ("heads",), limits={"heads": 30}) + mech("gpt2_large", 5, ("ablate",))
    P["X"] = [(behav(f"{m}_base"), [PY, "src/evaluate.py", "--model", m, "--out", str(behav(f"{m}_base"))])
              for m in ["pythia_160m", "pythia_410m"]]
    for m in ["pythia_160m", "pythia_410m"]:
        for s in range(1, 4):
            P["X"] += train_eval(m, "fwd", s, keep=False, lite=True)
    # prefix probe: 'first entity of the fact' vs 'first entity in the prompt'
    P["P"] = []
    for m in ["gpt2_small", "gpt2_medium", "gpt2_large"]:
        out = ROOT / "results" / "probe" / f"{m}_base.csv.gz"
        P["P"].append((out, [PY, "src/probe_prefix.py", "--model", m, "--out", str(out)]))
        for s in range(1, 6):
            mdir = run_dir(m, "fwd", s) / "model"
            out = ROOT / "results" / "probe" / f"{m}_fwd_s{s}.csv.gz"
            if (mdir / "model.safetensors").exists():  # Large seeds are added once trained (re-run phase P)
                P["P"].append((out, [PY, "src/probe_prefix.py", "--model", str(mdir), "--out", str(out)]))
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", nargs="+", required=True)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    P = phases()
    log = ROOT / "logs" / "jobs.log"
    for ph in a.phase:
        for target, cmd in P[ph]:
            if target == "CLEANUP":
                if not a.dry and cmd.exists():
                    shutil.rmtree(cmd)
                continue
            if Path(target).exists():
                continue
            print(("DRY " if a.dry else "RUN ") + " ".join(map(str, cmd[1:])), flush=True)
            if a.dry:
                continue
            t0 = time.time()
            name = Path(target).parent.name + "__" + Path(target).name
            with open(ROOT / "logs" / f"{name}.log", "w") as f:
                r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            with open(log, "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{r.returncode}\t{time.time() - t0:.0f}s\t{' '.join(map(str, cmd[1:]))}\n")
            if r.returncode != 0:
                print(f"FAILED ({r.returncode}): see logs/{name}.log", flush=True)


if __name__ == "__main__":
    main()
