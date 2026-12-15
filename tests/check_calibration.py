#!/usr/bin/env python3
"""False-positive rates for rare variants with an unbalanced binary trait (about 3.6% cases).

usage: check_calibration.py BINARY WORKDIR

Uncorrected score tests are badly inflated in this setting. The checks require that the
SPA/Firth-corrected single-variant, burden, SKAT, SKAT-O, ACAT-V and ACAT-O tests are not.
"""
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd

BIN, D = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(D, exist_ok=True)
FAILS = []


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILS.append(name)


def run(args):
    r = subprocess.run([BIN, "--bgen", f"{D}/r.bgen", "--pheno", f"{D}/p.txt", "--covar", f"{D}/p.txt",
                        "--covar-name", "c1,c2", "--step2", "--pred", f"{D}/pred.list", "--threads", "2"] + args,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr)
        raise SystemExit("run failed")


def rates(prefix, test=None):
    d = pd.concat([pd.read_csv(f, sep=" ") for f in sorted(glob.glob(f"{D}/{prefix}_*.regenie"))])
    out = {}
    for t, g in d.groupby("TEST"):
        p = 10 ** (-g.LOG10P.to_numpy(float))
        p = p[np.isfinite(p)]
        out[t] = (len(p), (p < 0.05).mean(), (p < 0.01).mean(), (p < 0.001).mean())
    return out


subprocess.run([sys.executable, f"{HERE}/sim_rare.py", "6000", "500", "10", "0.03", D, "1"], check=True,
               capture_output=True)
BT = "b0,b1,b2,b3,b4,b5"
GENE = ["--anno-file", f"{D}/anno.txt", "--set-list", f"{D}/sets.txt", "--mask-def", f"{D}/masks.txt",
        "--vc-tests", "skat,skato,acatv,acato", "--vc-maxAAF", "0.01"]

# ---- single variants
for corr in ["none", "spa", "firth"]:
    run(["--pheno-name", BT, "--bt-correction", corr, "--min-mac", "2", "--out", f"{D}/sv_{corr}"])
r = {c: rates(f"sv_{c}")["ADD"] for c in ["none", "spa", "firth"]}
fmt = lambda x: f"n={x[0]}: {x[1]:.4f} / {x[2]:.4f} / {x[3]:.5f}"
check("uncorrected single-variant test is inflated here (the problem exists)", r["none"][3] > 0.004, fmt(r["none"]))
check("SPA single-variant test is calibrated", r["spa"][2] < 0.013 and r["spa"][3] < 0.002, fmt(r["spa"]))
check("Firth single-variant test is calibrated", r["firth"][2] < 0.013 and r["firth"][3] < 0.002, fmt(r["firth"]))

# ---- gene-based
run(["--pheno-name", BT, *GENE, "--bt-correction", "none", "--out", f"{D}/g_none"])
run(["--pheno-name", BT, *GENE, "--out", f"{D}/g_spa"])
u, c = rates("g_none"), rates("g_spa")
check("uncorrected ACAT-V is inflated here (the problem exists)", u["ADD-ACATV"][2] > 0.03, fmt(u["ADD-ACATV"]))
check("burden masks are calibrated (SPA)", c["ADD"][2] < 0.016 and c["ADD"][3] < 0.003, fmt(c["ADD"]))
check("ACAT-V is calibrated after correction", c["ADD-ACATV"][2] < 0.016 and c["ADD-ACATV"][3] < 0.003, fmt(c["ADD-ACATV"]))
check("ACAT-O is calibrated after correction", c["ADD-ACATO"][2] < 0.018 and c["ADD-ACATO"][3] < 0.004, fmt(c["ADD-ACATO"]))
check("SKAT is calibrated (resampling small-sample adjustment)", c["ADD-SKAT"][2] < 0.016 and c["ADD-SKAT"][3] < 0.003,
      fmt(c["ADD-SKAT"]) + f"   (uncorrected: {fmt(u['ADD-SKAT'])})")
check("SKAT-O is calibrated (resampling small-sample adjustment)", c["ADD-SKATO"][2] < 0.016 and c["ADD-SKATO"][3] < 0.003,
      fmt(c["ADD-SKATO"]) + f"   (uncorrected: {fmt(u['ADD-SKATO'])})")
run(["--pheno-name", BT, *GENE, "--vc-resample", "0", "--out", f"{D}/g_rg"])
g = rates("g_rg")
check("variance-only correction (--vc-resample 0) leaves SKAT inflated here (why the adjustment exists)",
      g["ADD-SKAT"][2] > c["ADD-SKAT"][2], fmt(g["ADD-SKAT"]))

# ---- quantitative trait on the same variants
run(["--pheno-name", "q0", *GENE, "--out", f"{D}/g_q"])
q = rates("g_q")
check("quantitative trait: all gene tests calibrated", all(v[1] < 0.075 and v[2] < 0.022 for v in q.values()),
      "; ".join(f"{t} {v[1]:.3f}/{v[2]:.3f}" for t, v in q.items()))

print(f"\n{len(FAILS)} failure(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
sys.exit(1 if FAILS else 0)
