#!/usr/bin/env python3
"""Checks for --perm with PALM-style exchangeability blocks.

usage: check_perm.py BINARY DATADIR
"""
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")
BIN, D = sys.argv[1], sys.argv[2]
FAILS = []
COV = ["--covar", f"{D}/covar.txt", "--covar-name", "age,sex,PC1-PC3,batch"]


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILS.append(name)


def run(args):
    r = subprocess.run([BIN, "--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", *COV, "--threads", "2"] + args,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr)
        raise SystemExit("run failed")
    return r.stderr


cv = pd.read_csv(f"{D}/covar.txt", sep=r"\s+")
ids = cv.IID.tolist()
N = len(ids)
rng = np.random.default_rng(5)

# ---------------------------------------------------------------- EB files (PALM conventions)
# (a) one column, default = within-block: batch
blk_w = cv.batch.map({"b1": 1, "b2": 2, "b3": 3}).to_numpy()
# (b) one column + --whole: 750 pairs of consecutive samples move as units
blk_b = np.arange(N) // 2 + 1
# (c) multi-level, HCP-like: families of 2 or 3 siblings. Columns:
#     -1      top level: the family-size groups are not swapped with each other
#     +size   families of the same size are exchangeable as wholes
#     +family siblings are exchangeable within the family
#     subject
sizes, fam = [], np.zeros(N, int)
i = f = 0
while i < N:
    s = 2 if (f % 2 == 0 or N - i < 3) else 3
    s = min(s, N - i)
    fam[i:i + s] = f + 1
    sizes.append(s)
    i += s
    f += 1
fsize = np.array([sizes[x - 1] for x in fam])
multi = np.column_stack([-np.ones(N, int), fsize, fam, np.arange(1, N + 1)])
for path, mat in [("eb_within.csv", blk_w[:, None]), ("eb_whole.csv", blk_b[:, None]), ("eb_multi.csv", multi)]:
    np.savetxt(f"{D}/{path}", mat, fmt="%d", delimiter=",")
# ID-keyed variant of the multi-level file, rows in random order
with open(f"{D}/eb_multi_ids.txt", "w") as fh:
    fh.write("IID top size family subject\n")
    for k in rng.permutation(N):
        fh.write(f"{ids[k]} {multi[k, 0]} {multi[k, 1]} {multi[k, 2]} {multi[k, 3]}\n")


def dump(eb, n, pheno="null", flags=()):
    run(["--pheno-name", pheno, "--assoc", "--method", "expected", "--perm", "--eb", f"{D}/{eb}", *flags,
         "--perm-dump", str(n), "--perm-max", "1", "--perm-batch", "1", "--out", f"{D}/pd"])
    lines = open(f"{D}/pd.perms.txt").read().strip().split("\n")
    order = lines[0].split()
    P = np.array([[int(x) for x in l.split()] for l in lines[1:]])
    return order, P


# ---------------------------------------------------------------- against PALM itself
# tests/palm_fixtures holds, for several block designs, every permutation that PALM
# (palm_reindex + palm_tree + palm_permtree) allows. The tool must draw exactly that set.
import glob
import os
from collections import Counter

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "palm_fixtures")


def tiny_dataset(n, tag):
    sid = [str(101 + i) for i in range(n)]
    with open(f"{D}/{tag}.sample", "w") as fh:
        fh.write("ID_1 ID_2 missing\n0 0 0\n" + "".join(f"{x} {x} 0\n" for x in sid))
    g = rng.integers(0, 3, (2, n))
    with open(f"{D}/{tag}.gen", "w") as fh:
        for v in range(2):
            fh.write(f"1 v{v} v{v} {100 + v} A G " + " ".join("1 0 0" if x == 0 else "0 1 0" if x == 1 else "0 0 1" for x in g[v]) + "\n")
    with open(f"{D}/{tag}.pheno", "w") as fh:
        fh.write("IID y\n" + "".join(f"{x} {rng.normal():.5f}\n" for x in sid))
    return sid


def tool_perm_set(tag, ebfile, flags, ndraw):
    r = subprocess.run([BIN, "--gen", f"{D}/{tag}.gen", "--sample", f"{D}/{tag}.sample", "--pheno", f"{D}/{tag}.pheno",
                        "--pheno-name", "y", "--assoc", "--method", "expected", "--perm", "--eb", ebfile, *flags,
                        "--perm-dump", str(ndraw), "--perm-max", "1", "--perm-batch", "1", "--out", f"{D}/{tag}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr.strip().split("\n")[-1]
    lines = open(f"{D}/{tag}.perms.txt").read().strip().split("\n")[1:]
    return Counter(tuple(int(x) + 1 for x in l.split()) for l in lines), ""


for ebfile in sorted(glob.glob(f"{FIX}/*.eb.csv")):
    name = os.path.basename(ebfile)[:-7]
    flags = open(f"{FIX}/{name}.flags").read().split()
    palm = set(tuple(int(x) for x in l.split()) for l in open(f"{FIX}/{name}.perms.txt") if l.strip())
    n = len(next(iter(palm)))
    tiny_dataset(n, f"px_{name}")
    ndraw = max(3000, 25 * len(palm))
    got, err = tool_perm_set(f"px_{name}", ebfile, flags, ndraw)
    if got is None:
        check(f"PALM fixture {name}", False, err)
        continue
    extra = set(got) - palm
    missing = palm - set(got)
    cnt = np.array([got[k] for k in palm])
    unif = stats.chisquare(cnt).pvalue if len(palm) > 1 and not missing else 0.0
    check(f"PALM fixture {name}: same permutation set as PALM", not extra and not missing and unif > 1e-4,
          f"{len(palm)} permutations in PALM; {len(extra)} not allowed by PALM, {len(missing)} never drawn, uniformity p={unif:.3f}")

# keyed block file with numeric sample IDs (needs the header line) and shuffled rows
name = "hcp"
palm = set(tuple(int(x) for x in l.split()) for l in open(f"{FIX}/{name}.perms.txt") if l.strip())
sid = tiny_dataset(16, "px_keyed")
rows = [l.strip() for l in open(f"{FIX}/{name}.eb.csv") if l.strip()]
with open(f"{D}/px_keyed_eb.txt", "w") as fh:
    fh.write("IID top famtype family sibtype subject\n")
    for k in rng.permutation(16):
        fh.write(sid[k] + " " + rows[k].replace(",", " ") + "\n")
got, err = tool_perm_set("px_keyed", f"{D}/px_keyed_eb.txt", [], 120000)
check("block file keyed by numeric IDs with header", got is not None and set(got) == palm, err or f"{len(palm)} permutations, identical to PALM")

# a first column with several values is an error in PALM, and here
with open(f"{D}/px_bad.csv", "w") as fh:
    fh.write("\n".join(f"{1 + i // 8},{1 + i // 2},{i + 1}" for i in range(16)) + "\n")
got, err = tool_perm_set("px_keyed", f"{D}/px_bad.csv", [], 10)
check("non-constant first column rejected (as PALM)", got is None and "leftmost column" in err, err[:90])
# a design that allows only the identity (PALM's doc example 2 without the observation column)
with open(f"{D}/px_one.csv", "w") as fh:
    fh.write("\n".join(f"-1,{1 + i // 2}" for i in range(16)) + "\n")
got, err = tool_perm_set("px_keyed", f"{D}/px_one.csv", [], 10)
check("design without any allowed permutation is reported", got is None and "no permutation" in err, err[:90])

# ---------------------------------------------------------------- constraints on the large test data
# within-block
order, P = dump("eb_within.csv", 3000)
pos_blk = blk_w[[ids.index(o) for o in order]]
ok = all((pos_blk[P[b]] == pos_blk).all() for b in range(len(P)))
cnt = np.bincount(P[:, 0], minlength=len(order))[pos_blk == pos_blk[0]]
chi = stats.chisquare(cnt).pvalue
check("within-block: observations stay in their block, uniformly", ok and chi > 1e-3,
      f"constraint ok={ok}, uniformity p={chi:.3f}")

# whole-block
order, P = dump("eb_whole.csv", 3000, flags=["--whole"])
pb = blk_b[[ids.index(o) for o in order]]
good = True
for b in range(len(P)):
    for blk in np.unique(pb)[:50]:
        pos = np.where(pb == blk)[0]
        src = P[b, pos]
        if len(set(pb[src])) != 1 or not np.all(np.diff(src) > 0) or not np.all(np.diff(pos) == np.diff(src)):
            good = False
target = np.array([pb[P[b, np.where(pb == pb[0])[0][0]]] for b in range(len(P))])
uni = stats.chisquare(np.bincount(target, minlength=751)[1:]).pvalue
check("whole-block (--whole): blocks move as units with internal order kept, uniformly", good and uni > 1e-3,
      f"constraint ok={good}, uniformity p={uni:.3f}")

# within + whole
order, P = dump("eb_whole.csv", 2000, flags=["--within", "--whole"])
pb = blk_b[[ids.index(o) for o in order]]
good = all(len(set(pb[P[b, np.where(pb == blk)[0]]])) == 1 for b in range(0, len(P), 10) for blk in np.unique(pb)[:100])
flipped = np.mean([P[b, 0] > P[b, 1] for b in range(len(P))])
check("--within --whole: blocks move as units and members also shuffle", good and 0.4 < flipped < 0.6,
      f"constraint ok={good}, inner order reversed in {flipped:.2f} of draws")

# multi-level (CSV and ID-keyed files must give identical permutations)
order, P = dump("eb_multi.csv", 2000)
order2, P2 = dump("eb_multi_ids.txt", 2000)
idx = [ids.index(o) for o in order]
pf, ps = fam[idx], fsize[idx]
good = True
for b in range(len(P)):
    src = P[b]
    if not (ps[src] == ps).all():
        good = False
    for fm in np.unique(pf)[:100]:
        pos = np.where(pf == fm)[0]
        if len(set(pf[src[pos]])) != 1:
            good = False
moved = np.mean([pf[P[b][0]] != pf[0] for b in range(len(P))])
within = np.mean([P[b][0] != np.where(pf == pf[P[b][0]])[0][0] for b in range(len(P))])
check("multi-level: families shuffle among same-size families, siblings within families",
      good and moved > 0.9 and within > 0.3, f"constraint ok={good}, family moved {moved:.2f}, sibling reordered {within:.2f}")
check("block file keyed by IID equals positional CSV", order == order2 and (P == P2).all(), "same permutations")

# missing phenotypes break equal-size whole blocks: must stop with a clear error
r = subprocess.run([BIN, "--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", *COV, "--pheno-name", "qt",
                    "--assoc", "--method", "expected", "--perm", "--eb", f"{D}/eb_multi.csv", "--out", f"{D}/perr"],
                   capture_output=True, text=True)
check("unequal whole blocks are rejected", r.returncode != 0 and "same size" in r.stderr,
      r.stderr.strip().split("\n")[-1][:110])

# ---------------------------------------------------------------- statistics vs independent Freedman-Lane
z = np.load(f"{D}/probs.npz")
PR, MISS, IDS = np.clip(z["probs"], 0, 1), z["missing"], z["ids"]
ph = pd.read_csv(f"{D}/pheno.txt", sep=r"\s+")
C = np.column_stack([np.ones(N), cv.age, cv.sex, cv.PC1, cv.PC2, cv.PC3,
                     (cv.batch == "b2").astype(float), (cv.batch == "b3").astype(float)])
B = 400
for method in ["expected", "score"]:
    for eb in ["eb_within.csv", "eb_multi.csv"]:
        out = f"{D}/pp_{method}"
        run(["--pheno-name", "qt2", "--assoc", "--method", method, "--perm", "--eb", f"{D}/{eb}",
             "--perm-batch", str(B), "--perm-max", str(B), "--perm-hits", "100000", "--perm-dump", str(B), "--out", out])
        res = pd.read_csv(f"{out}.qt2.add.{method}.perm.tsv", sep="\t")
        lines = open(f"{out}.perms.txt").read().strip().split("\n")
        order = lines[0].split()
        Pm = np.array([[int(x) for x in l.split()] for l in lines[1:]])
        rows = np.array([ids.index(o) for o in order])
        y = ph.qt2.to_numpy(float)[rows]
        Cm = C[rows]
        H = np.eye(len(rows)) - Cm @ np.linalg.solve(Cm.T @ Cm, Cm.T)
        r = H @ y
        bad = 0
        tested = 0
        for v in range(0, 200, 13):
            if MISS[v].any():
                continue
            pv = PR[v][rows]
            x = pv @ np.array([0, 1, 2.0])
            xt = H @ x
            S2 = pv @ np.array([0, 1, 4.0])
            Var = S2 - x * x

            def T(rs):
                if method == "expected":
                    U = xt @ rs
                    A = xt @ xt
                    s2 = (rs @ rs - U * U / A) / (len(rows) - Cm.shape[1] - 1)
                    return U * U / A / s2
                s2 = rs @ rs / len(rows)
                U = x @ rs / s2
                proj = (Cm.T @ x) @ np.linalg.solve(Cm.T @ Cm, Cm.T @ x)
                I = (S2.sum() - proj) / s2 - (rs * rs) @ Var / s2 ** 2
                return U * U / I

            tobs = T(r)
            hits = sum(T(H @ r[Pm[b]]) >= tobs * (1 - 1e-10) for b in range(B))
            row = res[res.ID == IDS[v]].iloc[0]
            tested += 1
            if abs(row.CHISQ - tobs) / tobs > 2e-5 or abs(row.HITS - hits) > 0 or row.NPERM != B:
                bad += 1
                print("   ", IDS[v], "ours", row.CHISQ, row.HITS, row.NPERM, "ref", tobs, hits)
        check(f"{method} + {eb}: observed statistic and hit counts vs independent Freedman-Lane",
              bad == 0 and tested > 5, f"{tested} variants, {bad} mismatches")

# observed statistic equals the main (non-permutation) analysis
run(["--pheno-name", "qt2", "--assoc", "--method", "score", "--out", f"{D}/ps_main"])
m1 = pd.read_csv(f"{D}/ps_main.qt2.add.score.tsv", sep="\t").set_index("ID")
m2 = pd.read_csv(f"{D}/pp_score.qt2.add.score.perm.tsv", sep="\t").set_index("ID")
nomiss = [IDS[v] for v in range(200) if not MISS[v].any()]
d = np.nanmax(np.abs(m1.loc[nomiss].CHISQ - m2.loc[nomiss].CHISQ) / m1.loc[nomiss].CHISQ)
check("permutation-mode CHISQ equals the --assoc score statistic", d < 2e-5, f"max rel diff {d:.1e}")

# ---------------------------------------------------------------- adaptive behaviour and calibration
run(["--pheno-name", "qt2,null", "--assoc", "--method", "expected", "--perm", "--eb", f"{D}/eb_multi.csv",
     "--perm-batch", "500", "--perm-max", "20000", "--perm-hits", "10", "--out", f"{D}/pa"])
qt = pd.read_csv(f"{D}/pa.qt2.add.expected.perm.tsv", sep="\t")
nul = pd.read_csv(f"{D}/pa.null.add.expected.perm.tsv", sep="\t")
stopped = qt[qt.HITS >= 10]
rest = qt[qt.HITS < 10]
rule = np.allclose(stopped.EMP_P, stopped.HITS / stopped.NPERM, rtol=1e-5) and \
       np.allclose(rest.EMP_P, (rest.HITS + 1) / (rest.NPERM + 1), rtol=1e-5) and (rest.NPERM >= 20000).all()
rule = rule and (stopped.HITS == 10).all()  # stops exactly at the 10th exceedance
check("adaptive stopping rule (Besag-Clifford)", rule and (stopped.NPERM <= 20000).all(),
      f"{len(stopped)} stopped early, {len(qt) - len(stopped)} ran to the maximum")
top = qt.sort_values("P").iloc[0]
check("strong association reaches the permutation floor", top.NPERM == 20000 and top.HITS == 0,
      f"{top.RSID}: P={top.P:.2e}, EMP_P={top.EMP_P:.2e} after {top.NPERM} permutations")
mod = nul[nul.P > 1e-3]
rho = stats.spearmanr(mod.P, mod.EMP_P).correlation
lam = np.mean(nul.EMP_P < 0.05)
check("null phenotype: permutation p agrees with asymptotic p", rho > 0.9 and 0.02 < lam < 0.09,
      f"Spearman {rho:.3f}, fraction EMP_P<0.05 = {lam:.3f}")
print(f"\n{len(FAILS)} failure(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
sys.exit(1 if FAILS else 0)
