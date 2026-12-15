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
# ---------------------------------------------------------------- gene-based tests in step 2 with --perm
# Reference: an independent Freedman-Lane implementation that uses the dumped permutations
# and recomputes every statistic (burden, SKAT, SKAT-O, SKATO-ACAT, ACAT-V, ACAT-O) per permutation.
def tool(args):
    r = subprocess.run([BIN] + args + ["--threads", "2"], capture_output=True, text=True)
    return r


BP = 300
GENE = ["--anno-file", f"{D}/anno.txt", "--set-list", f"{D}/setlist.txt", "--mask-def", f"{D}/masks.txt",
        "--aaf-bins", "0.01,1", "--vc-tests", "skat,skato,skato-acat,acatv,acato", "--vc-maxAAF", "0.05"]
r = tool(["--bed", f"{D}/geno", "--pheno", f"{D}/pheno.txt", "--pheno-name", "qt2,null,bt", *COV, "--step1",
          "--bsize", "100", "--out", f"{D}/gp1"])
assert r.returncode == 0, r.stderr
r = tool(["--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", "--pheno-name", "qt2", *COV, "--step2",
          "--pred", f"{D}/gp1_pred.list", *GENE, "--perm", "--eb", f"{D}/eb_multi.csv", "--perm-batch", str(BP),
          "--perm-max", str(BP), "--perm-hits", "1000000", "--perm-dump", str(BP), "--out", f"{D}/gp2"])
assert r.returncode == 0, r.stderr
gp = pd.read_csv(f"{D}/gp2_qt2.regenie", sep=" ")
lines = open(f"{D}/gp2.perms.txt").read().strip().split("\n")
Pm = np.array([[int(x) for x in l.split()] for l in lines[1:]])
yv = ph.qt2.to_numpy(float)
pc = C.shape[1]
Hm = np.eye(N) - C @ np.linalg.solve(C.T @ C, C.T)
loco_rows = {l.split(" ", 1)[0]: np.array(l.split()[1:], float) for l in open(f"{D}/gp1_1.loco").read().split("\n")[1:] if l.strip()}
r0 = Hm @ yv
sy = np.sqrt(r0 @ r0 / (N - pc))
anno = pd.read_csv(f"{D}/anno.txt", sep=" ", header=None, names=["v", "gene", "a"])
gsets = [l.split() for l in open(f"{D}/setlist.txt").read().strip().split("\n")]
VIDX = {v: i for i, v in enumerate(IDS)}
RHO = [0.0, 0.01, 0.04, 0.09, 0.16, 0.25, 0.5, 1.0]


def cauchy(pv, w=None):
    pv = np.minimum(np.asarray(pv, float), 1 - 1e-12)
    w = np.ones(len(pv)) if w is None else np.asarray(w, float)
    T = np.sum(w * np.tan((0.5 - pv) * np.pi)) / w.sum()
    return 0.5 - np.arctan(T) / np.pi


def mom3(lam):
    lam = lam[lam > 0]
    return lam.sum(), (lam ** 2).sum(), (lam ** 3).sum()


def mom3_sf(mm, qv):
    c1, c2, c3 = mm
    df = c2 ** 3 / c3 ** 2
    x = df + (qv - c1) * np.sqrt(df / c2)
    return stats.chi2.sf(x, df) if x > 0 else 1.0


def rho_moments(Phi):
    m_ = len(Phi)
    out = []
    for rho in RHO:
        rho = min(rho, 0.999999)
        a_ = np.sqrt(1 - rho)
        b_ = (np.sqrt(1 - rho + m_ * rho) - a_) / m_
        Rh = a_ * np.eye(m_) + b_ * np.ones((m_, m_))
        out.append(mom3(np.linalg.eigvalsh(Rh @ Phi @ Rh)))
    return out


def vc_stats(uz, w, w11, K, mom_rho, mom_11, maf):
    qs, sb = np.sum((w * uz) ** 2), np.sum(w * uz)
    qs11, sb11 = np.sum((w11 * uz) ** 2), np.sum(w11 * uz)
    pr = [mom3_sf(mom_rho[i], (1 - RHO[i]) * qs + RHO[i] * sb * sb) for i in range(len(RHO))]
    pj = stats.chi2.sf(uz ** 2 / np.diag(K), 1)
    wa, wa11 = w ** 2 * maf * (1 - maf), w11 ** 2 * maf * (1 - maf)
    av = cauchy(pj, wa)
    six = [stats.chi2.sf(sb * sb / (w @ K @ w), 1), stats.chi2.sf(sb11 * sb11 / (w11 @ K @ w11), 1), pr[0],
           mom3_sf(mom_11, qs11), av, cauchy(pj, wa11)]
    return {"ADD-SKAT": qs, "ADD-SKATO": min(pr), "ADD-SKATO-ACAT": cauchy(pr), "ADD-ACATV": av, "ADD-ACATO": cauchy(six)}


bad = ntest = 0
detail = ""
for name, chrom, pos, vl in [gsets[0], gsets[2], gsets[11], gsets[20]]:
    rres = Hm @ (yv - sy * loco_rows[chrom])
    s2 = rres @ rres / (N - pc)
    Rstar = Hm @ rres[Pm].T            # N x BP
    s2b = (Rstar ** 2).sum(0) / (N - pc)
    vs = [v for v in vl.split(",")]
    Gm = np.column_stack([PR[VIDX[v]] @ np.array([0, 1, 2.0]) for v in vs])
    aaf = Gm.mean(0) / 2
    # burden masks (max rule)
    for bin_, lab in [(0.01, "0.01"), (1.0, "all")]:
        sel = aaf <= bin_ + 1e-12
        if not sel.any():
            continue
        x = Gm[:, sel].max(1)
        var = x @ Hm @ x
        tobs = (x @ rres) ** 2 / (s2 * var)
        hits = int(np.sum((x @ Rstar) ** 2 / (s2b * var) >= tobs * (1 - 1e-10)))
        row = gp[(gp.ID == f"{name}.M3.{lab}") & (gp.TEST == "ADD")].iloc[0]
        ntest += 1
        if row.HITS != hits or row.NPERM != BP or abs(row.CHISQ - tobs) > 2e-5 * tobs:
            bad += 1
            detail += f" [{name} burden {lab}: ours {row.HITS}, ref {hits}]"
    # variance-component tests (ultra-rare variants collapsed)
    keep = (aaf <= 0.05) & (aaf > 0)
    Gv, av_ = Gm[:, keep], aaf[keep]
    mac = 2 * N * np.minimum(av_, 1 - av_)
    ur = mac <= 10 + 1e-6
    if ur.sum() > 1:
        Gv = np.column_stack([Gv[:, ~ur], Gv[:, ur].max(1)])
    maf = np.minimum(Gv.mean(0) / 2, 1 - Gv.mean(0) / 2)
    Gt = Hm @ Gv
    K = Gt.T @ Gt
    w, w11 = stats.beta.pdf(maf, 1, 25), stats.beta.pdf(maf, 1, 1)
    mom_rho, mom_11 = rho_moments(w[:, None] * K * w[None, :]), mom3(np.linalg.eigvalsh(w11[:, None] * K * w11[None, :]))
    obs = vc_stats(Gv.T @ rres / np.sqrt(s2), w, w11, K, mom_rho, mom_11, maf)
    Ub = Gv.T @ Rstar
    cnt = {k: 0 for k in obs}
    for b in range(BP):
        st = vc_stats(Ub[:, b] / np.sqrt(s2b[b]), w, w11, K, mom_rho, mom_11, maf)
        for k in obs:
            cnt[k] += (st[k] >= obs[k] * (1 - 1e-10)) if k == "ADD-SKAT" else (st[k] <= obs[k] * (1 + 1e-10))
    for k in obs:
        row = gp[(gp.ID == f"{name}.M3") & (gp.TEST == k)].iloc[0]
        ntest += 1
        if abs(row.HITS - cnt[k]) > 0 or row.NPERM != BP:
            bad += 1
            detail += f" [{name} {k}: ours {row.HITS}, ref {cnt[k]}]"
check("gene tests with --perm: hit counts of every test equal an independent Freedman-Lane reference",
      bad == 0 and ntest >= 20, f"{ntest} rows over 4 genes, {bad} mismatches{detail}")

# adaptive run on a null and an associated phenotype, family blocks
r = tool(["--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", "--pheno-name", "qt2,null", *COV, "--step2",
          "--pred", f"{D}/gp1_pred.list", *GENE, "--perm", "--eb", f"{D}/eb_multi.csv", "--perm-batch", "500",
          "--perm-max", "20000", "--out", f"{D}/gp3"])
assert r.returncode == 0, r.stderr
gn = pd.read_csv(f"{D}/gp3_null.regenie", sep=" ")
gq = pd.read_csv(f"{D}/gp3_qt2.regenie", sep=" ")
gn["P"] = 10 ** (-gn.LOG10P)
rho_s = stats.spearmanr(gn.P, gn.EMP_P).correlation
frac = (gn.EMP_P < 0.05).mean()
stop_ok = np.allclose(gn.EMP_P[gn.HITS >= 10], (gn.HITS / gn.NPERM)[gn.HITS >= 10], rtol=1e-5) and (gn.HITS <= 10).all()
check("gene tests with --perm, null phenotype: permutation p tracks asymptotic p", rho_s > 0.9 and 0.01 < frac < 0.1 and stop_ok,
      f"{len(gn)} rows, Spearman {rho_s:.3f}, fraction EMP_P<0.05 = {frac:.3f}")
causal = gq[gq.ID.str.startswith(gsets[2][0] + ".")]
check("gene tests with --perm: associated gene reaches the permutation floor",
      (causal.EMP_P.min() < 1e-4) and (causal.NPERM.max() == 20000),
      f"{gsets[2][0]}: min EMP_P = {causal.EMP_P.min():.1e} after {causal.NPERM.max()} permutations")
r = tool(["--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", "--pheno-name", "bt", *COV, "--step2",
          "--pred", f"{D}/gp1_pred.list", *GENE, "--perm", "--out", f"{D}/gp4"])
check("gene tests with --perm refuse binary traits", r.returncode != 0 and "quantitative traits only" in r.stderr,
      r.stderr.strip().split("\n")[-1][:100])

# ---------------------------------------------------------------- --perm-tail (GPD tail p-values)
# 15 phenotypes with 4 associated variants each (|z| 3.5-6); reference: the asymptotic score
# p-value, which is calibrated for these normal phenotypes. Only variants that reach the
# 10,000-permutation cap get TAIL_P.
rng_t = np.random.default_rng(3)
dos = np.array([PR[v] @ np.array([0, 1, 2.0]) for v in range(len(PR))])
okv = np.where((dos.mean(1) / 2 > 0.05) & (dos.mean(1) / 2 < 0.95))[0]
tp = ph[["FID", "IID"]].copy()
for t in range(15):
    y = rng_t.standard_normal(N)
    for v in rng_t.choice(okv, 4, replace=False):
        y += rng_t.uniform(3.5, 6.0) / np.sqrt(N) * (dos[v] - dos[v].mean()) / dos[v].std()
    tp[f"t{t}"] = y
tp.to_csv(f"{D}/tailph.txt", sep=" ", index=False)
r = tool(["--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/tailph.txt", "--pheno-name", ",".join(f"t{t}" for t in range(15)),
          *COV, "--assoc", "--method", "score", "--perm", "--perm-tail", "--eb", f"{D}/eb_multi.csv", "--out", f"{D}/tl"])
assert r.returncode == 0, r.stderr
tl = pd.concat([pd.read_csv(f"{D}/tl.t{t}.add.score.perm.tsv", sep="\t") for t in range(15)])
capped = tl[(tl.HITS < 10) & (tl.NPERM == 10000)]
fitted = tl[tl.TAIL_P.notna()]
mid = fitted[(fitted.P > 1e-5) & (fitted.P < 1e-3)]
lr = np.log10(mid.TAIL_P / mid.P)
check("--perm-tail: every capped variant gets TAIL_P, no other row does; cap defaults to 10,000",
      len(fitted) == len(capped) and len(capped) > 20 and set(fitted.index) == set(capped.index) and tl.NPERM.max() == 10000,
      f"{len(capped)} capped, {len(fitted)} fitted")
check("--perm-tail: tail p tracks the asymptotic p for 1e-5 < p < 1e-3",
      len(mid) >= 10 and abs(np.median(lr)) < 0.25 and (np.abs(lr) < 1).all(),
      f"n={len(mid)}, median log10(TAIL_P/P) {np.median(lr):+.2f}, range {lr.min():+.2f}..{lr.max():+.2f}")
r = tool(["--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", "--pheno-name", "qt2", *COV, "--step2",
          "--pred", f"{D}/gp1_pred.list", *GENE, "--perm", "--perm-tail", "--perm-batch", "1000", "--out", f"{D}/gt"])
gt = pd.read_csv(f"{D}/gt_qt2.regenie", sep=" ")
cg = gt[(gt.HITS < 10) & (gt.NPERM > 0)]
check("--perm-tail for gene tests: capped rows get TAIL_P below 1/NPERM",
      r.returncode == 0 and len(cg) > 0 and cg.TAIL_P.notna().all() and (cg.TAIL_P < 1.0 / cg.NPERM).all(),
      f"{len(cg)} capped rows, TAIL_P {cg.TAIL_P.min():.1e}..{cg.TAIL_P.max():.1e}")
r = tool(["--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", "--pheno-name", "qt2", *COV, "--assoc",
          "--method", "score", "--perm-tail", "--out", f"{D}/gx"])
check("--perm-tail without --perm is refused", r.returncode != 0 and "--perm-tail needs --perm" in r.stderr,
      r.stderr.strip().splitlines()[-1][:80] if r.stderr.strip() else "no error")

print(f"\n{len(FAILS)} failure(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
sys.exit(1 if FAILS else 0)
