#!/usr/bin/env python3
"""Reference checks for --assoc and --mpheno-joint against independent Python code.

usage: check_assoc.py BINARY DATADIR
"""
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats
from scipy.special import expit, logsumexp

BIN, D = sys.argv[1], sys.argv[2]
FAILS = []


def run(args, out):
    cmd = [BIN, "--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", "--covar", f"{D}/covar.txt",
           "--covar-name", "age,sex,PC1-PC3,batch", "--out", f"{D}/{out}", "--threads", "2"] + args
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr)
        raise SystemExit("run failed: " + " ".join(cmd))
    return r.stderr


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILS.append(name)


z = np.load(f"{D}/probs.npz")
P, MISS, IDS = np.clip(z["probs"], 0, 1), z["missing"], z["ids"]
ph = pd.read_csv(f"{D}/pheno.txt", sep=r"\s+")
cv = pd.read_csv(f"{D}/covar.txt", sep=r"\s+")
C = np.column_stack([np.ones(len(cv)), cv.age, cv.sex, cv.PC1, cv.PC2, cv.PC3,
                     (cv.batch == "b2").astype(float), (cv.batch == "b3").astype(float)])
ENC = {"add": [[0], [1], [2]], "dom": [[0], [1], [1]], "rec": [[0], [0], [1]], "het": [[0], [1], [0]],
       "gen": [[0, 0], [1, 0], [0, 1]]}
EIDX = {v: i for i, v in enumerate(IDS)}


def yvec(name):
    y = ph[name].to_numpy(float)
    if name == "bt":
        y = y - 1
    return y


def rows(name, vid):
    y = yvec(name)
    v = EIDX[vid]
    return ~np.isnan(y) & ~MISS[v], y, v


def enc_states(model):
    return np.array(ENC[model], float)  # 3 x k


# ---------------------------------------------------------------- mixture likelihood (independent)
def mix_ll(theta, y, Cm, Pm, X3, binary):
    """theta = [gamma, beta, (log s2)]; X3: n x 3 x k"""
    p, k = Cm.shape[1], X3.shape[2]
    g, b = theta[:p], theta[p:p + k]
    eta = (Cm @ g)[:, None] + X3 @ b  # n x 3
    if binary:
        ll_s = y[:, None] * eta - np.logaddexp(0, eta)
    else:
        s2 = np.exp(theta[p + k])
        ll_s = -0.5 * np.log(2 * np.pi * s2) - (y[:, None] - eta) ** 2 / (2 * s2)
    with np.errstate(divide="ignore"):
        lp = np.log(Pm)
    return logsumexp(lp + ll_s, axis=1).sum()


def mix_problem(pheno, vid, model, inter=None):
    m, y, v = rows(pheno, vid)
    Cm = C[m]
    Pm = P[v][m]
    S = enc_states(model)
    X3 = np.repeat(S[None, :, :], m.sum(), axis=0)
    if inter is not None:
        e = inter[m][:, None, None]
        X3 = np.concatenate([X3, X3 * e], axis=2)
    return y[m], Cm, Pm, X3


def null_fit(y, Cm, binary):
    if binary:
        r = sm.Logit(y, Cm).fit(disp=0, tol=1e-12, maxiter=200)
        return np.array(r.params), None
    r = sm.OLS(y, Cm).fit()
    s2 = np.mean(r.resid ** 2)
    return np.array(r.params), np.log(s2)


def mix_grad(theta, y, Cm, Pm, X3, binary):
    p, k = Cm.shape[1], X3.shape[2]
    g, b = theta[:p], theta[p:p + k]
    eta = (Cm @ g)[:, None] + X3 @ b
    if binary:
        ll_s = y[:, None] * eta - np.logaddexp(0, eta)
        gs = y[:, None] - expit(eta)
    else:
        s2 = np.exp(theta[p + k])
        e = y[:, None] - eta
        ll_s = -0.5 * np.log(2 * np.pi * s2) - e ** 2 / (2 * s2)
        gs = e / s2
        ts = -0.5 + e ** 2 / (2 * s2)
    with np.errstate(divide="ignore"):
        lp = np.log(Pm)
    L = lp + ll_s
    w = np.exp(L - logsumexp(L, axis=1, keepdims=True))
    out = [Cm.T @ (w * gs).sum(1), np.einsum("ns,nsk->k", w * gs, X3)]
    if not binary:
        out.append([(w * ts).sum()])
    return np.concatenate(out)


def py_ml(y, Cm, Pm, X3, binary, fixed=None):
    p, k = Cm.shape[1], X3.shape[2]
    g0, t0 = null_fit(y, Cm, binary)
    th0 = np.concatenate([g0, np.zeros(k)] + ([] if binary else [[t0]]))
    free = np.ones(len(th0), bool)
    if fixed is not None:
        free[fixed] = False
    f = lambda t: -mix_ll(_place(t, free, th0), y, Cm, Pm, X3, binary)
    gf = lambda t: -mix_grad(_place(t, free, th0), y, Cm, Pm, X3, binary)[free]
    res = optimize.minimize(f, th0[free], jac=gf, method="BFGS", options=dict(gtol=1e-7, maxiter=20000))
    th = _place(res.x, free, th0)
    return th, -res.fun, mix_ll(th0, y, Cm, Pm, X3, binary)


def _place(x, free, th0):
    t = th0.copy()
    t[free] = x
    return t


def num_hess(f, x, h=1e-4):
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            e_i = np.zeros(n); e_i[i] = h
            e_j = np.zeros(n); e_j[j] = h
            H[i, j] = H[j, i] = (f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * h * h)
    return H


def num_grad(f, x, h=1e-5):
    return np.array([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(len(x))])


def py_score(y, Cm, Pm, X3, binary):
    p, k = Cm.shape[1], X3.shape[2]
    g0, t0 = null_fit(y, Cm, binary)
    # parameters (gamma, beta); for QT the variance is held at its null MLE
    f = lambda t: mix_ll(np.concatenate([t] + ([] if binary else [[t0]])), y, Cm, Pm, X3, binary)
    x0 = np.concatenate([g0, np.zeros(k)])
    U = num_grad(f, x0)[p:]
    I = -num_hess(f, x0)
    Is = I[p:, p:] - I[p:, :p] @ np.linalg.solve(I[:p, :p], I[:p, p:])
    return float(U @ np.linalg.solve(Is, U))


def load(out, pheno, model, method):
    return pd.read_csv(f"{D}/{out}.{pheno}.{model}.{method}.tsv", sep="\t")


# ---------------------------------------------------------------- 1. expected / threshold vs OLS & Logit
for model in ["add", "dom", "rec", "het", "gen"]:
    run(["--pheno-name", "qt,bt", "--assoc", "--method", "expected", "--model", model], "e")
for pheno, binary in [("qt", False), ("bt", True)]:
    for model in ["add", "dom", "rec", "het", "gen"]:
        res = load("e", pheno, model, "expected")
        S = enc_states(model)
        k = S.shape[1]
        worst_b, worst_c = 0.0, 0.0
        for vid in list(IDS[:40]) + list(IDS[200:205]):
            m, y, v = rows(pheno, vid)
            x = P[v][m] @ S
            Xd = np.column_stack([C[m], x])
            row = res[res.ID == vid].iloc[0]
            if np.linalg.matrix_rank(Xd) < Xd.shape[1] or np.any(np.ptp(x, axis=0) == 0):
                if not np.isnan(row.CHISQ):
                    worst_c = max(worst_c, 1.0)  # we must report NA for a degenerate design
                continue
            r = (sm.Logit(y[m], Xd).fit(disp=0, tol=1e-12, maxiter=500) if binary else sm.OLS(y[m], Xd).fit())
            if binary and not r.mle_retvals["converged"]:
                # complete separation: no finite MLE; we must flag it
                if row.NOTE != "separation":
                    worst_c = max(worst_c, 1.0)
                continue
            b = np.array(r.params[-k:])
            V = np.array(r.cov_params())[-k:, -k:]
            if not binary:
                # we use the t-statistic with the normal reference: same beta/se
                pass
            chi2 = float(b @ np.linalg.solve(V, b))
            names = ["ADD"] if model == "add" else (["AB", "BB"] if model == "gen" else [model.upper()])
            ours = np.array([row[f"BETA_{n}"] for n in names])
            worst_b = max(worst_b, np.max(np.abs(ours - b) / (np.abs(b) + 1e-3)))
            worst_c = max(worst_c, abs(row.CHISQ - chi2) / (chi2 + 1e-3))
        tol = 1e-4 if binary else 2e-5  # outputs carry 6 significant digits
        check(f"expected {pheno} {model} vs {'Logit' if binary else 'OLS'}", worst_b < tol and worst_c < 10 * tol,
              f"max rel dBETA={worst_b:.1e}, max rel dCHISQ={worst_c:.1e}")

run(["--pheno-name", "qt,bt", "--assoc", "--method", "threshold", "--call-threshold", "0.9"], "t")
for pheno, binary in [("qt", False), ("bt", True)]:
    res = load("t", pheno, "add", "threshold")
    worst = 0
    for vid in IDS[:40]:
        m, y, v = rows(pheno, vid)
        pv = P[v]
        call_ok = pv.max(1) >= 0.9
        mm = m & call_ok
        x = pv[mm].argmax(1).astype(float)
        Xd = np.column_stack([C[mm], x])
        try:
            r = (sm.Logit(y[mm], Xd).fit(disp=0, tol=1e-12, maxiter=500) if binary else sm.OLS(y[mm], Xd).fit())
        except np.linalg.LinAlgError:
            continue
        if not (0 < r.bse[-1] < 100):  # separation / degenerate design: no meaningful fit
            continue
        row = res[res.ID == vid].iloc[0]
        if np.isnan(row.CHISQ):  # we declined to fit: must say why
            if row.NOTE not in ("too_few_samples", "fit_failed", "separation", "singular", "monomorphic"):
                worst = 1
            continue
        worst = max(worst, abs(row.BETA_ADD - r.params[-1]) / (abs(r.params[-1]) + 1e-3),
                    abs(row.SE_ADD - r.bse[-1]) / r.bse[-1])
        if row.N != mm.sum():
            worst = 1
    check(f"threshold {pheno}", worst < 1e-4, f"max rel diff {worst:.1e}")

# ---------------------------------------------------------------- 2. missing-data likelihood methods
vids = list(IDS[[0, 3, 7, 12, 25, 41, 66]])
for method in ["score", "ml", "em"]:
    run(["--pheno-name", "qt,bt", "--assoc", "--method", method, "--model", "add,gen"], "mx")
    for pheno, binary in [("qt", False), ("bt", True)]:
        for model in ["add", "gen"]:
            res = load("mx", pheno, model, method)
            worst = 0.0
            for vid in vids:
                yv, Cm, Pm, X3 = mix_problem(pheno, vid, model)
                row = res[res.ID == vid].iloc[0]
                if method == "score":
                    ref = py_score(yv, Cm, Pm, X3, binary)
                    worst = max(worst, abs(row.CHISQ - ref) / (ref + 1e-2))
                else:
                    th, ll1, ll0 = py_ml(yv, Cm, Pm, X3, binary)
                    lrt = 2 * (ll1 - ll0)
                    k = X3.shape[2]
                    names = ["ADD"] if model == "add" else ["AB", "BB"]
                    ours = np.array([row[f"BETA_{n}"] for n in names])
                    b = th[Cm.shape[1]:Cm.shape[1] + k]
                    worst = max(worst, abs(row.CHISQ - lrt) / (lrt + 1e-2), np.max(np.abs(ours - b)) / 1e-1)
            tol = 2e-3 if method == "score" else 1e-3
            check(f"{method} {pheno} {model} vs independent likelihood", worst < tol, f"worst rel diff {worst:.1e}")

run(["--pheno-name", "bt", "--assoc", "--method", "newml"], "nm")
res = load("nm", "bt", "add", "newml")
worst = 0
for vid in vids:
    yv, Cm, Pm, X3 = mix_problem("bt", vid, "add")
    th, ll1, ll0 = py_ml(yv, Cm, Pm, X3, True)
    row = res[res.ID == vid].iloc[0]
    worst = max(worst, abs(row.CHISQ - 2 * (ll1 - ll0)) / (2 * (ll1 - ll0) + 1e-2))
check("newml bt add vs independent likelihood", worst < 1e-3, f"worst rel diff {worst:.1e}")

# ---------------------------------------------------------------- 3. interaction
E = cv.age.to_numpy(float)
run(["--pheno-name", "qt", "--assoc", "--method", "expected", "--interaction", "age"], "ie")
res = load("ie", "qt", "add", "expected")
worst = 0
for vid in IDS[[20, 21, 22, 5]]:
    m, y, v = rows("qt", vid)
    x = P[v][m] @ np.array([0, 1, 2.0])
    Xd = np.column_stack([C[m], x, x * E[m]])
    r = sm.OLS(y[m], Xd).fit()
    b, V = np.array(r.params[-2:]), np.array(r.cov_params())[-2:, -2:]
    row = res[res.ID == vid].iloc[0]
    worst = max(worst, abs(row.CHISQ - b @ np.linalg.solve(V, b)) / (b @ np.linalg.solve(V, b)),
                abs(row.CHISQ_INT - b[1] ** 2 / V[1, 1]) / (b[1] ** 2 / V[1, 1] + 1e-3))
check("interaction expected qt (joint + interaction-only Wald)", worst < 2e-5, f"worst rel diff {worst:.1e}")
for method in ["ml", "score"]:
    run(["--pheno-name", "qt", "--assoc", "--method", method, "--interaction", "age"], "im")
    res = load("im", "qt", "add", method)
    worst = 0
    for vid in IDS[[20, 5]]:
        yv, Cm, Pm, X3 = mix_problem("qt", vid, "add", inter=E)
        row = res[res.ID == vid].iloc[0]
        if method == "ml":
            th, ll1, ll0 = py_ml(yv, Cm, Pm, X3, False)
            p = Cm.shape[1]
            thm, llm, _ = py_ml(yv, Cm, Pm, X3, False, fixed=[p + 1])
            worst = max(worst, abs(row.CHISQ - 2 * (ll1 - ll0)) / (2 * (ll1 - ll0)),
                        abs(row.CHISQ_INT - 2 * (ll1 - llm)) / (2 * (ll1 - llm) + 1e-2))
        else:
            ref = py_score(yv, Cm, Pm, X3, False)
            worst = max(worst, abs(row.CHISQ - ref) / (ref + 1e-2))
    check(f"interaction {method} qt", worst < 2e-3, f"worst rel diff {worst:.1e}")

# ---------------------------------------------------------------- 4. conditional analysis
cond = IDS[10]
run(["--pheno-name", "qt", "--assoc", "--method", "expected", "--condition", cond], "c")
res = load("c", "qt", "add", "expected")
vc = EIDX[cond]
dc = P[vc] @ np.array([0, 1, 2.0])
worst = 0
for vid in IDS[[11, 12, 30]]:
    m, y, v = rows("qt", vid)
    x = P[v][m] @ np.array([0, 1, 2.0])
    r = sm.OLS(y[m], np.column_stack([C[m], dc[m], x])).fit()
    row = res[res.ID == vid].iloc[0]
    worst = max(worst, abs(row.BETA_ADD - r.params[-1]) / abs(r.params[-1]), abs(row.SE_ADD - r.bse[-1]) / r.bse[-1])
check("conditional analysis (expected qt)", worst < 2e-5 and cond not in set(res.ID), f"worst rel diff {worst:.1e}")

# ---------------------------------------------------------------- 5. multi-phenotype joint test
run(["--pheno-name", "qt,qt2", "--mpheno-joint"], "mp")
res = pd.read_csv(f"{D}/mp.mpheno.add.tsv", sep="\t")
y1, y2 = yvec("qt"), yvec("qt2")
m0 = ~np.isnan(y1) & ~np.isnan(y2)
worst = 0
for vid in IDS[[1, 30, 40]]:
    v = EIDX[vid]
    m = m0.copy()
    x = P[v] @ np.array([0, 1, 2.0])
    if MISS[v].any():
        continue
    Y = np.column_stack([y1, y2])[m]
    R0 = Y - C[m] @ np.linalg.lstsq(C[m], Y, rcond=None)[0]
    X1 = np.column_stack([C[m], x[m]])
    R1 = Y - X1 @ np.linalg.lstsq(X1, Y, rcond=None)[0]
    lam = np.linalg.det(R1.T @ R1) / np.linalg.det(R0.T @ R0)
    row = res[res.ID == vid].iloc[0]
    worst = max(worst, abs(row.WILKS_LAMBDA - lam) / lam)
check("mpheno-joint Wilks lambda", worst < 2e-5, f"worst rel diff {worst:.1e}")

# ---------------------------------------------------------------- 6. phased BGEN decoding
cmd = [BIN, "--bgen", f"{D}/geno_phased.bgen", "--pheno", f"{D}/pheno.txt", "--pheno-name", "qt",
       "--assoc", "--method", "expected", "--out", f"{D}/ph"]
subprocess.run(cmd, capture_output=True, check=True)
res = load("ph", "qt", "add", "expected")
D16 = 65535
worst = 0
for vid in IDS[[2, 3]]:
    m, y, v = rows("qt", vid)
    pB = (P[v][:, 1] + 2 * P[v][:, 2]) / 2
    hA = np.rint((1 - pB) * D16) / D16
    x = 2 * (1 - hA)
    r = sm.OLS(y[m], np.column_stack([np.ones(m.sum()), x[m]])).fit()
    row = res[res.ID == vid].iloc[0]
    worst = max(worst, abs(row.BETA_ADD - r.params[-1]) / abs(r.params[-1]))
check("phased BGEN decoding", worst < 1e-4, f"worst rel diff {worst:.1e}")

# ---------------------------------------------------------------- 7. haploid chrX samples
PX = np.load(f"{D}/probs_x.npy")  # variants x N x (pA, pAB, pB, ploidy)
y = yvec("qt")
m = ~np.isnan(y)
worst = 0
for hd in (1, 2):
    subprocess.run([BIN, "--bgen", f"{D}/geno_x.bgen", "--pheno", f"{D}/pheno.txt", "--pheno-name", "qt",
                    "--assoc", "--method", "expected", "--haploid-dosage", str(hd), "--out", f"{D}/x{hd}"],
                   capture_output=True, check=True)
    res = load(f"x{hd}", "qt", "add", "expected")
    for v in range(0, 30, 7):
        pr = PX[v]
        hap = pr[:, 3] == 1
        x = np.where(hap, hd * pr[:, 2], pr[:, 1] + 2 * pr[:, 2])
        r = sm.OLS(y[m], np.column_stack([np.ones(m.sum()), x[m]])).fit()
        row = res[res.ID == f"X:{5000 + v}"].iloc[0]
        worst = max(worst, abs(row.BETA_ADD - r.params[-1]) / abs(r.params[-1]))
check("haploid (male chrX) decoding, --haploid-dosage 1 and 2", worst < 2e-5, f"worst rel diff {worst:.1e}")

print(f"\n{len(FAILS)} failure(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
sys.exit(1 if FAILS else 0)
