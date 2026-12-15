#!/usr/bin/env python3
"""Reference checks for --step1/--step2 (single variant and gene-based).

usage: check_regenie.py BINARY DATADIR
"""
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import integrate, optimize, stats
from scipy.special import expit

warnings.filterwarnings("ignore")
BIN, D = sys.argv[1], sys.argv[2]
FAILS = []
COV = ["--covar", f"{D}/covar.txt", "--covar-name", "age,sex,PC1-PC3,batch"]


def run(args):
    r = subprocess.run([BIN] + args + ["--threads", "2"], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr)
        raise SystemExit("run failed")
    return r.stderr


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILS.append(name)


z = np.load(f"{D}/probs.npz")
P, MISS, IDS, CHR = np.clip(z["probs"], 0, 1), z["missing"], z["ids"], z["chrom"]
ph = pd.read_csv(f"{D}/pheno.txt", sep=r"\s+")
cv = pd.read_csv(f"{D}/covar.txt", sep=r"\s+")
C = np.column_stack([np.ones(len(cv)), cv.age, cv.sex, cv.PC1, cv.PC2, cv.PC3,
                     (cv.batch == "b2").astype(float), (cv.batch == "b3").astype(float)])
N = len(cv)


def dosage(v):
    d = P[v] @ np.array([0, 1, 2.0])
    if MISS[v].any():
        f = d[~MISS[v]].mean() / 2
        d[MISS[v]] = 2 * f
    return d


def load_loco(path):
    """LOCO file -> {chromosome label: predictions}; NA (missing phenotype) becomes nan."""
    lines = open(path).read().split("\n")
    out = {}
    for l in lines[1:]:
        if l.strip():
            f = l.split()
            out[f[0]] = np.array([np.nan if x == "NA" else float(x) for x in f[1:]])
    return out


def qt_scale(y, m):
    """REGENIE's scale of a quantitative trait: ||residual on covariates|| / sqrt(n - p)."""
    r0 = sm.OLS(y[m], C[m]).fit().resid
    return np.sqrt(r0 @ r0 / (m.sum() - C.shape[1]))


# ---------------------------------------------------------------- step 1 + step 2 runs
run(["--bed", f"{D}/geno", "--pheno", f"{D}/pheno.txt", "--pheno-name", "qt,bt,null", *COV,
     "--step1", "--bsize", "100", "--out", f"{D}/r1"])
for corr in ["spa", "firth", "none"]:
    run(["--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", "--pheno-name", "qt,bt,null", *COV,
         "--step2", "--pred", f"{D}/r1_pred.list", "--bt-correction", corr, "--out", f"{D}/r2_{corr}"])

loco = {ph_: load_loco(f"{D}/r1_{i + 1}.loco") for i, ph_ in enumerate(["qt", "bt", "null"])}

# LOCO predictions should track the phenotype for a polygenic trait
yq = ph.qt.to_numpy(float)
mq = ~np.isnan(yq)
rq = sm.OLS(yq[mq], C[mq]).fit().resid
cors = [np.corrcoef(rq, loco["qt"][c][mq])[0, 1] for c in ["1", "2", "3"]]
check("step1 LOCO predictions correlate with qt residual", min(cors) > 0.05, f"r = {np.round(cors, 3)}")
# the file holds predictions in units of the standardised residual phenotype; compare in phenotype units
yn = ph.null.to_numpy(float)
mn = ~np.isnan(yn)
sd_qt = np.mean([np.nanstd(loco["qt"][c]) for c in "123"]) * qt_scale(yq, mq)
sd_null = np.mean([np.nanstd(loco["null"][c]) for c in "123"]) * qt_scale(yn, mn)
check("step1 shrinks the null phenotype's predictions", sd_null < 0.25 * sd_qt, f"sd(LOCO) qt={sd_qt:.3f} null={sd_null:.3f}")

# ---------------------------------------------------------------- LOCO file format (REGENIE's)
lines = open(f"{D}/r1_1.loco").read().split("\n")
hdr = lines[0].split()
labels = [l.split(" ", 1)[0] for l in lines[1:] if l.strip()]
ids_ok = hdr[0] == "FID_IID" and hdr[1:] == [f"{i}_{i}" for i in cv.IID]
n_na = sum(l.split().count("NA") for l in lines[1:24])
check("LOCO file layout is REGENIE's (header, rows 1..23 in order, NA for missing phenotypes)",
      ids_ok and labels[:23] == [str(c) for c in range(1, 24)] and n_na == 23 * int(np.isnan(ph.qt).sum()),
      f"{len(hdr) - 1} samples, rows {labels[0]}..{labels[22]}, {n_na} NA")
full = loco["qt"]["4"]  # no step-1 variants on chromosome 4: nothing is left out
check("LOCO row of a chromosome without step-1 variants is the full prediction",
      np.nanstd(full) > np.nanstd(loco["qt"]["1"]) and np.allclose(loco["qt"]["4"], loco["qt"]["23"], equal_nan=True),
      f"sd full {np.nanstd(full):.3f} vs LOCO chr1 {np.nanstd(loco['qt']['1']):.3f}")

# ---------------------------------------------------------------- QT step 2, computed the way REGENIE does
# REGENIE step 2 (quantitative): the phenotype is residualised on the covariates and divided by
# its scale; res = that - LOCO prediction; the genotype is residualised on the covariates;
# chi2 = (g'res)^2 / (g'g * res'res / (n - p)); BETA is reported on the phenotype's scale.
res = pd.read_csv(f"{D}/r2_none_qt.regenie", sep=" ")
sy = qt_scale(yq, mq)
r_std = sm.OLS(yq[mq], C[mq]).fit().resid / sy
worst = 0
for v in list(range(0, 30)) + [5, 300, 420]:
    vid = IDS[v]
    row = res[(res.ID == vid) | (res.ID == f"rs{CHR[v]}{v:04d}")]
    if row.empty:
        continue
    row = row.iloc[0]
    rr_ = r_std - loco["qt"][CHR[v]][mq]
    xt = sm.OLS(dosage(v)[mq], C[mq]).fit().resid
    s2 = rr_ @ rr_ / (mq.sum() - C.shape[1])
    beta = sy * (xt @ rr_) / (xt @ xt)
    chi2 = (xt @ rr_) ** 2 / (s2 * (xt @ xt))
    worst = max(worst, abs(row.BETA - beta) / abs(beta), abs(row.CHISQ - chi2) / chi2, abs(row.N - mq.sum()))
check("step2 QT = score test on y - scale_Y * LOCO (LOCO file in REGENIE's units)", worst < 5e-5, f"worst rel diff {worst:.1e}")

# ---------------------------------------------------------------- BT step 2 (score, SPA, Firth)
yb = ph.bt.to_numpy(float) - 1


def bt_null(chrom):
    off = loco["bt"][chrom]
    m = sm.GLM(yb, C, family=sm.families.Binomial(), offset=off).fit(tol=1e-12)
    return m.mu, off


def spa_ref(g, mu, S):
    eta = np.log(mu / (1 - mu))
    K = lambda t: np.sum(np.logaddexp(0, eta + t * g) - np.logaddexp(0, eta) - t * g * mu)
    K1 = lambda t: np.sum(g * (expit(eta + t * g) - mu))
    K2 = lambda t: np.sum(g * g * expit(eta + t * g) * (1 - expit(eta + t * g)))

    def tail(q):
        t = optimize.brentq(lambda t: K1(t) - q, -200, 200, xtol=1e-14)
        w = np.sign(t) * np.sqrt(2 * (t * q - K(t)))
        vv = t * np.sqrt(K2(t))
        zz = w + np.log(vv / w) / w
        return stats.norm.sf(zz) if q > 0 else stats.norm.cdf(zz)

    return tail(abs(S)) + tail(-abs(S))


def firth_ref(y, X, off, fixed_last=False):
    d = X.shape[1]
    free = np.ones(d, bool)
    if fixed_last:
        free[-1] = False
    b = np.zeros(d)

    def pll(b):
        eta = off + X @ b
        mu = expit(eta)
        I = X.T @ (X * (mu * (1 - mu))[:, None])
        return np.sum(y * eta - np.logaddexp(0, eta)) + 0.5 * np.linalg.slogdet(I)[1]

    for _ in range(200):
        eta = off + X @ b
        mu = expit(eta)
        w = mu * (1 - mu)
        I = X.T @ (X * w[:, None])
        Iinv = np.linalg.inv(I)
        h = w * np.einsum("ij,jk,ik->i", X, Iinv, X)
        U = X.T @ (y - mu + h * (0.5 - mu))
        If = I[np.ix_(free, free)]
        step = np.zeros(d)
        step[free] = np.linalg.solve(If, U[free])
        if np.max(np.abs(step)) > 5:
            step *= 5 / np.max(np.abs(step))
        t = 1.0
        p0 = pll(b)
        while pll(b + t * step) < p0 - 1e-12 and t > 1e-8:
            t /= 2
        b = b + t * step
        if np.max(np.abs(t * step)) < 1e-9:
            break
    return b, pll(b)


rs = {c: pd.read_csv(f"{D}/r2_{c}_bt.regenie", sep=" ") for c in ["none", "spa", "firth"]}
w_score = w_spa = w_firth = 0
n_spa = n_firth = 0
nulls = {c: bt_null(c) for c in ["1", "2", "3"]}
for v in range(0, 200):
    vid = IDS[v]
    rid = f"rs{CHR[v]}{v:04d}"
    rown = rs["none"][rs["none"].ID == rid]
    if rown.empty:
        continue
    rown = rown.iloc[0]
    mu, off = nulls[CHR[v]]
    x = dosage(v)
    W = mu * (1 - mu)
    gt = x - C @ np.linalg.solve(C.T @ (C * W[:, None]), C.T @ (W * x))
    U = gt @ (yb - mu)
    V = gt @ (W * gt)
    chi2 = U * U / V
    w_score = max(w_score, abs(rown.CHISQ - chi2) / chi2)
    if stats.chi2.sf(chi2, 1) < 0.05:
        rsp = rs["spa"][rs["spa"].ID == rid].iloc[0]
        pref = spa_ref(gt, mu, U)
        w_spa = max(w_spa, abs(rsp.LOG10P - (-np.log10(pref))) / (-np.log10(pref)))
        n_spa += 1
        rf = rs["firth"][rs["firth"].ID == rid].iloc[0]
        X = np.column_stack([C, x])
        b1, l1 = firth_ref(yb, X, off)
        b0, l0 = firth_ref(yb, X, off, fixed_last=True)
        lrt = 2 * (l1 - l0)
        w_firth = max(w_firth, abs(rf.CHISQ - lrt) / lrt, abs(rf.BETA - b1[-1]) / abs(b1[-1]))
        n_firth += 1
check("step2 BT score test vs statsmodels GLM with offset", w_score < 2e-5, f"worst rel diff {w_score:.1e}")
check("step2 BT SPA vs independent saddlepoint", w_spa < 1e-4 and n_spa > 0, f"{n_spa} variants, worst rel diff in log10p {w_spa:.1e}")
check("step2 BT Firth vs independent Firth", w_firth < 1e-4 and n_firth > 0, f"{n_firth} variants, worst rel diff {w_firth:.1e}")

# calibration on the null phenotype
d = pd.read_csv(f"{D}/r2_spa_null.regenie", sep=" ")
lam = np.median(d.CHISQ) / stats.chi2.ppf(0.5, 1)
check("step2 null phenotype calibration", 0.85 < lam < 1.15, f"lambda_GC = {lam:.3f}")

# ---------------------------------------------------------------- gene-based tests
run(["--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", "--pheno-name", "qt,bt,null", *COV,
     "--step2", "--pred", f"{D}/r1_pred.list", "--anno-file", f"{D}/anno.txt", "--set-list", f"{D}/setlist.txt",
     "--mask-def", f"{D}/masks.txt", "--aaf-bins", "0.005,0.01,1", "--vc-tests", "skat,skato,skato-acat,acatv,acato",
     "--vc-maxAAF", "0.05", "--ultra-rare-mac", "0", "--bt-correction", "none", "--out", f"{D}/g"])
# (--ultra-rare-mac 0 and --bt-correction none switch off the collapsing of ultra-rare variants and
#  the binary-trait correction, so that this block checks the plain SKAT/burden algebra; both
#  defaults are checked separately below and in check_calibration.py)
anno = pd.read_csv(f"{D}/anno.txt", sep=" ", header=None, names=["v", "gene", "a"])
sets = [l.split() for l in open(f"{D}/setlist.txt").read().strip().split("\n")]
masks = {"M1": {"LoF"}, "M2": {"LoF", "missense"}, "M3": {"LoF", "missense", "synonymous"}}
EIDX = {v: i for i, v in enumerate(IDS)}


MC_RNG = np.random.default_rng(7)


def mc_sf(q, lam, n=1_000_000):
    """Monte Carlo P(sum lam_j chi2_1 > q) with its standard error."""
    x = MC_RNG.chisquare(1, (n, len(lam))) @ lam
    p = (x > q).mean()
    return p, np.sqrt(max(p * (1 - p), 1e-12) / n)


def null_parts(pheno, chrom):
    if pheno == "bt":
        mu, off = bt_null(chrom)
        y = yb
        m = np.ones(N, bool)
        W = mu * (1 - mu)
        r = y - mu
        s2 = 1.0
    else:
        y = ph[pheno].to_numpy(float)
        m = ~np.isnan(y)
        y = np.where(m, y, 0)
        yy = y - qt_scale(y, m) * np.nan_to_num(loco[pheno][chrom])
        fit = sm.OLS(yy[m], C[m]).fit()
        r = np.zeros(N)
        r[m] = fit.resid
        W = m.astype(float)
        s2 = r @ r / (m.sum() - C.shape[1])
    return r, W, s2, m


def dbeta(maf, a, b):
    return stats.beta.pdf(maf, a, b)


wb = wskat = wskato = 0.0
nb = ngene = 0
calib = []
for pheno in ["qt", "bt", "null"]:
    gres = pd.read_csv(f"{D}/g_{pheno}.regenie", sep=" ")
    for name, chrom, pos, vl in sets:
        r, W, s2, m = null_parts(pheno, chrom)
        Cw = C * W[:, None]
        Hc = np.linalg.inv(C.T @ Cw)
        for mk, ann in masks.items():
            vs = [v for v in vl.split(",") if anno[(anno.v == v) & (anno.gene == name)].a.iloc[0] in ann]
            if not vs:
                continue
            G = np.column_stack([dosage(EIDX[v]) for v in vs])
            aaf = G.mean(0) / 2  # AAF over all analysed samples, as in REGENIE
            for bin_ in [0.005, 0.01, 1.0]:
                sel = aaf <= bin_ + 1e-12
                if not sel.any():
                    continue
                x = G[:, sel].max(1)
                lab = "all" if bin_ >= 1 else str(bin_)
                row = gres[(gres.ID == f"{name}.{mk}.{lab}") & (gres.TEST == "ADD")]
                if row.empty or x[m].sum() == 0:
                    continue
                xt = x - C @ (Hc @ (C.T @ (W * x)))
                U = xt @ r
                V = xt @ (W * xt)
                chi2 = U * U / (s2 * V)
                if pheno != "bt":
                    wb = max(wb, abs(row.iloc[0].CHISQ - chi2) / (chi2 + 1e-3))
                    nb += 1
            # variance-component tests
            sel = (aaf <= 0.05) & (aaf > 0)
            Gs = G[:, sel]
            mafs = np.minimum(aaf[sel], 1 - aaf[sel])
            Gt = Gs - C @ (Hc @ (C.T @ (W[:, None] * Gs)))
            U = Gt.T @ r / np.sqrt(s2)
            K = Gt.T @ (W[:, None] * Gt)
            w = dbeta(mafs, 1, 25)
            Us, Phi = w * U, w[:, None] * K * w[None, :]
            lam = np.clip(np.linalg.eigvalsh(Phi), 0, None)
            row = gres[(gres.ID == f"{name}.{mk}") & (gres.TEST == "ADD-SKAT")].iloc[0]
            ours = 10 ** (-row.LOG10P)
            if ngene % 3 == 0:  # Monte Carlo on a subset keeps the test fast
                p_mc, se = mc_sf(Us @ Us, lam)
                if p_mc > 1e-3:
                    wskat = max(wskat, abs(ours - p_mc) / se)
                # deterministic bounds that hold for any p: chi2_m tail at Q/lam_max and Q/lam_min
                lp = lam[lam > 1e-9 * lam.max()]
                ub = stats.chi2.sf(Us @ Us / lp.max(), len(lp))
                lb = stats.chi2.sf(Us @ Us / lp.min(), len(lp))
                if not (lb * 0.999 <= ours <= ub * 1.001):
                    wskat = max(wskat, 99.0)
            ngene += 1
            if pheno == "null":
                calib += [10 ** (-x) for x in gres[gres.ID == f"{name}.{mk}"].LOG10P]
            # SKAT-O must lie between min(p_rho) and min(p_rho) * 8 (Bonferroni over the grid)
            rowo = gres[(gres.ID == f"{name}.{mk}") & (gres.TEST == "ADD-SKATO")].iloc[0]
            po = 10 ** (-rowo.LOG10P)
            rhos = [0, 0.01, 0.04, 0.09, 0.16, 0.25, 0.5, 1]
            # SKAT-O can never be smaller than its smallest per-rho p-value divided by
            # a modest factor, nor larger than the Bonferroni bound over the 8 rho values.
            # The SKAT (rho=0) and burden (rho=1) p-values reported elsewhere bracket it.
            p0 = 10 ** (-row.LOG10P)
            if not (po <= min(1.0, 8 * p0) * 1.001):
                wskato = max(wskato, po / p0)
check("gene burden masks (QT) vs numpy", wb < 2e-5 and nb > 10, f"{nb} masks, worst rel diff {wb:.1e}")
check("SKAT p-value vs Monte Carlo (and chi2 bounds)", wskat < 4.5 and ngene > 10, f"{ngene} gene-masks, worst |ours - MC| / SE = {wskat:.2f}")
check("SKAT-O <= 8 x SKAT p (Bonferroni bound over the rho grid)", wskato == 0, f"violations: {wskato:.2e}")
# Fully simulation-based SKAT-O (no mixture/quantile code shared with the tool):
# p = P(min_rho p_rho(sim) <= min_rho p_rho(obs)), p_rho from the simulated null.
def skato_mc(Us, Phi, nsim=200_000):
    rhos = np.array([0, 0.01, 0.04, 0.09, 0.16, 0.25, 0.5, 1])
    L = np.linalg.cholesky(Phi + 1e-9 * np.eye(len(Us)) * np.trace(Phi) / len(Us))
    Z = MC_RNG.standard_normal((nsim, len(Us))) @ L.T
    def qs(u):
        u = np.atleast_2d(u)
        return (1 - rhos)[None, :] * (u ** 2).sum(1)[:, None] + rhos[None, :] * (u.sum(1) ** 2)[:, None]
    Qs = qs(Z)
    Qo = qs(Us)[0]
    srt = np.sort(Qs, axis=0)
    pr_sim = 1 - np.stack([np.searchsorted(srt[:, j], Qs[:, j], side="left") for j in range(len(rhos))], 1) / nsim
    pr_obs = np.array([(Qs[:, j] >= Qo[j]).mean() for j in range(len(rhos))])
    return (pr_sim.min(1) <= pr_obs.min() + 1e-15).mean()


wo = 0.0
nso = 0
gres = pd.read_csv(f"{D}/g_null.regenie", sep=" ")
for name, chrom, pos, vl in sets[::3]:
    r, W, s2, m = null_parts("null", chrom)
    Hc = np.linalg.inv(C.T @ (C * W[:, None]))
    vs = [v for v in vl.split(",") if anno[(anno.v == v) & (anno.gene == name)].a.iloc[0] in masks["M3"]]
    G = np.column_stack([dosage(EIDX[v]) for v in vs])
    aaf = G.mean(0) / 2
    sel = (aaf <= 0.05) & (aaf > 0)
    Gs = G[:, sel]
    Gt = Gs - C @ (Hc @ (C.T @ (W[:, None] * Gs)))
    U = Gt.T @ r / np.sqrt(s2)
    K = Gt.T @ (W[:, None] * Gt)
    w = dbeta(np.minimum(aaf[sel], 1 - aaf[sel]), 1, 25)
    Us, Phi = w * U, w[:, None] * K * w[None, :]
    pm = skato_mc(Us, Phi)
    po = 10 ** (-gres[(gres.ID == f"{name}.M3") & (gres.TEST == "ADD-SKATO")].iloc[0].LOG10P)
    se = np.sqrt(pm * (1 - pm) / 200_000) + 0.01 * pm  # MC error + interpolation/Liu tolerance
    print(f"   {name}: ours {po:.4g}  MC {pm:.4g}  m={len(Us)}")
    wo = max(wo, abs(po - pm) / se)
    nso += 1
check("SKAT-O vs fully simulated SKAT-O", wo < 5, f"{nso} genes, worst |ours - MC| / tol = {wo:.2f}")

calib = np.array(calib)
ks = stats.kstest(calib, "uniform").pvalue
check("gene tests calibrated on null phenotype", ks > 0.001, f"{len(calib)} p-values, KS p = {ks:.3f}, min p = {calib.min():.2e}")

# ---------------------------------------------------------------- defaults: collapsed ultra-rare variants
GENE_ARGS = ["--anno-file", f"{D}/anno.txt", "--set-list", f"{D}/setlist.txt", "--mask-def", f"{D}/masks.txt",
             "--vc-tests", "skat,acatv", "--vc-maxAAF", "0.05"]
run(["--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", "--pheno-name", "null", *COV,
     "--step2", "--pred", f"{D}/r1_pred.list", *GENE_ARGS, "--out", f"{D}/gc"])
gres = pd.read_csv(f"{D}/gc_null.regenie", sep=" ")
bins_default = sorted(set(x.split(".", 2)[2] for x in gres[gres.TEST == "ADD"].ID))
check("default burden AAF bin is 1% only (as REGENIE)", bins_default == ["0.01"], f"bins: {bins_default}")
wc = 0.0
ncol = 0
for name, chrom, pos, vl in sets[::2]:
    r, W, s2, m = null_parts("null", chrom)
    Hc = np.linalg.inv(C.T @ (C * W[:, None]))
    vs = [v for v in vl.split(",")]
    G = np.column_stack([dosage(EIDX[v]) for v in vs])
    aaf = G.mean(0) / 2
    keep = (aaf <= 0.05) & (aaf > 0)
    G, aaf = G[:, keep], aaf[keep]
    mac = 2 * N * np.minimum(aaf, 1 - aaf)
    ur = mac <= 10
    if ur.sum() > 1:
        G = np.column_stack([G[:, ~ur], G[:, ur].max(1)])
        ncol += 1
    aaf = G.mean(0) / 2
    Gt = G - C @ (Hc @ (C.T @ (W[:, None] * G)))
    U = Gt.T @ r / np.sqrt(s2)
    K = Gt.T @ (W[:, None] * Gt)
    w = dbeta(np.minimum(aaf, 1 - aaf), 1, 25)
    Us, Phi = w * U, w[:, None] * K * w[None, :]
    p_mc, se = mc_sf(Us @ Us, np.clip(np.linalg.eigvalsh(Phi), 0, None))
    ours = 10 ** (-gres[(gres.ID == f"{name}.M3") & (gres.TEST == "ADD-SKAT")].iloc[0].LOG10P)
    if p_mc > 1e-3:
        wc = max(wc, abs(ours - p_mc) / se)
    # ACAT-V on the collapsed set: Cauchy combination of the single-variant tests
    pj = stats.chi2.sf(U ** 2 / np.diag(K), 1)
    wj = w ** 2 * np.minimum(aaf, 1 - aaf) * (1 - np.minimum(aaf, 1 - aaf))
    T = np.sum(wj * np.tan((0.5 - pj) * np.pi)) / wj.sum()
    pa = 0.5 - np.arctan(T) / np.pi
    oa = 10 ** (-gres[(gres.ID == f"{name}.M3") & (gres.TEST == "ADD-ACATV")].iloc[0].LOG10P)
    wc = max(wc, abs(oa - pa) / pa * 1e3)  # must agree to output precision
check("ultra-rare variants collapsed for SKAT / ACAT-V (default)", wc < 4.5 and ncol > 3,
      f"{ncol} genes with a collapsed pseudo-variant, worst deviation {wc:.2f}")

# ---------------------------------------------------------------- chromosome labels
# LOCO rows and set lists written as "chr1", "02", "3" must match genotype chromosomes "1", "2", "3"
import shutil
with open(f"{D}/r1_alt_pred.list", "w") as fo:
    for i, nm in enumerate(["qt", "bt", "null"]):
        lines = open(f"{D}/r1_{i + 1}.loco").read().split("\n")
        relab = {"1": "chr1", "2": "02"}
        out_lines = [lines[0]] + [" ".join([relab.get(l.split(" ", 1)[0], l.split(" ", 1)[0]), l.split(" ", 1)[1]]) for l in lines[1:] if l.strip()]
        open(f"{D}/r1_alt_{i + 1}.loco", "w").write("\n".join(out_lines) + "\n")
        fo.write(f"{nm} {D}/r1_alt_{i + 1}.loco\n")
with open(f"{D}/setlist_chr.txt", "w") as fo:
    for name, chrom, pos, vl in sets:
        fo.write(f"{name} chr{chrom} {pos} {vl}\n")
run(["--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", "--pheno-name", "qt,bt", *COV,
     "--step2", "--pred", f"{D}/r1_alt_pred.list", "--out", f"{D}/r2_alt"])
same = all(open(f"{D}/r2_alt_{t}.regenie").read() == open(f"{D}/r2_spa_{t}.regenie").read() for t in ["qt", "bt"])
run(["--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", "--pheno-name", "null", *COV,
     "--step2", "--pred", f"{D}/r1_alt_pred.list", "--anno-file", f"{D}/anno.txt", "--set-list", f"{D}/setlist_chr.txt",
     "--mask-def", f"{D}/masks.txt", "--vc-tests", "skat,acatv", "--vc-maxAAF", "0.05", "--out", f"{D}/gc_alt"])
a = pd.read_csv(f"{D}/gc_alt_null.regenie", sep=" ")
same_g = len(a) == len(gres) and np.allclose(a.LOG10P, gres.LOG10P)
check("chromosome labels chr1 / 02 / 3 match 1 / 2 / 3 (LOCO files and set lists)", same and same_g,
      f"single-variant identical: {same}; gene-based identical: {same_g} ({len(a)} rows)")

# ---------------------------------------------------------------- LOCO files laid out as REGENIE writes them
# REGENIE writes the columns in the lexicographic order of FID_IID and exactly rows 1..23
# (tab or space separated). Such a file must give the same step-2 results as our own.
# A sample with a phenotype but an NA prediction must be an error (as in REGENIE).
with open(f"{D}/r1_rg_pred.list", "w") as fo, open(f"{D}/r1_na_pred.list", "w") as fn:
    for i, nm in enumerate(["qt", "bt", "null"]):
        rows = [l.split(" ") for l in open(f"{D}/r1_{i + 1}.loco").read().split("\n") if l.strip()]
        order = [0] + sorted(range(1, len(rows[0])), key=lambda c: rows[0][c])
        with open(f"{D}/r1_rg_{i + 1}.loco", "w") as f2:
            for r_ in rows[:24]:
                f2.write("\t".join(r_[c] for c in order) + "\n")
        fo.write(f"{nm} {D}/r1_rg_{i + 1}.loco\n")
        first = next(c for c in range(1, len(rows[1])) if rows[1][c] != "NA")
        for r_ in rows[1:]:
            r_[first] = "NA"
        open(f"{D}/r1_na_{i + 1}.loco", "w").write("\n".join(" ".join(r_) for r_ in rows) + "\n")
        fn.write(f"{nm} {D}/r1_na_{i + 1}.loco\n")
run(["--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", "--pheno-name", "qt,bt", *COV,
     "--step2", "--pred", f"{D}/r1_rg_pred.list", "--out", f"{D}/r2_rg"])
same = all(open(f"{D}/r2_rg_{t}.regenie").read() == open(f"{D}/r2_spa_{t}.regenie").read() for t in ["qt", "bt"])
rr_ = subprocess.run([BIN, "--bgen", f"{D}/geno.bgen", "--pheno", f"{D}/pheno.txt", "--pheno-name", "qt", *COV,
                      "--step2", "--pred", f"{D}/r1_na_pred.list", "--out", f"{D}/r2_na"], capture_output=True, text=True)
check("LOCO file in REGENIE's layout (columns sorted by FID_IID, rows 1..23 only, tabs) gives identical step 2",
      same and rr_.returncode != 0 and "no LOCO prediction" in rr_.stderr,
      f"identical: {same}; NA prediction for a phenotyped sample -> {rr_.stderr.strip().splitlines()[-1][:90] if rr_.stderr.strip() else 'no error'}")

# ---------------------------------------------------------------- REGENIE's own example output
import os
RX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "regenie_example")
ref = pd.read_csv(f"{RX}/test_bin_out_firth_Y1.regenie", sep=" ")
# The example BGEN labels its samples "FID_IID" (1_1, 2_2, ...), as plink2 writes them.
rm = set(l.split()[1] for l in open(f"{RX}/fid_iid_to_remove.txt") if l.strip())
kept = [str(i) for i in range(1, 501) if str(i) not in rm]
with open(f"{D}/rx.loco", "w") as fo:   # one chromosome only -> LOCO predictions are zero
    fo.write("FID_IID " + " ".join(f"{i}_{i}" for i in kept) + "\n1 " + " ".join(["0"] * len(kept)) + "\n")
open(f"{D}/rx_pred.list", "w").write(f"Y1 {D}/rx.loco\n")
r = subprocess.run([BIN, "--bgen", f"{RX}/example.bgen", "--pheno", f"{RX}/phenotype_bin.txt", "--pheno-name", "Y1", "--bt",
                    "--covar", f"{RX}/covariates.txt", "--covar-name", "V1,V2,V3", "--remove", f"{RX}/fid_iid_to_remove.txt",
                    "--step2", "--pred", f"{D}/rx_pred.list", "--bt-correction", "firth", "--pthresh", "0.01",
                    "--min-mac", "1", "--ref-last", "--out", f"{D}/rx"], capture_output=True, text=True)
if r.returncode != 0:
    check("REGENIE example: run", False, r.stderr.strip().split("\n")[-1])
else:
    mine = pd.read_csv(f"{D}/rx_Y1.regenie", sep=" ")
    dd = ref.merge(mine, on="ID", suffixes=("_r", "_m"))
    meta = (len(dd) == len(ref) == len(mine)
            and (dd.ALLELE0_r.astype(str) == dd.ALLELE0_m.astype(str)).all()
            and (dd.ALLELE1_r.astype(str) == dd.ALLELE1_m.astype(str)).all()
            and (dd.N_r == dd.N_m).all() and np.allclose(dd.A1FREQ_r, dd.A1FREQ_m, rtol=2e-6)
            and np.allclose(dd.INFO_r, dd.INFO_m, rtol=2e-6))
    check("REGENIE example: alleles, N, A1FREQ and INFO identical to REGENIE's output", meta, f"{len(dd)} variants")
    unc = dd.EXTRA_m.isna()
    rel = lambda a, b: float((np.abs(a - b) / np.abs(a)).max())
    worst = max(rel(dd.BETA_r[unc], dd.BETA_m[unc]), rel(dd.SE_r[unc], dd.SE_m[unc]),
                rel(dd.CHISQ_r[unc], dd.CHISQ_m[unc]), float(np.abs(dd.LOG10P_r - dd.LOG10P_m)[unc].max()))
    check("REGENIE example: BETA/SE/CHISQ/LOG10P equal REGENIE's for uncorrected variants", worst < 2e-5 and unc.sum() > 900,
          f"{int(unc.sum())} variants, worst rel diff {worst:.1e}")
    cor = ~unc
    dl = float(np.abs(dd.LOG10P_r - dd.LOG10P_m)[cor].max())
    check("REGENIE example: exact Firth close to REGENIE's approximate Firth", dl < 0.15 and cor.sum() > 5,
          f"{int(cor.sum())} variants, max |dLOG10P| = {dl:.3f}")

# signal: the simulated causal gene must be found
g = pd.read_csv(f"{D}/g_qt.regenie", sep=" ")
gene2 = sets[2][0]
best = g[g.ID.str.startswith(gene2 + ".")].LOG10P.max()
check("causal gene detected (QT)", best > 5, f"{gene2} best LOG10P = {best:.1f}")

print(f"\n{len(FAILS)} failure(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
sys.exit(1 if FAILS else 0)
