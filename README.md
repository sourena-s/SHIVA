# plink2_gpu

GWAS on Oxford-format imputed data (BGEN / GEN) in C++17, with optional NVIDIA GPU
acceleration (cuBLAS + CUDA kernels; built for A100 `sm_80` and H100 `sm_90`).

It covers three families of analysis in one binary:

* **SNPTEST-style single-variant tests** on genotype probabilities, including the
  missing-data-likelihood methods that model imputation uncertainty directly
  (frequentist only; Bayesian tests are intentionally not included).
* **REGENIE-style whole-genome regression**: step 1 (block ridge, LOCO predictions)
  and step 2 (score tests with SPA or Firth correction).
* **Gene-based rare-variant tests** on step-2 nulls: burden masks and
  SKAT / SKAT-O / SKATO-ACAT / ACAT-V / ACAT-O.

> Status: v0.1. Every statistic has been checked against independent reference
> code (see [Validation](#validation)). The CUDA backend compiles for sm_80/sm_90
> but has **not yet been run on a GPU**; run `tests/gpu_parity.sh` on your GPU
> machine to confirm that GPU and CPU outputs agree.

## Build

Dependencies: CMake ≥ 3.18, a C++17 compiler, zlib, zstd, BLAS + LAPACK (e.g. OpenBLAS), OpenMP.
For the GPU build, the CUDA toolkit (cuBLAS, cuSOLVER).

```bash
# Ubuntu: sudo apt-get install cmake zlib1g-dev libzstd-dev libopenblas-dev liblapack-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j       # CPU only
cmake -S . -B build-cuda -DPG_CUDA=ON && cmake --build build-cuda -j          # + GPU
# other GPUs: -DCMAKE_CUDA_ARCHITECTURES=86 (etc.)
```

`--device auto` (default) uses the GPU when the build has CUDA and a device is
present, otherwise the CPU. `--device gpu` fails loudly if no GPU is usable.

## Inputs

| Input | Flag | Notes |
|---|---|---|
| BGEN v1.1 / v1.2 / v1.3 | `--bgen F [--sample S]` | layout 1 and 2; no / zlib / zstd compression; 1–32-bit probabilities; phased and unphased; haploid samples (`--haploid-dosage 1\|2`) |
| Oxford GEN | `--gen F.gen[.gz] --sample S [--gen-chr C]` | 5- or 6-column variants |
| `.sample` (v1/v2) | `--sample S` | phenotypes (`P`, `B`) and covariates (`C`, `D`) can be read from it directly |
| PLINK 1 `.bed` | `--bed PREFIX` | hard calls; typically for step 1 |
| Phenotypes / covariates | `--pheno F --pheno-name a,b` `--covar F --covar-name age,PC1-PC10` | `FID IID …` or `IID …` headers; categorical covariates are dummy-coded |

The tested (effect) allele is always the **second** allele (BGEN/GEN allele B, PLINK A2).
Binary traits are detected from 0/1 or 1/2 coding (or forced with `--bt` / `--qt`).

## SNPTEST-style association (`--assoc`)

```bash
plink2_gpu --bgen chr1.bgen --sample chr1.sample --pheno ph.txt --pheno-name bmi,t2d \
  --covar cov.txt --covar-name age,sex,PC1-PC10 --assoc --method score --model add,gen --out res
```

| `--method` | What it does |
|---|---|
| `threshold` | hard calls where the top probability ≥ `--call-threshold` (0.9), others missing; GLM |
| `expected` | expected genotype encoding (dosage); GLM — the plink2 `--glm` equivalent |
| `score` | score test of the **missing-data likelihood** Σ_g P(g) f(y\|g) (Louis information); falls back to an EM likelihood-ratio test when the information is not positive definite, as SNPTEST does |
| `ml` | maximum likelihood of the missing-data likelihood (Newton–Raphson with EM fallback); LRT |
| `em` | the same likelihood maximised by EM; LRT |
| `newml` | case/control, additive only (as in SNPTEST): ML started from the score-test one-step estimate, with line search. It mirrors SNPTEST's option, not its internal optimiser |

`--model add,dom,rec,gen,het` (comma list runs several). Additional options:
`--condition rs1,rs2` / `--condition-list F` (conditional analysis on expected dosages),
`--interaction COVAR` (SNP × covariate; reports the joint test and the interaction-only test;
`--interaction sex` uses the sex column of the `.sample` file), `--full` (covariate effects),
`--min-maf`, `--min-info`, `--extract`.

Output: `{out}.{pheno}.{model}.{method}.tsv` with N, EAF, INFO (IMPUTE info score), β/SE per
genotype parameter, `TEST` (WALD / SCORE / LRT), χ², df, P, −log10 P, and a `NOTE` column
(`separation`, `singular`, `score_failed_em_lrt`, …).

### Adaptive permutation with exchangeability blocks (`--perm`)

```bash
plink2_gpu --bgen chr1.bgen --sample chr1.sample --pheno ph.txt --pheno-name bmi \
  --covar cov.txt --covar-name age,sex,PC1-PC10 --assoc --method expected \
  --perm --eb eb.csv --perm-batch 1000 --perm-max 1000000 --perm-hits 10 --out res
```

* **Exchangeability blocks** use FSL PALM's `-eb` format and rules (Winkler et al. 2015):
  * one column: positive indices mean **within-block** shuffling; negative indices mean
    **whole-block** shuffling (equal-size blocks move as units, order inside kept);
  * several columns (leftmost = highest level, e.g. HCP family structure): each value is a node
    whose children are the next column's values. A negative node shuffles its children as whole
    units (they must have identical structure), a positive node keeps them in place. Observations
    are the leaves.
  * The file has one row per sample, either in the genotype file's sample order (as in PALM) or
    with the IID as the first column. Without `--eb`, all samples are exchangeable.
  * Samples dropped for missing data can break the equal-size requirement of whole blocks; this
    is reported as an error (as in PALM).
* **Permutation scheme**: Freedman–Lane (covariate residuals are permuted and re-residualised),
  with the same statistic as the observed one: the OLS Wald χ² for `--method expected`, the
  missing-data score statistic for `--method score`, for any `--model`. Like PALM, binary
  phenotypes are permuted under the linear model.
* **Adaptive stopping** (Besag & Clifford): permutations run in batches of `--perm-batch`; a variant
  stops once `--perm-hits` permuted statistics reach its observed one (EMP_P = hits/nperm), otherwise
  it continues to `--perm-max` (EMP_P = (hits+1)/(nperm+1)). All variants use the same permutations
  (seeded by `--seed`).
* Each batch is one GEMM of the permuted residuals against the genotype moments, so it runs on
  the GPU. Output: `{out}.{pheno}.{model}.{method}.perm.tsv` with CHISQ, asymptotic P, EMP_P, NPERM, HITS.
* Not included: sign-flipping (PALM `-ise`) and variance groups (`-vg`).

**Joint multi-phenotype test** (`--mpheno-joint`, quantitative traits): multivariate regression on
the expected encoding, Wilks' Λ with Bartlett's χ² approximation (df = traits × model df).

## REGENIE-style steps

```bash
# Step 1: whole-genome ridge regression -> LOCO predictions
plink2_gpu --bed common --pheno ph.txt --pheno-name bmi,t2d --covar cov.txt --covar-name age,sex,PC1-PC10 \
  --step1 --bsize 1000 --cv 5 --out s1
# Step 2: single-variant tests
plink2_gpu --bgen imputed.bgen --sample imputed.sample --pheno ph.txt --pheno-name bmi,t2d \
  --covar cov.txt --covar-name age,sex,PC1-PC10 --step2 --pred s1_pred.list --bt-correction spa --out s2
```

* Step 1: level 0 = ridge regressions on blocks of `--bsize` variants over a heritability grid
  (`--h2-grid`, default 0.01,0.25,0.5,0.75,0.99) with K-fold CV; level 1 = ridge (QT) or
  ridge-logistic (BT) across level-0 predictors with CV-chosen shrinkage; LOCO predictions per
  chromosome. Writes `{out}_N.loco` and `{out}_pred.list` in REGENIE's layout.
* Step 2: QT — linear score test on y − LOCO with covariates projected out; BT — logistic null
  with the LOCO prediction as offset, score test, and when p < `--pthresh` (0.05) either a
  saddlepoint approximation (`spa`, default) or Firth penalised-likelihood LRT (`firth`).
  Missing genotypes are mean-imputed. Output `{out}_{pheno}.regenie` uses REGENIE's columns.

## Gene-based tests (step 2 with masks)

```bash
plink2_gpu --bgen exome.bgen --sample exome.sample --pheno ph.txt --pheno-name bmi \
  --covar cov.txt --covar-name age,sex,PC1-PC10 --step2 --pred s1_pred.list \
  --anno-file anno.txt --set-list sets.txt --mask-def masks.txt --aaf-bins 0.001,0.01 \
  --build-mask max --vc-tests skat,skato,skato-acat,acatv,acato --vc-maxAAF 0.01 --out gene
```

Files use REGENIE's formats (`variant gene annotation`; `gene chrom pos v1,v2,…`; `mask anno1,anno2`).

* **Burden**: one mask per (gene, mask, AAF bin), built with `max`, `sum` or `comphet`
  (capped at 2), tested like a variant (SPA/Firth for BT). AAF is computed over all analysed samples.
* **Variance-component tests** on variants with AAF ≤ `--vc-maxAAF`, Beta(`--vc-weights`, default 1,25) weights:
  * `skat` — mixture-of-χ² p-value by characteristic-function inversion (midpoint rule with
    aliasing control, as in Davies' method), switching to a saddlepoint approximation below 1e-6;
  * `skato` — Lee et al. (2012) optimal test over the SKAT package's ρ grid, with exact per-ρ quantiles;
  * `skato-acat` — Cauchy combination of the per-ρ p-values;
  * `acatv` — ACAT-V (ultra-rare variants, MAC ≤ 10, collapsed into a burden);
  * `acato` — ACAT of burden, SKAT and ACAT-V under Beta(1,1) and Beta(a,b) weights.

Gene sets run in parallel across threads; rare-variant genotypes are held sparsely.

## What runs on the GPU

| Work | GPU (cuBLAS / CUDA) | CPU |
|---|---|---|
| Genotype moments for a chunk of variants (probabilities → E[x], E[xx'], …) | kernel | OpenMP |
| `expected` / `threshold` linear regression, `score` tests (QT and BT), multi-phenotype test, step-2 score tests | one GEMM per chunk & phenotype | BLAS |
| Permutations (`--perm`): re-residualisation and statistics for a batch of permutations | GEMM per batch | BLAS |
| Step 1: covariate projection, X'X per fold, level-0/1 predictions, W'VW for ridge-logistic | GEMM | BLAS |
| Per-variant fits: `ml`, `em`, `newml`, logistic `expected`/`threshold`, interaction tests, Firth, SPA | — | OpenMP across variants |
| Gene-based tests (sparse) | — | OpenMP across genes |

Genotype probabilities are shipped to the GPU as float32 once per chunk; all statistics are double precision.
Run `tests/benchmark.sh build-cuda/plink2_gpu 200000 20000` for CPU-vs-GPU timings on your hardware.

## Validation

`tests/simulate.py` writes one simulated dataset in every format; the check scripts compare
the binary against independently written Python (statsmodels, scipy, numpy):

| Check | Reference | Result |
|---|---|---|
| BGEN zlib / zstd / uncompressed / v1.1, GEN.gz | each other | identical (v1.1 differs only by its 15-bit precision) |
| `expected` add/dom/rec/het/gen, QT and BT | statsmodels OLS / Logit | rel. diff ≤ 5e-6 (output precision) |
| `threshold` QT and BT | statsmodels on hard calls | ≤ 5e-6 |
| `score` QT/BT, add/gen | numerical gradient/Hessian of the mixture likelihood | ≤ 5e-6 |
| `ml`, `em`, `newml` | BFGS on the mixture likelihood (analytic gradient) | LRT/β ≤ 8e-4 (EM), ≤ 5e-6 (ML) |
| interaction (expected, ml, score) | OLS / mixture likelihood | ≤ 4e-5 |
| conditional analysis, multi-phenotype Wilks' Λ, phased BGEN, haploid chrX | numpy / statsmodels | ≤ 2e-5 |
| step 2 QT, BT score, SPA, Firth | numpy, statsmodels GLM with offset, independent SPA and Firth | ≤ 5e-6 |
| step 2 on a null phenotype | λ_GC | 1.02 |
| burden masks | numpy | ≤ 5e-6 |
| SKAT | Monte Carlo (10⁶ draws) + χ² bounds | within 3.1 SE |
| SKAT-O | fully simulated SKAT-O (no shared code) and a port of the SKAT R algorithm | within MC error (e.g. 0.0935 vs 0.0933) |
| gene tests on a null phenotype | KS test of uniformity | p = 0.63 |
| `--perm` trees: within-block, whole-block, multi-level (HCP-like families) | constraints checked on 2,000–3,000 drawn permutations; χ² uniformity | all respected; uniform |
| `--perm` statistics (expected, score) | independent Freedman–Lane in numpy with the same permutations | identical hit counts |
| `--perm` on a null phenotype | asymptotic p | Spearman 0.998 |

```bash
python3 tests/simulate.py testdata
python3 tests/check_assoc.py   build/plink2_gpu testdata
python3 tests/check_regenie.py build/plink2_gpu testdata
python3 tests/check_perm.py    build/plink2_gpu testdata
tests/gpu_parity.sh build-cuda/plink2_gpu        # on a GPU machine
```

## Known limitations

* The GPU path is compile-tested only so far (no GPU was available during development).
* Not yet compared against the SNPTEST and REGENIE binaries themselves; the references above are
  independent re-implementations of the same statistics.
* LOCO files follow REGENIE's layout but are meant for this tool's step 2 (prediction scales may differ
  from REGENIE's own files).
* REGENIE's SBAT test and `--lowmem` are not implemented; step 1 keeps level-0 predictions in memory
  (samples × blocks × 5 doubles per phenotype).
* Multi-allelic variants are skipped (split them first). p-values use the normal / χ² reference
  distributions (no t-distribution), as REGENIE does.
