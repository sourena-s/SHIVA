# SHIVA: Statistical Hub for Integrated Variant Analysis

**SHIVA (Statistical Hub for Integrated Variant Analysis) is a GPU port of several widely used programs
for genomic analysis**, brought together in a single tool. The statistical models have been adapted based
on published literature and implemented in C++/CUDA, with some parts [ported from or modelled on existing
code](#code-ported-from-or-modelled-on-other-software); the credit for them belongs to the authors of the
[original software](#original-software-and-citation). If you use this port in your research, please cite
the original software, and the software and methods listed under the
[additional features](#additional-features-and-improvements), for each analysis you ran.

It runs GWAS on Oxford-format imputed data (BGEN / GEN) in C++17, with optional NVIDIA GPU
acceleration (cuBLAS + CUDA kernels; built for A100 `sm_80` and H100 `sm_90`).

It covers five families of analysis in one binary:

* **PLINK / PLINK 2-style single-variant tests**: linear and logistic regression on allele dosages
  (`--assoc --method expected`) or on hard calls, including PLINK `.bed` files.
* **SNPTEST-style single-variant tests** on genotype probabilities, including the
  missing-data-likelihood methods that model imputation uncertainty directly
  (frequentist only; Bayesian tests are intentionally not included).
* **REGENIE-style whole-genome regression**: step 1 (block ridge, LOCO predictions)
  and step 2 (score tests with SPA or Firth correction).
* **Gene-based rare-variant tests** on step-2 nulls: burden masks and
  SKAT / SKAT-O / SKATO-ACAT / ACAT-V / ACAT-O.
* **Adaptive permutation p-values** with FSL PALM's exchangeability blocks, for the
  single-variant tests and for the gene-based tests of quantitative traits.

> Status: v0.1. Every statistic is checked against independent reference code, the
> exchangeability-block permutations against sets enumerated by PALM itself, and step 2
> against REGENIE's published example output (see [Validation](#validation)). The CUDA
> backend has been run on NVIDIA A100 and H100 GPUs, where `tests/gpu_parity.sh` confirms that GPU
> and CPU outputs agree; run it on your own machine to check yours.

## Original software and citation

* **PLINK 2** (allele-dosage regression, `.bed` input): [source code](https://github.com/chrchang/plink-ng).
  Chang CC, et al. Second-generation PLINK: rising to the challenge of larger and richer datasets.
  *GigaScience* 4:7 (2015). [doi:10.1186/s13742-015-0047-8](https://doi.org/10.1186/s13742-015-0047-8)
* **SNPTEST** (`--assoc`: tests that model genotype uncertainty):
  [software page](https://www.chg.ox.ac.uk/~gav/snptest/) (distributed as compiled programs).
  Marchini J, et al. A new multipoint method for genome-wide association studies by imputation of
  genotypes. *Nature Genetics* 39:906–913 (2007). [doi:10.1038/ng2088](https://doi.org/10.1038/ng2088)
* **REGENIE** (`--step1`, `--step2`, burden masks): [source code](https://github.com/rgcgithub/regenie).
  Mbatchou J, et al. Computationally efficient whole-genome regression for quantitative and binary
  traits. *Nature Genetics* 53:1097–1103 (2021). [doi:10.1038/s41588-021-00870-7](https://doi.org/10.1038/s41588-021-00870-7)
* **SKAT / SKAT-O** (`--vc-tests skat,skato`): [source code](https://github.com/leelabsg/SKAT).
  * SKAT: Wu MC, et al. Rare-variant association testing for sequencing data with the sequence kernel
    association test. *American Journal of Human Genetics* 89:82–93 (2011). [doi:10.1016/j.ajhg.2011.05.029](https://doi.org/10.1016/j.ajhg.2011.05.029)
  * SKAT-O: Lee S, Wu MC, Lin X. Optimal tests for rare variant effects in sequencing association
    studies. *Biostatistics* 13:762–775 (2012). [doi:10.1093/biostatistics/kxs014](https://doi.org/10.1093/biostatistics/kxs014)
* **ACAT** (`--vc-tests acatv,acato,skato-acat`): [source code](https://github.com/yaowuliu/ACAT).
  Liu Y, et al. ACAT: a fast and powerful p value combination method for rare-variant analysis in
  sequencing studies. *American Journal of Human Genetics* 104:410–421 (2019). [doi:10.1016/j.ajhg.2019.01.002](https://doi.org/10.1016/j.ajhg.2019.01.002)
* **SAIGE-GENE+** (variance correction in gene-based tests of binary traits; also used by REGENIE):
  [source code](https://github.com/saigegit/SAIGE). Zhou W, et al. SAIGE-GENE+ improves the efficiency and
  accuracy of set-based rare variant association tests. *Nature Genetics* 54:1466–1469 (2022).
  [doi:10.1038/s41588-022-01178-w](https://doi.org/10.1038/s41588-022-01178-w)

### Code ported from or modelled on other software

* **SKAT-O** (`src/vctests.cpp`, `src/stats.cpp`): the mixture parameters of the SKAT-O null distribution and
  the modified Liu moment matching are C++ ports of `SKAT_Optimal_Param` and `Get_Liu_Params_Mod` from the
  [SKAT R package](https://github.com/leelabsg/SKAT) (licence: GPL, version 2 or later).
* **Exchangeability blocks** (`src/permtree.hpp`, `src/permtree.cpp`): a separate C++ implementation written to
  reproduce the rules in the code of [PALM](https://github.com/andersonwinkler/PALM) (`palm_takeargs.m`,
  `palm_reindex.m`, `palm_tree.m`, `palm_permtree.m`; licence: GPL, version 3 or later).
* **Test data**: `tests/regenie_example` contains example data and expected output from
  [REGENIE](https://github.com/rgcgithub/regenie) (MIT licence, included there).

## Additional features and improvements

Developed for this version, beyond porting the original programs. The software and publications each
feature is based on are listed under it.

* **Adaptive permutation p-values** (`--perm`) for single-variant tests and for gene-based tests of
  quantitative traits, stopping early for variants that are clearly not significant.
  * Software: PALM ([source code](https://github.com/andersonwinkler/PALM)). Winkler AM, et al. Permutation
    inference for the general linear model. *NeuroImage* 92:381–397 (2014).
    [doi:10.1016/j.neuroimage.2014.01.060](https://doi.org/10.1016/j.neuroimage.2014.01.060)
  * Early stopping: Besag J, Clifford P. Sequential Monte Carlo p-values. *Biometrika* 78:301–304 (1991).
    [doi:10.1093/biomet/78.2.301](https://doi.org/10.1093/biomet/78.2.301)
  * Permutation with covariates: Freedman D, Lane D. A nonstochastic interpretation of reported significance
    levels. *Journal of Business & Economic Statistics* 1:292–298 (1983).
    [doi:10.1080/07350015.1983.10509354](https://doi.org/10.1080/07350015.1983.10509354)
* **Exchangeability blocks** (`--eb`) for families and other related or clustered samples.
  * Software: PALM ([source code](https://github.com/andersonwinkler/PALM)). Winkler AM, et al. Multi-level
    block permutation. *NeuroImage* 123:253–268 (2015).
    [doi:10.1016/j.neuroimage.2015.05.092](https://doi.org/10.1016/j.neuroimage.2015.05.092)
* **Tail approximation** (`--perm-tail`) for very small permutation p-values, constrained to avoid p-values
  that are far too small.
  * Software: PALM ([source code](https://github.com/andersonwinkler/PALM)). Winkler AM, et al. Faster
    permutation inference in brain imaging. *NeuroImage* 141:502–516 (2016).
    [doi:10.1016/j.neuroimage.2016.05.068](https://doi.org/10.1016/j.neuroimage.2016.05.068)
  * Method: Knijnenburg TA, et al. Fewer permutations, more accurate P-values. *Bioinformatics* 25:i161–i168
    (2009). [doi:10.1093/bioinformatics/btp211](https://doi.org/10.1093/bioinformatics/btp211)
  * Fitting the tail: Zhang J, Stephens MA. A new and efficient estimation method for the generalized Pareto
    distribution. *Technometrics* 51:316–325 (2009).
    [doi:10.1198/tech.2009.08017](https://doi.org/10.1198/tech.2009.08017)
* **Extra calibration of SKAT and SKAT-O for binary traits with few cases** (`--vc-resample`), on top of the
  SPA-based variance correction, which alone is not enough for rare variants at low case counts. It combines
  exact resampling of rare-variant carriers with a normal approximation for everyone else.
  * Software: SKAT ([source code](https://github.com/leelabsg/SKAT)). Lee S, et al. Optimal unified approach for
    rare-variant association testing with application to small-sample case-control whole-exome sequencing
    studies. *American Journal of Human Genetics* 91:224–237 (2012).
    [doi:10.1016/j.ajhg.2012.06.007](https://doi.org/10.1016/j.ajhg.2012.06.007)
* **Automatic fallback from SPA to Firth** in single-variant and burden tests of binary traits: when the
  saddlepoint approximation has no solution, the Firth test is used and noted in the output, so an
  uncorrected p-value is never reported as a corrected one.
  * SPA: Dey R, et al. A fast and accurate algorithm to test for binary phenotypes and its application to
    PheWAS. *American Journal of Human Genetics* 101:37–49 (2017).
    [doi:10.1016/j.ajhg.2017.05.014](https://doi.org/10.1016/j.ajhg.2017.05.014)
  * Firth: Firth D. Bias reduction of maximum likelihood estimates. *Biometrika* 80:27–38 (1993).
    [doi:10.1093/biomet/80.1.27](https://doi.org/10.1093/biomet/80.1.27)
* **Joint test of several quantitative traits** (`--mpheno-joint`).
  * Method (Wilks' lambda): Wilks SS. Certain generalizations in the analysis of variance. *Biometrika*
    24:471–494 (1932). [doi:10.1093/biomet/24.3-4.471](https://doi.org/10.1093/biomet/24.3-4.471)
* **GPU acceleration** of the dense computations, with the CPU giving the same results; see
  [What runs on the GPU](#what-runs-on-the-gpu) for what is and is not accelerated.
  * Software: [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) (cuBLAS, cuSOLVER).
* **One program and one set of inputs** (BGEN, GEN, PLINK `.bed`) for SNPTEST-style, REGENIE-style and
  gene-based tests.
* **Safer output**: models that cannot be estimated are reported as `singular` without a p-value, failed
  fits are flagged per variant instead of stopping the run, and ambiguous `-9` phenotype codes are refused.

This is an independent project, not affiliated with or endorsed by the authors of these programs.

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

**Effect allele.** By default the tested allele is the **second** allele of each variant
(BGEN/GEN allele B, PLINK A2), i.e. the first allele is the reference. That is SNPTEST's
convention, fits UK Biobank BGEN files, and equals REGENIE with `--ref-first`. REGENIE's own
default and PLINK's A1 are the opposite: add `--ref-last` to test the first allele instead.
Outputs always list the tested allele second (`ALLELE_B`, `ALLELE1`) with its frequency.

**Sample IDs.** Phenotype and covariate files are matched on IID. BGEN files written by plink2
label samples `FID_IID`; those labels are recognised and resolved against the phenotype file.

**Missing values** are `NA` / `nan` / empty, for phenotypes and covariates. `-9` is an ordinary number, **not**
a missing code as in PLINK: recode it first. A phenotype containing -9 gives a warning, and one that otherwise
only has the values 0/1/2 is refused (unless `--qt`). Binary traits are detected from 0/1 or 1/2 coding (or forced
with `--bt` / `--qt`); a trait with values 0/1/2 needs `--bt` to be read as PLINK case/control.

## SNPTEST-style association (`--assoc`)

```bash
shiva --bgen chr1.bgen --sample chr1.sample --pheno ph.txt --pheno-name bmi,t2d \
  --covar cov.txt --covar-name age,sex,PC1-PC10 --assoc --method score --model add,gen --out res
```

| `--method` | What it does |
|---|---|
| `threshold` | hard calls where the top probability ≥ `--call-threshold` (0.9), others missing; GLM |
| `expected` | expected genotype encoding (dosage); GLM — the plink2 `--glm` equivalent |
| `score` | score test of the **missing-data likelihood** Σ_g P(g) f(y\|g) (Louis information); falls back to an EM likelihood-ratio test (`TEST` = LRT, `NOTE` = `score_failed_em_lrt`) when the observed information is below 10% of the complete-data information (ratio of determinants) or not positive definite, the rule SNPTEST v2.4.1 applies |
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
(`separation`, `singular`, `score_failed_em_lrt`, …). `singular` means the model cannot be estimated
(e.g. `gen` when one homozygous genotype is absent); no statistic is reported.

### Adaptive permutation with exchangeability blocks (`--perm`)

```bash
shiva --bgen chr1.bgen --sample chr1.sample --pheno ph.txt --pheno-name bmi \
  --covar cov.txt --covar-name age,sex,PC1-PC10 --assoc --method expected \
  --perm --eb eb.csv --perm-batch 1000 --perm-max 1000000 --perm-hits 10 --out res
```

**Exchangeability blocks** (`--eb`) follow FSL PALM's `-eb` file and rules exactly; the tool is
tested to draw precisely the permutation sets that PALM's own code enumerates.

* **One column** of block indices, used as in PALM:
  default (or `--within`): observations are shuffled within their block;
  `--whole`: equal-sized blocks are shuffled as units, order inside kept;
  `--within --whole`: both.
* **Several columns** (leftmost = highest level), PALM's multi-level notation:
  a **positive** index means its sub-blocks (next column) are shuffled with each other **as
  wholes**; a **negative** index means they **stay in place** and shuffling continues inside them.
  * The first column must hold a single value (`-1` or `1`) describing the top level.
  * The last column identifies the observations. If one last-column index covers several
    observations they stay together in fixed order, so add an observation column to shuffle them:
    within-block is `-1 1 1 / -1 1 2 / -1 2 1 / ...`, whole-block `1 -1 1 / 1 -1 2 / 1 -2 1 / ...`.
  * Blocks shuffled as wholes must have the same size, sign and inner structure.
  * Files written by PALM's `hcp2blocks` (`-1, family type, family, sib type, subject`) work as is.
* The file has one row per sample of the genotype file, in its order (as in PALM), or starts with a
  header line and has the IID in the first column (`IID top family subject`), in any order.
* Samples dropped for missing phenotype or covariates are removed from the tree; if that leaves
  whole-shuffled blocks of unequal size the run stops with an error.
* Without `--eb`, all samples are exchangeable.

**Permutation scheme**: Freedman–Lane (covariate residuals are permuted and re-residualised) with
the same statistic as the observed one: the OLS Wald χ² for `--method expected`, the missing-data
score statistic for `--method score`, for any `--model`. Like PALM, binary phenotypes are permuted
under the linear model. Missing genotypes are mean-imputed in this mode.

**Adaptive stopping** (Besag & Clifford): a variant stops at the permutation that gives its
`--perm-hits`-th statistic at least as large as the observed one (EMP_P = hits / permutations);
otherwise it runs to `--perm-max` (EMP_P = (hits+1)/(nperm+1)). All variants see the same seeded
permutations (`--seed`). Permutations are random draws from the tree (not an exhaustive
enumeration), so with very few possible permutations they repeat; a warning says so.

Each batch of `--perm-batch` permutations is one GEMM of the permuted residuals against the genotype
moments (GPU when available); the batch is reduced automatically if N × batch would exceed ~1 GB.
Output: `{out}.{pheno}.{model}.{method}.perm.tsv` with CHISQ, asymptotic P, EMP_P, NPERM, HITS.
Not included: sign-flipping (PALM `-ise`) and variance groups (`-vg`).

**Tail approximation** (`--perm-tail`). A test that reaches `--perm-max` (10,000 by default with
this flag) with fewer than `--perm-hits` exceedances gets `TAIL_P` (and `TAIL_NEXC`): a generalised
Pareto distribution is fitted to the largest permuted statistics (Knijnenburg et al. 2009; PALM's
`-accel tail`, Winkler et al. 2016) by the Zhang–Stephens estimator, starting from 250 exceedances
and dropping 10 at a time until an Anderson–Darling test (parametric bootstrap) accepts the fit.
The shape is constrained to ξ ≥ 0: the statistics here (score χ², SKAT's Q, −log p of the
p-valued tests) have exponential-type tails, and unconstrained negative shapes gave p-values up to
1,000× too small. `EMP_P` is unchanged, so the exact bound (hits+1)/(nperm+1) stays alongside.

Accuracy, from 10,000 permutations (one-variant score tests; reference = asymptotic p, which agreed
with 5-million-permutation runs to within 0.09 log10 units on 13 variants):

| asymptotic p | n | median log10(TAIL_P / p) | middle 50% | TAIL_P > 10× too small |
|---|---|---|---|---|
| 1e-5 – 1e-3 | 140 | +0.04 | −0.06 … +0.17 | 0% |
| 1e-6 – 1e-5 | 39 | +0.27 | −0.02 … +0.67 | 0% |
| 1e-7 – 1e-6 | 31 | +0.10 | −0.28 … +0.60 | 6% |
| < 1e-7 | 56 | +0.8 | about ±1.5 | 5% |

So treat `TAIL_P` as accurate to a factor of about 2–4 down to 1e-6 and, on average, slightly
conservative; further out it is an order-of-magnitude estimate. When a value matters (near a
significance threshold), raise `--perm-max` for that test: more permutations put the fitted tail
closer to the observed statistic.

**Gene-based tests** (step 2 with `--set-list`, quantitative traits) take the same options:

```bash
shiva --bgen exome.bgen --sample exome.sample --pheno ph.txt --pheno-name bmi \
  --covar cov.txt --covar-name age,sex,PC1-PC10 --step2 --pred s1_pred.list \
  --anno-file anno.txt --set-list sets.txt --mask-def masks.txt --vc-tests skat,skato,acatv,acato \
  --perm --eb eb.csv --perm-max 1000000 --out gene
```

The LOCO- and covariate-adjusted residuals are permuted within the blocks and re-residualised
(Freedman–Lane); every row of the output (each burden mask, SKAT, SKAT-O, SKATO-ACAT, ACAT-V,
ACAT-O) is recomputed for each permutation and stops adaptively on its own. The output gains
the columns `EMP_P NPERM HITS`; the asymptotic columns are unchanged. Inside the permutations,
SKAT-O and the combination tests use a three-moment χ² approximation for their inner p-values;
observed and permuted data go through the same function, so the permutation p-value does not
depend on its accuracy. This is where permutation pays off most: it needs no mixture
distribution, and it is the way to get valid p-values when samples are related or clustered
(families as blocks). Binary traits are refused: permuting residuals is not valid for the
logistic model with a LOCO offset, and for unbalanced binary traits use the SPA/Firth-corrected
tests instead.

**Joint multi-phenotype test** (`--mpheno-joint`, quantitative traits): multivariate regression on
the expected encoding, Wilks' Λ with Bartlett's χ² approximation (df = traits × model df).

## REGENIE-style steps

```bash
# Step 1: whole-genome ridge regression -> LOCO predictions
shiva --bed common --pheno ph.txt --pheno-name bmi,t2d --covar cov.txt --covar-name age,sex,PC1-PC10 \
  --step1 --bsize 1000 --cv 5 --out s1
# Step 2: single-variant tests
shiva --bgen imputed.bgen --sample imputed.sample --pheno ph.txt --pheno-name bmi,t2d \
  --covar cov.txt --covar-name age,sex,PC1-PC10 --step2 --pred s1_pred.list --bt-correction spa --out s2
```

* Step 1: level 0 = ridge regressions on blocks of `--bsize` variants over a heritability grid
  (`--h2-grid`, default 0.01,0.25,0.5,0.75,0.99) with K-fold CV; level 1 = ridge (QT) or
  ridge-logistic (BT) across level-0 predictors with CV-chosen shrinkage; LOCO predictions per
  chromosome. Writes `{out}_N.loco` and `{out}_pred.list`.
  Chromosome labels are matched loosely between steps and files (`chr1` = `01` = `1`, `23` = `X`).
* **Step-1 files are REGENIE's**, in layout and in units, so either tool's step 2 can read the
  other's step 1: header `FID_IID id …`, rows `1`…`23` in order (23 = X; a chromosome that had no
  step-1 variants gets the whole-genome prediction), `NA` where the phenotype is missing;
  quantitative traits hold the prediction for the covariate-adjusted phenotype divided by its
  scale ‖residual‖/√(n − covariates), binary traits the prediction on the logit scale.
  This follows REGENIE's source code and is tested on files laid out as REGENIE writes them, but
  **has not been tried with a file made by a REGENIE binary** (none could be run here).
  `.loco` files written by earlier versions of this tool (phenotype units, no `NA`) must be
  regenerated.
* Step 2: QT — linear score test on y − LOCO with covariates projected out; BT — logistic null
  with the LOCO prediction as offset, score test, and when p < `--pthresh` (0.05) either a
  saddlepoint approximation (`spa`, default) or Firth penalised-likelihood LRT (`firth`).
  Missing genotypes are mean-imputed. Output `{out}_{pheno}.regenie` uses REGENIE's columns.

## Gene-based tests (step 2 with masks)

```bash
shiva --bgen exome.bgen --sample exome.sample --pheno ph.txt --pheno-name bmi \
  --covar cov.txt --covar-name age,sex,PC1-PC10 --step2 --pred s1_pred.list \
  --anno-file anno.txt --set-list sets.txt --mask-def masks.txt --aaf-bins 0.001,0.01 \
  --build-mask max --vc-tests skat,skato,skato-acat,acatv,acato --vc-maxAAF 0.01 --out gene
```

Files use REGENIE's formats (`variant gene annotation`; `gene chrom pos v1,v2,…`; `mask anno1,anno2`).

* **Burden**: one mask per (gene, mask, AAF bin), built with `max`, `sum` or `comphet`
  (capped at 2), tested like a variant (SPA/Firth for BT). `--aaf-bins` defaults to a single 1%
  cut-off as in REGENIE; add `1` for a mask of all annotated variants. AAF is the frequency of the
  tested allele over all analysed samples. (REGENIE's singleton masks are not implemented.)
* **Variance-component tests** on variants with AAF ≤ `--vc-maxAAF`, Beta(`--vc-weights`, default 1,25) weights.
  As in REGENIE (`--vc-MACthr`), variants with MAC ≤ `--ultra-rare-mac` (default 10) enter these
  tests as one collapsed pseudo-variant (largest dosage per sample).
  * `skat` — mixture-of-χ² p-value by characteristic-function inversion (midpoint rule with
    aliasing control, as in Davies' method), switching to a saddlepoint approximation below 1e-6;
  * `skato` — Lee et al. (2012) optimal test over the SKAT package's ρ grid, with exact per-ρ quantiles;
  * `skato-acat` — Cauchy combination of the per-ρ p-values;
  * `acatv` — ACAT-V: Cauchy combination of the single-variant tests;
  * `acato` — ACAT of burden, SKAT and ACAT-V under Beta(1,1) and Beta(a,b) weights.
* **Binary traits**: uncorrected score statistics are badly miscalibrated for rare variants with
  unbalanced case/control counts.
  * Burden and ACAT-V: as in REGENIE and SAIGE-GENE+, each variant whose score test has
    p < `--pthresh` gets its score variance replaced by the one implied by its SPA/Firth-corrected
    test (correlations kept), and the kernel is scaled up further if its burden test would be more
    significant than the corrected burden test.
  * SKAT and SKAT-O: that variance correction is not enough (with under one expected case among
    a variant's carriers, SKAT's statistic has 1.4× the variance and far heavier tails than the
    χ² mixture). They use a resampling small-sample adjustment in the spirit of the SKAT
    package's: `--vc-resample` (default 10,000) null draws of the score vector, with exact
    Bernoulli outcomes for the carriers of variants whose expected outcome variance over carriers
    is below 30 and a normal vector with the exact remaining covariance for everyone else. SKAT's
    p-value comes from a χ² matched to the exact mean and the resampled variance and kurtosis;
    each SKAT-O ρ the same way, and the SKAT-O p-value from the resampled distribution of the
    minimum over ρ (below 50 draws, pmin × the ratio P(min ≤ t)/t taken where 50 draws reach).
    `--vc-resample 0` gives the variance correction only. Genes without such variants use the
    plain mixture.
  * `--bt-correction none` switches all of this off.

Gene sets run in parallel across threads; rare-variant genotypes are held sparsely.

## What runs on the GPU

| Work | GPU (cuBLAS / CUDA) | CPU |
|---|---|---|
| Genotype moments for a chunk of variants (probabilities → E[x], E[xx'], …) | kernel | OpenMP |
| `expected` / `threshold` linear regression, `score` tests (QT and BT), multi-phenotype test, step-2 score tests | one GEMM per chunk & phenotype | BLAS |
| Permutations (`--perm`): re-residualisation and statistics for a batch of permutations | GEMM per batch | BLAS |
| Gene-test permutations: permuting and re-residualising the residuals | GEMM per batch | BLAS |
| Gene-test permutations: statistics of every gene (sparse genotypes × permuted residuals) | — | OpenMP across genes |
| Step 1: covariate projection, X'X per fold, level-0/1 predictions, W'VW for ridge-logistic | GEMM | BLAS |
| Per-variant fits: `ml`, `em`, `newml`, logistic `expected`/`threshold`, interaction tests, Firth, SPA | — | OpenMP across variants |
| Gene-based tests (sparse) | — | OpenMP across genes |

Genotype probabilities are shipped to the GPU as float32 once per chunk; all statistics are double precision.

**Why the gene-based tests stay on the CPU.** Rare variants are sparse: a variant with 20 carriers
needs 20 multiply-adds for its score, whereas a GPU GEMM would process every sample (5,000 times
more arithmetic at 100,000 samples). Timings on 100,000 samples, 300 genes, 3,000 variants with
MAC 2–39, one CPU thread: 13.7 s in total, of which 4.3 s reading the phenotype and step-1 files,
1.1 s reading the genotypes and testing the burden masks, and 8.3 s in the variance-component
tests, nearly all of it evaluating mixture-of-χ² p-values (scalar numerical integration per gene,
independent of the sample size). With 20,000 permutations (+37 s on one thread) most of the time
went to drawing the permutations; these are now drawn in parallel (one random stream per
permutation, so results do not depend on the thread count: 52 s → 34 s on two cores). The
re-residualisation, the one dense product, is on the GPU already.
Run `tests/benchmark.sh build-cuda/shiva 200000 20000` for CPU-vs-GPU timings on your hardware.

## Validation

`tests/simulate.py` writes one simulated dataset in every format; the check scripts compare
the binary against independently written Python (statsmodels, scipy, numpy), against PALM, and
against REGENIE's published example output. CI runs all of them.

| Check | Reference | Result |
|---|---|---|
| BGEN zlib / zstd / uncompressed / v1.1, GEN.gz | each other | identical (v1.1 differs only by its 15-bit precision) |
| `expected` add/dom/rec/het/gen, QT and BT | statsmodels OLS / Logit | rel. diff ≤ 5e-6 (output precision) |
| `threshold` QT and BT | statsmodels on hard calls | ≤ 5e-6 |
| `score` QT/BT, add/gen | numerical gradient/Hessian of the mixture likelihood | ≤ 5e-6 |
| `ml`, `em`, `newml` | BFGS on the mixture likelihood (analytic gradient) | LRT/β ≤ 8e-4 (EM), ≤ 5e-6 (ML) |
| interaction (expected, ml, score) | OLS / mixture likelihood | ≤ 4e-5 |
| conditional analysis, multi-phenotype Wilks' Λ, phased BGEN, haploid chrX | numpy / statsmodels | ≤ 2e-5 |
| **step 2 vs REGENIE itself** (REGENIE's example data, `--ref-last`) | REGENIE's published output file | alleles, N, A1FREQ, INFO, and BETA/SE/CHISQ/LOG10P of all 980 uncorrected variants identical to the printed digits; exact Firth within 0.08 log10 units of REGENIE's approximate Firth |
| step 2 QT, BT score, SPA, Firth | numpy, statsmodels GLM with offset, independent SPA and Firth | ≤ 5e-6 |
| step 2 on a null phenotype | λ_GC | 1.02 |
| burden masks | numpy | ≤ 5e-6 |
| SKAT | Monte Carlo (10⁶ draws) + χ² bounds | within 3.1 SE |
| SKAT-O | fully simulated SKAT-O (no shared code) and a port of the SKAT R algorithm | within MC error (e.g. 0.0935 vs 0.0933) |
| gene tests on a null quantitative phenotype | KS test of uniformity | p = 0.65 |
| rare variants (MAC 2–39), binary trait with 3.6% cases: single-variant | false-positive rate at α = 0.001 over 30,000 tests | SPA 0.0010, Firth 0.0009 (uncorrected: 0.0075) |
| same, gene-based (3,000 tests, CI) at α = 0.01 / 0.001 | false-positive rates | burden 0.011 / 0.002; ACAT-V 0.009 / 0.001; ACAT-O 0.009 / 0.002; SKAT 0.008 / 0.002; SKAT-O 0.008 / 0.001 (uncorrected ACAT-V: 0.047 / 0.015) |
| gene-based, binary traits, 5 scenarios (below) | false-positive rates | all tests calibrated with the resampling adjustment |
| **`--perm` block trees vs PALM itself** | every permutation PALM enumerates for 9 designs (within, whole, both, multi-level, `hcp2blocks`-style families, scrambled rows, label-order cases) | identical permutation sets, uniform draws |
| `--perm` statistics (expected, score) | independent Freedman–Lane in numpy with the same permutations | identical hit counts |
| `--perm` on a null phenotype | asymptotic p | Spearman 0.96 at 10 hits |
| `--perm` for gene tests (burden, SKAT, SKAT-O, SKATO-ACAT, ACAT-V, ACAT-O) | independent Freedman–Lane in numpy/scipy recomputing every statistic for the same 300 permutations | identical hit counts (28 rows over 4 genes) |
| `--perm` for gene tests on a null phenotype, family blocks | asymptotic p | Spearman 0.95; 3.6% of rows below 0.05 |
| `--perm-tail` (GPD tail p from 10,000 permutations) | asymptotic p; 5-million-permutation runs | see the accuracy table under permutation tests |
| step-1 file layout and units | REGENIE's reader and writer (source code) | header, rows 1–23, `NA`, units as REGENIE; a file with REGENIE's column order and tabs gives identical step 2 |

**Binary-trait gene tests, false-positive rates at α = 0.05 / 0.01 / 0.001** (null phenotypes,
genes of 10 variants with MAC 2–39, Beta(1,25) weights, `--vc-maxAAF 0.01`; 30,000 tests per
scenario except 9,000 at N = 20,000; one standard error at 0.001 is 0.00018 for 30,000 tests).
"Variance only" is `--vc-resample 0`, i.e. the previous behaviour.

| Scenario | SKAT, adjusted | SKAT, variance only | SKAT-O, adjusted | SKAT-O, variance only | ACAT-O, adjusted |
|---|---|---|---|---|---|
| N 6,000, 3% cases | .049 / .010 / .0011 | .064 / .019 / .0032 | .051 / .010 / .0015 | .055 / .016 / .0030 | .050 / .011 / .0014 |
| N 6,000, 1% cases | .051 / .010 / .0012 | .077 / .027 / .0048 | .051 / .011 / .0013 | .064 / .022 / .0039 | .053 / .011 / .0010 |
| N 2,000, 10% cases | .045 / .009 / .0012 | .050 / .012 / .0017 | .047 / .010 / .0012 | .049 / .011 / .0013 | .049 / .009 / .0011 |
| N 20,000, 1% cases | .054 / .009 / .0010 | .077 / .030 / .0047 | .056 / .010 / .0011 | .067 / .022 / .0039 | .055 / .011 / .0008 |
| N 6,000, 30% cases | .049 / .009 / .0009 | .049 / .009 / .0008 | .050 / .010 / .0009 | .049 / .009 / .0008 | .054 / .010 / .0010 |

Burden and ACAT-V (unchanged by the adjustment) were calibrated in all five scenarios
(at 0.001: 0.0008–0.0014). The adjusted run took 270–315 s per 30,000 tests on two cores, less
than the variance-only run (375–457 s), because the resampled SKAT-O replaces the numerical
integration over mixture distributions.

```bash
python3 tests/simulate.py testdata
python3 tests/check_assoc.py       build/shiva testdata
python3 tests/check_regenie.py     build/shiva testdata
python3 tests/check_perm.py        build/shiva testdata
python3 tests/check_calibration.py build/shiva calibdata
tests/gpu_parity.sh build-cuda/shiva        # on a GPU machine
```

`tests/palm_fixtures/make_fixtures.m` regenerates the PALM reference sets (Octave/MATLAB + PALM).

## Known limitations

* Not compared against the SNPTEST binary (its download site was not reachable), and REGENIE was
  compared through its published example output only (step 2 single-variant tests; that example has
  one chromosome, so it does not exercise step 1). Step 1, the gene-based tests and the SNPTEST
  methods rest on independent re-implementations and simulation.
* The binary-trait calibration simulations use unrelated samples, 10 variants per gene with
  MAC 2–39 and null phenotypes; they say nothing about power. The adjusted SKAT-O p-value below
  about 50/`--vc-resample` rests on extrapolating P(min ≤ t)/t, which is tested only down to
  α = 0.001.
* Step 1 differs from REGENIE in details (out-of-fold level-1 predictions for LOCO, logistic-null
  residuals at level 0), so predictions from the two tools are close but not equal; the files are
  interchangeable (see above). With missing phenotype values, REGENIE residualises on the
  covariates over all analysed samples after mean-imputing, whereas this tool fits each phenotype
  on its own non-missing samples, so the two differ slightly there.
* REGENIE's SBAT test, singleton masks and `--lowmem` are not implemented; step 1 keeps level-0
  predictions in memory (samples × blocks × 5 doubles per phenotype).
* `INFO` assumes diploid genotypes; for hemizygous males coded 0/2 it is not meaningful.
* Multi-allelic variants are skipped (split them first). p-values use the normal / χ² reference
  distributions (no t-distribution), as REGENIE does. Samples are matched on IID only.
