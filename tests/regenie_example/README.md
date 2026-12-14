Example data and expected output copied from REGENIE (https://github.com/rgcgithub/regenie,
`example/`, MIT licence, see LICENSE.regenie): 500 samples, 1,000 variants on one
chromosome, binary traits Y1/Y2 and three covariates.

`test_bin_out_firth_Y1.regenie` is REGENIE's own step-2 output for its documented
example (`--bt --firth --approx --pThresh 0.01`, six samples removed). Because all
variants are on a single chromosome, the leave-one-chromosome-out predictions are
zero, so step 2 can be reproduced without step 1. `tests/check_regenie.py` requires
that this tool (with `--ref-last`, REGENIE's allele convention) reproduces
REGENIE's alleles, N, A1FREQ, INFO and, for all variants that REGENIE did not
Firth-correct, BETA / SE / CHISQ / LOG10P to the printed precision.
