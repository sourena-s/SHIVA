#!/usr/bin/env bash
# Runs every analysis once on the CPU backend and once on the GPU backend and
# compares the outputs. Run this on a machine with an NVIDIA GPU, using a
# CUDA-enabled build:
#
#   cmake -S . -B build-cuda -DPG_CUDA=ON && cmake --build build-cuda -j
#   tests/gpu_parity.sh build-cuda/plink2_gpu
set -euo pipefail
BIN=${1:-build-cuda/plink2_gpu}
DEV2=${PARITY_DEVICE:-gpu}  # set PARITY_DEVICE=cpu to dry-run the script without a GPU
HERE=$(cd "$(dirname "$0")" && pwd)
D=$(mktemp -d)
trap 'rm -rf "$D"' EXIT
python3 "$HERE/simulate.py" "$D" > /dev/null
COV=(--covar "$D/covar.txt" --covar-name age,sex,PC1-PC3,batch)
G=(--bgen "$D/geno.bgen" --pheno "$D/pheno.txt")

run_both() {  # name, args...
  local name=$1; shift
  "$BIN" "$@" --device cpu --out "$D/cpu_$name" > /dev/null 2>&1
  "$BIN" "$@" --device "$DEV2" --out "$D/gpu_$name" 2> "$D/gpu_$name.err" > /dev/null || {
    cat "$D/gpu_$name.err"; exit 1; }
}

run_both expected "${G[@]}" "${COV[@]}" --pheno-name qt,bt --assoc --method expected --model add,gen
run_both score    "${G[@]}" "${COV[@]}" --pheno-name qt,bt --assoc --method score --model add,dom
run_both thresh   "${G[@]}" "${COV[@]}" --pheno-name qt --assoc --method threshold
run_both perm     "${G[@]}" "${COV[@]}" --pheno-name qt2 --assoc --method score --perm --perm-batch 200 --perm-max 2000
run_both mpheno   "${G[@]}" "${COV[@]}" --pheno-name qt,qt2 --mpheno-joint
run_both step1    --bed "$D/geno" --pheno "$D/pheno.txt" "${COV[@]}" --pheno-name qt,bt,qt2 --step1 --bsize 100
run_both geneperm "${G[@]}" "${COV[@]}" --pheno-name qt2 --step2 --pred "$D/cpu_step1_pred.list" \
  --anno-file "$D/anno.txt" --set-list "$D/setlist.txt" --mask-def "$D/masks.txt" \
  --vc-tests skat,skato,acatv,acato --vc-maxAAF 0.05 --perm --perm-batch 200 --perm-max 2000
"$BIN" "${G[@]}" "${COV[@]}" --pheno-name qt,bt --step2 --pred "$D/cpu_step1_pred.list" --device cpu --out "$D/cpu_step2" > /dev/null 2>&1
"$BIN" "${G[@]}" "${COV[@]}" --pheno-name qt,bt --step2 --pred "$D/gpu_step1_pred.list" --device "$DEV2" --out "$D/gpu_step2" > /dev/null 2>&1

grep -h "Compute backend" "$D"/gpu_*.log | sort -u

python3 - "$D" <<'EOF'
import glob, os, sys
import numpy as np
import pandas as pd
D = sys.argv[1]
bad = 0
for cpu in sorted(glob.glob(f"{D}/cpu_*")):
    if not (cpu.endswith(".tsv") or cpu.endswith(".regenie")):
        continue
    gpu = cpu.replace("/cpu_", "/gpu_")
    sep = "\t" if cpu.endswith(".tsv") else " "
    a = pd.read_csv(cpu, sep=sep)
    b = pd.read_csv(gpu, sep=sep)
    num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c])]
    diff = 0.0
    for c in num:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if (np.isfinite(x) != np.isfinite(y)).any():
            diff = max(diff, 1.0)
        if ok.any():
            diff = max(diff, np.max(np.abs(x[ok] - y[ok]) / (np.abs(x[ok]) + 1e-6)))
    status = "OK " if diff < 5e-5 else "DIFF"  # outputs carry 6 significant digits
    bad += diff >= 5e-5
    print(f"{status} {os.path.basename(cpu):40s} max rel diff {diff:.2e}")
# LOCO predictions (rows = chromosomes)
for cpu in sorted(glob.glob(f"{D}/cpu_*.loco")):
    # NA marks samples whose phenotype is missing; it must sit in the same places
    load = lambda f: np.genfromtxt(f, skip_header=1, missing_values="NA", filling_values=np.nan)[:, 1:]
    a, b = load(cpu), load(cpu.replace("/cpu_", "/gpu_"))
    ok = np.isfinite(a)
    diff = 1.0 if (ok != np.isfinite(b)).any() else np.max(np.abs(a[ok] - b[ok])) / (np.max(np.abs(a[ok])) + 1e-12)
    bad += diff >= 1e-6
    print(f"{'OK ' if diff < 1e-6 else 'DIFF'} {os.path.basename(cpu):40s} max rel diff {diff:.2e}")
print("GPU and CPU outputs agree" if bad == 0 else f"{bad} file(s) differ")
sys.exit(1 if bad else 0)
EOF
