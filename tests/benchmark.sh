#!/usr/bin/env bash
# Times the main analyses on a larger simulated BGEN, on CPU and (if available) GPU.
#   tests/benchmark.sh BINARY [N_SAMPLES] [N_VARIANTS]
set -euo pipefail
BIN=${1:-build-cuda/plink2_gpu}
N=${2:-100000}
M=${3:-20000}
D=$(mktemp -d)
trap 'rm -rf "$D"' EXIT
python3 - "$D" "$N" "$M" <<'EOF'
import struct, sys, zlib
import numpy as np
D, N, M = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(1)
ids = [f"S{i}" for i in range(N)]
body = b"".join(struct.pack("<H", len(s)) + s.encode() for s in ids)
LSI = 8 + len(body)
with open(f"{D}/b.bgen", "wb") as f:
    f.write(struct.pack("<I", 20 + LSI))
    f.write(struct.pack("<III", 20, M, N) + b"bgen" + struct.pack("<I", 1 | (2 << 2) | (1 << 31)))
    f.write(struct.pack("<II", LSI, N) + body)
    for v in range(M):
        chrom = str(1 + v * 3 // M)
        vid = f"{chrom}:{v}"
        f.write(struct.pack("<H", len(vid)) + vid.encode() + struct.pack("<H", len(vid)) + vid.encode())
        f.write(struct.pack("<H", len(chrom)) + chrom.encode() + struct.pack("<I", v + 1))
        f.write(struct.pack("<H", 2) + struct.pack("<I", 1) + b"A" + struct.pack("<I", 1) + b"G")
        p = rng.uniform(0.05, 0.5)
        g = rng.binomial(2, p, N)
        a = np.where(g == 0, 230, np.where(g == 1, 10, 5)).astype(np.uint8)
        b = np.where(g == 1, 235, 10).astype(np.uint8)
        probs = np.empty(2 * N, np.uint8); probs[0::2] = a; probs[1::2] = b
        raw = struct.pack("<IHBB", N, 2, 2, 2) + bytes([2]) * N + struct.pack("<BB", 0, 8) + probs.tobytes()
        comp = zlib.compress(raw, 1)
        f.write(struct.pack("<II", len(comp) + 4, len(raw)) + comp)
with open(f"{D}/p.txt", "w") as f:
    f.write("IID y b c1 c2\n")
    for i, s in enumerate(ids):
        f.write(f"{s} {rng.normal():.4f} {rng.integers(0, 2)} {rng.normal():.4f} {rng.normal():.4f}\n")
EOF
COMMON=(--bgen "$D/b.bgen" --pheno "$D/p.txt" --covar "$D/p.txt" --covar-name c1,c2 --threads "$(nproc)")
for dev in cpu gpu; do
  if [[ $dev == gpu ]] && ! "$BIN" "${COMMON[@]}" --pheno-name y --assoc --device gpu --extract /dev/null --out "$D/x" > /dev/null 2>&1; then
    echo "(no GPU backend available; skipping GPU timings)"; break
  fi
  for job in "expected:--assoc --method expected" "score:--assoc --method score" "gen-score:--assoc --method score --model gen"; do
    name=${job%%:*}; args=${job#*:}
    s=$(date +%s.%N)
    "$BIN" "${COMMON[@]}" --pheno-name y $args --device $dev --out "$D/$dev" > /dev/null 2>&1
    e=$(date +%s.%N)
    printf "%-4s %-10s N=%-7s M=%-7s %8.2fs\n" "$dev" "$name" "$N" "$M" "$(echo "$e - $s" | bc)"
  done
done
