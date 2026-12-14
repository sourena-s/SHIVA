#!/usr/bin/env python3
"""Simulate rare variants (MAC 2-39) in genes with unbalanced binary traits under the null.

usage: sim_rare.py N_SAMPLES N_GENES VARIANTS_PER_GENE PREVALENCE OUTDIR [SEED]
Writes r.bgen (hard calls, embedded sample IDs), anno.txt, sets.txt, masks.txt, p.txt
(covariates c1 c2, binary traits b0..b5, quantitative q0) and pred.list with all-zero
LOCO predictions, so that step 2 can be run without step 1.
"""
import struct, sys, zlib
import numpy as np
N, G, V = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])   # samples, genes, variants per gene
prev = float(sys.argv[4]); out = sys.argv[5]
rng = np.random.default_rng(int(sys.argv[6]) if len(sys.argv) > 6 else 1)
ids = [f"S{i}" for i in range(N)]
body = b"".join(struct.pack("<H", len(s)) + s.encode() for s in ids)
LSI = 8 + len(body); M = G * V
with open(f"{out}/r.bgen", "wb") as f, open(f"{out}/anno.txt","w") as fa, open(f"{out}/sets.txt","w") as fs:
    f.write(struct.pack("<I", 20 + LSI)); f.write(struct.pack("<III", 20, M, N) + b"bgen" + struct.pack("<I", 1 | (2 << 2) | (1 << 31)))
    f.write(struct.pack("<II", LSI, N) + body)
    pos = 0
    for g in range(G):
        vids = []
        for v in range(V):
            pos += 10; vid = f"1:{pos}"; vids.append(vid)
            f.write(struct.pack("<H", len(vid)) + vid.encode() + struct.pack("<H", len(vid)) + vid.encode() + struct.pack("<H", 1) + b"1" + struct.pack("<I", pos))
            f.write(struct.pack("<H", 2) + struct.pack("<I", 1) + b"A" + struct.pack("<I", 1) + b"G")
            mac = int(rng.integers(2, 40)); gt = np.zeros(N, np.int8); gt[rng.choice(N, mac, replace=False)] = 1
            a = np.where(gt == 0, 255, 0).astype(np.uint8); b = np.where(gt == 1, 255, 0).astype(np.uint8)
            pr = np.empty(2 * N, np.uint8); pr[0::2] = a; pr[1::2] = b
            raw = struct.pack("<IHBB", N, 2, 2, 2) + bytes([2]) * N + struct.pack("<BB", 0, 8) + pr.tobytes()
            comp = zlib.compress(raw, 1); f.write(struct.pack("<II", len(comp) + 4, len(raw)) + comp)
            fa.write(f"{vid} G{g} LoF\n")
        fs.write(f"G{g} 1 {pos} {','.join(vids)}\n")
open(f"{out}/masks.txt","w").write("M1 LoF\n")
c1 = rng.normal(size=N); c2 = rng.integers(0, 2, N)
nb = 6
with open(f"{out}/p.txt","w") as f:
    f.write("IID c1 c2 " + " ".join(f"b{k}" for k in range(nb)) + " q0\n")
    ys = [rng.binomial(1, 1/(1+np.exp(-(np.log(prev/(1-prev)) + 0.5*c1 + 0.3*c2)))) for _ in range(nb)]
    q = rng.normal(size=N)
    for i in range(N):
        f.write(f"{ids[i]} {c1[i]:.4f} {c2[i]} " + " ".join(str(y[i]) for y in ys) + f" {q[i]:.4f}\n")
names = [f"b{k}" for k in range(nb)] + ["q0"]
with open(f"{out}/pred.list","w") as f:
    for k, nm in enumerate(names):
        with open(f"{out}/z{k}.loco","w") as fl:
            fl.write("FID_IID " + " ".join(f"{s}_{s}" for s in ids) + "\n1 " + " ".join(["0"] * N) + "\n")
        f.write(f"{nm} {out}/z{k}.loco\n")
print("cases per trait:", [int(y.sum()) for y in ys])
