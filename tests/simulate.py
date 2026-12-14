#!/usr/bin/env python3
"""Simulate a small imputed dataset in every supported input format.

Writes into OUTDIR:
  geno.bgen           BGEN v1.2, layout 2, zlib, 16-bit, embedded sample IDs
  geno_zstd.bgen      same, zstd compression, 8..32-bit mix is not used (16-bit)
  geno_v11.bgen       BGEN v1.1, layout 1, zlib
  geno_phased.bgen    BGEN v1.2 layout 2 phased haplotype probabilities
  geno.gen.gz         Oxford GEN (6-column)  + geno.sample (v2 with covariates/phenotypes)
  geno.bed/.bim/.fam  hard calls of the common variants (for step 1)
  probs.npz           the exact (quantised) probabilities, for reference checks
  pheno.txt covar.txt anno.txt setlist.txt masks.txt
"""
import gzip
import os
import struct
import sys
import zlib

import numpy as np
import zstandard

rng = np.random.default_rng(12345)
out = sys.argv[1] if len(sys.argv) > 1 else "testdata"
os.makedirs(out, exist_ok=True)

N = 1500
CHRS = ["1", "2", "3"]
COMMON_PER_CHR = 200
GENES_PER_CHR = 8
RARE_PER_GENE = 12

# ---------------------------------------------------------------- genotypes
variants = []  # dicts: chrom,id,rsid,pos,a1,a2
probs = []     # N x 3 arrays (P(AA), P(AB), P(BB)) -- B is the counted allele
true_g = []
genes = []
for chrom in CHRS:
    pos = 1000
    for v in range(COMMON_PER_CHR):
        f = rng.uniform(0.05, 0.5)
        g = rng.binomial(2, f, N)
        # imputation uncertainty: posterior-like noise, variable quality per variant
        quality = rng.uniform(0.3, 1.0)
        logits = -((np.arange(3)[None, :] - g[:, None]) ** 2) / max(0.05, 1.2 * (1 - quality)) + rng.normal(0, 0.3, (N, 3))
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        pos += int(rng.integers(500, 5000))
        variants.append(dict(chrom=chrom, id=f"{chrom}:{pos}", rsid=f"rs{chrom}{v:04d}", pos=pos, a1="A", a2="G"))
        probs.append(p)
        true_g.append(g)
    for gi in range(GENES_PER_CHR):
        gname = f"GENE{chrom}_{gi}"
        gvars = []
        pos += 20000
        for r in range(RARE_PER_GENE):
            f = rng.uniform(0.0008, 0.02)
            g = rng.binomial(2, f, N)
            if g.sum() == 0:
                g[rng.integers(0, N)] = 1
            p = np.zeros((N, 3))
            p[np.arange(N), g] = 1.0
            pos += int(rng.integers(10, 300))
            vid = f"{chrom}:{pos}"
            variants.append(dict(chrom=chrom, id=vid, rsid=vid, pos=pos, a1="C", a2="T"))
            probs.append(p)
            true_g.append(g)
            gvars.append(vid)
        genes.append((gname, chrom, pos, gvars))

M = len(variants)
# a few missing genotypes in some common variants
missing = np.zeros((M, N), dtype=bool)
for v in rng.choice(np.arange(0, 60), 6, replace=False):
    missing[v, rng.choice(N, 20, replace=False)] = True


def quantise16(p):
    D = 65535
    a = np.rint(p[:, 0] * D)
    b = np.rint(p[:, 1] * D)
    over = a + b > D
    b[over] = D - a[over]
    return a.astype(np.int64), b.astype(np.int64)


qprobs = np.zeros((M, N, 3))
for v in range(M):
    a, b = quantise16(probs[v])
    qprobs[v, :, 0] = a / 65535
    qprobs[v, :, 1] = b / 65535
    qprobs[v, :, 2] = 1 - qprobs[v, :, 0] - qprobs[v, :, 1]
    qprobs[v, missing[v]] = 0.0

sample_ids = [f"S{i:05d}" for i in range(N)]
sex = rng.integers(1, 3, N)
age = rng.normal(50, 10, N)
pcs = rng.normal(0, 1, (N, 3))
batch = rng.choice(["b1", "b2", "b3"], N)

# ---------------------------------------------------------------- phenotypes
G = np.array(true_g, dtype=float)  # M x N
common = [i for i, v in enumerate(variants) if v["rsid"].startswith("rs")]
poly = G[common].T @ rng.normal(0, 0.03, len(common))
causal = common[10]
gene_causal = [i for i, v in enumerate(variants) if v["id"] in genes[2][3]]
x_gene = G[gene_causal].sum(0)
E = age - age.mean()
y_qt = (0.35 * G[causal] + 0.02 * E + 0.3 * (sex == 2) + pcs @ np.array([0.2, -0.1, 0.05])
        + poly + 0.8 * x_gene + 0.02 * G[common[20]] * E + rng.normal(0, 1, N))
y_qt2 = 0.5 * y_qt + 0.2 * G[common[30]] + rng.normal(0, 1, N)
eta = -1.0 + 0.5 * G[causal] + 0.02 * E + 0.3 * pcs[:, 0] + poly + 0.9 * x_gene
y_bt = rng.binomial(1, 1 / (1 + np.exp(-eta)))
y_null = rng.normal(0, 1, N)
y_qt[rng.choice(N, 15, replace=False)] = np.nan

def fmt(x):
    return "NA" if (isinstance(x, float) and np.isnan(x)) else (f"{x:.6g}" if isinstance(x, float) else str(x))

with open(f"{out}/pheno.txt", "w") as f:
    f.write("FID IID qt qt2 bt null\n")
    for i in range(N):
        f.write(f"{sample_ids[i]} {sample_ids[i]} {fmt(float(y_qt[i]))} {y_qt2[i]:.6g} {y_bt[i] + 1} {y_null[i]:.6g}\n")
with open(f"{out}/covar.txt", "w") as f:
    f.write("FID IID age sex PC1 PC2 PC3 batch\n")
    for i in range(N):
        f.write(f"{sample_ids[i]} {sample_ids[i]} {age[i]:.6g} {sex[i]} {pcs[i,0]:.6g} {pcs[i,1]:.6g} {pcs[i,2]:.6g} {batch[i]}\n")
with open(f"{out}/geno.sample", "w") as f:
    f.write("ID_1 ID_2 missing sex age PC1 qt bt\n")
    f.write("0 0 0 D C C P B\n")
    for i in range(N):
        f.write(f"{sample_ids[i]} {sample_ids[i]} 0 {sex[i]} {age[i]:.6g} {pcs[i,0]:.6g} {fmt(float(y_qt[i]))} {y_bt[i]}\n")

# ---------------------------------------------------------------- BGEN writers
def write_bgen(path, layout=2, compression=1, phased=False, bits=16):
    sample_block = struct.pack("<II", 0, N)
    body = b"".join(struct.pack("<H", len(s)) + s.encode() for s in sample_ids)
    LSI = 8 + len(body)
    sample_block = struct.pack("<II", LSI, N) + body
    LH = 20
    flags = compression | (layout << 2) | (1 << 31)
    header = struct.pack("<III", LH, M, N) + b"bgen" + struct.pack("<I", flags)
    with open(path, "wb") as f:
        f.write(struct.pack("<I", LH + LSI))
        f.write(header)
        f.write(sample_block)
        cz = zstandard.ZstdCompressor()
        for v, var in enumerate(variants):
            def s16(s):
                return struct.pack("<H", len(s)) + s.encode()
            def s32(s):
                return struct.pack("<I", len(s)) + s.encode()
            if layout == 1:
                f.write(struct.pack("<I", N))
                f.write(s16(var["id"]) + s16(var["rsid"]) + s16(var["chrom"]) + struct.pack("<I", var["pos"]))
                f.write(s32(var["a1"]) + s32(var["a2"]))
                q = np.rint(qprobs[v] * 32768).astype("<u2")
                raw = q.tobytes()
                comp = zlib.compress(raw)
                f.write(struct.pack("<I", len(comp)) + comp)
                continue
            f.write(s16(var["id"]) + s16(var["rsid"]) + s16(var["chrom"]) + struct.pack("<I", var["pos"]))
            f.write(struct.pack("<H", 2) + s32(var["a1"]) + s32(var["a2"]))
            D = (1 << bits) - 1
            ploidy = np.full(N, 2, dtype=np.uint8)
            ploidy[missing[v]] |= 0x80
            vals = []
            if phased:
                # derive haplotype probabilities consistent with the genotype distribution's mean
                pB = (qprobs[v, :, 1] + 2 * qprobs[v, :, 2]) / 2
                hA = np.rint((1 - pB) * D).astype(np.int64)
                for i in range(N):
                    vals += [hA[i], hA[i]]
            else:
                a, b = quantise16(qprobs[v]) if bits == 16 else (np.rint(qprobs[v, :, 0] * D).astype(np.int64), np.rint(qprobs[v, :, 1] * D).astype(np.int64))
                for i in range(N):
                    vals += [a[i], b[i]]
            # pack bits little-endian
            acc = 0
            nbits = 0
            out_bytes = bytearray()
            for x in vals:
                acc |= int(x) << nbits
                nbits += bits
                while nbits >= 8:
                    out_bytes.append(acc & 0xFF)
                    acc >>= 8
                    nbits -= 8
            if nbits:
                out_bytes.append(acc & 0xFF)
            raw = struct.pack("<IHBB", N, 2, 2, 2) + ploidy.tobytes() + struct.pack("<BB", 1 if phased else 0, bits) + bytes(out_bytes)
            if compression == 0:
                f.write(struct.pack("<I", len(raw)) + raw)
            else:
                comp = zlib.compress(raw) if compression == 1 else cz.compress(raw)
                f.write(struct.pack("<II", len(comp) + 4, len(raw)) + comp)


write_bgen(f"{out}/geno.bgen", 2, 1)
write_bgen(f"{out}/geno_zstd.bgen", 2, 2)
write_bgen(f"{out}/geno_raw.bgen", 2, 0)
write_bgen(f"{out}/geno_v11.bgen", 1, 1)
write_bgen(f"{out}/geno_phased.bgen", 2, 1, phased=True)

with gzip.open(f"{out}/geno.gen.gz", "wt") as f:
    for v, var in enumerate(variants):
        f.write(f"{var['chrom']} {var['id']} {var['rsid']} {var['pos']} {var['a1']} {var['a2']} ")
        f.write(" ".join(f"{x:.10g}" for x in qprobs[v].ravel()))
        f.write("\n")

# PLINK bed of common variants (hard calls of the true genotypes)
with open(f"{out}/geno.fam", "w") as f:
    for i in range(N):
        f.write(f"{sample_ids[i]} {sample_ids[i]} 0 0 {sex[i]} -9\n")
with open(f"{out}/geno.bim", "w") as f, open(f"{out}/geno.bed", "wb") as fb:
    fb.write(bytes([0x6C, 0x1B, 0x01]))
    for v in common:
        var = variants[v]
        f.write(f"{var['chrom']} {var['rsid']} 0 {var['pos']} {var['a1']} {var['a2']}\n")
        codes = {0: 0b00, 1: 0b10, 2: 0b11}
        by = bytearray((N + 3) // 4)
        for i in range(N):
            by[i >> 2] |= codes[int(true_g[v][i])] << ((i & 3) * 2)
        fb.write(bytes(by))

# gene-based inputs
annos = ["LoF", "missense", "synonymous"]
with open(f"{out}/anno.txt", "w") as fa, open(f"{out}/setlist.txt", "w") as fs:
    for gname, chrom, pos, gvars in genes:
        fs.write(f"{gname} {chrom} {pos} {','.join(gvars)}\n")
        for k, vid in enumerate(gvars):
            fa.write(f"{vid} {gname} {annos[k % 3]}\n")
with open(f"{out}/masks.txt", "w") as f:
    f.write("M1 LoF\nM2 LoF,missense\nM3 LoF,missense,synonymous\n")

# chrX: females diploid, males haploid (ploidy 1) -- BGEN v1.2 layout 2, zlib
def write_x(path, nvar=30):
    xr = np.random.default_rng(99)
    body = b"".join(struct.pack("<H", len(s_)) + s_.encode() for s_ in sample_ids)
    LSI = 8 + len(body)
    pX = []
    with open(path, "wb") as f:
        f.write(struct.pack("<I", 20 + LSI))
        f.write(struct.pack("<III", 20, nvar, N) + b"bgen" + struct.pack("<I", 1 | (2 << 2) | (1 << 31)))
        f.write(struct.pack("<II", LSI, N) + body)
        for v in range(nvar):
            vid = f"X:{5000 + v}"
            f.write(struct.pack("<H", len(vid)) + vid.encode() + struct.pack("<H", len(vid)) + vid.encode())
            f.write(struct.pack("<H", 1) + b"X" + struct.pack("<I", 5000 + v))
            f.write(struct.pack("<H", 2) + struct.pack("<I", 1) + b"A" + struct.pack("<I", 1) + b"G")
            vals, ploidy, rows = [], [], []
            for i in range(N):
                if sex[i] == 1:
                    a = int(xr.integers(0, 256))
                    vals.append(a); ploidy.append(1)
                    rows.append((a / 255, 0.0, 1 - a / 255, 1))
                else:
                    a = int(xr.integers(0, 200)); b = int(xr.integers(0, 256 - a))
                    vals += [a, b]; ploidy.append(2)
                    rows.append((a / 255, b / 255, 1 - (a + b) / 255, 2))
            raw = struct.pack("<IHBB", N, 2, 1, 2) + bytes(ploidy) + struct.pack("<BB", 0, 8) + bytes(vals)
            comp = zlib.compress(raw)
            f.write(struct.pack("<II", len(comp) + 4, len(raw)) + comp)
            pX.append(rows)
    return np.array(pX)


np.save(f"{out}/probs_x.npy", write_x(f"{out}/geno_x.bgen"))

np.savez_compressed(f"{out}/probs.npz", probs=qprobs, missing=missing,
                    ids=np.array([v["id"] for v in variants]), chrom=np.array([v["chrom"] for v in variants]))
print(f"wrote {M} variants x {N} samples to {out}")
