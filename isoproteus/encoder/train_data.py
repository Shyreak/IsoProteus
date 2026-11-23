"""Training data of the long-context encoder (GTEx junction usage + GENCODE site labels; labels only, never inputs).

Coordinates: 1-based, intron (a, b) = first / last intron base (Snaptron start / end).
Per chromosome (precompute):
  loci  (strand, c0, R) of the gene windows
  jx    GTEx Snaptron junctions per strand: arrays a, b, reads
  site  GTEx reads per site per strand: left {a: reads of junctions starting there}, right {b: ...}
  mx    per locus: the largest site count (left or right) inside the window, same strand (usage normaliser)
  gc    GENCODE intron ends per strand (all transcripts with >= 2 exons): sets left (a), right (b)
Example = an output window of LOUT bases inside a locus (input LOUT + 2 FLANK, sense strand). Targets:
  use (2, LOUT) donor / acceptor usage = cbrt(site reads / locus mx) clipped to 1; gc (2, LOUT) GENCODE donor /
  acceptor; mask (LOUT,) inside the window; junctions (o_donor, o_acceptor, cbrt(reads / mx)) inside the window.
"""
import collections
import gzip
import os
import pickle

import numpy as np

from isoproteus.encoder.longctx import KJ, LOUT, SeqWindows


def load_gtex(path, chrom):
    """Snaptron junction table (tabix): {(strand, a, b): reads}, left / right site totals."""
    import pysam
    tb = pysam.TabixFile(path)
    cov = {}
    for r in tb.fetch(chrom):
        f = r.split("\t")
        cov[(f[5], int(f[2]), int(f[3]))] = float(f[13])
    tl, tr = collections.Counter(), collections.Counter()
    for (s, a, b), c in cov.items():
        tl[(s, a)] += c; tr[(s, b)] += c
    return cov, tl, tr


def precompute(chrom, windows, gtex_path, gencode_gtf, out_path):
    loci = [(w["strand"], int(w["c0"]), int(w["R"])) for w in windows]
    cov, tl, tr = load_gtex(gtex_path, chrom)
    jx = {}
    for s in "+-":
        v = np.array([(a, b, c) for (ss, a, b), c in cov.items() if ss == s], np.float64).reshape(-1, 3)
        jx[s] = (v[:, 0].astype(np.int64), v[:, 1].astype(np.int64), v[:, 2].astype(np.float32))
    site = {s: ({a: c for (ss, a), c in tl.items() if ss == s}, {b: c for (ss, b), c in tr.items() if ss == s}) for s in "+-"}
    srt = {}
    for s in "+-":
        pos = np.array(list(site[s][0]) + list(site[s][1]), np.int64)
        val = np.array(list(site[s][0].values()) + list(site[s][1].values()), np.float64)
        o = np.argsort(pos); srt[s] = (pos[o], val[o])
    mx = []
    for s, c0, R in loci:
        pos, val = srt[s]; i, j = np.searchsorted(pos, c0), np.searchsorted(pos, c0 + R)
        mx.append(float(val[i:j].max()) if j > i else 0.0)
    gc = {"+": (set(), set()), "-": (set(), set())}
    tx = collections.defaultdict(list)
    with (gzip.open(gencode_gtf, "rt") if gencode_gtf.endswith(".gz") else open(gencode_gtf)) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 9)
            if f[0] != chrom or f[2] != "exon":
                continue
            t = f[8].split('transcript_id "', 1)[1].split('"', 1)[0]
            tx[(t, f[6])].append((int(f[3]), int(f[4])))
    for (t, s), ex in tx.items():
        ex.sort()
        for (s1, e1), (s2, e2) in zip(ex[:-1], ex[1:]):
            gc[s][0].add(e1 + 1); gc[s][1].add(s2 - 1)
    with open(out_path, "wb") as fh:
        pickle.dump({"loci": loci, "jx": jx, "site": site, "mx": mx, "gc": gc}, fh, protocol=4)


class Chrom(SeqWindows):
    """Per-chromosome label arrays. min_mx: loci with GTEx max site count below are skipped."""

    def __init__(self, chrom, data_path, min_mx=1000.0):
        super().__init__(chrom)
        with open(data_path, "rb") as fh:
            d = pickle.load(fh)
        self.loci, self.mx, self.jx = d["loci"], d["mx"], d["jx"]
        self.ok = [i for i, m in enumerate(self.mx) if m >= min_mx]
        self.site = {}
        for s in "+-":
            L, R = d["site"][s]
            self.site[s] = tuple((np.array(list(D), np.int64), np.array(list(D.values()), np.float64)) for D in (L, R))
        self.gc = {s: tuple(np.array(sorted(x), np.int64) for x in d["gc"][s]) for s in "+-"}

    def windows(self, rng=None):
        """Output-window starts tiling every usable locus (random phase if rng)."""
        out = []
        for li in self.ok:
            s, c0, R = self.loci[li]
            ph = int(rng.integers(0, LOUT)) if rng is not None else 0
            st = c0 - ph if rng is not None else c0
            for w0 in range(st, c0 + R, LOUT):
                out.append((li, w0))
        return out

    def example(self, li, w0):
        s, c0, R = self.loci[li]; mx = self.mx[li]
        lo, hi = max(w0, c0), min(w0 + LOUT, c0 + R)
        x = self.seq_onehot(s, w0)
        use = np.zeros((2, LOUT), np.float32); gcl = np.zeros((2, LOUT), np.float32); mask = np.zeros(LOUT, np.float32)
        mask[self.o_of(s, w0, np.arange(lo, hi))] = 1.0
        don_ch, acc_ch = (0, 1) if s == "+" else (1, 0)
        for side, ch in ((0, don_ch), (1, acc_ch)):
            pos, val = self.site[s][side]
            m = (pos >= lo) & (pos < hi)
            use[ch, self.o_of(s, w0, pos[m])] = np.minimum(np.cbrt(val[m] / mx), 1.0)
            gp = self.gc[s][side]; gp = gp[(gp >= lo) & (gp < hi)]
            gcl[ch, self.o_of(s, w0, gp)] = 1.0
        a, b, c = self.jx[s]
        m = (a >= lo) & (b < hi)
        oa, ob = self.o_of(s, w0, a[m]), self.o_of(s, w0, b[m])
        od, oc = (oa, ob) if s == "+" else (ob, oa)
        junc = np.stack([od, oc, np.minimum(np.cbrt(c[m] / mx), 1.0)], 1) if m.any() else np.zeros((0, 3))
        return x, use, gcl, mask, junc


def junction_batch(use, gcl, mask, junc, rng, K=KJ):
    """Base-phase junction positions: sites with usage > 0 or a GENCODE label (highest usage first, cap K), filled to
    K with random in-window positions; target (K, K) upper triangle (donor i < acceptor j in sense order)."""
    score = np.maximum(use.max(0), gcl.max(0) * 0.01) * mask
    cand = np.where(score > 0)[0]
    if len(cand) > K:
        cand = cand[np.argsort(-score[cand])[:K]]
    rest = np.setdiff1d(np.where(mask > 0)[0], cand)
    fill = rng.choice(rest, min(K - len(cand), len(rest)), replace=False) if len(rest) else np.zeros(0, np.int64)
    pos = np.sort(np.concatenate([cand, fill]).astype(np.int64))
    valid = np.zeros(K, np.float32); valid[:len(pos)] = 1.0
    pos = np.concatenate([pos, np.zeros(K - len(pos), np.int64)])
    T = np.zeros((K, K), np.float32)
    idx = {int(p): i for i, p in enumerate(pos[:int(valid.sum())])}
    for od, oc, t in junc:
        i, j = idx.get(int(od)), idx.get(int(oc))
        if i is not None and j is not None and i < j:
            T[i, j] = t
    return pos, valid, T


def candidate_sites(loci):
    """[(genomic positions, type) per locus] of the candidate cache."""
    return [(np.asarray(ex["site_pos"], np.int64) + int(ex["c0"]), np.asarray(ex["site_type"], np.int8)) for ex in loci]


class UsageChrom(Chrom):
    """Usage fine-tune examples: junction positions = candidate sites of the decoder cache plus
    all GTEx-used sites, with donor / acceptor roles (cap K, GTEx-used first); read matrix for the competition loss."""

    def __init__(self, chrom, data_path, cand):
        super().__init__(chrom, data_path)
        self.cand = cand

    def item(self, li, w0, rng, K=KJ):
        s, c0, R = self.loci[li]; mx = self.mx[li]
        x, use, gcl, mask, _ = self.example(li, w0)
        lo, hi = max(w0, c0), min(w0 + LOUT, c0 + R)
        pos = {}
        for side in (0, 1):
            role = side if s == "+" else 1 - side
            p, v = self.site[s][side]; m = (p >= lo) & (p < hi) & (v > 0)
            for o, val in zip(self.o_of(s, w0, p[m]), v[m]):
                e = pos.setdefault(int(o), [0, 0, 0.0]); e[role] = 1; e[2] = max(e[2], float(val))
            g, t = self.cand[li]; m = (g >= lo) & (g < hi) & (t == side)
            for o in self.o_of(s, w0, g[m]):
                e = pos.setdefault(int(o), [0, 0, 0.0]); e[role] = 1
        keys = sorted(pos, key=lambda o: -pos[o][2])[:K]
        keys.sort(); n = len(keys)
        P_ = np.zeros(K, np.int64); P_[:n] = keys
        valid = np.zeros(K, np.float32); valid[:n] = 1
        don = np.zeros(K, np.float32); acc = np.zeros(K, np.float32)
        for q, o in enumerate(keys):
            don[q], acc[q] = pos[o][0], pos[o][1]
        idx = {o: q for q, o in enumerate(keys)}
        Rm = np.zeros((K, K), np.float32)
        a, b, c = self.jx[s]
        m = (a >= lo) & (b < hi)
        oa, ob = self.o_of(s, w0, a[m]), self.o_of(s, w0, b[m])
        od, oc = (oa, ob) if s == "+" else (ob, oa)
        for i_, j_, r in zip(od, oc, c[m]):
            i, j = idx.get(int(i_)), idx.get(int(j_))
            if i is not None and j is not None and i < j:
                Rm[i, j] = r
        T = np.minimum(np.cbrt(Rm / max(mx, 1.0)), 1.0).astype(np.float32)
        return x, use, gcl, mask, P_, valid, don, acc, Rm, T


def data_path(work_dir, chrom):
    return os.path.join(work_dir, "encoder_data", f"data_{chrom}.pkl")
