"""CDS grammar in sense coordinates.

Locus -> sense-strand sequence, candidate donors D / acceptors A (sense indices), valid start codons S. Sense index o
of genomic g: '+': o = g - c0; '-': o = c0 + R - 1 - g. Intron (genomic first / last intron base) -> sense donor
d = first intron base, acceptor a = last intron base (d < a).
Decode state after the start codon or an acceptor: current exon start x and phase p (coding bases so far mod 3).
  open_stop(x, p): sense index of the first in-frame stop codon starting in the current exon (codons start at
                   x + (3 - p) % 3 + 3k); None if none before the locus end
  valid donors:    d in D with x < d <= q (the coding exon [x, d - 1] contains no in-frame stop); END = stop at q
  valid acceptors: a in A with MIN_INTRON <= a - d + 1 <= MAX_INTRON
Stop codons split across an exon junction are ignored (as Tiberius, which filters them).
"""
import numpy as np

from isoproteus import genome

MIN_INTRON, MAX_INTRON = 30, 1_000_000
MIN_SINGLE = 297                           # single-exon CDS: ORF >= 99 codons before the stop (checked on the reference annotation)


class Locus:
    def __init__(self, ex):
        self.chrom, self.strand, self.c0, self.R = ex["chrom"], ex["strand"], int(ex["c0"]), int(ex["R"])
        s = str(genome.pyfaidx()[self.chrom][self.c0 - 1:self.c0 - 1 + self.R]).upper()
        self.seq = s.translate(genome.COMP)[::-1] if self.strand == "-" else s
        pos = np.asarray(ex["site_pos"], np.int64); typ = np.asarray(ex["site_type"])
        if self.strand == "+":
            self.D = np.sort(pos[typ == 0]); self.A = np.sort(pos[typ == 1])
        else:
            self.D = np.sort(self.R - 1 - pos[typ == 1]); self.A = np.sort(self.R - 1 - pos[typ == 0])
        n = len(self.seq)
        b = np.frombuffer(self.seq.encode(), np.uint8)
        if n >= 3:
            c1, c2, c3 = b[:-2], b[1:-1], b[2:]
            T, A_, G = ord("T"), ord("A"), ord("G")
            is_stop = (c1 == T) & (((c2 == A_) & ((c3 == A_) | (c3 == G))) | ((c2 == G) & (c3 == A_)))
            is_atg = (c1 == A_) & (c2 == T) & (c3 == G)
        else:
            is_stop = is_atg = np.zeros(0, bool)
        sp = np.where(is_stop)[0]
        self.stops = [sp[sp % 3 == f].astype(np.int64) for f in range(3)]
        atg = np.where(is_atg)[0]
        # valid start: some candidate donor in (i, q_i] with q_i the first in-frame stop at or after i (frame 0 at i)
        q = np.full(len(atg), n, np.int64)
        for f in range(3):
            m = atg % 3 == f; sf = np.append(self.stops[f], n)
            q[m] = sf[np.searchsorted(sf, atg[m])]
        dext = np.append(self.D, n + 1)
        ok = dext[np.searchsorted(dext, atg, side="right")] <= q
        self.S = atg[ok].astype(np.int64)
        self.orf_len = dict(zip(atg.tolist(), (q - atg).tolist()))
        self.S1 = atg[(q < n) & (q - atg >= MIN_SINGLE)].astype(np.int64)   # single-exon CDS starts

    def o(self, g):
        return g - self.c0 if self.strand == "+" else self.c0 + self.R - 1 - g

    def open_stop(self, x, p):
        f0 = x + (3 - p) % 3
        sf = self.stops[f0 % 3]
        k = np.searchsorted(sf, f0)
        return int(sf[k]) if k < len(sf) else None

    def valid_donors(self, x, p):
        q = self.open_stop(x, p)
        hi = q if q is not None else len(self.seq)
        return self.D[(self.D > x) & (self.D <= hi)]

    def valid_acceptors(self, d):
        return self.A[(self.A - d + 1 >= MIN_INTRON) & (self.A - d + 1 <= MAX_INTRON)]

    def steps_to_cds(self, start, steps):
        """(start, [(d, a), ...]) in sense indices -> CDS key (genomic coding exons incl. stop) or None (no stop)."""
        x, p = start, 0
        ex = []
        for d, a in steps:
            ex.append((x, d - 1)); p = (p + d - x) % 3; x = a + 1
        q = self.open_stop(x, p)
        if q is None:
            return None
        ex.append((x, q + 2))
        g = self.c0 + np.array(ex) if self.strand == "+" else self.c0 + self.R - 1 - np.array(ex)[:, ::-1]
        return (self.chrom, self.strand, tuple(sorted((int(a), int(b)) for a, b in g)))

    def cds_to_steps(self, cds_key):
        """reference CDS (genomic coding exons) -> (start, [(d, a), ...], stop_start) in sense indices."""
        c, s, ex = cds_key
        ex = sorted(ex)
        introns = [(ex[i][1] + 1, ex[i + 1][0] - 1) for i in range(len(ex) - 1)]
        if s == "+":
            start, stop = self.o(ex[0][0]), self.o(ex[-1][1]) - 2
            steps = [(self.o(a), self.o(b)) for a, b in introns]
        else:
            start, stop = self.o(ex[-1][1]), self.o(ex[0][0]) - 2
            steps = [(self.o(b), self.o(a)) for a, b in reversed(introns)]
        return start, steps, stop

    def check(self, cds_key):
        """teacher-forced pass through the grammar: returns 'ok' or the first failing step."""
        start, steps, stop = self.cds_to_steps(cds_key)
        if not (0 <= start < len(self.seq)) or self.seq[start:start + 3] != "ATG":
            return "start not ATG / outside"
        if start not in set((self.S if steps else self.S1).tolist()):
            return "start not grammar-valid"
        x, p = start, 0
        for d, a in steps:
            if d not in set(self.D.tolist()):
                return "donor not a candidate"
            if d not in set(self.valid_donors(x, p).tolist()):
                return "donor beyond in-frame stop"
            if a not in set(self.A.tolist()):
                return "acceptor not a candidate"
            if a not in set(self.valid_acceptors(d).tolist()):
                return "intron length"
            p = (p + d - x) % 3; x = a + 1
        q = self.open_stop(x, p)
        return "ok" if q == stop else "stop mismatch (split stop / in-frame stop)"


class Gram:
    """Locus masks from the stored token arrays (no FASTA)."""
    def __init__(self, e):
        self.n, self.stops = int(e["R"]), e["stops"]
        self.spos, self.dpos, self.apos = e["spos"], e["dpos"], e["apos"]
        self.nS, self.nD = len(self.spos), len(self.dpos)

    def open_stop(self, x, p):
        f0 = x + (3 - p) % 3
        sf = self.stops[f0 % 3]
        k = np.searchsorted(sf, f0)
        return int(sf[k]) if k < len(sf) else None

    def donor_range(self, x, q):
        """token index range [lo, hi) of donors with x < d <= q (q None -> to the end)."""
        lo = np.searchsorted(self.dpos, x, side="right")
        hi = np.searchsorted(self.dpos, q, side="right") if q is not None else self.nD
        return self.nS + lo, self.nS + hi

    def acceptor_range(self, d):
        lo = np.searchsorted(self.apos, d + MIN_INTRON - 1, side="left")
        hi = np.searchsorted(self.apos, d + MAX_INTRON - 1, side="right")
        return self.nS + self.nD + lo, self.nS + self.nD + hi
