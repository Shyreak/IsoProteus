"""Fast learned ORF step: same candidates, features, ranker and output as orf.call / orf.convert_chains.

Speed-ups only (no change of rule):
  - one FASTA read per locus (the region spanned by the stubbed transcripts of its chains) instead of one per exon
    and chain; the transcript of a chain is sliced from it;
  - stop codons / ATGs found with a regular expression; in-frame searches with sorted arrays (searchsorted);
  - codon log-odds of every position from a base-5 lookup table, the mean over a candidate's codons from that array;
  - the XGBoost ranker scores all candidates of all chains of a locus in one call, and only the chosen candidate of
    each chain is converted to genomic coordinates.
The candidate order, feature values and the tie rule (first maximum) are those of orf.candidates / orf.call.
"""
import math
import os
import re
import time

import numpy as np

from isoproteus import genome
from isoproteus import orf as O

_STOP_RE = re.compile(r"(?=(TAA|TAG|TGA))")
_ATG_RE = re.compile(r"(?=ATG)")
_B5 = np.full(256, 4, np.int64)
for _i, _c in enumerate("ACGT"):
    _B5[ord(_c)] = _i
_W = {}


def _codon_table(codon):
    tab = np.zeros(125, np.float64)
    for k, v in codon.items():
        if len(k) == 3 and all(ch in "ACGT" for ch in k):
            tab[25 * "ACGT".index(k[0]) + 5 * "ACGT".index(k[1]) + "ACGT".index(k[2])] = v
    return tab


def chain_rows(key, seq, tables, ctab):
    """(feature rows (n, 24) float32, candidate list [(i, j)], exon list) for one chain, seq = its stubbed transcript
    (sense strand). Mirrors orf.candidates."""
    c, s, introns = key
    ex = O.stub_exons(key)
    order = sorted(ex) if s == "+" else sorted(ex, reverse=True)
    elen = [b - a + 1 for a, b in order]
    junc = np.cumsum(elen)[:-1]
    first, last = int(junc[0]), int(junc[-1])
    n = len(seq)
    stop_pos = np.array([m.start() for m in _STOP_RE.finditer(seq)], np.int64)
    atg = np.array([m.start() for m in _ATG_RE.finditer(seq)], np.int64)
    atg = atg[atg < n - 2]
    if not len(atg) or not len(stop_pos):
        return None
    sbf = [stop_pos[stop_pos % 3 == f] for f in range(3)]
    abf = [atg[atg % 3 == f] for f in range(3)]
    cands = []
    for i in atg.tolist():
        sf = sbf[i % 3]
        k = int(np.searchsorted(sf, i))
        if k >= len(sf):
            continue
        j = int(sf[k]) + 3
        if j - i < O.MIN_LEN:
            continue
        cands.append((i, j, int(sf[k - 1]) if k > 0 else None))
    if not cands:
        return None
    cands.sort(key=lambda z: -(z[1] - z[0]))
    cands = cands[:O.MAX_CAND]
    maxlen = cands[0][1] - cands[0][0]
    internal = max(1, last - first)
    pwm = tables.get("pwm"); codon = tables.get("codon")
    cs = None
    if codon:
        b = _B5[np.frombuffer(seq.encode("latin-1"), np.uint8)]
        if n >= 3:
            ci = 25 * b[:-2] + 5 * b[1:-1] + b[2:]
            cs = np.where((b[:-2] < 4) & (b[1:-1] < 4) & (b[2:] < 4), ctab[np.minimum(ci, 124)], 0.0)
        else:
            cs = np.zeros(0)
    rows = []
    for rank, (i, j, up) in enumerate(cands):
        L = j - i
        jin = int(((junc > i) & (junc < j)).sum())
        cov = max(0, min(j, last) - max(i, first)) / internal
        af = abf[i % 3]
        n_same = int(np.searchsorted(af, i, side="left")) - (int(np.searchsorted(af, up, side="right")) if up is not None else 0)
        ctx = seq[max(0, i - 6):i + 5].rjust(11, "N") if i >= 6 else ("N" * (6 - i) + seq[:i + 5])
        m3 = ctx[3] if len(ctx) == 11 else "N"; p4 = ctx[9] if len(ctx) == 11 else "N"
        kp = sum(pwm[q].get(ctx[q], -2.0) for q in range(11)) if pwm and len(ctx) == 11 else 0.0
        cl = float(np.mean(np.ascontiguousarray(cs[i:j - 3:3]))) if codon else 0.0
        d_stop_last = last - j
        rows.append([math.log(L), L / maxlen, rank, i - first, math.log1p(abs(i - first)) * (1 if i >= first else -1),
                     int(np.searchsorted(junc, i, side="right")), d_stop_last, int(j > last), int(d_stop_last > 55),
                     jin, jin / max(1, len(junc)), cov, int(up is not None), (i - up) if up is not None else 5000,
                     int(n_same == 0), n_same, int(np.searchsorted(atg, i, side="left")),
                     int(m3 == "A"), int(m3 == "G"), int(m3 == "C"), int(p4 == "G"), int(p4 == "A"), kp, cl])
    return np.array(rows, np.float32), [(i, j) for i, j, _ in cands], ex


def _locus_task(args):
    chrom, strand, keys = args
    import xgboost as xgb
    m, tables = O._model()
    if "ctab" not in _W:
        _W["ctab"] = _codon_table(tables.get("codon") or {})
    exs = [O.stub_exons(k) for k in keys]
    lo = min(e[0][0] for e in exs); hi = max(e[-1][1] for e in exs)
    fa = genome.pyfaidx()[chrom]
    region = str(fa[lo - 1:hi]).upper()
    out = {}; allrows = []; meta = []
    for k, ex in zip(keys, exs):
        s = "".join(region[a - lo:b - lo + 1] for a, b in sorted(ex))
        if strand == "-":
            s = s.translate(genome.COMP)[::-1]
        r = chain_rows(k, s, tables, _W["ctab"])
        if r is None:
            out[k] = None; continue
        allrows.append(r[0]); meta.append((k, r[1], r[2], len(r[0])))
    if allrows:
        sc = m.predict(xgb.DMatrix(np.concatenate(allrows, 0), nthread=1))
        o = 0
        for k, cands, ex, nr in meta:
            best = int(np.argmax(sc[o:o + nr])); o += nr
            i, j = cands[best]
            out[k] = (k[0], k[1], O.to_genomic(ex, k[1], i, j))
    return out


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"


def convert_chains(wd, chrom, workers=32, model_path=None, tables_path=None, log=None):
    """chains_<chrom> -> orf_<chrom> {chain key: cds key or None}, as orf.convert_chains."""
    import multiprocessing as mp
    if model_path:
        O.configure(model_path, tables_path)
    L = wd.load("loci", chrom); d = wd.load("chains", chrom)
    seen = set(); tasks = []
    for li, rec in d.items():
        c0 = int(L[li]["c0"]); st = L[li]["strand"]
        ks = []
        for ch in rec:
            k = (chrom, st, tuple((x + c0, y + c0) for x, y in ch))
            if k not in seen:
                seen.add(k); ks.append(k)
        for b in range(0, len(ks), 2000):                   # bounded task size
            tasks.append((chrom, st, ks[b:b + 2000]))
    tasks.sort(key=lambda t: -len(t[2]))
    os.environ["OMP_NUM_THREADS"] = "1"
    res = {}; t0 = time.time()
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        for n, r in enumerate(pool.imap_unordered(_locus_task, tasks), 1):
            res.update(r)
            if log and n % 100 == 0:
                log(f"{chrom} orf {n}/{len(tasks)} tasks, {len(res):,} chains [{time.time() - t0:.0f}s]")
    wd.save(res, "orf", chrom)
    return res
