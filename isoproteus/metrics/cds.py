"""CDS-level evaluation.

Gene-finder convention (BRAKER / GeneMark / Tiberius): predictions and reference are compared on the coding sequence
only, with exact coordinates.
  exon level        a CDS exon is correct if an identical CDS exon exists on the other side
  transcript level  a CDS (all coding exons, start and stop codon included) is correct if it is identical
  gene level        a reference gene is found if one of its CDS is predicted exactly; a predicted gene bucket is
                    correct if one of its CDS is in the reference
Main metric: the threshold output (calibrated probability >= t per CDS), threshold_output(); systems are compared by
TP at a matched number of output CDS over a threshold sweep (threshold_sweep, tp_at_matched_n).
Fixed-budget metric: TP@k over the first k distinct CDS per gene bucket (budget_cds).
Predictions are grouped by input window; the evaluation assigns them to reference genes (by_gene_bucket), as it does
for the compared tools.
"""
import gzip
from collections import defaultdict

import numpy as np

from isoproteus import genome
from isoproteus.annotation import assign_buckets


def longest_per_gene(by_gene):
    """Tiberius protocol: keep the longest CDS per gene."""
    return {g: {max(v, key=lambda k: (sum(b - a + 1 for a, b in k[2]), k[2]))} for g, v in by_gene.items() if v}


def standard_metrics(pred_by_bucket, truth_by_gene):
    """Exon / transcript / gene level Sn, Pr, F1. pred_by_bucket: {bucket: {cds}}."""
    T = set().union(*truth_by_gene.values()) if truth_by_gene else set()
    Pd = set().union(*pred_by_bucket.values()) if pred_by_bucket else set()
    te = {(c, s, e) for c, s, k in T for e in k}; pe = {(c, s, e) for c, s, k in Pd for e in k}

    def f(tp_s, n_s, tp_p, n_p):
        sn, pr = tp_s / max(1, n_s), tp_p / max(1, n_p)
        return {"sn": sn, "pr": pr, "f1": 2 * sn * pr / max(1e-12, sn + pr), "n_ref": n_s, "n_pred": n_p}
    return {"exon": f(len(te & pe), len(te), len(te & pe), len(pe)),
            "transcript": f(len(T & Pd), len(T), len(T & Pd), len(Pd)),
            "gene": f(sum(bool(v & Pd) for v in truth_by_gene.values()), len(truth_by_gene),
                      sum(bool(v & T) for v in pred_by_bucket.values() if v), sum(1 for v in pred_by_bucket.values() if v))}


def topk_cds(keys, score, spans, k, cache=None, max_scan=200, caller=None):
    """{bucket: [cds, ...]} first k distinct CDS per gene bucket, keys taken in score order. keys are CDS keys
    (caller None) or intron chains converted by caller(chain) -> cds."""
    cache = {} if cache is None else cache
    caller = caller or (lambda x: x)
    lab = assign_buckets(keys, spans)
    order = np.argsort(-np.asarray(score), kind="stable")
    out, seen = defaultdict(list), defaultdict(int)
    for i in order:
        b = lab[i]
        if len(out[b]) >= k or seen[b] >= max_scan:
            continue
        seen[b] += 1
        kk = keys[i]
        if kk not in cache:
            cache[kk] = caller(kk)
        c = cache[kk]
        if c is not None and c not in out[b]:
            out[b].append(c)
    return out


def budget_cds(keys, score, spans, truth_by_gene, ks=(1, 2, 5, 10, 20, 50), cache=None, caller=None):
    """TP@k over distinct CDS per gene bucket. Returns (rows, top)."""
    T = set().union(*truth_by_gene.values())
    top = topk_cds(keys, score, spans, max(ks), cache, caller=caller)
    rows = []
    for k in ks:
        pred = {b: set(v[:k]) for b, v in top.items()}
        P_ = set().union(*pred.values()) if pred else set()
        n_pred = sum(len(v) for v in pred.values()); tp = len(P_ & T)
        rows.append({"k": k, "tp": tp, "n_pred": n_pred, "precision": tp / max(1, n_pred), "recall": tp / len(T),
                     "genes_found": sum(bool(v & P_) for v in truth_by_gene.values()),
                     "genes_ge2": sum(len(P_ & v) >= 2 for v in truth_by_gene.values())})
    return rows, top


def expected_f1_threshold(probs):
    """Label-free output threshold: the probability level t that maximizes the plug-in
    expected F1 of the calibrated probabilities, E-F1(t) = 2 sum_{p >= t} p / (n(t) + sum p). Needs no annotation of the
    predicted genome; on human it equals the chr19 threshold chosen with labels (0.26154). Returns (t, expected F1)."""
    p = np.sort(np.asarray(list(probs), float))[::-1]; cs = np.cumsum(p); tot = p.sum()
    last = np.r_[np.flatnonzero(np.diff(p) != 0), len(p) - 1]      # last index of each probability level (p >= level)
    ef = 2 * cs[last] / (last + 1 + tot); i = int(np.argmax(ef))
    return float(p[last[i]]), float(ef[i])


def exons_overlap(a, b):
    """True if a coding exon of CDS key a overlaps a coding exon of CDS key b (same chromosome and strand)."""
    return any(x <= d and c <= y for x, y in a[2] for c, d in b[2])


def nonoverlap(cands):
    """cands: [(margin, cds)] of one window. Keeps candidates in order of the margin, skipping a candidate whose
    coding exons overlap one already kept, so that each kept CDS stands for one predicted gene."""
    kept = []
    for _, k in sorted(cands, key=lambda v: -v[0]):
        if not any(exons_overlap(k, q) for q in kept):
            kept.append(k)
    return kept


def threshold_output(prob, z, window, threshold):
    """Final output rule: per input window, every CDS with calibrated probability >= threshold.
    prob, z: {cds: calibrated probability}, {cds: stage B margin}; window: {cds: input window id}.
    Returns ({window: {cds}}, {"<window>.g<i>": {cds}}); the second is the single-transcript output, one CDS per
    predicted gene by nonoverlap() above."""
    sel = sorted(k for k, p in prob.items() if p >= threshold)
    byw = {}
    for k in sel:
        byw.setdefault(window[k], set()).add(k)
    top1 = {f"{w}.g{i}": {k} for w, v in byw.items() for i, k in enumerate(nonoverlap([(z[q], q) for q in v]))}
    return byw, top1


def by_gene_bucket(pred, spans):
    """Evaluation grouping: {bucket: {cds}} of the predictions in pred ({group: {cds}} or a set of CDS), assigned to
    the reference gene they overlap most, as the predictions of the compared tools are."""
    ks = sorted(pred if isinstance(pred, (set, frozenset, list)) else set().union(*pred.values()) if pred else set())
    out = {}
    for k, b in zip(ks, assign_buckets(ks, spans)):
        out.setdefault(b, set()).add(k)
    return out


def threshold_sweep(prob, spans, truth_by_gene, thresholds):
    """Precision-recall curve over the threshold (rule p >= t)."""
    Ts = set().union(*truth_by_gene.values())
    pk = list(prob); lab = assign_buckets(pk, spans); rows = []
    for t in thresholds:
        byb = {}
        for k, b in zip(pk, lab):
            if prob[k] >= t:
                byb.setdefault(b, set()).add(k)
        sel = set().union(*byb.values()) if byb else set()
        tp = len(sel & Ts); stm = standard_metrics(byb, truth_by_gene)
        rows.append({"t": float(t), "n_pred": len(sel), "tp": tp, "sn": tp / len(Ts), "sp": tp / max(1, len(sel)),
                     "per_gene_mean": len(sel) / max(1, len(byb)), "gene_f1": stm["gene"]["f1"]})
    return rows


def tp_at_matched_n(curve, n):
    """TP at a matched number of output CDS, linearly interpolated over a threshold sweep (system comparison)."""
    pts = sorted((r["n_pred"], r["tp"]) for r in curve)
    xs = np.array([p[0] for p in pts], float); ys = np.array([p[1] for p in pts], float)
    return float(np.interp(n, xs, ys))


# ------------------------------------------------------------------ external gene finders
def with_stop(chrom, strand, cds):
    """Include the stop codon in a CDS key if the tool left it out (next three bases are a stop)."""
    cds = list(cds)
    if not cds:
        return tuple(cds)
    if genome.spliced(chrom, strand, cds)[-3:] in genome.STOPS:
        return tuple(cds)
    fa = genome.pyfaidx()[chrom]
    if strand == "+":
        a, b = cds[-1]
        if str(fa[b:b + 3]).upper() in genome.STOPS:
            cds[-1] = (a, b + 3)
    else:
        a, b = cds[0]
        if str(fa[a - 4:a - 1]).upper().translate(genome.COMP)[::-1] in genome.STOPS:
            cds[0] = (a - 3, b)
    return tuple(cds)


def parse_predictor(path, kind, chroms):
    """{transcript_id: cds} of an external gene finder. kind: gtf (Tiberius), gff3 (Helixer), genepred (UCSC)."""
    chroms = set(chroms); pieces = defaultdict(list); meta = {}
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            if kind == "genepred":
                f = line.rstrip("\n").split("\t")
                c, s = f[2], f[3]
                if c not in chroms:
                    continue
                cs, ce = int(f[6]), int(f[7])
                st = [int(x) for x in f[9].rstrip(",").split(",")]; en = [int(x) for x in f[10].rstrip(",").split(",")]
                tid = f[1]; meta[tid] = (c, s)
                for a, b in zip(st, en):
                    a, b = max(a, cs), min(b, ce)
                    if a < b:
                        pieces[tid].append((a + 1, b))
                continue
            f = line.split("\t", 9)
            if len(f) < 9 or f[0] not in chroms or f[2] not in ("CDS", "stop_codon"):
                continue
            tid = f[8].split('transcript_id "', 1)[1].split('"', 1)[0] if kind == "gtf" else \
                f[8].split("Parent=", 1)[1].split(";", 1)[0].strip()
            meta[tid] = (f[0], f[6]); pieces[tid].append((int(f[3]), int(f[4])))
    return {t: (meta[t][0], meta[t][1], with_stop(meta[t][0], meta[t][1], genome.merge(p))) for t, p in pieces.items()}


def write_cds_gtf(path, by_gene, source="isoproteus", prob=None):
    """Write CDS as GTF transcripts whose exons are the coding segments (gffcompare input / final output)."""
    with open(path, "w") as fh:
        for g, keys in sorted(by_gene.items(), key=lambda x: str(x[0])):
            for i, k in enumerate(sorted(keys)):
                c, s, ex = k
                tid = f"{g}.{i}"
                extra = f' prob "{prob[k]:.4f}";' if prob is not None and k in prob else ""
                fh.write(f'{c}\t{source}\ttranscript\t{ex[0][0]}\t{ex[-1][1]}\t.\t{s}\t.\tgene_id "{g}"; transcript_id "{tid}";{extra}\n')
                for a, b in ex:
                    fh.write(f'{c}\t{source}\texon\t{a}\t{b}\t.\t{s}\t.\tgene_id "{g}"; transcript_id "{tid}";\n')
