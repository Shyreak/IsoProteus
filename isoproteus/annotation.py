"""Annotation inputs: gene windows, gene spans / buckets, GENCODE intron chains and complete-CDS references.

The system is given the annotated gene region and strand (as SpliceAI2): a window is a cluster of overlapping genes
on one strand that contains a seed transcript, extended by FLANK bp on both sides. Seed:
  rule "mane"       a MANE_Select / MANE_Plus_Clinical transcript with >= 2 exons (GENCODE human)
  rule "canonical"  a protein-coding Ensembl_canonical transcript with >= 2 exons (species without MANE, e.g. mouse)
  rule "protein_coding"  any gene with gene_type protein_coding, without a transcript or exon-count condition
                    (default for prediction: every annotated protein-coding gene is given)
"""
import gzip
from collections import defaultdict

import numpy as np

from isoproteus import genome

FLANK = 1000                                     # window = gene cluster +- 1 kb
VALID_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}


def _open(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def _attr(a, key):
    return a.split(f'{key} "', 1)[1].split('"', 1)[0]


# ------------------------------------------------------------------ windows
def gene_windows(gtf, chroms, rule="mane"):
    """{chrom: [{chrom, strand, c0, R}]} sorted by (c0, strand); window = [c0, c0 + R)."""
    chroms = set(chroms)
    genes = {}; tx_gene = {}; nex = defaultdict(int); keep_tag = {}; gtype = {}
    with _open(gtf) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 9)
            if f[0] not in chroms:
                continue
            a = f[8]
            if f[2] == "gene":
                genes[_attr(a, "gene_id")] = (f[0], f[6], int(f[3]), int(f[4]))
                gtype[_attr(a, "gene_id")] = _attr(a, "gene_type")
            elif f[2] == "transcript":
                tid = _attr(a, "transcript_id")
                tx_gene[tid] = _attr(a, "gene_id")
                tags = {x.split('"')[1] for x in a.split(";") if x.strip().startswith("tag ")}
                tt = _attr(a, "transcript_type")
                keep_tag[tid] = (bool(tags & {"MANE_Select", "MANE_Plus_Clinical"}),
                                 "Ensembl_canonical" in tags and tt == "protein_coding")
            elif f[2] == "exon":
                nex[_attr(a, "transcript_id")] += 1
    seed = defaultdict(bool)
    if rule == "protein_coding":
        for g, t in gtype.items():
            seed[g] = t == "protein_coding"
    for tid, g in (tx_gene.items() if rule != "protein_coding" else ()):
        mane, canon = keep_tag[tid]
        if nex[tid] >= 2 and (mane if rule == "mane" else canon):
            seed[g] = True
    fa = genome.pysam_fasta()
    by = defaultdict(list)
    for gid, (c, s, a, b) in genes.items():
        by[(c, s)].append((a, b, gid))
    out = defaultdict(list)
    for (c, s), gl in by.items():
        gl.sort(); cur = []; end = -1; clusters = []
        for a, b, gid in gl:
            if cur and a <= end:
                cur.append((a, b, gid)); end = max(end, b)
            else:
                if cur:
                    clusters.append(cur)
                cur = [(a, b, gid)]; end = b
        if cur:
            clusters.append(cur)
        L = fa.get_reference_length(c)
        for cl in clusters:
            if not any(seed[g] for _, _, g in cl):
                continue
            st = min(x[0] for x in cl); en = max(x[1] for x in cl)
            c0 = max(1, st - FLANK); e1 = min(L, en + FLANK)
            out[c].append({"chrom": c, "strand": s, "c0": c0, "R": e1 - c0 + 1})
    for c in out:
        out[c].sort(key=lambda w: (w["c0"], w["strand"]))
    return dict(out)


# ------------------------------------------------------------------ genes / buckets
def load_gene_spans(gtf, chroms):
    """{gene_id: (chrom, strand, start, end)}."""
    chroms = set(chroms); out = {}
    with _open(gtf) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 9)
            if f[2] != "gene" or f[0] not in chroms:
                continue
            out[_attr(f[8], "gene_id")] = (f[0], f[6], int(f[3]), int(f[4]))
    return out


def assign_buckets(keys, spans):
    """Gene bucket per key (chrom, strand, ((s, e), ...)): the same-strand gene with the largest overlap of the key's
    span, or 'nogene:<n>' for overlap clusters of keys that overlap no gene."""
    by_cs = defaultdict(list)
    for g, (c, s, a, b) in spans.items():
        by_cs[(c, s)].append((a, b, g))
    arr = {cs: (np.array([x[0] for x in v]), np.array([x[1] for x in v]), [x[2] for x in v]) for cs, v in by_cs.items()}
    lab = [None] * len(keys); orphan = defaultdict(list)
    for i, (c, s, ints) in enumerate(keys):
        a, b = ints[0][0], ints[-1][1]
        if (c, s) in arr:
            ga, gb, gid = arr[(c, s)]
            ov = np.minimum(gb, b) - np.maximum(ga, a)
            j = int(np.argmax(ov))
            if ov[j] > 0:
                lab[i] = gid[j]
                continue
        orphan[(c, s)].append((a, b, i))
    n = 0
    for cs, v in orphan.items():
        v.sort(); end = -1
        for a, b, i in v:
            if a > end:
                n += 1
            end = max(end, b)
            lab[i] = f"nogene:{n}"
    return lab


# ------------------------------------------------------------------ intron chains (decoder training targets)
def transcripts(gtf, chroms):
    """{transcript_id: {chrom, strand, exons, gene_id}} from exon rows."""
    chroms = set(chroms) & VALID_CHROMS; tx = {}
    with _open(gtf) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "exon" or f[0] not in chroms:
                continue
            tid = gid = None
            for field in f[8].split(";"):
                field = field.strip()
                if field.startswith("transcript_id"):
                    tid = field.split('"')[1] if '"' in field else field.split()[-1]
                elif field.startswith("gene_id"):
                    gid = field.split('"')[1] if '"' in field else field.split()[-1]
            if not tid:
                continue
            t = tx.setdefault(tid, {"chrom": f[0], "strand": f[6], "exons": [], "gene_id": gid})
            t["exons"].append((int(f[3]), int(f[4])))
    for t in tx.values():
        t["exons"].sort()
    return tx


def intron_chain(exons):
    return tuple((exons[i][1] + 1, exons[i + 1][0] - 1) for i in range(len(exons) - 1))


def gencode_by_strand(tx):
    """Multi-exon transcripts grouped by (chrom, strand) with their intron chains."""
    by = {}
    for tid, t in tx.items():
        if len(t["exons"]) < 2:
            continue
        ic = intron_chain(t["exons"])
        by.setdefault((t["chrom"], t["strand"]), []).append(
            {"tid": tid, "gene": t["gene_id"], "introns": ic, "lo": ic[0][0], "hi": ic[-1][1]})
    return by


def all_chains(tx):
    """Set of (chrom, strand, intron chain) of every multi-exon transcript."""
    return {(t["chrom"], t["strand"], intron_chain(t["exons"])) for t in tx.values() if len(t["exons"]) >= 2}


def window_golds(win, by_strand):
    """Multi-exon chains fully inside the window, same strand."""
    c0, hi = win["c0"], win["c0"] + win["R"]
    return [t for t in by_strand.get((win["chrom"], win["strand"]), []) if t["lo"] >= c0 and t["hi"] < hi]


# ------------------------------------------------------------------ complete-CDS references
def refseq_chrom(seqid):
    """NCBI RefSeq accession -> UCSC chromosome name (human GRCh38 and mouse GRCm39); None otherwise."""
    if seqid.startswith("NC_012920") or seqid.startswith("NC_005089"):
        return "chrM"
    if not seqid.startswith("NC_0000"):
        return None
    n = int(seqid[3:9])
    if n <= 24:
        return {23: "chrX", 24: "chrY"}.get(n, f"chr{n}")
    if 67 <= n <= 85:
        return f"chr{n - 66}"
    return {86: "chrX", 87: "chrY"}.get(n)


def _gencode_complete(gtf, chroms):
    """Per transcript of a protein-coding gene with a complete CDS: (chrom, strand, gene, exons, cds key)."""
    chroms = set(chroms); gt, tr = {}, {}
    ex, cds, cod = defaultdict(list), defaultdict(list), defaultdict(set)
    with _open(gtf) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 9)
            if f[0] not in chroms:
                continue
            a = f[8]
            if f[2] == "gene":
                gt[_attr(a, "gene_id")] = _attr(a, "gene_type")
                continue
            if 'transcript_id "' not in a:
                continue
            tid = _attr(a, "transcript_id")
            if f[2] == "transcript":
                tags = {x.split('"')[1] for x in a.split(";") if x.strip().startswith("tag ")}
                tr[tid] = (f[0], f[6], _attr(a, "gene_id"), _attr(a, "transcript_type"), tags)
            elif f[2] == "exon":
                ex[tid].append((int(f[3]), int(f[4])))
            elif f[2] in ("CDS", "stop_codon"):
                cds[tid].append((int(f[3]), int(f[4])))
                if f[2] == "stop_codon":
                    cod[tid].add("stop")
            elif f[2] == "start_codon":
                cod[tid].add("start")
    out = []
    for tid, (c, s, g, tt, tags) in tr.items():
        if gt.get(g) != "protein_coding" or tt != "protein_coding" or cod[tid] != {"start", "stop"} \
                or tags & {"cds_start_NF", "cds_end_NF"}:
            continue
        out.append((c, s, g, sorted(ex[tid]), (c, s, genome.merge(cds[tid]))))
    return out


def load_refseq_cds(refseq_gtf, chroms):
    """{refseq_gene: {cds}}: curated NM_ transcripts of protein-coding genes with a complete CDS (no XM_)."""
    chroms = set(chroms); bt, tr = {}, {}
    cds, cod = defaultdict(list), defaultdict(set)
    with _open(refseq_gtf) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 9)
            c = refseq_chrom(f[0])
            if c not in chroms:
                continue
            a = f[8]; gid = _attr(a, "gene_id")
            if f[2] == "gene":
                bt[gid] = _attr(a, "gene_biotype") if 'gene_biotype "' in a else ""
                continue
            tid = _attr(a, "transcript_id") if 'transcript_id "' in a else ""
            if not tid.startswith("NM_"):
                continue
            key = (c, tid)
            if f[2] == "transcript":
                tr[key] = (f[6], gid)
            elif f[2] in ("CDS", "stop_codon"):
                cds[key].append((int(f[3]), int(f[4])))
                if f[2] == "stop_codon":
                    cod[key].add("stop")
            elif f[2] == "start_codon":
                cod[key].add("start")
            if 'partial "true"' in a:
                cod[key].add("partial")
    out = defaultdict(set)
    for key, (s, gid) in tr.items():
        if bt.get(gid) != "protein_coding" or cod[key] != {"start", "stop"} or not cds[key]:
            continue
        out[gid].add((key[0], s, genome.merge(cds[key])))
    return dict(out)


def load_cds_truth(gencode_gtf, chroms, scope="gencode", refseq_gtf=None):
    """{gene: {cds}} reference.
    scope "gencode": complete CDS of GENCODE protein-coding genes (training label).
    scope "gencode_refseq": plus RefSeq NM_ complete CDS; a RefSeq CDS joins the GENCODE gene it overlaps most (same
    strand) or a 'refseq:<gene>' entry (main evaluation reference)."""
    if scope == "gencode_refseq":
        T = {g: set(v) for g, v in load_cds_truth(gencode_gtf, chroms).items()}
        rs = load_refseq_cds(refseq_gtf, chroms); have = set().union(*T.values()) if T else set()
        items = [(g, k) for g, v in rs.items() for k in v if k not in have]
        lab = assign_buckets([k for _, k in items], load_gene_spans(gencode_gtf, chroms))
        for (g, k), b in zip(items, lab):
            T.setdefault(b if not b.startswith("nogene:") else f"refseq:{g}", set()).add(k)
        return T
    assert scope == "gencode", scope
    out = defaultdict(set)
    for c, s, g, _, k in _gencode_complete(gencode_gtf, chroms):
        out[g].add(k)
    return dict(out)


def cds_by_chain(gencode_gtf, chroms):
    """{intron chain key: {cds}} for complete-CDS transcripts with >= 2 exons (labels of the learned ORF step)."""
    out = defaultdict(set)
    for c, s, g, ex, k in _gencode_complete(gencode_gtf, chroms):
        if len(ex) < 2:
            continue
        out[(c, s, intron_chain(ex))].add(k)
    return out
