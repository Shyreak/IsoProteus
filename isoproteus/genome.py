"""Genome sequence access.

The FASTA path is set once with configure(path) (load_config does this). It is also exported as the environment
variable ISOPROTEUS_GENOME_FASTA so that worker processes (fork or spawn) open the same file.
Coordinates: 1-based inclusive genomic positions, as in GTF files and in every key of this package:
  intron (a, b) = first and last intron base; CDS key = (chrom, strand, ((start, end), ...)) of the coding exons in
  genomic order, stop codon included.
"""
import os

import numpy as np

_FA = {}
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
STOPS = {"TAA", "TAG", "TGA"}
CODON = {a + b + c: aa for (a, b, c), aa in zip(
    [(x, y, z) for x in "TCAG" for y in "TCAG" for z in "TCAG"],
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}


def configure(path):
    os.environ["ISOPROTEUS_GENOME_FASTA"] = path
    _FA.clear()


def fasta_path():
    p = os.environ.get("ISOPROTEUS_GENOME_FASTA")
    if not p:
        raise RuntimeError("genome FASTA not configured (isoproteus.genome.configure or ISOPROTEUS_GENOME_FASTA)")
    return p


def pyfaidx():
    """pyfaidx.Fasta of the configured genome (used for CDS / transcript sequences, as metrics.cds)."""
    key = ("faidx", fasta_path(), os.getpid())        # per process: handles are not shared across fork
    if key not in _FA:
        import pyfaidx as pf
        _FA[key] = pf.Fasta(key[1])
    return _FA[key]


def pysam_fasta():
    """pysam.FastaFile of the configured genome (used for encoder windows)."""
    key = ("pysam", fasta_path(), os.getpid())
    if key not in _FA:
        import pysam
        _FA[key] = pysam.FastaFile(key[1])
    return _FA[key]


def spliced(chrom, strand, exons):
    """Sense-strand sequence of the concatenated exons (1-based inclusive)."""
    fa = pyfaidx()[chrom]
    s = "".join(str(fa[a - 1:b]) for a, b in sorted(exons)).upper()
    return s.translate(COMP)[::-1] if strand == "-" else s


def translate(cds_key):
    """Protein of a CDS key (stop codon dropped; unknown codons -> X)."""
    s = spliced(*cds_key)
    return "".join(CODON.get(s[i:i + 3], "X") for i in range(0, len(s) - 2, 3)).rstrip("*")


def merge(pieces):
    """Merge touching / overlapping intervals (CDS + stop_codon GTF rows -> coding exons)."""
    out = []
    for a, b in sorted(pieces):
        if out and a <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return tuple(out)


def onehot_acgt(seq):
    """(4, L) float32 one-hot over A, C, G, T (N and other characters -> all zero)."""
    a = np.frombuffer(seq.encode(), np.uint8)
    x = np.zeros((4, len(seq)), np.float32)
    for k, ch in enumerate(b"ACGT"):
        x[k, a == ch] = 1.0
    return x
