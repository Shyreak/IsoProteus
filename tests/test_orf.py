"""Learned ORF step: coordinate mapping and candidates on a toy chain."""
import os

import numpy as np

from isoproteus import genome, orf


def test_to_genomic_roundtrip():
    ex = [(100, 109), (200, 219), (300, 309)]
    # transcript bases 5 .. 24 (exclusive end 25) on '+': genomic 105..109, 200..214
    assert orf.to_genomic(ex, "+", 5, 25) == ((105, 109), (200, 214))
    # on '-' the transcript starts at the genomic end: bases 0..14 = 309..300, 219..215
    assert orf.to_genomic(ex, "-", 0, 15) == ((215, 219), (300, 309))


def test_candidates_toy(tmp_path):
    rng = np.random.default_rng(0)
    bg = "".join(rng.choice(list("ACGT"), 5000))
    seq = bg[:2500] + "ATG" + "GCC" * 30 + "GTAAGT" + "C" * 200 + "CAG" + "GCC" * 30 + "TGA" + bg[2500:]
    fa = tmp_path / "toy.fa"; fa.write_text(">chrT\n" + seq + "\n")
    old = os.environ.get("ISOPROTEUS_GENOME_FASTA")
    genome.configure(str(fa))
    try:
        d = 2500 + 3 + 90 + 1                 # first intron base (1-based) after exon 1
        a = d + 6 + 200 + 3 - 1               # last intron base
        rows = orf.candidates(("chrT", "+", ((d, a),)))
    finally:
        if old:
            genome.configure(old)
    assert rows and all(len(r) == len(orf.COLS) for r, _ in rows)
    assert len(rows) <= orf.MAX_CAND and rows[0][0][2] == 0          # longest first (len_rank 0)
    keys = [k for _, k in rows]
    assert ("chrT", "+", ((2501, d - 1), (a + 1, a + 93))) in keys   # the planted ATG .. TGA ORF
