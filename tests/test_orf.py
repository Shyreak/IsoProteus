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


def test_orf_fast_rows_match_candidates(tmp_path):
    """orf_fast.chain_rows gives the feature rows and ORFs of orf.candidates (random toy tables)."""
    from isoproteus import orf_fast
    rng = np.random.default_rng(1)
    seq = "".join(rng.choice(list("ACGT"), 6000))
    fa = tmp_path / "toy.fa"; fa.write_text(">chrT\n" + seq + "\n")
    codons = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT"]
    tables = {"pwm": [{b: float(rng.normal()) for b in "ACGT"} for _ in range(11)],
              "codon": {k: float(rng.normal()) for k in codons}}
    old = os.environ.get("ISOPROTEUS_GENOME_FASTA")
    genome.configure(str(fa))
    try:
        for strand in ("+", "-"):
            key = ("chrT", strand, ((2600, 2799), (3000, 3299)))
            ref = orf.candidates(key, tables)
            ex = orf.stub_exons(key)
            got = orf_fast.chain_rows(key, genome.spliced("chrT", strand, ex), tables, orf_fast._codon_table(tables["codon"]))
            assert ref and got is not None and len(got[1]) == len(ref)
            assert np.allclose(got[0], np.array([r for r, _ in ref], np.float32), rtol=1e-5, atol=1e-5)
            assert [orf.to_genomic(got[2], strand, i, j) for i, j in got[1]] == [k[2] for _, k in ref]
    finally:
        if old:
            genome.configure(old)
