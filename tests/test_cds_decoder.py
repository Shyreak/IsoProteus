"""CDS grammar decoder: grammar on a toy locus, model forward / loss / decode on CPU."""
import os

import numpy as np
import pytest
import torch

from isoproteus import genome

# toy '+' locus (0-based local index = 1-based genomic - c0, c0 = 1):
#   coding exon 1: ATG at 10 .. 27, intron 28 .. 67 (GT ... AG), coding exon 2: 68 .. 82 ending with TAA at 80
TOY = "C" * 10 + "ATG" + "GCC" * 5 + "GT" + "C" * 36 + "AG" + "GCC" * 4 + "TAA" + "C" * 40
TOY_CDS = ("chrT", "+", ((11, 28), (69, 83)))


@pytest.fixture()
def toy_genome(tmp_path):
    fa = tmp_path / "toy.fa"
    fa.write_text(">chrT\n" + TOY + "\n")
    old = os.environ.get("ISOPROTEUS_GENOME_FASTA")
    genome.configure(str(fa))
    yield
    if old:
        genome.configure(old)


def toy_locus():
    return {"chrom": "chrT", "strand": "+", "c0": 1, "R": len(TOY), "site_pos": np.array([28, 67]),
            "site_type": np.array([0, 1]), "site_score": np.array([0.9, 0.8], np.float32),
            "site_trunk": np.zeros((2, 32), np.float32)}


def test_grammar_toy(toy_genome):
    from isoproteus.cds_decoder import grammar as GR
    L = GR.Locus(toy_locus())
    assert L.seq == TOY and list(L.D) == [28] and list(L.A) == [67]
    assert 10 in set(L.S.tolist())
    assert L.check(TOY_CDS) == "ok"
    start, steps, stop = L.cds_to_steps(TOY_CDS)
    assert (start, steps, stop) == (10, [(28, 67)], 80)
    assert L.steps_to_cds(start, steps) == TOY_CDS


def toy_tokens():
    from isoproteus.cds_decoder import tokens as TK
    ex = toy_locus()
    e = TK.build_locus(ex, [TOY_CDS])
    rng = np.random.default_rng(0)
    s1 = {"emb": rng.standard_normal((2, 256)).astype(np.float16), "site": rng.standard_normal((2, 4)).astype(np.float32),
          "ipair": np.array([[0, 1, 2.0, 0.0]], np.float32)}
    TK.attach_inputs([e], [ex], [s1])
    return e


def test_tokens_and_model(toy_genome):
    from isoproteus.cds_decoder import model as CM
    e = toy_tokens()
    assert e["targets"] and e["tkeys"] == [TOY_CDS]
    torch.manual_seed(0)
    m = CM.CDSDecoder(K=4)
    nll, bce, M, steps = CM.locus_loss(m, e, torch.device("cpu"), eps=0.4)
    assert M == 1 and steps == 4 and torch.isfinite(nll) and torch.isfinite(bce)
    (nll + bce).backward()
    e.pop("_t", None)
    m.eval()
    out = CM.decode(m, e, torch.device("cpu"), beam=4, keep=4)
    assert TOY_CDS in out           # the only multi-exon CDS of the toy grammar


def test_grouped_decode_matches_model_decode(toy_genome):
    """Grouped batched CDS decoding (GPU path, run here on the CPU) gives the pools of model.decode."""
    from isoproteus.cds_decoder import model as CM
    from isoproteus.cds_decoder.beam_batched import decode_group
    torch.manual_seed(0)
    m = CM.CDSDecoder(K=4).eval()
    with torch.no_grad():
        ref = CM.decode(m, toy_tokens(), torch.device("cpu"), beam=4, keep=4)
        got = decode_group(m, [toy_tokens(), toy_tokens()], torch.device("cpu"), beam=4, keep=4)
    assert ref and TOY_CDS in ref
    for g in got:
        assert set(g) == set(ref)
        for k in ref:
            assert np.allclose(np.asarray(ref[k], float), np.asarray(g[k], float), rtol=1e-4, atol=1e-5)
