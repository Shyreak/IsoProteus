"""Unit tests of the core modules, encoders, candidate cache and intron-chain decoder (CPU, no external data)."""
import os

import numpy as np
import torch

from conftest import RELEASE


def test_imports():
    import isoproteus.annotation, isoproteus.candidates, isoproteus.cli, isoproteus.config, isoproteus.constants, isoproteus.genome, isoproteus.io  # noqa
    import isoproteus.decoder.decode, isoproteus.decoder.model, isoproteus.decoder.train  # noqa
    import isoproteus.encoder.longctx, isoproteus.encoder.spliceai10k, isoproteus.encoder.train, isoproteus.encoder.train_data  # noqa
    import isoproteus.metrics.cds, isoproteus.metrics.gffcompare  # noqa


def test_no_absolute_paths_in_code():
    for root, _, files in os.walk(RELEASE):
        if "/tests" in root or "/config" in root:
            continue
        for f in files:
            if f.endswith(".py"):
                txt = open(os.path.join(root, f)).read()
                assert "/data2" not in txt and "/home/" not in txt, f


def test_config_example(tmp_path):
    from isoproteus.config import load_config
    cfg = load_config(os.path.join(RELEASE, "config", "example.toml"))
    assert os.path.isabs(cfg.genome_fasta) and len(cfg.weights["stage_a"]) == 5
    assert cfg.weights["esm_model"].endswith("esm2_t33_650M_UR50D")
    os.environ["ISOPROTEUS_WEIGHT_CHAIN_DECODER"] = "/x/y.pt"
    try:
        assert load_config(os.path.join(RELEASE, "config", "example.toml")).weight("chain_decoder") == "/x/y.pt"
    finally:
        del os.environ["ISOPROTEUS_WEIGHT_CHAIN_DECODER"]


def test_spliceai10k_encode_and_calibration():
    from isoproteus.encoder import spliceai10k as S
    seq = "ACGTNacgtx"
    ref = np.zeros((4, len(seq)), np.float32)
    for i, ch in enumerate(seq.upper()):
        if ch in "ACGT":
            ref["ACGT".index(ch), i] = 1
    assert np.array_equal(S.encode(seq), ref)
    rng = np.random.default_rng(0)
    tr = {"don": rng.random(50), "acc": rng.random(50)}
    for strand in "+-":
        d, a = S.calibrated_dprob_aprob(strand, tr)
        dchan, doff = S.CALIB[(strand, "d")]; achan, aoff = S.CALIB[(strand, "a")]
        d0 = np.zeros(50); a0 = np.zeros(50)
        for l in range(50):                                # reference loop
            if 0 <= l + doff < 50:
                d0[l] = tr[dchan][l + doff]
            if 0 <= l + aoff < 50:
                a0[l] = tr[achan][l + aoff]
        assert np.array_equal(d, d0) and np.array_equal(a, a0)
    p = np.array([0.5, 0.01, 0.03, 0.9])
    assert S.sites_at(p).tolist() == [0, 2, 3] and S.sites_at(p, max_sites=2).tolist() == [0, 3]


def test_longctx_small_forward():
    from isoproteus.encoder.longctx import LongStage1
    m = LongStage1(C=8, NB=4, lout=64, flank=32).eval()
    x = torch.zeros(1, 4, 128); x[0, 0] = 1
    site, jl = m(x, torch.tensor([[1, 5, 9]]))
    assert site.shape == (1, 4, 64) and jl.shape == (1, 3, 3)


def toy_locus(rng, n_left=6, n_right=6, R=4000, with_s1=True):
    lp = np.sort(rng.choice(np.arange(100, R // 2), n_left, replace=False))
    rp = np.sort(rng.choice(np.arange(R // 2, R - 100), n_right, replace=False))
    pos = np.r_[lp, rp]; typ = np.r_[np.zeros(n_left, int), np.ones(n_right, int)]
    ex = {"chrom": "chrT", "strand": "+", "c0": 1, "R": R, "site_pos": pos.astype(np.int64), "site_type": typ.astype(np.int64),
          "site_score": rng.random(len(pos)).astype(np.float32), "site_trunk": rng.standard_normal((len(pos), 32)).astype(np.float32),
          "chains_idx": [np.array([0, n_left]), np.array([2, n_left + 2])]}
    if with_s1:
        ip = [(i, j, rng.standard_normal(), 0.0) for i in range(n_left) for j in range(n_left, n_left + n_right)]
        ex["s1"] = {"site": rng.standard_normal((len(pos), 4)).astype(np.float32),
                    "emb": rng.standard_normal((len(pos), 256)).astype(np.float16), "ipair": np.array(ip, np.float32)}
    return ex


def test_chain_decoder_train_and_decode():
    from isoproteus.decoder.decode import decode_locus
    from isoproteus.decoder.model import ChainDecoder, build_chain_batch, valid_mask
    from isoproteus.decoder.train import locus_loss
    torch.manual_seed(0); rng = np.random.default_rng(0); np.random.seed(0)
    ex = toy_locus(rng)
    m, ok = valid_mask(ex, [])
    assert ok is False and m.sum() == 6
    b = build_chain_batch(ex)
    assert b["M"] == 2 and b["targets"][0].tolist() == [0, 6, 12]
    dec = ChainDecoder(K=4)
    for eps in (0.0, 0.4):
        loss, nll, bce, M = locus_loss(dec, ex, torch.device("cpu"), cap_chains=4, eps=eps)
        loss.backward()
        assert M == 2 and torch.isfinite(loss)
    # zero-initialised encoder inputs: at initialisation the decoder with encoder features equals the pretrained chain decoder
    f2 = ChainDecoder(K=4, with_s1=False); f2.load_state_dict({k: v for k, v in dec.state_dict().items() if not k.startswith("s1_")})
    ex2 = toy_locus(np.random.default_rng(0)); ex3 = toy_locus(np.random.default_rng(0), with_s1=False)
    dec.s1_site.weight.data.zero_(); dec.s1_site.bias.data.zero_(); dec.s1_pair[2].weight.data.zero_(); dec.s1_pair[2].bias.data.zero_()
    dec.eval(); f2.eval()
    with torch.no_grad():
        assert torch.allclose(dec.embed_sites(ex2, torch.device("cpu")), f2.embed_sites(ex3, torch.device("cpu")), atol=1e-6)
    out = decode_locus(dec, ex2, beam=4, keep=4)
    assert out and all(len(v) == 4 for v in out.values())
    for ch in out:
        assert all(b_ - a_ >= 30 for a_, b_ in ch)


def test_chain_decoder_grouped_matches_per_query():
    """Grouped batched beam search (GPU path, run here on the CPU) gives the pools of decode_locus."""
    from isoproteus.decoder.beam_batched import decode_group
    from isoproteus.decoder.decode import decode_locus
    from isoproteus.decoder.model import ChainDecoder
    torch.manual_seed(0)
    dec = ChainDecoder(K=4).eval()
    loci = [toy_locus(np.random.default_rng(s), n_left=4 + s, n_right=5 + s) for s in range(3)]
    with torch.no_grad():
        ref = [decode_locus(dec, toy_locus(np.random.default_rng(s), n_left=4 + s, n_right=5 + s), beam=4, keep=4) for s in range(3)]
        got = decode_group(dec, loci, torch.device("cpu"), beam=4, keep=4)
    for r, g in zip(ref, got):
        assert r and set(r) == set(g)
        for ch in r:
            assert np.allclose(np.asarray(r[ch], float), np.asarray(g[ch], float), rtol=1e-4, atol=1e-5)
