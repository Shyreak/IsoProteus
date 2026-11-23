"""Event-usage head: forward / loss on random tensors, chain features."""
import numpy as np
import pytest
import torch

from isoproteus import event_usage as EU


def random_eud(n_loci=3, sites=6, seed=0):
    rng = np.random.default_rng(seed)
    emb, sfeat, apos, soff, li, ii, jj = [], [], [], [0], [], [], []
    for l in range(n_loci):
        n0 = soff[-1]
        emb.append(rng.standard_normal((sites, 256)).astype(np.float16)); sfeat.append(rng.standard_normal((sites, 6)).astype(np.float32))
        apos.append(np.arange(sites) * 100 + 1000 * l)
        for i in range(sites // 2):
            for j in range(sites // 2, sites):
                li.append(l); ii.append(n0 + i); jj.append(n0 + j)
        soff.append(n0 + sites)
    P = len(ii)
    return {"apos": np.concatenate(apos), "emb": np.vstack(emb), "sfeat": np.vstack(sfeat), "soff": np.array(soff),
            "li": np.array(li, np.int32), "i": np.array(ii), "j": np.array(jj), "J": rng.standard_normal(P).astype(np.float32),
            "far": np.zeros(P, np.float32), "loglen": np.full(P, 5.0, np.float32), "reads": rng.integers(0, 30, P).astype(np.float32)}


def test_forward_and_loss():
    d = random_eud(); d["_ch"] = EU.chunks(d)
    torch.manual_seed(0); m = EU.EU()
    loss = EU.run(m, [d], torch.device("cpu"))
    assert np.isfinite(loss)
    s, lpl, lpr = EU.pair_scores(m.eval(), d, torch.device("cpu"))
    assert s.shape == (len(d["i"]),)
    # log-shares over each left site's introns sum to 1
    for g in np.unique(d["i"]):
        assert abs(np.exp(lpl[d["i"] == g]).sum() - 1) < 1e-4


def test_chain_features_orientation():
    eup = {"idx": {(0, 10, 20): 0, (0, 30, 40): 1}, "lpl": np.array([-0.1, -3.0]), "lpr": np.array([-0.2, -0.5]),
           "s": np.array([1.0, 2.0])}
    plus = EU.chain_features(eup, 0, "+", [(10, 20), (30, 40)])
    minus = EU.chain_features(eup, 0, "-", [(10, 20), (30, 40)])
    assert len(plus) == len(EU.COLS)
    assert plus[5] == pytest.approx(-0.2) and plus[6] == pytest.approx(-3.0)     # 5' / 3' intron on '+'
    assert minus[5] == pytest.approx(-3.0) and minus[6] == pytest.approx(-0.2)   # reversed on '-'
    assert EU.chain_features(eup, 0, "+", [(10, 21)])[0] == -20.0                 # unknown intron
