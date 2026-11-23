"""Ranker tests: stage A model shapes and losses on CPU, and the toy feature functions."""
import numpy as np
import torch

from isoproteus import features as FE
from isoproteus.ranker import stage_a as SA


def test_student_forward_random():
    torch.manual_seed(0)
    m = SA.Student(len(FE.COLS), 1).eval()
    n, L = 5, 7
    tok = torch.randn(n, L, 262); seg = torch.randn(n, L); pair = torch.randn(n, L, 5)
    mask = torch.zeros(n, L, dtype=torch.bool); mask[0, 3:] = True
    gc, t, aux = m(tok, seg, pair, mask, torch.randn(n, len(FE.COLS)))
    assert gc.shape == (n,) and torch.isfinite(gc).all()
    b = {"y": torch.tensor([1., 0, 0, 1, 0]), "grp": torch.tensor([0, 0, 0, 1, 1]), "ng": 2}
    tot, L_ = SA.losses((gc, t, aux), b)
    assert torch.isfinite(tot) and set(L_) == {"gc", "gc_list"}


def test_feature_helpers_toy():
    # locus with left sites at 10, 50 and right sites at 100, 200 (types 0 / 1)
    ex = {"R": 1000, "site_pos": np.array([10, 50, 100, 200]), "site_type": np.array([0, 0, 1, 1]),
          "s1": {"site": np.array([[1., 2, 0, 0], [0.5, 1, 0, 0], [2., 3, 0, 0], [1.5, 0, 0, 0]], np.float32),
                 "ipair": np.array([[0, 2, 1.0, 0], [0, 3, 2.0, 1], [1, 2, -1.0, 0]], np.float32)}}
    pt = FE.pair_tables(ex)
    J, lJ, W, lW, far = pt[(0, 2)]
    assert J == 1.0 and abs(W - (1 + 1 + 2)) < 1e-9 and abs(lJ - (1 - np.log(np.exp(1) + np.exp(2)))) < 1e-9
    assert pt[(1, 2)][1] == 0.0                                         # single partner: log-softmax 0
    lm, rm = {10: 0, 50: 1}, {100: 2, 200: 3}
    cf = FE.chain_feats(ex, lm, rm, pt, ((10, 100),))
    assert len(cf) == len(FE.CH) and cf[0] == 1 and abs(cf[1] - np.log(90)) < 1e-12
    assert FE.chain_feats(ex, lm, rm, pt, ((10, 101),)) is None
    V = np.array([[1.0, np.nan], [3.0, 2.0], [2.0, 5.0], [7.0, 1.0]]); bk = np.array([0, 0, 0, 1])
    D, P = FE.rel_cols(V, bk)
    assert np.allclose(D[:3, 0], [-2, 0, -1]) and np.isnan(D[0, 1]) and np.allclose(P[:3, 0], [1 / 3, 1, 2 / 3])
    assert D[3, 0] == 0 and P[3, 1] == 1
    assert FE.coding_introns(((1, 10), (20, 30), (40, 50))) == ((11, 19), (31, 39))
