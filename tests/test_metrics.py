"""Metric unit tests on toy keys."""
import numpy as np

from isoproteus.annotation import assign_buckets
from isoproteus.metrics import cds as M

SPANS = {"g1": ("chr1", "+", 100, 1000), "g2": ("chr1", "+", 2000, 3000), "g3": ("chr1", "-", 100, 1000)}
A = ("chr1", "+", ((100, 200), (300, 400)))
B = ("chr1", "+", ((100, 200), (350, 400)))
C = ("chr1", "+", ((2100, 2200), (2300, 2400)))
D = ("chr1", "-", ((150, 250), (500, 600)))
E = ("chr1", "+", ((5000, 5100), (5200, 5300)))          # overlaps no gene
F = ("chr1", "+", ((5250, 5400), (5500, 5600)))          # overlaps E's span -> same orphan cluster


def test_assign_buckets():
    lab = assign_buckets([A, B, C, D, E, F], SPANS)
    assert lab[:4] == ["g1", "g1", "g2", "g3"]
    assert lab[4].startswith("nogene:") and lab[4] == lab[5]


def test_standard_metrics():
    truth = {"g1": {A}, "g2": {C}}
    pred = {"g1": {A, B}, "g3": {D}}
    st = M.standard_metrics(pred, truth)
    assert st["transcript"]["n_ref"] == 2 and st["transcript"]["n_pred"] == 3
    assert abs(st["transcript"]["sn"] - 0.5) < 1e-12 and abs(st["transcript"]["pr"] - 1 / 3) < 1e-12
    assert st["gene"]["sn"] == 0.5 and st["gene"]["pr"] == 0.5
    # exons: truth {A1, A2, C1, C2}; pred {A1, A2, B2, D1, D2} -> 2 shared
    assert abs(st["exon"]["sn"] - 0.5) < 1e-12 and abs(st["exon"]["pr"] - 0.4) < 1e-12


def test_budget_cds():
    truth = {"g1": {A, B}, "g2": {C}}
    keys = [A, B, C, D]; score = np.array([0.1, 0.9, 0.5, 0.7])
    rows, top = M.budget_cds(keys, score, SPANS, truth, ks=(1, 2))
    assert top["g1"] == [B, A]
    assert rows[0]["tp"] == 2 and rows[0]["n_pred"] == 3           # k1: B, C, D
    assert rows[1]["tp"] == 3 and rows[1]["genes_ge2"] == 1


def test_threshold_output():
    prob = {A: 0.5, B: 0.5, C: 0.1, D: 0.9}
    z = {A: 1.0, B: 2.0, C: -1.0, D: 3.0}
    win = {A: "w1", B: "w1", C: "w1", D: "w2"}                     # A and B share a coding exon
    byw, top1 = M.threshold_output(prob, z, win, 0.5)
    assert byw == {"w1": {A, B}, "w2": {D}}
    assert top1 == {"w1.g0": {B}, "w2.g0": {D}}                    # B has the larger margin; A overlaps it
    assert M.by_gene_bucket(byw, SPANS) == {"g1": {A, B}, "g3": {D}}
    assert M.exons_overlap(A, B) and not M.exons_overlap(A, C)
    # two candidates of one window that do not overlap are two predicted genes
    _, top2 = M.threshold_output({**prob, E: 0.6}, {**z, E: 1.5}, {**win, E: "w1"}, 0.5)
    assert sorted(top2) == ["w1.g0", "w1.g1", "w2.g0"] and top2["w1.g1"] == {E}
    curve = M.threshold_sweep(prob, SPANS, {"g1": {A}}, [0.0, 0.5, 0.95])
    assert [r["n_pred"] for r in curve] == [4, 3, 0]
    assert M.tp_at_matched_n(curve, 3.5) == 1.0
