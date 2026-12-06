"""Evaluation against complete-CDS references (main: GENCODE U RefSeq NM_; second: GENCODE only).

Reports:
  - reference size and reference CDS in the candidate pool
  - CDS TP@k (k 1, 2, 5, 10, 20, 50) for stage A alone and the full system (stage-B candidates first by margin, the
    rest in stage-A order), standard exon / transcript / gene metrics at k1 and k10
  - threshold output (main metric): CDS with calibrated probability >= t (the chr19 threshold of the calibration
    file, or --threshold), standard metrics; same threshold with the single-transcript output (one CDS per predicted
    gene, taken per input window in order of the stage B margin with no coding-exon overlap). Both are assigned to
    reference genes for the metrics, as the predictions of the compared tools are.
  - threshold sweep (precision-recall curve) and TP at matched numbers of output CDS (--matched-n)
  - optional gffcompare (--gffcompare-dir) of the threshold output, its top 1, and a predictor GTF (--predictor, e.g.
    Tiberius; also restricted to the input windows when windows_<c>.pkl exist)
Usage: python scripts/evaluate.py --config cfg.toml --chroms chr21 chr22 [--scopes gencode_refseq gencode]
       [--out eval.json] [--gffcompare-dir dir] [--predictor tiberius.gtf.gz --predictor-kind gtf]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isoproteus import annotation  # noqa: E402
from isoproteus.cli import log, parser, setup  # noqa: E402
from isoproteus.io import windows_of  # noqa: E402
from isoproteus.metrics import cds as M  # noqa: E402
from isoproteus.ranker.stage_b import full_scores, load_calibration  # noqa: E402

KS = (1, 2, 5, 10, 20, 50)


def collect(wd, chroms):
    keysA, sA, sF, prob, z = [], [], [], {}, {}
    for c in chroms:
        A = wd.load("scoreA", c); B = wd.load("scoreB", c)
        prob.update(zip(B["keys"], map(float, B["prob"]))); z.update(zip(B["keys"], map(float, B["z"])))
        keysA += list(A["keys"]); sA += list(map(float, A["score"]))
        sF += list(full_scores(A["keys"], A["score"], B["keys"], B["z"]))
    return keysA, np.array(sA), np.array(sF), prob, z


def fmt(st):
    return " | ".join(f"{lev} Sn {st[lev]['sn']:.3f} Pr {st[lev]['pr']:.3f} F1 {st[lev]['f1']:.3f}"
                      for lev in ("exon", "transcript", "gene"))


def main():
    ap = parser(__doc__)
    ap.add_argument("--scopes", nargs="+", default=["gencode_refseq", "gencode"])
    ap.add_argument("--threshold", type=float, help="default: the calibration file's threshold")
    ap.add_argument("--matched-n", type=int, nargs="*", default=[1000, 1500, 2000, 2500, 3000])
    ap.add_argument("--out", help="JSON output (default <work_dir>/eval_<chroms>.json)")
    ap.add_argument("--gffcompare-dir"); ap.add_argument("--gffcompare", help="gffcompare binary")
    ap.add_argument("--predictor", help="external gene-finder predictions for the gffcompare comparison")
    ap.add_argument("--predictor-kind", default="gtf", choices=["gtf", "gff3", "genepred"])
    a = ap.parse_args()
    cfg, wd, chroms = setup(a)
    chroms = tuple(chroms)
    cal = load_calibration(cfg.weight("calibration"))
    t = a.threshold if a.threshold is not None else cal["threshold"]
    spans = annotation.load_gene_spans(cfg.gencode_gtf, chroms)
    keysA, sA, sF, prob, z = collect(wd, chroms)
    byw, top1w = M.threshold_output(prob, z, windows_of(wd, chroms), t)
    byb, top1 = M.by_gene_bucket(byw, spans), M.by_gene_bucket(top1w, spans)
    res = {"chroms": list(chroms), "threshold": t, "topn": cal.get("topn")}
    truths = {}
    for scope in a.scopes:
        T = annotation.load_cds_truth(cfg.gencode_gtf, chroms, scope, refseq_gtf=cfg.refseq_gtf); truths[scope] = T
        Ts = set().union(*T.values())
        r = res[scope] = {"n_ref": len(Ts), "pool": len(set(keysA)), "pool_ref": len(set(keysA) & Ts)}
        for name, ss in (("full", sF), ("stage_A", sA)):
            curve, top = M.budget_cds(keysA, ss, spans, T, KS)
            r[name] = {"budget": curve, "standard_k1": M.standard_metrics({b: set(v[:1]) for b, v in top.items()}, T),
                       "standard_k10": M.standard_metrics({b: set(v[:10]) for b, v in top.items()}, T)}
            log(f"[{scope}] {name:8s} ref {len(Ts):,}, in pool {r['pool_ref']:,} | "
                + "  ".join(f"k{x['k']} {x['tp']}" for x in curve) + f" | k1 gene F1 {r[name]['standard_k1']['gene']['f1']:.3f}")
        st, st1 = M.standard_metrics(byb, T), M.standard_metrics(top1, T)
        sel = set().union(*byb.values()) if byb else set()
        r["threshold"] = {"n_pred": len(sel), "tp": len(sel & Ts), "standard": st, "standard_top1": st1}
        log(f"[{scope}] threshold t={t:.5f}: n {len(sel):,}, TP {len(sel & Ts):,} | {fmt(st)}")
        log(f"[{scope}] threshold top1: {fmt(st1)}")
        grid = sorted(set(np.round(np.r_[np.linspace(0.02, 0.9, 45), t], 6)))
        curve_t = M.threshold_sweep(prob, spans, T, grid)
        r["sweep"] = curve_t
        r["tp_at_matched_n"] = {n: M.tp_at_matched_n(curve_t, n) for n in a.matched_n}
        log(f"[{scope}] TP at matched output size: " + ", ".join(f"{n}: {v:.0f}" for n, v in r["tp_at_matched_n"].items()))
    if a.gffcompare_dir:
        from isoproteus.metrics import gffcompare as G
        systems = {"threshold": byb, "threshold_top1": top1}
        if a.predictor:
            pk = list(M.parse_predictor(a.predictor, a.predictor_kind, chroms).values())
            allp = {}
            for b, k in zip(annotation.assign_buckets(pk, spans), pk):
                allp.setdefault(b, set()).add(k)
            systems["predictor_all"] = allp
            if all(wd.exists("windows", c) for c in chroms):
                win = [(w["chrom"], w["strand"], w["c0"], w["c0"] + w["R"] - 1) for c in chroms for w in wd.load("windows", c)]

                def inside(k):
                    c, s, ex = k; lo, hi = ex[0][0], ex[-1][1]
                    return any(c == wc and s == ws and lo <= we and hi >= wa for wc, ws, wa, we in win)
                sub = {b: {k for k in v if inside(k)} for b, v in allp.items()}
                systems["predictor_in_windows"] = {b: v for b, v in sub.items() if v}
        for scope, T in truths.items():
            for name, byg in systems.items():
                g = G.run(T, byg, a.gffcompare_dir, f"{scope}_{name}", a.gffcompare)
                res[scope].setdefault("gffcompare", {})[name] = g
                log(f"[{scope}] gffcompare {name:22s} " + " | ".join(
                    f"{lev} {g[lev]['sn']:.3f}/{g[lev]['pr']:.3f}/{g[lev]['f1']:.3f}" for lev in ("exon", "intron_chain", "transcript", "locus")))
    out = a.out or cfg.path(f"eval_{'_'.join(chroms)}.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    log("->", out)


if __name__ == "__main__":
    main()
