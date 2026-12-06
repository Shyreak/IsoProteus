"""Step 3: ranking and final output.

  rows     ranker rows: union of both decoders' CDS + sequence-only features (--with-truth adds the GENCODE label)
                                                                                                    -> rows_<c>
  stage_a  stage-A neural ranker, mean of the five fold models                                      -> scoreA_<c>
  stage_b  stage B on the per-window stage-A top 60: ESM-2 protein features, embedding heads, boosters,
           isotonic calibration (GPU recommended for ESM-2)                                         -> scoreB_<c>
  output   threshold output (calibrated probability >= t) as a GTF of CDS, a GTF of the single-transcript output
           (one CDS per predicted gene), plus a TSV of every stage-B candidate (stage-A score, stage-A rank,
           stage-B margin, probability, selected)
  all      rows, stage_a, stage_b, output
           t (--threshold): expected_f1 (default) = the label-free plug-in expected-F1 threshold of the predicted
           chromosomes (needs no annotation; 0.26515 on human), shipped = the chr19 threshold, or a number
Usage: python scripts/rank.py <step> --config cfg.toml [--chroms ...] [--device cpu|cuda] [--out prefix]
       [--threshold expected_f1|shipped|<float>]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isoproteus import annotation  # noqa: E402
from isoproteus.cli import device, log, parser, setup  # noqa: E402
from isoproteus.io import load_pickle, windows_of  # noqa: E402

STEPS = ("rows", "stage_a", "stage_b", "output")


def step_rows(cfg, wd, c, a):
    from isoproteus.features import build_rows
    truth = None
    if a.with_truth:
        truth = set().union(*annotation.load_cds_truth(cfg.gencode_gtf, (c,)).values())
    d = build_rows(wd, c, load_pickle(cfg.weight("orf_tables")), truth)
    log(c, f"{len(d['keys']):,} CDS candidates, {int(d['X'][:, 0].sum()):,} from the CDS decoder, "
           f"{int(d['X'][:, 7].sum()):,} from the chain pool")


def step_stage_a(cfg, wd, c, a):
    from isoproteus.ranker import stage_a
    out = stage_a.predict_chrom(wd, c, cfg.weight("stage_a"), device(a.device))
    log(c, f"{len(out['score']):,} CDS scored (stage A)")


def step_stage_b(cfg, wd, c, a):
    from isoproteus.ranker import stage_b
    w = {k: cfg.weight(k) for k in ("stage_b_heads", "stage_b_boosters", "calibration")}
    stage_b.apply_chrom(wd, c, w, device(a.device), esm_model=cfg.weights.get("esm_model"))


def write_output(cfg, wd, chroms, prefix, rule="expected_f1"):
    """Threshold output of the given chromosomes -> <prefix>.gtf (selected CDS), <prefix>_top1.gtf (one CDS per
    predicted gene) and <prefix>.tsv (all candidates)."""
    from isoproteus.metrics.cds import expected_f1_threshold, threshold_output, write_cds_gtf
    from isoproteus.ranker.stage_b import TOPN, cand, load_calibration
    cal = load_calibration(cfg.weight("calibration"))
    win = windows_of(wd, chroms)
    prob, z, rows = {}, {}, []
    for c in chroms:
        A = wd.load("scoreA", c); B = wd.load("scoreB", c)
        sA = dict(zip(A["keys"], A["score"]))
        cd = cand(wd, c, int(cal.get("topn", TOPN)))
        rk = dict(zip(cd["keys"], cd["rank"]))
        for k, zz, p in zip(B["keys"], B["z"], B["prob"]):
            prob[k] = float(p); z[k] = float(zz)
            rows.append((k, float(sA[k]), int(rk[k]), float(zz), float(p)))
    if rule == "expected_f1":
        t, ef = expected_f1_threshold(prob.values())
        log(f"label-free threshold {t:.5f} (expected F1 {ef:.3f}; chr19 threshold {cal['threshold']:.5f})")
    else:
        t = cal["threshold"] if rule == "shipped" else float(rule)
    byw, top1 = threshold_output(prob, z, win, t)
    write_cds_gtf(prefix + ".gtf", byw, source="isoproteus", prob=prob)
    write_cds_gtf(prefix + "_top1.gtf", top1, source="isoproteus", prob=prob)
    with open(prefix + ".tsv", "w") as fh:
        fh.write("chrom\tstrand\tcds_exons\twindow\tstageA_score\tstageA_rank\tstageB_margin\tprobability\tselected\n")
        for k, s, r, zz, p in rows:
            ex = ",".join(f"{x}-{y}" for x, y in k[2])
            fh.write(f"{k[0]}\t{k[1]}\t{ex}\t{win[k]}\t{s:.6g}\t{r}\t{zz!r}\t{p!r}\t{int(p >= t)}\n")   # full precision: the threshold lies on an isotonic step
    n = sum(len(v) for v in byw.values())
    log(f"threshold {t:.5f}: {n:,} CDS in {len(byw):,} windows ({len(top1):,} predicted genes) -> {prefix}.gtf, "
        f"{prefix}_top1.gtf, {prefix}.tsv")


def main():
    ap = parser(__doc__)
    ap.add_argument("step", choices=STEPS + ("all",))
    ap.add_argument("--device", help="torch device for stage A / stage B (default: cuda if available)")
    ap.add_argument("--with-truth", action="store_true", help="rows: add the GENCODE complete-CDS label (training)")
    ap.add_argument("--out", help="output: file prefix (default <work_dir>/prediction)")
    ap.add_argument("--threshold", default="expected_f1", help="output: expected_f1 (default), shipped, or a number")
    a = ap.parse_args()
    cfg, wd, chroms = setup(a)
    steps = STEPS if a.step == "all" else (a.step,)
    fn = {"rows": step_rows, "stage_a": step_stage_a, "stage_b": step_stage_b}
    for s in steps:
        if s == "output":
            write_output(cfg, wd, chroms, a.out or cfg.path("prediction"), a.threshold)
            continue
        for c in chroms:
            log(f"== {s} {c}")
            fn[s](cfg, wd, c, a)


if __name__ == "__main__":
    main()
