"""Step 3: ranking and final output.

  rows     ranker rows: union of both decoders' CDS + sequence-only features (--with-truth adds the GENCODE label)
                                                                                                    -> rows_<c>
  stage_a  stage-A neural ranker, mean of the five fold models                                      -> scoreA_<c>
  stage_b  stage B on the per-gene stage-A top 50: ESM-2 protein features, embedding heads, boosters,
           isotonic calibration (GPU recommended for ESM-2)                                         -> scoreB_<c>
  output   threshold output (calibrated probability >= the chr19 threshold) as a GTF of CDS, plus a TSV of every
           stage-B candidate (stage-A score, stage-A rank, stage-B margin, probability, selected)
  all      rows, stage_a, stage_b, output
Usage: python scripts/rank.py <step> --config cfg.toml [--chroms ...] [--device cpu|cuda] [--out prefix]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isoproteus import annotation  # noqa: E402
from isoproteus.cli import device, log, parser, setup  # noqa: E402
from isoproteus.io import load_pickle  # noqa: E402

STEPS = ("rows", "stage_a", "stage_b", "output")


def step_rows(cfg, wd, c, a):
    from isoproteus.features import build_rows
    truth = None
    if a.with_truth:
        truth = set().union(*annotation.load_cds_truth(cfg.gencode_gtf, (c,)).values())
    d = build_rows(wd, c, annotation.load_gene_spans(cfg.gencode_gtf, (c,)), load_pickle(cfg.weight("orf_tables")), truth)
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


def write_output(cfg, wd, chroms, prefix):
    """Threshold output of the given chromosomes -> <prefix>.gtf (selected CDS) and <prefix>.tsv (all candidates)."""
    from isoproteus.metrics.cds import threshold_output, write_cds_gtf
    from isoproteus.ranker.stage_b import cand, load_calibration
    cal = load_calibration(cfg.weight("calibration"))
    spans = annotation.load_gene_spans(cfg.gencode_gtf, chroms)
    prob, z, rows = {}, {}, []
    for c in chroms:
        A = wd.load("scoreA", c); B = wd.load("scoreB", c)
        sA = dict(zip(A["keys"], A["score"]))
        cd = cand(wd, c, int(cal.get("topn", 50)))
        rk = dict(zip(cd["keys"], cd["rank"]))
        for k, zz, p in zip(B["keys"], B["z"], B["prob"]):
            prob[k] = float(p); z[k] = float(zz)
            rows.append((k, float(sA[k]), int(rk[k]), float(zz), float(p)))
    byb, _ = threshold_output(prob, z, spans, cal["threshold"])
    write_cds_gtf(prefix + ".gtf", byb, source="isoproteus", prob=prob)
    lab = dict(zip([r[0] for r in rows], annotation.assign_buckets([r[0] for r in rows], spans)))
    with open(prefix + ".tsv", "w") as fh:
        fh.write("chrom\tstrand\tcds_exons\tgene_bucket\tstageA_score\tstageA_rank\tstageB_margin\tprobability\tselected\n")
        for k, s, r, zz, p in rows:
            ex = ",".join(f"{x}-{y}" for x, y in k[2])
            fh.write(f"{k[0]}\t{k[1]}\t{ex}\t{lab[k]}\t{s:.6g}\t{r}\t{zz:.6g}\t{p:.6g}\t{int(p >= cal['threshold'])}\n")
    n = sum(len(v) for v in byb.values())
    log(f"threshold {cal['threshold']:.5f}: {n:,} CDS in {len(byb):,} gene buckets -> {prefix}.gtf, {prefix}.tsv")


def main():
    ap = parser(__doc__)
    ap.add_argument("step", choices=STEPS + ("all",))
    ap.add_argument("--device", help="torch device for stage A / stage B (default: cuda if available)")
    ap.add_argument("--with-truth", action="store_true", help="rows: add the GENCODE complete-CDS label (training)")
    ap.add_argument("--out", help="output: file prefix (default <work_dir>/prediction)")
    a = ap.parse_args()
    cfg, wd, chroms = setup(a)
    steps = STEPS if a.step == "all" else (a.step,)
    fn = {"rows": step_rows, "stage_a": step_stage_a, "stage_b": step_stage_b}
    for s in steps:
        if s == "output":
            write_output(cfg, wd, chroms, a.out or cfg.path("prediction"))
            continue
        for c in chroms:
            log(f"== {s} {c}")
            fn[s](cfg, wd, c, a)


if __name__ == "__main__":
    main()
