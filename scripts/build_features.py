"""Step 1: candidate sites and encoder features per window (GPU recommended; CPU works but is slow: about 2 h for
647 windows).

Encoders: SpliceAI-10k Stage 1 (weights stage1_spliceai10k: candidate counts, site score / trunk), base long-context
encoder (encoder_base: candidate positions + decoder inputs), usage fine-tuned encoder (encoder_usage: ranker and
event-usage inputs). --with-truth attaches the GENCODE chains of each window as decoder training targets.
Usage: python scripts/build_features.py --config cfg.toml [--chroms ...] [--with-truth] [--candidate-rule encoder]
       [--device cuda] [--limit n]
Output: <work_dir>/loci_<c>.pkl, enc_base_<c>.pkl, enc_usage_<c>.pkl
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isoproteus import annotation, candidates  # noqa: E402
from isoproteus.cli import device, log, parser, setup  # noqa: E402
from isoproteus.encoder import longctx, spliceai10k  # noqa: E402


def main():
    ap = parser(__doc__)
    ap.add_argument("--with-truth", action="store_true", help="training: GENCODE chains as decoder targets")
    ap.add_argument("--candidate-rule", choices=["encoder", "spliceai10k"], default="encoder",
                    help="encoder = final system; spliceai10k = SpliceAI-10k threshold positions (decoder pretraining cache)")
    ap.add_argument("--no-usage", action="store_true", help="skip the usage-encoder features")
    ap.add_argument("--device"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg, wd, chroms = setup(a)
    dev = device(a.device)
    models = {"s10": spliceai10k.load(cfg.weight("stage1_spliceai10k"), dev),
              "base": longctx.load(cfg.weight("encoder_base"), dev),
              "usage": None if a.no_usage else longctx.load(cfg.weight("encoder_usage"), dev)}
    for c in chroms:
        if wd.exists("loci", c) and not a.limit:
            log(c, "exists, skipped"); continue
        W = wd.load("windows", c)
        gbs, gch = None, frozenset()
        if a.with_truth:
            tx = annotation.transcripts(cfg.gencode_gtf, (c,))
            gbs, gch = annotation.gencode_by_strand(tx), annotation.all_chains(tx)
        exs, fb, fu = candidates.build_chrom(c, W, models, dev, gbs, gch, a.candidate_rule, a.limit, log=log)
        if a.limit:
            log("limit run:", [(len(e["site_pos"]), e["n_donors"], e["n_acceptors"]) for e in exs]); continue
        wd.save(fb, "enc_base", c)
        if fu:
            wd.save(fu, "enc_usage", c)
        wd.save(exs, "loci", c)
        log(c, f"{len(exs)} loci, {sum(len(e['site_pos']) for e in exs):,} sites, reachable truth chains "
               f"{sum(e['n_reachable'] for e in exs):,}")


if __name__ == "__main__":
    main()
