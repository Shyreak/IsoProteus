"""Step 2: candidate generation (CPU).

  chains      intron-chain set decoder, beam 128 / keep 128 (training pools of the ranker: --beam 16)  -> chains_<c>
  orf         learned ORF step on every decoded chain                                                   -> orf_<c>
  cds_tokens  CDS-decoder inputs (grammar-valid starts, donors, acceptors; --with-truth adds targets)    -> cds_tokens_<c>
  cds         CDS grammar decoder, beam 64 / keep 64                                                   -> cds_pool_<c>
  eu          event-usage inputs (no reads at inference) and per-intron scores                         -> eud_<c>, eupair_<c>
  all         the five steps in order
Usage: python scripts/decode.py <step> --config cfg.toml [--chroms ...] [--workers n] [--beam b] [--keep k]
       [--device cuda --gpu-procs 2]   chains and cds on the GPU (batched beam search, same search as on the CPU)
The orf step uses orf_fast (same candidates, features and output as orf.convert_chains, one FASTA read per locus).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isoproteus import annotation  # noqa: E402
from isoproteus.cli import device, log, parser, setup  # noqa: E402
from isoproteus.io import load_loci  # noqa: E402

STEPS = ("chains", "orf", "cds_tokens", "cds", "eu")


def step_chains(cfg, wd, c, a):
    from isoproteus.decoder.decode import decode_loci
    loci = load_loci(wd, c)
    gpu = bool(a.device) and a.device.startswith("cuda")
    res = decode_loci(loci, cfg.weight("chain_decoder"), beam=a.beam or 128, keep=a.keep or 128,
                      workers=a.gpu_procs if gpu else cfg.workers, threads=1 if gpu else 2, log=log,
                      device=a.device if gpu else "cpu")
    wd.save(res, "chains", c)
    log(c, f"{sum(len(v) for v in res.values()):,} chains")


def step_orf(cfg, wd, c, a):
    from isoproteus import orf, orf_fast
    orf.configure(cfg.weight("orf_ranker"), cfg.weight("orf_tables"))
    orf_fast.convert_chains(wd, c, workers=cfg.workers)


def step_cds_tokens(cfg, wd, c, a):
    from isoproteus.cds_decoder import tokens
    truth = None
    if a.with_truth:
        truth = sorted({k for v in annotation.load_cds_truth(cfg.gencode_gtf, (c,)).values() for k in v})
    tokens.build_tokens(wd, c, truth)


def step_cds(cfg, wd, c, a):
    from isoproteus.cds_decoder import decode
    gpu = bool(a.device) and a.device.startswith("cuda")
    decode.decode_chrom(wd, c, cfg.weight("cds_decoder"), beam=a.beam or 64, keep=a.keep or 64,
                        workers=a.gpu_procs if gpu else cfg.workers, threads=1 if gpu else 2,
                        device=a.device if gpu else "cpu")


def step_eu(cfg, wd, c, a):
    from isoproteus import event_usage
    event_usage.build_inputs(wd, c, junction_reads=None)
    event_usage.score_pairs(wd, c, cfg.weight("event_usage_head"), device(a.device))


def main():
    ap = parser(__doc__)
    ap.add_argument("step", choices=STEPS + ("all",))
    ap.add_argument("--beam", type=int); ap.add_argument("--keep", type=int)
    ap.add_argument("--with-truth", action="store_true"); ap.add_argument("--device")
    ap.add_argument("--gpu-procs", type=int, default=2, help="processes sharing the GPU for chains / cds (--device cuda)")
    ap.add_argument("--force", action="store_true", help="recompute existing outputs")
    a = ap.parse_args()
    cfg, wd, chroms = setup(a)
    out = {"chains": "chains", "orf": "orf", "cds_tokens": "cds_tokens", "cds": "cds_pool", "eu": "eupair"}
    for c in chroms:
        for s in (STEPS if a.step == "all" else (a.step,)):
            if wd.exists(out[s], c) and not a.force:
                log(c, s, "exists, skipped"); continue
            log(c, s)
            globals()[f"step_{s}"](cfg, wd, c, a)


if __name__ == "__main__":
    main()
