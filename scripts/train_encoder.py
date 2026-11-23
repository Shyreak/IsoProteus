"""Train the long-context encoder (GPU).

  prepare  per-chromosome label tables (GTEx Snaptron junctions from [paths] gtex_junctions, GENCODE intron ends,
           window loci from windows_<c>.pkl)                                    -> <work_dir>/encoder_data/data_<c>.pkl
  base     train from scratch (the base long-context encoder)                   -> <out>/<tag>_best.pt  (= encoder_base)
  usage    fine-tune for competing-junction usage; needs loci_<c>.pkl of the final candidate cache
           (scripts/build_features.py with the base encoder) and --init <base checkpoint> -> <out>/<tag>_best.pt
           (= encoder_usage)
Usage: python scripts/train_encoder.py prepare|base|usage --config cfg.toml --out ckpt_dir [--tag t] [--init ckpt]
"""
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isoproteus.cli import device, log, parser, setup  # noqa: E402
from isoproteus.constants import TRAIN_CHROMS, VAL_CHROM  # noqa: E402
from isoproteus.encoder import train_data as TD  # noqa: E402

ALL = [f"chr{i}" for i in range(1, 23)]


def _prep(args):
    c, wd_root, gtex, gtf, fasta = args
    from isoproteus import genome
    from isoproteus.io import WorkDir
    genome.configure(fasta)
    p = TD.data_path(wd_root, c)
    if not os.path.exists(p):
        TD.precompute(c, WorkDir(wd_root).load("windows", c), gtex, gtf, p)
    return c


def main():
    ap = parser(__doc__, chroms=False)
    ap.add_argument("phase", choices=["prepare", "base", "usage"])
    ap.add_argument("--out", default="checkpoints"); ap.add_argument("--tag")
    ap.add_argument("--init"); ap.add_argument("--epochs", type=int); ap.add_argument("--lr", type=float)
    ap.add_argument("--train-chroms", nargs="+", default=TRAIN_CHROMS); ap.add_argument("--val-chrom", default=VAL_CHROM)
    ap.add_argument("--loader-workers", type=int, default=12)
    a = ap.parse_args()
    cfg, wd, _ = setup(a)
    chroms = list(a.train_chroms) + [a.val_chrom]
    if a.phase == "prepare":
        os.makedirs(os.path.join(cfg.work_dir, "encoder_data"), exist_ok=True)
        with Pool(min(cfg.workers, len(chroms))) as pool:
            for c in pool.imap_unordered(_prep, [(c, cfg.work_dir, cfg.gtex_junctions, cfg.gencode_gtf, cfg.genome_fasta)
                                                 for c in chroms]):
                log(c, "prepared")
        return
    from isoproteus.encoder.train import train
    os.makedirs(a.out, exist_ok=True)
    paths = {c: TD.data_path(cfg.work_dir, c) for c in chroms}
    cand = None
    if a.phase == "usage":
        assert a.init, "--init <base encoder checkpoint> is required"
        cand = {c: TD.candidate_sites(wd.load("loci", c)) for c in chroms}
    train(a.phase, paths, a.out, a.tag or ("encoder_usage" if a.phase == "usage" else "encoder_base"), a.train_chroms, a.val_chrom,
          cand=cand, init=a.init, epochs=a.epochs, lr=a.lr, workers=a.loader_workers, device=device(), log=log)


if __name__ == "__main__":
    main()
