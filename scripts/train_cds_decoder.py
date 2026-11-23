"""Train the CDS grammar decoder (see isoproteus/cds_decoder/train.py).

Needs loci_<chrom>.pkl and enc_base_<chrom>.pkl in the work directory for every training / validation chromosome
(scripts/build_features.py with truth chains). Token caches with targets (complete CDS of GENCODE protein-coding genes)
are built here if missing.
Usage: python scripts/train_cds_decoder.py --config cfg.toml --out <dir> [--train-chroms ...] [--val-chroms chr19]
       [--epochs 8] [--threads 16] [--limit n]
Output: <out>/cds_best.pt (the weight 'cds_decoder'), <out>/cds_ep<k>.pt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from isoproteus import annotation as AN  # noqa: E402
from isoproteus.cds_decoder import tokens as TK, train as TR  # noqa: E402
from isoproteus.config import load_config  # noqa: E402
from isoproteus.io import WorkDir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--train-chroms", nargs="+", default=[f"chr{i}" for i in range(1, 21) if i != 19])
    ap.add_argument("--val-chroms", nargs="+", default=["chr19"])
    ap.add_argument("--epochs", type=int, default=TR.EPOCHS); ap.add_argument("--lr", type=float, default=TR.LR)
    ap.add_argument("--eps", type=float, default=TR.EPS); ap.add_argument("--max-t", type=int, default=TR.MAX_T)
    ap.add_argument("--threads", type=int, default=16); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(a.config); wd = WorkDir(cfg.work_dir)
    torch.set_num_threads(a.threads)
    for c in a.train_chroms + a.val_chroms:
        if not wd.exists("cds_tokens", c):
            truth = {k for v in AN.load_cds_truth(cfg.gencode_gtf, (c,)).values() for k in v}
            TK.build_tokens(wd, c, truth)
            print(c, "token cache built", flush=True)
    train = [e for c in a.train_chroms for e in TK.load_inputs(wd, c)]
    val = [e for c in a.val_chroms for e in TK.load_inputs(wd, c)]
    if a.limit:
        train, val = train[:a.limit], val[:max(1, a.limit // 4)]
    TR.train(train, val, a.out, epochs=a.epochs, lr=a.lr, eps=a.eps, max_t=a.max_t)


if __name__ == "__main__":
    main()
