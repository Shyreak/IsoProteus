"""Train the stage-A ranker in five chromosome folds.

Needs rows_<c> with labels (scripts/rank.py rows --with-truth) for chr1-20 and the test chromosomes. The rows of the
training chromosomes must come from the training pools: chain decoder beam 16 / keep 128 on chr1-20,
beam 128 / keep 128 on the test chromosomes; CDS decoder beam 64 / keep 64 everywhere.
Writes <out>/rankA_f<f>.pt and out-of-fold scoreA_<c> (chr1-20) / fold-mean scoreA_<c> (test) into the work dir;
stage B must be trained on these out-of-fold scores (scripts/train_stage_b.py).
Usage: python scripts/train_ranker.py --config cfg.toml --out ckpt_dir [--test chr21 chr22] [--device cuda]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isoproteus.cli import device, parser, setup  # noqa: E402
from isoproteus.ranker import stage_a  # noqa: E402


def main():
    ap = parser(__doc__, chroms=False)
    ap.add_argument("--out", required=True, help="checkpoint directory")
    ap.add_argument("--test", nargs="+", default=stage_a.TEST)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-chains", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device")
    a = ap.parse_args()
    cfg, wd, _ = setup(a)
    stage_a.train_folds(wd, a.out, device(a.device), test=a.test, folds=a.folds, epochs=a.epochs, lr=a.lr,
                        max_chains=a.max_chains, seed=a.seed)


if __name__ == "__main__":
    main()
