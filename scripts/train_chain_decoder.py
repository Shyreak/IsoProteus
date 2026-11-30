"""Train the intron-chain set decoder (GPU recommended).

  pretrain  pretrained chain decoder from scratch on a cache built with --candidate-rule spliceai10k --with-truth
            (20 epochs, eps 0 -> 0.4, last epoch kept)                         -> <out>/<tag>.pt   (= chain_decoder_init)
  finetune  + encoder inputs, from --init, on the final cache (build_features.py --with-truth; 5 epochs,
            lr 1e-4, eps 0.4, input dropout 0.3, best chr19 loss)              -> <out>/<tag>_best.pt (= chain_decoder)
The two phases need different caches: pass them with --work-dir (pretrain cache) or set [paths] work_dir.
Usage: python scripts/train_chain_decoder.py pretrain|finetune --config cfg.toml --out ckpt_dir [--init ckpt]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isoproteus.cli import device, log, parser, setup  # noqa: E402
from isoproteus.constants import TRAIN_CHROMS, VAL_CHROM  # noqa: E402
from isoproteus.io import load_loci  # noqa: E402


def main():
    ap = parser(__doc__, chroms=False)
    ap.add_argument("phase", choices=["pretrain", "finetune"])
    ap.add_argument("--out", default="checkpoints"); ap.add_argument("--tag"); ap.add_argument("--init")
    ap.add_argument("--epochs", type=int); ap.add_argument("--lr", type=float)
    ap.add_argument("--ss-sample", action="store_true", help="pretrain: Gumbel-sampled scheduled-sampling feed")
    ap.add_argument("--seed", type=int, default=42, help="finetune: torch / numpy seed (default 42, the released decoder)")
    ap.add_argument("--train-chroms", nargs="+", default=TRAIN_CHROMS); ap.add_argument("--val-chrom", default=VAL_CHROM)
    a = ap.parse_args()
    cfg, wd, _ = setup(a)
    os.makedirs(a.out, exist_ok=True)
    from isoproteus.decoder import train as T
    if a.phase == "pretrain":
        # the pretraining cache has no encoder features: load the loci alone
        tr = [ex for c in a.train_chroms for ex in wd.load("loci", c) if len(ex["chains_idx"]) and len(ex["site_pos"])]
        va = [ex for ex in wd.load("loci", a.val_chrom) if len(ex["chains_idx"]) and len(ex["site_pos"])]
        T.pretrain(tr, va, os.path.join(a.out, f"{a.tag or 'chain_decoder_init'}.pt"), device(), epochs=a.epochs or 20,
                   lr=a.lr or 3e-4, ss_sample=a.ss_sample, log=log)
    else:
        assert a.init, "--init <pretrained decoder> is required (chain_decoder_init.pt)"
        tr = [ex for c in a.train_chroms for ex in load_loci(wd, c, require_chains=True)]
        va = load_loci(wd, a.val_chrom, require_chains=True)
        T.finetune(tr, va, a.init, os.path.join(a.out, a.tag or "chain_decoder"), device(), epochs=a.epochs or 5,
                   lr=a.lr or 1e-4, log=log, seed=a.seed)


if __name__ == "__main__":
    main()
