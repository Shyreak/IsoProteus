"""Train the event-usage head (see isoproteus/event_usage.py).

Needs loci_<chrom>.pkl and enc_usage_<chrom>.pkl (usage fine-tuned encoder features) in the work directory and the GTEx
Snaptron junction table (paths.gtex_junctions; labels only). Training inputs with reads are written to
<out>/eud_<chrom>.pkl (kept apart from the inference inputs in the work directory, whose reads are 0).
Usage: python scripts/train_event_usage.py --config cfg.toml --out <dir> [--train-chroms ...] [--val-chrom chr19]
Output: <out>/eu_best.pt (the weight 'event_usage_head'), <out>/eu_train.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isoproteus import event_usage as EU  # noqa: E402
from isoproteus.config import load_config  # noqa: E402
from isoproteus.io import WorkDir  # noqa: E402


class _Redirect(WorkDir):
    """Reads loci / encoder features from the work directory, writes eud_<chrom> to the training directory."""
    def __init__(self, src, out):
        super().__init__(out); self.src = WorkDir(src)

    def load(self, kind, chrom):
        return super().load(kind, chrom) if kind == "eud" else self.src.load(kind, chrom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--train-chroms", nargs="+", default=[f"chr{i}" for i in range(1, 21) if i != 19])
    ap.add_argument("--val-chrom", default="chr19")
    ap.add_argument("--epochs", type=int, default=EU.EPOCHS); ap.add_argument("--lr", type=float, default=EU.LR)
    a = ap.parse_args()
    cfg = load_config(a.config)
    wd = _Redirect(cfg.work_dir, a.out)
    data = {}
    for c in a.train_chroms + [a.val_chrom]:
        if wd.exists("eud", c):
            data[c] = wd.load("eud", c)
        else:
            data[c] = EU.build_inputs(wd, c, EU.load_junction_reads(cfg.gtex_junctions, c))
        EU.log(c, f"{len(data[c]['i']):,} candidate introns, {int((data[c]['reads'] > 0).sum()):,} with reads")
    res = EU.train([data[c] for c in a.train_chroms], data[a.val_chrom], os.path.join(a.out, "eu_best.pt"),
                   epochs=a.epochs, lr=a.lr)
    with open(os.path.join(a.out, "eu_train.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
