"""Step 0: gene windows (annotated gene clusters with a seed transcript, +-1 kb, per strand).
Usage: python scripts/make_windows.py --config cfg.toml [--chroms ...] [--rule protein_coding|mane|canonical]
Output: <work_dir>/windows_<chrom>.pkl
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isoproteus import annotation  # noqa: E402
from isoproteus.cli import log, parser, setup  # noqa: E402


def main():
    ap = parser(__doc__)
    ap.add_argument("--rule", choices=["mane", "canonical", "protein_coding"], help="seed rule (default: [run] window_rule)")
    a = ap.parse_args()
    cfg, wd, chroms = setup(a)
    W = annotation.gene_windows(cfg.gencode_gtf, chroms, a.rule or cfg.window_rule)
    for c in chroms:
        wd.save(W.get(c, []), "windows", c)
        log(c, len(W.get(c, [])), "windows", f"{sum(w['R'] for w in W.get(c, [])) / 1e6:.1f} Mb")


if __name__ == "__main__":
    main()
