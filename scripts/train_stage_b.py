"""Fit stage B (TOPN 60): ESM-2 outputs of the per-window stage-A top 60, embedding heads in five
chromosome folds, three XGBoost seeds (early stopping on chr19 half A), isotonic calibration and the max-F1 threshold
on chr19 half B.

Needs rows_<c> (with labels) and OUT-OF-FOLD scoreA_<c> (scripts/train_ranker.py) for chr1-22 in the work dir.
Writes <out>/head_f<f>.pt, stageB_seed<s>.json, calibration.pkl, and scoreB_<c> for chr19 and the test chromosomes.
ESM-2 650M runs on the given device (GPU recommended).
Usage: python scripts/train_stage_b.py --config cfg.toml --out ckpt_dir [--device cuda] [--topn 60]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isoproteus.cli import device, parser, setup  # noqa: E402
from isoproteus.ranker import stage_b  # noqa: E402


def main():
    ap = parser(__doc__, chroms=False)
    ap.add_argument("--out", required=True, help="checkpoint directory")
    ap.add_argument("--topn", type=int, default=stage_b.TOPN)
    ap.add_argument("--test", nargs="+", default=stage_b.TEST)
    ap.add_argument("--device")
    a = ap.parse_args()
    cfg, wd, _ = setup(a)
    cal = stage_b.fit(wd, a.out, device=str(device(a.device)), esm_model=cfg.weights.get("esm_model"), topn=a.topn,
                      test=a.test)
    print(f"threshold {cal['threshold']:.5f}, best iterations {cal['best_iterations']}")


if __name__ == "__main__":
    main()
