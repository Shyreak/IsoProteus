"""Train the learned ORF step (see isoproteus/orf.py).

  tables   Kozak PWM / codon tables from the training chromosomes        -> <out>/tables.pkl (weight 'orf_tables')
  data     candidate ORFs of the reference chains of every chromosome   -> <out>/data/orf_<chrom>.pkl
  train    XGBoost pairwise ranker, early stopping on chr19             -> <out>/orf_rank.json (weight 'orf_ranker')
Usage: python scripts/train_orf.py {tables,data,train,all} --config cfg.toml --out <dir> [--workers 32]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isoproteus import orf  # noqa: E402
from isoproteus.config import load_config  # noqa: E402

TRAIN = [f"chr{i}" for i in range(1, 21) if i != 19]
ALL = [f"chr{i}" for i in range(1, 23)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tables", "data", "train", "all"])
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--chroms", nargs="+", default=ALL); ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-chains", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    os.makedirs(a.out, exist_ok=True)
    tables = os.path.join(a.out, "tables.pkl"); data = os.path.join(a.out, "data")
    if a.cmd in ("tables", "all"):
        orf.build_tables(cfg.gencode_gtf, TRAIN, tables)
    if a.cmd in ("data", "all"):
        orf.build_training_data(cfg.gencode_gtf, a.chroms, tables, data, workers=a.workers, max_chains=a.max_chains)
    if a.cmd in ("train", "all"):
        orf.train(data, os.path.join(a.out, "orf_rank.json"), n_jobs=a.workers)


if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    main()
