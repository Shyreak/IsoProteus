"""Shared helpers of the entry-point scripts."""
import argparse
import os
import time

from isoproteus.config import load_config
from isoproteus.io import WorkDir


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def parser(desc, chroms=True):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", required=True, help="TOML config (see config/example.toml)")
    if chroms:
        ap.add_argument("--chroms", nargs="+", help="chromosomes (default: [run] chroms of the config)")
    ap.add_argument("--workers", type=int, help="CPU worker processes (default: [run] workers)")
    ap.add_argument("--work-dir", help="override [paths] work_dir")
    return ap


def setup(a):
    cfg = load_config(a.config, work_dir=getattr(a, "work_dir", None))
    if getattr(a, "workers", None):
        cfg.workers = a.workers
    chroms = getattr(a, "chroms", None) or cfg.chroms
    os.makedirs(cfg.work_dir, exist_ok=True)
    return cfg, WorkDir(cfg.work_dir), chroms


def device(name=None):
    import torch
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
