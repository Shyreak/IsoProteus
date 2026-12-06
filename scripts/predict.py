"""End-to-end inference: windows -> encoder features -> both decoders + ORF + event usage -> ranker -> threshold output.

Runs the step scripts in order (each skips outputs that already exist, so an interrupted run resumes):
  make_windows.py, build_features.py, decode.py all, rank.py rows / stage_a / stage_b / output
Usage: python scripts/predict.py --config cfg.toml [--chroms ...] [--workers n] [--device cuda] [--out prefix]
Output: <work_dir>/* intermediates, <prefix>.gtf (threshold output), <prefix>_top1.gtf (one CDS per predicted
gene) and <prefix>.tsv (all stage-B candidates)
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from isoproteus.cli import log, parser  # noqa: E402


def main():
    ap = parser(__doc__)
    ap.add_argument("--device", help="torch device; without it the encoders and ranker use cuda if available and the decoders run on the CPU")
    ap.add_argument("--out", help="output prefix (default: <work_dir>/prediction)")
    a = ap.parse_args()
    common = ["--config", a.config]
    for k in ("chroms", "workers", "work_dir"):
        v = getattr(a, k)
        if v:
            common += [f"--{k.replace('_', '-')}"] + ([str(x) for x in v] if isinstance(v, list) else [str(v)])
    dev = ["--device", a.device] if a.device else []
    steps = [["make_windows.py"], ["build_features.py"] + dev, ["decode.py", "all"] + dev,
             ["rank.py", "rows"], ["rank.py", "stage_a"] + dev, ["rank.py", "stage_b"] + dev,
             ["rank.py", "output"] + (["--out", a.out] if a.out else [])]
    for s in steps:
        cmd = [sys.executable, os.path.join(HERE, s[0])] + s[1:] + common
        log("run:", " ".join(s))
        subprocess.run(cmd, check=True)
    log("done")


if __name__ == "__main__":
    main()
