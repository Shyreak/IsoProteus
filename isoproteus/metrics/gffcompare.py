"""gffcompare evaluation (the tool Tiberius 2.0 uses).

Every CDS is written as a transcript whose exons are its coding segments, so gffcompare compares CDS structures
(UTRs ignored). Run with -T (no .tmap / .refmap) and default matching. The binary comes from the argument, the
environment variable ISOPROTEUS_GFFCOMPARE, or PATH.
"""
import os
import re
import shutil
import subprocess

from isoproteus.metrics.cds import write_cds_gtf

LEVELS = ("Base", "Exon", "Intron", "Intron chain", "Transcript", "Locus")


def find_binary(path=None):
    b = path or os.environ.get("ISOPROTEUS_GFFCOMPARE") or shutil.which("gffcompare")
    if not b:
        raise FileNotFoundError("gffcompare not found (pass --gffcompare or set ISOPROTEUS_GFFCOMPARE)")
    return b


def parse_stats(txt):
    r = {}
    for lev in LEVELS:
        m = re.search(rf"^\s*{lev} level:\s+([\d.]+)\s+\|\s+([\d.]+)", txt, re.M)
        sn, pr = float(m.group(1)) / 100, float(m.group(2)) / 100
        r[lev.lower().replace(" ", "_")] = {"sn": sn, "pr": pr, "f1": 2 * sn * pr / max(1e-12, sn + pr)}
    m = re.search(r"Query mRNAs\s*:\s*(\d+)", txt)
    r["n_query"] = int(m.group(1)) if m else None
    return r


def run(ref_by_gene, pred_by_gene, out_dir, name, binary=None):
    """Write reference / prediction GTFs, run gffcompare, return the parsed level metrics."""
    os.makedirs(out_dir, exist_ok=True)
    ref = os.path.join(out_dir, f"ref_{name}.gtf"); pred = os.path.join(out_dir, f"pred_{name}.gtf")
    write_cds_gtf(ref, ref_by_gene, source="mt"); write_cds_gtf(pred, pred_by_gene, source="mt")
    out = os.path.join(out_dir, name)
    subprocess.run([find_binary(binary), "-T", "-r", ref, "-o", out, pred], check=True, capture_output=True)
    with open(out + ".stats") as fh:
        return parse_stats(fh.read())
