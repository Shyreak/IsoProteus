"""Run configuration: input files, model weights and the working directory.

A config is a TOML file (see config/example.toml). Relative paths are resolved against the directory of the config
file. Every top-level path can be overridden by an environment variable ISOPROTEUS_<KEY> (e.g. ISOPROTEUS_GENOME_FASTA), and a
weight by ISOPROTEUS_WEIGHT_<KEY> (e.g. ISOPROTEUS_WEIGHT_CHAIN_DECODER). No path is hard-coded in the package.
"""
import os
import tomllib
from dataclasses import dataclass, field

PATH_KEYS = ("genome_fasta", "gencode_gtf", "refseq_gtf", "gtex_junctions", "work_dir")

# Weight files of the final system (see README "Weights"). Lists are fold / seed ensembles.
WEIGHT_KEYS = (
    "stage1_spliceai10k",   # frozen SpliceAI-10k all-isoform Stage 1 (candidate counts, site score / 32-d trunk)
    "encoder_base",         # base long-context encoder (64 kb context): candidate positions, decoder site / junction inputs
    "encoder_usage",        # usage fine-tuned encoder: ranker tokens, event-usage head inputs
    "event_usage_head",     # event-usage head trained with the usage fine-tuned encoder
    "chain_decoder",        # intron-chain set decoder
    "chain_decoder_init",   # pretrained chain decoder (training only: initialisation of the fine-tune)
    "cds_decoder",          # CDS grammar decoder
    "orf_ranker",           # learned ORF step, XGBoost ranker
    "orf_tables",           # learned ORF step, Kozak PWM / codon tables
    "stage_a",              # list: the five fold models of the stage A ranker
    "stage_b_heads",        # list: the five fold embedding heads of stage B
    "stage_b_boosters",     # list: the three stage B XGBoost seeds
    "calibration",          # isotonic map, threshold, best iterations and TOPN of stage B
    "esm_model",            # ESM-2 650M (local directory or the hub name facebook/esm2_t33_650M_UR50D)
)


@dataclass
class Config:
    genome_fasta: str = ""
    gencode_gtf: str = ""
    refseq_gtf: str = ""
    gtex_junctions: str = ""
    work_dir: str = "work"
    window_rule: str = "protein_coding"  # "protein_coding" (default), "mane" or "canonical" (see annotation.gene_windows)
    chroms: list = field(default_factory=list)
    workers: int = 8
    weights: dict = field(default_factory=dict)

    def weight(self, key):
        if key not in self.weights or not self.weights[key]:
            raise KeyError(f"weight '{key}' is not set in the config (or ISOPROTEUS_WEIGHT_{key.upper()})")
        return self.weights[key]

    def path(self, *parts):
        return os.path.join(self.work_dir, *parts)


def load_config(path=None, **overrides):
    """Read a TOML config, apply ISOPROTEUS_* environment overrides, then keyword overrides."""
    raw, base = {}, os.getcwd()
    if path:
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)
        base = os.path.dirname(os.path.abspath(path))
    paths = dict(raw.get("paths", {}))
    for k in PATH_KEYS:
        env = os.environ.get(f"ISOPROTEUS_{k.upper()}")
        if env:
            paths[k] = env
    weights = dict(raw.get("weights", {}))
    for k in WEIGHT_KEYS:
        env = os.environ.get(f"ISOPROTEUS_WEIGHT_{k.upper()}")
        if env:
            weights[k] = env.split(",") if k in ("stage_a", "stage_b_heads", "stage_b_boosters") else env

    def res(v):
        if isinstance(v, list):
            return [res(x) for x in v]
        if not v or os.path.isabs(v) or v.startswith("facebook/"):
            return v
        return os.path.normpath(os.path.join(base, v))
    run = raw.get("run", {})
    cfg = Config(**{k: res(paths.get(k, "")) for k in PATH_KEYS if k != "work_dir"},
                 work_dir=res(paths.get("work_dir", "work")),
                 window_rule=run.get("window_rule", "protein_coding"), chroms=list(run.get("chroms", [])),
                 workers=int(run.get("workers", 8)), weights={k: res(v) for k, v in weights.items()})
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    if cfg.genome_fasta:
        from isoproteus import genome
        genome.configure(cfg.genome_fasta)
    return cfg
