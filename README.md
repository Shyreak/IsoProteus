# IsoProteus

IsoProteus is a deep learning model that predicts the coding sequences (CDS) of multiple isoforms per gene directly
from the DNA sequence. Given the genome sequence of a protein-coding gene region and its strand, it returns a set of
complete CDS (coding exons with start and stop codon), each with a calibrated probability. The number of isoforms
predicted for a gene is decided by the probabilities instead of being fixed in advance.

IsoProteus reads only the genome sequence at prediction time. It needs no RNA-seq, long reads, CAGE, conservation
scores or the output of other gene predictors.

## How it works

```
gene region (DNA sequence + strand)
  |-- splice-site network: SpliceAI-10k model (frozen) + 64 kb long-context encoder
  |     candidate splice sites, per-site and per-junction scores
  v
  transcript level: isoform set decoder -> intron chains -> learned ORF step -> CDS
  CDS level:        CDS grammar decoder -> complete CDS under reading-frame constraints
  v  union of both candidate sets
  ranker stage A: transformer over the coding introns of each candidate (5 fold models)
  ranker stage B: per-window top 60 of stage A, ESM-2 protein features + XGBoost (3 seeds)
  isotonic calibration -> every CDS with probability >= t is output (t: label-free expected-F1 threshold)
```

- **Splice-site network.** A frozen SpliceAI-10k model sets the number of candidate sites per region. A long-context
  encoder (64 kb input) chooses the candidate positions and provides site and junction features to both decoders.
  A copy of this encoder fine-tuned on competing-junction usage provides the features of the ranker.
- **Transcript level.** An isoform set decoder with learned queries links candidate sites into intron chains (beam
  128). A learned ORF step (XGBoost over start and stop codon candidates) turns each chain into a CDS. This level sees
  splicing outside the coding region.
- **CDS level.** A CDS grammar decoder builds complete CDS from start codons, donors and acceptors, with masks that
  keep the reading frame open across exons (beam 64).
- **Ranker.** Stage A scores all candidates. Stage B reranks the 60 best candidates of each input window with
  features of their proteins from the protein language model ESM-2. Isotonic regression on held-out chromosome 19
  turns the scores into probabilities. Every CDS with probability >= t is output, where t maximizes the expected F1
  score computed from the probabilities themselves, so no annotation of the predicted genome is needed (on human,
  t = 0.265, the same step that labels select on chromosome 19). Candidates are grouped by the input window
  throughout, so prediction uses only the given region and its strand.
- **Gene regions.** Training, calibration and prediction use the same regions: GENCODE gene clusters (same strand)
  that contain a protein-coding gene, extended by 1 kb on both sides.

## Performance

Human chromosomes 21 and 22 (held out from training), reference = complete CDS of protein-coding genes in
GENCODE v49 and RefSeq NM_ (4,412 CDS in 663 genes), exact CDS match, gene regions = every GENCODE protein-coding gene:

| output | predicted CDS | correct CDS | CDS recall | CDS precision | gene F1 | exon F1 |
|---|---|---|---|---|---|---|
| all CDS above the threshold | 1,762 | 1,045 | 23.7% | 59.3% | 85.2% | 79.1% |
| one CDS per predicted gene | 596 | 504 | 11.4% | 84.6% | 80.1% | 77.0% |

The second row is the single-transcript output: within each window, candidates are taken in order of the stage B
margin and kept if none of their coding exons overlaps a candidate already kept, so each one stands for one predicted
gene. Predictions are assigned to reference genes for the metrics, as the predictions of compared tools are.

## Installation

Python 3.11 or newer.

```bash
git clone <this repository> IsoProteus && cd IsoProteus
conda create -n isoproteus python=3.12 && conda activate isoproteus
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU wheel
pip install -e ".[test]"
```

Dependencies: numpy, scipy, torch, xgboost, scikit-learn, pysam, pyfaidx, openspliceai (architecture of the frozen
SpliceAI-10k model) and transformers (ESM-2). Tested with torch 2.11, xgboost 3.2, scikit-learn 1.8, pysam 0.24,
pyfaidx 0.9, openspliceai 0.0.6 and transformers 5.12.

## Weights

The trained weights (human, GENCODE v49 labels, trained on protein-coding gene regions, 141 MB) are attached to the
GitHub release as `isoproteus_weights_v0.3.0.tar.gz`. Unpack them in the repository root:

```bash
tar xzf isoproteus_weights_v0.3.0.tar.gz      # creates weights/
(cd weights && sha256sum -c SHA256SUMS)
```

ESM-2 650M (`facebook/esm2_t33_650M_UR50D`) is downloaded from Hugging Face on first use, or can point to a local copy
through `esm_model` in the config.

## Configuration

Every script takes `--config <file.toml>`; `config/example.toml` is a template. The config sets:
- `[paths]`: genome FASTA (with a `.fai` index), annotation GTF, RefSeq GTF (evaluation only), GTEx Snaptron junction
  table (training only) and the working directory;
- `[run]`: window rule (`protein_coding`, the default and the rule used for training: every annotated protein-coding
  gene; `mane`: clusters with a MANE transcript of at least two exons; `canonical`: the same with Ensembl canonical
  transcripts), chromosomes and CPU workers;
- `[weights]`: one entry per weight file.

Relative paths are resolved against the config file. Environment variables override any entry:
`ISOPROTEUS_<PATH_KEY>` (e.g. `ISOPROTEUS_GENOME_FASTA`) and `ISOPROTEUS_WEIGHT_<KEY>`.

| input | used for | human release |
|---|---|---|
| genome FASTA + `.fai` | everything | GRCh38 primary assembly |
| annotation GTF | gene regions and strands; training labels | GENCODE v49 |
| RefSeq GTF | evaluation reference only (NM_ complete CDS) | RefSeq GRCh38.p14 |
| GTEx Snaptron junctions (bgzip + tabix) | encoder training labels only | GTEx junctions from Snaptron |

## Prediction

Each step writes per-chromosome files into `work_dir` and skips outputs that already exist.

```bash
C=config/my_run.toml
python scripts/make_windows.py   --config $C                 # gene regions (rule protein_coding | mane | canonical)
python scripts/build_features.py --config $C                 # encoders; GPU recommended
python scripts/decode.py all     --config $C --workers 16 --device cuda   # both decoders on the GPU, ORF step (CPU)
python scripts/rank.py rows      --config $C                 # candidate union and ranker features (CPU)
python scripts/rank.py stage_a   --config $C
python scripts/rank.py stage_b   --config $C                 # ESM-2; GPU recommended
python scripts/rank.py output    --config $C                 # GTF of the predicted CDS + TSV of all scored CDS
python scripts/predict.py        --config $C                 # or all of the above, chromosome by chromosome
```

`rank.py output --threshold` sets the output threshold: `expected_f1` (default) is the label-free expected-F1
threshold of the predicted chromosomes, `shipped` is the chromosome 19 threshold of the calibration file (0.26515),
and a number sets it directly. The TSV lists every candidate scored by stage B with its margin and probability at full
precision.

Runtime: with `--device cuda` the two decoders run a batched beam search on one GPU (loci decoded together in groups,
`--gpu-procs` processes, 2 by default) and give the same candidates as the CPU search up to floating-point ties. On
chromosomes 21 and 22 with one A100 and 32 CPU workers, decoding (chains, coding decoder and ORF step) took about 3
minutes and the whole pipeline from the genome sequence about 15 minutes. Without `--device` the decoders run on the
CPU (about 70 minutes per chromosome with 40 workers). `build_features` and stage B should run on a GPU.

**Other species.** Point `genome_fasta` and `gencode_gtf` at the species; the rule `protein_coding` needs only the
`gene_type` of the annotation. The human weights are applied unchanged. For evaluation against RefSeq, `refseq_chrom`
in `isoproteus/annotation.py` knows the chromosome accessions of human and mouse.

## Evaluation

```bash
python scripts/evaluate.py --config $C --chroms chr21 chr22 [--gffcompare /path/to/gffcompare] [--predictor other.gtf]
```

The script reports the threshold output at the chromosome 19 threshold of the calibration file or at `--threshold`
(number of CDS, correct CDS, recall, precision, and exon, transcript and gene level sensitivity, precision and F1), the
the single-transcript output of the same threshold, the precision-recall sweep over the threshold and,
optionally, gffcompare levels for IsoProteus and an external predictor on the same reference.

## Training

Human: chromosomes 1 to 20 except 19 for training, chromosome 19 for validation and calibration, 21 and 22 for testing.

| step | command | notes |
|---|---|---|
| 1 | `train_encoder.py prepare`, then `train_encoder.py base` | long-context encoder, 5 epochs, lr 1e-3, batch 4, GPU |
| 2 | `make_windows.py`, `build_features.py --with-truth --no-usage` | candidate sites from the base encoder |
| 3 | `train_encoder.py usage --init <base>` | usage fine-tune, 3 epochs, lr 3e-4, with the competition loss |
| 4 | `build_features.py --with-truth` | features with the usage encoder |
| 5 | `build_features.py --with-truth --candidate-rule spliceai10k --no-usage --work-dir <dir>`, then `train_chain_decoder.py pretrain` | decoder pretraining, 20 epochs |
| 6 | `train_chain_decoder.py finetune --init <pretrained>` | 5 epochs, lr 1e-4, input dropout 0.3, `--seed` (default 42) |
| 7 | `decode.py cds_tokens --with-truth`, `train_cds_decoder.py` | CDS grammar decoder, 8 epochs, lr 3e-4 |
| 8 | `train_orf.py tables / data / train` | learned ORF step, early stopping on chromosome 19 |
| 9 | `train_event_usage.py` | event-usage head, 8 epochs, lr 1e-3 |
| 10 | `decode.py chains --beam 16` on training chromosomes, `decode.py orf / cds / eu`, `rank.py rows --with-truth` | ranker training candidates |
| 11 | `train_ranker.py` | stage A, 5 chromosome folds, out-of-fold scores |
| 12 | `train_stage_b.py` | stage B, isotonic calibration and threshold on chromosome 19 |

The frozen SpliceAI-10k model was trained with OpenSpliceAI on splice sites of all GENCODE isoforms; its weights are
included in the release, and `chain_decoder_init.pt` is the pretrained decoder used as the starting point of step 6.

## Tests

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider tests -q
```

The tests need no data and no GPU.

## Citation

The manuscript describing IsoProteus is in preparation.

## License

MIT, see `LICENSE`.
