"""Structural constants shared by the encoders and the intron-chain decoder.
They are used by the candidate cache (reachability), the pair features of both long-context encoders and the masks of
the intron-chain set decoder. The CDS grammar decoder has its own limits (isoproteus.cds_decoder.grammar: MAX_INTRON
1,000,000).
"""
MIN_INTRON = 30
MAX_INTRON = 500_000
MIN_EXON = 1

TRAIN_CHROMS = [f"chr{i}" for i in range(1, 21) if i != 19]     # human training chromosomes
VAL_CHROM = "chr19"                                             # validation / early stopping / calibration
TEST_CHROMS = ["chr21", "chr22"]                                # held-out test
FOLDS = [[f"chr{i}" for i in range(1 + f, 21, 5)] for f in range(5)]   # ranker chromosome folds
