"""isoproteus: sequence-only multi-isoform CDS prediction.

Pipeline (per annotated gene window and strand):
  1. sequence encoders (frozen SpliceAI-10k Stage 1 for candidate counts / site inputs, a 64 kb-context encoder for
     candidate selection and site / junction representations, and its usage fine-tuned copy for the ranker)
  2. two set decoders over the candidate splice sites: an intron-chain decoder (followed by a learned ORF step) and a
     CDS grammar decoder that emits complete CDS directly
  3. a two-stage ranker over the union of their CDS (stage A: neural ranker; stage B: protein language model features
     with gradient-boosted trees, isotonic calibration and a per-gene probability threshold)
See README.md for the order of the steps.
"""
__version__ = "0.2.0"
