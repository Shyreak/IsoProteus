"""Frozen Stage 1: SpliceAI-10k architecture trained on all-isoform GENCODE splice sites (openspliceai).

Role in the final system (not re-trained there):
  - per locus, the NUMBER of left / right candidate sites = # positions with calibrated probability > THETA0
    (cap MAX_SITES per type); the positions themselves are then the top-n of the base long-context encoder;
  - per candidate site, the calibrated score and the 32-d penultimate trunk vector, inputs of both set decoders.
Weights: config key "stage1_spliceai10k" (trained with openspliceai, random seed 42).
"""
import numpy as np
import torch

from isoproteus import genome

FLANK, CL, SL = 5000, 10000, 5000           # SpliceAI-10k context: CL / 2 flank, 5 kb output chunks
THETA0, MAX_SITES = 0.02, 300               # candidate count rule: probability threshold, cap per type
TRUNK_DIM = 32                              # penultimate channels (input of the final 3-class conv)
# Deterministic calibration: channel + integer offset per (strand, slot);
# slot 'd' = intron start (genomic low end), 'a' = intron end (genomic high end).
CALIB = {("+", "d"): ("don", -1), ("+", "a"): ("acc", +1),
         ("-", "d"): ("acc", -1), ("-", "a"): ("don", +1)}
_COMP = str.maketrans("ACGTN", "TGCAN")
_LUT = np.zeros(256, np.int64)
for _i, _b in enumerate(b"ACGT"):
    _LUT[_b] = _i + 1
_IN_MAP = np.asarray([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)


def build_model():
    from openspliceai.train_base.openspliceai import SpliceAI
    W = np.asarray([11, 11, 11, 11, 11, 11, 11, 11, 21, 21, 21, 21, 41, 41, 41, 41])
    AR = np.asarray([1, 1, 1, 1, 4, 4, 4, 4, 10, 10, 10, 10, 25, 25, 25, 25])
    return SpliceAI(32, W, AR, apply_softmax=True)


def load(ckpt, device):
    m = build_model()
    sd = torch.load(ckpt, map_location=device)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()})
    return m.to(device).eval()


def encode(seq):
    """(4, L) one-hot: A C G T -> channels 0-3, anything else all zero (vectorised)."""
    return _IN_MAP[_LUT[np.frombuffer(seq.upper().encode(), np.uint8)]].T


def locus_tracks_trunk(model, device, chrom, strand, c0, R):
    """Per-base donor / acceptor probabilities and the 32-d trunk, genomic-ascending over [c0, c0 + R)."""
    fa = genome.pysam_fasta(); clen = fa.get_reference_length(chrom)
    ds0 = (c0 - 1) - FLANK; de0 = (c0 - 1) + R + FLANK
    fs = max(0, ds0); fe = min(clen, de0)
    win = "N" * (fs - ds0) + fa.fetch(chrom, fs, fe).upper() + "N" * (de0 - fe)
    assert len(win) == R + CL, (len(win), R + CL)
    work = win.translate(_COMP)[::-1] if strand == "-" else win
    don = np.zeros(R, np.float32); acc = np.zeros(R, np.float32); trunk = np.zeros((R, TRUNK_DIM), np.float32)
    captured = []
    h = model.final_conv.register_forward_pre_hook(lambda mod, inp: captured.append(inp[0].detach()))
    try:
        with torch.no_grad():
            for a in range(0, R, SL):
                b = min(a + SL, R)
                x = torch.from_numpy(encode(work[a: b + CL])).float().unsqueeze(0).to(device)
                captured.clear()
                out = model(x)[0].float().cpu().numpy()            # (3, b - a) softmax: none / acceptor / donor
                acc[a:b] = out[1]; don[a:b] = out[2]
                trunk[a:b] = captured[-1][0].float().cpu().numpy().T
    finally:
        h.remove()
    if strand == "-":
        acc = acc[::-1].copy(); don = don[::-1].copy(); trunk = trunk[::-1].copy()
    return {"don": don.astype(np.float64), "acc": acc.astype(np.float64), "trunk": trunk}


def calibrated_dprob_aprob(strand, tracks):
    """Calibrated intron-start (dprob) / intron-end (aprob) probabilities in the window frame."""
    R = len(tracks["don"])
    dchan, doff = CALIB[(strand, "d")]; achan, aoff = CALIB[(strand, "a")]
    td, ta = tracks[dchan], tracks[achan]
    dprob = np.zeros(R); aprob = np.zeros(R)
    lo, hi = max(0, -doff), min(R, R - doff)
    dprob[lo:hi] = td[lo + doff:hi + doff]
    lo, hi = max(0, -aoff), min(R, R - aoff)
    aprob[lo:hi] = ta[lo + aoff:hi + aoff]
    return dprob, aprob


def sites_at(prob, theta=THETA0, max_sites=MAX_SITES):
    """Positions with prob > theta, capped to the top max_sites by prob (sorted)."""
    idx = np.where(prob > theta)[0]
    if max_sites and len(idx) > max_sites:
        idx = np.sort(idx[np.argsort(prob[idx])[::-1][:max_sites]])
    return np.sort(idx.astype(np.int64))
