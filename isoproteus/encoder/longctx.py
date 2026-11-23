"""Long-context sequence encoder (reduced SpliceAI2 architecture) and its per-site
features for the decoders and the ranker.

Model: input (B, 4, LIN) one-hot sense-strand sequence, LIN = LOUT + 2 * FLANK = 65,536; dense to C
channels, NB = 20 MetaFormer blocks (average pool doubling every 4 blocks, depth-wise conv k 5 with dilation doubling
every 2 blocks, FFN ratio 4, BatchNorm, residual, linear upsampling of the change), per-block heads on the central
LOUT bases averaged: [donor usage, acceptor usage, GENCODE donor, GENCODE acceptor]; junction head: per-block
LayerNorm + q / k (DQ 64) with rotary embedding on the sense coordinate, block mean of q.k / sqrt(DQ).
Two weight sets are used: the base long-context encoder (C 256) and its usage fine-tuned copy.

Features per locus (locus_features), for the candidate sites of the locus:
  site  (N, 4) f32  block-mean logits [own-end usage, own-end GENCODE, other-end usage, other-end GENCODE]
                    (own end = genomic-left end for site_type 0, right end for site_type 1)
  emb   (N, C) f16  last-block hidden state at the site
  ipair (n, 4) f32  [i, j, J, far] for every left site i / right site j with MIN_INTRON <= pos_j - pos_i <= MAX_INTRON;
                    J = block mean of rope(q_donor) . rope(k_acceptor) / sqrt(dq) on the sense coordinate,
                    far = 1 if the sites are more than LOUT apart (junction head trained within one window)
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

from isoproteus import genome
from isoproteus.constants import MAX_INTRON, MIN_INTRON

LOUT, FLANK, KJ = 32768, 16384, 512          # output window, flank, junction positions per window
LIN = LOUT + 2 * FLANK
_COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def rope(x, pos):
    """x (B, K, D), pos (B, K) float coordinates -> rotary-embedded x."""
    D = x.shape[-1]; half = D // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / half)
    ang = pos[..., None].float() * freq
    c, s = torch.cos(ang), torch.sin(ang)
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


class Block(nn.Module):
    def __init__(self, C, dil, pool, n_out, dq):
        super().__init__()
        self.pool, self.dil = pool, dil
        self.bn1 = nn.BatchNorm1d(C); self.dw = nn.Conv1d(C, C, 5, padding=2 * dil, dilation=dil, groups=C)
        self.bn2 = nn.BatchNorm1d(C); self.ff = nn.Sequential(nn.Conv1d(C, 4 * C, 1), nn.ReLU(), nn.Conv1d(4 * C, C, 1))
        self.head = nn.Conv1d(C, n_out, 1)
        self.ln = nn.LayerNorm(C); self.q = nn.Linear(C, dq); self.k = nn.Linear(C, dq)

    def mix(self, x):
        """residual update of the block at base resolution (shared by forward and the feature extractors)."""
        h = F.avg_pool1d(x, self.pool) if self.pool > 1 else x
        h2 = h + self.dw(self.bn1(h))
        h2 = h2 + self.ff(self.bn2(h2))
        d = h2 - h
        if self.pool > 1:
            d = F.interpolate(d, size=x.shape[-1], mode="linear", align_corners=False)
        return x + d

    def forward(self, x, crop0, lout, jpos):
        x = self.mix(x)
        xc = x[:, :, crop0:crop0 + lout]
        site = self.head(xc)
        jl = None
        if jpos is not None:
            g = torch.gather(xc, 2, jpos[:, None, :].expand(-1, xc.shape[1], -1)).transpose(1, 2)
            g = self.ln(g.float())
            q, k = rope(self.q(g), jpos), rope(self.k(g), jpos)
            jl = q @ k.transpose(1, 2) / math.sqrt(q.shape[-1])
        return x, site, jl


class LongStage1(nn.Module):
    """Long-context encoder. The final system uses C = 256."""

    def __init__(self, C=256, NB=20, n_out=4, dq=64, lout=LOUT, flank=FLANK, use_ckpt=True):
        super().__init__()
        self.lout, self.flank, self.use_ckpt = lout, flank, use_ckpt
        self.inp = nn.Conv1d(4, C, 1)
        self.blocks = nn.ModuleList([Block(C, 2 ** (b // 2), 2 ** (b // 4), n_out, dq) for b in range(NB)])

    def forward(self, x, jpos=None):
        """x (B, 4, LIN) -> site logits (B, 4, LOUT), junction logits (B, K, K) or None."""
        x = self.inp(x)
        site = 0; jl = 0
        for blk in self.blocks:
            if self.use_ckpt and self.training:
                x, s, j = ckpt.checkpoint(blk, x, self.flank, self.lout, jpos, use_reentrant=False)
            else:
                x, s, j = blk(x, self.flank, self.lout, jpos)
            site = site + s.float()
            if j is not None:
                jl = jl + j
        n = len(self.blocks)
        return site / n, (jl / n if jpos is not None else None)


def load(ckpt_path, device, C=256):
    m = LongStage1(C=C).to(device)
    m.load_state_dict(torch.load(ckpt_path, map_location=device))
    return m.eval()


class SeqWindows:
    """Sense-strand input windows of one chromosome."""

    def __init__(self, chrom):
        self.chrom = chrom

    def seq_onehot(self, s, w0):
        """(4, LIN) one-hot of the input window whose output part starts at genomic w0, sense orientation."""
        fa = genome.pysam_fasta(); clen = fa.get_reference_length(self.chrom)
        g0 = w0 - 1 - FLANK
        lo, hi = max(0, g0), min(clen, g0 + LIN)
        seq = "N" * (lo - g0) + fa.fetch(self.chrom, lo, hi).upper() + "N" * (g0 + LIN - hi)
        if s == "-":
            seq = seq.translate(_COMP)[::-1]
        return genome.onehot_acgt(seq)

    @staticmethod
    def o_of(s, w0, g):
        """output-window index (sense orientation) of genomic positions g."""
        g = np.asarray(g)
        return (g - w0) if s == "+" else (w0 + LOUT - 1 - g)


@torch.no_grad()
def window_site_logits(model, x):
    """x (1, 4, LIN) -> block-mean site logits (4, LOUT), without the junction head."""
    h = model.inp(x); site = 0
    for blk in model.blocks:
        h = blk.mix(h)
        site = site + blk.head(h[:, :, model.flank:model.flank + model.lout]).float()
    return (site / len(model.blocks))[0]


@torch.no_grad()
def window_site_features(model, x, jpos):
    """x (1, 4, LIN), jpos (1, K) -> site logits (4, K), last hidden (K, C), unrotated q / k (NB, K, dq)."""
    h = model.inp(x); site = 0; Q, K = [], []
    idx = jpos[:, None, :].expand(-1, h.shape[1], -1)
    for blk in model.blocks:
        h = blk.mix(h)
        g = torch.gather(h[:, :, model.flank:model.flank + model.lout], 2, idx)
        site = site + blk.head(g).float()
        gl = blk.ln(g.transpose(1, 2).float()); Q.append(blk.q(gl)[0]); K.append(blk.k(gl)[0])
    return (site / len(model.blocks))[0], g[0].T.float(), torch.stack(Q), torch.stack(K)


def locus_logits(model, win, s, c0, R, device):
    """Per-base logits over [c0, c0 + R), genomic-ascending, channels [left usage, right usage, left GENCODE,
    right GENCODE] (left = donor on '+', acceptor on '-')."""
    out = np.zeros((4, R), np.float32)
    for w0 in range(c0, c0 + R, LOUT):
        x = torch.from_numpy(win.seq_onehot(s, w0))[None].to(device)
        site = window_site_logits(model, x).cpu().numpy()
        g = np.arange(w0, min(w0 + LOUT, c0 + R)); o = win.o_of(s, w0, g)
        don, acc, gd, ga = site[0, o], site[1, o], site[2, o], site[3, o]
        out[:, g - c0] = np.stack([don, acc, gd, ga]) if s == "+" else np.stack([acc, don, ga, gd])
    return out


def locus_features(model, win, ex, device):
    """Site / pair features of the candidate sites of one locus (see module docstring)."""
    s, c0, R = ex["strand"], int(ex["c0"]), int(ex["R"])
    pos = np.asarray(ex["site_pos"], np.int64); typ = np.asarray(ex["site_type"]); N = len(pos)
    Cdim = model.inp.out_channels; nb = len(model.blocks); dq = model.blocks[0].q.out_features
    site4 = np.zeros((N, 4), np.float32); emb = np.zeros((N, Cdim), np.float16)
    Q = torch.zeros(nb, N, dq, device=device); K = torch.zeros(nb, N, dq, device=device)
    empty = {"site": site4, "emb": emb, "ipair": np.zeros((0, 4), np.float32)}
    if N == 0:
        return empty
    g = pos + c0
    for w0 in range(c0, c0 + R, LOUT):
        sel = np.where((g >= w0) & (g < w0 + LOUT))[0]
        if not len(sel):
            continue
        x = torch.from_numpy(win.seq_onehot(s, w0))[None].to(device)
        jpos = torch.as_tensor(win.o_of(s, w0, g[sel]), device=device)[None]
        lg, hid, q, k = window_site_features(model, x, jpos)
        lg = lg.cpu().numpy()                                      # sense [don use, acc use, don gc, acc gc]
        gen = np.stack([lg[0], lg[1], lg[2], lg[3]]) if s == "+" else np.stack([lg[1], lg[0], lg[3], lg[2]])
        t = typ[sel]
        own_u = np.where(t == 0, gen[0], gen[1]); own_g = np.where(t == 0, gen[2], gen[3])
        oth_u = np.where(t == 0, gen[1], gen[0]); oth_g = np.where(t == 0, gen[3], gen[2])
        site4[sel] = np.stack([own_u, own_g, oth_u, oth_g], 1)
        emb[sel] = hid.cpu().numpy().astype(np.float16)
        si = torch.as_tensor(sel, device=device)
        Q[:, si] = q; K[:, si] = k
    left, right = np.where(typ == 0)[0], np.where(typ == 1)[0]
    if not len(left) or not len(right):
        return {**empty, "site": site4, "emb": emb}
    dist = pos[right][None, :] - pos[left][:, None]
    li, rj = np.where((dist >= MIN_INTRON) & (dist <= MAX_INTRON))
    if not len(li):
        return {**empty, "site": site4, "emb": emb}
    sense = torch.as_tensor((g - c0) if s == "+" else (c0 + R - 1 - g), dtype=torch.float32, device=device)
    I, Jx = left[li], right[rj]
    don, acc = (I, Jx) if s == "+" else (Jx, I)
    don_t, acc_t = torch.as_tensor(don, device=device), torch.as_tensor(acc, device=device)
    out = torch.zeros(len(don), device=device)
    for b in range(nb):                                            # rope is per position: rotate per site, then dot
        qr = rope(Q[b][None], sense[None])[0]; kr = rope(K[b][None], sense[None])[0]
        for a0 in range(0, len(don), 1 << 20):
            sl = slice(a0, a0 + (1 << 20))
            out[sl] += (qr[don_t[sl]] * kr[acc_t[sl]]).sum(-1)
    J = (out / nb / math.sqrt(dq)).cpu().numpy()
    far = (dist[li, rj] > LOUT).astype(np.float32)
    return {"site": site4, "emb": emb, "ipair": np.stack([I.astype(np.float32), Jx.astype(np.float32), J, far], 1)}
