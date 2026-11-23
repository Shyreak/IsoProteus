"""Candidate splice sites per gene window and the per-locus inputs of the decoders (the "locus cache").

Per window (strand, c0, R):
  1. SpliceAI-10k Stage 1: calibrated dprob / aprob and the 32-d trunk over the window; n_left / n_right =
     # positions with probability > 0.02 (cap 300 per type).
  2. Base long-context encoder: candidate positions = the top-n_left positions of the left GENCODE logit and the
     top-n_right of the right GENCODE logit (the same counts as the SpliceAI-10k threshold rule, but better positions).
  3. Locus example (build_locus_example with these positions): unified site list (left sites then right
     sites; local position, type 0 = left / 1 = right, calibrated score, trunk vector at the calibrated base) and,
     for training, the GENCODE chains fully inside the window whose every site is a candidate and that satisfy the
     length constraints, as site-index sequences.
  4. Encoder features of the candidate sites with the base encoder (decoder inputs) and the usage encoder (ranker /
     event-usage inputs), isoproteus.encoder.longctx.locus_features.
"""
import time

import numpy as np

from isoproteus import annotation
from isoproteus.constants import MAX_INTRON, MIN_EXON, MIN_INTRON
from isoproteus.encoder import longctx, spliceai10k as S10


def decodable(introns_local, dset, aset):
    """reachable (all sites are candidates) and within the intron / exon length limits."""
    if not all((d in dset) and (a in aset) for d, a in introns_local):
        return False
    prev_a = None
    for d, a in introns_local:
        il = a - d
        if il < MIN_INTRON or il > MAX_INTRON:
            return False
        if prev_a is not None and (d - prev_a - 1) < MIN_EXON:
            return False
        prev_a = a
    return True


def build_locus_example(win, dprob, aprob, trunk, dpos, apos, golds=(), g_chains=frozenset()):
    """Locus dict with the given candidate positions (local indices). golds: window_golds() entries (training)."""
    c0 = int(win["c0"]); R = len(dprob); strand = win["strand"]
    dpos = np.sort(np.asarray(dpos, np.int64)); apos = np.sort(np.asarray(apos, np.int64))
    d_index = {int(p): i for i, p in enumerate(dpos)}
    a_index = {int(p): len(dpos) + j for j, p in enumerate(apos)}
    feats = [(int(p), 0, float(dprob[p])) for p in dpos] + [(int(p), 1, float(aprob[p])) for p in apos]
    feats = np.array(feats, dtype=np.float32) if feats else np.zeros((0, 3), np.float32)
    N = len(feats)
    site_trunk = np.zeros((N, S10.TRUNK_DIM), np.float32)
    if trunk is not None and N:
        doff = S10.CALIB[(strand, "d")][1]; aoff = S10.CALIB[(strand, "a")][1]
        for i in range(N):
            p = int(feats[i, 0]); off = doff if int(feats[i, 1]) == 0 else aoff
            site_trunk[i] = trunk[min(max(p + off, 0), R - 1)]
    chains_idx, chains_introns = [], []; n_covered = n_reachable = 0
    dset, aset = set(int(p) for p in dpos), set(int(p) for p in apos)
    for g in golds:
        if (win["chrom"], strand, g["introns"]) not in g_chains:
            continue
        n_covered += 1
        il = [(d - c0, a - c0) for d, a in g["introns"]]
        if not decodable(il, dset, aset):
            continue
        seq = []
        for d, a in il:
            seq += [d_index[d], a_index[a]]
        if seq:
            n_reachable += 1
            chains_idx.append(np.array(seq, dtype=np.int64)); chains_introns.append(g["introns"])
    z = lambda dt: np.zeros(0, dt)
    return {"chrom": win["chrom"], "strand": strand, "c0": c0, "R": R,
            "n_donors": len(dpos), "n_acceptors": len(apos),
            "site_pos": feats[:, 0].astype(np.int64) if N else z(np.int64),
            "site_type": feats[:, 1].astype(np.int64) if N else z(np.int64),
            "site_score": feats[:, 2].astype(np.float32) if N else z(np.float32),
            "site_trunk": site_trunk, "chains_idx": chains_idx, "chains_introns": chains_introns,
            "n_covered": n_covered, "n_reachable": n_reachable}


def build_chrom(chrom, windows, models, device, golds_by_strand=None, g_chains=frozenset(), candidate_rule="encoder",
                limit=0, log=print):
    """Locus examples + base / usage encoder features for the windows of one chromosome.
    models: {"s10": SpliceAI-10k, "base": LongStage1, "usage": LongStage1 or None}.
    candidate_rule "encoder" = final system; "spliceai10k" = the SpliceAI-10k threshold positions (sites_at), the
    candidate rule the pretrained chain decoder was trained with."""
    win_seq = longctx.SeqWindows(chrom)
    exs, fb, fu = [], [], []
    t0 = time.time(); n = limit or len(windows)
    for i in range(n):
        w = windows[i]; R = int(w["R"])
        tracks = S10.locus_tracks_trunk(models["s10"], device, chrom, w["strand"], int(w["c0"]), R)
        dprob, aprob = S10.calibrated_dprob_aprob(w["strand"], tracks)
        dsel, asel = S10.sites_at(dprob), S10.sites_at(aprob)
        if candidate_rule == "encoder":
            lg = longctx.locus_logits(models["base"], win_seq, w["strand"], int(w["c0"]), R, device)
            dsel = np.argsort(-lg[2])[:len(dsel)]; asel = np.argsort(-lg[3])[:len(asel)]
        golds = annotation.window_golds(w, golds_by_strand) if golds_by_strand else ()
        ex = build_locus_example(w, dprob, aprob, tracks["trunk"], dsel, asel, golds, g_chains)
        exs.append(ex)
        fb.append(longctx.locus_features(models["base"], win_seq, ex, device))
        if models.get("usage") is not None:
            fu.append(longctx.locus_features(models["usage"], win_seq, ex, device))
        if i % 200 == 0:
            log(f"{chrom} {i}/{n} sites {len(ex['site_pos'])} reachable {sum(e['n_reachable'] for e in exs)} "
                f"[{time.time() - t0:.0f}s]")
    return exs, fb, fu
