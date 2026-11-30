"""Batched beam search of the intron-chain decoder: all K queries of a locus in one tensor program (GPU or CPU).

Same search as model.beam_all run once per query (every finished chain is kept), vectorised:
  - per hypothesis row: GRU state, previous site, number of chosen sites, total log-prob, chosen sites (padded);
  - valid_mask is computed for all rows at once (even step: a left site >= MIN_EXON + 1 after the previous right site,
    STOP allowed after >= 2 sites; odd step: a right site closing an intron of MIN_INTRON..MAX_INTRON);
  - per row, the top `beam` entries of the masked log-softmax; STOP among them finishes the chain (as in beam_all);
  - per query, the `beam` best continuations over all its rows (beam_all: sort by total log-prob, keep `beam`).
The pair term of the pointer logits (pair MLP + bilinear + encoder-input intron term) depends only on (previous site,
candidate site), so it is computed once per locus as an N x N matrix and gathered per hypothesis; the site attention
term W_s E_j is computed once per locus as well. Only the query/state-dependent attention runs per hypothesis.
Differences to beam_all are floating-point only (different kernel order on GPU, ties at the beam boundary).
decode_locus_batched returns exactly what decode.decode_locus returns.
"""
import numpy as np
import torch

from isoproteus.constants import MAX_INTRON, MIN_EXON, MIN_INTRON
from isoproteus.decoder.model import to_chain

ROW_ELEMS = 3e8          # rows per logits chunk: rows * N * d_model <= ROW_ELEMS (attention tanh tensor)
_ATT = {}


def _att_plain(Es, C, v):
    return (torch.tanh(Es[None, :, :] + C[:, None, :]) * v).sum(-1)


def _att(dev):
    """Additive attention sum_k v_k tanh(Es[j, k] + C[r, k]); on the GPU fused by torch.compile (fp32, no (R, N, d)
    tensor in memory; about 4x faster)."""
    if dev.type != "cuda":
        return _att_plain
    if "f" not in _ATT:
        try:
            _ATT["f"] = torch.compile(_att_plain, dynamic=True)
        except Exception:                      # no compiler available: plain PyTorch
            _ATT["f"] = _att_plain
    return _ATT["f"]


def pair_matrix(dec, E, ex, dev):
    """(N, N) pair logits for every previous site (row) and candidate (column) = dec.pair_logit for prev = 0..N-1."""
    N = E.shape[0]; step = max(1, int(ROW_ELEMS // max(1, N * 64)))
    return torch.cat([dec.pair_logit(E, ex, torch.arange(i, min(N, i + step), device=dev), dev)
                      for i in range(0, N, step)], 0)


def _logits(dec, E, Es, PM, H, Q, prev):
    """dec.step_logits_pair (eval mode) with the per-locus pair matrix PM and site attention Es = attn_s(E)."""
    N, d = E.shape[0], E.shape[1]
    step = max(1, int(ROW_ELEMS // max(1, N * d)))
    out = []; att = _att(E.device); v = dec.attn_v.weight[0]
    for i in range(0, H.shape[0], step):
        comb = H[i:i + step] + dec.qproj(Q[i:i + step])
        a = att(Es, dec.attn_h(comb), v)
        pv = prev[i:i + step]
        a = a + torch.where((pv >= 0)[:, None], PM[pv.clamp(min=0)], torch.zeros_like(a))
        out.append(torch.cat([a, dec.stop(comb).squeeze(-1)[:, None]], dim=1))
    return torch.cat(out, 0)


@torch.no_grad()
def beam_batched(dec, E, ex, h0, beam=128, max_steps=80):
    """{query k: (chains (n_fin, max_len) int64 padded with -1, lengths (n_fin,), total lp (n_fin,), steps (n_fin,))}
    for every finished chain of every query, in the order they finished."""
    dev = E.device; N = E.shape[0]; K = h0.shape[0]
    pos, _, typ, _, _ = dec.locus_tensors(ex, dev)
    left = typ == 0; right = typ == 1
    qid = torch.arange(K, device=dev)                       # query of each row
    H = h0.clone(); prev = torch.full((K,), -1, dtype=torch.long, device=dev)
    nch = torch.zeros(K, dtype=torch.long, device=dev); slp = torch.zeros(K, dtype=torch.float32, device=dev)
    seq = torch.full((K, max_steps), -1, dtype=torch.long, device=dev)
    fin = [[] for _ in range(K)]
    assert not dec.training
    PM = pair_matrix(dec, E, ex, dev); Es = dec.attn_s(E)
    for _ in range(max_steps):
        R = H.shape[0]
        if R == 0:
            break
        logits = _logits(dec, E, Es, PM, H, dec.query[qid], prev)
        # valid_mask for all rows
        p = prev.clamp(min=0); pp = pos[p].unsqueeze(1)
        even = (nch % 2 == 0).unsqueeze(1)
        m_even = left.unsqueeze(0) & ((nch == 0).unsqueeze(1) | (pos.unsqueeze(0) >= pp + 1 + MIN_EXON))
        il = pos.unsqueeze(0) - pp
        m_odd = right.unsqueeze(0) & (il >= MIN_INTRON) & (il <= MAX_INTRON)
        site_ok = torch.where(even, m_even, m_odd)
        stop_ok = (nch % 2 == 0) & (nch >= 2)
        ok = torch.cat([site_ok, stop_ok.unsqueeze(1)], 1)
        lg = logits.masked_fill(~ok, float("-inf"))
        anyok = ok.any(1)
        lsm = torch.log_softmax(lg, 1)
        lsm = torch.where(anyok.unsqueeze(1), lsm, torch.full_like(lsm, float("-inf")))
        kk = min(beam, N + 1)
        tv, ti = torch.topk(lsm, kk, 1)                    # (R, kk), -inf beyond the valid entries
        fin_mask = (ti == N) & torch.isfinite(tv)
        if fin_mask.any():
            r_idx, c_idx = fin_mask.nonzero(as_tuple=True)
            tot = (slp[r_idx] + tv[r_idx, c_idx]).cpu().numpy(); st = (nch[r_idx] + 1).cpu().numpy()
            q_np = qid[r_idx].cpu().numpy(); s_np = seq[r_idx].cpu().numpy(); n_np = nch[r_idx].cpu().numpy()
            for j in range(len(q_np)):
                fin[q_np[j]].append((s_np[j, :n_np[j]], tot[j], st[j]))
        # continuations: per query, the best `beam` (row, site) pairs by total log-prob
        sc = slp.unsqueeze(1) + tv
        sc = torch.where((ti < N) & torch.isfinite(tv), sc, torch.full_like(sc, float("-inf")))
        # scatter rows into a (K, max rows per query * kk) table
        counts = torch.bincount(qid, minlength=K)
        maxr = int(counts.max().item())
        order = torch.argsort(qid, stable=True)
        start = torch.cumsum(counts, 0) - counts
        slot = torch.empty(R, dtype=torch.long, device=dev); slot[order] = torch.arange(R, device=dev) - start[qid[order]]
        table = torch.full((K, maxr * kk), float("-inf"), device=dev)
        flat_idx = (slot.unsqueeze(1) * kk + torch.arange(kk, device=dev).unsqueeze(0))
        table[qid.unsqueeze(1).expand(R, kk), flat_idx] = sc
        rowof = torch.full((K, maxr), -1, dtype=torch.long, device=dev); rowof[qid, slot] = torch.arange(R, device=dev)
        nb = min(beam, maxr * kk)
        bv, bi = torch.topk(table, nb, 1)                  # (K, nb)
        keep = torch.isfinite(bv)
        if not keep.any():
            break
        kq, kj = keep.nonzero(as_tuple=True)
        flat = bi[kq, kj]
        par = rowof[kq, flat // kk]; col = flat % kk
        site = ti[par, col]
        new_seq = seq[par].clone(); n_par = nch[par]
        new_seq[torch.arange(len(par), device=dev), n_par] = site
        H = dec.gru(torch.cat([E[site], dec.query[kq]], 1), H[par])
        prev, nch, slp, seq, qid = site, n_par + 1, bv[kq, kj], new_seq, kq
    out = {}
    for k in range(K):
        if fin[k]:
            L = max(len(s) for s, _, _ in fin[k])
            ch = np.full((len(fin[k]), L), -1, np.int64)
            for j, (s, _, _) in enumerate(fin[k]):
                ch[j, :len(s)] = s
            out[k] = (ch, np.array([len(s) for s, _, _ in fin[k]]), np.array([t for _, t, _ in fin[k]], np.float64),
                      np.array([st for _, _, st in fin[k]]))
    return out


def decode_locus_batched(dec, ex, device, beam=128, keep=128, stats_keep=512):
    """{local chain: (objp, lp_total, lp_mean, n_queries)}, as decode.decode_locus."""
    if len(ex["site_pos"]) == 0:
        return {}
    ex["_ev_keep"] = 1.0
    rec = {}
    with torch.no_grad():
        E = dec.embed_sites(ex, device)
        h0, obj_logit = dec.query_init(E)
        objp = torch.sigmoid(obj_logit).tolist()
        F = beam_batched(dec, E, ex, h0, beam)
    for k in range(dec.K):
        if k not in F:
            continue
        ch, ln, tot, st = F[k]
        order = np.argsort(-tot, kind="stable")[:max(keep, stats_keep)]
        for r, j in enumerate(order):
            c = tuple(int(x) for x in ch[j, :ln[j]])
            tlp = float(tot[j]); mlp = tlp / max(1, int(st[j]))
            o = rec.get(c)
            if o is None:
                rec[c] = [objp[k], tlp, mlp, 1, r]
            else:
                o[0] = max(o[0], objp[k]); o[3] += 1; o[4] = min(o[4], r)
                if tlp > o[1]:
                    o[1], o[2] = tlp, mlp
    return {to_chain(ex, c): tuple(v[:4]) for c, v in rec.items() if v[4] < keep}


# ---------------------------------------------------------------- several loci in one tensor program
def _att_gather_plain(Es_pad, loc, C, v):
    return (torch.tanh(Es_pad[loc] + C[:, None, :]) * v).sum(-1)


def _att_gather(dev):
    if dev.type != "cuda":
        return _att_gather_plain
    if "g" not in _ATT:
        try:
            _ATT["g"] = torch.compile(_att_gather_plain, dynamic=True)
        except Exception:
            _ATT["g"] = _att_gather_plain
    return _ATT["g"]


@torch.no_grad()
def beam_grouped(dec, exs, device, beam=128, max_steps=80):
    """beam_batched for several loci at once: rows are (locus, query) hypotheses, site tensors are padded to the
    largest locus of the group (padded sites are never valid). Returns, per locus, (objp list, {query: finished})
    with the finished arrays of beam_batched."""
    dev = device; K = dec.K; nL = len(exs); d = dec.d_model
    Es_l, E_l, PM_l, pos_l, typ_l, objp = [], [], [], [], [], []
    h0s = []
    for ex in exs:
        ex["_ev_keep"] = 1.0
        E = dec.embed_sites(ex, dev); h0, ol = dec.query_init(E)
        pos, _, typ, _, _ = dec.locus_tensors(ex, dev)
        E_l.append(E); Es_l.append(dec.attn_s(E)); PM_l.append(pair_matrix(dec, E, ex, dev))
        pos_l.append(pos); typ_l.append(typ); objp.append(torch.sigmoid(ol).tolist()); h0s.append(h0)
    Nmax = max(E.shape[0] for E in E_l)
    Es_pad = torch.zeros(nL, Nmax, d, device=dev); E_pad = torch.zeros(nL, Nmax, d, device=dev)
    PM_pad = torch.zeros(nL, Nmax, Nmax, device=dev)
    pos_pad = torch.zeros(nL, Nmax, device=dev); left = torch.zeros(nL, Nmax, dtype=torch.bool, device=dev)
    right = torch.zeros_like(left)
    for l in range(nL):
        n = E_l[l].shape[0]
        Es_pad[l, :n] = Es_l[l]; E_pad[l, :n] = E_l[l]; PM_pad[l, :n, :n] = PM_l[l]
        pos_pad[l, :n] = pos_l[l]; left[l, :n] = typ_l[l] == 0; right[l, :n] = typ_l[l] == 1
    G = nL * K
    gid = torch.arange(G, device=dev); loc = gid // K; qk = gid % K
    H = torch.cat(h0s, 0); prev = torch.full((G,), -1, dtype=torch.long, device=dev)
    nch = torch.zeros(G, dtype=torch.long, device=dev); slp = torch.zeros(G, device=dev)
    seq = torch.full((G, max_steps), -1, dtype=torch.long, device=dev)
    fin = []                                  # per step: (query id, n sites, total lp, sites) of finished chains (GPU)
    att = _att_gather(dev); v = dec.attn_v.weight[0]; N = Nmax
    for t_step in range(max_steps):
        R = H.shape[0]
        if R == 0:
            break
        step = max(1, int(ROW_ELEMS // max(1, N * d))); parts = []
        for i in range(0, R, step):
            sl = slice(i, i + step)
            comb = H[sl] + dec.qproj(dec.query[qk[sl]])
            a = att(Es_pad, loc[sl], dec.attn_h(comb), v)
            pv = prev[sl]
            a = a + torch.where((pv >= 0)[:, None], PM_pad[loc[sl], pv.clamp(min=0)], torch.zeros_like(a))
            parts.append(torch.cat([a, dec.stop(comb).squeeze(-1)[:, None]], 1))
        logits = torch.cat(parts, 0)
        posr = pos_pad[loc]; p = prev.clamp(min=0)
        pp = posr.gather(1, p[:, None])
        even = (nch % 2 == 0)[:, None]
        m_even = left[loc] & ((nch == 0)[:, None] | (posr >= pp + 1 + MIN_EXON))
        il = posr - pp
        m_odd = right[loc] & (il >= MIN_INTRON) & (il <= MAX_INTRON)
        site_ok = torch.where(even, m_even, m_odd)
        stop_ok = (nch % 2 == 0) & (nch >= 2)
        ok = torch.cat([site_ok, stop_ok[:, None]], 1)
        lsm = torch.log_softmax(logits.masked_fill(~ok, float("-inf")), 1)
        lsm = torch.where(ok.any(1)[:, None], lsm, torch.full_like(lsm, float("-inf")))
        kk = min(beam, N + 1)
        tv, ti = torch.topk(lsm, kk, 1)
        fin_mask = (ti == N) & torch.isfinite(tv)
        if fin_mask.any():
            r_idx, c_idx = fin_mask.nonzero(as_tuple=True)
            fin.append((gid[r_idx], nch[r_idx], slp[r_idx] + tv[r_idx, c_idx], seq[r_idx, :t_step + 1].to(torch.int16)))
        sc = torch.where((ti < N) & torch.isfinite(tv), slp[:, None] + tv, torch.full_like(tv, float("-inf")))
        counts = torch.bincount(gid, minlength=G); maxr = int(counts.max().item())
        order = torch.argsort(gid, stable=True); start = torch.cumsum(counts, 0) - counts
        slot = torch.empty(R, dtype=torch.long, device=dev); slot[order] = torch.arange(R, device=dev) - start[gid[order]]
        table = torch.full((G, maxr * kk), float("-inf"), device=dev)
        table[gid[:, None].expand(R, kk), slot[:, None] * kk + torch.arange(kk, device=dev)[None]] = sc
        rowof = torch.full((G, maxr), -1, dtype=torch.long, device=dev); rowof[gid, slot] = torch.arange(R, device=dev)
        bv, bi = torch.topk(table, min(beam, maxr * kk), 1)
        keepm = torch.isfinite(bv)
        if not keepm.any():
            break
        kg, kj = keepm.nonzero(as_tuple=True)
        flat = bi[kg, kj]; par = rowof[kg, flat // kk]; site = ti[par, flat % kk]
        new_seq = seq[par].clone(); n_par = nch[par]
        new_seq[torch.arange(len(par), device=dev), n_par] = site
        lk = kg // K
        H = dec.gru(torch.cat([E_pad[lk, site], dec.query[kg % K]], 1), H[par])
        prev, nch, slp, seq, gid, loc, qk = site, n_par + 1, bv[kg, kj], new_seq, kg, lk, kg % K
    return objp, fin


def pools_grouped(dec, exs, objp, fin, keep=128, stats_keep=512):
    """Pool dict per locus from the finished chains of beam_grouped (decode_locus_batched rule, on the device: per
    query the top max(keep, stats_keep) finished chains by total lp, ties by finish order; per chain max objectness,
    max total lp (first on ties: lowest query, then rank) and its mean lp per step, number of queries, best rank;
    pool = chains with best rank < keep)."""
    K = dec.K; nL = len(exs); out = [{} for _ in range(nL)]
    if not fin:
        return out
    dev = fin[0][0].device
    W = max(f[3].shape[1] for f in fin)
    g = torch.cat([f[0] for f in fin]); n = torch.cat([f[1] for f in fin]); tot = torch.cat([f[2] for f in fin])
    S = torch.cat([torch.nn.functional.pad(f[3], (0, W - f[3].shape[1]), value=-1) for f in fin])
    o = torch.argsort(-tot, stable=True); o = o[torch.argsort(g[o], stable=True)]      # query, lp desc, finish order
    g, n, tot, S = g[o], n[o], tot[o], S[o]
    M = len(g); cnt = torch.bincount(g, minlength=nL * K); start = torch.cumsum(cnt, 0) - cnt
    rank = torch.arange(M, device=dev) - start[g]
    sel = rank < max(keep, stats_keep)
    g, n, tot, S, rank = g[sel], n[sel], tot[sel], S[sel], rank[sel]
    loc = g // K; k = g % K
    U, inv = torch.unique(torch.cat([loc[:, None].to(torch.int16), S], 1), dim=0, return_inverse=True)
    nu = len(U)
    ob = torch.as_tensor(np.asarray(objp, np.float64), device=dev)[loc, k]
    maxobj = torch.full((nu,), -1.0, dtype=torch.float64, device=dev).scatter_reduce(0, inv, ob, "amax", include_self=False)
    nq = torch.bincount(inv, minlength=nu)
    minr = torch.full((nu,), 1 << 30, dtype=torch.long, device=dev).scatter_reduce(0, inv, rank, "amin", include_self=False)
    q = torch.argsort(rank, stable=True); q = q[torch.argsort(k[q], stable=True)]
    q = q[torch.argsort(-tot[q], stable=True)]; q = q[torch.argsort(inv[q], stable=True)]
    firsts = torch.ones(len(q), dtype=torch.bool, device=dev); firsts[1:] = inv[q][1:] != inv[q][:-1]
    fi = torch.empty(nu, dtype=torch.long, device=dev); fi[inv[q][firsts]] = q[firsts]
    keepu = minr < keep
    Uk = U[keepu].cpu().numpy(); fik = fi[keepu]
    bt = tot[fik].double().cpu().numpy(); nn = n[fik].cpu().numpy()
    mo = maxobj[keepu].cpu().numpy(); nqk = nq[keepu].cpu().numpy()
    bm = bt / np.maximum(1, nn + 1)
    for j in range(len(Uk)):
        l = int(Uk[j, 0]); c = tuple(int(x) for x in Uk[j, 1:1 + nn[j]])
        out[l][to_chain(exs[l], c)] = (float(mo[j]), float(bt[j]), float(bm[j]), int(nqk[j]))
    return out


def pool_from_finished(dec, ex, objp, F, keep=128, stats_keep=512):
    """decode_locus_batched's pool dict from the finished chains of every query."""
    rec = {}
    for k in range(dec.K):
        if k not in F:
            continue
        ch, ln, tot, st = F[k]
        order = np.argsort(-tot, kind="stable")[:max(keep, stats_keep)]
        for r, j in enumerate(order):
            c = tuple(int(x) for x in ch[j, :ln[j]])
            tlp = float(tot[j]); mlp = tlp / max(1, int(st[j]))
            o = rec.get(c)
            if o is None:
                rec[c] = [objp[k], tlp, mlp, 1, r]
            else:
                o[0] = max(o[0], objp[k]); o[3] += 1; o[4] = min(o[4], r)
                if tlp > o[1]:
                    o[1], o[2] = tlp, mlp
    return {to_chain(ex, c): tuple(v[:4]) for c, v in rec.items() if v[4] < keep}


def make_groups(loci, budget=4e7, max_n=64, K=48, beam=128):
    """Locus indices grouped by similar number of sites: (group size) x K x beam x (largest site count) <= budget."""
    order = sorted(range(len(loci)), key=lambda i: len(loci[i]["site_pos"]))
    out, cur = [], []
    for i in order:
        n = max(1, len(loci[i]["site_pos"]))
        if cur and ((len(cur) + 1) * K * beam * n > budget or len(cur) >= max_n):
            out.append(cur); cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out[::-1]                                          # largest loci first


def decode_group(dec, exs, device, beam=128, keep=128, stats_keep=512):
    """[pool dict per locus] for a group of loci decoded together (loci without sites -> {})."""
    idx = [i for i, ex in enumerate(exs) if len(ex["site_pos"]) > 0]
    out = [{} for _ in exs]
    if idx:
        sub = [exs[i] for i in idx]
        objp, fin = beam_grouped(dec, sub, device, beam)
        for i, r in zip(idx, pools_grouped(dec, sub, objp, fin, keep, stats_keep)):
            out[i] = r
    return out
