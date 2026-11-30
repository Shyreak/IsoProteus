"""Batched beam search of the CDS grammar decoder: all hypotheses of all queries as tensors (GPU or CPU).

Same search as model.decode: per step, the top `beam` entries of each hypothesis' masked
log-softmax; END finishes a decode; per query the `beam` best continuations over its hypotheses. The grammar state
(mode, x = current coding exon start, p = phase, first exon, single-exon start) and the token ranges of Gram
(open_stop, donor_range, acceptor_range) are computed for all rows at once; step features are those of
CDSDecoder.step_feats. Differences to model.decode are floating-point only. decode_batched returns what model.decode
returns.
"""
import numpy as np
import torch
import torch.nn.functional as F

from isoproteus.cds_decoder import grammar as GR
from isoproteus.cds_decoder.model import LEN_BINS, PF
from isoproteus.constants import MAX_INTRON, MIN_INTRON

ROW_ELEMS = 2e8          # rows per logits chunk: rows * N * 64 (pair MLP hidden) <= ROW_ELEMS
_F = {}


def _m1_pair_plain(L, ph, f4, W0, Wph, W4, W5, b1, w2, b2):
    """pair MLP of a mode-1 row (only features 0-5 are non-zero): L (R, N) exon length, ph phase, f4 = log1p(q - pos) / 10."""
    f0 = (torch.log1p(L) / 10)[..., None]; f5 = (L < 30).float()[..., None]
    h = torch.relu(f0 * W0 + Wph[ph] + f4[..., None] * W4 + f5 * W5 + b1)
    return (h * w2).sum(-1) + b2


def _m1_pair(dev):
    if dev.type != "cuda":
        return _m1_pair_plain
    if "f" not in _F:
        try:
            _F["f"] = torch.compile(_m1_pair_plain, dynamic=True)
        except Exception:
            _F["f"] = _m1_pair_plain
    return _F["f"]


def _locus_terms(model, e, t, E, dev):
    """Per-locus parts of the logits that do not depend on the hypothesis state: bilinear term (N, N) for every
    previous token, pair logits of mode-2 rows for every donor (nD, N), and the pair logit of an all-zero feature row
    (mode 0)."""
    nS, nD = len(e["spos"]), len(e["dpos"]); N = e["N"]
    Bm = (model.bilin(E) @ E.T) / model.d ** 0.5
    z = model.pair_mlp(torch.zeros(1, PF, device=dev)).squeeze(-1)[0]
    P2 = None
    if nD:
        rows = torch.arange(nS, nS + nD, device=dev)
        step = max(1, int(ROW_ELEMS // max(1, N * 64))); parts = []
        for i in range(0, nD, step):
            r = rows[i:i + step]; B = len(r)
            pf, _ = _step_feats(model, e, t, torch.full((B,), 2, dtype=torch.long, device=dev), torch.zeros(B, device=dev),
                                torch.zeros(B, dtype=torch.long, device=dev), torch.zeros(B, device=dev), r, dev)
            parts.append(model.pair_mlp(pf).squeeze(-1))
        P2 = torch.cat(parts, 0)
    W1 = model.pair_mlp[0].weight.T                      # (PF, 64)
    m1w = (W1[0], W1[1:4], W1[4], W1[5], model.pair_mlp[0].bias, model.pair_mlp[2].weight[0], model.pair_mlp[2].bias[0])
    return Bm, P2, z, m1w


def _logits_fast(model, E, e, t, LT, H, Q, mode, x, p, qv, prev, dev):
    """model.logits(..., pair, endx) with the per-locus terms LT; same values as _logits up to rounding."""
    nS = len(e["spos"]); N = e["N"]; R = float(e["R"])
    Bm, P2, z, m1w = LT; pos = t["pos"]
    comb = H + model.qproj(Q)
    a = (model.ptr(comb) @ E.T) / model.d ** 0.5
    a = a + torch.where((prev >= 0)[:, None], Bm[prev.clamp(min=0)], torch.zeros_like(a))
    pair = torch.full_like(a, float(z))
    r1 = torch.where(mode == 1)[0]
    if len(r1):
        L = (pos[None] - x[r1][:, None]).clamp(min=0)
        ph = ((p[r1][:, None] + L.long()) % 3)
        f4 = torch.log1p((qv[r1][:, None] - pos[None]).clamp(min=0)) / 10
        pair[r1] = _m1_pair(dev)(L, ph, f4, *m1w)
    r2 = torch.where(mode == 2)[0]
    if len(r2):
        pair[r2] = P2[prev[r2] - nS]
    m1 = (mode == 1).float()
    ef = torch.stack([torch.log1p((qv - x).clamp(min=0)) / 10, (qv >= R).float(), *(F.one_hot(p, 3).float().T)], 1) * m1[:, None]
    end = model.end_lin(comb).squeeze(-1) + model.end_mlp(ef).squeeze(-1)
    return torch.cat([a + pair, end[:, None]], 1)


def _step_feats(model, e, t, mode, x, p, qv, prev, dev):
    """CDSDecoder.step_feats with tensor inputs (mode, x float, p, qv float, prev)."""
    nS, nD = len(e["spos"]), len(e["dpos"]); N = e["N"]; B = mode.shape[0]
    pos = t["pos"]
    x = x[:, None]; qv = qv[:, None]
    pf = torch.zeros(B, N, PF, device=dev)
    m1 = (mode == 1)[:, None].float()
    L = (pos[None] - x).clamp(min=0)
    ph = ((p[:, None] + L.long()) % 3)
    pf[:, :, 0] = torch.log1p(L) / 10 * m1
    pf[:, :, 1:4] = F.one_hot(ph, 3).float() * m1[..., None]
    pf[:, :, 4] = torch.log1p((qv - pos[None]).clamp(min=0)) / 10 * m1
    pf[:, :, 5] = (L < 30).float() * m1
    m2 = (mode == 2)
    if m2.any():
        b2 = torch.where(m2)[0]
        dpos = pos[prev[b2].clamp(min=0)][:, None]
        I = (pos[None] - dpos + 1).clamp(min=1)
        pf[b2, :, 6] = torch.log1p(I) / 10
        pf[b2, :, 7:7 + len(LEN_BINS) + 1] = F.one_hot(torch.bucketize(I, LEN_BINS.to(dev)), len(LEN_BINS) + 1).float()
        di = (prev[b2] - nS).clamp(0, max(0, nD - 1))
        o = 7 + len(LEN_BINS) + 1
        if nD and N - nS - nD:
            pf[b2, nS + nD:, o] = t["Jm"][di]; pf[b2, nS + nD:, o + 1] = t["Lm"][di]; pf[b2, nS + nD:, o + 2] = t["Fm"][di]
    ef = torch.stack([torch.log1p((qv[:, 0] - x[:, 0]).clamp(min=0)) / 10, (qv[:, 0] >= e["R"]).float(),
                      *(F.one_hot(p, 3).float().T)], 1) * m1
    return pf, ef


def _logits(model, E, e, t, H, Q, mode, x, p, qv, prev, dev):
    N = e["N"]; step = max(1, int(ROW_ELEMS // max(1, N * 64)))
    out = []
    for i in range(0, H.shape[0], step):
        s = slice(i, i + step)
        pf, ef = _step_feats(model, e, t, mode[s], x[s], p[s], qv[s], prev[s], dev)
        pair, endx = model.pair_terms(pf, ef)
        out.append(model.logits(E, H[s], Q[s], prev[s], pair, endx))
    return torch.cat(out, 0)


@torch.no_grad()
def decode_batched(model, e, device, beam=64, keep=64, max_steps=400):
    """{cds_key: (best total logp, objectness of that query, # queries, best rank within a query, logsumexp logp)}."""
    if e["N"] == 0 or not len(e["spos"]):
        return {}
    dev = device
    E, t = model.encode(e, dev)
    G = GR.Gram(e); nS, nD, N = len(e["spos"]), len(e["dpos"]), e["N"]; R = float(e["R"])
    h0, q = model.init_state(E); obj = model.objectness(E)
    L = GR.Locus.__new__(GR.Locus)
    L.chrom, L.strand, L.c0, L.R, L.stops = e["chrom"], e["strand"], e["c0"], e["R"], e["stops"]
    spos = torch.as_tensor(np.asarray(e["spos"], np.int64), device=dev)
    dpos = torch.as_tensor(np.asarray(e["dpos"], np.int64), device=dev)
    apos = torch.as_tensor(np.asarray(e["apos"], np.int64), device=dev)
    stops = [torch.as_tensor(np.asarray(G.stops[f], np.int64), device=dev) for f in range(3)]
    single_tok = torch.as_tensor(np.asarray(e["sfeat"])[:, 5] > 0, device=dev)
    K = model.K
    # hypothesis rows
    qid = torch.arange(K, device=dev); H = h0.clone()
    mode = torch.zeros(K, dtype=torch.long, device=dev); x = torch.zeros(K, dtype=torch.long, device=dev)
    p = torch.zeros(K, dtype=torch.long, device=dev); first = torch.ones(K, dtype=torch.bool, device=dev)
    single = torch.zeros(K, dtype=torch.bool, device=dev); prev = torch.full((K,), -1, dtype=torch.long, device=dev)
    lp = torch.zeros(K, device=dev); ntok = torch.zeros(K, dtype=torch.long, device=dev)
    toks = torch.full((K, max_steps), -1, dtype=torch.long, device=dev)
    fin = [[] for _ in range(K)]; nseq = 0
    ar = torch.arange(N, device=dev)
    assert not model.training
    LT = _locus_terms(model, e, t, E, dev)
    for _ in range(max_steps):
        Rn = H.shape[0]
        if Rn == 0:
            break
        # grammar ranges
        lo = torch.zeros(Rn, dtype=torch.long, device=dev); hi = torch.full((Rn,), nS, dtype=torch.long, device=dev)
        end_ok = torch.zeros(Rn, dtype=torch.bool, device=dev)
        qv = torch.full((Rn,), R, device=dev)
        m1 = mode == 1
        if m1.any():
            r1 = torch.where(m1)[0]
            f0 = x[r1] + (3 - p[r1]) % 3; fr = f0 % 3
            qq = torch.full_like(f0, -1)
            for f in range(3):
                sel = fr == f
                if sel.any() and len(stops[f]):
                    k = torch.searchsorted(stops[f], f0[sel])
                    ok = k < len(stops[f])
                    qq[sel] = torch.where(ok, stops[f][k.clamp(max=len(stops[f]) - 1)], torch.full_like(k, -1))
            has_q = qq >= 0
            lo[r1] = nS + torch.searchsorted(dpos, x[r1], right=True)
            hi[r1] = nS + torch.where(has_q, torch.searchsorted(dpos, qq.clamp(min=0), right=True),
                                      torch.full_like(qq, nD))
            end_ok[r1] = has_q & (single[r1] | ~first[r1])
            qv[r1] = torch.where(has_q, qq.float(), torch.full_like(qq, R, dtype=torch.float32))
        m2 = mode == 2
        if m2.any():
            r2 = torch.where(m2)[0]
            d = dpos[prev[r2] - nS]
            lo[r2] = nS + nD + torch.searchsorted(apos, d + MIN_INTRON - 1, right=False)
            hi[r2] = nS + nD + torch.searchsorted(apos, d + MAX_INTRON - 1, right=True)
        lg = _logits_fast(model, E, e, t, LT, H, q[qid], mode, x.float(), p, qv, prev, dev)
        ok = (ar[None] >= lo[:, None]) & (ar[None] < hi[:, None])
        mk = ~torch.cat([ok, end_ok[:, None]], 1)
        lsm = torch.log_softmax(lg.masked_fill(mk, float("-inf")), 1)
        kk = min(beam, N + 1)
        tv, ti = torch.topk(lsm, kk, 1)
        fmask = (ti == N) & torch.isfinite(tv)
        if fmask.any():
            # finished decodes: (total lp, finish order, tokens); the CDS key is built at the end, only for the `keep`
            # best of each query (the key of a finished decode is never None: END needs an open stop codon)
            r_idx, c_idx = fmask.nonzero(as_tuple=True)
            tot = (lp[r_idx] + tv[r_idx, c_idx]).cpu().numpy(); q_np = qid[r_idx].cpu().numpy()
            nt = ntok[r_idx].cpu().numpy(); tk = toks[r_idx, :int(nt.max())].cpu().numpy()
            for j in range(len(q_np)):
                fq = fin[q_np[j]]
                fq.append((-float(tot[j]), nseq, tk[j, :nt[j]])); nseq += 1
                if len(fq) > 8 * keep:
                    fq.sort(key=lambda z: (z[0], z[1])); del fq[keep:]
        sc = torch.where((ti < N) & torch.isfinite(tv), lp[:, None] + tv, torch.full_like(tv, float("-inf")))
        counts = torch.bincount(qid, minlength=K); maxr = int(counts.max().item())
        order = torch.argsort(qid, stable=True); start = torch.cumsum(counts, 0) - counts
        slot = torch.empty(Rn, dtype=torch.long, device=dev); slot[order] = torch.arange(Rn, device=dev) - start[qid[order]]
        table = torch.full((K, maxr * kk), float("-inf"), device=dev)
        table[qid[:, None].expand(Rn, kk), slot[:, None] * kk + torch.arange(kk, device=dev)[None]] = sc
        rowof = torch.full((K, maxr), -1, dtype=torch.long, device=dev); rowof[qid, slot] = torch.arange(Rn, device=dev)
        bv, bi = torch.topk(table, min(beam, maxr * kk), 1)
        keepm = torch.isfinite(bv)
        if not keepm.any():
            break
        kq, kj = keepm.nonzero(as_tuple=True)
        flat = bi[kq, kj]; par = rowof[kq, flat // kk]; j = ti[par, flat % kk]
        pm, px, pp, pfst, psg = mode[par], x[par], p[par], first[par], single[par]
        nm = torch.where(pm == 0, torch.ones_like(pm), torch.where(pm == 1, torch.full_like(pm, 2), torch.ones_like(pm)))
        nx, npp, nfst, nsg = px.clone(), pp.clone(), pfst.clone(), psg.clone()
        s0 = pm == 0
        if s0.any():
            nx[s0] = spos[j[s0]]; npp[s0] = 0; nfst[s0] = True; nsg[s0] = single_tok[j[s0]]
        s2 = pm == 2
        if s2.any():
            dd = dpos[prev[par][s2] - nS]; aa = apos[j[s2] - nS - nD]
            npp[s2] = (pp[s2] + dd - px[s2]) % 3; nx[s2] = aa + 1; nfst[s2] = False
        new_toks = toks[par].clone(); nt = ntok[par]
        new_toks[torch.arange(len(par), device=dev), nt] = j
        H = model.gru(torch.cat([E[j], q[kq]], 1), H[par])
        qid, mode, x, p, first, single, prev, lp, ntok, toks = kq, nm, nx, npp, nfst, nsg, j, bv[kq, kj], nt + 1, new_toks
    out = {}
    objl = obj.tolist()
    for k in range(K):
        f = []
        for nlp, _, tt in sorted(fin[k], key=lambda z: (z[0], z[1]))[:keep]:
            steps = [(int(G.dpos[tt[2 * m + 1] - nS]), int(G.apos[tt[2 * m + 2] - nS - nD])) for m in range((len(tt) - 1) // 2)]
            key = L.steps_to_cds(int(G.spos[tt[0]]), steps)
            if key is not None:
                f.append((-nlp, key))
        for r, (lpv, key) in enumerate(f):
            if key not in out:
                out[key] = [lpv, float(objl[k]), 0, r, lpv]
            o = out[key]
            if lpv > o[0]:
                o[0], o[1] = lpv, float(objl[k])
            o[2] += 1; o[3] = min(o[3], r); o[4] = np.logaddexp(o[4], lpv) if o[2] > 1 else lpv
    return {k: tuple(v) for k, v in out.items()}


# ---------------------------------------------------------------- several loci in one tensor program
BIG = 1 << 40            # coordinate offset per locus for the concatenated sorted arrays (stops, donors, acceptors)


def _cat_sorted(arrs, dev):
    """Concatenate per-locus sorted int arrays as l * BIG + value (one sorted array), with per-locus start offsets."""
    vals = [np.asarray(a, np.int64) + l * BIG for l, a in enumerate(arrs)]
    lens = np.array([len(a) for a in arrs], np.int64)
    cat = np.concatenate(vals) if len(vals) else np.zeros(0, np.int64)
    return torch.as_tensor(cat, device=dev), torch.as_tensor(np.r_[0, np.cumsum(lens)[:-1]], device=dev), \
        torch.as_tensor(lens, device=dev)


def _search(cat, off, lens, loc, v, right):
    """Per-row searchsorted of value v in the sorted array of locus loc (index within the locus array)."""
    if len(cat) == 0:
        return torch.zeros_like(v)
    k = torch.searchsorted(cat, loc * BIG + v, right=right)
    return (k - off[loc]).clamp(min=0).minimum(lens[loc])


@torch.no_grad()
def decode_grouped(model, es, device, beam=64, keep=64, max_steps=400):
    """decode_batched for several loci at once (rows = (locus, query) hypotheses; token tensors padded to the largest
    locus, padded tokens never valid; END = column Nmax). Returns one pool dict per locus, as decode_batched."""
    dev = device; K = model.K; nL = len(es); d = model.d
    Es, ts, LTs, Gs, Ls, objs, h0s, qs = [], [], [], [], [], [], [], []
    for e in es:
        E, t = model.encode(e, dev); h0, q = model.init_state(E)
        Es.append(E); ts.append(t); LTs.append(_locus_terms(model, e, t, E, dev)); objs.append(model.objectness(E).tolist())
        h0s.append(h0); qs.append(q)
        G = GR.Gram(e); Gs.append(G)
        Lc = GR.Locus.__new__(GR.Locus)
        Lc.chrom, Lc.strand, Lc.c0, Lc.R, Lc.stops = e["chrom"], e["strand"], e["c0"], e["R"], e["stops"]
        Ls.append(Lc)
    q = qs[0]
    nS = torch.as_tensor([len(e["spos"]) for e in es], device=dev); nD = torch.as_tensor([len(e["dpos"]) for e in es], device=dev)
    Nl = torch.as_tensor([e["N"] for e in es], device=dev); Rl = torch.as_tensor([float(e["R"]) for e in es], device=dev)
    Nmax = int(Nl.max().item())
    E_pad = torch.zeros(nL, Nmax, d, device=dev); pos_pad = torch.zeros(nL, Nmax, device=dev)
    Bm_pad = torch.zeros(nL, Nmax, Nmax, device=dev)
    Dmax = max(1, int(nD.max().item())); P2_pad = torch.zeros(nL, Dmax, Nmax, device=dev)
    z_l = torch.zeros(nL, device=dev)
    Smax = max(len(e["spos"]) for e in es); single_pad = torch.zeros(nL, max(1, Smax), dtype=torch.bool, device=dev)
    for l, e in enumerate(es):
        n = e["N"]; Bm, P2, z, _ = LTs[l]
        E_pad[l, :n] = Es[l]; pos_pad[l, :n] = ts[l]["pos"]; Bm_pad[l, :n, :n] = Bm; z_l[l] = z
        if P2 is not None:
            P2_pad[l, :P2.shape[0], :n] = P2
        single_pad[l, :len(e["spos"])] = torch.as_tensor(np.asarray(e["sfeat"])[:, 5] > 0, device=dev)
    m1w = LTs[0][3]
    sp_cat, sp_off, _ = _cat_sorted([e["spos"] for e in es], dev)     # starts are indexed, not searched
    dp_cat, dp_off, dp_len = _cat_sorted([e["dpos"] for e in es], dev)
    ap_cat, ap_off, ap_len = _cat_sorted([e["apos"] for e in es], dev)
    st_cat = [_cat_sorted([Gs[l].stops[f] for l in range(nL)], dev) for f in range(3)]
    Gn = nL * K
    gid = torch.arange(Gn, device=dev); loc = gid // K
    H = torch.cat(h0s, 0); qk = gid % K
    mode = torch.zeros(Gn, dtype=torch.long, device=dev); x = torch.zeros(Gn, dtype=torch.long, device=dev)
    p = torch.zeros(Gn, dtype=torch.long, device=dev); first = torch.ones(Gn, dtype=torch.bool, device=dev)
    single = torch.zeros(Gn, dtype=torch.bool, device=dev); prev = torch.full((Gn,), -1, dtype=torch.long, device=dev)
    lp = torch.zeros(Gn, device=dev); ntok = torch.zeros(Gn, dtype=torch.long, device=dev)
    toks = torch.full((Gn, max_steps), -1, dtype=torch.long, device=dev)
    fin = []
    ar = torch.arange(Nmax, device=dev); N = Nmax
    m1f = _m1_pair(dev)
    for t_step in range(max_steps):
        Rn = H.shape[0]
        if Rn == 0:
            break
        nSr, nDr, Rr = nS[loc], nD[loc], Rl[loc]
        lo = torch.zeros(Rn, dtype=torch.long, device=dev); hi = nSr.clone()
        end_ok = torch.zeros(Rn, dtype=torch.bool, device=dev); qv = Rr.clone()
        m1 = mode == 1
        if m1.any():
            r1 = torch.where(m1)[0]; l1 = loc[r1]
            f0 = x[r1] + (3 - p[r1]) % 3; fr = f0 % 3
            qq = torch.full_like(f0, -1)
            for f in range(3):
                sel = fr == f
                cat, off, lens = st_cat[f]
                if sel.any() and len(cat):
                    kidx = _search(cat, off, lens, l1[sel], f0[sel], right=False)
                    okk = kidx < lens[l1[sel]]
                    val = cat[(off[l1[sel]] + kidx).clamp(max=len(cat) - 1)] - l1[sel] * BIG
                    qq[sel] = torch.where(okk, val, torch.full_like(val, -1))
            has_q = qq >= 0
            lo[r1] = nS[l1] + _search(dp_cat, dp_off, dp_len, l1, x[r1], right=True)
            hi[r1] = nS[l1] + torch.where(has_q, _search(dp_cat, dp_off, dp_len, l1, qq.clamp(min=0), right=True), nD[l1])
            end_ok[r1] = has_q & (single[r1] | ~first[r1])
            qv[r1] = torch.where(has_q, qq.float(), Rr[r1])
        m2 = mode == 2
        if m2.any():
            r2 = torch.where(m2)[0]; l2 = loc[r2]
            dd = dp_cat[dp_off[l2] + prev[r2] - nS[l2]] - l2 * BIG
            base = nS[l2] + nD[l2]
            lo[r2] = base + _search(ap_cat, ap_off, ap_len, l2, dd + MIN_INTRON - 1, right=False)
            hi[r2] = base + _search(ap_cat, ap_off, ap_len, l2, dd + MAX_INTRON - 1, right=True)
        # logits (model.logits with per-locus terms), rows of a locus are contiguous (sorted by query id)
        comb = H + model.qproj(q[qk])
        P = model.ptr(comb)
        cnt = torch.bincount(loc, minlength=nL); st0 = torch.cumsum(cnt, 0) - cnt
        rpos = torch.arange(Rn, device=dev) - st0[loc]; Rmax = int(cnt.max().item())
        Xp = torch.zeros(nL, Rmax, d, device=dev); Xp[loc, rpos] = P
        a = torch.bmm(Xp, E_pad.transpose(1, 2))[loc, rpos] / model.d ** 0.5
        a = a + torch.where((prev >= 0)[:, None], Bm_pad[loc, prev.clamp(min=0)], torch.zeros_like(a))
        pair = z_l[loc][:, None].expand(Rn, N).clone()
        if m1.any():
            L1 = (pos_pad[l1] - x[r1][:, None].float()).clamp(min=0)
            ph = ((p[r1][:, None] + L1.long()) % 3)
            f4 = torch.log1p((qv[r1][:, None] - pos_pad[l1]).clamp(min=0)) / 10
            pair[r1] = m1f(L1, ph, f4, *m1w)
        if m2.any():
            pair[r2] = P2_pad[l2, prev[r2] - nS[l2]]
        m1f_ = m1.float()
        xf = x.float()
        ef = torch.stack([torch.log1p((qv - xf).clamp(min=0)) / 10, (qv >= Rr).float(), *(F.one_hot(p, 3).float().T)], 1) * m1f_[:, None]
        end = model.end_lin(comb).squeeze(-1) + model.end_mlp(ef).squeeze(-1)
        lg = torch.cat([a + pair, end[:, None]], 1)
        okm = (ar[None] >= lo[:, None]) & (ar[None] < hi[:, None])
        mk = ~torch.cat([okm, end_ok[:, None]], 1)
        lsm = torch.log_softmax(lg.masked_fill(mk, float("-inf")), 1)
        kk = min(beam, N + 1)
        tv, ti = torch.topk(lsm, kk, 1)
        fmask = (ti == N) & torch.isfinite(tv)
        if fmask.any():
            r_idx, c_idx = fmask.nonzero(as_tuple=True)
            fin.append((gid[r_idx], lp[r_idx] + tv[r_idx, c_idx], toks[r_idx, :t_step + 1].to(torch.int16)))
        sc = torch.where((ti < N) & torch.isfinite(tv), lp[:, None] + tv, torch.full_like(tv, float("-inf")))
        counts = torch.bincount(gid, minlength=Gn); maxr = int(counts.max().item())
        order = torch.argsort(gid, stable=True); start = torch.cumsum(counts, 0) - counts
        slot = torch.empty(Rn, dtype=torch.long, device=dev); slot[order] = torch.arange(Rn, device=dev) - start[gid[order]]
        table = torch.full((Gn, maxr * kk), float("-inf"), device=dev)
        table[gid[:, None].expand(Rn, kk), slot[:, None] * kk + torch.arange(kk, device=dev)[None]] = sc
        rowof = torch.full((Gn, maxr), -1, dtype=torch.long, device=dev); rowof[gid, slot] = torch.arange(Rn, device=dev)
        bv, bi = torch.topk(table, min(beam, maxr * kk), 1)
        keepm = torch.isfinite(bv)
        if not keepm.any():
            break
        kg, kj = keepm.nonzero(as_tuple=True)
        flat = bi[kg, kj]; par = rowof[kg, flat // kk]; j = ti[par, flat % kk]
        lk = kg // K
        pm, px, pp, pfst, psg = mode[par], x[par], p[par], first[par], single[par]
        nm = torch.where(pm == 1, torch.full_like(pm, 2), torch.ones_like(pm))
        nx, npp, nfst, nsg = px.clone(), pp.clone(), pfst.clone(), psg.clone()
        s0 = pm == 0
        if s0.any():
            nx[s0] = sp_cat[sp_off[lk[s0]] + j[s0]] - lk[s0] * BIG; npp[s0] = 0; nfst[s0] = True
            nsg[s0] = single_pad[lk[s0], j[s0]]
        s2 = pm == 2
        if s2.any():
            l2b = lk[s2]
            ddd = dp_cat[dp_off[l2b] + prev[par][s2] - nS[l2b]] - l2b * BIG
            aa = ap_cat[ap_off[l2b] + j[s2] - nS[l2b] - nD[l2b]] - l2b * BIG
            npp[s2] = (pp[s2] + ddd - px[s2]) % 3; nx[s2] = aa + 1; nfst[s2] = False
        new_toks = toks[par].clone(); nt = ntok[par]
        new_toks[torch.arange(len(par), device=dev), nt] = j
        H = model.gru(torch.cat([E_pad[lk, j], q[kg % K]], 1), H[par])
        gid, loc, qk = kg, lk, kg % K
        mode, x, p, first, single, prev, lp, ntok, toks = nm, nx, npp, nfst, nsg, j, bv[kg, kj], nt + 1, new_toks
    return _pools_cds(es, Gs, Ls, objs, fin, K, keep)


def _pools_cds(es, Gs, Ls, objs, fin, K, keep):
    """Per locus: decode_batched's pool from the finished decodes (per query the `keep` best by total lp, ties by
    finish order; CDS keys built only for those)."""
    nL = len(es); out = [{} for _ in range(nL)]
    if not fin:
        return out
    W = max(f[2].shape[1] for f in fin)
    g = torch.cat([f[0] for f in fin]); tot = torch.cat([f[1] for f in fin])
    T = torch.cat([F.pad(f[2], (0, W - f[2].shape[1]), value=-1) for f in fin])
    o = torch.argsort(-tot, stable=True); o = o[torch.argsort(g[o], stable=True)]
    g, tot, T = g[o], tot[o], T[o]
    M = len(g); cnt = torch.bincount(g, minlength=nL * K); start = torch.cumsum(cnt, 0) - cnt
    rank = torch.arange(M, device=g.device) - start[g]
    sel = rank < keep
    g, tot, T = g[sel].cpu().numpy(), tot[sel].double().cpu().numpy(), T[sel].cpu().numpy()
    for i in range(len(g)):
        l, k = divmod(int(g[i]), K); e = es[l]; G = Gs[l]; nS, nD = len(e["spos"]), len(e["dpos"])
        tt = T[i][T[i] >= 0]
        steps = [(int(G.dpos[tt[2 * m + 1] - nS]), int(G.apos[tt[2 * m + 2] - nS - nD])) for m in range((len(tt) - 1) // 2)]
        key = Ls[l].steps_to_cds(int(G.spos[tt[0]]), steps)
        if key is None:
            continue
        lpv = float(tot[i]); r = None
        o2 = out[l].get(key)
        # rank within the query among decodes with a key (keys are never None, so this is the rank above)
        r = i - int(np.searchsorted(g, g[i]))
        if o2 is None:
            out[l][key] = [lpv, float(objs[l][k]), 1, r, lpv]
        else:
            if lpv > o2[0]:
                o2[0], o2[1] = lpv, float(objs[l][k])
            o2[2] += 1; o2[3] = min(o2[3], r); o2[4] = np.logaddexp(o2[4], lpv)
    return [{k: tuple(v) for k, v in d.items()} for d in out]


def make_groups(es, budget=6e7, max_n=64, K=48, beam=64):
    """Locus indices grouped by similar token count: (group size) x K x beam x (largest N) <= budget."""
    order = sorted(range(len(es)), key=lambda i: es[i]["N"])
    out, cur = [], []
    for i in order:
        n = max(1, es[i]["N"])
        if cur and ((len(cur) + 1) * K * beam * n > budget or len(cur) >= max_n):
            out.append(cur); cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out[::-1]


def decode_group(model, es, device, beam=64, keep=64):
    """[pool dict per locus] (loci without tokens or starts -> {})."""
    idx = [i for i, e in enumerate(es) if e["N"] > 0 and len(e["spos"])]
    out = [{} for _ in es]
    if idx:
        for i, r in zip(idx, decode_grouped(model, [es[i] for i in idx], device, beam, keep)):
            out[i] = r
    return out
