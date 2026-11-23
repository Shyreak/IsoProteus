"""CDS-structured set decoder (the CDS grammar decoder). Sequence only.

Tokens of a locus (tokens.py): start candidates S, donors D, acceptors A (sense coordinates), END = N.
A decode is [start, d1, a1, ..., dn, an, END]; the grammar state after the start / an acceptor is (x = current coding
exon start, p = phase), q = first in-frame stop from (x, p):
  mode 0  first step: any start token
  mode 1  after the start or an acceptor: donors with x < d <= q, or END (CDS ends at the stop at q; after the start
          only for single-exon starts)
  mode 2  after a donor d: acceptors with MIN_INTRON <= a - d + 1 <= MAX_INTRON
Every decode is a complete ORF by construction.

Token embeddings
  donors / acceptors  SpliceAI-10k score and 32-d trunk, base long-context encoder site logits (4) and layer-normed last
                      hidden state (256), position encoding
  starts              small CNN over the sense sequence -30..+33 of the ATG + open-frame features (tokens.sfeat)
  + type embedding, then a transformer encoder over all tokens of the locus.
Decoder: K = 48 learnable queries, GRU state, pointer logits = (W comb) . E_j / sqrt(d) + bilinear(E_prev, E_j) + pair
MLP of step features (mode 1: coding exon length, phase after the exon, distance from the donor to q; mode 2: intron
length, base-encoder junction score J of (d, a), its log-softmax over a, far flag); END logit = linear(comb) + MLP(open-frame
length to q, phase); objectness logit per query.
Training: K x M teacher-forced NLL (no grad) -> Hungarian matching -> matched NLL with grad + objectness BCE; scheduled
sampling on the GRU input. Decoding: beam per query, finished decodes kept by total log-prob.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from isoproteus.cds_decoder import grammar as GR

LEN_BINS = torch.tensor([50, 100, 200, 500, 1000, 2000, 5000, 20000, 100000], dtype=torch.float32)
PF = 6 + 1 + len(LEN_BINS) + 1 + 3
EF = 5


def posenc(pos, R, dim=16):
    x = torch.as_tensor(pos, dtype=torch.float32)[:, None] / max(1, R)
    w = 1000.0 / (10000 ** (2 * torch.arange(dim // 2, dtype=torch.float32) / dim))
    return torch.stack([torch.sin(x * w), torch.cos(x * w)], -1).reshape(len(x), dim)


class CDSDecoder(nn.Module):
    def __init__(self, d=256, K=48, n_layers=3, nhead=8, emb_dim=256, trunk_dim=32, pe_dim=16, dropout=0.1):
        super().__init__()
        self.d, self.K, self.pe_dim, self.emb_dim = d, K, pe_dim, emb_dim
        self.site_in = nn.Linear(1 + trunk_dim + 4 + emb_dim + pe_dim, d)
        self.start_cnn = nn.Sequential(nn.Conv1d(5, 64, 9, padding=4), nn.ReLU(), nn.Conv1d(64, 64, 9, padding=4), nn.ReLU())
        self.start_in = nn.Linear(64 * 2 + 6 + pe_dim, d)
        self.type_emb = nn.Embedding(3, d)
        layer = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.query = nn.Parameter(torch.randn(K, d) * 0.1)
        self.h0 = nn.Linear(2 * d, d)
        self.bos = nn.Parameter(torch.zeros(d))
        self.gru = nn.GRUCell(2 * d, d)
        self.qproj = nn.Linear(d, d)
        self.ptr = nn.Linear(d, d)
        self.bilin = nn.Linear(d, d, bias=False)
        self.pair_mlp = nn.Sequential(nn.Linear(PF, 64), nn.ReLU(), nn.Linear(64, 1))
        self.end_lin = nn.Linear(d, 1)
        self.end_mlp = nn.Sequential(nn.Linear(EF, 32), nn.ReLU(), nn.Linear(32, 1))
        self.obj = nn.Linear(2 * d, 1)
        self.drop = nn.Dropout(dropout)

    # ------------------------------------------------------------ per-locus tensors
    def locus_tensors(self, e, device):
        if "_t" in e and e["_t"]["pos"].device == device:
            return e["_t"]
        s1 = e["s1"]; nS, nD, nA = len(e["spos"]), len(e["dpos"]), len(e["apos"])
        R = e["R"]
        idx = np.concatenate([e["didx"], e["aidx"]]).astype(np.int64)
        sp = np.concatenate([e["dpos"], e["apos"]])
        emb = F.layer_norm(torch.as_tensor(s1["emb"][idx].astype(np.float32)), (self.emb_dim,))
        site = torch.cat([torch.as_tensor(e["site_score"][idx, None], dtype=torch.float32),
                          torch.as_tensor(e["site_trunk"][idx], dtype=torch.float32),
                          torch.as_tensor(s1["site"][idx], dtype=torch.float32) / 10, emb, posenc(sp, R, self.pe_dim)], 1)
        win = F.one_hot(torch.as_tensor(e["swin"].astype(np.int64)), 5).float().transpose(1, 2) if nS else torch.zeros(0, 5, 64)
        sfe = torch.cat([torch.as_tensor(e["sfeat"]), posenc(e["spos"], R, self.pe_dim)], 1)
        # junction score matrices (donor token x acceptor token) from the base-encoder pair features (ipair)
        Jm = torch.zeros(nD, nA); Lm = torch.full((nD, nA), -3.0); Fm = torch.zeros(nD, nA)
        ip = s1["ipair"]
        if len(ip) and nD and nA:
            left, right = ip[:, 0].astype(np.int64), ip[:, 1].astype(np.int64)
            don, acc = (left, right) if e["strand"] == "+" else (right, left)
            dmap = np.full(len(e["site_score"]), -1); dmap[e["didx"]] = np.arange(nD)
            amap = np.full(len(e["site_score"]), -1); amap[e["aidx"]] = np.arange(nA)
            di, ai = dmap[don], amap[acc]; ok = (di >= 0) & (ai >= 0)
            Jv = np.clip(ip[ok, 2], -30, 30)
            Jm[di[ok], ai[ok]] = torch.as_tensor(Jv / 10, dtype=torch.float32)
            Fm[di[ok], ai[ok]] = torch.as_tensor(ip[ok, 3], dtype=torch.float32)
            JJ = torch.full((nD, nA), -1e4); JJ[di[ok], ai[ok]] = torch.as_tensor(Jv, dtype=torch.float32)
            Lm = torch.where(JJ > -1e3, torch.log_softmax(JJ, 1).clamp(min=-30) / 10, Lm)
        pos = torch.as_tensor(np.concatenate([e["spos"], e["dpos"], e["apos"]]), dtype=torch.float32)
        typ = torch.as_tensor(np.r_[np.zeros(nS), np.ones(nD), 2 * np.ones(nA)], dtype=torch.long)
        t = {"site": site, "win": win, "sfe": sfe, "Jm": Jm, "Lm": Lm, "Fm": Fm, "pos": pos, "typ": typ}
        t = {k: v.to(device) for k, v in t.items()}
        e["_t"] = t
        return t

    def encode(self, e, device):
        t = self.locus_tensors(e, device)
        hs = self.site_in(t["site"])
        if len(t["win"]):
            c = self.start_cnn(t["win"])
            hst = self.start_in(torch.cat([c.mean(2), c.amax(2), t["sfe"]], 1))
        else:
            hst = torch.zeros(0, self.d, device=device)
        h = torch.cat([hst, hs], 0) + self.type_emb(t["typ"])
        E = self.enc(h[None])[0]
        return E, t

    # ------------------------------------------------------------ step features
    def step_feats(self, e, t, rows, device):
        """rows: list of (mode, x, p, q, prev_tok) -> pair features (B, N, PF), END features (B, EF)."""
        nS, nD = len(e["spos"]), len(e["dpos"]); N = e["N"]; B = len(rows)
        pos = t["pos"]
        mode = torch.tensor([r[0] for r in rows], device=device)
        x = torch.tensor([float(r[1]) for r in rows], device=device)[:, None]
        p = torch.tensor([r[2] for r in rows], device=device)
        qv = torch.tensor([float(r[3] if r[3] is not None else e["R"]) for r in rows], device=device)[:, None]
        prev = torch.tensor([r[4] for r in rows], device=device)
        pf = torch.zeros(B, N, PF, device=device)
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
            pf[b2, :, 7:7 + len(LEN_BINS) + 1] = F.one_hot(torch.bucketize(I, LEN_BINS.to(device)), len(LEN_BINS) + 1).float()
            di = (prev[b2] - nS).clamp(0, max(0, nD - 1))
            o = 7 + len(LEN_BINS) + 1
            if nD and N - nS - nD:
                pf[b2, nS + nD:, o] = t["Jm"][di]; pf[b2, nS + nD:, o + 1] = t["Lm"][di]; pf[b2, nS + nD:, o + 2] = t["Fm"][di]
        ef = torch.stack([torch.log1p((qv[:, 0] - x[:, 0]).clamp(min=0)) / 10, (qv[:, 0] >= e["R"]).float(),
                          *(F.one_hot(p, 3).float().T)], 1) * m1
        return pf, ef

    def pair_terms(self, pf, ef):
        return self.pair_mlp(pf).squeeze(-1), self.end_mlp(ef).squeeze(-1)

    def logits(self, E, h, qk, prev_tok, pair, endx):
        comb = self.drop(h + self.qproj(qk))
        a = (self.ptr(comb) @ E.T) / self.d ** 0.5
        pe = E[prev_tok.clamp(min=0)]
        a = a + torch.where((prev_tok >= 0)[:, None], (self.bilin(pe) @ E.T) / self.d ** 0.5, torch.zeros_like(a))
        a = a + pair
        end = self.end_lin(comb).squeeze(-1) + endx
        return torch.cat([a, end[:, None]], 1)

    def init_state(self, E):
        q = self.query
        h = torch.tanh(self.h0(torch.cat([q, E.mean(0, keepdim=True).expand(self.K, -1)], 1)))
        return h, q

    def objectness(self, E):
        return self.obj(torch.cat([self.query, E.mean(0, keepdim=True).expand(self.K, -1)], 1)).squeeze(-1)


# ---------------------------------------------------------------- targets -> per-step states and masks
def target_states(e, seq):
    """teacher-forced states for target token sequence: list of (mode, x, p, q, prev_tok, lo, hi, end_ok) per step."""
    G = GR.Gram(e); nS = len(e["spos"]); N = e["N"]
    out = []
    s_tok = seq[0]
    out.append((0, 0, 0, None, -1, 0, nS, False))
    x, p = int(e["spos"][s_tok]), 0
    single = bool(e["sfeat"][s_tok, 5] > 0)
    first = True
    k = 1
    while True:
        q = G.open_stop(x, p)
        lo, hi = G.donor_range(x, q)
        end_ok = (q is not None) and (single or not first)
        out.append((1, x, p, q, seq[k - 1], lo, hi, end_ok))
        if seq[k] == N:
            break
        d = int(G.dpos[seq[k] - nS])
        alo, ahi = G.acceptor_range(d)
        out.append((2, x, p, q, seq[k], alo, ahi, False))
        a = int(G.apos[seq[k + 1] - nS - G.nD])
        p = (p + d - x) % 3; x = a + 1; first = False
        k += 2
    return out


def build_masks(states, N, device):
    lo = torch.tensor([s[5] for s in states], device=device)
    hi = torch.tensor([s[6] for s in states], device=device)
    eo = torch.tensor([s[7] for s in states], device=device)
    ar = torch.arange(N, device=device)
    ok = (ar[None] >= lo[:, None]) & (ar[None] < hi[:, None])
    return ~torch.cat([ok, eo[:, None]], 1)


def seq_nll(model, E, t, e, seqs, states, row_m, row_k, device, eps=0.0):
    """teacher-forced NLL per row r = (target row_m[r], query row_k[r]); step features / masks are per target."""
    N = e["N"]; B = len(row_m)
    row_m = np.asarray(row_m); rk = torch.as_tensor(np.asarray(row_k), device=device)
    lens = np.array([len(seqs[m]) for m in row_m])
    h0, q = model.init_state(E)
    h = h0[rk]; qk = q[rk]
    nll = torch.zeros(B, device=device)
    for k in range(int(lens.max())):
        act = np.where(lens > k)[0]
        if not len(act):
            break
        ms = np.unique(row_m[act]); mpos = {m: i for i, m in enumerate(ms)}
        st = [states[m][k] for m in ms]
        pf, ef = model.step_feats(e, t, [s_[:5] for s_ in st], device)
        pair, endx = model.pair_terms(pf, ef)
        mk = build_masks(st, N, device)
        gi = torch.as_tensor([mpos[m] for m in row_m[act]], device=device)
        a_t = torch.as_tensor(act, device=device)
        prev = torch.as_tensor([st[mpos[m]][4] for m in row_m[act]], device=device)
        lg = model.logits(E, h[a_t], qk[a_t], prev, pair[gi], endx[gi]).masked_fill(mk[gi], float("-inf"))
        tgt = torch.as_tensor([seqs[m][k] for m in row_m[act]], device=device)
        lp = torch.log_softmax(lg, 1).gather(1, tgt[:, None]).squeeze(1)
        nll = nll.index_add(0, a_t, -lp)
        feed = tgt
        if eps > 0:
            sl = lg[:, :N].detach()
            flip = (torch.rand(len(act), device=device) < eps) & torch.isfinite(sl.max(1).values)
            feed = torch.where(flip, sl.argmax(1), tgt)
        cont = tgt < N
        if cont.any():
            ac = a_t[cont]
            hn = model.gru(torch.cat([E[feed[cont]], qk[ac]], 1), h[ac])
            h = h.index_copy(0, ac, hn)
    return nll


def locus_loss(model, e, device, eps=0.0, max_t=None, rng=np.random):
    seqs = e["targets"]
    if not seqs:
        return None
    if len(seqs) > model.K:
        sel = rng.choice(len(seqs), model.K, replace=False); seqs = [seqs[i] for i in sel]
    if max_t:
        seqs = [s for s in seqs if len(s) <= max_t]
        if not seqs:
            return None
    E, t = model.encode(e, device)
    states = [target_states(e, s) for s in seqs]
    M, K = len(seqs), model.K
    with torch.no_grad():
        C = seq_nll(model, E.detach(), t, e, seqs, states, np.repeat(np.arange(M), K), np.tile(np.arange(K), M),
                    device).view(M, K)
    mi, ki = linear_sum_assignment(C.cpu().numpy())
    nll = seq_nll(model, E, t, e, seqs, states, mi, ki, device, eps=eps)
    obj = model.objectness(E)
    y = torch.zeros(K, device=device); y[torch.as_tensor(ki, device=device)] = 1
    bce = F.binary_cross_entropy_with_logits(obj, y, reduction="sum")
    steps = sum(len(seqs[m]) for m in mi)
    return nll.sum(), bce, M, steps


# ---------------------------------------------------------------- decoding
@torch.no_grad()
def decode(model, e, device, beam=16, keep=16, max_steps=400):
    """beam search per query under the grammar; finished decodes kept by total log-prob.
    Returns {cds_key: (best total logp, objectness of that query, # queries, best rank within a query, logsumexp logp)}."""
    if e["N"] == 0 or not len(e["spos"]):
        return {}
    E, t = model.encode(e, device)
    G = GR.Gram(e); nS, nD, N = len(e["spos"]), len(e["dpos"]), e["N"]
    h0, q = model.init_state(E); obj = model.objectness(E)
    L = GR.Locus.__new__(GR.Locus)
    L.chrom, L.strand, L.c0, L.R, L.stops = e["chrom"], e["strand"], e["c0"], e["R"], e["stops"]
    # hypothesis: (query, tokens, h, logp, mode, x, p, first, single)
    hyps = [(k, [], h0[k], 0.0, 0, 0, 0, True, False) for k in range(model.K)]
    fin = {}
    nfin = np.zeros(model.K, np.int64)
    for _ in range(max_steps):
        if not hyps:
            break
        rows, masks = [], []
        for (k, toks, h, lp, mode, x, p, first, single) in hyps:
            if mode == 0:
                rows.append((0, 0, 0, None, -1)); masks.append((0, nS, False))
            elif mode == 1:
                qq = G.open_stop(x, p); lo, hi = G.donor_range(x, qq)
                rows.append((1, x, p, qq, toks[-1])); masks.append((lo, hi, qq is not None and (single or not first)))
            else:
                d = int(G.dpos[toks[-1] - nS]); lo, hi = G.acceptor_range(d)
                rows.append((2, x, p, None, toks[-1])); masks.append((lo, hi, False))
        pf, ef = model.step_feats(e, t, rows, device)
        pair, endx = model.pair_terms(pf, ef)
        H = torch.stack([hh[2] for hh in hyps]); Q = q[torch.tensor([hh[0] for hh in hyps], device=device)]
        prev = torch.tensor([r[4] for r in rows], device=device)
        lg = model.logits(E, H, Q, prev, pair, endx)
        mk = build_masks([(0, 0, 0, None, 0, a, b, c) for a, b, c in masks], N, device)
        lsm = torch.log_softmax(lg.masked_fill(mk, float("-inf")), 1)
        tv, ti = torch.topk(lsm, min(beam, N + 1), 1)
        tv, ti = tv.cpu().numpy(), ti.cpu().numpy()
        cand = {}
        for i, hh in enumerate(hyps):
            k, toks, h, lp, mode, x, p, first, single = hh
            for v, j in zip(tv[i], ti[i]):
                if not np.isfinite(v):
                    continue
                if j == N:
                    steps = [(int(G.dpos[toks[2 * m + 1] - nS]), int(G.apos[toks[2 * m + 2] - nS - nD]))
                             for m in range((len(toks) - 1) // 2)]
                    key = L.steps_to_cds(int(G.spos[toks[0]]), steps)
                    if key is not None:
                        f = fin.setdefault(k, [])
                        f.append((lp + v, key))
                else:
                    cand.setdefault(k, []).append((lp + v, i, int(j)))
        new = []
        for k, cl in cand.items():
            cl.sort(key=lambda z: -z[0])
            for lpv, i, j in cl[:beam]:
                hk, toks, h, lp, mode, x, p, first, single = hyps[i]
                if mode == 0:
                    new.append([hk, [j], h, lpv, 1, int(G.spos[j]), 0, True, bool(e["sfeat"][j, 5] > 0), j])
                elif mode == 1:
                    new.append([hk, toks + [j], h, lpv, 2, x, p, first, single, j])
                else:
                    d = int(G.dpos[toks[-1] - nS]); a = int(G.apos[j - nS - nD])
                    new.append([hk, toks + [j], h, lpv, 1, a + 1, (p + d - x) % 3, False, single, j])
        if not new:
            break
        idx = torch.tensor([z[9] for z in new], device=device)
        Hp = torch.stack([z[2] for z in new]); Qn = q[torch.tensor([z[0] for z in new], device=device)]
        Hn = model.gru(torch.cat([E[idx], Qn], 1), Hp)
        hyps = [(z[0], z[1], Hn[i], z[3], z[4], z[5], z[6], z[7], z[8]) for i, z in enumerate(new)]
    out = {}
    for k, f in fin.items():
        f.sort(key=lambda z: -z[0])
        for r, (lp, key) in enumerate(f[:keep]):
            if key not in out:
                out[key] = [lp, float(obj[k]), 0, r, lp]
            o = out[key]
            if lp > o[0]:
                o[0], o[1] = lp, float(obj[k])
            o[2] += 1; o[3] = min(o[3], r); o[4] = np.logaddexp(o[4], lp) if o[2] > 1 else lp
    return {k: tuple(v) for k, v in out.items()}   # (best logp, its query objectness, # queries, best rank in a query, logsumexp)
