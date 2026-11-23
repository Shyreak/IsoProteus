"""Intron-chain set decoder over the candidate splice sites.

The model has three parts:
  - set pointer: site encoder (MLP + 2-layer transformer over [score, type one-hot, position encoding, SpliceAI-10k
    trunk]), K = 48 learnable queries with attention pooling -> initial GRU state and objectness logit,
    autoregressive pointer with the query injected at every step, STOP logit, hard masks (valid_mask);
  - pair term: explicit pair term on the pointer logits, MLP of pair features of (previous site, candidate)
    + bilinear(E_prev, E_j) / sqrt(d);
  - encoder inputs (the s1_* modules): zero-initialised additive inputs from the base long-context encoder: site term
    s1_site([site logits / 10, layer-normed embedding]) and, on intron steps, pair term
    s1_pair([J / 10, lsm J / 10, W / 10, lsm W / 10, far]) with W = usage(i) + J + usage(j).
with_s1=False builds the pretrained chain decoder alone (set pointer + pair term, trained with scheduled sampling);
with_s1=True loads it non-strictly and adds the encoder-input terms (the fine-tuned final decoder).
ex["_ev_keep"] = 0 switches the encoder inputs off for a locus (training-time input dropout).
Only the methods used by training (Hungarian-matched teacher-forced cost, scheduled-sampling NLL) and decoding
(beam_all) are implemented.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_util

from isoproteus.constants import MAX_INTRON, MIN_EXON, MIN_INTRON

TRUNK_DIM = 32
LEN_BINS = np.array([50, 100, 200, 500, 1000, 2000, 5000, 20000, 100000], dtype=np.float32)
PF_DIM = 8 + len(LEN_BINS) + 1
N_SITE, N_PAIR = 4, 5                                                                          # encoder-input site / pair features


def posenc(pos, R, dim=16):
    x = pos / max(1, R)
    out = np.zeros(dim, np.float32)
    for i in range(dim // 2):
        w = 1.0 / (10000 ** (2 * i / dim))
        out[2 * i] = np.sin(x * w * 1000)
        out[2 * i + 1] = np.cos(x * w * 1000)
    return out


def valid_mask(ex, chosen):
    """chosen = site indices so far -> (site mask (N,), STOP allowed). Even step: a left site (type 0) at least
    MIN_EXON + 1 after the previous right site; odd step: a right site (type 1) closing an intron of valid length."""
    pos = ex["site_pos"]; typ = ex["site_type"]; n = len(chosen)
    if n % 2 == 0:
        m = (typ == 0) if n == 0 else (typ == 0) & (pos >= pos[chosen[-1]] + 1 + MIN_EXON)
        stop_ok = n >= 2
    else:
        il = pos - pos[chosen[-1]]
        m = (typ == 1) & (il >= MIN_INTRON) & (il <= MAX_INTRON)
        stop_ok = False
    return m, stop_ok


def build_chain_batch(ex):
    """Teacher-forced step tensors for all truth chains of a locus:
    targets / loss_active / gru_active (M, L), block (M, L, N + 1) (True = blocked), prev (M, L) site fed before t."""
    N = len(ex["site_pos"]); chains = ex["chains_idx"]; M = len(chains)
    L = max(len(seq) + 1 for seq in chains)
    targets = np.full((M, L), N, dtype=np.int64)
    loss_active = np.zeros((M, L), dtype=bool); gru_active = np.zeros((M, L), dtype=bool)
    block = np.ones((M, L, N + 1), dtype=bool)
    for m, seq in enumerate(chains):
        tg = list(seq) + [N]; chosen = []
        for t, tgt in enumerate(tg):
            sm, stop_ok = valid_mask(ex, chosen)
            if t == len(seq):
                stop_ok = True
            block[m, t, :N] = ~sm; block[m, t, N] = not stop_ok
            targets[m, t] = tgt; loss_active[m, t] = True
            if tgt < N:
                gru_active[m, t] = True; chosen.append(int(tgt))
        for t in range(len(tg), L):                 # padded steps: keep STOP open (no all-masked row)
            block[m, t, N] = False; targets[m, t] = N
    prev = np.full((M, L), -1, dtype=np.int64)
    prev[:, 1:] = targets[:, :-1]
    prev[prev >= N] = -1
    return {"M": M, "L": L, "N": N, "targets": torch.from_numpy(targets), "loss_active": torch.from_numpy(loss_active),
            "gru_active": torch.from_numpy(gru_active), "block": torch.from_numpy(block), "prev": torch.from_numpy(prev)}


class ChainDecoder(nn.Module):
    MEM_BUDGET_ELEMS = 7e8          # chunk size of the batched teacher-forced cost
    CKPT_THRESHOLD = 6e8            # activation elements above which the step loop is gradient-checkpointed

    def __init__(self, d_model=256, pe_dim=16, K=48, n_layers=2, nhead=8, trunk_dim=TRUNK_DIM, dropout=0.15,
                 emb_dim=256, with_s1=True):
        super().__init__()
        self.d_model = d_model; self.pe_dim = pe_dim; self.K = K; self.trunk_dim = trunk_dim
        # --- set pointer (construction order matters: it fixes the random initialisation)
        self.site_in = nn.Sequential(nn.Linear(1 + 2 + pe_dim + trunk_dim, d_model), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(d_model, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead=nhead, dim_feedforward=2 * d_model, batch_first=True,
                                           dropout=dropout)
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.query = nn.Parameter(torch.randn(K, d_model) * 0.02)
        self.qa_s = nn.Linear(d_model, d_model, bias=False)
        self.qa_h = nn.Linear(d_model, d_model, bias=False)
        self.qa_v = nn.Linear(d_model, 1, bias=False)
        self.q_to_h = nn.Linear(d_model, d_model)
        self.obj = nn.Linear(d_model, 1)
        self.gru = nn.GRUCell(2 * d_model, d_model)
        self.qproj = nn.Linear(d_model, d_model, bias=False)
        self.pdrop = nn.Dropout(dropout)
        self.attn_s = nn.Linear(d_model, d_model, bias=False)
        self.attn_h = nn.Linear(d_model, d_model, bias=False)
        self.attn_v = nn.Linear(d_model, 1, bias=False)
        self.stop = nn.Linear(d_model, 1)
        # --- pair term
        self.pair_mlp = nn.Sequential(nn.Linear(PF_DIM, 64), nn.ReLU(), nn.Linear(64, 1))
        self.bilin = nn.Linear(d_model, d_model, bias=False)
        # --- encoder inputs (zero-initialised: the fine-tune starts exactly at the pretrained decoder)
        self.with_s1 = with_s1
        if with_s1:
            self.emb_dim = emb_dim
            self.s1_site = nn.Linear(N_SITE + emb_dim, d_model)
            self.s1_pair = nn.Sequential(nn.Linear(N_PAIR, 32), nn.ReLU(), nn.Linear(32, 1))
            for m in (self.s1_site, self.s1_pair[2]):
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    # ------------------------------------------------------------ per-locus tensors
    def _use_s1(self, ex):
        return self.with_s1 and "s1" in ex and ex.get("_ev_keep", 1.0) > 0

    def locus_tensors(self, ex, device):
        key = "_f2t"
        if key not in ex or ex[key][0].device != device:
            ex[key] = (torch.as_tensor(ex["site_pos"], dtype=torch.float32, device=device),
                       torch.as_tensor(ex["site_score"], dtype=torch.float32, device=device),
                       torch.as_tensor(ex["site_type"], dtype=torch.long, device=device),
                       torch.as_tensor(LEN_BINS, dtype=torch.float32, device=device), float(ex["R"]))
        return ex[key]

    def s1_tensors(self, ex, device):
        key = "_s1t"
        if key in ex and ex[key][0].device == device:
            return ex[key]
        f = ex["s1"]; N = len(ex["site_pos"])
        site = torch.as_tensor(f["site"], dtype=torch.float32, device=device)
        emb = F.layer_norm(torch.as_tensor(f["emb"].astype(np.float32), device=device), (self.emb_dim,))
        S = torch.cat([site / 10.0, emb], 1)
        Pm = torch.zeros(N, N, N_PAIR, dtype=torch.float32)
        ip = f["ipair"]
        if len(ip):
            i, j = ip[:, 0].astype(np.int64), ip[:, 1].astype(np.int64)
            Jv = np.clip(ip[:, 2].astype(np.float64), -30, 30)
            u = f["site"][:, 0].astype(np.float64)
            Wv = np.clip(u[i] + Jv + u[j], -60, 60)

            def lsm(v):                            # log-softmax over the right partners of each left site i
                mx = np.full(N, -np.inf); np.maximum.at(mx, i, v)
                z = np.zeros(N); np.add.at(z, i, np.exp(v - mx[i]))
                return v - mx[i] - np.log(z[i])
            feats = np.stack([Jv / 10, np.maximum(lsm(Jv), -30) / 10, Wv / 10, np.maximum(lsm(Wv), -30) / 10, ip[:, 3]], 1)
            Pm[torch.as_tensor(i), torch.as_tensor(j)] = torch.as_tensor(feats, dtype=torch.float32)
        ex[key] = (S, Pm.to(device))
        return ex[key]

    def embed_sites(self, ex, device):
        N = len(ex["site_pos"])
        if N == 0:
            return torch.zeros(0, self.d_model, device=device)
        pe = np.stack([posenc(p, ex["R"], self.pe_dim) for p in ex["site_pos"]])
        typ = np.zeros((N, 2), np.float32); typ[np.arange(N), ex["site_type"]] = 1.0
        trunk = ex.get("site_trunk")
        if trunk is None or len(trunk) != N:
            trunk = np.zeros((N, self.trunk_dim), np.float32)
        feat = np.concatenate([ex["site_score"][:, None], typ, pe, trunk], axis=1).astype(np.float32)
        h = self.site_in(torch.from_numpy(feat).to(device))
        if self._use_s1(ex):
            h = h + self.s1_site(self.s1_tensors(ex, device)[0])
        return self.enc(h.unsqueeze(0)).squeeze(0)

    def query_init(self, E):
        q = self.query
        if E.shape[0] == 0:
            pooled = torch.zeros_like(q)
        else:
            s = self.qa_v(torch.tanh(self.qa_s(E)[None, :, :] + self.qa_h(q)[:, None, :])).squeeze(-1)
            pooled = torch.softmax(s, dim=1) @ E
        return self.q_to_h(q + pooled), self.obj(pooled).squeeze(-1)

    def pair_logit(self, E, ex, prev_idx, device):
        """(B, N) additive pair logit for previous sites prev_idx (B,), zero where prev < 0."""
        pos, sc, typ, bins, R = self.locus_tensors(ex, device)
        N = E.shape[0]; B = prev_idx.shape[0]
        valid = prev_idx >= 0
        p = prev_idx.clamp(min=0)
        d = pos.unsqueeze(0) - pos[p].unsqueeze(1)
        sp = sc[p].unsqueeze(1).expand(B, N); sj = sc.unsqueeze(0).expand(B, N)
        cont = torch.stack([d / R, torch.log1p(d.clamp(min=0)) / 10.0, torch.log1p((-d).clamp(min=0)) / 10.0,
                            sp, sj, sp * sj, ((d >= MIN_INTRON) & (d <= MAX_INTRON)).float(), (d >= MIN_EXON).float()], -1)
        onehot = F.one_hot(torch.bucketize(d.abs(), bins), num_classes=len(LEN_BINS) + 1).float()
        lg = self.pair_mlp(torch.cat([cont, onehot], -1)).squeeze(-1)
        lg = lg + (self.bilin(E[p]) @ E.t()) / (self.d_model ** 0.5)
        lg = torch.where(valid.unsqueeze(1), lg, torch.zeros_like(lg))
        if not self._use_s1(ex):
            return lg
        _, Pm = self.s1_tensors(ex, device)
        x = Pm[p]
        v = self.s1_pair(x).squeeze(-1)
        v = torch.where(x.abs().sum(-1) > 0, v, torch.zeros_like(v))       # non-intron pairs / exon steps: no term
        return lg + torch.where(valid.unsqueeze(1), v, torch.zeros_like(v))

    def step_logits_pair(self, E, ex, h, q, prev_idx, device):
        comb = self.pdrop(h + self.qproj(q))
        a = self.attn_v(torch.tanh(self.attn_s(E)[None, :, :] + self.attn_h(comb)[:, None, :])).squeeze(-1)
        a = a + self.pair_logit(E, ex, prev_idx, device)
        return torch.cat([a, self.stop(comb).squeeze(-1)[:, None]], dim=1)

    # ------------------------------------------------------------ training: teacher-forced cost matrix
    def _chunk_nll(self, E, ex, h0, q, targets, loss_active, gru_active, block, prev, device, use_ckpt):
        N = E.shape[0]; K = h0.shape[0]; d = self.d_model
        Mn, L = targets.shape
        targets, loss_active, gru_active, block, prev = (t.to(device) for t in (targets, loss_active, gru_active, block, prev))
        h = h0.unsqueeze(0).expand(Mn, K, d).reshape(Mn * K, d).contiguous()
        q_b = q.unsqueeze(0).expand(Mn, K, d).reshape(Mn * K, d)
        Es = self.attn_s(E)

        def step_body(h, t):
            comb = self.pdrop(h + self.qproj(q_b))
            a = self.attn_v(torch.tanh(Es[None, :, :] + self.attn_h(comb)[:, None, :])).squeeze(-1)
            pl = self.pair_logit(E, ex, prev[:, t], device)                 # per chain (M, N), broadcast over K
            a = a + pl.unsqueeze(1).expand(Mn, K, N).reshape(Mn * K, N)
            logits = torch.cat([a, self.stop(comb).squeeze(-1)[:, None]], dim=1)
            mask_t = block[:, t, :].unsqueeze(1).expand(Mn, K, N + 1).reshape(Mn * K, N + 1)
            logp = F.log_softmax(logits.masked_fill(mask_t, float("-inf")), dim=1)
            tt = targets[:, t].unsqueeze(1).expand(Mn, K).reshape(Mn * K)
            step_nll = -logp.gather(1, tt.view(-1, 1)).squeeze(1).view(Mn, K)
            act = loss_active[:, t].unsqueeze(1).expand(Mn, K)
            step_nll = torch.where(act, step_nll, torch.zeros_like(step_nll))
            E_sel = E[targets[:, t].clamp(max=max(0, N - 1))]
            inp = torch.cat([E_sel.unsqueeze(1).expand(Mn, K, d), q.unsqueeze(0).expand(Mn, K, d)], dim=2).reshape(Mn * K, 2 * d)
            h_new = self.gru(inp, h)
            gact = gru_active[:, t].unsqueeze(1).expand(Mn, K).reshape(Mn * K, 1)
            return step_nll, torch.where(gact, h_new, h)

        nll = torch.zeros(Mn, K, device=device)
        for t in range(L):
            step_nll, h = ckpt_util.checkpoint(step_body, h, t, use_reentrant=False) if use_ckpt else step_body(h, t)
            nll = nll + step_nll
        return nll

    def chains_nll_batched(self, E, h0, q, batch, device, rows=None, ex=None):
        """(M, K) teacher-forced NLL of every truth chain under every query, length-bucketed."""
        N = E.shape[0]
        targets, loss_active, gru_active, block, prev = (batch[k] for k in ("targets", "loss_active", "gru_active", "block", "prev"))
        if rows is not None:
            ridx = torch.as_tensor(rows, dtype=torch.long)
            targets, loss_active, gru_active, block, prev = (t[ridx] for t in (targets, loss_active, gru_active, block, prev))
        Mn = targets.shape[0]; K = h0.shape[0]; d = self.d_model
        Trow = loss_active.sum(dim=1); order = torch.argsort(Trow)
        use_ckpt = torch.is_grad_enabled() and (float(Trow.sum().item()) * K * (N + 1) * d > self.CKPT_THRESHOLD)
        C = torch.empty(Mn, K, device=device)
        i = 0
        while i < Mn:
            j = i
            while j < Mn:
                Lc = int(Trow[order[j]].item())
                if j > i and (j - i + 1) * K * (N + 1) * d * Lc > self.MEM_BUDGET_ELEMS:
                    break
                j += 1
            ridx = order[i:j]; Lc = int(Trow[order[j - 1]].item())
            C[ridx] = self._chunk_nll(E, ex, h0, q, targets[ridx, :Lc], loss_active[ridx, :Lc], gru_active[ridx, :Lc],
                                      block[ridx][:, :Lc, :], prev[ridx][:, :Lc], device, use_ckpt)
            i = j
        return C

    # ------------------------------------------------------------ training: scheduled sampling on matched pairs
    def matched_ss_nll(self, E, ex, h0, matched_chains, q_idx, eps, device, sample=False):
        """Summed NLL of the matched (chain, query) pairs; with probability eps the GRU is fed the model's own argmax
        site (target stays the true site); if the true site becomes invalid, STOP is supervised and the chain ends."""
        N = E.shape[0]; Mn = len(matched_chains)
        if Mn == 0:
            return torch.zeros((), device=device)
        h = h0[q_idx]; q = self.query[q_idx]
        targets = [[int(s) for s in ch] + [N] for ch in matched_chains]
        seqlen = [len(ch) for ch in matched_chains]
        L = max(len(t) for t in targets)
        chosen = [[] for _ in range(Mn)]; alive = [True] * Mn
        nll = torch.zeros(Mn, device=device)
        for t in range(L):
            block = np.ones((Mn, N + 1), dtype=bool); sup = np.full(Mn, N, dtype=np.int64)
            active = np.zeros(Mn, dtype=bool); prev_np = np.full(Mn, -1, dtype=np.int64)
            for m in range(Mn):
                if not alive[m] or t >= len(targets[m]):
                    continue
                active[m] = True
                if chosen[m]:
                    prev_np[m] = chosen[m][-1]
                sm, stop_ok = valid_mask(ex, chosen[m])
                if t == seqlen[m]:
                    stop_ok = True
                block[m, :N] = ~sm; block[m, N] = not stop_ok
                tgt = targets[m][t]
                if tgt < N:
                    if sm[tgt]:
                        sup[m] = tgt
                    else:
                        sup[m] = N; block[m, N] = False
            if not active.any():
                break
            logits = self.step_logits_pair(E, ex, h, q, torch.from_numpy(prev_np).to(device), device)
            logits = logits.masked_fill(torch.from_numpy(block).to(device), float("-inf"))
            logp = F.log_softmax(logits, dim=1)
            step_nll = -logp.gather(1, torch.from_numpy(sup).to(device).view(-1, 1)).squeeze(1)
            nll = nll + torch.where(torch.from_numpy(active).to(device), step_nll, torch.zeros_like(step_nll))
            site_logits = logits[:, :N]
            if sample:
                gum = -torch.log(-torch.log(torch.rand_like(site_logits).clamp_min(1e-12)).clamp_min(1e-12))
                own_pick = (site_logits + gum).argmax(dim=1)
            else:
                own_pick = site_logits.argmax(dim=1)
            feed_idx = torch.zeros(Mn, dtype=torch.long, device=device); do_step = np.zeros(Mn, dtype=bool)
            for m in range(Mn):
                if not active[m]:
                    continue
                if sup[m] == N:
                    alive[m] = False
                    continue
                do_step[m] = True
                fi = int(own_pick[m].item()) if (np.random.rand() < eps) else int(sup[m])
                feed_idx[m] = fi; chosen[m].append(fi)
            if do_step.any():
                h_new = self.gru(torch.cat([E[feed_idx], q], dim=1), h)
                h = torch.where(torch.from_numpy(do_step).to(device).unsqueeze(1), h_new, h)
        return nll.sum()


@torch.no_grad()
def beam_all(dec, E, ex, h, q, beam=128, max_steps=80):
    """Beam search for one query; returns ALL finished chains {site-index tuple: (mean lp per step, total lp, steps)}
    (standard expansion / pruning, without a final cut to the top `beam` finished chains)."""
    N = E.shape[0]; dev = E.device; qk = q[None, :]
    beams = [([], h, 0.0, 0)]; finished = {}
    for _ in range(max_steps):
        if not beams:
            break
        H = torch.stack([b[1] for b in beams], 0)
        prev_t = torch.as_tensor([(b[0][-1] if b[0] else -1) for b in beams], dtype=torch.long, device=dev)
        logits = dec.step_logits_pair(E, ex, H, qk.expand(len(beams), -1), prev_t, dev)
        cont = []
        for bi, (chosen, hb, slp, nst) in enumerate(beams):
            sm, stop_ok = valid_mask(ex, chosen)
            mask = torch.zeros(N + 1, dtype=torch.bool, device=dev)
            mask[:N] = torch.from_numpy(~sm).to(dev); mask[N] = not stop_ok
            lg = logits[bi].masked_fill(mask, float("-inf"))
            if torch.isinf(lg).all():
                continue
            lsm = torch.log_softmax(lg, dim=0)
            topv, topi = torch.topk(lsm, min(beam, int((~mask).sum().item())))
            for v, idx in zip(topv.tolist(), topi.tolist()):
                if idx == N:
                    if len(chosen) >= 2:
                        finished[tuple(chosen)] = ((slp + v) / max(1, nst + 1), slp + v, nst + 1)
                else:
                    cont.append((chosen + [idx], hb, slp + v, nst + 1, idx))
        if not cont:
            break
        cont.sort(key=lambda z: z[2], reverse=True)
        cont = cont[:beam]
        idxs = torch.tensor([z[4] for z in cont], device=dev)
        Hnew = dec.gru(torch.cat([E[idxs], qk.expand(len(cont), -1)], dim=1), torch.stack([z[1] for z in cont], 0))
        beams = [(cont[j][0], Hnew[j], cont[j][2], cont[j][3]) for j in range(len(cont))]
    return finished


def to_chain(ex, chosen):
    sp = ex["site_pos"]
    return tuple((int(sp[chosen[2 * k]]), int(sp[chosen[2 * k + 1]])) for k in range(len(chosen) // 2))


def load(ckpt, device="cpu", init_from_pretrained=False):
    """Final decoder (with_s1) from a checkpoint; init_from_pretrained loads a pretrained chain decoder checkpoint and
    leaves the encoder-input terms zero-initialised."""
    m = ChainDecoder()
    sd = torch.load(ckpt, map_location=device)
    missing, unexpected = m.load_state_dict(sd, strict=not init_from_pretrained)
    if init_from_pretrained:
        assert all(k.startswith("s1_") for k in missing) and not unexpected, (missing, unexpected)
    return m.to(device)
