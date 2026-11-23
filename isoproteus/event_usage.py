"""Event-usage head: which of the competing candidate introns at a splice site is used, from sequence.
The head is trained on the features of the usage fine-tuned encoder; its per-intron scores give chain features for the
ranker.

For every candidate site, its candidate introns (the encoder's ipair) compete: a left site's introns differ in the right
end, a right site's introns in the left end. The head scores every candidate intron, s(i, j), trained so that the
softmax of s over each site's competing introns matches the GTEx read shares (soft cross-entropy) for sites whose
competing introns have >= MIN_READS reads in total. GTEx reads are training labels only; at inference reads are 0.
Input: per site the usage-encoder embedding (layer-normed) + 4 site logits / 10 + side, MLP (128-d); per intron
[r_i, r_j, r_i * r_j, J / 10, far, log length / 10, (J - max J left group) / 10, (J - max J right group) / 10,
log #partners left / 5, right / 5, clip(J) / 30], MLP -> s. Train chr1-20 except chr19, validation chr19.
"""
import time

import numpy as np
import torch
import torch.nn as nn

MIN_READS = 10
MAX_PAIRS = 400_000            # candidate introns per batch chunk (a locus is never split)
EPOCHS, LR = 8, 1e-3
COLS = ["eu_don_min", "eu_acc_min", "eu_min", "eu_mean", "eu_sum", "eu_5p", "eu_3p", "eu_n_low", "eu_s_min", "eu_s_mean"]
LOW = float(np.log(0.1))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ inputs
def load_junction_reads(path, chrom):
    """{(strand, start, end): reads} from the GTEx Snaptron junction table (tabix)."""
    import pysam
    tb = pysam.TabixFile(path); cov = {}
    for r in tb.fetch(chrom):
        f = r.split("\t")
        cov[(f[5], int(f[2]), int(f[3]))] = float(f[13])
    return cov


def build_inputs(wd, chrom, junction_reads=None):
    """Sites and candidate introns of a chromosome from the usage-encoder features -> eud_<chrom>.
    junction_reads: {(strand, a, b): reads} (training labels) or None (inference: reads = 0)."""
    from isoproteus.io import load_loci
    loci = load_loci(wd, chrom, with_usage=True, keep_empty=True)
    emb, sfeat, soff, apos = [], [], [0], []
    li_, ii, jj, Jv, far, ll, rd = [], [], [], [], [], [], []
    for li, ex in enumerate(loci):
        n0 = soff[-1]; N = len(ex["site_pos"])
        if N:
            f = ex["s1"]; t = np.asarray(ex["site_type"])
            emb.append(np.asarray(f["emb"], np.float16)); apos.append(np.asarray(ex["site_pos"], np.int64) + int(ex["c0"]))
            sfeat.append(np.hstack([np.asarray(f["site"], np.float32) / 10.0, (t == 0)[:, None], (t == 1)[:, None]]).astype(np.float32))
            ip = f["ipair"]
            if len(ip):
                i = ip[:, 0].astype(np.int64); j = ip[:, 1].astype(np.int64)
                pos = np.asarray(ex["site_pos"], np.int64); c0 = int(ex["c0"]); s = ex["strand"]
                a, b = pos[i] + c0, pos[j] + c0
                li_.append(np.full(len(i), li, np.int32)); ii.append(i + n0); jj.append(j + n0)
                Jv.append(ip[:, 2].astype(np.float32)); far.append(ip[:, 3].astype(np.float32))
                ll.append(np.log(np.maximum(b - a, 1)).astype(np.float32))
                if junction_reads is not None:
                    rd.append(np.array([junction_reads.get((s, int(x), int(y)), 0.0) for x, y in zip(a, b)], np.float32))
        soff.append(n0 + N)
    cat = lambda v, dt: np.concatenate(v).astype(dt) if v else np.zeros(0, dt)   # noqa: E731
    d = {"apos": np.concatenate(apos), "emb": np.vstack(emb), "sfeat": np.vstack(sfeat), "soff": np.array(soff, np.int64),
         "li": cat(li_, np.int32), "i": cat(ii, np.int64), "j": cat(jj, np.int64), "J": cat(Jv, np.float32),
         "far": cat(far, np.float32), "loglen": cat(ll, np.float32)}
    d["reads"] = cat(rd, np.float32) if junction_reads is not None else np.zeros(len(d["i"]), np.float32)
    wd.save(d, "eud", chrom)
    return d


# ------------------------------------------------------------------ model
def chunks(d):
    """Contiguous locus ranges with at most MAX_PAIRS candidate introns (a locus is never split)."""
    nl = len(d["soff"]) - 1
    pb = np.searchsorted(d["li"], np.arange(nl + 1))
    out, l0 = [], 0
    while l0 < nl:
        l1 = l0 + 1
        while l1 < nl and pb[l1 + 1] - pb[l0] <= MAX_PAIRS:
            l1 += 1
        out.append((l0, l1, pb[l0], pb[l1])); l0 = l1
    return out


def seg_max(x, g, G):
    return torch.full((G,), -1e30, device=x.device).scatter_reduce(0, g, x, "amax", include_self=True)


def seg_lsm(s, g, G):
    m = seg_max(s, g, G)
    z = torch.zeros(G, device=s.device).index_add(0, g, torch.exp(s - m[g]))
    return s - m[g] - torch.log(z[g])


class EU(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.ln = nn.LayerNorm(256)
        self.site = nn.Sequential(nn.Linear(262, 256), nn.GELU(), nn.Linear(256, d))
        self.pair = nn.Sequential(nn.Linear(3 * d + 8, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, emb, sfeat, i, j, pf):
        r = self.site(torch.cat([self.ln(emb), sfeat], 1))
        ri, rj = r[i], r[j]
        return self.pair(torch.cat([ri, rj, ri * rj, pf], 1)).squeeze(1)


def batch(d, ch, dev):
    l0, l1, p0, p1 = ch
    s0, s1 = d["soff"][l0], d["soff"][l1]
    S = int(s1 - s0)
    i = torch.as_tensor(d["i"][p0:p1] - s0, device=dev); j = torch.as_tensor(d["j"][p0:p1] - s0, device=dev)
    Jv = torch.as_tensor(d["J"][p0:p1], device=dev)
    Jl = Jv - seg_max(Jv, i, S)[i]; Jr = Jv - seg_max(Jv, j, S)[j]
    one = torch.ones_like(Jv)
    nl = torch.zeros(S, device=dev).index_add(0, i, one)[i]; nr = torch.zeros(S, device=dev).index_add(0, j, one)[j]
    pf = torch.stack([Jv / 10, torch.as_tensor(d["far"][p0:p1], device=dev), torch.as_tensor(d["loglen"][p0:p1], device=dev) / 10,
                      Jl / 10, Jr / 10, torch.log(nl) / 5, torch.log(nr) / 5, torch.clamp(Jv, -30, 30) / 30], 1)
    emb = torch.as_tensor(d["emb"][s0:s1].astype(np.float32), device=dev)
    sf = torch.as_tensor(d["sfeat"][s0:s1], device=dev)
    rd = torch.as_tensor(d["reads"][p0:p1], device=dev)
    return emb, sf, i, j, pf, rd, S, Jv


def group_loss(s, rd, g, S):
    tot = torch.zeros(S, device=s.device).index_add(0, g, rd)
    ok = tot >= MIN_READS
    lp = seg_lsm(s, g, S)
    t = rd / tot[g].clamp(min=1)
    per = torch.zeros(S, device=s.device).index_add(0, g, -t * lp)
    return per[ok].sum(), int(ok.sum())


def run(model, data, dev, opt=None):
    tl, tn = 0.0, 0
    for d in data:
        order = np.random.permutation(len(d["_ch"])) if opt else range(len(d["_ch"]))
        for k in order:
            emb, sf, i, j, pf, rd, S, _ = batch(d, d["_ch"][k], dev)
            with torch.set_grad_enabled(opt is not None):
                s = model(emb, sf, i, j, pf)
                la, na = group_loss(s, rd, i, S); lb, nb = group_loss(s, rd, j, S)
                n = na + nb
                if n == 0:
                    continue
                loss = (la + lb) / n
            if opt:
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tl += float((la + lb).detach()); tn += n
    return tl / max(1, tn)


@torch.no_grad()
def evaluate(model, d, dev):
    """chr19 report: groups with >= 20 reads and >= 2 read-supported introns: top-1 and pairwise, model vs encoder J."""
    res = {"model": [0, 0, 0, 0], "J": [0, 0, 0, 0]}
    for ch in d["_ch"]:
        emb, sf, i, j, pf, rd, S, Jv = batch(d, ch, dev)
        s = model(emb, sf, i, j, pf)
        for g in (i, j):
            gi = g.cpu().numpy(); r = rd.cpu().numpy()
            o = np.argsort(gi, kind="stable"); b = np.r_[0, np.flatnonzero(np.diff(gi[o])) + 1, len(o)]
            for name, sc in (("model", s.cpu().numpy()), ("J", Jv.cpu().numpy())):
                for a0, a1 in zip(b[:-1], b[1:]):
                    q = o[a0:a1]; rr = r[q]
                    if rr.sum() < 20 or (rr > 0).sum() < 2:
                        continue
                    top = q[np.argmax(rr)]
                    res[name][0] += int(np.argmax(sc[q]) == np.argmax(rr)); res[name][1] += 1
                    comp = q[rr < 0.5 * r[top]]
                    res[name][2] += int((sc[top] > sc[comp]).sum()); res[name][3] += len(comp)
    return {k: {"top1": v[0] / max(1, v[1]), "groups": v[1], "pairwise": v[2] / max(1, v[3]), "pairs": v[3]} for k, v in res.items()}


def train(train_data, val_data, out_path, epochs=EPOCHS, lr=LR, dev=None):
    """train_data: list of eud dicts (training chromosomes), val_data: eud dict (chr19). Writes the best-val weights."""
    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0); np.random.seed(0)
    for d in train_data + [val_data]:
        d["_ch"] = chunks(d)
    log(f"train {sum(len(d['i']) for d in train_data):,} candidate introns, val {len(val_data['i']):,}")
    model = EU().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, hist = 1e9, []
    for ep in range(epochs):
        model.train(); tl = run(model, train_data, dev, opt); sched.step()
        model.eval(); vl = run(model, [val_data], dev)
        hist.append([tl, vl]); log(f"epoch {ep}: train {tl:.4f}  val {vl:.4f}")
        if vl < best:
            best = vl; torch.save(model.state_dict(), out_path)
    model.load_state_dict(torch.load(out_path)); model.eval()
    ev = evaluate(model, val_data, dev)
    log("validation:", ev)
    return {"hist": hist, "best_val": best, "val": ev}


@torch.no_grad()
def pair_scores(model, d, dev):
    """Per candidate intron: score s, log-share among its left site's introns (lpl) and right site's (lpr)."""
    s_all, l_all, r_all = (np.zeros(len(d["i"]), np.float32) for _ in range(3))
    for ch in chunks(d):
        emb, sf, i, j, pf, rd, S, _ = batch(d, ch, dev)
        s = model(emb, sf, i, j, pf)
        p0, p1 = ch[2], ch[3]
        s_all[p0:p1] = s.cpu().numpy()
        l_all[p0:p1] = seg_lsm(s, i, S).cpu().numpy(); r_all[p0:p1] = seg_lsm(s, j, S).cpu().numpy()
    return s_all, l_all, r_all


def load_model(ckpt, dev):
    m = EU().to(dev); m.load_state_dict(torch.load(ckpt, map_location=dev)); return m.eval()


def score_pairs(wd, chrom, ckpt, device=None):
    """eud_<chrom> -> eupair_<chrom> {idx: {(locus, left genomic, right genomic): q}, s, lpl, lpr}."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(ckpt, dev); d = wd.load("eud", chrom)
    s, lpl, lpr = pair_scores(model, d, dev)
    los = np.repeat(np.arange(len(d["soff"]) - 1), np.diff(d["soff"]))
    idx = {(int(li), int(x), int(y)): q for q, (li, x, y) in enumerate(zip(los[d["i"]], d["apos"][d["i"]], d["apos"][d["j"]]))}
    out = {"idx": idx, "s": s, "lpl": lpl, "lpr": lpr}
    wd.save(out, "eupair", chrom)
    return out


def chain_features(eupair, locus, strand, introns):
    """COLS for the (coding) introns of a chain in transcript orientation:
    eu_don_min / eu_acc_min (min log-share at the donor / acceptor), eu_min, eu_mean, eu_sum, eu_5p / eu_3p (5'- / 3'-most
    intron), eu_n_low (introns with share < 0.1), eu_s_min / eu_s_mean (raw score). Missing introns get -20."""
    q = [eupair["idx"].get((locus, a, b)) for a, b in introns]
    l = np.array([eupair["lpl"][v] if v is not None else -20.0 for v in q])
    rr = np.array([eupair["lpr"][v] if v is not None else -20.0 for v in q])
    ss = np.array([eupair["s"][v] if v is not None else -20.0 for v in q]); m = np.minimum(l, rr)
    if strand == "-":
        l, rr, m = rr[::-1], l[::-1], m[::-1]
    return [l.min(), rr.min(), m.min(), ((l + rr) / 2).mean(), ((l + rr) / 2).sum(), m[0], m[-1], (m < LOW).sum(),
            ss.min(), ss.mean()]
