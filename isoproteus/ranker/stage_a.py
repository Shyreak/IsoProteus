"""Stage A: one neural ranker over all CDS candidates of an input window.

Architecture (class Student; the architecture was first trained as a distillation student): the coding-intron candidate
sites of a CDS are tokens (usage-encoder state 256 + 4 site logits / 10 + left / right flag, segment log-length,
junction pair features, learned position), a CLS token carries the row features (features.COLS); 3-layer pre-norm
transformer, d 128, 4 heads. Final system: label head only, BCE on the GENCODE complete-CDS label +
per-window listwise softmax cross-entropy (positives uniform). The teacher / auxiliary heads (h_t, h_aux) are kept as
modules so the released checkpoints load strictly; they are not trained or used.
Training: five chromosome folds over chr1-20; fold f trains on the other folds minus one inner
early-stopping chromosome and predicts fold f (out-of-fold scores for stage B); test chromosomes get the mean of the
five fold models' logits. 6 epochs, AdamW 3e-4 (wd 1e-4), one-cycle (pct_start 0.05), 3,072 CDS per batch, seed 0.
"""
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL, MAXTOK, CHUNK = 128, 160, 3072
FOLDS = [[f"chr{i}" for i in range(1 + f, 21, 5)] for f in range(5)]   # ranker chromosome folds
TEST = ["chr21", "chr22"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Student(nn.Module):
    def __init__(self, n_x, n_aux=1, d=D_MODEL, layers=3, heads=4):
        super().__init__()
        self.emb_ln = nn.LayerNorm(256)
        self.site = nn.Linear(256 + 6, d)
        self.seg = nn.Linear(1, d)
        self.pair = nn.Linear(5, d)
        self.pos = nn.Embedding(MAXTOK, d)
        self.cls = nn.Sequential(nn.Linear(n_x, d), nn.GELU(), nn.Linear(d, d))
        lay = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(lay, layers, enable_nested_tensor=False)
        self.out_ln = nn.LayerNorm(d)
        self.h_gc = nn.Linear(d, 1); self.h_t = nn.Linear(d, 1); self.h_aux = nn.Linear(d, max(1, n_aux))

    def forward(self, tok, seg, pair, mask, x):
        h = self.site(torch.cat([self.emb_ln(tok[..., :256]), tok[..., 256:]], -1)) + self.seg(seg[..., None]) + self.pair(pair)
        L = h.shape[1]
        h = h + self.pos(torch.arange(1, L + 1, device=h.device).clamp(max=MAXTOK - 1))[None]
        c = self.cls(x)[:, None] + self.pos.weight[0][None, None]
        h = self.enc(torch.cat([c, h], 1), src_key_padding_mask=torch.cat([torch.zeros_like(mask[:, :1]), mask], 1))
        z = self.out_ln(h[:, 0])
        return self.h_gc(z)[:, 0], self.h_t(z)[:, 0], self.h_aux(z)


class Data:
    """One chromosome's rows (features.build_rows layout), batched by whole groups (giant groups split into
    CHUNK-row chunks). d["locus"] must be the group id, sorted (rows are group-sorted by construction)."""

    def __init__(self, d, xmu, xsd):
        self.d = d
        self.X = np.nan_to_num((d["X"] - xmu) / xsd).clip(-10, 10).astype(np.float32)
        loc = d["locus"]
        assert (np.diff(loc) >= 0).all()
        b = np.r_[0, np.flatnonzero(np.diff(loc)) + 1, len(loc)]
        self.real_loci = list(zip(b[:-1], b[1:]))
        self.loci = []
        for a0, b0 in self.real_loci:
            self.loci += [(x, min(x + CHUNK, b0)) for x in range(a0, b0, CHUNK)]
        self.emb = torch.from_numpy(d["emb"]); self.sfeat = torch.from_numpy(d["sfeat"])

    def batches(self, max_chains, shuffle, rng):
        order = rng.permutation(len(self.loci)) if shuffle else np.arange(len(self.loci))
        cur, n = [], 0
        for i in order:
            a, b = self.loci[i]
            if cur and n + (b - a) > max_chains:
                yield cur; cur, n = [], 0
            cur.append((a, b)); n += b - a
        if cur:
            yield cur

    def tensors(self, loci, dev):
        d = self.d; off = d["off"]
        rows = np.concatenate([np.arange(a, b) for a, b in loci])
        lens = np.minimum(off[rows + 1] - off[rows], MAXTOK - 1)
        Lm = max(1, int(lens.max())); n = len(rows)
        idx = np.zeros((n, Lm), np.int64); seg = np.zeros((n, Lm), np.float32); mask = np.ones((n, Lm), bool)
        pidx = np.zeros((n, Lm), np.int64); pok = np.zeros((n, Lm), bool)
        for r, (i, l) in enumerate(zip(rows, lens)):
            s0 = off[i]
            idx[r, :l] = d["sites"][s0:s0 + l]; seg[r, :l] = d["seg"][s0:s0 + l]; mask[r, :l] = False
            pidx[r, :l] = s0 // 2 + np.arange(l) // 2; pok[r, :l] = True
        tok = torch.cat([self.emb[torch.from_numpy(idx)].float(), self.sfeat[torch.from_numpy(idx)]], -1)
        pair = torch.from_numpy(d["pair"][np.minimum(pidx, max(0, len(d["pair"]) - 1))] * pok[..., None]) if len(d["pair"]) \
            else torch.zeros((n, Lm, 5))
        grp = np.repeat(np.arange(len(loci)), [b - a for a, b in loci])
        return {"tok": tok.to(dev, non_blocking=True), "seg": torch.from_numpy(seg).to(dev), "pair": pair.to(dev),
                "mask": torch.from_numpy(mask).to(dev), "x": torch.from_numpy(self.X[rows]).to(dev),
                "y": torch.from_numpy(d["y"][rows].astype(np.float32)).to(dev),
                "grp": torch.from_numpy(grp).to(dev), "ng": len(loci), "rows": rows}


def as_bucket_rows(d):
    """Rows file -> stage A input: group by the rows' group field (locus_ids keeps the window index)."""
    if "locus_ids" not in d:
        d["locus_ids"] = d["locus"]; d["locus"] = d["bucket"]
    return d


def group_logsoftmax(s, grp, ng):
    mx = torch.full((ng,), -1e30, device=s.device).scatter_reduce(0, grp, s, "amax")
    e = torch.exp(s - mx[grp])
    z = torch.zeros(ng, device=s.device).index_add(0, grp, e)
    return s - mx[grp] - torch.log(z[grp])


def losses(out, b):
    """Label head: BCE + per-group listwise CE (the teacher / auxiliary heads get no loss)."""
    gc = out[0]
    grp, ng = b["grp"], b["ng"]
    L = {"gc": F.binary_cross_entropy_with_logits(gc, b["y"])}
    npos = torch.zeros(ng, device=gc.device).index_add(0, grp, b["y"])
    lsm = group_logsoftmax(gc, grp, ng)
    has = npos > 0
    L["gc_list"] = -(torch.zeros(ng, device=gc.device).index_add(0, grp, lsm * b["y"])[has] / npos[has]).mean() \
        if has.any() else gc.sum() * 0
    return L["gc"] + L["gc_list"], L


def _autocast(dev):
    # bf16 autocast on CUDA (as in training); on CPU the model runs in fp32 (scores differ at the bf16 level).
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)


@torch.no_grad()
def predict(model, data, dev, max_chains=3072):
    """Label-head logits for every row of data."""
    model.eval()
    res = np.zeros(len(data.d["keys"]), np.float32)
    for loci in data.batches(max_chains, False, None):
        b = data.tensors(loci, dev)
        with _autocast(dev):
            out = model(b["tok"], b["seg"], b["pair"], b["mask"], b["x"])
        res[b["rows"]] = out[0].float().cpu().numpy()
    model.train()
    return res


def val_metric(data, s):
    """Reference CDS in the per-window top 10 (early-stopping criterion)."""
    y, tot = data.d["y"], 0
    for a, b in data.real_loci:
        tot += int(y[a:b][np.argsort(-s[a:b])[:10]].sum())
    return tot


def load_model(ckpt_path, dev):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    m = Student(len(ck["xmu"]), 1).to(dev); m.load_state_dict(ck["model"]); m.eval()
    return m, ck["xmu"], ck["xsd"]


def predict_rows(d, ckpt_paths, dev, max_chains=3072):
    """Mean of the fold models' logits (test chromosomes and new data). Each fold normalises with its own
    training mean / sd."""
    d = as_bucket_rows(d)
    s = np.zeros(len(d["keys"]))
    for p in ckpt_paths:
        m, xmu, xsd = load_model(p, dev)
        s += predict(m, Data(d, xmu, xsd), dev, max_chains) / len(ckpt_paths)
    return s


def predict_chrom(wd, chrom, ckpt_paths, device="cpu"):
    """Stage A scores of a chromosome -> wd scoreA_<chrom>.pkl {keys, score}."""
    dev = torch.device(device)
    d = wd.load("rows", chrom)
    s = predict_rows(d, ckpt_paths, dev)
    out = {"keys": d["keys"], "score": s.astype(np.float32)}
    wd.save(out, "scoreA", chrom)
    return out


def train_fold(raw, tr, va, pred, ckpt_path, dev, epochs=6, lr=3e-4, max_chains=3072, seed=0):
    """Train on chromosomes tr, early-stop on va, return {chrom: logits} for pred."""
    Xall = np.vstack([raw[c]["X"] for c in tr])
    xmu = np.nanmean(Xall, 0); xsd = np.nanstd(Xall, 0) + 1e-6
    del Xall
    data = {c: Data(raw[c], xmu, xsd) for c in set(tr) | {va} | set(pred)}
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = Student(len(xmu), 1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    nb = sum(1 for c in tr for _ in data[c].batches(max_chains, False, None))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=int(epochs * nb * 1.2) + 10, pct_start=0.05)
    best, hist = -1, []
    for ep in range(epochs):
        t0 = time.time(); acc = 0.0; ns = 0
        jobs = [(c, loci) for c in tr for loci in data[c].batches(max_chains, True, rng)]
        for j in rng.permutation(len(jobs)):
            c, loci = jobs[j]; b = data[c].tensors(loci, dev)
            with _autocast(dev):
                out = model(b["tok"], b["seg"], b["pair"], b["mask"], b["x"])
            tot, _ = losses([o.float() for o in out], b)
            opt.zero_grad(set_to_none=True); tot.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); acc += float(tot.detach()); ns += 1
        sv = predict(model, data[va], dev, max_chains)
        vm = val_metric(data[va], sv); hist.append([ep, vm, acc / max(1, ns)])
        log(f"  [{os.path.basename(ckpt_path)}] epoch {ep}: val {va} reference CDS in per-window top 10 = {vm:,}  "
            f"loss {acc / max(1, ns):.4f} [{time.time() - t0:.0f}s]")
        if vm > best:
            best = vm; torch.save({"model": model.state_dict(), "xmu": xmu, "xsd": xsd, "epoch": ep}, ckpt_path)
    model.load_state_dict(torch.load(ckpt_path, weights_only=False)["model"])
    return {c: predict(model, data[c], dev, max_chains) for c in pred}, {"val": va, "best": best, "history": hist}


def train_folds(wd, ckpt_dir, dev, test=TEST, folds=(0, 1, 2, 3, 4), **kw):
    """All folds: fold models rankA_f<f>.pt, out-of-fold scoreA on chr1-20, fold-mean scoreA on test."""
    os.makedirs(ckpt_dir, exist_ok=True)
    allc = [c for Fo in FOLDS for c in Fo] + list(test)
    raw = {c: as_bucket_rows(wd.load("rows", c)) for c in allc}
    log(f"loaded: {sum(len(raw[c]['keys']) for c in allc):,} CDS, {raw[allc[0]]['X'].shape[1]} features")
    info = {}
    test_sum = {c: np.zeros(len(raw[c]["keys"])) for c in test}
    for f in folds:
        Fo = FOLDS[f]; va = FOLDS[(f + 1) % 5][2]
        tr = [c for c in allc if c not in Fo and c != va and c not in test]
        log(f"fold {f}: predict {Fo}, early stop {va}, train {len(tr)} chromosomes")
        out, info[f] = train_fold(raw, tr, va, Fo + list(test), os.path.join(ckpt_dir, f"rankA_f{f}.pt"), dev, **kw)
        for c in Fo:
            wd.save({"keys": raw[c]["keys"], "score": out[c].astype(np.float32)}, "scoreA", c)
        for c in test:
            test_sum[c] += out[c] / len(folds)
    for c in test:
        wd.save({"keys": raw[c]["keys"], "score": test_sum[c].astype(np.float32)}, "scoreA", c)
    with open(os.path.join(ckpt_dir, "rankA_folds.pkl"), "wb") as fh:
        pickle.dump(info, fh)
    return info
