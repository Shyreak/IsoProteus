"""Stage B: protein language model features + gradient-boosted trees on the per-window stage A top TOPN, isotonic
calibration and the probability threshold.

  ESM-2 650M per candidate protein (stop dropped; identical proteins run once): per-residue log-prob of the observed
  residue and the mean last-layer embedding (windows of 1,022 aa, stride 511, for longer proteins).
  Protein features vs the window's stage A top 1 / top 5 (prot_feats) and an embedding head (MLP) trained
  out of fold over the five chromosome folds (fold mean on new data).
  XGBoost (fixed tree hyperparameters PRM, 3 seeds) on [stage A score, stage A rank, 12 protein features, head, head
  percentile]; trained on chr1-20 except chr19; chr19 genes split in halves: half A early stopping, half B calibration.
  Isotonic regression of the stage B margin on half B against the GENCODE label -> P(in GENCODE); threshold = argmax F1
  over a quantile grid on half B (released weights: 0.26515).
Stage A scores used for training must be out of fold (stage_a.train_folds), never in-sample.
"""
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn

from isoproteus import genome

TOPN = 60                                  # per input window; an earlier system used 50 per gene bucket
FOLDS = [[f"chr{i}" for i in range(1 + f, 21, 5)] for f in range(5)]
FIT = [f"chr{i}" for i in range(1, 21) if i != 19]
VAL = "chr19"
TEST = ["chr21", "chr22"]
ESM_HUB = "facebook/esm2_t33_650M_UR50D"
W, STRIDE = 1022, 511                      # ESM-2 windows for long proteins
EMB = 1280
# tree hyperparameters (tuned earlier for an XGBoost verifier of intron chains, reused unchanged)
PRM = {"objective": "binary:logistic", "eval_metric": "aucpr", "max_depth": 7, "eta": 0.0420580732913708,
       "subsample": 0.9074178463525726, "colsample_bytree": 0.8675144403555759, "min_child_weight": 8,
       "lambda": 3.5598890110670576, "tree_method": "hist", "nthread": 32}
PCOLS = ["prot_len", "esm_mean", "esm_min15", "esm_d_top1", "pre_frac", "suf_frac", "foreign", "foreign_lp", "len_ratio",
         "foreign_min_top5", "pct_esm_mean", "pct_foreign"]
XCOLS = ["stageA_score", "stageA_rank"] + PCOLS + ["head", "pct_head"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ candidates
def cand_from(rows, scoreA, topn=TOPN):
    """Per-window stage A top-n rows."""
    assert len(scoreA["keys"]) == len(rows["keys"]) and scoreA["keys"][0] == rows["keys"][0]
    sc = np.asarray(scoreA["score"]).astype(np.float64); bk = rows["bucket"]
    o = np.lexsort((-sc, bk)); first = np.r_[0, np.flatnonzero(np.diff(bk[o])) + 1]
    rank = np.empty(len(sc), int); rank[o] = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))
    m = rank < topn
    return {"keys": [k for k, x in zip(rows["keys"], m) if x], "bucket": bk[m], "rank": rank[m], "sA": sc[m],
            "y": rows["y"][m]}


def _cached(path, fn):
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    out = fn()
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    os.replace(path + ".tmp", path)
    return out


def cand(wd, chrom, topn=TOPN):
    return _cached(os.path.join(wd.d("stageB", chrom), f"cand_top{topn}.pkl"),
                   lambda: cand_from(wd.load("rows", chrom), wd.load("scoreA", chrom), topn))


# ------------------------------------------------------------------ ESM-2
class ESM:
    """Lazy ESM-2 (bf16) on one device."""

    def __init__(self, model=ESM_HUB, device="cuda"):
        self.name, self.dev, self.tok, self.model = model, torch.device(device), None, None

    def load(self):
        if self.model is None:
            from transformers import AutoTokenizer, EsmForMaskedLM
            self.tok = AutoTokenizer.from_pretrained(self.name)
            dtype = torch.bfloat16 if self.dev.type == "cuda" else torch.float32
            self.model = EsmForMaskedLM.from_pretrained(self.name, torch_dtype=dtype).to(self.dev).eval()
        return self


@torch.no_grad()
def esm_run(seqs, tok, model, dev, max_tok=10000):
    """Per-residue log-prob (float16) and mean last-layer embedding (float16) per sequence."""
    jobs = []
    for i, s in enumerate(seqs):
        if len(s) <= W:
            jobs.append((i, 0, s))
        else:
            st = list(range(0, len(s) - W + 1, STRIDE))
            if st[-1] != len(s) - W:
                st.append(len(s) - W)
            jobs += [(i, a, s[a:a + W]) for a in st]
    jobs.sort(key=lambda j: len(j[2]))
    acc = [np.zeros(len(s), np.float32) for s in seqs]; cnt = [np.zeros(len(s), np.float32) for s in seqs]
    esum = np.zeros((len(seqs), EMB), np.float32); ecnt = np.zeros(len(seqs), np.float32)
    b = 0
    while b < len(jobs):
        L = len(jobs[b][2]) + 2; n = max(1, max_tok // L); batch = jobs[b:b + n]; b += n
        enc = tok([j[2] for j in batch], return_tensors="pt", padding=True).to(dev)
        hid = model.esm(**enc).last_hidden_state
        lp = torch.log_softmax(model.lm_head(hid).float(), -1).gather(-1, enc["input_ids"][..., None])[..., 0].cpu().numpy()
        m = enc["attention_mask"].clone(); m[:, 0] = 0
        m[torch.arange(len(batch), device=dev), m.sum(1)] = 0            # drop <cls> and <eos>
        hs = (hid.float() * m[..., None]).sum(1).cpu().numpy()
        for r, (i, a, s) in enumerate(batch):
            acc[i][a:a + len(s)] += lp[r, 1:1 + len(s)]; cnt[i][a:a + len(s)] += 1
            esum[i] += hs[r]; ecnt[i] += len(s)
    lps = [(x / np.maximum(c, 1)).astype(np.float16) for x, c in zip(acc, cnt)]
    return lps, (esum / np.maximum(ecnt, 1)[:, None]).astype(np.float16)


def esm_run_bucketed(seqs, tok, model, dev):
    """esm_run per length bucket (max / min length <= 1.25) so padding stays bounded."""
    order = sorted(range(len(seqs)), key=lambda i: min(len(seqs[i]), W)); groups, cur = [], []
    for i in order:
        if cur and min(len(seqs[i]), W) > 1.25 * min(len(seqs[cur[0]]), W):
            groups.append(cur); cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    lps = [None] * len(seqs); emb = np.zeros((len(seqs), EMB), np.float16)
    for g in groups:
        l, e = esm_run([seqs[i] for i in g], tok, model, dev)
        for r, i in enumerate(g):
            lps[i] = l[r]; emb[i] = e[r]
    return lps, emb


def esm_outputs(keys, esm=None, known=None):
    """{prot (index per candidate), uniq, lp, emb} for the candidates' proteins. known: optional {protein: (lp, emb)}
    of proteins already run (reused); the rest goes through esm."""
    prots = [genome.translate(k) for k in keys]
    need = set(prots); have = {u: known[u] for u in need if known and u in known}
    miss = sorted(need - set(have), key=len)
    if miss:
        if esm is None:
            raise RuntimeError(f"{len(miss)} proteins need ESM-2 but no model was given")
        esm.load()
        lps, emb = esm_run_bucketed([u if u else "X" for u in miss], esm.tok, esm.model, esm.dev)
        for u, l, e_ in zip(miss, lps, emb):
            have[u] = (l, e_)
    uniq = sorted(have, key=len); ix = {u: i for i, u in enumerate(uniq)}
    return {"prot": np.array([ix[p] for p in prots]), "uniq": uniq, "lp": [have[u][0] for u in uniq],
            "emb": np.vstack([have[u][1] for u in uniq]).astype(np.float16) if uniq else np.zeros((0, EMB), np.float16)}


# ------------------------------------------------------------------ protein features
def rel(p, r):
    """Shared prefix / suffix length and foreign residues of protein p relative to r."""
    n = min(len(p), len(r)); lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if p[:mid] == r[:mid]:
            lo = mid
        else:
            hi = mid - 1
    a = lo; lo, hi = 0, n - a
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if p[len(p) - mid:] == r[len(r) - mid:]:
            lo = mid
        else:
            hi = mid - 1
    return a, lo, max(0, len(p) - a - lo)


def pct(v, grp):
    """Within-group percentile (rank / n, ties by lexsort order)."""
    out = np.full(len(v), np.nan)
    o = np.lexsort((v, grp)); g = grp[o]
    first = np.r_[0, np.flatnonzero(np.diff(g)) + 1]; n = np.diff(np.r_[first, len(g)])
    r = np.arange(len(o)) - np.repeat(first, n)
    out[o] = (r + 1) / np.repeat(n, n)
    return out


def prot_feats(cd, e):
    """F (n, 12) protein features and H (n, 2564) embedding-head input."""
    U, LP, pid = e["uniq"], e["lp"], e["prot"]; bk, rk = cd["bucket"], cd["rank"]
    top = {}
    for j in np.flatnonzero(rk < 5):
        top.setdefault(bk[j], []).append((rk[j], j))
    top = {b: [j for _, j in sorted(v)] for b, v in top.items()}
    F = np.full((len(pid), 10), np.nan, np.float32); H = np.zeros((len(pid), EMB * 2 + 4), np.float16)
    for j in range(len(pid)):
        p, lp = U[pid[j]], LP[pid[j]].astype(np.float32)
        t1 = top[bk[j]][0]; pt, lpt = U[pid[t1]], LP[pid[t1]].astype(np.float32)
        m = float(lp.mean()) if len(lp) else 0.0
        w = np.convolve(lp, np.ones(15) / 15, "valid") if len(lp) >= 15 else np.array([m])
        a_, b_, nf = rel(p, pt)
        fr = lp[a_:len(p) - b_] if nf > 0 else np.array([])
        fm = min([rel(p, U[pid[o]])[2] for o in top[bk[j]] if o != j] or [np.nan])
        F[j] = [len(p), m, w.min(), m - (float(lpt.mean()) if len(lpt) else 0.0), a_ / max(1, len(p)), b_ / max(1, len(p)),
                nf, fr.mean() if len(fr) else np.nan, len(p) / max(1, len(pt)), fm]
        H[j, :EMB] = e["emb"][pid[j]]
        H[j, EMB:2 * EMB] = e["emb"][pid[j]].astype(np.float32) - e["emb"][pid[t1]].astype(np.float32)
        H[j, 2 * EMB:] = [m, w.min(), F[j, 3], np.log1p(nf)]
    F = np.hstack([F, pct(F[:, 1], bk)[:, None], pct(F[:, 6], bk)[:, None]]).astype(np.float32)
    return {"F": F, "H": H}


# ------------------------------------------------------------------ embedding head
class Head(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(n), nn.Linear(n, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))

    def forward(self, x):
        return self.net(x)[:, 0]


def fit_head(X, y, dev, epochs=4, seed=0):
    """Embedding head training: AdamW 1e-3 (wd 1e-2), batch 4,096, 4 epochs, BCE with pos_weight sqrt(neg / pos)."""
    torch.manual_seed(seed)
    m = Head(X.shape[1]).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
    Xt = torch.from_numpy(X); yt = torch.from_numpy(y.astype(np.float32))
    pw = torch.tensor(float((y == 0).sum()) / max(1, y.sum()), device=dev).sqrt()
    for ep in range(epochs):
        perm = torch.randperm(len(y))
        for i in range(0, len(y), 4096):
            b = perm[i:i + 4096]
            loss = nn.functional.binary_cross_entropy_with_logits(m(Xt[b].to(dev).float()), yt[b].to(dev), pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


@torch.no_grad()
def apply_head(m, X, dev):
    return np.concatenate([m(torch.from_numpy(X[i:i + 65536]).to(dev).float()).cpu().numpy() for i in range(0, len(X), 65536)]) \
        if len(X) else np.zeros(0, np.float32)


def load_heads(paths, dev):
    heads = []
    for p in paths:
        sd = torch.load(p, map_location=dev)
        h = Head(sd["net.1.weight"].shape[1]).to(dev)        # net.0 is the LayerNorm; width from the first Linear
        h.load_state_dict(sd); heads.append(h.eval())
    return heads


def load_calibration(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def load_boosters(paths, best_iterations):
    import xgboost as xgb
    out = []
    for p, it in zip(paths, best_iterations):
        b = xgb.Booster(); b.load_model(p); out.append((b, it))
    return out


# ------------------------------------------------------------------ inference
def score(cd, pf, heads, boosters, cal, dev):
    """Stage B margin z and calibrated probability for the candidates cd."""
    import xgboost as xgb
    Xc = np.hstack([np.column_stack([cd["sA"], cd["rank"]]).astype(np.float32), pf["F"]])
    h = sum(apply_head(m, pf["H"], dev) for m in heads) / len(heads)
    Xc = np.hstack([Xc, h[:, None], pct(h, cd["bucket"])[:, None]]).astype(np.float32)
    dm = xgb.DMatrix(Xc)
    z = sum(b.predict(dm, iteration_range=(0, it + 1), output_margin=True) for b, it in boosters) / len(boosters)
    return z, cal["iso"].predict(z)


def apply_chrom(wd, chrom, weights, device="cpu", esm_model=None, known_proteins=None):
    """Stage B for one chromosome with the saved artefacts -> wd scoreB_<chrom>.pkl {keys, z, prob}.
    weights: {"stage_b_heads": [...], "stage_b_boosters": [...], "calibration": path}. esm_model: hub name or local
    directory of ESM-2 650M (needed unless known_proteins covers every protein)."""
    dev = torch.device(device)
    cal = load_calibration(weights["calibration"])
    topn = int(cal.get("topn", TOPN))
    cd = cand(wd, chrom, topn)
    sd = wd.d("stageB", chrom)
    esm = ESM(esm_model or ESM_HUB, device) if esm_model or known_proteins is None else None
    e = _cached(os.path.join(sd, f"esm_top{topn}.pkl"), lambda: esm_outputs(cd["keys"], esm, known_proteins))
    pf = _cached(os.path.join(sd, f"pf_top{topn}.pkl"), lambda: prot_feats(cd, e))
    heads = load_heads(weights["stage_b_heads"], dev)
    boosters = load_boosters(weights["stage_b_boosters"], cal["best_iterations"])
    z, prob = score(cd, pf, heads, boosters, cal, dev)
    out = {"keys": cd["keys"], "z": z, "prob": prob}
    wd.save(out, "scoreB", chrom)
    log(chrom, f"{len(z):,} top-{topn} candidates reranked")
    return out


def full_scores(keysA, sA, keysB, zB):
    """Pool-wide ranking score: stage B candidates first (1e6 + margin), the rest in stage A order."""
    new = dict(zip(keysB, zB))
    return np.array([1e6 + new[k] if k in new else float(v) for k, v in zip(keysA, sA)])


# ------------------------------------------------------------------ training
def fit(wd, out_dir, device="cuda", esm_model=None, known_proteins=None, chroms=None, topn=TOPN, test=TEST):
    """Stage B training: embedding heads per fold, 3 boosters, isotonic calibration and threshold.
    Needs rows_ and out-of-fold scoreA_ for chr1-22 in wd. Writes head_f<f>.pt, stageB_seed<s>.json, calibration.pkl
    to out_dir, and scoreB_<chrom> for chr19 + test chromosomes. Returns the calibration dict."""
    import xgboost as xgb
    from sklearn.isotonic import IsotonicRegression
    dev = torch.device(device); os.makedirs(out_dir, exist_ok=True)
    allc = chroms or [f"chr{i}" for i in range(1, 23)]
    esm = ESM(esm_model or ESM_HUB, device)
    rows = {}
    for c in allc:
        cd = cand(wd, c, topn); sd = wd.d("stageB", c)
        e = _cached(os.path.join(sd, f"esm_top{topn}.pkl"), lambda: esm_outputs(cd["keys"], esm, known_proteins))
        pf = _cached(os.path.join(sd, f"pf_top{topn}.pkl"), lambda: prot_feats(cd, e))
        rows[c] = {"keys": cd["keys"], "bucket": cd["bucket"], "y": cd["y"], "H": pf["H"],
                   "X": np.hstack([np.column_stack([cd["sA"], cd["rank"]]).astype(np.float32), pf["F"]])}
    head = {}
    for f, Fo in enumerate(FOLDS):
        tr = [c for c in allc if c not in Fo and c not in test]
        m = fit_head(np.vstack([rows[c]["H"] for c in tr]), np.concatenate([rows[c]["y"] for c in tr]), dev, seed=f)
        torch.save(m.state_dict(), os.path.join(out_dir, f"head_f{f}.pt"))
        for c in Fo:
            head[c] = apply_head(m, rows[c]["H"], dev)
        for c in test:
            head[c] = head.get(c, 0) + apply_head(m, rows[c]["H"], dev) / 5
    for c in allc:
        h = head[c]; rows[c]["X"] = np.hstack([rows[c]["X"], h[:, None], pct(h, rows[c]["bucket"])[:, None]]).astype(np.float32)
        del rows[c]["H"]
    log("protein features and embedding head ready")
    b19 = rows[VAL]["bucket"]; g19 = np.unique(b19)
    halfA = set(np.random.default_rng(0).choice(g19, len(g19) // 2, replace=False))
    mA = np.array([b in halfA for b in b19]); mB = ~mA
    Xtr = np.vstack([rows[c]["X"] for c in FIT]); ytr = np.concatenate([rows[c]["y"] for c in FIT])
    X19, y19 = rows[VAL]["X"], rows[VAL]["y"]
    dtr = xgb.DMatrix(Xtr, ytr); dva = xgb.DMatrix(X19[mA], y19[mA])
    z = {c: np.zeros(len(rows[c]["y"])) for c in [VAL] + list(test)}; its = []
    for s in (1, 2, 3):
        b = xgb.train(dict(PRM, seed=s), dtr, 3000, [(dva, "val")], early_stopping_rounds=100, verbose_eval=False)
        b.save_model(os.path.join(out_dir, f"stageB_seed{s}.json")); its.append(b.best_iteration)
        for c in z:
            z[c] += b.predict(xgb.DMatrix(rows[c]["X"]), iteration_range=(0, b.best_iteration + 1), output_margin=True) / 3
        log(f"stage B seed {s}: best iteration {b.best_iteration}, val aucpr {b.best_score:.4f}")
    iso = IsotonicRegression(out_of_bounds="clip").fit(z[VAL][mB], y19[mB])
    pB = iso.predict(z[VAL][mB]); yB = y19[mB]
    grid = np.unique(np.quantile(pB, np.linspace(0.5, 0.999, 200)))
    f1 = [(2 * ((pB >= t) & (yB == 1)).sum() / max(1, (pB >= t).sum() + yB.sum()), t) for t in grid]
    t_star = max(f1)[1]
    cal = {"iso": iso, "threshold": float(t_star), "best_iterations": its, "topn": topn}
    with open(os.path.join(out_dir, "calibration.pkl"), "wb") as fh:
        pickle.dump(cal, fh)
    for c in z:
        wd.save({"keys": rows[c]["keys"], "z": z[c], "prob": iso.predict(z[c])}, "scoreB", c)
    log(f"calibration on {VAL} half B: {mB.sum():,} rows; threshold maximizing F1 = {t_star:.5f}")
    return cal
