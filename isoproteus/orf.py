"""Learned ORF step: intron chain -> CDS.

Transcript model of a chain (sequence only): internal exons exact, 5' stub of L5 = 2,000 nt before the first donor,
3' stub of L3 = 2,000 nt after the last acceptor (5'->3' orientation). Candidates: every ATG whose in-frame ORF reaches a
stop inside the transcript, ORF length >= MIN_LEN; at most MAX_CAND per chain (longest first).
Features per candidate (all sequence-derived, COLS):
  log_len, len_frac (of the longest candidate), len_rank
  d_start = start - first-junction position, log1p|d_start| (signed), start_exon (0 = 5' terminal exon),
  d_stop_last = last junction - stop end, stop_in_last, nmd (d_stop_last > 55), n_junc_in_orf, frac_junc_in_orf,
  internal_cov (fraction of internal-exon bases inside the ORF), closed_up (in-frame stop upstream of the start),
  d_up_stop (5,000 if none), first_atg, n_atg_up_frame, n_atg_up_all, Kozak -3 / +4 one-hot, Kozak PWM (-6..+5),
  mean codon log-odds (PWM / codon tables from training CDS, build_tables)
Label (training): the candidate equals an annotated complete CDS of a transcript with this intron chain.
Ranker: XGBoost pairwise ranker, train chr1-20 except chr19, early stopping on chr19 (released model: best iteration 141).
The model and tables are given by configure(model_path, tables_path) (also exported as ISOPROTEUS_ORF_MODEL /
ISOPROTEUS_ORF_TABLES so spawned workers load the same files).
"""
import collections
import math
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np

from isoproteus import annotation as AN
from isoproteus import genome

L5, L3 = 2000, 2000                         # 5' / 3' stub lengths
MIN_LEN, MAX_CAND = 60, 60                  # ORF >= 60 nt, at most 60 candidates per chain
STOPS = genome.STOPS
COLS = ["log_len", "len_frac", "len_rank", "d_start", "log_d_start", "start_exon", "d_stop_last", "stop_in_last", "nmd",
        "n_junc_in_orf", "frac_junc_in_orf", "internal_cov", "closed_up", "d_up_stop", "first_atg", "n_atg_up_frame",
        "n_atg_up_all", "k_m3_A", "k_m3_G", "k_m3_C", "k_p4_G", "k_p4_A", "kozak_pwm", "codon_llr"]
XGB_PARAMS = dict(objective="rank:pairwise", n_estimators=2000, learning_rate=0.05, max_depth=8, subsample=0.8,
                  colsample_bytree=0.8, tree_method="hist", eval_metric="ndcg@1", early_stopping_rounds=50)
_M = {}
_G = {}


# ------------------------------------------------------------------ candidates
def stub_exons(key, l5=L5, l3=L3):
    c, s, introns = key
    a5, a3 = (l5, l3) if s == "+" else (l3, l5)
    ex = [(max(1, introns[0][0] - a5), introns[0][0] - 1)]
    ex += [(introns[k][1] + 1, introns[k + 1][0] - 1) for k in range(len(introns) - 1)]
    ex.append((introns[-1][1] + 1, introns[-1][1] + a3))
    return ex


def to_genomic(ex, s, o0, o1):
    """Transcript interval [o0, o1) of the exon list -> genomic coding exons (sorted)."""
    order = sorted(ex) if s == "+" else sorted(ex, reverse=True)
    out, t = [], 0
    for a, b in order:
        L = b - a + 1
        x, y = max(o0, t), min(o1, t + L)
        if x < y:
            out.append((a + (x - t), a + (y - t) - 1) if s == "+" else (b - (y - t) + 1, b - (x - t)))
        t += L
    return tuple(sorted(out))


def candidates(key, tables=None):
    """[(feature row, cds_key)] for the candidate ORFs of an intron chain key (chrom, strand, introns)."""
    c, s, introns = key
    ex = stub_exons(key)
    seq = genome.spliced(c, s, ex)
    order = sorted(ex) if s == "+" else sorted(ex, reverse=True)
    elen = [b - a + 1 for a, b in order]
    junc = np.cumsum(elen)[:-1]
    first, last = int(junc[0]), int(junc[-1])
    n = len(seq)
    stop_pos = [i for i in range(n - 2) if seq[i:i + 3] in STOPS]
    stop_by_frame = [[p for p in stop_pos if p % 3 == f] for f in range(3)]
    atg = [i for i in range(n - 2) if seq[i:i + 3] == "ATG"]
    cands = []
    for i in atg:
        sf = stop_by_frame[i % 3]
        k = np.searchsorted(sf, i)
        if k >= len(sf):
            continue
        j = sf[k] + 3
        if j - i < MIN_LEN:
            continue
        up = sf[k - 1] if k > 0 else None
        cands.append((i, j, up))
    if not cands:
        return []
    cands.sort(key=lambda z: -(z[1] - z[0]))
    cands = cands[:MAX_CAND]
    maxlen = cands[0][1] - cands[0][0]
    internal = max(1, last - first)
    rows = []
    pwm, codon = (tables or {}).get("pwm"), (tables or {}).get("codon")
    for rank, (i, j, up) in enumerate(cands):
        L = j - i
        jin = int(((junc > i) & (junc < j)).sum())
        cov = max(0, min(j, last) - max(i, first)) / internal
        ups = up if up is not None else None
        same_frame_atg = [a for a in atg if a % 3 == i % 3 and (ups is None or a > ups) and a < i]
        ctx = seq[max(0, i - 6):i + 5].rjust(11, "N") if i >= 6 else ("N" * (6 - i) + seq[:i + 5])
        m3 = ctx[3] if len(ctx) == 11 else "N"; p4 = ctx[9] if len(ctx) == 11 else "N"
        kp = sum(pwm[q].get(ctx[q], -2.0) for q in range(11)) if pwm and len(ctx) == 11 else 0.0
        cl = float(np.mean([codon.get(seq[q:q + 3], 0.0) for q in range(i, j - 3, 3)])) if codon else 0.0
        d_stop_last = last - j
        rows.append(([math.log(L), L / maxlen, rank, i - first, math.log1p(abs(i - first)) * (1 if i >= first else -1),
                      int(np.searchsorted(junc, i, side="right")), d_stop_last, int(j > last), int(d_stop_last > 55),
                      jin, jin / max(1, len(junc)), cov, int(up is not None), (i - up) if up is not None else 5000,
                      int(len(same_frame_atg) == 0), len(same_frame_atg), sum(1 for a in atg if a < i),
                      int(m3 == "A"), int(m3 == "G"), int(m3 == "C"), int(p4 == "G"), int(p4 == "A"), kp, cl],
                     (c, s, to_genomic(ex, s, i, j))))
    return rows


# ------------------------------------------------------------------ training
def build_tables(gencode_gtf, train_chroms, out_path):
    """Kozak PWM (-6..+5) and codon log-odds tables from annotated CDS of the training chromosomes (chr1-20 except
    chr19 by default; 20,000 sampled chains, rng 0, first CDS of each chain)."""
    ref = AN.cds_by_chain(gencode_gtf, train_chroms)
    pos = collections.Counter(); bg = collections.Counter(); kc = [collections.Counter() for _ in range(11)]
    keys = list(ref)
    rng = np.random.default_rng(0)
    for t in rng.choice(len(keys), min(20000, len(keys)), replace=False):
        key = keys[t]
        for (c, s, cds) in ref[key]:
            seq = genome.spliced(c, s, cds)
            for q in range(0, len(seq) - 3, 3):
                pos[seq[q:q + 3]] += 1
            for q in range(1, len(seq) - 3, 3):
                bg[seq[q:q + 3]] += 1
            ex = stub_exons(key)
            tseq = genome.spliced(c, s, ex)
            st = genome.spliced(c, s, cds)[:20]
            i = tseq.find(st)
            if i >= 6:
                ctx = tseq[i - 6:i + 5]
                for q in range(11):
                    kc[q][ctx[q]] += 1
            break
    tp, tb = sum(pos.values()), sum(bg.values())
    codon = {k: math.log((pos[k] + 1) / tp) - math.log((bg[k] + 1) / tb) for k in set(pos) | set(bg)}
    pwm = []
    for q in range(11):
        tot = sum(kc[q].values())
        pwm.append({b: math.log((kc[q][b] + 1) / (tot + 4) / 0.25) for b in "ACGT"})
    with open(out_path, "wb") as fh:
        pickle.dump({"codon": codon, "pwm": pwm}, fh)
    return {"codon": codon, "pwm": pwm}


def _init_tables(path):
    with open(path, "rb") as fh:
        _G["tables"] = pickle.load(fh)


def _task(item):
    cid, key, refs = item
    return [(cid, row, int(cds in refs), cds) for row, cds in candidates(key, _G["tables"])]


def build_training_data(gencode_gtf, chroms, tables_path, out_dir, workers=32, max_chains=0):
    """Candidates of the reference chains of each chromosome -> <out_dir>/orf_<chrom>.pkl
    {X, cols, y, chain_id, chains, cds}."""
    os.makedirs(out_dir, exist_ok=True)
    for c in chroms:
        p = os.path.join(out_dir, f"orf_{c}.pkl")
        if os.path.exists(p):
            continue
        t0 = time.time()
        ref = AN.cds_by_chain(gencode_gtf, [c]); chains = sorted(ref)
        if max_chains and len(chains) > max_chains:
            idx = np.random.default_rng(1).choice(len(chains), max_chains, replace=False); chains = [chains[i] for i in sorted(idx)]
        X, y, cid, cds = [], [], [], []
        with Pool(workers, initializer=_init_tables, initargs=(tables_path,)) as pool:
            for rows in pool.imap(_task, [(k, key, ref[key]) for k, key in enumerate(chains)], chunksize=20):
                for a, row, lab, cd in rows:
                    cid.append(a); X.append(row); y.append(lab); cds.append(cd)
        X = np.array(X, np.float32); y = np.array(y, np.int8); cid = np.array(cid, np.int32)
        with open(p, "wb") as fh:
            pickle.dump({"X": X, "cols": COLS, "y": y, "chain_id": cid, "chains": chains, "cds": cds}, fh, protocol=4)
        cover = len(set(cid[y > 0].tolist()))
        print(time.strftime("%H:%M:%S"), c, f"{len(chains):,} chains, {len(y):,} candidates, annotated CDS among "
              f"candidates {cover / max(1, len(chains)):.3f} [{time.time() - t0:.0f}s]", flush=True)


def _groups(cid):
    return np.r_[0, np.flatnonzero(np.diff(cid)) + 1, len(cid)]


def top1_accuracy(score, d):
    b = _groups(d["chain_id"]); hit = 0
    for i, j in zip(b[:-1], b[1:]):
        hit += int(d["y"][i + int(np.argmax(score[i:j]))] > 0)
    return hit / max(1, len(d["chains"]))


def train(data_dir, out_path, train_chroms=None, val_chrom="chr19", n_jobs=32):
    """XGBoost pairwise ranker over the candidates. Returns the fitted XGBRanker."""
    import xgboost as xgb
    train_chroms = train_chroms or [f"chr{i}" for i in range(1, 21) if i != 19]
    load = lambda c: pickle.load(open(os.path.join(data_dir, f"orf_{c}.pkl"), "rb"))   # noqa: E731
    tr = [load(c) for c in train_chroms]
    X = np.vstack([d["X"] for d in tr]); y = np.concatenate([d["y"] for d in tr])
    gs = np.concatenate([np.diff(_groups(d["chain_id"])) for d in tr])
    va = load(val_chrom); gv = np.diff(_groups(va["chain_id"]))
    m = xgb.XGBRanker(**XGB_PARAMS, n_jobs=n_jobs)
    m.fit(X, y, group=gs, eval_set=[(va["X"], va["y"])], eval_group=[gv], verbose=False)
    m.save_model(out_path)
    print(f"best iteration {m.best_iteration}; {val_chrom} top-1 {top1_accuracy(m.predict(va['X']), va):.3f}", flush=True)
    return m


# ------------------------------------------------------------------ inference
def configure(model_path, tables_path):
    """Set the ORF ranker and tables (exported to the environment for spawned workers)."""
    os.environ["ISOPROTEUS_ORF_MODEL"] = model_path; os.environ["ISOPROTEUS_ORF_TABLES"] = tables_path
    _M.clear()


def _model():
    if "m" not in _M:
        import xgboost as xgb
        b = xgb.Booster(); b.load_model(os.environ["ISOPROTEUS_ORF_MODEL"]); b.set_param({"nthread": 1})
        with open(os.environ["ISOPROTEUS_ORF_TABLES"], "rb") as fh:
            _M["t"] = pickle.load(fh)
        _M["m"] = b
    return _M["m"], _M["t"]


def call(key):
    """Intron chain key -> CDS key of the top-ranked candidate ORF (None if no candidate)."""
    import xgboost as xgb
    m, t = _model()
    rows = candidates(key, t)
    if not rows:
        return None
    s = m.predict(xgb.DMatrix(np.array([r for r, _ in rows], np.float32), nthread=1))
    return rows[int(np.argmax(s))][1]


def _call_task(key):
    return key, call(key)


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"


def convert_many(keys, workers=32):
    """{chain key: cds key or None}. spawn, not fork: the parent may already have initialised OpenMP (XGBoost), which
    deadlocks forked workers; one thread per worker."""
    import multiprocessing as mp
    os.environ["OMP_NUM_THREADS"] = "1"
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        return dict(pool.imap_unordered(_call_task, list(set(keys)), chunksize=50))


def convert_chains(wd, chrom, workers=32, model_path=None, tables_path=None):
    """chains_<chrom> (local chains per locus) -> orf_<chrom> {chain key: cds key}."""
    if model_path:
        configure(model_path, tables_path)
    L = wd.load("loci", chrom); d = wd.load("chains", chrom)
    keys = {(chrom, L[li]["strand"], tuple((x + int(L[li]["c0"]), y + int(L[li]["c0"])) for x, y in ch))
            for li, rec in d.items() for ch in rec}
    m = convert_many(keys, workers=workers)
    wd.save(m, "orf", chrom)
    return m
