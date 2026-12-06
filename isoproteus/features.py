"""Ranker rows of one chromosome: the union of both decoders' CDS and their sequence-only features.

One step builds the candidate union, the per-source feature blocks and the CDS features, then sorts rows by gene
bucket and adds the bucket-relative values and the token arrays of the stage A ranker.

Candidates: every CDS of the CDS grammar decoder pool (dict order of the pool), then every CDS obtained from the
intron-chain pool through the learned ORF step (pool order: locus, then chain). A CDS found by both keeps the locus of
the CDS grammar decoder.
Columns:
  src53_*   CDS grammar decoder: present, total log-prob, per-step mean (lp / (2 * # coding exons)), objectness (sigmoid),
            # queries, best rank within a query, logsumexp over queries (NaN if absent)
  srcch_*   chain pool: present, log1p # chains giving this CDS, max objectness / total log-prob / mean log-prob /
            # queries over those chains, min # UTR introns (NaN if absent)
  coding-intron chain (strict structure features, usage fine-tuned encoder, without rel_start / rel_end / log_R,
            which read the window boundaries): # introns, log intron length min / mean / max, log internal exon length min / mean / max,
            log span, # candidate sites, site logits (usage / GENCODE, min / mean / max, first / last), junction J /
            log-softmax / W / log-softmax summaries, far fraction (NaN for single-exon CDS)
  eu_*      event-usage features of the coding introns (isoproteus.event_usage.chain_features)
  cds_*     log CDS length, # coding exons, single-exon flag, log first / last coding exon length (transcript order),
            Kozak PWM (-6..+5), -3 A/G, +4 G, mean codon log-odds (learned ORF step tables), start-token features of the CDS grammar decoder
            (cds_sfeat0-5; NaN if the start is not a start token)
  *_dmax / *_pct  per input window: x - window max and window percentile of REL
Tokens (stage A ranker input): per CDS the candidate sites of its coding introns (index into emb / sfeat = usage
encoder state, 4 site logits / 10, left / right flag), segment log-lengths and junction pair features.
"""
import numpy as np

from isoproteus import genome
from isoproteus.annotation import assign_buckets

SRC53 = ["src53_present", "src53_lp", "src53_lp_mean", "src53_obj", "src53_nq", "src53_qrank", "src53_lse"]
SRCCH = ["srcch_present", "srcch_nchain", "srcch_objp", "srcch_tlp", "srcch_mlp", "srcch_nq", "srcch_utr_min"]
CH = ["n_introns", "il_min", "il_mean", "il_max", "ex_min", "ex_mean", "ex_max", "log_span", "rel_start", "rel_end",
      "log_R", "n_cand", "u_min", "u_mean", "u_max", "g_min", "g_mean", "g_max", "u_first", "g_first", "u_last", "g_last",
      "J_min", "J_mean", "J_sum", "lJ_min", "lJ_mean", "W_sum", "W_min", "lW_min", "lW_mean", "far_frac"]
DROP_CH = {"rel_start", "rel_end", "log_R"}           # window-boundary features, not used by the ranker
CH_KEEP = [n for n in CH if n not in DROP_CH]
EU = ["eu_don_min", "eu_acc_min", "eu_min", "eu_mean", "eu_sum", "eu_5p", "eu_3p", "eu_n_low", "eu_s_min", "eu_s_mean"]
CDS = ["cds_log_len", "cds_n_exon", "cds_single", "cds_log_first", "cds_log_last", "cds_kozak", "cds_k_m3_AG",
       "cds_k_p4_G", "cds_codon_llr"] + [f"cds_sfeat{i}" for i in range(6)]
REL = ["src53_lp_mean", "src53_lse", "src53_nq", "srcch_nchain", "srcch_tlp", "srcch_mlp", "srcch_objp", "W_sum",
       "lW_min", "g_min", "eu_min", "eu_mean", "cds_codon_llr", "cds_kozak", "cds_log_len"]
BASE_COLS = SRC53 + SRCCH + CH_KEEP + EU + CDS
COLS = BASE_COLS + [f"{c}_dmax" for c in REL] + [f"{c}_pct" for c in REL]
NO_PAIR = (-30.0, -30.0, -60.0, -30.0, 1.0)            # (J, lsmJ, W, lsmW, far) of a pair without a junction score


def coding_introns(ex):
    ex = sorted(ex)
    return tuple((ex[k][1] + 1, ex[k + 1][0] - 1) for k in range(len(ex) - 1))


def pair_tables(ex):
    """{(i, j): (J, lsmJ, W, lsmW, far)} for intron-valid (left i, right j) site pairs.
    W = usage(i) + J + usage(j); log-softmax over the partners of the left site i."""
    f = ex["s1"]; ip = f["ipair"]; N = len(ex["site_pos"])
    if not len(ip):
        return {}
    i, j = ip[:, 0].astype(np.int64), ip[:, 1].astype(np.int64)
    J = ip[:, 2].astype(np.float64); u = f["site"][:, 0].astype(np.float64); W = u[i] + J + u[j]

    def lsm(v):
        mx = np.full(N, -np.inf); np.maximum.at(mx, i, v)
        z = np.zeros(N); np.add.at(z, i, np.exp(v - mx[i]))
        return v - mx[i] - np.log(z[i])
    lJ, lW = lsm(J), lsm(W)
    return {(int(a), int(b)): (J[t], lJ[t], W[t], lW[t], ip[t, 3]) for t, (a, b) in enumerate(zip(i, j))}


def chain_feats(ex, li_map, ri_map, pt, ch_local):
    """Strict structure and encoder features of a local intron chain, in full CH order."""
    R = float(ex["R"]); N = len(ex["site_pos"]); site = ex["s1"]["site"]; u, g = site[:, 0], site[:, 1]
    L = [li_map.get(a) for a, _ in ch_local]; Rr = [ri_map.get(b) for _, b in ch_local]
    if any(v is None for v in L + Rr):
        return None
    sites = [x for ab in zip(L, Rr) for x in ab]
    il = np.array([b - a for a, b in ch_local], np.float64)
    ex_l = np.array([ch_local[k + 1][0] - ch_local[k][1] for k in range(len(ch_local) - 1)], np.float64)
    pp = np.array([pt.get((a, b), NO_PAIR) for a, b in zip(L, Rr)], np.float64)
    us, gs = u[sites], g[sites]
    return [len(ch_local), np.log(il.min()), np.log(il).mean(), np.log(il.max()),
            np.log(ex_l.min()) if len(ex_l) else 0.0, np.log(ex_l).mean() if len(ex_l) else 0.0,
            np.log(ex_l.max()) if len(ex_l) else 0.0,
            np.log(ch_local[-1][1] - ch_local[0][0] + 1), ch_local[0][0] / R, ch_local[-1][1] / R, np.log(R), N,
            us.min(), us.mean(), us.max(), gs.min(), gs.mean(), gs.max(), us[0], gs[0], us[-1], gs[-1],
            pp[:, 0].min(), pp[:, 0].mean(), pp[:, 0].sum(), pp[:, 1].min(), pp[:, 1].mean(),
            pp[:, 2].sum(), pp[:, 2].min(), pp[:, 3].min(), pp[:, 3].mean(), pp[:, 4].mean()]


def eu_feats(eup, li, strand, introns):
    """Event-usage features of an intron chain."""
    from isoproteus.event_usage import chain_features
    return chain_features(eup, li, strand, introns)


def cds_feats(key, tok, tables, smap):
    """CDS columns of one key. tok: CDS grammar decoder token dict of the locus (c0, R, sfeat); smap: start sense
    position -> start-token index."""
    fa = genome.pyfaidx()
    c, s, ex = key
    L = [b - a + 1 for a, b in ex]
    first, last = (L[0], L[-1]) if s == "+" else (L[-1], L[0])
    seq = genome.spliced(c, s, ex)
    cod = tables["codon"]
    cl = float(np.mean([cod.get(seq[q:q + 3], 0.0) for q in range(0, len(seq) - 3, 3)])) if len(seq) > 3 else 0.0
    if s == "+":
        g0 = ex[0][0]; ctx = str(fa[c][g0 - 7:g0 + 4]).upper()
    else:
        g0 = ex[-1][1]; ctx = str(fa[c][g0 - 5:g0 + 6]).upper().translate(genome.COMP)[::-1]
    pwm = tables["pwm"]
    kz = sum(pwm[q].get(ctx[q], -2.0) for q in range(11)) if len(ctx) == 11 else 0.0
    m3 = float(len(ctx) == 11 and ctx[3] in "AG"); p4 = float(len(ctx) == 11 and ctx[9] == "G")
    o = (g0 - tok["c0"]) if s == "+" else (tok["c0"] + tok["R"] - 1 - g0)
    j = smap.get(int(o))
    sf = list(tok["sfeat"][j]) if j is not None else [np.nan] * 6
    return [np.log(sum(L)), len(ex), float(len(ex) == 1), np.log(first), np.log(last), kz, m3, p4, cl] + sf


def rel_cols(V, bk):
    """Per bucket: x - max and percentile (stable rank / n) of each column, NaN-aware."""
    D = np.full_like(V, np.nan); Pc = np.full_like(V, np.nan)
    order = np.argsort(bk, kind="stable"); st = np.r_[0, np.flatnonzero(np.diff(bk[order])) + 1, len(bk)]
    for s0, s1 in zip(st[:-1], st[1:]):
        rr = order[s0:s1]; sub = V[rr]
        for j in range(sub.shape[1]):
            v = sub[:, j]; ok = ~np.isnan(v)
            if ok.any():
                t = np.full(len(v), np.nan); t[ok] = v[ok] - v[ok].max(); D[rr, j] = t
                rk = np.empty(ok.sum()); rk[np.argsort(v[ok], kind="stable")] = np.arange(1, ok.sum() + 1)
                t = np.full(len(v), np.nan); t[ok] = rk / ok.sum(); Pc[rr, j] = t
    return D, Pc


def candidates(loci, chains, orf, pool53, chrom):
    """{cds: {"li", "s53"?, "ch"?}}: CDS grammar decoder pool first, then the chain pool through the ORF map."""
    cand = {}
    for k, v in pool53.items():
        cand[k] = {"li": int(v[5]), "s53": v[:5]}
    for li, rec in chains.items():
        e = loci[li]; c0 = int(e["c0"])
        for ch, (objp, tlp, mlp, nq) in rec.items():
            ck = orf.get((chrom, e["strand"], tuple((a + c0, b + c0) for a, b in ch)))
            if ck is None:
                continue
            d = cand.setdefault(ck, {"li": li})
            st = d.setdefault("ch", [0, -np.inf, -np.inf, -np.inf, 0, 1e9])
            utr = len(ch) - len(coding_introns(ck[2]))
            st[0] += 1; st[1] = max(st[1], objp); st[2] = max(st[2], tlp); st[3] = max(st[3], mlp); st[4] = max(st[4], nq)
            st[5] = min(st[5], utr)
    return cand


def source_rows(cand, tokens, eupair, tables):
    """Source columns SRC53 + SRCCH + EU + CDS per candidate, as float32."""
    keys, rows, locs, smaps = [], [], [], {}
    for k, d in cand.items():
        li = d["li"]; tok = tokens[li]
        if li not in smaps:
            smaps[li] = {int(p): j for j, p in enumerate(tok["spos"])}
        r = []
        if "s53" in d:
            lp, ob, nq, qr, lse = d["s53"]
            r += [1.0, lp, lp / (2 * len(k[2])), 1 / (1 + np.exp(-ob)), nq, qr, lse]
        else:
            r += [0.0] + [np.nan] * 6
        if "ch" in d:
            n, objp, tlp, mlp, nq, utr = d["ch"]
            r += [1.0, np.log1p(n), objp, tlp, mlp, nq, utr]
        else:
            r += [0.0] + [np.nan] * 6
        intr = coding_introns(k[2])
        r += eu_feats(eupair, li, k[1], intr) if intr else [np.nan] * len(EU)
        r += cds_feats(k, tok, tables, smaps[li])
        keys.append(k); rows.append(r); locs.append(li)
    return keys, np.array(rows, np.float32).reshape(-1, len(SRC53) + len(SRCCH) + len(EU) + len(CDS)), np.array(locs)


def assemble(keys, loc, bucket, y, Xsrc, loci_usage):
    """Bucket sort, coding-chain features with the usage encoder, relative columns,
    token arrays. loci_usage: loci with ex["s1"] = usage-encoder features."""
    order = np.argsort(bucket, kind="stable")
    keys = [keys[i] for i in order]; loc = loc[order]; bucket = bucket[order]; y = y[order]; Xsrc = Xsrc[order]
    L = loci_usage
    ch_ix = [CH.index(n) for n in CH_KEEP]
    soff, emb, sfeat, maps, n = {}, [], [], {}, 0
    for li in sorted(set(loc.tolist())):
        e = L[li]; N = len(e["site_pos"]); soff[li] = n; n += N
        assert len(e["s1"]["emb"]) == N, li
        emb.append(np.asarray(e["s1"]["emb"], np.float16))
        t = np.asarray(e["site_type"])
        sfeat.append(np.hstack([np.asarray(e["s1"]["site"], np.float32) / 10.0, (t == 0)[:, None], (t == 1)[:, None]]))
        pos = e["site_pos"]
        maps[li] = ({int(p): q for q, p in enumerate(pos) if t[q] == 0}, {int(p): q for q, p in enumerate(pos) if t[q] == 1},
                    pair_tables(e))
    CHX = np.full((len(keys), len(CH_KEEP)), np.nan, np.float32)
    sites, seg, pair, off = [], [], [], [0]
    for r, (k, li) in enumerate(zip(keys, loc)):
        e = L[li]; c0 = int(e["c0"]); lm, rm, pt = maps[li]
        intr = coding_introns(k[2]); loc_ch = tuple((a - c0, b - c0) for a, b in intr)
        if loc_ch:
            cf = chain_feats(e, lm, rm, pt, loc_ch)
            if cf is not None:
                CHX[r] = np.asarray(cf, np.float32)[ch_ix]
        ch = [(a, b, lm.get(a), rm.get(b)) for a, b in loc_ch]
        ch = [(a, b, l, q) for a, b, l, q in ch if l is not None and q is not None]
        sites += [soff[li] + x for _, _, l, q in ch for x in (l, q)]
        g = [v for a, b, _, _ in ch for v in (a, b)]
        seg += [float(np.log(g[q + 1] - g[q])) for q in range(len(g) - 1)] + ([0.0] if g else [])
        for _, _, l, q in ch:
            J, lJ, W, lW, far = pt.get((l, q), NO_PAIR)
            pair.append((J / 10, max(lJ, -30) / 10, W / 10, max(lW, -30) / 10, far))
        off.append(len(sites))
    ns = len(SRC53) + len(SRCCH)
    X = np.hstack([Xsrc[:, :ns], CHX, Xsrc[:, ns:]]).astype(np.float32)
    D, Pc = rel_cols(X[:, [BASE_COLS.index(nm) for nm in REL]].astype(np.float64), bucket)
    X = np.hstack([X, D.astype(np.float32), Pc.astype(np.float32)])
    return {"keys": keys, "bucket": bucket, "locus": loc, "y": y, "X": X, "cols": list(COLS),
            "emb": np.vstack(emb) if emb else np.zeros((0, 256), np.float16),
            "sfeat": np.vstack(sfeat).astype(np.float32) if sfeat else np.zeros((0, 6), np.float32),
            "sites": np.array(sites, np.int32), "seg": np.array(seg, np.float32),
            "pair": np.array(pair, np.float32).reshape(-1, 5), "off": np.array(off, np.int64)}


def build_rows(wd, chrom, orf_tables, truth_keys=None, save=True, gene_spans=None):
    """Ranker rows of a chromosome from the WorkDir files (loci, enc_usage, chains, orf, cds_tokens, cds_pool, eupair).
    orf_tables: the learned ORF step tables dict (codon, pwm); truth_keys: set of reference CDS (training label,
    GENCODE complete CDS) or None (y = 0). Candidates are grouped by their input window (the locus index of the
    decoders), which is the group of the relative columns, of the stage A listwise loss and of the stage B shortlist.
    gene_spans (annotation.load_gene_spans) restores an earlier grouping by the overlapping GENCODE gene, which the
    system no longer uses because it reads annotation beyond the given window.
    Writes wd "rows_<chrom>.pkl" unless save is False; returns the dict."""
    from isoproteus.io import load_loci
    loci = load_loci(wd, chrom, with_usage=True)
    tokens = wd.load("cds_tokens", chrom)
    assert len(tokens) == len(loci), chrom
    cand = candidates(loci, wd.load("chains", chrom), wd.load("orf", chrom), wd.load("cds_pool", chrom), chrom)
    keys, Xsrc, locs = source_rows(cand, tokens, wd.load("eupair", chrom), orf_tables)
    if gene_spans is None:
        bk = np.asarray(locs, np.int64)
    else:
        lab = assign_buckets(keys, gene_spans)
        bid = {b: i for i, b in enumerate(sorted(set(lab)))}; bk = np.array([bid[b] for b in lab], np.int64)
    T = truth_keys or set()
    y = np.array([k in T for k in keys], np.int8)
    d = assemble(keys, locs, bk, y, Xsrc, loci)
    if save:
        wd.save(d, "rows", chrom)
    return d
