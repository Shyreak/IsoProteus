"""Per-chromosome files of a run, all under <work_dir>.

  windows_<c>.pkl     [{chrom, strand, c0, R}]                          make_windows.py
  loci_<c>.pkl        [locus dict] candidate sites, SpliceAI-10k score / trunk, truth chains (training)   build_features.py
  enc_base_<c>.pkl    [{site (N,4), emb (N,256) f16, ipair (n,4)}] base long-context encoder features per locus
  enc_usage_<c>.pkl   same layout, usage fine-tuned encoder
  chains_<c>.pkl      {locus: {local chain: (objp, lp_total, lp_mean, n_queries)}}   decode.py chains
  orf_<c>.pkl         {chain key: cds key or None}                       decode.py orf
  cds_tokens_<c>.pkl  [token dict] CDS decoder inputs per locus          decode.py cds_tokens
  cds_pool_<c>.pkl    {cds key: (lp, obj logit, n_queries, best rank, logsumexp, locus)}   decode.py cds
  eud_<c>.pkl         event-usage inputs (sites / candidate introns)    decode.py eu
  eupair_<c>.pkl      {idx, s, lpl, lpr} event-usage scores per candidate intron
  rows_<c>.pkl        ranker rows (keys, bucket, locus, y, X, cols, tokens)   rank.py rows
  scoreA_<c>.pkl      {keys, score}                                     rank.py stage_a
  stageB_<c>/         stage B intermediates (cand, esm, pf)             rank.py stage_b
  scoreB_<c>.pkl      {keys, z, prob}                                   rank.py stage_b
"""
import os
import pickle


class WorkDir:
    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def f(self, kind, chrom, ext="pkl"):
        return os.path.join(self.root, f"{kind}_{chrom}.{ext}")

    def d(self, kind, chrom):
        p = os.path.join(self.root, f"{kind}_{chrom}")
        os.makedirs(p, exist_ok=True)
        return p

    def exists(self, kind, chrom):
        return os.path.exists(self.f(kind, chrom))

    def load(self, kind, chrom):
        with open(self.f(kind, chrom), "rb") as fh:
            return pickle.load(fh)

    def save(self, obj, kind, chrom):
        tmp = self.f(kind, chrom) + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(obj, fh, protocol=4)
        os.replace(tmp, self.f(kind, chrom))


def load_pickle(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def save_pickle(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh, protocol=4)
    os.replace(tmp, path)


def windows_of(wd, chroms):
    """{cds: "<chrom>_w<locus>"} from the ranker rows: the input window a candidate was generated in. This is the
    group the ranker and the output rule use; nothing outside the window enters it."""
    win = {}
    for c in chroms:
        R = wd.load("rows", c)
        for k, li in zip(R["keys"], R["locus"]):
            win[k] = f"{c}_w{int(li)}"
    return win


def load_loci(wd, chrom, with_usage=False, keep_empty=True, require_chains=False):
    """Loci of a chromosome with the base-encoder features attached as ex["s1"] (decoder / CDS-decoder input), or the
    usage-encoder features if with_usage (event-usage head / ranker input). require_chains keeps only loci with truth
    chains and sites (decoder training)."""
    L = wd.load("loci", chrom)
    F = wd.load("enc_usage" if with_usage else "enc_base", chrom)
    assert len(F) == len(L), chrom
    out = []
    for ex, e in zip(L, F):
        assert len(e["site"]) == len(ex["site_pos"])
        ex["s1"] = e
        if require_chains and not (len(ex["chains_idx"]) > 0 and len(ex["site_pos"]) > 0):
            continue
        if keep_empty or len(ex["site_pos"]) > 0:
            out.append(ex)
    return out
