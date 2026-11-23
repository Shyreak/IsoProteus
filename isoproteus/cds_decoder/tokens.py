"""Per-locus token caches of the CDS grammar decoder.

Per locus (same order as loci_<chrom>.pkl):
  tokens   [start candidates S | donors D | acceptors A], END = N
           S = grammar-valid ATGs (open frame reaches a candidate donor) U single-exon starts (open frame >= MIN_SINGLE)
           D / A = the candidate sites (didx / aidx index the locus site arrays, for the encoder features)
  sfeat    per start: [log1p(open-frame length) / 10, log1p(distance to the first donor) / 10,
                       log1p(# donors in the open frame) / 5, position / R, multi-exon start, single-exon start]
  swin     per start: sense sequence codes (A C G T N = 0..4) at offsets -30 .. +33 of the ATG
  stops    per frame f: sense positions of stop codons with position % 3 == f
  targets  (training) decodable reference CDS inside the window as token index sequences [start, d1, a1, ..., END];
           refs = all reference CDS keys inside the window
"""
import numpy as np

from isoproteus.cds_decoder import grammar as GR

W5, W3 = 30, 34                            # start window -30 .. +33
_CODE = np.full(256, 4, np.uint8)
for _i, _b in enumerate(b"ACGT"):
    _CODE[_b] = _i


def build_locus(ex, truth):
    """Token dict of one locus; truth = sorted CDS keys of the chromosome (may be empty)."""
    L = GR.Locus(ex)
    n = len(L.seq)
    S = np.union1d(L.S, L.S1).astype(np.int64)
    multi, single = np.isin(S, L.S), np.isin(S, L.S1)
    q = np.array([L.open_stop(int(s), 0) if L.open_stop(int(s), 0) is not None else n for s in S], np.int64)
    j = np.searchsorted(L.D, S, side="right")
    dext = np.append(L.D, 2 * n)
    first_d = dext[j]
    nd = np.searchsorted(L.D, q, side="right") - j
    sfeat = np.stack([np.log1p(q - S) / 10, np.log1p(np.maximum(first_d - S, 0)) / 10, np.log1p(np.maximum(nd, 0)) / 5,
                      S / max(1, n), multi, single], 1).astype(np.float32)
    code = _CODE[np.frombuffer(L.seq.encode(), np.uint8)]
    pad = np.concatenate([np.full(W5, 4, np.uint8), code, np.full(W3, 4, np.uint8)])
    swin = np.stack([pad[s:s + W5 + W3] for s in S]) if len(S) else np.zeros((0, W5 + W3), np.uint8)
    pos = np.asarray(ex["site_pos"], np.int64); typ = np.asarray(ex["site_type"])
    if L.strand == "+":
        dsense, dsite = pos[typ == 0], np.where(typ == 0)[0]
        asense, asite = pos[typ == 1], np.where(typ == 1)[0]
    else:
        dsense, dsite = L.R - 1 - pos[typ == 1], np.where(typ == 1)[0]
        asense, asite = L.R - 1 - pos[typ == 0], np.where(typ == 0)[0]
    od, oa = np.argsort(dsense), np.argsort(asense)
    e = {"chrom": L.chrom, "strand": L.strand, "c0": L.c0, "R": L.R,
         "spos": S, "sfeat": sfeat, "swin": swin,
         "dpos": dsense[od], "didx": dsite[od], "apos": asense[oa], "aidx": asite[oa],
         "stops": [s.astype(np.int64) for s in L.stops]}
    assert np.array_equal(e["dpos"], L.D) and np.array_equal(e["apos"], L.A)
    nS, nD = len(S), len(L.D)
    tok_s = {int(s): i for i, s in enumerate(S)}
    tok_d = {int(d): nS + i for i, d in enumerate(L.D)}
    tok_a = {int(a): nS + nD + i for i, a in enumerate(L.A)}
    N = nS + nD + len(L.A)
    refs, targets, tkeys = [], [], []
    for k in truth:
        if k[1] != L.strand or not (L.c0 <= k[2][0][0] and k[2][-1][1] < L.c0 + L.R):
            continue
        refs.append(k)
        if L.check(k) != "ok":
            continue
        start, steps, _ = L.cds_to_steps(k)
        seq = [tok_s[start]] + [t for d, a in steps for t in (tok_d[d], tok_a[a])] + [N]
        assert L.steps_to_cds(start, steps) == k
        targets.append(seq); tkeys.append(k)
    e.update({"N": N, "targets": targets, "tkeys": tkeys, "refs": refs})
    return e


def build_tokens(wd, chrom, truth_keys=None):
    """loci_<chrom> -> cds_tokens_<chrom>. truth_keys: CDS keys of the chromosome (training targets) or None."""
    truth = sorted(truth_keys) if truth_keys else []
    out = [build_locus(ex, truth) for ex in wd.load("loci", chrom)]
    wd.save(out, "cds_tokens", chrom)
    return out


def attach_inputs(tokens, loci, enc_base):
    """Add the candidate-site inputs to each token dict: SpliceAI-10k site score and 32-d trunk of the locus,
    base long-context encoder features as e["s1"]."""
    assert len(tokens) == len(loci) == len(enc_base)
    for e, ex, f in zip(tokens, loci, enc_base):
        e["site_score"] = np.asarray(ex["site_score"], np.float32); e["site_trunk"] = np.asarray(ex["site_trunk"], np.float32)
        e["s1"] = f
    return tokens


def load_inputs(wd, chrom):
    """Token dicts of a chromosome with their decoder inputs attached."""
    return attach_inputs(wd.load("cds_tokens", chrom), wd.load("loci", chrom), wd.load("enc_base", chrom))
