"""Decode candidate intron chains for every locus of a chromosome (CPU, process pool).

Output rule: per query, beam search with width `beam` keeping every finished chain; the query's top `keep` finished
chains by TOTAL log-probability enter the pool (ranking by mean log-probability per step drops short true chains); per
chain: max objectness over the queries that produced it, max total log-prob, mean log-prob per step at that maximum,
number of queries. These per-chain statistics are accumulated over each query's top STATS_KEEP = 512 finished chains
(the setting of the pools the ranker was trained and tested on), and a chain enters the pool if its best per-query
rank is < keep. Final system: beam 128 / keep 128 at inference (and on chr21 / chr22); the ranker's training pools
used beam 16 / keep 128 on chr1-20.
"""
import multiprocessing as mp
import time

import torch

from isoproteus.decoder.model import beam_all, load, to_chain

_G = {}


STATS_KEEP = 512


def decode_locus(dec, ex, beam=128, keep=128, stats_keep=STATS_KEEP):
    """{local chain: (objp, lp_total, lp_mean, n_queries)} for one locus."""
    if len(ex["site_pos"]) == 0:
        return {}
    ex["_ev_keep"] = 1.0
    rec = {}
    with torch.no_grad():
        E = dec.embed_sites(ex, torch.device("cpu"))
        h0, obj_logit = dec.query_init(E)
        objp = torch.sigmoid(obj_logit).tolist()
        for k in range(dec.K):
            fin = beam_all(dec, E, ex, h0[k], dec.query[k], beam)
            for r, c in enumerate(sorted(fin, key=lambda z: -fin[z][1])[:max(keep, stats_keep)]):
                mlp, tlp, _ = fin[c]
                o = rec.get(c)
                if o is None:
                    rec[c] = [objp[k], tlp, mlp, 1, r]
                else:
                    o[0] = max(o[0], objp[k]); o[3] += 1; o[4] = min(o[4], r)
                    if tlp > o[1]:
                        o[1], o[2] = tlp, mlp
    return {to_chain(ex, c): tuple(v[:4]) for c, v in rec.items() if v[4] < keep}


def _init(ckpt, threads, device="cpu"):
    torch.set_num_threads(threads)
    if device != "cpu":                       # full fp32 on the GPU (no TF32), closest to the CPU results
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    _G["device"] = torch.device(device)
    _G["dec"] = load(ckpt, device).eval()


def _task(li):
    return li, decode_locus(_G["dec"], _G["loci"][li], _G["beam"], _G["keep"], _G["stats_keep"])


def _task_gpu(args):
    lis, exs, beam, keep, stats_keep = args
    from isoproteus.decoder.beam_batched import decode_group
    return list(zip(lis, decode_group(_G["dec"], exs, _G["device"], beam, keep, stats_keep)))


def decode_loci(loci, ckpt, beam=128, keep=128, workers=8, threads=2, log=print, stats_keep=STATS_KEEP, device="cpu"):
    """{locus index: {local chain: (objp, lp_total, lp_mean, n_queries)}} (fork pool: loci are inherited).
    device "cuda": batched beam search over groups of loci (beam_batched.decode_group) in `workers` spawned processes
    sharing the GPU."""
    order = sorted(range(len(loci)), key=lambda i: -len(loci[i]["site_pos"]))
    res = {}; t0 = time.time()
    if str(device) == "cpu":
        _G.update(loci=loci, beam=beam, keep=keep, stats_keep=stats_keep)
        ctx, fn, jobs = mp.get_context("fork"), _task, order
    else:
        from isoproteus.decoder.beam_batched import make_groups
        drop = ("_f2t", "_s1t")                 # cached tensors are rebuilt in the worker
        ctx, fn = mp.get_context("spawn"), _task_gpu
        jobs = ((g, [{k: v for k, v in loci[li].items() if k not in drop} for li in g], beam, keep, stats_keep)
                for g in make_groups(loci))
    with ctx.Pool(workers, initializer=_init, initargs=(ckpt, threads, str(device))) as pool:
        for out in pool.imap_unordered(fn, jobs):
            for li, r in (out if isinstance(out, list) else [out]):
                res[li] = r
                if len(res) % 200 == 0:
                    log(f"  {len(res)}/{len(order)} loci, {sum(len(v) for v in res.values()):,} chains [{time.time() - t0:.0f}s]")
    return res
