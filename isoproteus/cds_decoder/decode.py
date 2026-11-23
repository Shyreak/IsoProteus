"""Decode CDS pools with the CDS grammar decoder.

Per locus: beam search per query under the grammar (model.decode), finished CDS kept by total log-prob; pool entry =
CDS key -> (best total log-prob, objectness logit of that query, # queries, best rank within a query, logsumexp over
queries, locus index). Pools of overlapping loci are merged by the best log-prob.
Final system: beam 64 / keep 64.
"""
import multiprocessing as mp
import time

BEAM, KEEP = 64, 64
_W = {}


def _init(ckpt, threads):
    import torch
    torch.set_num_threads(threads)
    from isoproteus.cds_decoder import model as CM
    m = CM.CDSDecoder(); m.load_state_dict(torch.load(ckpt, map_location="cpu")); m.eval()
    _W["m"], _W["CM"], _W["torch"] = m, CM, torch


def _task(args):
    i, e, beam, keep = args
    return i, _W["CM"].decode(_W["m"], e, _W["torch"].device("cpu"), beam=beam, keep=keep)


def decode_loci(loci, ckpt, beam=BEAM, keep=KEEP, workers=8, threads=2, log=None):
    """{cds: (lp, obj, nq, rank, lse, locus)} over a list of token dicts with inputs attached (tokens.load_inputs)."""
    jobs = [(i, e, beam, keep) for i, e in enumerate(loci)]
    jobs.sort(key=lambda z: -z[1]["N"])
    pool = {}; t0 = time.time()
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(ckpt, threads)) as P_:
        for n, (i, out) in enumerate(P_.imap_unordered(_task, jobs)):
            for k, v in out.items():
                if k not in pool or v[0] > pool[k][0]:
                    pool[k] = tuple(v) + (i,)
            if log and n % 200 == 0:
                log(f"{n}/{len(jobs)} loci, pool {len(pool):,} [{time.time() - t0:.0f}s]")
    return pool


def decode_chrom(wd, chrom, ckpt, beam=BEAM, keep=KEEP, workers=8, threads=2, log=print):
    """cds_tokens_<chrom> + loci_<chrom> + enc_base_<chrom> -> cds_pool_<chrom>."""
    from isoproteus.cds_decoder import tokens as TK
    pool = decode_loci(TK.load_inputs(wd, chrom), ckpt, beam, keep, workers, threads,
                       log=(lambda m: log(f"{chrom} {m}")) if log else None)
    wd.save(pool, "cds_pool", chrom)
    return pool
