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


def _init(ckpt, threads, device="cpu"):
    import torch
    torch.set_num_threads(threads)
    from isoproteus.cds_decoder import model as CM
    m = CM.CDSDecoder(); m.load_state_dict(torch.load(ckpt, map_location="cpu")); m.eval()
    if device != "cpu":                       # full fp32 on the GPU (no TF32), closest to the CPU results
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        m = m.to(device)
    _W["m"], _W["CM"], _W["torch"], _W["device"] = m, CM, torch, torch.device(device)


def _task(args):
    i, e, beam, keep = args
    return [(i, _W["CM"].decode(_W["m"], e, _W["device"], beam=beam, keep=keep))]


def _task_gpu(args):
    idx, es, beam, keep = args
    from isoproteus.cds_decoder.beam_batched import decode_group
    return list(zip(idx, decode_group(_W["m"], es, _W["device"], beam=beam, keep=keep)))


def decode_loci(loci, ckpt, beam=BEAM, keep=KEEP, workers=8, threads=2, log=None, device="cpu"):
    """{cds: (lp, obj, nq, rank, lse, locus)} over a list of token dicts with inputs attached (tokens.load_inputs).
    device "cuda": batched beam search (beam_batched) in `workers` processes sharing the GPU."""
    if str(device) == "cpu":
        jobs = [(i, e, beam, keep) for i, e in enumerate(loci)]
        jobs.sort(key=lambda z: -z[1]["N"]); fn = _task
    else:                                       # groups of loci with similar token counts, decoded together
        from isoproteus.cds_decoder.beam_batched import make_groups
        jobs = [(g, [loci[i] for i in g], beam, keep) for g in make_groups(loci)]; fn = _task_gpu
    pool = {}; t0 = time.time(); n = 0
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(ckpt, threads, str(device))) as P_:
        for res in P_.imap_unordered(fn, jobs):
            for i, out in res:
                for k, v in out.items():
                    if k not in pool or v[0] > pool[k][0]:
                        pool[k] = tuple(v) + (i,)
                n += 1
                if log and n % 200 == 0:
                    log(f"{n}/{len(loci)} loci, pool {len(pool):,} [{time.time() - t0:.0f}s]")
    return pool


def decode_chrom(wd, chrom, ckpt, beam=BEAM, keep=KEEP, workers=8, threads=2, log=print, device="cpu"):
    """cds_tokens_<chrom> + loci_<chrom> + enc_base_<chrom> -> cds_pool_<chrom>."""
    from isoproteus.cds_decoder import tokens as TK
    pool = decode_loci(TK.load_inputs(wd, chrom), ckpt, beam, keep, workers, threads,
                       log=(lambda m: log(f"{chrom} {m}")) if log else None, device=device)
    wd.save(pool, "cds_pool", chrom)
    return pool
