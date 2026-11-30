"""Training of the intron-chain set decoder.

Loss per locus (the same in both phases):
K = 48 queries; teacher-forced NLL of every truth chain under every query (no gradient when scheduled sampling is on)
-> Hungarian matching -> matched NLL (scheduled sampling: GRU fed the model's own pick with probability eps) / #matched
+ objectness BCE (matched queries = 1), LAMBDA_OBJ = 1. Training loci visit at most K chains (random subset).
Optimiser: AdamW (wd 1e-4), gradient accumulation 8 loci, clip 1.0.

Two phases reproduce the final decoder:
  pretrain  the pretrained chain decoder (no encoder inputs), from scratch, 20 epochs, lr 3e-4, eps ramped linearly
            0 -> 0.4 over the epochs, last epoch saved; it is trained on the cache with the SpliceAI-10k threshold
            candidate positions (build_features.py --candidate-rule spliceai10k)
  finetune  + zero-initialised encoder inputs, initialised from the pretrained model, 5 epochs, lr 1e-4, eps 0.4,
            encoder-input dropout 0.3 per locus visit, best chr19 validation loss (the final decoder, trained on
            the final candidate cache)
Train chr1-20 except chr19, validation chr19; seeds torch 42 / numpy 42.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from isoproteus.decoder.model import ChainDecoder, build_chain_batch, load

LAMBDA_OBJ = 1.0


def locus_loss(model, ex, device, cap_chains=None, eps=0.0, ss_sample=False):
    E = model.embed_sites(ex, device)
    if E.shape[0] == 0:
        return None, None, None, 0
    h0, obj_logit = model.query_init(E)
    if "_cbatch" not in ex:
        ex["_cbatch"] = build_chain_batch(ex)
    batch = ex["_cbatch"]; K = model.K
    sel = None
    if cap_chains is not None and batch["M"] > cap_chains:
        sel = np.random.choice(batch["M"], cap_chains, replace=False)
    with torch.set_grad_enabled(torch.is_grad_enabled() and eps == 0):
        C = model.chains_nll_batched(E, h0, model.query, batch, device, rows=sel, ex=ex)
    Mn = C.shape[0]
    r, c = linear_sum_assignment(C.detach().cpu().numpy())
    if eps > 0:
        chain_rows = sel if sel is not None else np.arange(batch["M"])
        matched = [ex["chains_idx"][int(chain_rows[int(ri)])] for ri in r]
        nll = model.matched_ss_nll(E, ex, h0, matched, torch.as_tensor(c, dtype=torch.long, device=device), eps, device,
                                   sample=ss_sample) / max(1, Mn)
    else:
        nll = C[r, c].sum() / max(1, Mn)
    tgt = torch.zeros(K, device=device); tgt[c] = 1.0
    bce = F.binary_cross_entropy_with_logits(obj_logit, tgt)
    return nll + LAMBDA_OBJ * bce, nll, bce, Mn


def epoch(model, exs, device, opt=None, accum=8, eps=0.0, p_drop=0.0, ss_sample=False):
    """One pass; training if opt (encoder-input dropout p_drop per locus visit), else evaluation (teacher forced)."""
    tot = tnll = tbce = 0.0; nb = 0
    if opt:
        opt.zero_grad()
    order = np.random.permutation(len(exs)) if opt else range(len(exs))
    for i in order:
        ex = exs[i]
        if opt and p_drop > 0:          # draw only when dropout is on: leaves the RNG stream of pretraining unchanged
            ex["_ev_keep"] = 0.0 if np.random.rand() < p_drop else 1.0
        loss, nll, bce, m = locus_loss(model, ex, device, cap_chains=(model.K if opt else None),
                                       eps=(eps if opt else 0.0), ss_sample=ss_sample)
        if opt:
            ex["_ev_keep"] = 1.0
        if loss is None:
            continue
        if opt:
            loss.backward(); nb += 1
            if nb % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad()
        tot += float(loss.detach()); tnll += float(nll.detach()); tbce += float(bce.detach())
    if opt and nb % accum != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad()
    n = max(1, len(exs))
    return tot / n, tnll / n, tbce / n


def pretrain(train, val, out_path, device, epochs=20, lr=3e-4, ss_max=0.4, dropout=0.15, ss_sample=False, log=print):
    """Pretraining of the chain decoder with scheduled sampling (eps up to ss_max), last epoch saved.
    ss_sample: feed a Gumbel-sampled pick instead of the argmax (default off)."""
    torch.manual_seed(42); np.random.seed(42)
    model = ChainDecoder(dropout=dropout, with_s1=False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    log(f"pretrain: params {sum(p.numel() for p in model.parameters())}, train loci {len(train)}, val {len(val)}")
    t0 = time.time()
    for ep in range(epochs):
        eps = ss_max * (ep / max(1, epochs - 1))
        model.train(); tr = epoch(model, train, device, opt, eps=eps, ss_sample=ss_sample)
        model.eval()
        with torch.no_grad():
            va = epoch(model, val, device, None)
        log(f"epoch {ep:2d} eps {eps:.3f} train {tr[0]:.4f} (nll {tr[1]:.4f}) val {va[0]:.4f} (nll {va[1]:.4f}) "
            f"[{time.time() - t0:.0f}s]")
        torch.save(model.state_dict(), out_path)
    return model


def finetune(train, val, init_ckpt, out_prefix, device, epochs=5, lr=1e-4, eps=0.4, p_drop=0.3, log=print, seed=42):
    """Encoder-input fine-tune on the final candidate cache. Writes <out_prefix>_ep<k>.pt and _best.pt.
    seed: torch / numpy seed (42 = the released decoder)."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = load(init_ckpt, device, init_from_pretrained=True)
    log(f"finetune: params {sum(p.numel() for p in model.parameters())}, train loci {len(train)} "
        f"({sum(len(e['chains_idx']) for e in train)} chains), val {len(val)}; p_drop {p_drop} eps {eps} lr {lr}")

    def val_pair():
        va = epoch(model, val, device, None)
        for ex in val:
            ex["_ev_keep"] = 0.0
        van = epoch(model, val, device, None)
        for ex in val:
            ex["_ev_keep"] = 1.0
        return va, van

    model.eval()
    with torch.no_grad():
        v0, v0n = val_pair()
    log(f"start (= pretrained): val {v0[0]:.4f}; encoder input off {v0n[0]:.4f}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best = 1e9; t0 = time.time()
    for ep in range(epochs):
        model.train()
        tr = epoch(model, train, device, opt, eps=eps, p_drop=p_drop)
        model.eval()
        with torch.no_grad():
            va, van = val_pair()
        torch.save(model.state_dict(), f"{out_prefix}_ep{ep}.pt")
        log(f"epoch {ep} train {tr[0]:.4f} (nll {tr[1]:.4f}) val {va[0]:.4f} (nll {va[1]:.4f}) "
            f"val input-off {van[0]:.4f} [{time.time() - t0:.0f}s]")
        if va[0] < best:
            best = va[0]; torch.save(model.state_dict(), f"{out_prefix}_best.pt")
    return model
