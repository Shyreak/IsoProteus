"""Training of the long-context encoder (GPU; bf16 autocast, gradient checkpointing).

phase "base" (the base long-context encoder): from scratch, C 256, batch 4, AdamW lr 1e-3 wd 0.01,
  500-step warm-up then cosine over `epochs` x (windows of a phase-0 tiling) / batch steps, 5 epochs (the final run;
  random-phase tiling yields more windows, so the last steps run at lr 0), clip 1.0. Loss = masked BCE(site usage)
  + masked BCE(GENCODE site) + BCE(junction usage on the upper triangle of the K positions). Validation: 400 fixed
  chr19 windows every 3,000 steps, best by the sum of the three losses (released weights: step 60,000).
phase "usage" (the usage fine-tuned encoder): from the base model, 3 epochs, lr 3e-4, schedule over
  1.2 x the phase-0 window count; junction positions = decoder candidate sites + GTEx-used sites with roles, pairs
  donor -> acceptor with distance >= 30; added competition loss (LAMBDA_COMP 1): for each donor (acceptor) with >= 10
  reads over its in-window partners, soft CE between the softmax of the junction logits over the partners and the
  read shares. Best by validation competition loss.
Training chromosomes chr1-20 except chr19; GTEx is a label only.
"""
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from isoproteus.encoder.longctx import LongStage1
from isoproteus.encoder.train_data import Chrom, UsageChrom, junction_batch

MIN_READS, MIN_INTRON_PAIR, LAMBDA_COMP = 10, 30, 1.0


class WinSet(Dataset):
    def __init__(self, items, seed, chroms, usage):
        self.items, self.seed, self.chroms, self.usage = items, seed, chroms, usage

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c, li, w0 = self.items[i]
        rng = np.random.default_rng((self.seed, i))
        if self.usage:
            return self.chroms[c].item(li, w0, rng)
        x, use, gc, mask, junc = self.chroms[c].example(li, w0)
        pos, valid, T = junction_batch(use, gc, mask, junc, rng)
        return x, use, gc, mask, pos, valid, T


def _site_losses(site, use, gc, mask):
    m = mask[:, None, :].expand_as(use)
    l_use = (F.binary_cross_entropy_with_logits(site[:, :2], use, reduction="none") * m).sum() / m.sum().clamp(min=1)
    l_gc = (F.binary_cross_entropy_with_logits(site[:, 2:], gc, reduction="none") * m).sum() / m.sum().clamp(min=1)
    return l_use, l_gc


def losses_base(model, b, device):
    x, use, gc, mask, pos, valid, T = [t.to(device, non_blocking=True) for t in b]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        site, jl = model(x, pos)
    l_use, l_gc = _site_losses(site, use, gc, mask)
    K = pos.shape[1]
    up = torch.triu(torch.ones(K, K, dtype=torch.bool, device=device), 1)[None] & (valid[:, :, None] * valid[:, None, :] > 0)
    l_j = F.binary_cross_entropy_with_logits(jl.float()[up], T[up])
    return (l_use, l_gc, l_j), site, jl, (use, gc, mask, valid, T, up)


def comp_loss(jl, up, Rm):
    """soft CE of row-wise (donor) and column-wise (acceptor) softmax over valid pairs vs read shares."""
    out, n = 0.0, 0
    Rv = Rm * up
    for dim in (2, 1):
        tot = Rv.sum(dim)
        ok = (tot >= MIN_READS) & up.any(dim)
        if not ok.any():
            continue
        lsm = torch.log_softmax(jl.masked_fill(~up, -1e9), dim=dim)
        lsm = torch.where(up, lsm, torch.zeros_like(lsm))
        ce = -(Rv / tot.clamp(min=1).unsqueeze(dim) * lsm).sum(dim)
        out = out + ce[ok].sum(); n += int(ok.sum())
    return out / max(1, n), n


def losses_usage(model, b, device):
    x, use, gc, mask, pos, valid, don, acc, Rm, T = [t.to(device, non_blocking=True) for t in b]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        site, jl = model(x, pos)
    l_use, l_gc = _site_losses(site, use, gc, mask)
    Kk = pos.shape[1]
    dist = pos[:, None, :] - pos[:, :, None]
    up = (torch.triu(torch.ones(Kk, Kk, dtype=torch.bool, device=device), 1)[None]
          & (valid[:, :, None] * valid[:, None, :] > 0) & (don[:, :, None] > 0) & (acc[:, None, :] > 0)
          & (dist >= MIN_INTRON_PAIR))
    jl = jl.float()
    l_j = F.binary_cross_entropy_with_logits(jl[up], T[up]) if up.any() else jl.sum() * 0
    l_c, _ = comp_loss(jl, up, Rm)
    return (l_use, l_gc, l_j, l_c), jl, up, Rm


@torch.no_grad()
def validate_base(model, dl, device):
    model.eval(); tot = np.zeros(3); n = 0
    up_, ut_, gp_, gt_ = [[], []], [[], []], [[], []], [[], []]; jh = jn = 0
    for b in dl:
        (lu, lg, lj), site, jl, (use, gc, mask, valid, T, up) = losses_base(model, b, device)
        tot += [float(lu), float(lg), float(lj)]; n += 1
        p = torch.sigmoid(site).float(); mm = mask > 0
        for ch in (0, 1):
            up_[ch].append(p[:, ch][mm].cpu().numpy()); ut_[ch].append(use[:, ch][mm].cpu().numpy())
            gp_[ch].append(p[:, 2 + ch][mm].cpu().numpy()); gt_[ch].append(gc[:, ch][mm].cpu().numpy())
        Tm = T.masked_fill(~up, -1); P_ = jl.float().masked_fill(~up, -1e9); has = (Tm > 0).any(2)
        jh += int((Tm.argmax(2)[has] == P_.argmax(2)[has]).sum()); jn += int(has.sum())
    out = {"use": tot[0] / n, "gc": tot[1] / n, "junc": tot[2] / n, "junc_top_partner": jh / max(1, jn)}
    for ch, nm in ((0, "don"), (1, "acc")):
        a, t = np.concatenate(up_[ch]), np.concatenate(ut_[ch]); out[f"r_{nm}"] = float(np.corrcoef(a, t)[0, 1])
        g, y = np.concatenate(gp_[ch]), np.concatenate(gt_[ch]); k = int(y.sum())
        out[f"topk_gc_{nm}"] = float(y[np.argsort(-g)[:k]].mean()) if k else float("nan")
    model.train()
    return out


@torch.no_grad()
def validate_usage(model, dl, device):
    model.eval(); tot = np.zeros(4); n = 0; hard = {"pair": [0, 0], "top1": [0, 0]}
    for b in dl:
        (lu, lg, lj, lc), jl, up, Rm = losses_usage(model, b, device)
        tot += [float(lu), float(lg), float(lj), float(lc)]; n += 1
        J = jl.masked_fill(~up, -1e9).cpu().numpy(); Rn = (Rm * up).cpu().numpy(); U = up.cpu().numpy()
        for bi in range(J.shape[0]):
            for A, Rr, Uu in ((J[bi], Rn[bi], U[bi]), (J[bi].T, Rn[bi].T, U[bi].T)):
                for i in np.flatnonzero((Rr.sum(1) >= 20) & ((Rr > 0).sum(1) >= 2)):
                    q = np.flatnonzero(Rr[i] > 0); rr = Rr[i, q]; sc = A[i, q]; top = np.argmax(rr)
                    comp = rr < 0.5 * rr[top]
                    hard["pair"][0] += int((sc[top] > sc[comp]).sum()); hard["pair"][1] += int(comp.sum())
                    hard["top1"][0] += int(np.argmax(sc) == top); hard["top1"][1] += 1
    model.train()
    return {"use": tot[0] / n, "gc": tot[1] / n, "junc": tot[2] / n, "comp": tot[3] / n,
            "hard_pairwise": hard["pair"][0] / max(1, hard["pair"][1]),
            "hard_top1": hard["top1"][0] / max(1, hard["top1"][1])}


def train(phase, data_paths, out_dir, tag, train_chroms, val_chrom="chr19", cand=None, init=None, epochs=None,
          lr=None, bs=4, C=256, workers=12, eval_every=3000, lam=LAMBDA_COMP, device=None, log=print):
    """phase 'base' or 'usage'. data_paths: {chrom: encoder_data pickle}; cand: {chrom: candidate_sites(loci)}
    (usage phase); init: base checkpoint (usage phase)."""
    usage = phase == "usage"
    epochs = epochs or (3 if usage else 5); lr = lr or (3e-4 if usage else 1e-3)
    device = device or torch.device("cuda")
    torch.manual_seed(0)
    chroms = {c: (UsageChrom(c, data_paths[c], cand[c]) if usage else Chrom(c, data_paths[c]))
              for c in list(train_chroms) + [val_chrom]}
    model = LongStage1(C=C).to(device)
    if usage:
        model.load_state_dict(torch.load(init, map_location=device))
    vitems = [(val_chrom, li, w0) for li, w0 in chroms[val_chrom].windows()]
    vitems = [vitems[i] for i in np.random.default_rng(1).choice(len(vitems), min(400, len(vitems)), replace=False)]
    vdl = DataLoader(WinSet(vitems, 10 ** 6, chroms, usage), batch_size=bs, num_workers=workers)
    validate = validate_usage if usage else validate_base
    losses = losses_usage if usage else losses_base
    crit = (lambda v: v["comp"]) if usage else (lambda v: v["use"] + v["gc"] + v["junc"])
    n_per_epoch = sum(len(chroms[c].windows()) for c in train_chroms)
    total = int(epochs * n_per_epoch * 1.2) // bs if usage else epochs * n_per_epoch // bs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / total))))
    best = 1e9; step = 0; t0 = time.time()
    if usage:
        v = validate(model, vdl, device); best = crit(v)
        torch.save(model.state_dict(), os.path.join(out_dir, f"{tag}_best.pt"))
        log("start: " + "  ".join(f"{k} {x:.4f}" for k, x in v.items()))
    for ep in range(epochs):
        rng = np.random.default_rng(100 + ep if usage else ep)
        items = [(c, li, w0) for c in train_chroms for li, w0 in chroms[c].windows(rng)]
        items = [items[i] for i in rng.permutation(len(items))]
        dl = DataLoader(WinSet(items, ep, chroms, usage), batch_size=bs, num_workers=workers, shuffle=False,
                        drop_last=True, pin_memory=True, prefetch_factor=4)
        for b in dl:
            parts = losses(model, b, device)[0]
            loss = parts[0] + parts[1] + parts[2] + (lam * parts[3] if usage else 0)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            if step % 100 == 0:
                log(f"ep {ep} step {step}/{total} " + " ".join(f"{float(p):.4f}" for p in parts)
                    + f" [{(time.time() - t0) / step:.3f} s/step]")
            if step % eval_every == 0:
                v = validate(model, vdl, device)
                log(f"  val step {step}: " + "  ".join(f"{k} {x:.4f}" for k, x in v.items()))
                torch.save(model.state_dict(), os.path.join(out_dir, f"{tag}_last.pt"))
                if crit(v) < best:
                    best = crit(v); torch.save(model.state_dict(), os.path.join(out_dir, f"{tag}_best.pt"))
    v = validate(model, vdl, device)
    log("final val: " + "  ".join(f"{k} {x:.4f}" for k, x in v.items()))
    torch.save(model.state_dict(), os.path.join(out_dir, f"{tag}_last.pt"))
    if crit(v) < best:
        torch.save(model.state_dict(), os.path.join(out_dir, f"{tag}_best.pt"))
    return model
