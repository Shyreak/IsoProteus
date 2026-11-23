"""Train the CDS grammar decoder.

Decodable reference CDS of chr1-20 except chr19 (validation chr19). AdamW lr 3e-4 (200-step warm-up + cosine), wd 1e-4,
one locus per step with gradient accumulation 8 (loss / accum / 8), clip 1.0, scheduled sampling eps 0.4 on the GRU
input, objectness BCE weight 1, targets longer than 200 steps skipped in training. Checkpoint: best validation
matched NLL per step. The released weights were trained 8 epochs on CPU (16 threads).
"""
import os
import time

import numpy as np
import torch

from isoproteus.cds_decoder import model as CM

EPOCHS, LR, EPS, MAX_T, ACCUM = 8, 3e-4, 0.4, 200, 8


def run_epoch(model, loci, device, opt=None, sched=None, eps=0.0, accum=ACCUM, max_t=None, log_every=2000, t0=0.0):
    tot_nll = tot_bce = tot_steps = tot_m = 0.0; n = 0
    order = np.random.permutation(len(loci)) if opt else np.arange(len(loci))
    if opt:
        opt.zero_grad()
    for i, li in enumerate(order):
        e = loci[li]
        r = CM.locus_loss(model, e, device, eps=eps, max_t=max_t)
        e.pop("_t", None)
        if r is None:
            continue
        nll, bce, M, steps = r
        if opt:
            ((nll + bce) / accum / 8.0).backward()
            n += 1
            if n % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad()
                if sched:
                    sched.step()
        tot_nll += float(nll); tot_bce += float(bce); tot_steps += steps; tot_m += M
        if opt and log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{len(order)}  nll/step {tot_nll / tot_steps:.4f}  nll/cds {tot_nll / tot_m:.3f}  "
                  f"bce/locus {tot_bce / max(1, n):.3f}  [{time.time() - t0:.0f}s]", flush=True)
    return tot_nll / max(1, tot_steps), tot_nll / max(1, tot_m), tot_bce


def train(train_loci, val_loci, out_dir, epochs=EPOCHS, lr=LR, eps=EPS, max_t=MAX_T, device=None, tag="cds"):
    """Writes <out_dir>/<tag>_ep<k>.pt and <tag>_best.pt; returns the best validation NLL per step."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)
    model = CM.CDSDecoder().to(device)
    print(f"device {device} params {sum(p.numel() for p in model.parameters()):,}; train loci {len(train_loci)} "
          f"({sum(len(e['targets']) for e in train_loci):,} CDS), val loci {len(val_loci)} "
          f"({sum(len(e['targets']) for e in val_loci):,})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total = epochs * len(train_loci) // 8 + 1
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / total))))
    best = 1e9; t0 = time.time()
    for ep in range(epochs):
        model.train()
        tr = run_epoch(model, train_loci, device, opt, sched, eps=eps, max_t=max_t, t0=t0)
        model.eval()
        with torch.no_grad():
            va = run_epoch(model, val_loci, device, max_t=None)
        torch.save(model.state_dict(), os.path.join(out_dir, f"{tag}_ep{ep}.pt"))
        print(f"epoch {ep}  train nll/step {tr[0]:.4f} nll/cds {tr[1]:.3f}  val nll/step {va[0]:.4f} nll/cds {va[1]:.3f} "
              f"bce {va[2]:.1f}  [{time.time() - t0:.0f}s]", flush=True)
        if va[0] < best:
            best = va[0]; torch.save(model.state_dict(), os.path.join(out_dir, f"{tag}_best.pt"))
            print(f"  best -> {tag}_best.pt", flush=True)
    print("DONE", flush=True)
    return best
