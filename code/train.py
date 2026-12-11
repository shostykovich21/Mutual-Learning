"""
Mutual learning between ResNet-18 (A) and ViT-Small (B) through the masked cross-prediction
bridge.  Read `mutual_step` first: it is the whole method in one function.

    L =  CE_A + CE_B
       + r_A(t) * [ alpha_A * KL(sg p_B || p_A)  +  lam_A * InfoNCE(g_AB(c_A), sg z_B) ]
       + r_B(t) * [ alpha_B * KL(sg p_A || p_B)  +  lam_B * InfoNCE(g_BA(c_B), sg z_A) ]

Every peer quantity is detached, so the first bracket only reaches A (+ g_AB) and the second
only reaches B (+ g_BA). That is why each side can have its own weights and ramp: it is exactly
two separate objectives optimised in one backward pass.

Usage (from anywhere):
    python code/train.py                                  # headline, seed 0, 70 epochs (needs a GPU)
    python code/train.py --preset balanced_noramp --seed 1
    python code/train.py --smoke                          # 2 epochs x 4 steps on random data, CPU
"""
import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, replace

import numpy as np
import torch
import torch.nn.functional as F

from bridge import Predictor, aux_ramp, bridge_loss, dml_kl, sample_mask
from config import PRESETS, get_config
from models import ResNet18, ViTSmall
from tinyimagenet import build_loaders, fake_loaders, mix_batch, mix_ce


def set_seed(s):
    os.environ["PYTHONHASHSEED"] = str(s)
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cosine_lr(step, total, warmup, base):
    if step < warmup:
        return base * step / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * base * (1 + math.cos(math.pi * p))


@torch.no_grad()
def evaluate(net, loader, device):
    net.eval(); correct = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (net(x)[1].argmax(1) == y).sum().item(); n += y.size(0)
    net.train()
    return 100 * correct / n


@torch.no_grad()
def leakage_check(net, name, cfg, device):
    """Replace every hidden pixel with noise: the visible context tokens must not change."""
    was = net.training; net.eval()
    x = torch.randn(2, 3, cfg.img_size, cfg.img_size, device=device)
    mask, _ = sample_mask(2, cfg.grid, max(cfg.mask_ratio, 0.5), device)
    keep = F.interpolate((~mask).float().view(2, 1, cfg.grid, cfg.grid),
                         size=(cfg.img_size, cfg.img_size), mode="nearest")
    x2 = x * keep + torch.randn_like(x) * (1 - keep)
    c1, c2 = net.forward_context(x, mask).float(), net.forward_context(x2, mask).float()
    diff = ((c1 - c2).abs() * (~mask).unsqueeze(-1).float()).max().item()
    if was: net.train()
    print(f"[leakage-check] {name}: max change at visible tokens = {diff:.1e}", flush=True)
    if diff >= 1e-3:
        raise RuntimeError(f"{name}.forward_context leaks hidden pixels into visible tokens")


# ============================================================================ THE METHOD
def mutual_step(cfg, nets, x, mix_y, t):
    """Total loss for one batch. x is already MixUp/CutMix-ed; t = epochs elapsed (fractional)."""
    f_a, f_b, g_ab, g_ba = nets                       # ResNet-18, ViT, predictor A->B, predictor B->A
    use_dml = cfg.alpha_a > 0 or cfg.alpha_b > 0
    use_bridge = cfg.lam_a > 0 or cfg.lam_b > 0
    zero = torch.zeros((), device=x.device)
    mask = sample_mask(x.size(0), cfg.grid, cfg.mask_ratio, x.device)[0] if use_bridge else None
    with torch.amp.autocast("cuda", enabled=cfg.amp and x.is_cuda):
        # 1) full image -> target tokens z (B, 64, 384) and logits (B, 200)
        z_a, logits_a = f_a(x)
        z_b, logits_b = f_b(x)

        # 2) own task: cross-entropy on (mixed) labels
        L_sup = mix_ce(logits_a, mix_y, cfg.label_smoothing) + mix_ce(logits_b, mix_y, cfg.label_smoothing)

        # 3) logit exchange (DML). dml_kl detaches the peer, so kl_a only trains A.
        kl_a = dml_kl(logits_a, logits_b, cfg.dml_T) if use_dml else zero
        kl_b = dml_kl(logits_b, logits_a, cfg.dml_T) if use_dml else zero

        # 4) bridge: each net sees the same masked image and predicts the OTHER's hidden tokens
        if use_bridge:
            c_a = f_a.forward_context(x, mask)        # (B, 64, 384), zeros at hidden positions
            c_b = f_b.forward_context(x, mask)
            zhat_b = g_ab(c_a, mask)                  # A's guess of B's tokens
            zhat_a = g_ba(c_b, mask)                  # B's guess of A's tokens
            br_a = bridge_loss(cfg, zhat_b, z_b, mask)   # z_b detached inside -> trains A + g_AB
            br_b = bridge_loss(cfg, zhat_a, z_a, mask)   # z_a detached inside -> trains B + g_BA
        else:
            br_a = br_b = zero

        # 5) per-side ramp and weights
        r_a = aux_ramp(t, cfg.ramp_epochs_a)
        r_b = aux_ramp(t, cfg.ramp_epochs_b)
        L = (L_sup
             + r_a * cfg.alpha_a * kl_a + r_b * cfg.alpha_b * kl_b
             + r_a * cfg.lam_a * br_a + r_b * cfg.lam_b * br_b)
    parts = {"ce": L_sup.detach(), "kl": (kl_a + kl_b).detach(), "bridge": (br_a + br_b).detach()}
    return L, parts


# ============================================================================ training loop
def train(cfg, loaders=None, name="run", verbose=True):
    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = cfg.amp and device == "cuda"
    os.makedirs(cfg.out_dir, exist_ok=True)
    tr, va, te = loaders if loaders is not None else build_loaders(cfg)

    f_a, f_b = ResNet18(cfg).to(device), ViTSmall(cfg).to(device)
    g_ab, g_ba = Predictor(cfg).to(device), Predictor(cfg).to(device)
    nets = (f_a, f_b, g_ab, g_ba)
    if (cfg.lam_a > 0 or cfg.lam_b > 0) and cfg.mask_ratio > 0:
        leakage_check(f_a, "ResNet-18", cfg, device); leakage_check(f_b, "ViT-Small", cfg, device)

    params = [p for net in nets for p in net.parameters()]       # one optimiser for all four
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    total, warm = cfg.epochs * len(tr), cfg.warmup_epochs * len(tr)

    # Model selection: each net is reported at ITS OWN best-validation epoch ("best_ind").
    best = {"val_a": 0.0, "test_a": 0.0, "ep_a": -1, "val_b": 0.0, "test_b": 0.0, "ep_b": -1}
    history, gstep = [], 0
    log_path = os.path.join(cfg.out_dir, f"{name}_s{cfg.seed}_log.json")

    for epoch in range(cfg.epochs):
        t0 = time.time()
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            for grp in opt.param_groups:
                grp["lr"] = cosine_lr(gstep, total, warm, cfg.lr)
            x, mix_y = mix_batch(x, y, cfg)
            L, parts = mutual_step(cfg, nets, x, mix_y, gstep / len(tr))
            if not torch.isfinite(L):
                raise RuntimeError(f"non-finite loss at step {gstep}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(L).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            scaler.step(opt); scaler.update(); gstep += 1
            if verbose and gstep % 50 == 0:
                print(f"e{epoch:02d} s{gstep:05d} L={L.item():.3f} ce={float(parts['ce']):.2f} "
                      f"kl={float(parts['kl']):.2f} bridge={float(parts['bridge']):.2f}", flush=True)

        va_a, va_b = evaluate(f_a, va, device), evaluate(f_b, va, device)
        te_a, te_b = evaluate(f_a, te, device), evaluate(f_b, te, device)
        if va_a > best["val_a"]: best.update(val_a=va_a, test_a=te_a, ep_a=epoch)
        if va_b > best["val_b"]: best.update(val_b=va_b, test_b=te_b, ep_b=epoch)
        history.append({"epoch": epoch, "secs": round(time.time() - t0, 1),
                        "val_a": va_a, "val_b": va_b, "test_a": te_a, "test_b": te_b})
        with open(log_path, "w") as f:
            json.dump({"cfg": asdict(cfg), "best_ind": best, "history": history}, f, indent=1)
        if verbose:
            print(f"== epoch {epoch:02d} {time.time() - t0:.0f}s  val R18/ViT={va_a:.2f}/{va_b:.2f}  "
                  f"test={te_a:.2f}/{te_b:.2f}", flush=True)

    print(f"RESULT [{name} s{cfg.seed}] test at own best-val epoch: ResNet-18 {best['test_a']:.2f} "
          f"(epoch {best['ep_a']}), ViT-Small {best['test_b']:.2f} (epoch {best['ep_b']})", flush=True)
    return nets, best, history


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="headline", choices=sorted(PRESETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run on random data")
    a = ap.parse_args()
    cfg = get_config(a.preset, seed=a.seed)
    if a.epochs:
        cfg = replace(cfg, epochs=a.epochs)
    if a.smoke:
        cfg = replace(cfg, epochs=2, batch_size=8, warmup_epochs=1, num_workers=0, amp=False,
                      out_dir=os.path.join(cfg.out_dir, "smoke"))
        train(cfg, loaders=fake_loaders(cfg), name=f"{a.preset}_smoke")
    else:
        train(cfg, name=a.preset)
