"""
================================================================================
 Cross-Architecture Mutual Learning — COMPLETE one-stop report  —  Tiny-ImageNet
================================================================================
 Three from-scratch peers on a shared 8x8x384 latent grid:
   * CNN   : ResNet-18 (CIFAR-style stem; strides auto-set so 64px lands on 8x8)
   * ViT   : ViT-Small + SPT + LSA (patch=8 @ 64px -> 8x8 tokens) [Lee et al. 2021]
   * Swin  : custom hierarchical windowed-attention transformer (tap the 8x8 stage)

 Communication channels (renamed modes):
   scratch          : alpha=0, lam=0          (each net alone — the floor; = frozen TEACHER)
   dml              : alpha>0, lam=0          (share output logits) [Zhang et al. 2018]
   full             : alpha>0, lam>0, mse     (also share representations, MSE bridge)
   full_contrastive : alpha>0, lam>0, infonce (representation bridge, contrastive) [CRD-style]
   frozen           : teacher (a scratch ckpt, frozen) -> student (one-way KD) [Hinton 2015]

 HONEST JEPA bridge: each net predicts the masked regions of the OTHER's representation.
   CNN  context = sparse-conv (re-mask every block, BN in eval)   [SparK / CNN-JEPA]
   ViT  context = token-drop (encode visible only)                [I-JEPA, Assran 2023]
   Swin context = visible-only windowed attention (key-masked, no shift) -> leak-free
   leakage_check verifies masked->visible leakage == 0 for all three.

 SEEDING (careful, by design):
   * set_seed() seeds python/numpy/torch/cuda + cudnn-deterministic per run.
   * DataLoader: seeded generator + worker_init_fn -> reproducible aug/shuffle order.
   * The train/val split is SEED-INDEPENDENT (fixed manual_seed(0)) so every seed shares the
     SAME val/test partition; seeds vary only init + augmentation + batch order, NOT the data.
   * 3 seeds {0,1,2}; seed is in every output filename so runs never clobber. Report mean +/- std.

 Selection: TEST accuracy at the best-VAL epoch (never select on test). Restart-safe driver.
================================================================================
"""

import os, math, time, json, random, argparse
from dataclasses import dataclass, asdict, field, replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms
from torchvision.models import resnet18, resnet34, resnet50


@dataclass
class Cfg:
    # --- data / output ---
    data_root: str = "./data"               # Tiny-ImageNet-200 lives here (auto-download if absent)
    out_dir: str = "./runs"
    version: str = "complete"
    tag: str = "cnn_vit_full_contrastive"   # set by the driver
    # --- the run ---
    mode: str = "mutual"                     # solo | mutual | frozen | deit (faithful, dist-token) | hardkd (single-head logit-KD control) | fitnets (faithful 2-stage, Romero '15)
    arch_a: str = "cnn"                      # mutual: peer A / solo: the net / frozen: the STUDENT
    arch_b: str = "vit"                      # mutual: peer B (ignored for solo/frozen)
    teacher_arch: str = "vit"               # frozen: which arch is the (frozen, scratch-trained) teacher
    teacher_ckpt: str = ""                   # frozen: path to the teacher's scratch _best.pt
    bridge: str = "infonce"                  # default = pooled fallback; scripts/build_sweep set "infonce_token" = CANONICAL per-token; "mse" = regression
    # --- shared latent geometry ---
    num_classes: int = 200
    img_size: int = 64
    patch: int = 8                           # 64/8 -> 8x8 = 64 tokens (matches grid)
    grid: int = 8
    embed_dim: int = 384
    use_spt: bool = True
    use_lsa: bool = True
    # --- losses / weights ---
    mask_ratio: float = 0.5                  # ABLATION axis: 0.0 (pure align) / 0.5 / 0.75
    alpha: float = 0.5                       # DML-logit weight (ABLATION axis: 0=bridge-only)
    lam: float = 0.5                         # bridge weight (ABLATION axis: 0=dml-only)
    dml_T: float = 1.0
    infonce_tau: float = 0.1
    struct_weight: float = 0.0               # spatial relational channel (token-affinity/Gram); 0=off
    # maturity-annealed bridge (scaffold -> release): bridge target = beta(t)*frozen_mature + (1-beta)*live_peer
    scaffold_epochs: float = 0.0             # epochs to anneal beta 1->0 (cosine); 0 = OFF (target = live peer)
    scaffold_ckpt_a: str = ""                # frozen mature teacher for arch_a (its OWN arch, e.g. solo_cnn best)
    scaffold_ckpt_b: str = ""                # frozen mature teacher for arch_b (its OWN arch, e.g. solo_vit best)
    distill_hard: bool = True                # DeiT baseline (mode="deit"): hard-label distill vs soft-KL
    deit_token: bool = False                  # ViT: add DeiT distillation token (ONLY the deit student)
    var_weight: float = 1.0                  # MSE-bridge collapse hinge (infonce ignores)
    pred_depth: int = 2
    aux_warmup_epochs: int = 15              # fade DML+bridge 0->target so peers stabilize on CE first
    # --- optim / recipe (identical across all variants) ---
    epochs: int = 100
    batch_size: int = 128
    lr: float = 5e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 10
    grad_clip: float = 1.0
    val_fraction: float = 0.1               # fraction of train carved out as val (SEED-INDEPENDENT split)
    randaug: bool = True
    mix_prob: float = 0.5
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 1.0
    label_smoothing: float = 0.1
    # --- infra ---
    amp: bool = True
    grad_ckpt: bool = True
    num_workers: int = 4
    seed: int = 0
    log_every: int = 50
    ckpt_every: int = 1
    resume: bool = True
    collapse_std: float = 0.10
    collapse_cos: float = 0.90
    # --- FitNets two-stage baseline (mode="fitnets"; Romero et al., ICLR 2015) -------------
    # Appended at the END of the dataclass on purpose: every existing Cfg(...) call site uses
    # keywords, so adding fields here cannot change any previously-run configuration.
    fitnets_stage1_epochs: int = 20      # Alg.1 line 4: hint-only pre-training of the guided layer.
                                         #   DEVIATION: the paper early-stops each stage (100 epochs
                                         #   of no val improvement, max 500). We use a fixed split of
                                         #   a 70-epoch budget because 500 epochs is not affordable.
    fitnets_tau: float = 3.0             # Eq.1 relaxation. Appendix A.1.2/A.2/A.4 all state tau = 3.
    fitnets_lambda: float = 4.0          # Eq.2 lambda_0. Appendix A.1.2: "initialized to 4 ..."
    fitnets_lambda_end: float = 1.0      # "... and decayed linearly ... reaching lambda = 1". NOT 0:
                                         #   the soft-teacher term stays on at unit weight forever.
    fitnets_tau_sq: bool = False         # Eq.2 has NO tau^2 factor; True = Hinton's gradient rescaling
    # --- H-GKD objective port (mode="hgkd"; Yang et al. 2023) -----------------------------
    hgkd_queue: int = 50000              # K, FIFO memory queue of teacher embeddings (paper Sec 4.1)
    hgkd_tau: float = 0.009              # similarity temperature (paper Sec 4.1: "0.009 after several
                                         #   experiments" -- tuned for ImageNet-1K with K=50000)
    hgkd_ce: bool = True                 # keep our supervised CE. The PAPER HAS NONE (self-supervised,
                                         #   labels only at downstream fine-tuning). True makes this
                                         #   comparable to our `frozen` control; False is literal.
    hgkd_mask_teacher: bool = False      # RESOLVED by the Appendix pseudo-code: both towers are called
                                         #   on the SAME `imgs` (`T_features = T(imgs)` /
                                         #   `S_features = S(imgs)`), with masking internal to the
                                         #   sparse-conv student. So the teacher reads the FULL image.
                                         #   Kept as a flag only to test the alternative reading.
    # --- MCL port (mode="mcl"; Yang et al., AAAI 2022) -------------------------------------
    # Values follow the official repo (github.com/winycg/MCL: losses/cifar_sup_mcl_loss.py,
    # main_cifar.py, dataset/class_sampler.py, scripts/train_cifar_mcl.sh).
    mcl_feat_dim: int = 128              # --feat_dim; Sec "Training complexity": "128-d embedding"
    mcl_tau: float = 0.1                 # --tau, temperature of the contrastive distributions
    mcl_kd_T: float = 3.0                # --kd_T for the KL in the SOFT terms. Applied on top of
                                         #   logits already divided by tau, so the effective
                                         #   temperature is 0.1*3 = 0.3, as the paper states.
    mcl_m_per_class: int = 2             # MPerClassSampler(m=2): batch 128 -> 64 classes x 2, so
                                         #   every anchor has exactly ONE same-class positive and
                                         #   126 negatives -- the paper's stated composition.
    mcl_alpha: float = 0.1               # weight on L_VCL   (train_cifar_mcl.sh --alpha 0.1)
    mcl_gamma: float = 1.0               # weight on L_SoftVCL (--gamma 1.)
    mcl_beta: float = 0.1                # weight on L_ICL   (--beta 0.1)
    mcl_lam: float = 1.0                 # weight on L_SoftICL (--lam 1.)
    mcl_logit_distill: bool = False      # --logit-distill: the "+Logit" variant, each net's logits
                                         #   distilled toward the DETACHED ensemble mean. Plain MCL
                                         #   (train_cifar_mcl.sh, Tables 3/6/7) leaves this OFF.
    # --- CRD port (mode="crd"; Tian et al., ICLR 2020) -------------------------------------
    # Values follow the paper's Appendix 6.4 and the official code (github.com/HobbitLong/
    # RepDistiller: crd/criterion.py, crd/memory.py, train_student.py, dataset/cifar100.py).
    crd_feat_dim: int = 128              # --feat_dim, the projection space
    crd_k: int = 16384                   # --nce_k. Sec 4.5: "we use N = 16384 for reporting the
                                         #   accuracy while in practice N = 4096 should suffice"
                                         #   (<0.1% error difference). See the memory note in
                                         #   train_crd -- 16384 costs ~2.1 GB of gather buffers.
    crd_t: float = 0.1                   # --nce_t. Sec 4.5: "All experiments but those on
                                         #   ImageNet use a temperature of 0.1. For ImageNet, we
                                         #   use tau = 0.07." The REPO default is 0.07 (ImageNet);
                                         #   Tiny-ImageNet is CIFAR-scale, so 0.1 is the right one.
    crd_m: float = 0.5                   # --nce_m, momentum for the memory update
    crd_beta: float = 0.8                # Appendix 6.4 Eq.27 L = L_ce + beta*L_distill; "CRD:
                                         #   beta = 0.8, in general beta in [0.5, 1.5] works"
    crd_gamma: float = 1.0               # -r, weight on the cross-entropy term (repo default)
    crd_alpha: float = 0.0               # -a, weight on Hinton KD. README runs pure CRD with
                                         #   `-a 0 -b 0.8`. To reproduce the CRD+KD row use
                                         #   crd_alpha=1.0 AND dml_T=4 (repo --kd_T default 4);
                                         #   train_crd warns if alpha>0 is left at dml_T=1.
    # --- OFA-KD port (mode="ofa"; Hao et al., NeurIPS 2023) --------------------------------
    # Values follow the OFFICIAL implementation (github.com/Hao840/OFAKD), which differs from
    # the paper's Eq.6 -- see ofa_loss() for the exact discrepancy.
    ofa_gamma: float = 1.5               # `ofa_eps`. CORRECTED from 1.1: Fig.3 (gamma ablation)
                                         #   PEAKS at gamma=1.4 for BOTH directions (incl. our R50->DeiT
                                         #   CNN->ViT subplot), and the paper's MAIN ImageNet results use
                                         #   1.5 (README `--ofa-eps 1.5`). gamma=1.1 appears only in the
                                         #   Sec 4.3 loss-scaling ablation and is ~0.4pt BELOW peak ->
                                         #   it handicaps OFA (paper itself warns "improper setting ...
                                         #   inferior performance"). 1.5 = official near-optimal, fair.
    ofa_stages: str = "1,2,3,4"          # train.py default --ofa-stage 1 2 3 4 (Table 3: best)
    ofa_gt_weight: float = 1.0           # train.py --gt-loss-weight
    ofa_kd_weight: float = 1.0           # train.py --kd-loss-weight  (OFA loss on FINAL logits)
    ofa_branch_weight: float = 1.0       # train.py --ofa-loss-weight (OFA loss summed over branches)
    ofa_temperature: float = 1.0         # train.py --ofa-temperature. The paper never mentions a
                                         #   temperature at all; the official default is 1 (= none).
    ofa_grad_clip: float = 5.0           # Sec 4.3 Table 4: "the best configuration is setting the
                                         #   scale factor to 1 and the maximum gradient norm to 5",
                                         #   adopted "in all experiments". Overrides cfg.grad_clip.
    hgkd_feat_norm: str = "l2_token"     # "output norm teacher features" / "output norm student
                                         #   features" (Appendix). BOTH losses run on NORMALISED
                                         #   features -- L_feat is NOT a raw-coordinate MSE.
                                         #   l2_token | layer | none (none = the pre-appendix reading).


# ============================ seeding ============================
def set_seed(s):
    os.environ["PYTHONHASHSEED"] = str(s)
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(_):
    ws = torch.initial_seed() % 2**32
    np.random.seed(ws); random.seed(ws)


# ============================ CNN encoder (ResNet) ============================
_RESNETS = {"resnet18": resnet18, "resnet34": resnet34, "resnet50": resnet50}


class CNNEncoder(nn.Module):
    """ResNet (CIFAR stem). Strides auto-set so an img_size input lands natively on the
    grid x grid token map (64px -> keep standard strides; 32px -> de-stride layer4)."""
    def __init__(self, cfg, arch="resnet18"):
        super().__init__()
        m = _RESNETS[arch](weights=None)
        m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)         # CIFAR stem (3x3, stride 1)
        m.maxpool = nn.Identity()
        # CIFAR stem => downsampling happens at layer2/3/4 (stride 2 each) = total /8.
        n_down = round(math.log2(cfg.img_size / cfg.grid))      # 64/8 -> 3 ; 32/8 -> 2
        for layer in [m.layer4, m.layer3][: max(0, 3 - n_down)]:  # de-stride the last (3-n_down) stages
            for mod in layer[0].modules():
                if isinstance(mod, nn.Conv2d) and mod.stride == (2, 2):
                    mod.stride = (1, 1)
        feat = m.fc.in_features
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu)
        self.layer1, self.layer2, self.layer3, self.layer4 = m.layer1, m.layer2, m.layer3, m.layer4
        self.proj = nn.Conv2d(feat, cfg.embed_dim, 1)
        self.head = nn.Linear(feat, cfg.num_classes)
        self.grid = cfg.grid

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        logits = self.head(x.mean(dim=(2, 3)))
        t = self.proj(x)
        if t.shape[-1] != self.grid:
            t = F.interpolate(t, size=(self.grid, self.grid), mode="bilinear", align_corners=False)
        return t.flatten(2).transpose(1, 2), logits

    def forward_feat(self, x):
        """PENULTIMATE feature + logits. This is CRD's `feat[-1]` -- train_student.py sets
        `opt.t_dim = feat_t[-1].shape[1]`, the post-global-pool, pre-classifier vector (512 for
        ResNet-18). The logits returned here are bit-identical to forward()'s."""
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        f = x.mean(dim=(2, 3))
        return f, self.head(f)

    def forward_hint(self, x):
        """FitNets HINT (Romero et al. 2015, Sec 2.2): the output of the teacher's MIDDLE
        hidden layer -- "we choose the hint to be the middle layer of the teacher network".
        A ResNet has four residual stages, so the middle is the output of layer2. At 64px
        with the CIFAR stem that is (B, 128, 32, 32). No projection, no pooling, no norm:
        the hint is the raw intermediate activation the paper regresses onto."""
        x = self.stem(x)
        x = self.layer1(x)
        return self.layer2(x)

    def forward_guided(self, x):
        """FitNets GUIDED layer when the CNN is the STUDENT -- same middle-of-network rule,
        returned as a (B, C, H, W) map for the regressor."""
        return self.forward_hint(x)

    def guided_parameters(self):
        """Parameters "from the first layer up to the guided layer" (Alg.1 line 4): stem +
        layer1 + layer2. layer3/layer4/proj/head are excluded and never run in stage 1."""
        return list(self.stem.parameters()) + list(self.layer1.parameters()) + \
            list(self.layer2.parameters())

    @staticmethod
    def _remask(feat, keep8):
        k = F.interpolate(keep8, size=feat.shape[-2:], mode="nearest")
        return feat * k

    def forward_context(self, x, mask):
        """Sparse-conv visible-only context: zero masked pixels, re-mask after every block,
        run BN in EVAL during the masked pass (no running-stat pollution)."""
        if mask is None or not bool(mask.any()):
            return self.forward(x)[0]
        B, g = x.size(0), self.grid
        keep8 = (~mask).float().view(B, 1, g, g)
        x = x * F.interpolate(keep8, size=x.shape[-2:], mode="nearest")
        bns = [m for m in self.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        prev = [b.training for b in bns]
        for b in bns:
            b.eval()
        try:
            x = self.stem(x); x = self._remask(x, keep8)
            for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
                for block in layer:
                    x = block(x); x = self._remask(x, keep8)
            t = self.proj(x); t = self._remask(t, keep8)
        finally:
            for b, p in zip(bns, prev):
                b.train(p)
        if t.shape[-1] != g:
            t = F.interpolate(t, size=(g, g), mode="bilinear", align_corners=False)
            t = self._remask(t, keep8)
        return t.flatten(2).transpose(1, 2)


# ============================ ViT encoder (SPT + LSA) ============================
class MHSA(nn.Module):
    def __init__(self, dim, heads=6, lsa=False):
        super().__init__()
        self.heads, self.dh = heads, dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.lsa = lsa
        self.scale = nn.Parameter(torch.tensor(self.dh ** -0.5)) if lsa else self.dh ** -0.5

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if self.lsa:
            diag = torch.eye(N, device=x.device, dtype=torch.bool)
            attn = attn.masked_fill(diag, float("-inf"))
        attn = attn.softmax(-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, dim, heads=6, mlp=4.0, lsa=False):
        super().__init__()
        self.n1 = nn.LayerNorm(dim); self.attn = MHSA(dim, heads, lsa=lsa)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp)), nn.GELU(), nn.Linear(int(dim * mlp), dim))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class SPT(nn.Module):
    def __init__(self, in_ch, dim, patch):
        super().__init__()
        self.s = max(1, patch // 2)
        self.proj = nn.Conv2d(in_ch * 5, dim, patch, patch)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        s = self.s
        shifts = [(s, s), (s, -s), (-s, s), (-s, -s)]
        xs = [x] + [torch.roll(x, shifts=sh, dims=(2, 3)) for sh in shifts]
        x = torch.cat(xs, dim=1)
        return self.norm(self.proj(x).flatten(2).transpose(1, 2))


class ViTEncoder(nn.Module):
    def __init__(self, cfg, depth=12, heads=6):
        super().__init__()
        self.use_spt = cfg.use_spt
        self.patch_embed = SPT(3, cfg.embed_dim, cfg.patch) if cfg.use_spt \
            else nn.Conv2d(3, cfg.embed_dim, cfg.patch, cfg.patch)
        n = cfg.grid * cfg.grid
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, cfg.embed_dim))
        self.blocks = nn.ModuleList([Block(cfg.embed_dim, heads, lsa=cfg.use_lsa) for _ in range(depth)])
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.head = nn.Linear(cfg.embed_dim, cfg.num_classes)
        self.grad_ckpt = cfg.grad_ckpt
        nn.init.trunc_normal_(self.pos, std=0.02); nn.init.trunc_normal_(self.cls, std=0.02)
        # DeiT distillation token — created LAST + gated so a non-deit ViT is bit-identical to before
        # (adding params here consumes RNG only after every shared param is already initialised).
        self.deit_token = getattr(cfg, "deit_token", False)
        if self.deit_token:
            self.dist = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
            self.dist_pos = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
            self.dist_head = nn.Linear(cfg.embed_dim, cfg.num_classes)
            nn.init.trunc_normal_(self.dist, std=0.02); nn.init.trunc_normal_(self.dist_pos, std=0.02)

    def _run(self, seq):
        for blk in self.blocks:
            seq = torch.utils.checkpoint.checkpoint(blk, seq, use_reentrant=False) \
                if (self.grad_ckpt and self.training) else blk(seq)
        return self.norm(seq)

    def forward(self, x):
        x = self.patch_embed(x) if self.use_spt else self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], 1) + self.pos
        x = self._run(x)
        return x[:, 1:], self.head(x[:, 0])

    def _guided_map(self, x, depth):
        """Run patch-embed + the first `depth` blocks and return the PATCH tokens as a
        spatial map (B, D, g, g).

        Two deliberate choices, both required for faithfulness to FitNets Sec 2.2:
          * self.norm is NOT applied. That LayerNorm belongs to the network's OUTPUT; a
            hint/guided layer is a raw intermediate hidden activation.
          * the CLS token is dropped -- the hint is a spatial feature map, and CLS has no
            spatial position to align with the teacher's conv grid."""
        x = self.patch_embed(x) if self.use_spt else self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], 1) + self.pos
        for blk in self.blocks[:depth]:
            x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False) \
                if (self.grad_ckpt and self.training) else blk(x)
        tok = x[:, 1:]
        B, N, D = tok.shape; g = int(round(N ** 0.5))
        return tok.transpose(1, 2).reshape(B, D, g, g)

    def forward_hint(self, x):
        """FitNets HINT when the ViT is the TEACHER: middle block (6 of 12)."""
        return self._guided_map(x, len(self.blocks) // 2)

    def forward_guided(self, x):
        """FitNets GUIDED layer when the ViT is the STUDENT: middle block (6 of 12).
        "Similarly, we choose the guided layer to be the middle layer of the student
        network." Only these blocks (plus patch-embed/cls/pos) are trained in stage 1."""
        return self._guided_map(x, len(self.blocks) // 2)

    def guided_parameters(self):
        """Exactly the parameters "from the first layer up to the guided layer" (Alg.1 line 4).
        Anything after the guided block -- later blocks, the output norm, the classifier -- is
        excluded, and is not even executed during stage 1."""
        ps = list(self.patch_embed.parameters()) + [self.cls, self.pos]
        for blk in self.blocks[:len(self.blocks) // 2]:
            ps += list(blk.parameters())
        return ps

    def forward_feat(self, x):
        """PENULTIMATE feature + logits -- CRD's `feat[-1]`. For a ViT that is the post-norm cls
        token (384 for ViT-Small), the vector the classifier reads. Logits are bit-identical to
        forward()'s."""
        x = self.patch_embed(x) if self.use_spt else self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], 1) + self.pos
        x = self._run(x)
        f = x[:, 0]
        return f, self.head(f)

    def forward_ofa(self, x, idxs):
        """OFA-KD student forward: final logits plus the hidden token sequence after each
        requested block. Mirrors `custom_forward/vision_transformer.py` in the official repo,
        where `feat` is appended AFTER every block and the exit branches index into that list.
        The captured state is the full [cls, patches] sequence and is taken BEFORE self.norm,
        exactly as `feat.append(x)` does there (the final norm is applied only on the main path)."""
        want = set(idxs)
        x = self.patch_embed(x) if self.use_spt else self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], 1) + self.pos
        feats = {}
        for i, blk in enumerate(self.blocks):
            x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False) \
                if (self.grad_ckpt and self.training) else blk(x)
            if i in want:
                feats[i] = x
        x = self.norm(x)
        return self.head(x[:, 0]), feats

    def forward_deit(self, x):
        """DeiT distillation-token forward: [cls, dist, patches] through the same blocks; returns
        (class-head logits, distillation-head logits). LSA's diagonal mask is length-agnostic, so
        the extra token needs no other change. The class token still owns self.head (so a deit ViT
        can be loaded/used as a normal classifier via forward())."""
        B = x.size(0)
        p = self.patch_embed(x) if self.use_spt else self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls.expand(B, -1, -1) + self.pos[:, :1, :]
        dist = self.dist.expand(B, -1, -1) + self.dist_pos
        patches = p + self.pos[:, 1:, :]
        seq = self._run(torch.cat([cls, dist, patches], 1))
        return self.head(seq[:, 0]), self.dist_head(seq[:, 1])

    @torch.no_grad()
    def deit_predict(self, x):
        """DeiT test-time fusion: argmax over softmax(class) + softmax(dist) (the reported metric)."""
        c, d = self.forward_deit(x)
        return c.float().softmax(-1) + d.float().softmax(-1)

    def forward_context(self, x, mask):
        if mask is None or not bool(mask.any()):
            return self.forward(x)[0]
        B = x.size(0); D = self.pos.size(-1); N = self.pos.size(1) - 1; g = int(N ** 0.5)
        keep8 = (~mask).float().view(B, 1, g, g)
        x = x * F.interpolate(keep8, size=x.shape[-2:], mode="nearest")
        tokens = self.patch_embed(x) if self.use_spt else self.patch_embed(x).flatten(2).transpose(1, 2)
        vis = ~mask
        nv = N - int(mask[0].sum().item())
        vis_idx = vis.float().argsort(dim=1, descending=True)[:, :nv]
        gidx = vis_idx.unsqueeze(-1).expand(-1, -1, D)
        tok_vis = torch.gather(tokens, 1, gidx)
        pos_vis = torch.gather(self.pos[:, 1:, :].expand(B, -1, -1), 1, gidx)
        cls = self.cls.expand(B, -1, -1) + self.pos[:, :1, :]
        seq = self._run(torch.cat([cls, tok_vis + pos_vis], 1))
        ctx_vis = seq[:, 1:, :]
        full = torch.zeros(B, N, D, device=x.device, dtype=ctx_vis.dtype)
        full.scatter_(1, gidx, ctx_vis)
        return full


# ============================ Swin encoder (custom) ============================
def window_partition(x, ws):                      # x: B,H,W,C -> (nW*B, ws*ws, C)
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, C)


def window_reverse(win, ws, H, W, B):             # (nW*B, ws*ws, C) -> B,H,W,C
    x = win.view(B, H // ws, W // ws, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WinAttn(nn.Module):
    """Windowed MHSA with the official Swin relative position bias (Liu et al. 2021, Eq.4 /
    Sec 3.2). B[i,j] = bias_table[index(i,j)], a learnable (2*ws-1)^2 x heads table indexed by
    each pair of positions' relative (dy,dx) inside the window, shared across all windows of
    THIS block (not across blocks -- each SwinBlock owns its own table, exactly as the official
    WindowAttention module does). Window size can differ per stage here (Tiny-ImageNet's 64px
    input forces smaller windows than the official 224px/ws=7 recipe -- see SwinEncoder), so the
    table is sized from THIS block's own `ws`, not a global constant."""
    def __init__(self, dim, heads, ws):
        super().__init__()
        self.heads, self.dh, self.scale = heads, dim // heads, (dim // heads) ** -0.5
        self.ws = ws
        self.qkv = nn.Linear(dim, dim * 3); self.proj = nn.Linear(dim, dim)
        # --- relative position bias table + index (official construction) ---
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * ws - 1) * (2 * ws - 1), heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        coords = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing="ij"))
        coords_flat = torch.flatten(coords, 1)                       # 2, ws*ws
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]       # 2, N, N
        rel = rel.permute(1, 2, 0).contiguous()                       # N, N, 2
        rel[:, :, 0] += ws - 1; rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        self.register_buffer("relative_position_index", rel.sum(-1), persistent=False)  # N, N

    def forward(self, x, bias=None):              # x: (nWB, L, C); bias: additive (nWB,1,L,L) or (nWB,1,1,L)
        Bn, L, C = x.shape
        qkv = self.qkv(x).reshape(Bn, L, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        rpb = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        rpb = rpb.view(self.ws * self.ws, self.ws * self.ws, -1).permute(2, 0, 1).contiguous()
        attn = attn + rpb.unsqueeze(0)                                 # broadcast over nWB
        if bias is not None:
            attn = attn + bias
        attn = attn.softmax(-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(Bn, L, C))


class SwinBlock(nn.Module):
    """Windowed transformer block. Full forward supports cyclic shift (true Swin);
    masked context uses NO shift + a key-visibility mask (leak-free)."""
    def __init__(self, dim, heads, ws, shift, res, mlp=4.0):
        super().__init__()
        self.ws, self.shift, self.res, self.dim = ws, shift, res, dim
        self.n1 = nn.LayerNorm(dim); self.attn = WinAttn(dim, heads, ws)   # ws needed for RPB table
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp)), nn.GELU(), nn.Linear(int(dim * mlp), dim))
        if shift > 0:                              # precompute cyclic-shift attn mask
            self.register_buffer("attn_mask", self._shift_mask(res, ws, shift), persistent=False)
        else:
            self.attn_mask = None

    @staticmethod
    def _shift_mask(res, ws, shift):
        img = torch.zeros(1, res, res, 1)
        h = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
        cnt = 0
        for hs in h:
            for wsl in h:
                img[:, hs, wsl, :] = cnt; cnt += 1
        win = window_partition(img, ws).squeeze(-1)        # (nW, ws*ws)
        m = win.unsqueeze(1) - win.unsqueeze(2)            # (nW, L, L)
        return m.masked_fill(m != 0, -100.0).masked_fill(m == 0, 0.0)

    def forward(self, x, keep=None):              # x: B,H*W,C ; keep: B,H*W bool (visible) for context
        B, L, C = x.shape; H = W = self.res; ws = self.ws
        sc = x
        x = self.n1(x).view(B, H, W, C)
        ctx = keep is not None
        shift = 0 if ctx else self.shift
        if shift > 0:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
        xw = window_partition(x, ws)              # (nWB, ws*ws, C)
        nW = (H // ws) * (W // ws)
        bias = None
        if shift > 0 and self.attn_mask is not None:
            bias = self.attn_mask.unsqueeze(1).repeat(B, 1, 1, 1)   # (nWB,1,L,L)
        if ctx:                                   # key-visibility mask: no query attends masked keys
            kv = window_partition(keep.view(B, H, W, 1).float(), ws).squeeze(-1)  # (nWB, ws*ws)
            kbias = (1.0 - kv).unsqueeze(1).unsqueeze(1) * (-100.0)               # (nWB,1,1,L)
            bias = kbias if bias is None else bias + kbias
        xw = self.attn(xw, bias)
        x = window_reverse(xw, ws, H, W, B)
        if shift > 0:
            x = torch.roll(x, shifts=(shift, shift), dims=(1, 2))
        x = x.view(B, L, C)
        x = sc + x
        x = x + self.mlp(self.n2(x))
        return x


class PatchMerge(nn.Module):
    def __init__(self, dim, res):
        super().__init__()
        self.res = res; self.norm = nn.LayerNorm(4 * dim); self.lin = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x):                         # B, H*W, C -> B, H/2*W/2, 2C
        B, L, C = x.shape; H = W = self.res
        x = x.view(B, H, W, C)
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], -1)
        return self.lin(self.norm(x.view(B, -1, 4 * C)))


class SwinEncoder(nn.Module):
    """Custom Swin-Tiny-ish for 64px. patch4 -> 16x16(C) -> merge -> 8x8(2C) [BRIDGE TAP]
    -> merge -> 4x4(4C) -> merge -> 2x2(8C) -> head. Bridge tokens = projected 8x8 stage."""
    def __init__(self, cfg, C=96, depths=(2, 2, 6, 2), heads=(3, 6, 12, 24), ws=4):
        super().__init__()
        self.grid = cfg.grid
        self.patch = nn.Conv2d(3, C, 4, 4)                    # 64 -> 16x16
        res = cfg.img_size // 4                               # 16
        dims = [C, 2 * C, 4 * C, 8 * C]
        ress = [res, res // 2, res // 4, res // 8]            # 16, 8, 4, 2
        self.stages = nn.ModuleList()
        self.merges = nn.ModuleList()
        for i, (d, hd, r) in enumerate(zip(depths, heads, ress)):
            wsi = min(ws, r)
            blocks = nn.ModuleList([
                SwinBlock(dims[i], hd, wsi, shift=(0 if (j % 2 == 0 or wsi == r) else wsi // 2), res=r)
                for j in range(d)])
            self.stages.append(blocks)
            self.merges.append(PatchMerge(dims[i], r) if i < 3 else None)
        self.bridge_proj = nn.Linear(dims[1], cfg.embed_dim)  # tap stage1 (8x8, dim 2C=192) -> D
        self.norm = nn.LayerNorm(dims[-1]); self.head = nn.Linear(dims[-1], cfg.num_classes)
        self.ress = ress

    def _stage(self, x, i, keep=None):
        for blk in self.stages[i]:
            x = blk(x, keep=keep)
        return x

    def _embed(self, x):
        return self.patch(x).flatten(2).transpose(1, 2)       # B, 16*16, C

    def forward(self, x):
        x = self._embed(x)
        x = self._stage(x, 0)
        x = self.merges[0](x)                                 # -> 8x8, 2C
        x = self._stage(x, 1)
        bridge = self.bridge_proj(x)                          # B, 64, D
        x = self.merges[1](x); x = self._stage(x, 2)
        x = self.merges[2](x); x = self._stage(x, 3)
        x = self.norm(x).mean(1)
        return bridge, self.head(x)

    def forward_context(self, x, mask):
        if mask is None or not bool(mask.any()):
            return self.forward(x)[0]
        B, g = x.size(0), self.grid
        keep8 = (~mask).view(B, g, g)                         # B,8,8 visible
        keep_pix = (~mask).float().view(B, 1, g, g)
        x = x * F.interpolate(keep_pix, size=x.shape[-2:], mode="nearest")
        # visibility at 16x16 = 2x-upsample of the 8x8 mask (uniform 2x2 blocks -> merge-safe)
        keep16 = F.interpolate(keep_pix, size=(self.ress[0], self.ress[0]), mode="nearest")
        keep16 = (keep16.view(B, -1) > 0.5)                   # B, 256
        x = self._embed(x)
        x = self._stage(x, 0, keep=keep16)
        x = self.merges[0](x)                                 # -> 8x8, 2C ; visibility now == keep8
        keep64 = keep8.reshape(B, -1)                         # B,64
        x = self._stage(x, 1, keep=keep64)
        bridge = self.bridge_proj(x) * keep64.unsqueeze(-1).float()
        return bridge

    def forward_feat(self, x):
        """PENULTIMATE feature + logits -- CRD's/MCL's `feat[-1]`: the post-final-norm, globally
        pooled vector the classifier reads (dims[-1] = 8C = 768 for C=96) -- exactly the official
        Swin head's input (LayerNorm -> global average pool -> Linear, SwinTransformer.forward_
        features). Logits are bit-identical to forward()'s."""
        x = self._embed(x)
        x = self._stage(x, 0)
        x = self.merges[0](x); x = self._stage(x, 1)
        x = self.merges[1](x); x = self._stage(x, 2)
        x = self.merges[2](x); x = self._stage(x, 3)
        f = self.norm(x).mean(1)
        return f, self.head(f)

    def forward_hint(self, x):
        """FitNets HINT (Romero et al. 2015, Sec 2.2) when Swin is the TEACHER. Swin, like the
        CNN, is organised in STAGES (not a uniform block stack like the ViT), so this mirrors
        CNNEncoder's stage-based convention -- CNNEncoder taps after layer2, i.e. 2 of its 4
        stages -- rather than ViT's block-count convention: here the tap is after STAGE 1 (2 of
        4 stages done), which also happens to be exactly the network's own JEPA bridge tap point
        (8x8 grid, 2C=192 channels): a natural, architecturally-motivated midpoint, not a
        coincidence of convenience. Returned RAW -- no bridge_proj, no norm, no pooling -- as a
        (B, 2C, 8, 8) spatial map, matching every other forward_hint's "raw activation" contract."""
        x = self._embed(x)
        x = self._stage(x, 0)
        x = self.merges[0](x)
        x = self._stage(x, 1)                       # (B, 64, 2C) == the JEPA bridge tap point
        B, N, C = x.shape
        g = int(round(N ** 0.5))
        return x.transpose(1, 2).reshape(B, C, g, g)

    def forward_guided(self, x):
        """FitNets GUIDED layer when Swin is the STUDENT -- identical tap point (Sec 2.2:
        "we choose the guided layer to be the middle layer of the student network")."""
        return self.forward_hint(x)

    def guided_parameters(self):
        """Parameters "from the first layer up to the guided layer" (Alg.1 line 4): patch embed
        + stage0 + merge0 + stage1. stage2/stage3/bridge_proj/norm/head are excluded and never
        run in stage 1 -- mirrors CNNEncoder.guided_parameters' stage-based cut exactly."""
        ps = list(self.patch.parameters())
        for blk in self.stages[0]:
            ps += list(blk.parameters())
        ps += list(self.merges[0].parameters())
        for blk in self.stages[1]:
            ps += list(blk.parameters())
        return ps


ENCODERS = {"cnn": CNNEncoder, "vit": ViTEncoder, "swin": SwinEncoder}
_CNN_ARCH = {"cnn": "resnet18"}


def make_encoder(arch, cfg):
    if arch == "cnn":
        return CNNEncoder(cfg, arch="resnet18")
    return ENCODERS[arch](cfg)


# ============================ predictor + losses ============================
class Predictor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        n = cfg.grid * cfg.grid
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.pos = nn.Parameter(torch.zeros(1, n, cfg.embed_dim))
        self.blocks = nn.ModuleList([Block(cfg.embed_dim) for _ in range(cfg.pred_depth)])
        self.norm = nn.LayerNorm(cfg.embed_dim)
        nn.init.trunc_normal_(self.mask_token, std=0.02); nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, ctx, mask):
        if mask is None:
            x = ctx + self.pos
        else:
            x = torch.where(mask.unsqueeze(-1), self.mask_token, ctx) + self.pos
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


def sample_mask(B, grid, ratio, device):
    n = grid * grid; k = int(round(ratio * n))
    m = torch.zeros(B, n, dtype=torch.bool, device=device)
    if k > 0:
        idx = torch.rand(B, n, device=device).argsort(1)[:, :k]
        m.scatter_(1, idx, True)
    return m, k


def jepa_loss(pred, target, mask):
    target = F.layer_norm(target, (target.size(-1),))
    diff = (pred - target.detach()).pow(2).mean(-1)
    w = mask.float() if (mask is not None and mask.any()) else torch.ones_like(diff)
    return (diff * w).sum() / w.sum().clamp(min=1)


def var_loss(pred, mask):
    p = pred[mask] if (mask is not None and mask.any()) else pred.reshape(-1, pred.size(-1))
    std = torch.sqrt(p.float().var(dim=0) + 1e-4)
    return F.relu(1.0 - std).mean()


def infonce_loss(pred, target, mask, tau=0.1):
    target = target.detach()
    if mask is not None and mask.any():
        w = mask.float().unsqueeze(-1); denom = w.sum(dim=1).clamp(min=1.0)
        p = (pred * w).sum(1) / denom; t = (target * w).sum(1) / denom
    else:
        p = pred.mean(1); t = target.mean(1)
    p = F.normalize(p.float(), dim=1); t = F.normalize(t.float(), dim=1)
    logits = (p @ t.t()) / tau
    labels = torch.arange(p.size(0), device=p.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def mse_pool_loss(pred, target, mask):
    """POOLED regression control for the scoring ablation. Pools the masked positions to one
    vector per image and L2-normalises BOTH sides — byte-for-byte the same representation as
    infonce_loss — then scores with squared error instead of a contrastive objective (no
    negatives). infonce_loss vs mse_pool_loss therefore differ ONLY in whether batch negatives
    are used, with pooling and normalisation held fixed; this is the clean test of whether the
    gain is contrastive scoring rather than global pooling. No variance term is needed: each
    image regresses to its own fixed, distinct target, so the prediction cannot collapse."""
    target = target.detach()
    if mask is not None and mask.any():
        w = mask.float().unsqueeze(-1); denom = w.sum(dim=1).clamp(min=1.0)
        p = (pred * w).sum(1) / denom; t = (target * w).sum(1) / denom
    else:
        p = pred.mean(1); t = target.mean(1)
    p = F.normalize(p.float(), dim=1); t = F.normalize(t.float(), dim=1)
    return (p - t).pow(2).sum(-1).mean()


def infonce_token_loss(pred, target, mask, tau=0.1):
    """PER-TOKEN contrastive control for the pooling ablation. Identical scoring to
    infonce_loss (L2-normalise, cosine, symmetric InfoNCE, temperature tau) but every masked
    token is its own instance — no pooling. Its positive is the target token at the same
    position of the same image; its negatives are all other masked tokens in the batch (across
    positions and images). Comparing this to the per-token regression bridge isolates the
    contrastive term at token granularity, complementing mse_pool_loss at image granularity."""
    target = target.detach()
    if mask is not None and mask.any():
        m = mask.bool()
        p = pred[m]; t = target[m]                        # (K, D): masked tokens as instances
    else:
        p = pred.reshape(-1, pred.size(-1)); t = target.reshape(-1, target.size(-1))
    p = F.normalize(p.float(), dim=1); t = F.normalize(t.float(), dim=1)
    logits = (p @ t.t()) / tau
    labels = torch.arange(p.size(0), device=p.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def struct_loss(ta, tb):
    """SPATIAL RELATIONAL bridge (the third channel: class -> image -> spatial).

    Each network turns its 64 spatial tokens into a within-image self-affinity (Gram) matrix
    G = Zh Zh^T of pairwise cosine similarities (tokens L2-normalised), G in [-1,1]^{64x64}.
    G says WHICH spatial positions the network treats as alike -- the locality structure a CNN
    gets from convolution and a from-scratch ViT lacks. Two properties make it the right object:
      * Basis-robust: G is invariant to any orthogonal change of the feature basis,
        (Zh Q)(Zh Q)^T = Zh Zh^T, so -- exactly like the pooled InfoNCE bridge -- it never
        demands a shared coordinate frame between the two architectures.
      * Spatial: unlike the pooled bridge (which averages the 64 tokens into one vector and
        discards the grid), G keeps the full 8x8 structure, so it transfers the locality the
        pooled bridge throws away.
    Bidirectional with a stop-gradient on the target: each peer reproduces the OTHER's spatial
    affinity. Matching a structured, non-trivial target rules out collapse (a constant grid has
    the all-ones affinity, which does not match the CNN's). Loss = mean Frobenius error / 64^2.
    Computed on the full forward passes (ta, tb) already available, so it adds no forward pass
    and no predictor."""
    def gram(z):
        z = F.normalize(z.float(), dim=-1)                    # unit-norm each token
        return z @ z.transpose(1, 2)                          # (B, 64, 64) cosine affinities
    Ga, Gb = gram(ta), gram(tb)
    n = Ga.size(-1) ** 2
    l_b = (Gb - Ga.detach()).pow(2).sum((1, 2)).mean() / n    # peer B reproduces A's structure
    l_a = (Ga - Gb.detach()).pow(2).sum((1, 2)).mean() / n    # peer A reproduces B's structure
    return 0.5 * (l_a + l_b)


def scaffold_target(frozen_grid, live_grid, beta):
    """Maturity-annealed bridge target (scaffold -> release). Convex blend, per token on the unit
    sphere, of a FROZEN mature teacher's grid and the LIVE co-adapting peer's grid:
        z*(t) = beta * norm(frozen) + (1 - beta) * norm(live),   beta: 1 -> 0 over training.
    Early (beta~1) the weak peer chases a stable, high-MI mature target (the frozen-KD regime);
    late (beta=0) it chases the live peer (the mutual regime) -- so frozen-KD and mutual-KD are the
    two endpoints of one schedule. Per-token L2-normalisation puts both grids on a common scale, so
    beta is a genuine interpolation of directions; the bridge loss re-normalises and DETACHES
    (stop-grad) the result, exactly as it does the un-scaffolded peer target. The caller guards
    beta>0, so beta==0 passes the raw live grid through byte-identically to the anchor run."""
    tf = F.normalize(frozen_grid.float(), dim=-1)
    tl = F.normalize(live_grid.float(), dim=-1)
    return beta * tf + (1.0 - beta) * tl


def dml_kl(p_logits, peer_logits, T):
    p = F.log_softmax(p_logits / T, -1); q = F.softmax(peer_logits.detach() / T, -1)
    return F.kl_div(p, q, reduction="batchmean") * (T * T)


@torch.no_grad()
def collapse_stats(tok):
    t = tok.detach().float()
    per_feat_std = t.std(dim=(0, 1)).mean().item()
    n = F.normalize(t.reshape(-1, t.size(-1)), dim=-1)
    centroid = F.normalize(n.mean(0, keepdim=True), dim=-1)
    return per_feat_std, (n * centroid).sum(-1).mean().item()


def mix_batch(x, y, cfg):
    if random.random() >= cfg.mix_prob:
        return x, (y, y, 1.0)
    perm = torch.randperm(x.size(0), device=x.device)
    if random.random() < 0.5 and cfg.mixup_alpha > 0:
        lam = float(np.random.beta(cfg.mixup_alpha, cfg.mixup_alpha))
        x = lam * x + (1 - lam) * x[perm]
    else:
        lam = float(np.random.beta(cfg.cutmix_alpha, cfg.cutmix_alpha))
        H, W = x.shape[2:]; r = math.sqrt(1 - lam)
        cw, ch = int(W * r), int(H * r); cx, cy = random.randint(0, W), random.randint(0, H)
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, W)
        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, H)
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1 - ((x2 - x1) * (y2 - y1) / (H * W))
    return x, (y, y[perm], lam)


def mix_ce(logits, mix_y, ls):
    ya, yb, lam = mix_y
    return lam * F.cross_entropy(logits, ya, label_smoothing=ls) + \
        (1 - lam) * F.cross_entropy(logits, yb, label_smoothing=ls)


# ============================ Tiny-ImageNet data ============================
TIN_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
TIN_MEAN, TIN_STD = (0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)


def _ensure_tinyimagenet(root):
    d = os.path.join(root, "tiny-imagenet-200")
    if os.path.isdir(os.path.join(d, "train")):
        return d
    os.makedirs(root, exist_ok=True)
    zip_path = os.path.join(root, "tiny-imagenet-200.zip")
    if not os.path.isfile(zip_path):
        print(f"[data] downloading Tiny-ImageNet -> {zip_path}", flush=True)
        torch.hub.download_url_to_file(TIN_URL, zip_path)
    print("[data] extracting Tiny-ImageNet ...", flush=True)
    import zipfile
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(root)
    return d


class TINVal(torch.utils.data.Dataset):
    """Official Tiny-ImageNet val/ as the TEST set (its test/ has no labels)."""
    def __init__(self, d, class_to_idx, tf):
        self.tf = tf; self.samples = []
        ann = os.path.join(d, "val", "val_annotations.txt")
        with open(ann) as f:
            for line in f:
                fn, wnid = line.split("\t")[:2]
                self.samples.append((os.path.join(d, "val", "images", fn), class_to_idx[wnid]))

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        from PIL import Image
        p, y = self.samples[i]
        return self.tf(Image.open(p).convert("RGB")), y


def build_loaders(cfg):
    d = _ensure_tinyimagenet(cfg.data_root)
    train_ops = [transforms.RandomCrop(cfg.img_size, padding=8), transforms.RandomHorizontalFlip()]
    if cfg.randaug:
        train_ops.append(transforms.RandAugment(num_ops=2, magnitude=9))
    train_ops += [transforms.ToTensor(), transforms.Normalize(TIN_MEAN, TIN_STD)]
    if cfg.randaug:
        train_ops.append(transforms.RandomErasing(p=0.25))
    train_tf = transforms.Compose(train_ops)
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(TIN_MEAN, TIN_STD)])

    full_train = torchvision.datasets.ImageFolder(os.path.join(d, "train"), train_tf)
    val_view = torchvision.datasets.ImageFolder(os.path.join(d, "train"), eval_tf)
    test = TINVal(d, full_train.class_to_idx, eval_tf)

    # SEED-INDEPENDENT val split (fixed seed 0) -> every run shares the same val/test partition
    n = len(full_train); n_val = int(round(n * cfg.val_fraction))
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(0)).tolist()
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    tr_set = torch.utils.data.Subset(full_train, tr_idx)
    val_set = torch.utils.data.Subset(val_view, val_idx)
    print(f"[data] Tiny-ImageNet: train={len(tr_set)} val={len(val_set)} test={len(test)} "
          f"classes={len(full_train.classes)}", flush=True)

    g = torch.Generator(); g.manual_seed(cfg.seed)            # shuffle/aug order varies WITH seed
    return (DataLoader(tr_set, cfg.batch_size, True, num_workers=cfg.num_workers, pin_memory=True,
                       drop_last=True, generator=g, worker_init_fn=seed_worker),
            DataLoader(val_set, 256, False, num_workers=cfg.num_workers, pin_memory=True),
            DataLoader(test, 256, False, num_workers=cfg.num_workers, pin_memory=True))


# ============================ helpers ============================
def cosine_lr(step, total, warmup, base):
    if step < warmup:
        return base * step / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * base * (1 + math.cos(math.pi * p))


def aux_ramp(frac_epoch, warmup):
    if warmup <= 0:
        return 1.0
    return 0.5 * (1 - math.cos(math.pi * min(frac_epoch, warmup) / warmup))


def scaffold_beta(frac_epoch, scaffold_epochs):
    """Maturity schedule for the bridge target: 1.0 (pure frozen mature prior) -> 0.0 (pure live
    peer), cosine over the first `scaffold_epochs` epochs, then EXACTLY 0 (un-scaffolded) forever
    after. frac_epoch is elapsed epochs (gstep/len(tr)), the same unit aux_ramp uses."""
    if scaffold_epochs <= 0 or frac_epoch >= scaffold_epochs:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * frac_epoch / scaffold_epochs))


def n_params(m): return sum(p.numel() for p in m.parameters()) / 1e6


def atomic_save(obj, path):
    tmp = path + ".tmp"; torch.save(obj, tmp); os.replace(tmp, path)


def preflight(device):
    if device != "cuda":
        print("[preflight] CPU — fine for a smoke test, too slow for real runs.")
        return
    cap = torch.cuda.get_device_capability(0)
    print(f"[preflight] GPU={torch.cuda.get_device_name(0)} cap=sm_{cap[0]}{cap[1]}")


@torch.no_grad()
def eval_one(enc, loader, device):
    enc.eval(); c = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        c += (enc(x)[1].argmax(1) == y).sum().item(); n += y.size(0)
    enc.train()
    return 100 * c / n


@torch.no_grad()
def eval_deit(enc, loader, device):
    """DeiT eval: fused (class+dist head) top-1, the number DeiT reports for its token model."""
    enc.eval(); c = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        c += (enc.deit_predict(x).argmax(1) == y).sum().item(); n += y.size(0)
    enc.train()
    return 100 * c / n


@torch.no_grad()
def leakage_check(enc, name, cfg, device):
    was = enc.training; enc.eval()
    x = torch.randn(2, 3, cfg.img_size, cfg.img_size, device=device)
    mask, _ = sample_mask(2, cfg.grid, max(cfg.mask_ratio, 0.5), device)
    keep = F.interpolate((~mask).float().view(2, 1, cfg.grid, cfg.grid),
                         size=(cfg.img_size, cfg.img_size), mode="nearest")
    x2 = x * keep + torch.randn_like(x) * (1 - keep)
    c1 = enc.forward_context(x, mask).float(); c2 = enc.forward_context(x2, mask).float()
    vis = (~mask).unsqueeze(-1).float()
    diff = ((c1 - c2).abs() * vis).max().item()
    if was: enc.train()
    ok = diff < 1e-3
    print(f"[leakage-check] {name}: max|Δ| visible = {diff:.2e}  {'OK ✅' if ok else 'FAIL ❌'}", flush=True)
    if not ok:
        raise RuntimeError(f"{name}.forward_context leaks masked info (Δ={diff:.3e}).")


def _paths(cfg):
    stem = f"jepa_kd_{cfg.version}_{cfg.tag}_s{cfg.seed}"
    return (stem, os.path.join(cfg.out_dir, stem + "_ckpt.pt"),
            os.path.join(cfg.out_dir, stem + "_best.pt"),
            os.path.join(cfg.out_dir, stem + "_log.json"))


# ============================ training: solo / mutual / frozen ============================
def train_solo(cfg):
    """scratch: one encoder, CE only. Its _best.pt doubles as the frozen TEACHER."""
    set_seed(cfg.seed); device = "cuda" if torch.cuda.is_available() else "cpu"; preflight(device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    tr, va, te = build_loaders(cfg)
    enc = make_encoder(cfg.arch_a, cfg).to(device)
    opt = torch.optim.AdamW(enc.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
    total = cfg.epochs * len(tr); warm = cfg.warmup_epochs * len(tr)
    start, gstep, best = 0, 0, {"val": 0.0, "test": 0.0}
    history = []; stem, ckpt_p, best_p, log_p = _paths(cfg)
    print(f"=== SOLO {cfg.arch_a} | {stem} | params={n_params(enc):.1f}M ===", flush=True)
    if cfg.resume and os.path.isfile(ckpt_p):
        ck = torch.load(ckpt_p, map_location=device)
        enc.load_state_dict(ck["enc"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, gstep, best, history = ck["epoch"] + 1, ck["gstep"], ck.get("best", best), ck.get("history", [])
        print(f"[resume] epoch={start} best={best}", flush=True)
    for epoch in range(start, cfg.epochs):
        t0 = time.time()
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            for g in opt.param_groups: g["lr"] = cosine_lr(gstep, total, warm, cfg.lr)
            x, my = mix_batch(x, y, cfg)
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                L = mix_ce(enc(x)[1], my, cfg.label_smoothing)
            opt.zero_grad(set_to_none=True); scaler.scale(L).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(enc.parameters(), cfg.grad_clip if cfg.grad_clip > 0 else 1e9)
            scaler.step(opt); scaler.update(); gstep += 1
        v, t = eval_one(enc, va, device), eval_one(enc, te, device)
        imp = v > best["val"]
        if imp: best.update(val=v, test=t)
        print(f"== e{epoch:02d} [{cfg.tag}] {time.time()-t0:.0f}s val={v:.2f} test={t:.2f} "
              f"best@val test={best['test']:.2f}{' ✓' if imp else ''}", flush=True)
        history.append({"epoch": epoch, "val": v, "test": t})
        with open(log_p + ".tmp", "w") as f: json.dump({"cfg": asdict(cfg), "best": best, "history": history}, f)
        os.replace(log_p + ".tmp", log_p)
        state = {"enc": enc.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "gstep": gstep, "best": best, "history": history, "cfg": asdict(cfg)}
        if epoch % cfg.ckpt_every == 0: atomic_save(state, ckpt_p)
        if imp: atomic_save(state, best_p)
    print(f"DONE [{cfg.tag}] test@best-val={best['test']:.2f}", flush=True)


def train_mutual(cfg):
    """dml / full / full_contrastive: two peers (arch_a, arch_b) trained together."""
    set_seed(cfg.seed); device = "cuda" if torch.cuda.is_available() else "cpu"; preflight(device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    tr, va, te = build_loaders(cfg)
    ea = make_encoder(cfg.arch_a, cfg).to(device); eb = make_encoder(cfg.arch_b, cfg).to(device)
    p_ab = Predictor(cfg).to(device); p_ba = Predictor(cfg).to(device)   # a-ctx->b-tok ; b-ctx->a-tok
    need_jepa, need_dml = cfg.lam > 0, cfg.alpha > 0
    if need_jepa and cfg.mask_ratio > 0:
        leakage_check(ea, cfg.arch_a, cfg, device); leakage_check(eb, cfg.arch_b, cfg, device)
    # maturity-annealed bridge: load the two FROZEN mature (scratch-trained) teachers, one per peer.
    use_scaffold = cfg.scaffold_epochs > 0 and need_jepa
    sc_ea = sc_eb = None
    if use_scaffold:
        for path in (cfg.scaffold_ckpt_a, cfg.scaffold_ckpt_b):
            if not os.path.isfile(path):
                print(f"[scaffold] mature teacher ckpt missing ({path}) -> run its scratch solo first; SKIP.",
                      flush=True)
                return
        sc_ea = make_encoder(cfg.arch_a, cfg).to(device)
        sc_eb = make_encoder(cfg.arch_b, cfg).to(device)
        sc_ea.load_state_dict(torch.load(cfg.scaffold_ckpt_a, map_location=device)["enc"]); sc_ea.eval()
        sc_eb.load_state_dict(torch.load(cfg.scaffold_ckpt_b, map_location=device)["enc"]); sc_eb.eval()
        for p in list(sc_ea.parameters()) + list(sc_eb.parameters()):
            p.requires_grad_(False)
        print(f"[scaffold] maturity-annealed bridge ON: beta 1->0 (cosine) over {cfg.scaffold_epochs} epochs "
              f"| teachers: {os.path.basename(cfg.scaffold_ckpt_a)}, {os.path.basename(cfg.scaffold_ckpt_b)}",
              flush=True)
    params = list(ea.parameters()) + list(eb.parameters()) + list(p_ab.parameters()) + list(p_ba.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
    total = cfg.epochs * len(tr); warm = cfg.warmup_epochs * len(tr)
    start, gstep = 0, 0
    best = {"val_sum": 0.0, "a": 0.0, "b": 0.0, "test_a": 0.0, "test_b": 0.0}
    history = []; stem, ckpt_p, best_p, log_p = _paths(cfg); audited = False
    print(f"=== MUTUAL {cfg.arch_a}+{cfg.arch_b} bridge={cfg.bridge} a={cfg.alpha} l={cfg.lam} "
          f"mask={cfg.mask_ratio} | {stem} ===", flush=True)
    if cfg.resume and os.path.isfile(ckpt_p):
        ck = torch.load(ckpt_p, map_location=device)
        ea.load_state_dict(ck["ea"]); eb.load_state_dict(ck["eb"])
        p_ab.load_state_dict(ck["p_ab"]); p_ba.load_state_dict(ck["p_ba"])
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, gstep, best, history = ck["epoch"] + 1, ck["gstep"], ck.get("best", best), ck.get("history", [])
        print(f"[resume] epoch={start} best={best}", flush=True)
    for epoch in range(start, cfg.epochs):
        t0 = time.time()
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            for g in opt.param_groups: g["lr"] = cosine_lr(gstep, total, warm, cfg.lr)
            zero = torch.zeros((), device=device)
            x, my = mix_batch(x, y, cfg)
            beta_sc = scaffold_beta(gstep / len(tr), cfg.scaffold_epochs) if use_scaffold else 0.0
            mask, _ = sample_mask(x.size(0), cfg.grid, cfg.mask_ratio, device) if need_jepa else (None, 0)
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                ta, la = ea(x); tb, lb = eb(x)
                L_ce = mix_ce(la, my, cfg.label_smoothing) + mix_ce(lb, my, cfg.label_smoothing)
                if need_dml:
                    L_dml = dml_kl(la, lb, cfg.dml_T) + dml_kl(lb, la, cfg.dml_T)
                else:
                    L_dml = zero
                if need_jepa:
                    ca = ea.forward_context(x, mask); cb = eb.forward_context(x, mask)
                    pred_b = p_ab(ca, mask); pred_a = p_ba(cb, mask)
                    tgt_a, tgt_b = ta, tb                            # bridge targets = LIVE peer grids ...
                    if beta_sc > 0:                                  # ... blended toward the FROZEN mature prior early
                        with torch.no_grad():
                            tfa = sc_ea(x)[0]; tfb = sc_eb(x)[0]
                        tgt_a = scaffold_target(tfa, ta, beta_sc)
                        tgt_b = scaffold_target(tfb, tb, beta_sc)
                    if cfg.bridge == "infonce":
                        L_jepa = infonce_loss(pred_b, tgt_b, mask, cfg.infonce_tau) + \
                                 infonce_loss(pred_a, tgt_a, mask, cfg.infonce_tau)
                        L_var = zero
                    elif cfg.bridge == "infonce_token":               # pooling-ablation partner
                        L_jepa = infonce_token_loss(pred_b, tgt_b, mask, cfg.infonce_tau) + \
                                 infonce_token_loss(pred_a, tgt_a, mask, cfg.infonce_tau)
                        L_var = zero
                    elif cfg.bridge == "mse_pool":                    # scoring-ablation partner of infonce
                        L_jepa = mse_pool_loss(pred_b, tgt_b, mask) + mse_pool_loss(pred_a, tgt_a, mask)
                        L_var = zero
                    else:                                            # "mse": per-token regression (+var)
                        L_jepa = jepa_loss(pred_b, tgt_b, mask) + jepa_loss(pred_a, tgt_a, mask)
                        L_var = var_loss(pred_b, mask) + var_loss(pred_a, mask)
                else:
                    ca = cb = pred_a = pred_b = None; L_jepa = L_var = zero
                L_struct = struct_loss(ta, tb) if cfg.struct_weight > 0 else zero
                r = aux_ramp(gstep / len(tr), cfg.aux_warmup_epochs)
                L = L_ce + r * cfg.alpha * L_dml + r * cfg.lam * (L_jepa + cfg.var_weight * L_var) \
                    + r * cfg.struct_weight * L_struct
            if not audited:
                shp = {"x": tuple(x.shape), "ta": tuple(ta.shape), "tb": tuple(tb.shape)}
                if need_jepa: shp.update({"ca": tuple(ca.shape), "cb": tuple(cb.shape),
                                          "pred_a": tuple(pred_a.shape), "pred_b": tuple(pred_b.shape)})
                ok = (ta.shape == tb.shape) and (not need_jepa or
                      ca.shape == cb.shape == pred_a.shape == pred_b.shape == ta.shape)
                print(f"[shape-audit] {shp} grids_aligned={'YES ✅' if ok else 'NO ❌'}", flush=True)
                if not ok: raise RuntimeError("grid mismatch")
                audited = True
            if not torch.isfinite(L):
                raise RuntimeError(f"non-finite loss @ step {gstep}")
            opt.zero_grad(set_to_none=True); scaler.scale(L).backward(); scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip if cfg.grad_clip > 0 else 1e9)
            scaler.step(opt); scaler.update(); gstep += 1
            if gstep % cfg.log_every == 0:
                warn = ""
                if need_jepa:
                    sa, csa = collapse_stats(ta); sb, csb = collapse_stats(tb)
                    if min(sa, sb) < cfg.collapse_std or max(csa, csb) > cfg.collapse_cos: warn = " ⚠collapse?"
                sbeta = f" beta={beta_sc:.2f}" if use_scaffold else ""
                print(f"[{cfg.tag}] e{epoch:02d} s{gstep:05d} L={L.item():.3f} ce={L_ce.item():.2f} "
                      f"dml={float(L_dml):.2f} jepa={float(L_jepa):.2f} gn={gn:.1f}{sbeta}{warn}", flush=True)
        va_a, va_b = eval_one(ea, va, device), eval_one(eb, va, device)
        te_a, te_b = eval_one(ea, te, device), eval_one(eb, te, device)
        imp = (va_a + va_b) > best["val_sum"]
        if imp: best.update(val_sum=va_a + va_b, a=va_a, b=va_b, test_a=te_a, test_b=te_b)
        print(f"== e{epoch:02d} [{cfg.tag}] {time.time()-t0:.0f}s val {cfg.arch_a}/{cfg.arch_b}="
              f"{va_a:.2f}/{va_b:.2f} test={te_a:.2f}/{te_b:.2f} best@val test="
              f"{best['test_a']:.2f}/{best['test_b']:.2f}{' ✓' if imp else ''}", flush=True)
        history.append({"epoch": epoch, "val_a": va_a, "val_b": va_b, "test_a": te_a, "test_b": te_b})
        with open(log_p + ".tmp", "w") as f: json.dump({"cfg": asdict(cfg), "best": best, "history": history}, f)
        os.replace(log_p + ".tmp", log_p)
        state = {"ea": ea.state_dict(), "eb": eb.state_dict(), "p_ab": p_ab.state_dict(),
                 "p_ba": p_ba.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "gstep": gstep, "best": best, "history": history, "cfg": asdict(cfg)}
        if epoch % cfg.ckpt_every == 0: atomic_save(state, ckpt_p)
        if imp: atomic_save(state, best_p)
    print(f"DONE [{cfg.tag}] test@best-val {cfg.arch_a}/{cfg.arch_b}="
          f"{best['test_a']:.2f}/{best['test_b']:.2f}", flush=True)


def train_frozen(cfg):
    """frozen KD: a frozen, scratch-trained TEACHER (teacher_arch) -> STUDENT (arch_a) via the bridge."""
    set_seed(cfg.seed); device = "cuda" if torch.cuda.is_available() else "cpu"; preflight(device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    if not os.path.isfile(cfg.teacher_ckpt):
        print(f"[frozen] teacher ckpt missing ({cfg.teacher_ckpt}) -> run its scratch first; SKIP.", flush=True)
        return
    tr, va, te = build_loaders(cfg)
    student = make_encoder(cfg.arch_a, cfg).to(device)
    teacher = make_encoder(cfg.teacher_arch, cfg).to(device)
    tck = torch.load(cfg.teacher_ckpt, map_location=device)
    teacher.load_state_dict(tck["enc"]); teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    predictor = Predictor(cfg).to(device)
    need_jepa = cfg.lam > 0
    if need_jepa and cfg.mask_ratio > 0:
        leakage_check(student, cfg.arch_a + "-student", cfg, device)
    params = list(student.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
    total = cfg.epochs * len(tr); warm = cfg.warmup_epochs * len(tr)
    start, gstep, best = 0, 0, {"val": 0.0, "test": 0.0}
    history = []; stem, ckpt_p, best_p, log_p = _paths(cfg)
    print(f"=== FROZEN teacher={cfg.teacher_arch}(frozen) -> student={cfg.arch_a} | {stem} ===", flush=True)
    if cfg.resume and os.path.isfile(ckpt_p):
        ck = torch.load(ckpt_p, map_location=device)
        student.load_state_dict(ck["student"]); predictor.load_state_dict(ck["predictor"])
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, gstep, best, history = ck["epoch"] + 1, ck["gstep"], ck.get("best", best), ck.get("history", [])
        print(f"[resume] epoch={start} best={best}", flush=True)
    for epoch in range(start, cfg.epochs):
        t0 = time.time()
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            for g in opt.param_groups: g["lr"] = cosine_lr(gstep, total, warm, cfg.lr)
            x, my = mix_batch(x, y, cfg)
            mask, _ = sample_mask(x.size(0), cfg.grid, cfg.mask_ratio, device) if need_jepa else (None, 0)
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                _, logits = student(x); L_ce = mix_ce(logits, my, cfg.label_smoothing)
                if need_jepa:
                    ctx = student.forward_context(x, mask)
                    with torch.no_grad():
                        tgt = teacher(x)[0].float()
                    pred = predictor(ctx, mask)
                    if cfg.bridge == "infonce":
                        L_j = infonce_loss(pred, tgt, mask, cfg.infonce_tau); L_v = torch.zeros((), device=device)
                    elif cfg.bridge == "infonce_token":
                        L_j = infonce_token_loss(pred, tgt, mask, cfg.infonce_tau); L_v = torch.zeros((), device=device)
                    elif cfg.bridge == "mse_pool":
                        L_j = mse_pool_loss(pred, tgt, mask); L_v = torch.zeros((), device=device)
                    else:
                        L_j = jepa_loss(pred, tgt, mask); L_v = var_loss(pred, mask)
                else:
                    L_j = L_v = torch.zeros((), device=device)
                r = aux_ramp(gstep / len(tr), cfg.aux_warmup_epochs)
                L = L_ce + r * cfg.lam * (L_j + cfg.var_weight * L_v)
            opt.zero_grad(set_to_none=True); scaler.scale(L).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip if cfg.grad_clip > 0 else 1e9)
            scaler.step(opt); scaler.update(); gstep += 1
        v, t = eval_one(student, va, device), eval_one(student, te, device)
        imp = v > best["val"]
        if imp: best.update(val=v, test=t)
        print(f"== e{epoch:02d} [{cfg.tag}] {time.time()-t0:.0f}s val={v:.2f} test={t:.2f} "
              f"best@val test={best['test']:.2f}{' ✓' if imp else ''}", flush=True)
        history.append({"epoch": epoch, "val": v, "test": t})
        with open(log_p + ".tmp", "w") as f: json.dump({"cfg": asdict(cfg), "best": best, "history": history}, f)
        os.replace(log_p + ".tmp", log_p)
        state = {"student": student.state_dict(), "predictor": predictor.state_dict(),
                 "opt": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "gstep": gstep,
                 "best": best, "history": history, "cfg": asdict(cfg)}
        if epoch % cfg.ckpt_every == 0: atomic_save(state, ckpt_p)
        if imp: atomic_save(state, best_p)
    print(f"DONE [{cfg.tag}] student={cfg.arch_a} test@best-val={best['test']:.2f}", flush=True)


def train_deit(cfg):
    """FAITHFUL DeiT (Touvron et al., 2021), hard-distillation variant. A frozen, scratch-trained
    IN-DOMAIN teacher (teacher_arch) teaches a ViT student (arch_a) that carries a DEDICATED
    DISTILLATION TOKEN alongside its class token (built via deit_token=True). Two heads:
      * class head  -> CE against the TRUE label  y            (L_ce)
      * dist  head  -> CE against the teacher's ARGMAX y_t      (L_kd, hard)  [soft KL if distill_hard=False]
    Loss = 1/2 L_ce + 1/2 L_kd  -- the exact DeiT weighting, CONSTANT from epoch 1 (no ramp, no
    alpha). Inference fuses the two heads: argmax(softmax(cls) + softmax(dist)). This differs on
    purpose from `hardkd` (single-head, matched-to-`frozen` recipe with ramp+alpha), which is the
    logit-vs-latent control against `frozen`; `deit` is the literature-faithful reference point."""
    set_seed(cfg.seed); device = "cuda" if torch.cuda.is_available() else "cpu"; preflight(device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    if not os.path.isfile(cfg.teacher_ckpt):
        print(f"[deit] teacher ckpt missing ({cfg.teacher_ckpt}) -> run its scratch first; SKIP.", flush=True)
        return
    tr, va, te = build_loaders(cfg)
    scfg = replace(cfg, deit_token=True)                     # student gets the distillation token
    student = make_encoder(cfg.arch_a, scfg).to(device)
    if not getattr(student, "deit_token", False):
        raise RuntimeError(f"mode=deit requires a ViT student with a distillation token; "
                           f"arch_a={cfg.arch_a} does not support one.")
    teacher = make_encoder(cfg.teacher_arch, cfg).to(device)
    tck = torch.load(cfg.teacher_ckpt, map_location=device)
    teacher.load_state_dict(tck["enc"]); teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    params = list(student.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
    total = cfg.epochs * len(tr); warm = cfg.warmup_epochs * len(tr)
    start, gstep, best = 0, 0, {"val": 0.0, "test": 0.0}
    history = []; stem, ckpt_p, best_p, log_p = _paths(cfg)
    kind = "hard" if cfg.distill_hard else f"soft(T={cfg.dml_T})"
    print(f"=== DEIT(faithful,dist-token) teacher={cfg.teacher_arch}(frozen,{kind}) -> "
          f"student={cfg.arch_a} | 1/2 L_ce + 1/2 L_kd (no ramp) | {stem} ===", flush=True)
    if cfg.resume and os.path.isfile(ckpt_p):
        ck = torch.load(ckpt_p, map_location=device)
        student.load_state_dict(ck["student"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, gstep, best, history = ck["epoch"] + 1, ck["gstep"], ck.get("best", best), ck.get("history", [])
        print(f"[resume] epoch={start} best={best}", flush=True)
    for epoch in range(start, cfg.epochs):
        t0 = time.time()
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            for g in opt.param_groups: g["lr"] = cosine_lr(gstep, total, warm, cfg.lr)
            x, my = mix_batch(x, y, cfg)
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                cls_logits, dist_logits = student.forward_deit(x)
                L_ce = mix_ce(cls_logits, my, cfg.label_smoothing)      # class head vs true label
                with torch.no_grad():
                    t_logits = teacher(x)[1].float()
                if cfg.distill_hard:                                    # DeiT hard distillation
                    L_kd = F.cross_entropy(dist_logits.float(), t_logits.argmax(1))
                else:                                                  # DeiT soft distillation
                    T = cfg.dml_T
                    L_kd = F.kl_div(F.log_softmax(dist_logits.float() / T, -1),
                                    F.softmax(t_logits / T, -1), reduction="batchmean") * (T * T)
                L = 0.5 * L_ce + 0.5 * L_kd                             # exact DeiT weighting, constant
            if not torch.isfinite(L):
                raise RuntimeError(f"non-finite loss @ step {gstep}")
            opt.zero_grad(set_to_none=True); scaler.scale(L).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip if cfg.grad_clip > 0 else 1e9)
            scaler.step(opt); scaler.update(); gstep += 1
            if gstep % cfg.log_every == 0:
                print(f"[{cfg.tag}] e{epoch:02d} s{gstep:05d} L={L.item():.3f} ce={L_ce.item():.2f} "
                      f"kd={float(L_kd):.2f}", flush=True)
        v, t = eval_deit(student, va, device), eval_deit(student, te, device)   # fused two-head top-1
        imp = v > best["val"]
        if imp: best.update(val=v, test=t)
        print(f"== e{epoch:02d} [{cfg.tag}] {time.time()-t0:.0f}s val={v:.2f} test={t:.2f} "
              f"best@val test={best['test']:.2f}{' ✓' if imp else ''}", flush=True)
        history.append({"epoch": epoch, "val": v, "test": t})
        with open(log_p + ".tmp", "w") as f: json.dump({"cfg": asdict(cfg), "best": best, "history": history}, f)
        os.replace(log_p + ".tmp", log_p)
        state = {"student": student.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "gstep": gstep, "best": best, "history": history, "cfg": asdict(cfg)}
        if epoch % cfg.ckpt_every == 0: atomic_save(state, ckpt_p)
        if imp: atomic_save(state, best_p)
    print(f"DONE [{cfg.tag}] student={cfg.arch_a} (DeiT,fused) test@best-val={best['test']:.2f}", flush=True)


def train_hardkd(cfg):
    """HARD-LABEL LOGIT-KD control (single standard head; NOT DeiT). A frozen, scratch-trained
    IN-DOMAIN teacher teaches the student through OUTPUT LOGITS on its ONE head, under the SAME
    recipe as `frozen` (ramp `aux_ramp` + weight `alpha`). hard=True -> CE to the teacher argmax;
    hard=False -> soft KL at temperature dml_T. This is the LOGIT cell whose only difference from
    `frozen` (LATENT bridge, same teacher/direction/recipe) is logits-vs-latent -- so `hardkd` vs
    `frozen` isolates that axis. `deit` is the separate literature-faithful (dist-token) baseline."""
    set_seed(cfg.seed); device = "cuda" if torch.cuda.is_available() else "cpu"; preflight(device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    if not os.path.isfile(cfg.teacher_ckpt):
        print(f"[hardkd] teacher ckpt missing ({cfg.teacher_ckpt}) -> run its scratch first; SKIP.", flush=True)
        return
    tr, va, te = build_loaders(cfg)
    student = make_encoder(cfg.arch_a, cfg).to(device)
    teacher = make_encoder(cfg.teacher_arch, cfg).to(device)
    tck = torch.load(cfg.teacher_ckpt, map_location=device)
    teacher.load_state_dict(tck["enc"]); teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    params = list(student.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
    total = cfg.epochs * len(tr); warm = cfg.warmup_epochs * len(tr)
    start, gstep, best = 0, 0, {"val": 0.0, "test": 0.0}
    history = []; stem, ckpt_p, best_p, log_p = _paths(cfg)
    kind = "hard" if cfg.distill_hard else f"soft(T={cfg.dml_T})"
    print(f"=== HARDKD teacher={cfg.teacher_arch}(frozen,logits,{kind}) -> student={cfg.arch_a} | {stem} ===", flush=True)
    if cfg.resume and os.path.isfile(ckpt_p):
        ck = torch.load(ckpt_p, map_location=device)
        student.load_state_dict(ck["student"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, gstep, best, history = ck["epoch"] + 1, ck["gstep"], ck.get("best", best), ck.get("history", [])
        print(f"[resume] epoch={start} best={best}", flush=True)
    for epoch in range(start, cfg.epochs):
        t0 = time.time()
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            for g in opt.param_groups: g["lr"] = cosine_lr(gstep, total, warm, cfg.lr)
            x, my = mix_batch(x, y, cfg)
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                _, s_logits = student(x)
                L_ce = mix_ce(s_logits, my, cfg.label_smoothing)
                with torch.no_grad():
                    t_logits = teacher(x)[1].float()
                if cfg.distill_hard:
                    L_kd = F.cross_entropy(s_logits.float(), t_logits.argmax(1))
                else:
                    T = cfg.dml_T
                    L_kd = F.kl_div(F.log_softmax(s_logits.float() / T, -1),
                                    F.softmax(t_logits / T, -1), reduction="batchmean") * (T * T)
                r = aux_ramp(gstep / len(tr), cfg.aux_warmup_epochs)
                L = L_ce + r * cfg.alpha * L_kd
            if not torch.isfinite(L):
                raise RuntimeError(f"non-finite loss @ step {gstep}")
            opt.zero_grad(set_to_none=True); scaler.scale(L).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip if cfg.grad_clip > 0 else 1e9)
            scaler.step(opt); scaler.update(); gstep += 1
            if gstep % cfg.log_every == 0:
                print(f"[{cfg.tag}] e{epoch:02d} s{gstep:05d} L={L.item():.3f} ce={L_ce.item():.2f} "
                      f"kd={float(L_kd):.2f}", flush=True)
        v, t = eval_one(student, va, device), eval_one(student, te, device)
        imp = v > best["val"]
        if imp: best.update(val=v, test=t)
        print(f"== e{epoch:02d} [{cfg.tag}] {time.time()-t0:.0f}s val={v:.2f} test={t:.2f} "
              f"best@val test={best['test']:.2f}{' ✓' if imp else ''}", flush=True)
        history.append({"epoch": epoch, "val": v, "test": t})
        with open(log_p + ".tmp", "w") as f: json.dump({"cfg": asdict(cfg), "best": best, "history": history}, f)
        os.replace(log_p + ".tmp", log_p)
        state = {"student": student.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "gstep": gstep, "best": best, "history": history, "cfg": asdict(cfg)}
        if epoch % cfg.ckpt_every == 0: atomic_save(state, ckpt_p)
        if imp: atomic_save(state, best_p)
    print(f"DONE [{cfg.tag}] student={cfg.arch_a} test@best-val={best['test']:.2f}", flush=True)


# ============================ MCL (Yang et al., AAAI 2022) ============================
# Ported from the OFFICIAL implementation, github.com/winycg/MCL
# (losses/cifar_sup_mcl_loss.py, main_cifar.py, dataset/class_sampler.py, scripts/*.sh).
class MCLEmbed(nn.Module):
    """`Embed` from losses/cifar_sup_mcl_loss.py: a TWO-layer MLP projection head
    Linear -> ReLU -> Linear, then L2 normalisation. Note this is deeper than CRD's single
    Linear, and it is discarded at test time ("Any network in the cohort can be kept during the
    inference stage ... the kept network does not introduce additional inference cost")."""

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj_head = nn.Sequential(
            nn.Linear(dim_in, dim_out), nn.ReLU(inplace=True), nn.Linear(dim_out, dim_out))

    def forward(self, x):
        x = self.proj_head(x)
        return x / x.pow(2).sum(1, keepdim=True).pow(0.5)


def mcl_kl(y_s, y_t, T):
    """`KLDiv` from the official losses file: KL on temperature-softened distributions, scaled by
    T^2. It is applied to logits that were ALREADY divided by tau, so the effective temperature on
    the raw cosine similarities is tau*T = 0.1*3 = 0.3 -- exactly what the paper reports."""
    return F.kl_div(F.log_softmax(y_s / T, dim=1), F.softmax(y_t / T, dim=1),
                    reduction="batchmean") * (T ** 2)


def mcl_sup_loss(embeddings, labels, tau, kd_T):
    """`SupMCL.forward` from losses/cifar_sup_mcl_loss.py. Returns (vcl, soft_vcl, icl, soft_icl).

    THE POSITIVE SET IS THE WHOLE POINT, and it is the opposite of what our own bridge uses:

        intra_mask = eq(labels, labels.T) - eye        # SAME CLASS, SELF EXCLUDED
        diag_mask  = 1 - eye                           # self excluded from the denominator too

    On a CROSS-NETWORK similarity matrix the diagonal is "the same image through the other
    network" -- and MCL deletes it from both the numerator and the denominator. Its positives are
    OTHER images of the same class. Our `infonce_loss` does the reverse: the diagonal is its only
    positive and same-class images are treated as negatives. The two objectives are not variants
    of each other, which is why `abl_cnn_vit_crd_mcl` is not an MCL baseline.

    This is SupCon (Khosla et al.) computed across networks: multi-positive, averaged over the
    positive set. With MPerClassSampler(m=2) each anchor has exactly one positive, matching the
    paper's "1 positive and 126 negative embeddings" for a 128 batch.

    NUMERICS: the original computes `logit - log((exp(logit) * diag_mask).sum(1))` with no max
    subtraction. At tau=0.1 the logits reach +-10 and a 128-wide sum of exp(10) overflows fp16, so
    we use logsumexp over a -inf-masked diagonal instead. That is the same function evaluated
    stably -- log sum_{j != i} exp(logit_ij) -- not a different one.

    (The official file also computes an `inter_mask` variable that is never used; we do not
    reproduce dead code.)"""
    n_net = len(embeddings)
    B = embeddings[0].size(0)
    dev = embeddings[0].device
    lab = labels.view(1, -1)
    eye = torch.eye(B, device=dev, dtype=torch.bool)
    intra_mask = torch.eq(lab, lab.t()).float() - torch.eye(B, device=dev)
    n_pos = intra_mask.sum(1)
    if bool((n_pos <= 0).any()):
        raise RuntimeError(
            "an anchor has no same-class positive in its batch -- MCL's SupCon term is undefined. "
            "This means the class-aware sampler is not in use; MCL requires MPerClassSampler.")

    def _supcon(logit):
        lse = torch.logsumexp(logit.masked_fill(eye, float("-inf")), dim=1, keepdim=True)
        log_prob = logit - lse
        return -((intra_mask * log_prob).sum(1) / n_pos).mean()

    # ---- ICL + Soft ICL: every ORDERED pair of distinct networks ----
    inter_logits, soft_icl = [], torch.zeros((), device=dev)
    for i in range(n_net):
        for j in range(i + 1, n_net):
            ij = torch.mm(embeddings[i], embeddings[j].t()) / tau
            ji = torch.mm(embeddings[j], embeddings[i].t()) / tau
            inter_logits += [ij, ji]
            soft_icl = soft_icl + mcl_kl(ij, ji.detach(), kd_T) + mcl_kl(ji, ij.detach(), kd_T)
    icl = sum(_supcon(l) for l in inter_logits)

    # ---- VCL + Soft VCL: each network against ITSELF ----
    intra_logits = [torch.mm(e, e.t()) / tau for e in embeddings]
    soft_vcl = torch.zeros((), device=dev)
    for i in range(n_net):
        for j in range(n_net):
            if i != j:
                soft_vcl = soft_vcl + mcl_kl(intra_logits[i], intra_logits[j].detach(), kd_T)
    vcl = sum(_supcon(l) for l in intra_logits)
    return vcl, soft_vcl, icl, soft_icl


class MPerClassSampler(torch.utils.data.Sampler):
    """`MPerClassSampler` from dataset/class_sampler.py, which MCL's loss depends on.

    Each consecutive block of `batch_size` indices is (batch_size / m) distinct classes with m
    samples each, so every anchor is guaranteed a same-class positive. Without it,
    `intra_mask.sum(1)` is zero for most anchors over 200 classes and the SupCon term is
    undefined -- the sampler is part of the method, not a convenience.

    The official version drives numpy's global RNG; we keep a seeded Generator on the instance so
    the order is reproducible from cfg.seed and still differs every epoch (each __iter__ call
    advances the same stream)."""

    def __init__(self, labels, m, batch_size, length_before_new_iter, seed=0):
        self.m = int(m); self.batch_size = int(batch_size)
        lab = np.asarray(labels)
        self.labels_to_indices = {int(c): np.where(lab == c)[0] for c in np.unique(lab)}
        self.labels = list(self.labels_to_indices.keys())
        self.length_of_single_pass = self.m * len(self.labels)
        self.list_size = int(length_before_new_iter)
        if self.list_size < self.batch_size:
            raise ValueError(f"length_before_new_iter ({self.list_size}) < batch_size")
        if self.length_of_single_pass < self.batch_size:
            raise ValueError("m * n_classes must be >= batch_size")
        if self.batch_size % self.m:
            raise ValueError("m must divide batch_size exactly")
        self.list_size -= self.list_size % self.batch_size
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.list_size

    def __iter__(self):
        idx_list = np.empty(self.list_size, dtype=np.int64)
        i = 0
        for _ in range(self.list_size // self.batch_size):
            self.rng.shuffle(self.labels)
            for label in self.labels[: self.batch_size // self.m]:
                t = self.labels_to_indices[label]
                # safe_random_choice: without replacement unless the class is too small
                idx_list[i:i + self.m] = self.rng.choice(t, size=self.m, replace=len(t) < self.m)
                i += self.m
        return iter(idx_list.tolist())


def build_loaders_mcl(cfg):
    """Same pipeline and the SAME seed-independent val split as build_loaders, but the train
    loader is driven by MPerClassSampler instead of shuffling. Kept separate so no existing run's
    behaviour can change."""
    d = _ensure_tinyimagenet(cfg.data_root)
    train_ops = [transforms.RandomCrop(cfg.img_size, padding=8), transforms.RandomHorizontalFlip()]
    if cfg.randaug:
        train_ops.append(transforms.RandAugment(num_ops=2, magnitude=9))
    train_ops += [transforms.ToTensor(), transforms.Normalize(TIN_MEAN, TIN_STD)]
    if cfg.randaug:
        train_ops.append(transforms.RandomErasing(p=0.25))
    train_tf = transforms.Compose(train_ops)
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(TIN_MEAN, TIN_STD)])

    full_train = torchvision.datasets.ImageFolder(os.path.join(d, "train"), train_tf)
    val_view = torchvision.datasets.ImageFolder(os.path.join(d, "train"), eval_tf)
    test = TINVal(d, full_train.class_to_idx, eval_tf)
    n = len(full_train); n_val = int(round(n * cfg.val_fraction))
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(0)).tolist()
    val_idx, tr_idx = idx[:n_val], idx[n_val:]       # byte-identical split to build_loaders
    tr_set = torch.utils.data.Subset(full_train, tr_idx)
    val_set = torch.utils.data.Subset(val_view, val_idx)
    targets = [full_train.targets[i] for i in tr_idx]
    sampler = MPerClassSampler(targets, cfg.mcl_m_per_class, cfg.batch_size, len(tr_set), cfg.seed)
    print(f"[data] Tiny-ImageNet: train={len(tr_set)} val={len(val_set)} test={len(test)} "
          f"classes={len(full_train.classes)} | MPerClassSampler m={cfg.mcl_m_per_class} -> "
          f"{cfg.batch_size // cfg.mcl_m_per_class} classes x {cfg.mcl_m_per_class} per batch, "
          f"{len(sampler) // cfg.batch_size} batches/epoch", flush=True)
    return (DataLoader(tr_set, cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers,
                       pin_memory=True, drop_last=True, worker_init_fn=seed_worker),
            DataLoader(val_set, 256, False, num_workers=cfg.num_workers, pin_memory=True),
            DataLoader(test, 256, False, num_workers=cfg.num_workers, pin_memory=True))


def train_mcl(cfg):
    """MCL [Yang et al., AAAI 2022], ported from the official repository.

    An ONLINE cohort: both networks train from scratch together, no frozen teacher. Total loss,
    exactly as main_cifar.py composes it:

        L = sum_m CE(logits_m, y)                                  # loss_cls
          + [ensemble logit-KD, only if --logit-distill]           # loss_logit_kd, off by default
          + alpha*VCL + gamma*SoftVCL + beta*ICL + lam*SoftICL     # loss_mcl

    with alpha=0.1, gamma=1.0, beta=0.1, lam=1.0 (scripts/train_cifar_mcl.sh), tau=0.1, kd_T=3,
    128-d two-layer projection heads, and MPerClassSampler(m=2).

    WHY THIS EXISTS SEPARATELY FROM `abl_cnn_vit_crd_mcl`. That run is pooled softmax InfoNCE
    whose positive is the SAME IMAGE through the other network. MCL's SupCon explicitly removes
    that pair and uses same-class OTHER images as positives. It also has four loss terms, not one,
    and a class-aware sampler its loss cannot work without. The old run remains valid as an
    ablation of OUR bridge (unmasked, alpha=0); it was never an MCL baseline.

    DEVIATIONS, all deliberate:
      * MIXUP/CUTMIX FORCED OFF. MCL's masks are built from hard labels; a mixed image has no
        single class, so intra_mask would be meaningless. MCL uses crop+flip only. We raise
        rather than silently ignore. RandAugment stays (it does not change a sample's class).
      * Recipe. Ours (AdamW, cosine, 70 epochs, 64px) not theirs (SGD nesterov, lr 0.1, 300
        epochs, CIFAR-100 at 32px, crop+flip only). This touches the LOSS as well as the
        optimiser: their classification term is `nn.CrossEntropyLoss()`, ours carries label
        smoothing 0.1 like every other run in our table. Our numbers are NOT comparable to the
        accuracies printed in the MCL paper.
      * CROSS-ARCHITECTURE IS AN EXTRAPOLATION. Every experiment in the paper, and all 16 shipped
        commands, use a cohort of the SAME architecture ("jointly training four networks with the
        same architecture"). CNN + ViT is a setting MCL was never validated on. Report it as
        "MCL-style mutual contrastive learning, adapted to a heterogeneous pair", never as "MCL"."""
    set_seed(cfg.seed); device = "cuda" if torch.cuda.is_available() else "cpu"; preflight(device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    if cfg.mix_prob > 0:
        raise ValueError("MCL requires mix_prob=0: its positive/negative masks come from hard "
                         "class labels, which a mixed image does not have.")
    tr, va, te = build_loaders_mcl(cfg)
    ea = make_encoder(cfg.arch_a, cfg).to(device)
    eb = make_encoder(cfg.arch_b, cfg).to(device)
    with torch.no_grad():
        S = cfg.img_size
        probe = torch.linspace(-1, 1, 2 * 3 * S * S, device=device).reshape(2, 3, S, S)
        for m in (ea, eb): m.eval()
        dims = [ea.forward_feat(probe)[0].size(1), eb.forward_feat(probe)[0].size(1)]
        for m in (ea, eb): m.train()
    embeds = nn.ModuleList([MCLEmbed(d, cfg.mcl_feat_dim) for d in dims]).to(device)

    params = list(ea.parameters()) + list(eb.parameters()) + list(embeds.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
    total = cfg.epochs * len(tr); warm = cfg.warmup_epochs * len(tr)
    start, gstep = 0, 0
    best = {"val_sum": 0.0, "a": 0.0, "b": 0.0, "test_a": 0.0, "test_b": 0.0}
    history = []; stem, ckpt_p, best_p, log_p = _paths(cfg)
    print(f"=== MCL cohort {cfg.arch_a}+{cfg.arch_b} (both from scratch) | {stem} ===", flush=True)
    print(f"[mcl] rep_dims={dims} -> {cfg.mcl_feat_dim}d (2-layer MLP heads, discarded at test) | "
          f"tau={cfg.mcl_tau} kd_T={cfg.mcl_kd_T} (effective {cfg.mcl_tau * cfg.mcl_kd_T:.2f}) | "
          f"alpha={cfg.mcl_alpha} gamma={cfg.mcl_gamma} beta={cfg.mcl_beta} lam={cfg.mcl_lam} | "
          f"logit_distill={cfg.mcl_logit_distill}", flush=True)
    if cfg.resume and os.path.isfile(ckpt_p):
        ck = torch.load(ckpt_p, map_location=device)
        ea.load_state_dict(ck["ea"]); eb.load_state_dict(ck["eb"])
        embeds.load_state_dict(ck["embeds"])
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, gstep, best, history = ck["epoch"] + 1, ck["gstep"], ck.get("best", best), ck.get("history", [])
        print(f"[resume] epoch={start} best={best}", flush=True)

    for epoch in range(start, cfg.epochs):
        t0 = time.time()
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            for g in opt.param_groups: g["lr"] = cosine_lr(gstep, total, warm, cfg.lr)
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                fa, la = ea.forward_feat(x)
                fb, lb = eb.forward_feat(x)
                L_ce = F.cross_entropy(la, y, label_smoothing=cfg.label_smoothing) + \
                    F.cross_entropy(lb, y, label_smoothing=cfg.label_smoothing)
                L_logit = torch.zeros((), device=device)
                if cfg.mcl_logit_distill:                # the "+Logit" variant, off by default
                    ens = ((la.float() + lb.float()) / 2).detach()
                    L_logit = mcl_kl(la.float(), ens, cfg.mcl_kd_T) + \
                        mcl_kl(lb.float(), ens, cfg.mcl_kd_T)
            # tau=0.1 puts the logits at +-10; a 128-wide exp-sum overflows fp16, so the whole
            # contrastive block is float32 regardless of AMP.
            with torch.amp.autocast("cuda", enabled=False):
                zs = [embeds[0](fa.float()), embeds[1](fb.float())]
                v, sv, i_, si = mcl_sup_loss(zs, y, cfg.mcl_tau, cfg.mcl_kd_T)
                L_mcl = cfg.mcl_alpha * v + cfg.mcl_gamma * sv + cfg.mcl_beta * i_ + cfg.mcl_lam * si
            L = L_ce + L_logit + L_mcl
            if not torch.isfinite(L):
                raise RuntimeError(f"non-finite loss @ step {gstep}")
            opt.zero_grad(set_to_none=True); scaler.scale(L).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip if cfg.grad_clip > 0 else 1e9)
            scaler.step(opt); scaler.update(); gstep += 1
            if gstep % cfg.log_every == 0:
                print(f"[{cfg.tag}] e{epoch:02d} s{gstep:05d} L={float(L.detach()):.3f} "
                      f"ce={float(L_ce.detach()):.2f} vcl={float(v.detach()):.2f} "
                      f"svcl={float(sv.detach()):.3f} icl={float(i_.detach()):.2f} "
                      f"sicl={float(si.detach()):.3f}", flush=True)
        va_a, va_b = eval_one(ea, va, device), eval_one(eb, va, device)
        te_a, te_b = eval_one(ea, te, device), eval_one(eb, te, device)
        imp = (va_a + va_b) > best["val_sum"]
        if imp: best.update(val_sum=va_a + va_b, a=va_a, b=va_b, test_a=te_a, test_b=te_b)
        print(f"== e{epoch:02d} [{cfg.tag}] {time.time()-t0:.0f}s val {cfg.arch_a}/{cfg.arch_b}="
              f"{va_a:.2f}/{va_b:.2f} test={te_a:.2f}/{te_b:.2f} best@val test="
              f"{best['test_a']:.2f}/{best['test_b']:.2f}{' ✓' if imp else ''}", flush=True)
        history.append({"epoch": epoch, "val_a": va_a, "val_b": va_b, "test_a": te_a, "test_b": te_b})
        with open(log_p + ".tmp", "w") as f:
            json.dump({"cfg": asdict(cfg), "best": best, "history": history}, f)
        os.replace(log_p + ".tmp", log_p)
        # ea/eb only, exactly like train_mutual -- deliberately NO "enc" key. infer_all.py's
        # "enc" branch is the SOLO path and loads it with cfg.arch_a (the CNN here), and
        # teacher-loading reads ck["enc"] too, so an "enc" holding the ViT would be a loaded gun.
        state = {"ea": ea.state_dict(), "eb": eb.state_dict(),
                 "embeds": embeds.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "gstep": gstep, "best": best, "history": history, "cfg": asdict(cfg)}
        if epoch % cfg.ckpt_every == 0: atomic_save(state, ckpt_p)
        if imp: atomic_save(state, best_p)
    print(f"DONE [{cfg.tag}] test@best-val {cfg.arch_a}/{cfg.arch_b}="
          f"{best['test_a']:.2f}/{best['test_b']:.2f}", flush=True)


# ============================ CRD (Tian et al., ICLR 2020) ============================
# Ported from the OFFICIAL implementation, github.com/HobbitLong/RepDistiller
# (crd/criterion.py, crd/memory.py, train_student.py, dataset/cifar100.py).
CRD_EPS = 1e-7                                        # `eps` in crd/criterion.py


class CRDEmbed(nn.Module):
    """`Embed` from crd/criterion.py: a single Linear into the 128-d projection space, then L2
    normalisation. One per side, because the student's and teacher's feature widths differ
    (384 vs 512 here). These are TRAINABLE and are part of the optimised parameter set
    (train_student.py appends embed_s and embed_t to trainable_list)."""

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.linear = nn.Linear(dim_in, dim_out)

    def forward(self, x):
        x = self.linear(x.view(x.size(0), -1))
        return x / x.pow(2).sum(1, keepdim=True).pow(0.5)


class ContrastMemory(nn.Module):
    """`ContrastMemory` from crd/memory.py -- the piece that makes CRD CRD, and the piece our
    existing `crd_mcl` ablation does not have.

    TWO buffers of n_data x 128, one per side: memory_v1 holds STUDENT embeddings, memory_v2
    holds TEACHER embeddings, both indexed by the sample's position in the training set. The
    student is scored against the teacher's memory and vice versa, which is what makes the loss
    symmetric.

    Initialisation is U(-stdv, stdv) with stdv = 1/sqrt(feat_dim/3). That is not arbitrary: the
    variance of U(-a, a) is a^2/3, so each row has expected squared norm feat_dim * a^2/3 = 1,
    i.e. the buffer starts on the unit sphere in expectation, matching the L2-normalised
    embeddings it will later hold.

    Z_v1 / Z_v2 are partition-function estimates fixed ONCE from the first batch
    (`out.mean() * n_data`) and then held constant for the whole run -- they live in the `params`
    buffer so they survive checkpointing. Getting this wrong (recomputing Z every step) would
    silently change the objective.

    The memory update is a momentum EMA at the sample's own index, renormalised to the unit
    sphere: mem <- normalize(m*mem + (1-m)*emb). It runs under no_grad and never back-props."""

    def __init__(self, feat_dim, n_data, K, T, momentum):
        super().__init__()
        self.K, self.n_data = int(K), int(n_data)
        # params = [K, T, Z_v1, Z_v2, momentum]; Z<0 means "not yet initialised"
        self.register_buffer("params", torch.tensor(
            [float(K), float(T), -1.0, -1.0, float(momentum)], dtype=torch.float64))
        stdv = 1.0 / math.sqrt(feat_dim / 3)
        self.register_buffer("memory_v1", torch.rand(self.n_data, feat_dim).mul_(2 * stdv).add_(-stdv))
        self.register_buffer("memory_v2", torch.rand(self.n_data, feat_dim).mul_(2 * stdv).add_(-stdv))

    def forward(self, v1, v2, y, idx):
        """v1: student embeddings (B, D). v2: teacher embeddings (B, D). y: dataset indices (B,).
        idx: (B, K+1) with idx[:, 0] == y (the positive) and K different-class negatives."""
        K, T = int(self.params[0].item()), float(self.params[1].item())
        momentum = float(self.params[4].item())
        B, D = v1.size(0), self.memory_v1.size(1)
        flat = idx.reshape(-1)
        # student anchor v1 scored against the TEACHER memory -> out_v1
        w2 = torch.index_select(self.memory_v2, 0, flat).detach().view(B, K + 1, D)
        out_v1 = torch.exp(torch.bmm(w2, v1.view(B, D, 1)) / T)
        # teacher anchor v2 scored against the STUDENT memory -> out_v2
        w1 = torch.index_select(self.memory_v1, 0, flat).detach().view(B, K + 1, D)
        out_v2 = torch.exp(torch.bmm(w1, v2.view(B, D, 1)) / T)
        # Z is estimated once, on the first batch, then frozen
        if float(self.params[2].item()) < 0:
            self.params[2] = (out_v1.mean() * self.n_data).double().detach()
            print(f"[crd] normalization constant Z_v1 set to {float(self.params[2]):.1f}", flush=True)
        if float(self.params[3].item()) < 0:
            self.params[3] = (out_v2.mean() * self.n_data).double().detach()
            print(f"[crd] normalization constant Z_v2 set to {float(self.params[3]):.1f}", flush=True)
        out_v1 = (out_v1 / float(self.params[2].item())).contiguous()
        out_v2 = (out_v2 / float(self.params[3].item())).contiguous()
        with torch.no_grad():                       # momentum EMA at the sample's own index
            p1 = torch.index_select(self.memory_v1, 0, y).mul_(momentum).add_(v1.detach(), alpha=1 - momentum)
            self.memory_v1.index_copy_(0, y, p1.div(p1.pow(2).sum(1, keepdim=True).pow(0.5)))
            p2 = torch.index_select(self.memory_v2, 0, y).mul_(momentum).add_(v2.detach(), alpha=1 - momentum)
            self.memory_v2.index_copy_(0, y, p2.div(p2.pow(2).sum(1, keepdim=True).pow(0.5)))
        return out_v1, out_v2


def crd_contrast_loss(x, n_data):
    """`ContrastLoss` from crd/criterion.py -- the NCE binary-classification bound of Eq.10/18.

        Pn    = 1/M                    (the noise distribution: uniform over the dataset)
        log D1 = log(  P_pos / (P_pos + m*Pn) )          for the single positive
        log D0 = log(  m*Pn  / (P_neg + m*Pn) )          for each of the m negatives
        loss   = -(sum log D1 + sum log D0) / B

    This is NOT a softmax InfoNCE, and the paper is explicit that the difference matters:
    "Our formulation is similar to the InfoNCE loss ... However we use a different objective and
    bound, which in our experiments we found to be more effective than InfoNCE." Table 6 measures
    it. Our existing `abl_cnn_vit_crd_mcl` run uses softmax InfoNCE with in-batch negatives and
    is therefore a different method -- that run stands as an MCL-ICL analogue, not as CRD.

    x: (B, K+1, 1), already divided by Z, with x[:, 0] the positive."""
    B, m = x.size(0), x.size(1) - 1
    Pn = 1.0 / float(n_data)
    P_pos = x.select(1, 0)
    log_D1 = torch.div(P_pos, P_pos.add(m * Pn + CRD_EPS)).log()
    P_neg = x.narrow(1, 1, m)
    log_D0 = torch.div(torch.full_like(P_neg, m * Pn), P_neg.add(m * Pn + CRD_EPS)).log()
    return -(log_D1.sum(0) + log_D0.view(-1, 1).sum(0)) / B


class CRDLoss(nn.Module):
    """`CRDLoss` from crd/criterion.py. Symmetric by construction:
      (a) teacher as anchor, positive/negatives drawn over the student side;
      (b) student as anchor, positive/negatives drawn over the teacher side.
    loss = s_loss + t_loss."""

    def __init__(self, s_dim, t_dim, cfg, n_data):
        super().__init__()
        self.embed_s = CRDEmbed(s_dim, cfg.crd_feat_dim)
        self.embed_t = CRDEmbed(t_dim, cfg.crd_feat_dim)
        self.contrast = ContrastMemory(cfg.crd_feat_dim, n_data, cfg.crd_k, cfg.crd_t, cfg.crd_m)
        self.n_data = n_data

    def forward(self, f_s, f_t, y, idx):
        v_s, v_t = self.embed_s(f_s.float()), self.embed_t(f_t.float())
        out_s, out_t = self.contrast(v_s, v_t, y, idx)
        return (crd_contrast_loss(out_s, self.n_data)
                + crd_contrast_loss(out_t, self.n_data)).squeeze()


class CRDSampleDataset(torch.utils.data.Dataset):
    """`CIFAR100InstanceSample` from dataset/cifar100.py, in mode='exact'.

    Each item is (img, target, index, sample_idx) where sample_idx[0] = index (the positive is
    the sample itself) and sample_idx[1:] are K negatives drawn from `cls_negative[target]` --
    i.e. from samples of a DIFFERENT CLASS. That label-aware negative policy is not incidental:
    Table 6 ablates it against plain i != j sampling and the reported CRD numbers use y_i != y_j.

    RepDistiller draws negatives WITHOUT replacement whenever K <= len(cls_negative); we do the
    same, via Generator.choice(..., replace=False, shuffle=False), which is ~12x faster than
    np.random.choice at our scale (measured) for identical semantics.

    RNG SEEDING IS SUBTLE AND EASY TO GET WRONG. DataLoader workers are re-created every epoch,
    each receiving a fresh copy of this dataset with `_rng = None`. Seeding that generator from a
    fixed value (e.g. cfg.seed + worker_id) would therefore hand out the SAME negatives every
    single epoch -- silently, with no error and no visible symptom. We instead seed it from the
    global numpy RNG, which `seed_worker` re-seeds per worker per epoch from torch.initial_seed().
    That varies across epochs and workers while staying fully reproducible from cfg.seed, and it
    also behaves correctly at num_workers=0, where the single cached generator simply continues
    its stream across epochs."""

    def __init__(self, base, targets, k, seed):
        self.base, self.k, self._seed = base, int(k), int(seed)
        t = np.asarray(targets, dtype=np.int64)
        # int32 keeps this list ~72 MB at 200 classes x 90k samples instead of ~143 MB
        self.cls_negative = [np.where(t != c)[0].astype(np.int32)
                             for c in range(int(t.max()) + 1)]
        self._rng = None

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        if self._rng is None:                        # see the seeding note in the class docstring
            self._rng = np.random.default_rng(np.random.randint(0, 2 ** 31 - 1))
        img, target = self.base[i]
        neg = self.cls_negative[target]
        if self.k > len(neg):                        # replace=True branch in the original
            sel = self._rng.integers(0, len(neg), self.k)
        else:
            sel = self._rng.choice(len(neg), self.k, replace=False, shuffle=False)
        out = np.empty(self.k + 1, dtype=np.int32)
        out[0] = i                                   # mode='exact': positive == this sample
        out[1:] = neg[sel]
        return img, target, i, torch.from_numpy(out)


def build_loaders_crd(cfg):
    """Same data pipeline and the SAME seed-independent val split as build_loaders, but the train
    set is wrapped so each item also carries its index and its K negatives. Kept separate rather
    than folded into build_loaders so no existing run's behaviour can change.

    Mixup/CutMix must be OFF here and the caller is expected to enforce it -- see train_crd."""
    d = _ensure_tinyimagenet(cfg.data_root)
    train_ops = [transforms.RandomCrop(cfg.img_size, padding=8), transforms.RandomHorizontalFlip()]
    if cfg.randaug:
        train_ops.append(transforms.RandAugment(num_ops=2, magnitude=9))
    train_ops += [transforms.ToTensor(), transforms.Normalize(TIN_MEAN, TIN_STD)]
    if cfg.randaug:
        train_ops.append(transforms.RandomErasing(p=0.25))
    train_tf = transforms.Compose(train_ops)
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(TIN_MEAN, TIN_STD)])

    full_train = torchvision.datasets.ImageFolder(os.path.join(d, "train"), train_tf)
    val_view = torchvision.datasets.ImageFolder(os.path.join(d, "train"), eval_tf)
    test = TINVal(d, full_train.class_to_idx, eval_tf)

    n = len(full_train); n_val = int(round(n * cfg.val_fraction))
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(0)).tolist()
    val_idx, tr_idx = idx[:n_val], idx[n_val:]       # byte-identical split to build_loaders
    tr_set = torch.utils.data.Subset(full_train, tr_idx)
    val_set = torch.utils.data.Subset(val_view, val_idx)
    targets = [full_train.targets[i] for i in tr_idx]
    crd_set = CRDSampleDataset(tr_set, targets, cfg.crd_k, cfg.seed)
    print(f"[data] Tiny-ImageNet: train={len(tr_set)} val={len(val_set)} test={len(test)} "
          f"classes={len(full_train.classes)} | CRD n_data={len(tr_set)} K={cfg.crd_k}", flush=True)

    g = torch.Generator(); g.manual_seed(cfg.seed)
    return (DataLoader(crd_set, cfg.batch_size, True, num_workers=cfg.num_workers, pin_memory=True,
                       drop_last=True, generator=g, worker_init_fn=seed_worker),
            DataLoader(val_set, 256, False, num_workers=cfg.num_workers, pin_memory=True),
            DataLoader(test, 256, False, num_workers=cfg.num_workers, pin_memory=True),
            len(tr_set))


def train_crd(cfg):
    """CRD [Tian et al., ICLR 2020], ported from the official RepDistiller implementation.

    Total loss, exactly as helper/loops.py composes it and Appendix Eq.27 states:

        L = gamma * CE(student_logits, label)
          + alpha * KD(student_logits, teacher_logits)        # 0 for pure CRD
          + beta  * L_CRD(student_feat, teacher_feat)

    with gamma = 1, alpha = 0, beta = 0.8 (README: `-a 0 -b 0.8`; Appendix 6.4: "CRD: beta = 0.8").

    Features are the PENULTIMATE vectors (`feat[-1]`), 384 for our ViT student and 512 for the
    ResNet-18 teacher, each passed through its own trainable Linear into a shared 128-d space and
    L2-normalised.

    DEVIATIONS, all deliberate:
      * MIXUP/CUTMIX IS FORCED OFF. This is not a style choice. The memory buffer is indexed by
        dataset sample: a mixed image is a blend of two samples and has no single index, so
        writing its embedding under one of them would poison the buffer and corrupt every later
        positive drawn from it. RepDistiller uses crop+flip only. RandAugment stays on -- it
        perturbs a sample without changing its identity, which the momentum EMA absorbs exactly
        as it absorbs crop/flip. train_crd raises if mix_prob > 0 rather than silently ignoring it.
      * Recipe. Ours (AdamW, cosine, 70 epochs, 64px) rather than theirs (SGD, lr 0.05 decayed
        x0.1 every 30 epochs after 150 until 240, batch 64, CIFAR-100 at 32px, crop+flip only).
        Our number is therefore NOT comparable to the accuracies printed in the CRD paper.
        Note this touches the LOSS too, not just the optimiser: RepDistiller's classification
        term is a plain cross-entropy, ours carries label smoothing 0.1 like every other run in
        our table. Say so rather than calling the CE term identical.
      * tau = 0.1, not the repo's 0.07 default. Sec 4.5: "All experiments but those on ImageNet
        use a temperature of 0.1. For ImageNet, we use tau = 0.07." Tiny-ImageNet at 64px with
        100k images is CIFAR-scale, so 0.1 is the value the paper prescribes.

    MEMORY: the K+1 row gather is B x (K+1) x 128 floats per side. At B=128, K=16384 that is
    ~1.07 GB per side, ~2.1 GB total, on top of both networks. If that OOMs, Sec 4.5 sanctions
    the fallback in the authors' own words -- "in practice N = 4096 should suffice" (<0.1% error
    difference) -- which costs ~537 MB. Set cfg.crd_k = 4096."""
    set_seed(cfg.seed); device = "cuda" if torch.cuda.is_available() else "cpu"; preflight(device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    if not os.path.isfile(cfg.teacher_ckpt):
        print(f"[crd] teacher ckpt missing ({cfg.teacher_ckpt}) -> run its scratch first; SKIP.", flush=True)
        return
    if cfg.mix_prob > 0:
        raise ValueError(
            "CRD requires mix_prob=0: the memory buffer is keyed by dataset index and a mixed "
            "image has no single index, so its embedding would corrupt the buffer. Set mix_prob=0.")

    tr, va, te, n_data = build_loaders_crd(cfg)
    student = make_encoder(cfg.arch_a, cfg).to(device)
    teacher = make_encoder(cfg.teacher_arch, cfg).to(device)
    tck = torch.load(cfg.teacher_ckpt, map_location=device)
    teacher.load_state_dict(tck["enc"]); teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    if cfg.crd_k >= n_data:
        raise ValueError(f"crd_k ({cfg.crd_k}) must be < n_data ({n_data})")
    if cfg.crd_alpha > 0 and abs(cfg.dml_T - 4.0) > 1e-9:
        print(f"[crd] WARNING: crd_alpha={cfg.crd_alpha} enables the Hinton-KD term, but dml_T="
              f"{cfg.dml_T}. The CRD+KD row uses T=4 (repo --kd_T default); set dml_T=4.", flush=True)
    with torch.no_grad():                                   # probe the two feature widths
        S = cfg.img_size
        probe = torch.linspace(-1, 1, 2 * 3 * S * S, device=device).reshape(2, 3, S, S)
        was = student.training; student.eval()
        s_dim = student.forward_feat(probe)[0].size(1)
        t_dim = teacher.forward_feat(probe)[0].size(1)
        student.train(was)
    crd = CRDLoss(s_dim, t_dim, cfg, n_data).to(device)

    params = list(student.parameters()) + list(crd.embed_s.parameters()) + list(crd.embed_t.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
    total = cfg.epochs * len(tr); warm = cfg.warmup_epochs * len(tr)
    start, gstep, best = 0, 0, {"val": 0.0, "test": 0.0}
    history = []; stem, ckpt_p, best_p, log_p = _paths(cfg)
    gather_gb = 2 * cfg.batch_size * (cfg.crd_k + 1) * cfg.crd_feat_dim * 4 / 1e9
    print(f"=== CRD teacher={cfg.teacher_arch}(frozen) -> student={cfg.arch_a} | {stem} ===", flush=True)
    print(f"[crd] s_dim={s_dim} t_dim={t_dim} -> {cfg.crd_feat_dim}d | K={cfg.crd_k} tau={cfg.crd_t} "
          f"m={cfg.crd_m} | gamma={cfg.crd_gamma} alpha={cfg.crd_alpha} beta={cfg.crd_beta} | "
          f"n_data={n_data} | memory={2 * n_data * cfg.crd_feat_dim * 4 / 1e6:.0f}MB "
          f"gather~{gather_gb:.2f}GB/step", flush=True)
    if cfg.resume and os.path.isfile(ckpt_p):
        ck = torch.load(ckpt_p, map_location=device)
        for key in ("crd_k", "crd_feat_dim"):
            if ck.get("cfg", {}).get(key) not in (None, getattr(cfg, key)):
                raise RuntimeError(
                    f"checkpoint {ckpt_p} was written with {key}={ck['cfg'][key]} but this run asks "
                    f"for {getattr(cfg, key)}. The memory buffer is part of the objective; use a "
                    f"different tag.")
        student.load_state_dict(ck["student"]); crd.load_state_dict(ck["crd"])
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, gstep, best, history = ck["epoch"] + 1, ck["gstep"], ck.get("best", best), ck.get("history", [])
        print(f"[resume] epoch={start} best={best} Z=({float(crd.contrast.params[2]):.1f}, "
              f"{float(crd.contrast.params[3]):.1f})", flush=True)

    for epoch in range(start, cfg.epochs):
        t0 = time.time()
        for x, y, sidx, cidx in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            sidx = sidx.to(device, non_blocking=True).long()
            cidx = cidx.to(device, non_blocking=True).long()
            for g in opt.param_groups: g["lr"] = cosine_lr(gstep, total, warm, cfg.lr)
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                f_s, s_logits = student.forward_feat(x)
                with torch.no_grad():
                    f_t, t_logits = teacher.forward_feat(x)
                L_ce = F.cross_entropy(s_logits, y, label_smoothing=cfg.label_smoothing)
                L_div = dml_kl(s_logits.float(), t_logits.float(), cfg.dml_T) \
                    if cfg.crd_alpha > 0 else torch.zeros((), device=device)
            # exp(score/tau) reaches e^{1/0.07} ~ 1.6e6 and overflows fp16, so the whole
            # contrastive block runs in float32 regardless of the AMP setting.
            with torch.amp.autocast("cuda", enabled=False):
                L_crd = crd(f_s.float(), f_t.float().detach(), sidx, cidx)
            L = cfg.crd_gamma * L_ce + cfg.crd_alpha * L_div + cfg.crd_beta * L_crd
            if not torch.isfinite(L):
                raise RuntimeError(f"non-finite loss @ step {gstep}")
            opt.zero_grad(set_to_none=True); scaler.scale(L).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip if cfg.grad_clip > 0 else 1e9)
            scaler.step(opt); scaler.update(); gstep += 1
            if gstep % cfg.log_every == 0:
                print(f"[{cfg.tag}] e{epoch:02d} s{gstep:05d} L={float(L.detach()):.3f} "
                      f"ce={float(L_ce.detach()):.2f} crd={float(L_crd.detach()):.3f}", flush=True)
        v, t = eval_one(student, va, device), eval_one(student, te, device)
        imp = v > best["val"]
        if imp: best.update(val=v, test=t)
        print(f"== e{epoch:02d} [{cfg.tag}] {time.time()-t0:.0f}s val={v:.2f} test={t:.2f} "
              f"best@val test={best['test']:.2f}{' ✓' if imp else ''}", flush=True)
        history.append({"epoch": epoch, "val": v, "test": t})
        with open(log_p + ".tmp", "w") as f:
            json.dump({"cfg": asdict(cfg), "best": best, "history": history}, f)
        os.replace(log_p + ".tmp", log_p)
        state = {"student": student.state_dict(), "enc": student.state_dict(),
                 "crd": crd.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "gstep": gstep, "best": best, "history": history,
                 "cfg": asdict(cfg)}
        if epoch % cfg.ckpt_every == 0: atomic_save(state, ckpt_p)
        if imp: atomic_save(state, best_p)
    print(f"DONE [{cfg.tag}] student={cfg.arch_a} test@best-val={best['test']:.2f}", flush=True)


# ============================ OFA-KD (Hao et al., NeurIPS 2023) ============================
# Ported from the OFFICIAL implementation, github.com/Hao840/OFAKD (distillers/ofa.py,
# distillers/utils.py, custom_forward/vision_transformer.py, train.py). Where the code and the
# paper disagree, the CODE is authoritative and the disagreement is documented.
#
# OFA_VIT_STAGE_IDX -- which block output each "stage" taps for a 12-block ViT.
# The paper says the model is "evenly divided into four parts", which would be blocks 3/6/9/12
# (indices 2/5/8/11). The official stage_info() for vit_small_patch16_224 / vit_base / deit_tiny
# instead returns indices 1, 3, 9, 11 for stages 1-4. They are NOT evenly spaced. We follow the
# code. Our ViT-Small has the same depth (12) and width (384) as vit_small_patch16_224, so the
# table transfers unchanged.
OFA_VIT_STAGE_IDX = {1: 1, 2: 3, 3: 9, 4: 11}


def ofa_loss(logits_student, logits_teacher, target_mask, gamma, temperature=1.0):
    """The OFA loss, transcribed from `ofa_loss()` in the official distillers/ofa.py:

        prod = (pred_teacher + target_mask) ** eps
        loss = sum(-(prod - target_mask) * log(pred_student))

    Expanded, with c-hat the target class:

        L = -[(1 + p^t_chat)^gamma - 1] * log p^s_chat  -  sum_{c != chat} (p^t_c)^gamma * log p^s_c

    THIS IS NOT PAPER EQ.6, and the difference matters twice over:
      * Eq.6 has (1 + p^t_chat)^gamma on the target term; the code subtracts 1 from it.
      * Eq.6 leaves the non-target coefficients as p^t_c; the code raises them to gamma as well.
    The consequence is structural. At gamma = 1 the code reduces to
    -sum_c p^t_c log p^s_c, i.e. PURE soft distillation against the teacher with NO ground-truth
    term -- whereas Eq.5/6 at gamma = 1 is "CE + KD" because the paper folds the label term into
    the same expression. The official trainer therefore adds the ground-truth CE back as a
    SEPARATE, separately-weighted loss (see train_ofa). Implementing Eq.6 literally would
    double-count the label term.

    `torch.log(F.softmax(.))` in the original is replaced by `F.log_softmax(.)`: mathematically
    identical, numerically safe against log(0). No other change.

    target_mask is a float one-hot of the target class; the teacher side carries no gradient."""
    log_p_s = F.log_softmax(logits_student.float() / temperature, dim=1)
    p_t = F.softmax(logits_teacher.float().detach() / temperature, dim=1)
    prod = (p_t + target_mask) ** gamma
    return torch.sum(-(prod - target_mask) * log_p_s, dim=-1).mean()


def ofa_target_mask(mix_y, num_classes, device):
    """One-hot of the target class. The official code takes `F.one_hot(label.argmax(-1))` when the
    label is soft (mixup / label smoothing), i.e. a SINGLE hard class -- the dominant one -- not a
    mixture. Our mix_batch carries (y_a, y_b, lam) instead of a soft vector; the argmax of
    lam*onehot(y_a) + (1-lam)*onehot(y_b) is y_a when lam >= 0.5 and y_b otherwise, which is what
    we reproduce here."""
    ya, yb, lam = mix_y
    y = ya if lam >= 0.5 else yb
    return F.one_hot(y, num_classes).float().to(device)


class OFAExitBranch(nn.Module):
    """A student exit branch for a ViT, transcribed from the non-CNN path of OFA.__init__.

    Official construction, in order:
        TokenFnContext(token_num, patch_merger) -> blocks -> TokenFilter(keep cls) -> Flatten
        -> nn.Linear(feature_dim_s, num_classes)

    Two of those collapse to identity at our resolution, and that is worth stating because it is
    derived, not assumed:
      * patch_merger. The official code computes patch_grid = int(patch_num ** .5) -- note
        patch_num INCLUDES the cls token, so 197 -> 14 by truncation -- then
        merge_num = max(int(log2(patch_grid / 7)), 0). For us patch_num = 65 -> patch_grid = 8,
        and int(log2(8/7)) = 0, so merge_num = 0 and there is NO PatchMerging. (At their 224px /
        14x14 it is 1.) TokenFnContext around an empty Sequential is then the identity.
      * The projector applies NO LayerNorm before the classifier -- timm's Block is pre-norm, so
        the Linear reads the raw residual stream. We match that.

    Block count is `max(4 - stage, 1)`: 3, 2, 1, 1 for stages 1-4. Heads = 4 (num_heads=4 in the
    official code), and the block is a PLAIN ViT block -- timm's, so no LSA, even though the
    student's own blocks use LSA. Weights follow `init_weights`: trunc_normal_(std=.02) on Linear
    with zero bias."""

    def __init__(self, dim, n_blocks, num_classes):
        super().__init__()
        self.blocks = nn.ModuleList([Block(dim, heads=4, lsa=False) for _ in range(n_blocks)])
        self.fc = nn.Linear(dim, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, seq):
        for blk in self.blocks:
            seq = blk(seq)
        return self.fc(seq[:, 0])                      # TokenFilter keeps the cls token


def train_ofa(cfg):
    """OFA-KD [Hao et al., NeurIPS 2023], ported from the official repository.

    The method: give up on matching features, and instead attach exit branches to the student that
    project each intermediate stage into LOGITS space, where architecture-specific information is
    gone. Every branch -- and the student's own head -- is trained against the FROZEN teacher's
    final logits with the OFA loss, which up-weights the target class by (1 + p^t_target)^gamma so
    the student learns less from a teacher that is unsure. Branches are discarded at test time, so
    inference cost is unchanged.

    Total loss, exactly as the official trainer composes it:

        L = gt_weight     * CE(student_logits, label)                       # ground truth
          + kd_weight     * ofa_loss(student_logits, teacher_logits, ...)   # final head
          + branch_weight * sum_stages ofa_loss(branch_logits, teacher_logits, ...)

    all three weights defaulting to 1.0 (train.py). The ground-truth term is SEPARATE because the
    official ofa_loss carries no label term -- see ofa_loss for why the paper's Eq.6 reads as
    though it does.

    Deviations from the paper's experimental setup, all deliberate and all reportable:
      * Recipe. Ours (AdamW, cosine+warm-up, RandAugment, mixup/CutMix, label smoothing, 70
        epochs, 64px), not theirs (300 epochs at 224px on CIFAR-100 upsampled). Every baseline in
        our table runs our recipe; that is the point. Our numbers are therefore NOT comparable to
        the accuracies printed in the OFA-KD paper.
        Note this deviation is unusually mild for once: they also train ViT students with AdamW.
      * Gradient clipping. We use cfg.ofa_grad_clip = 5.0 rather than our usual 1.0, because Sec
        4.3 ablates precisely this and adopts max-norm 5 "in all experiments" -- the (1+p)^gamma
        factor inflates the loss scale, so clipping is part of the method, not of the recipe.
      * ViT student only. The official CNN-student branch is a stack of SepConv down-sample blocks;
        we do not implement it, because our reported direction is CNN -> ViT and shipping an
        untested second path would be worse than not having it."""
    set_seed(cfg.seed); device = "cuda" if torch.cuda.is_available() else "cpu"; preflight(device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    if not os.path.isfile(cfg.teacher_ckpt):
        print(f"[ofa] teacher ckpt missing ({cfg.teacher_ckpt}) -> run its scratch first; SKIP.", flush=True)
        return
    if cfg.arch_a != "vit":
        raise NotImplementedError(
            "train_ofa implements the official ViT-student branch only. A CNN student needs the "
            "SepConv down-sample projector from distillers/ofa.py, which is not ported here.")
    stages = [int(s) for s in str(cfg.ofa_stages).split(",") if s.strip()]
    if not stages or any(s not in OFA_VIT_STAGE_IDX for s in stages):
        raise ValueError(f"ofa_stages must be a subset of 1..4; got {cfg.ofa_stages!r}")
    if len(set(stages)) != len(stages):                # a repeat would silently double-count
        raise ValueError(f"ofa_stages has duplicates: {cfg.ofa_stages!r}")

    tr, va, te = build_loaders(cfg)
    student = make_encoder(cfg.arch_a, cfg).to(device)
    teacher = make_encoder(cfg.teacher_arch, cfg).to(device)
    tck = torch.load(cfg.teacher_ckpt, map_location=device)
    teacher.load_state_dict(tck["enc"]); teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    depth = len(student.blocks)
    if depth != 12:
        raise ValueError(f"OFA_VIT_STAGE_IDX is the official table for a 12-block ViT; got {depth}")
    # branch i taps block OFA_VIT_STAGE_IDX[i] and holds max(4 - i, 1) blocks
    branches = nn.ModuleDict({
        str(s): OFAExitBranch(cfg.embed_dim, max(4 - s, 1), cfg.num_classes) for s in stages
    }).to(device)
    idxs = [OFA_VIT_STAGE_IDX[s] for s in stages]

    params = list(student.parameters()) + list(branches.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
    total = cfg.epochs * len(tr); warm = cfg.warmup_epochs * len(tr)
    start, gstep, best = 0, 0, {"val": 0.0, "test": 0.0}
    history = []; stem, ckpt_p, best_p, log_p = _paths(cfg)
    print(f"=== OFA teacher={cfg.teacher_arch}(frozen) -> student={cfg.arch_a} | {stem} ===", flush=True)
    print(f"[ofa] stages={stages} -> block idx {idxs} (official stage_info table) | "
          f"branch blocks={[max(4 - s, 1) for s in stages]} | gamma={cfg.ofa_gamma} "
          f"T={cfg.ofa_temperature} | w_gt={cfg.ofa_gt_weight} w_kd={cfg.ofa_kd_weight} "
          f"w_branch={cfg.ofa_branch_weight} | clip={cfg.ofa_grad_clip} | "
          f"branch params={n_params(branches):.2f}M (discarded at test)", flush=True)
    if cfg.resume and os.path.isfile(ckpt_p):
        ck = torch.load(ckpt_p, map_location=device)
        saved = ck.get("cfg", {}).get("ofa_stages")
        if saved is not None and str(saved) != str(cfg.ofa_stages):
            raise RuntimeError(
                f"checkpoint {ckpt_p} was written with ofa_stages={saved!r} but this run asks for "
                f"{cfg.ofa_stages!r}. The branch set is part of the objective, so resuming across "
                f"a change would silently mix two configurations. Use a different tag.")
        student.load_state_dict(ck["student"]); branches.load_state_dict(ck["branches"])
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, gstep, best, history = ck["epoch"] + 1, ck["gstep"], ck.get("best", best), ck.get("history", [])
        print(f"[resume] epoch={start} best={best}", flush=True)

    for epoch in range(start, cfg.epochs):
        t0 = time.time()
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            for g in opt.param_groups: g["lr"] = cosine_lr(gstep, total, warm, cfg.lr)
            x, my = mix_batch(x, y, cfg)
            tmask = ofa_target_mask(my, cfg.num_classes, device)
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                s_logits, feats = student.forward_ofa(x, idxs)
                with torch.no_grad():
                    t_logits = teacher(x)[1].float()
                L_gt = mix_ce(s_logits, my, cfg.label_smoothing)
                L_kd = ofa_loss(s_logits, t_logits, tmask, cfg.ofa_gamma, cfg.ofa_temperature)
                L_br = sum(ofa_loss(branches[str(s)](feats[OFA_VIT_STAGE_IDX[s]]),
                                    t_logits, tmask, cfg.ofa_gamma, cfg.ofa_temperature)
                           for s in stages)
                L = (cfg.ofa_gt_weight * L_gt + cfg.ofa_kd_weight * L_kd
                     + cfg.ofa_branch_weight * L_br)
            if not torch.isfinite(L):
                raise RuntimeError(f"non-finite loss @ step {gstep}")
            opt.zero_grad(set_to_none=True); scaler.scale(L).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.ofa_grad_clip if cfg.ofa_grad_clip > 0 else 1e9)
            scaler.step(opt); scaler.update(); gstep += 1
            if gstep % cfg.log_every == 0:
                print(f"[{cfg.tag}] e{epoch:02d} s{gstep:05d} L={float(L.detach()):.3f} "
                      f"gt={float(L_gt.detach()):.2f} kd={float(L_kd.detach()):.2f} "
                      f"branch={float(L_br.detach()):.2f}", flush=True)
        # Branches are training-only; eval_one uses the student's own head, so the reported
        # accuracy already reflects "branches removed, no extra inference overhead".
        v, t = eval_one(student, va, device), eval_one(student, te, device)
        imp = v > best["val"]
        if imp: best.update(val=v, test=t)
        print(f"== e{epoch:02d} [{cfg.tag}] {time.time()-t0:.0f}s val={v:.2f} test={t:.2f} "
              f"best@val test={best['test']:.2f}{' ✓' if imp else ''}", flush=True)
        history.append({"epoch": epoch, "val": v, "test": t})
        with open(log_p + ".tmp", "w") as f:
            json.dump({"cfg": asdict(cfg), "best": best, "history": history}, f)
        os.replace(log_p + ".tmp", log_p)
        state = {"student": student.state_dict(), "enc": student.state_dict(),
                 "branches": branches.state_dict(), "opt": opt.state_dict(),
                 "scaler": scaler.state_dict(), "epoch": epoch, "gstep": gstep,
                 "best": best, "history": history, "cfg": asdict(cfg)}
        if epoch % cfg.ckpt_every == 0: atomic_save(state, ckpt_p)
        if imp: atomic_save(state, best_p)
    print(f"DONE [{cfg.tag}] student={cfg.arch_a} test@best-val={best['test']:.2f}", flush=True)


# ============================ H-GKD (Yang et al., 2023) ============================
class MemoryQueue(nn.Module):
    """The K-entry FIFO memory queue of Sec 3.2.2. It holds ONLY frozen-teacher embeddings --
    the student's embedding "does not en-queue and only computes the similarity distribution."
    Everything is a registered buffer so the queue checkpoints and restores with the run
    (resuming with an empty queue would silently change the objective for a whole epoch)."""

    def __init__(self, dim, K):
        super().__init__()
        self.K = int(K)
        self.register_buffer("queue", torch.zeros(self.K, dim))
        self.register_buffer("ptr", torch.zeros((), dtype=torch.long))
        self.register_buffer("filled", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def enqueue(self, z):
        """FIFO insert. z: (B, D), already L2-normalised and detached."""
        z = z.detach().to(self.queue.dtype)
        B = z.size(0)
        if B >= self.K:                                   # batch larger than the queue: keep the tail
            self.queue.copy_(z[-self.K:]); self.ptr.zero_(); self.filled.fill_(self.K); return
        p = int(self.ptr); end = p + B
        if end <= self.K:
            self.queue[p:end] = z
        else:                                             # wrap around
            cut = self.K - p
            self.queue[p:] = z[:cut]; self.queue[:end - self.K] = z[cut:]
        self.ptr.fill_(end % self.K)
        self.filled.fill_(min(self.K, int(self.filled) + B))

    def keys(self):
        return self.queue[:int(self.filled)]


def pearson_rows(a, b, eps=1e-8):
    """Row-wise Pearson correlation coefficient between two distributions."""
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    den = (a.pow(2).sum(-1).sqrt() * b.pow(2).sum(-1).sqrt()).clamp_min(eps)
    return (a * b).sum(-1) / den


def hgkd_sim_loss(t_emb, s_emb, keys, tau):
    """Sec 3.2.2, Eq. L_sim = -L_Pearson(P^T, P^S).

        P^T_i = softmax_k( t^T(x_i) . t^T(x_k) / tau ),   k over the queue
        P^S_i = softmax_k( t^S(x_i) . t^T(x_k) / tau )

    Note the asymmetry the paper is explicit about: the KEYS are teacher embeddings in BOTH
    distributions. Only the QUERY differs (teacher's own embedding vs the student's). We then
    maximise the correlation of the two distributions, i.e. minimise its negative.

    Computed in float32: at tau = 0.009 the logits reach ~1/tau = 111, which overflows fp16.
    P^T is detached -- the teacher is frozen and this is the target distribution.

    NORMALISATION is CONFIRMED by the Appendix pseudo-code ("output norm teacher features" /
    "output norm student features"), and is independently forced by the paper's own remark that
    "the similarity between t^T(x_i) and the current-updated element t^T(x_{k+1}) (which is
    itself) is the largest among the current step": for a raw dot product that is false in
    general -- an unrelated instance with a larger norm can outscore the self-pair -- and it is
    guaranteed only on the unit sphere. The caller normalises both embeddings before they arrive.

    A PAPER INCONSISTENCY WE DO NOT SILENTLY RESOLVE. Sec 3.2.2 states in prose that "t^S(x_i)
    does not en-queue and only computes the similarity distribution", and its equations define
    P^S with teacher keys t^T(x_k) explicitly. The Appendix pseudo-code instead does

        Q.enqueue(T_features); Q.cal_similarity()
        Q.enqueue(S_features); Q.cal_similarity()
        L_Pear = Pearson(Q); Q.dequeue()

    i.e. it pushes the STUDENT features too, computes, then pops them. Taken literally that
    makes P^T and P^S different lengths (K vs K+B) and Pearson between them undefined, so the
    pseudo-code cannot be implemented as written. We therefore follow the EQUATIONS, which are
    the only self-consistent, dimensionally valid reading: teacher keys in both distributions,
    student never en-queued. This is a real ambiguity in the source and belongs in the paper,
    not in a silent choice here.

    En-queueing is per-BATCH rather than per-instance: their text walks through one x_i at a
    time, but with a batch of B the whole batch enters the queue together, so each query also
    sees its B-1 batch-mates one step earlier than a strict reading would put them. For a FIFO
    of thousands this is immaterial, and it is the standard MoCo-style implementation."""
    logits_t = (t_emb.detach().float() @ keys.t().float()) / tau
    logits_s = (s_emb.float() @ keys.t().float()) / tau
    p_t = logits_t.softmax(-1).detach()
    p_s = logits_s.softmax(-1)
    return (-pearson_rows(p_t, p_s)).mean()


def hgkd_norm_grid(g, mode):
    """The "output norm" applied to BOTH towers in the Appendix pseudo-code:

        T_features = T(imgs)   # frozen teacher and output norm teacher features
        S_features = S(imgs)   # output norm student features

    Applied once, then consumed by BOTH L_feat and the queue similarity -- which is exactly how
    the pseudo-code uses `T_features` / `S_features`. "norm" is not defined further; per-token L2
    is the reading that makes one operation serve both losses (the queue needs unit vectors for
    tau to mean anything), so it is the default. `layer` and `none` are provided to test the
    alternatives; `none` reproduces this file's pre-appendix behaviour."""
    g = g.float()
    if mode == "l2_token":
        return F.normalize(g, dim=-1)
    if mode == "layer":
        return F.layer_norm(g, (g.size(-1),))
    if mode == "none":
        return g
    raise ValueError(f"hgkd_feat_norm must be l2_token|layer|none; got {mode!r}")


def hgkd_feat_loss(t_grid, s_grid):
    """Sec 4 / Eq. L_feat = sum_i MSE(t^T(x_i), t^S(x_i)), on the NORMALISED features.

    The property that separates this from our bridge is DENSITY, not rawness: the loss is taken
    over EVERY token position, not only the masked ones. Their student is a UNet whose decoder
    reconstructs the whole map, so most of the loss sits where nothing was hidden.

    CORRECTION -- an earlier version of this file called this "raw coordinate MSE on
    unnormalised features" and made that the headline contrast with our contrastive bridge.
    The Appendix pseudo-code disproves it: both feature outputs are normalised before L_feat
    is computed (see hgkd_norm_grid). So the honest contrast is narrower and must be stated
    that way: they take a coordinate-wise MSE between NORMALISED token grids over ALL
    positions; we take a contrastive score over MASKED positions only. Coordinate-wise vs
    relational still stands -- MSE on the unit sphere is still a coordinate loss, and it is
    exactly our `mse_pool_loss` control -- but "they never normalise" was wrong.

    Reduction: the paper writes sum_i MSE(.), a SUM over instances of a per-instance MSE. We
    take the mean over batch and elements -- the same objective up to a constant factor, and
    the only form whose gradient scale is usable next to a cross-entropy term."""
    return (s_grid.float() - t_grid.detach().float()).pow(2).mean()


def train_hgkd(cfg):
    """H-GKD OBJECTIVE PORT [Yang et al., 2023] -- NOT a reproduction, and the paper must say so.

    A faithful reproduction is out of reach: it needs a CAE-L/MAE/BEiT ViT-Large teacher
    pre-trained for 1600 epochs, a submanifold-sparse-convolution UNet ResNet-50 student,
    ImageNet-1K and 8x V100. What IS reproducible, and what actually settles the question our
    title picks a fight over, is their OBJECTIVE under conditions otherwise identical to every
    run we report:

        L_HGKD = L_sim + L_feat        (Sec 4, an UNWEIGHTED sum -- no coefficients at all)

    Mapping of their pipeline onto ours, component by component:
      their frozen pre-trained MIM teacher   -> our frozen scratch-trained solo CNN
      their sparse-conv encoder on the mask  -> our `forward_context` (_remask + BN-eval)
      their UNet decoder filling the holes   -> our Predictor (learned mask token + 2 blocks)
      their conv projection to teacher size  -> not needed; both towers already emit 8x8x384
      their dense MSE over all positions     -> hgkd_feat_loss (dense, raw)
      their Pearson-over-FIFO-queue          -> hgkd_sim_loss + MemoryQueue

    The teacher reads the FULL image and the student the MASKED one (Fig. 3 is explicitly
    "sparse convolution for the masked image", i.e. the student's input; the frozen teacher
    supplies the target representation).

    Deliberate, documented departures:
      * We keep the supervised CE (cfg.hgkd_ce). H-GKD is self-supervised and has NO
        classification loss during distillation; labels appear only at downstream fine-tuning.
        Keeping CE makes this directly comparable to our `frozen` control, which also keeps it.
        Set hgkd_ce=False for the literal objective -- but then top-1 is meaningless without a
        downstream probe, and the run warns you.
      * Their L_sim is defined on "the outputs t^T(x_i), t^S(x_i)"; at their scale those are
        1024x196 per instance, and a 50,000-entry queue of those is not storable. The only
        implementable reading -- and the standard MoCo-style design their queue is borrowed
        from -- is a POOLED instance embedding, which is what we use. L_feat stays dense.
      * K and tau are exposed. tau=0.009 was tuned for ImageNet-1K with a 50,000 queue over
        1.28M images; our pool is 90k, so the queue covers a far larger fraction of the data.
        The run prints a sharpness diagnostic (mean max P^T and its entropy) at the first step
        so a degenerate near-one-hot distribution is visible immediately rather than after
        two hours."""
    set_seed(cfg.seed); device = "cuda" if torch.cuda.is_available() else "cpu"; preflight(device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    if not os.path.isfile(cfg.teacher_ckpt):
        print(f"[hgkd] teacher ckpt missing ({cfg.teacher_ckpt}) -> run its scratch first; SKIP.", flush=True)
        return
    if cfg.mask_ratio <= 0:
        raise ValueError("hgkd is a masked-image method; mask_ratio must be > 0")
    tr, va, te = build_loaders(cfg)
    student = make_encoder(cfg.arch_a, cfg).to(device)
    teacher = make_encoder(cfg.teacher_arch, cfg).to(device)
    tck = torch.load(cfg.teacher_ckpt, map_location=device)
    teacher.load_state_dict(tck["enc"]); teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    predictor = Predictor(cfg).to(device)                  # stands in for their UNet decoder
    queue = MemoryQueue(cfg.embed_dim, cfg.hgkd_queue).to(device)
    leakage_check(student, cfg.arch_a + "-student", cfg, device)

    params = list(student.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
    total = cfg.epochs * len(tr); warm = cfg.warmup_epochs * len(tr)
    start, gstep, best = 0, 0, {"val": 0.0, "test": 0.0}
    history = []; stem, ckpt_p, best_p, log_p = _paths(cfg)
    print(f"=== HGKD teacher={cfg.teacher_arch}(frozen) -> student={cfg.arch_a} | {stem} ===", flush=True)
    print(f"[hgkd] L = {'CE + r*lam*' if cfg.hgkd_ce else ''}(L_sim + L_feat) | K={cfg.hgkd_queue} "
          f"tau={cfg.hgkd_tau} mask={cfg.mask_ratio} lam={cfg.lam} "
          f"feat_norm={cfg.hgkd_feat_norm} mask_teacher={cfg.hgkd_mask_teacher}", flush=True)
    if not cfg.hgkd_ce:
        print("[hgkd] WARNING: hgkd_ce=False -> the classifier head is never trained; val/test "
              "top-1 are meaningless and best@val is not a usable metric.", flush=True)
    if cfg.resume and os.path.isfile(ckpt_p):
        ck = torch.load(ckpt_p, map_location=device)
        student.load_state_dict(ck["student"]); predictor.load_state_dict(ck["predictor"])
        saved_k = ck["queue"]["queue"].shape[0]
        if saved_k != queue.K:
            raise RuntimeError(
                f"checkpoint {ckpt_p} was written with hgkd_queue={saved_k} but this run asks for "
                f"{queue.K}. The queue is part of the objective, so resuming across a change would "
                f"silently mix two different losses. Use a different tag for the new K.")
        queue.load_state_dict(ck["queue"])
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, gstep, best, history = ck["epoch"] + 1, ck["gstep"], ck.get("best", best), ck.get("history", [])
        print(f"[resume] epoch={start} best={best} queue_filled={int(queue.filled)}", flush=True)

    diag_done = gstep > 0
    for epoch in range(start, cfg.epochs):
        t0 = time.time()
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            for g in opt.param_groups: g["lr"] = cosine_lr(gstep, total, warm, cfg.lr)
            # Mixup/CutMix stays ON, so the teacher embeds -- and en-queues -- a MIXED image.
            # H-GKD itself uses only crop/flip/jitter, but our `frozen` bridge control runs its
            # bridge on the mixed image too, and matching that control is what makes this an
            # objective swap rather than a recipe swap. State this in the paper.
            x, my = mix_batch(x, y, cfg)
            mask, _ = sample_mask(x.size(0), cfg.grid, cfg.mask_ratio, device)
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                _, logits = student(x)
                L_ce = mix_ce(logits, my, cfg.label_smoothing) if cfg.hgkd_ce \
                    else torch.zeros((), device=device)
                with torch.no_grad():
                    t_raw = (teacher.forward_context(x, mask) if cfg.hgkd_mask_teacher
                             else teacher(x)[0])                   # teacher: FULL image (Appendix)
                ctx = student.forward_context(x, mask)             # student: MASKED image
                s_raw = predictor(ctx, mask)                       # decoder fills the holes
                # "output norm" applied once to both towers, then consumed by BOTH losses --
                # exactly how the Appendix pseudo-code reuses T_features / S_features.
                t_grid = hgkd_norm_grid(t_raw, cfg.hgkd_feat_norm)
                s_grid = hgkd_norm_grid(s_raw, cfg.hgkd_feat_norm)
                L_feat = hgkd_feat_loss(t_grid, s_grid)
                # Sec 3.2.2 order: en-queue the TEACHER embedding FIRST so the queue used for
                # both distributions already contains this instance ("... to form Q_{k+1}
                # BEFORE the student embedding"). The student's embedding never en-queues.
                t_emb = F.normalize(t_grid.mean(1), dim=-1)
                s_emb = F.normalize(s_grid.mean(1), dim=-1)
                queue.enqueue(t_emb)
                keys = queue.keys()
                if keys.size(0) >= 2:
                    L_sim = hgkd_sim_loss(t_emb, s_emb, keys, cfg.hgkd_tau)
                else:
                    L_sim = torch.zeros((), device=device)
                r = aux_ramp(gstep / len(tr), cfg.aux_warmup_epochs)
                L = L_ce + r * cfg.lam * (L_sim + L_feat)          # their sum is UNWEIGHTED (1:1)
            # Sharpness diagnostic, once, and only when the queue has reached the size it will
            # actually train at -- either full, or a whole epoch in if the dataset is too small
            # to fill it. Measuring at an arbitrary partial fill would describe a regime the run
            # never trains in and would under-report the sharpness.
            if not diag_done and (int(queue.filled) >= queue.K or gstep >= len(tr)):
                with torch.no_grad():
                    pt = ((t_emb.float() @ keys.t().float()) / cfg.hgkd_tau).softmax(-1)
                    mx = float(pt.max(-1).values.mean())
                    ent = float(-(pt.clamp_min(1e-12).log() * pt).sum(-1).mean())
                    unif = math.log(keys.size(0))
                    ls, lf = abs(float(L_sim.detach())), float(L_feat.detach())
                print(f"[hgkd][diag] queue={keys.size(0)}/{queue.K} tau={cfg.hgkd_tau} -> "
                      f"mean max P^T={mx:.4f} entropy={ent:.3f} nats (uniform={unif:.2f})", flush=True)
                # Their sum is unweighted, so the two terms' MAGNITUDES decide the real mixing
                # ratio. L_sim is bounded in [-1,1]; L_feat is a raw MSE on unnormalised features
                # and has no such bound. If L_feat dominates by orders of magnitude, the
                # similarity channel is numerically irrelevant regardless of tau -- that is a
                # property of their objective at our feature scale, and must be reported, not
                # silently rebalanced.
                hi, lo = ("L_sim", "L_feat") if ls >= lf else ("L_feat", "L_sim")
                print(f"[hgkd][diag] |L_sim|={ls:.5f} vs L_feat={lf:.5f} -- {hi} is "
                      f"{max(ls, lf) / max(min(ls, lf), 1e-12):.1f}x {lo}. The paper sums these "
                      f"UNWEIGHTED, so these magnitudes ARE the real mixing ratio; report them.",
                      flush=True)
                if mx > 0.5:
                    print(f"[hgkd][diag] WARNING: P^T is near one-hot. Both distributions then "
                          f"collapse onto the same index, Pearson saturates near 1, and L_sim "
                          f"carries almost no gradient -- the similarity channel is effectively "
                          f"off. tau={cfg.hgkd_tau} was tuned for ImageNet-1K (1.28M images, "
                          f"K=50000); re-tune cfg.hgkd_tau for this scale and SAY SO in the "
                          f"paper, otherwise this is an unfair loss for their method.", flush=True)
                diag_done = True
            if not torch.isfinite(L):
                raise RuntimeError(f"non-finite loss @ step {gstep}")
            opt.zero_grad(set_to_none=True); scaler.scale(L).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip if cfg.grad_clip > 0 else 1e9)
            scaler.step(opt); scaler.update(); gstep += 1
            if gstep % cfg.log_every == 0:
                print(f"[{cfg.tag}] e{epoch:02d} s{gstep:05d} L={float(L.detach()):.3f} "
                      f"ce={float(L_ce.detach()):.2f} sim={float(L_sim.detach()):.4f} "
                      f"feat={float(L_feat.detach()):.4f} q={keys.size(0)}", flush=True)
        v, t = eval_one(student, va, device), eval_one(student, te, device)
        imp = v > best["val"]
        if imp: best.update(val=v, test=t)
        print(f"== e{epoch:02d} [{cfg.tag}] {time.time()-t0:.0f}s val={v:.2f} test={t:.2f} "
              f"best@val test={best['test']:.2f}{' ✓' if imp else ''}", flush=True)
        history.append({"epoch": epoch, "val": v, "test": t})
        with open(log_p + ".tmp", "w") as f:
            json.dump({"cfg": asdict(cfg), "best": best, "history": history}, f)
        os.replace(log_p + ".tmp", log_p)
        state = {"student": student.state_dict(), "enc": student.state_dict(),
                 "predictor": predictor.state_dict(), "queue": queue.state_dict(),
                 "opt": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                 "gstep": gstep, "best": best, "history": history, "cfg": asdict(cfg)}
        if epoch % cfg.ckpt_every == 0: atomic_save(state, ckpt_p)
        if imp: atomic_save(state, best_p)
    print(f"DONE [{cfg.tag}] student={cfg.arch_a} test@best-val={best['test']:.2f}", flush=True)


# ============================ FitNets (Romero et al., ICLR 2015) ============================
class HintRegressor(nn.Module):
    """FitNets regressor r(.), mapping the student's GUIDED map onto the teacher's HINT shape
    (Sec 2.2). The paper insists on a CONVOLUTIONAL regressor -- a fully-connected one would
    need N_h1*N_h2*O_h*N_g1*N_g2*O_g weights -- with the kernel chosen so a VALID convolution
    lands exactly on the hint size:  N_g,i - k_i + 1 = N_h,i.

    That formula presumes the student's map is at least as large as the teacher's, which holds
    in the paper (thin-deep student of a wide teacher, same family). For a CNN teacher and a
    ViT student it is inverted: the ResNet hint is 32x32 while the ViT guided map is 8x8, and
    no valid convolution can grow a map. We therefore use the minimal conv-family operator that
    can -- a transposed convolution with stride = the resolution ratio -- which is the same
    object (a learned convolution that adapts shape) run in the opposite direction, and is still
    "approximately the same spatial region of the input image" as the paper requires.

    This is a documented, architecture-forced deviation. Both branches are implemented, so the
    paper's exact valid-conv case is used whenever the shapes allow it."""

    def __init__(self, in_dim, in_res, out_dim, out_res, act="none"):
        super().__init__()
        self.in_res, self.out_res = in_res, out_res
        # Sec 2.2: "the outputs of u_h and r have to be comparable, i.e., u_h and r must be the
        # same non-linearity." A ResNet BasicBlock ends in ReLU, so a conv hint is non-negative
        # and the regressor must be too; a ViT block ends in a raw residual sum, so no activation.
        if act not in ("none", "relu"):
            raise ValueError(f"act must be 'none' or 'relu'; got {act}")
        self.act = act
        if out_res == in_res:                                  # widths differ only -> 1x1 conv
            self.r = nn.Conv2d(in_dim, out_dim, 1)
            self.kind = "conv1x1"
        elif out_res < in_res:                                 # the PAPER's case: valid conv shrinks
            k = in_res - out_res + 1                           # N_g - k + 1 = N_h
            self.r = nn.Conv2d(in_dim, out_dim, k)
            self.kind = f"conv{k}x{k}(valid)"
        else:                                                  # forced: guided coarser than hint
            if out_res % in_res != 0:
                raise ValueError(f"hint res {out_res} is not a multiple of guided res {in_res}")
            s = out_res // in_res
            self.r = nn.ConvTranspose2d(in_dim, out_dim, kernel_size=s, stride=s)
            self.kind = f"convT{s}x{s}(stride{s})"
        self.kind += f"+{act}"
        # Alg.1 line 3: "Initialize W_r to small random values." The Appendix pins the scale down
        # -- "All FitNet parameters were initialized randomly in U(-0.005, 0.005)" (A.1.2, A.2) --
        # so we use that for the regressor rather than PyTorch's Kaiming default. (The student
        # keeps its own standard init: U(-0.005,0.005) across a ViT would not train.)
        nn.init.uniform_(self.r.weight, -0.005, 0.005)
        if self.r.bias is not None:
            nn.init.uniform_(self.r.bias, -0.005, 0.005)

    def forward(self, x):
        x = self.r(x)
        return F.relu(x) if self.act == "relu" else x


def hint_loss(hint, reg_guided):
    """FitNets Eq.3:  L_HT = 1/2 * || u_h(x) - r(v_g(x)) ||^2, on RAW feature maps -- no
    normalisation of either side (contrast our bridge, which L2- or layer-normalises).
    The paper's ||.||^2 is a sum over elements; we take the mean instead, which is the same
    objective up to the constant 1/(C*H*W) and is what keeps the gradient scale usable at
    128x32x32 = 131072 elements per sample. The teacher side is detached (it is frozen)."""
    return 0.5 * (reg_guided - hint.detach()).pow(2).mean()


def fitnets_kd_loss(s_logits, t_logits, tau, tau_sq):
    """FitNets Eq.2, second term:  H(P_T^tau, P_S^tau) -- the CROSS-ENTROPY (not the KL) between
    the teacher's and the student's SOFTENED outputs, P^tau = softmax(a/tau). Written out because
    the two differ by the teacher's entropy: a constant w.r.t. the student, so the gradients match,
    but the logged value does not. We implement the paper's expression literally.

    Eq.2 carries NO tau^2 factor (that is Hinton's later gradient-rescaling convention), so
    tau_sq defaults to False. Distillation is SOFT here -- FitNets stage 2 is Hinton KD, which
    is why this is not the same baseline as our hard-label `hardkd` or `deit`."""
    p_t = F.softmax(t_logits.float() / tau, -1)
    logp_s = F.log_softmax(s_logits.float() / tau, -1)
    ce = -(p_t * logp_s).sum(-1).mean()
    return ce * (tau * tau) if tau_sq else ce


def fitnets_lambda_at(step, total, lam0, lam_end=1.0):
    """Sec 2.4 says only "a linear decay"; the Appendix pins down both endpoints.

    A.1.2 (CIFAR-10/100): "Parameter lambda in Eq. (2) was initialized to 4 and decayed linearly
    during 500 epochs reaching lambda = 1."
    A.2 (MNIST): "We initialized lambda to 4 and decayed it for the first 150 epochs until
    reaching 1."

    The floor is therefore **1, not 0**, and it matters qualitatively: decaying to 0 switches the
    teacher off entirely and ends stage 2 as plain label supervision, whereas the paper keeps the
    soft-teacher term permanently blended in at unit weight. Once the floor is reached the value
    is held (explicit in the MNIST wording, where the decay finishes long before training does)."""
    p = min(1.0, max(0.0, step / max(1, total)))
    return lam0 + (lam_end - lam0) * p


def train_fitnets(cfg):
    """FAITHFUL FitNets [Romero et al., ICLR 2015] -- the TWO-STAGE recipe, Algorithm 1.

      stage 1 (line 4): train the student's parameters UP TO THE GUIDED LAYER, plus the
                        regressor, to minimise L_HT (Eq.3) ALONE. No labels, no CE, no KD.
      stage 2 (line 6): keep those parameters as the initialisation, DISCARD the regressor,
                        and train the WHOLE student on L_KD (Eq.2) = CE(y, P_S)
                        + lambda * H(P_T^tau, P_S^tau), with lambda linearly annealed.

    This is a SEPARATE mode from the existing `abl_*_fitnets*` runs, which are single-stage
    hint-only (alpha=0) ablations of our own bridge and remain valid as reported. Those measure
    "feature matching alone"; this measures the literature method.

    Teacher: frozen, scratch-trained, in-domain (cfg.teacher_ckpt), as in the paper."""
    set_seed(cfg.seed); device = "cuda" if torch.cuda.is_available() else "cpu"; preflight(device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    if not os.path.isfile(cfg.teacher_ckpt):
        print(f"[fitnets] teacher ckpt missing ({cfg.teacher_ckpt}) -> run its scratch first; SKIP.", flush=True)
        return
    s1 = int(cfg.fitnets_stage1_epochs)
    if not 0 < s1 < cfg.epochs:
        raise ValueError(f"fitnets_stage1_epochs must be in (0, epochs); got {s1} of {cfg.epochs}")

    tr, va, te = build_loaders(cfg)
    student = make_encoder(cfg.arch_a, cfg).to(device)
    teacher = make_encoder(cfg.teacher_arch, cfg).to(device)
    tck = torch.load(cfg.teacher_ckpt, map_location=device)
    teacher.load_state_dict(tck["enc"]); teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    for m in (student, teacher):
        if not (hasattr(m, "forward_hint") and hasattr(m, "forward_guided")):
            raise ValueError(f"{type(m).__name__} has no hint/guided layer defined")

    # --- shape-probe both middle layers, then size the regressor to match ---
    with torch.no_grad():
        # deterministic, non-trivial, and RNG-free (a randn probe here would shift every
        # subsequent draw and desynchronise this run from the shared seeding contract)
        S = cfg.img_size
        probe = torch.linspace(-1, 1, 2 * 3 * S * S, device=device).reshape(2, 3, S, S)
        was = student.training; student.eval()
        h = teacher.forward_hint(probe); g = student.forward_guided(probe)
        student.train(was)
    # Sec 2.2 non-linearity match: a ResNet hint is the post-ReLU output of a BasicBlock, so it
    # is non-negative and the regressor must end in ReLU too. A ViT hint is a raw residual sum.
    hint_act = "relu" if isinstance(teacher, CNNEncoder) else "none"
    if hint_act == "relu" and h.min().item() < 0.0:
        raise RuntimeError(f"a ResNet BasicBlock hint must be post-ReLU, got min={h.min().item():.4f}")
    if hint_act == "none" and h.min().item() >= 0.0:      # not fatal: a probe can be all-positive
        print("[fitnets] NOTE: the non-CNN hint happens to be non-negative on the probe; the "
              "regressor is still linear (a ViT block output is a raw residual sum).", flush=True)
    reg = HintRegressor(g.size(1), g.size(-1), h.size(1), h.size(-1), act=hint_act).to(device)
    stem, ckpt_p, best_p, log_p = _paths(cfg)
    print(f"=== FITNETS teacher={cfg.teacher_arch}(frozen) -> student={cfg.arch_a} | {stem} ===", flush=True)
    print(f"[fitnets] hint {tuple(h.shape[1:])} <- guided {tuple(g.shape[1:])} "
          f"via {reg.kind} ({n_params(reg):.2f}M) | stage1={s1}ep stage2={cfg.epochs - s1}ep "
          f"tau={cfg.fitnets_tau} lambda {cfg.fitnets_lambda}->{cfg.fitnets_lambda_end} "
          f"tau_sq={cfg.fitnets_tau_sq}", flush=True)
    print(f"[fitnets] hint stats: {100.0 * (h == 0).float().mean().item():.1f}% exact zeros, "
          f"mean={h.mean().item():.4f} max={h.max().item():.4f} -- the regressor's ReLU is what "
          f"lets it reproduce that sparsity (Sec 2.2 non-linearity match)", flush=True)

    guided = student.guided_parameters()
    p1 = guided + list(reg.parameters())                       # stage 1: guided half + regressor
    p2 = list(student.parameters())                            # stage 2: the whole student
    n1, n2 = s1 * len(tr), (cfg.epochs - s1) * len(tr)         # each stage gets its OWN schedule
    # Each stage is an INDEPENDENT argmin (Alg.1 lines 4 and 6) with its own optimiser and its
    # own cosine schedule, so the recipe's warm-up FRACTION is what must be preserved, not its
    # absolute epoch count: cfg.warmup_epochs=10 of 70 is 14%, but 10 epochs of a 20-epoch
    # stage 1 would spend half that stage still ramping the learning rate and would handicap
    # the baseline for a reason found nowhere in the paper.
    wf = cfg.warmup_epochs / max(1, cfg.epochs)
    w1, w2 = int(round(wf * s1)) * len(tr), int(round(wf * (cfg.epochs - s1))) * len(tr)
    print(f"[fitnets] warm-up held at {100 * wf:.0f}% of each stage: "
          f"{w1 // max(1, len(tr))}ep (stage 1) / {w2 // max(1, len(tr))}ep (stage 2)", flush=True)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
    start, gstep, best = 0, 0, {"val": 0.0, "test": 0.0}
    history = []

    def build_opt(stage):
        ps = p1 if stage == 1 else p2
        return ps, torch.optim.AdamW(ps, lr=cfg.lr, weight_decay=cfg.weight_decay)

    params, opt = build_opt(1)
    if cfg.resume and os.path.isfile(ckpt_p):
        ck = torch.load(ckpt_p, map_location=device)
        student.load_state_dict(ck["student"])
        if ck.get("regressor") is not None:
            reg.load_state_dict(ck["regressor"])
        start, gstep = ck["epoch"] + 1, ck["gstep"]
        best, history = ck.get("best", best), ck.get("history", [])
        params, opt = build_opt(1 if start < s1 else 2)
        # optimiser state is only meaningful within a stage; across the boundary we start fresh
        if ck.get("stage") == (1 if start < s1 else 2):
            opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        else:
            print(f"[resume] stage boundary crossed -> fresh optimiser for stage "
                  f"{1 if start < s1 else 2}", flush=True)
        print(f"[resume] epoch={start} best={best}", flush=True)

    prev_stage = 1 if start < s1 else 2
    if prev_stage == 2:
        print("[fitnets] (resuming inside STAGE 2: whole student, CE + lambda*H(P_T^tau, P_S^tau); "
              "regressor already discarded)", flush=True)
    for epoch in range(start, cfg.epochs):
        stage = 1 if epoch < s1 else 2
        if stage != prev_stage:                                # Alg.1 line 5: carry W_Guided into
            params, opt = build_opt(2)                         # stage 2, drop the regressor
            print(f"[fitnets] --- STAGE 2: whole student, CE + lambda*H(P_T^tau, P_S^tau); "
                  f"regressor discarded ---", flush=True)
            prev_stage = stage
        t0 = time.time(); run_L = run_n = 0.0
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            # stage-local step count -> stage-local cosine schedule (two independent argmins)
            local = gstep if stage == 1 else gstep - n1
            for gp in opt.param_groups:
                gp["lr"] = cosine_lr(local, n1 if stage == 1 else n2,
                                     w1 if stage == 1 else w2, cfg.lr)
            if stage == 2:
                x, my = mix_batch(x, y, cfg)                   # labels are used only in stage 2
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                if stage == 1:
                    # Alg.1 line 4: argmin_{W_Guided} L_HT(W_Guided, W_r). Nothing else runs.
                    with torch.no_grad():
                        hint = teacher.forward_hint(x).float()
                    L = hint_loss(hint, reg(student.forward_guided(x)).float())
                else:
                    # Alg.1 line 6: argmin_{W_S} L_KD(W_S), Eq.2
                    _, s_logits = student(x)
                    L_ce = mix_ce(s_logits, my, cfg.label_smoothing)
                    with torch.no_grad():
                        t_logits = teacher(x)[1].float()
                    L_kd = fitnets_kd_loss(s_logits, t_logits, cfg.fitnets_tau, cfg.fitnets_tau_sq)
                    lam = fitnets_lambda_at(local, n2, cfg.fitnets_lambda, cfg.fitnets_lambda_end)
                    L = L_ce + lam * L_kd
            if not torch.isfinite(L):
                raise RuntimeError(f"non-finite loss @ step {gstep} (stage {stage})")
            opt.zero_grad(set_to_none=True); scaler.scale(L).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip if cfg.grad_clip > 0 else 1e9)
            scaler.step(opt); scaler.update(); gstep += 1
            run_L += float(L.detach()); run_n += 1
            if gstep % cfg.log_every == 0:
                extra = "" if stage == 1 else (f" ce={float(L_ce.detach()):.2f} "
                                               f"kd={float(L_kd.detach()):.2f} lam={lam:.2f}")
                print(f"[{cfg.tag}] s{stage} e{epoch:02d} step{gstep:05d} "
                      f"L={float(L.detach()):.4f}{extra}", flush=True)
        v, t = eval_one(student, va, device), eval_one(student, te, device)
        # Stage 1 never touches the classifier head, so its val/test are meaningless as a
        # selection signal -- logged for the curve, but `best` only tracks stage 2.
        imp = (stage == 2) and v > best["val"]
        if imp: best.update(val=v, test=t)
        print(f"== e{epoch:02d} [{cfg.tag}] s{stage} {time.time()-t0:.0f}s L={run_L/max(1,run_n):.4f} "
              f"val={v:.2f} test={t:.2f} best@val test={best['test']:.2f}{' ✓' if imp else ''}", flush=True)
        history.append({"epoch": epoch, "stage": stage, "val": v, "test": t,
                        "loss": run_L / max(1, run_n)})
        with open(log_p + ".tmp", "w") as f:
            json.dump({"cfg": asdict(cfg), "best": best, "history": history}, f)
        os.replace(log_p + ".tmp", log_p)
        state = {"student": student.state_dict(), "enc": student.state_dict(),
                 "regressor": reg.state_dict() if stage == 1 else None,
                 "opt": opt.state_dict(), "scaler": scaler.state_dict(), "stage": stage,
                 "epoch": epoch, "gstep": gstep, "best": best, "history": history,
                 "cfg": asdict(cfg)}
        if epoch % cfg.ckpt_every == 0: atomic_save(state, ckpt_p)
        if imp: atomic_save(state, best_p)
    print(f"DONE [{cfg.tag}] student={cfg.arch_a} test@best-val={best['test']:.2f}", flush=True)


def main(cfg):
    return {"solo": train_solo, "mutual": train_mutual, "frozen": train_frozen,
            "deit": train_deit, "hardkd": train_hardkd, "fitnets": train_fitnets,
            "hgkd": train_hgkd, "ofa": train_ofa, "crd": train_crd,
            "mcl": train_mcl}[cfg.mode](cfg)


# ============================ config matrix + driver ============================
import itertools

ALL_ARCHS = ["cnn", "vit", "swin"]                   # everything implemented (smoke tests all)
SEEDS = [0, 1, 2]


def solo_ckpt(arch, seed, out_dir="./runs"):
    return os.path.join(out_dir, f"jepa_kd_complete_solo_{arch}_s{seed}_best.pt")


def build_sweep(archs=("cnn", "vit"), seeds=SEEDS, epochs=100, ablations=True, frozen=True):
    """Generate the run matrix for the ENABLED architectures only.
    archs=("cnn","vit") -> CNN+ViT report (no Swin). Add "swin" to scale up later.
    Pairs = all 2-combinations of the enabled archs; ablations run on the FIRST pair (headline)."""
    archs = list(archs)
    pairs = list(itertools.combinations(archs, 2))
    head = pairs[0] if pairs else None
    E = dict(epochs=epochs)
    S = []
    # ---- STAGE 0: scratch (solo). Each _best.pt IS the frozen teacher for that arch. Run FIRST. ----
    for a in archs:
        for s in seeds:
            S.append(Cfg(mode="solo", arch_a=a, tag=f"solo_{a}", seed=s, alpha=0.0, lam=0.0, **E))
    # ---- STAGE 1: mutual main matrix (dml / full / full_contrastive) per pair ----
    for (a, b) in pairs:
        for s in seeds:
            base = dict(arch_a=a, arch_b=b, seed=s, **E)
            S.append(Cfg(mode="mutual", tag=f"{a}_{b}_dml", alpha=0.5, lam=0.0, **base))
            S.append(Cfg(mode="mutual", tag=f"{a}_{b}_full", alpha=0.5, lam=0.5, bridge="mse", **base))
            S.append(Cfg(mode="mutual", tag=f"{a}_{b}_full_contrastive", alpha=0.5, lam=0.5,
                         bridge="infonce", **base))
    # ---- STAGE 2: frozen KD, both directions per pair (teacher = the partner's scratch ckpt) ----
    if frozen:
        for (a, b) in pairs:
            for s in seeds:
                S.append(Cfg(mode="frozen", arch_a=b, teacher_arch=a, teacher_ckpt=solo_ckpt(a, s),
                             tag=f"frozen_{a}2{b}", seed=s, alpha=0.0, lam=1.0, bridge="infonce", **E))
                S.append(Cfg(mode="frozen", arch_a=a, teacher_arch=b, teacher_ckpt=solo_ckpt(b, s),
                             tag=f"frozen_{b}2{a}", seed=s, alpha=0.0, lam=1.0, bridge="infonce", **E))
    # ---- STAGE 2b: LOGIT distillation baselines from a frozen in-domain teacher (one-way a->b).
    #      `deit`   = FAITHFUL DeiT (dist-token, 1/2 CE + 1/2 CE, no ramp, fused eval) -- literature ref.
    #      `hardkd` = single-head hard-KD under the SAME recipe as STAGE-2 `frozen` (ramp+alpha) -> the
    #                 clean logit counterpart of `frozen`; `hardkd` vs `frozen` isolates logit-vs-latent.
    #      deit requires a ViT student (needs a distillation token), so it's gated on arch_b=="vit". ----
    if frozen:
        for (a, b) in pairs:
            for s in seeds:
                if b == "vit":
                    S.append(Cfg(mode="deit", arch_a=b, teacher_arch=a, teacher_ckpt=solo_ckpt(a, s),
                                 tag=f"deit_{a}2{b}", seed=s, distill_hard=True, **E))
                S.append(Cfg(mode="hardkd", arch_a=b, teacher_arch=a, teacher_ckpt=solo_ckpt(a, s),
                             tag=f"hardkd_{a}2{b}", seed=s, alpha=0.5, lam=0.0, distill_hard=True, **E))
    # ---- STAGE 3: ablations on the HEADLINE pair, CONTRASTIVE. Three 1-D sweeps through the anchor
    #      (alpha=.5, lam=.5, mask=.5). Endpoints recover the special configs:
    #        mask=0 -> pure alignment ; alpha=0 -> bridge-only ; (lam=0 == dml, reused from STAGE 1). ----
    if ablations and head:
        a, b = head
        for s in seeds:
            base = dict(mode="mutual", arch_a=a, arch_b=b, bridge="infonce", seed=s, **E)
            for mr in (0.0, 0.75):                    # mask sweep (0.5 = anchor, already run)
                S.append(Cfg(tag=f"abl_{a}_{b}_mask{mr}", alpha=0.5, lam=0.5, mask_ratio=mr, **base))
            for lm in (1.0,):                         # lam sweep (0.5 anchor; 0.0 == dml already run)
                S.append(Cfg(tag=f"abl_{a}_{b}_lam{lm}", alpha=0.5, lam=lm, **base))
            for al in (0.0, 1.0):                     # alpha sweep (0.0 = bridge-only; 0.5 anchor)
                S.append(Cfg(tag=f"abl_{a}_{b}_alpha{al}", alpha=al, lam=0.5, **base))
            # ---- 2x2 disentangling: {pooled, per-token} x {contrastive, regression}, all L2-norm,
            #      no variance term. The two off-diagonal cells complete the square; the diagonal is
            #      infonce (pooled+NCE, already run) and mse (per-token+regression, already run). This
            #      isolates the contrastive term from the pooling granularity it was confounded with. ----
            S.append(Cfg(tag=f"abl_{a}_{b}_mse_pool", alpha=0.5, lam=0.5,
                         **{**base, "bridge": "mse_pool"}))
            S.append(Cfg(tag=f"abl_{a}_{b}_infonce_token", alpha=0.5, lam=0.5,
                         **{**base, "bridge": "infonce_token"}))
            # ---- STAGE 3b: FEATURE-KD BASELINES. The literature's representation-sharing methods are
            #      our bridge WITHOUT the masked-predictive ingredient: pure feature distillation
            #      (alpha=0 -> NO logit-KD), POOLED (global feature), UNMASKED (mask=0). CRD/MCL = the
            #      contrastive form [Tian ICLR'20 / Yang AAAI'22]; FitNets = L2 feature regression
            #      [Romero '15]. These are the exact cells table.md flagged as inferred-not-measured;
            #      running them turns "CRD/MCL underperforms our bridge" from inference into measurement.
            #      Clean reads: crd_mcl vs alpha0.0 (52.93, the MASKED pure contrastive bridge) isolates
            #      masking at alpha=0; crd_mcl vs fitnets isolates contrastive-vs-regression, unmasked. ----
            S.append(Cfg(tag=f"abl_{a}_{b}_crd_mcl", alpha=0.0, lam=0.5, mask_ratio=0.0,
                         **{**base, "bridge": "infonce"}))
            S.append(Cfg(tag=f"abl_{a}_{b}_fitnets", alpha=0.0, lam=0.5, mask_ratio=0.0,
                         **{**base, "bridge": "mse_pool"}))
            #      fitnets_token = the FAITHFUL FitNets analog: literal FitNets regresses the FULL
            #      feature map per-position (hint->regressor), not a pooled vector. Per-token mse,
            #      unmasked, alpha=0. Doubles as the masking isolator vs cnn_vit_full (masked mse,
            #      55.04): only mask_ratio+alpha differ. fitnets (pooled) stays as crd_mcl's
            #      scoring-axis partner (pooling held fixed, negatives on/off). ----
            S.append(Cfg(tag=f"abl_{a}_{b}_fitnets_token", alpha=0.0, lam=0.5, mask_ratio=0.0,
                         **{**base, "bridge": "mse"}))
            # ---- STAGE 4: SPATIAL RELATIONAL bridge (the third channel: class -> image -> spatial).
            #      The pooled InfoNCE bridge averages the 8x8 grid into one vector and discards the
            #      spatial structure that is the CNN's advantage and the ViT's deficiency. struct_weight
            #      adds a basis-robust token-affinity (Gram) alignment that keeps that structure. Three
            #      configs: isolate it on DML, add it to the anchor bridge, stack it on the best. ----
            S.append(Cfg(tag=f"struct_{a}_{b}_dml", alpha=0.5, lam=0.0, struct_weight=0.5, **base))
            S.append(Cfg(tag=f"struct_{a}_{b}_full", alpha=0.5, lam=0.5, struct_weight=0.5, **base))
            S.append(Cfg(tag=f"struct_{a}_{b}_best", alpha=1.0, lam=0.5, struct_weight=0.5, **base))
            # ---- STAGE 5: MATURITY-ANNEALED bridge (scaffold -> release). The bridge target starts as
            #      the partner's FROZEN, mature grid (frozen-KD regime -- best EARLY per our logs) and
            #      is annealed to the LIVE co-adapting peer (mutual regime -- best LATE): z*(t) =
            #      beta(t)*frozen + (1-beta)*live, beta 1->0 (cosine) over scaffold_epochs. frozen-KD
            #      and mutual-KD are its two ENDPOINTS; the schedule should beat both. Reuses the two
            #      solo (scratch) checkpoints as the mature teachers -- one per peer's OWN arch. ----
            sc = dict(scaffold_epochs=max(1.0, round(0.4 * epochs)),
                      scaffold_ckpt_a=solo_ckpt(a, s), scaffold_ckpt_b=solo_ckpt(b, s))
            # scaffold runs on the CANONICAL per-token bridge (beta=0 endpoint anchor =
            # infonce_token 58.49, measured). Pooled refs (frozen 54.88 / alpha1.0 59.66) are
            # cross-granularity reads (pooling axis <= 0.3 per the 2x2).
            S.append(Cfg(tag=f"scaffold_{a}_{b}_full", alpha=0.5, lam=0.5, **sc,
                         **{**base, "bridge": "infonce_token"}))
            S.append(Cfg(tag=f"scaffold_{a}_{b}_best", alpha=1.0, lam=0.5, **sc,
                         **{**base, "bridge": "infonce_token"}))
    return S


# ============================ smoke test (CPU, no data/timm/GPU) ============================
def smoke():
    print("=== SMOKE: encoders forward / forward_context / leakage / shape-align (CPU, random data) ===")
    cfg = Cfg(epochs=1, batch_size=4, num_workers=0, grad_ckpt=False, amp=False)
    dev = "cpu"; x = torch.randn(4, 3, cfg.img_size, cfg.img_size)
    mask, _ = sample_mask(4, cfg.grid, cfg.mask_ratio, dev)
    toks = {}
    for a in ALL_ARCHS:
        e = make_encoder(a, cfg).eval()
        t, lg = e(x); ctx = e.forward_context(x, mask)
        print(f"  {a:5s} tok={tuple(t.shape)} logits={tuple(lg.shape)} ctx={tuple(ctx.shape)} "
              f"params={n_params(e):.1f}M")
        assert t.shape == (4, 64, cfg.embed_dim) == ctx.shape and lg.shape == (4, cfg.num_classes)
        leakage_check(e, a, cfg, dev)
        toks[a] = t
    assert toks["cnn"].shape == toks["vit"].shape == toks["swin"].shape
    print("  all three align on 8x8x384 ✅")
    # one mutual step (cnn+vit, contrastive) on random data
    print("=== SMOKE: one mutual training step (cnn+vit, infonce) ===")
    ea, eb = make_encoder("cnn", cfg), make_encoder("vit", cfg)
    pab, pba = Predictor(cfg), Predictor(cfg)
    y = torch.randint(0, cfg.num_classes, (4,))
    ta, la = ea(x); tb, lb = eb(x)
    ca, cb = ea.forward_context(x, mask), eb.forward_context(x, mask)
    pa, pb = pba(cb, mask), pab(ca, mask)
    L = (F.cross_entropy(la, y) + F.cross_entropy(lb, y) + dml_kl(la, lb, 1.0)
         + infonce_loss(pb, tb, mask) + infonce_loss(pa, ta, mask))
    L.backward()
    print(f"  loss={L.item():.3f} backward OK ✅")
    # maturity-annealed bridge: blend endpoints + schedule + one scaffolded step
    print("=== SMOKE: scaffold (maturity-annealed) bridge target ===")
    tf = torch.randn(4, 64, cfg.embed_dim)                    # a stand-in 'frozen mature' grid
    with torch.no_grad():
        assert torch.allclose(scaffold_target(tf, ta, 1.0), F.normalize(tf, dim=-1), atol=1e-6)   # beta=1 -> pure prior
        assert torch.allclose(scaffold_target(tf, ta, 0.0), F.normalize(ta, dim=-1), atol=1e-6)   # beta=0 -> pure live
    assert scaffold_beta(0.0, 40) == 1.0 and scaffold_beta(40, 40) == 0.0 and scaffold_beta(100, 40) == 0.0
    ta2, _ = ea(x); tb2, _ = eb(x)
    ca2, cb2 = ea.forward_context(x, mask), eb.forward_context(x, mask)
    pa2, pb2 = pba(cb2, mask), pab(ca2, mask)
    Ls = (infonce_loss(pb2, scaffold_target(tf, tb2, 0.5), mask)
          + infonce_loss(pa2, scaffold_target(tf, ta2, 0.5), mask))
    Ls.backward()
    print(f"  blend endpoints OK; beta sched OK; scaffold loss={Ls.item():.3f} backward OK ✅")
    # FitNets two-stage baseline: hint/guided shapes, regressor, both stage losses
    print("=== SMOKE: FitNets (Romero 2015) two-stage ===")
    tch, stu = make_encoder("cnn", cfg), make_encoder("vit", cfg)
    hint, guid = tch.forward_hint(x), stu.forward_guided(x)
    print(f"  hint(cnn.layer2)={tuple(hint.shape)}  guided(vit.block6)={tuple(guid.shape)}")
    assert hint.shape[-1] == cfg.img_size // 2 and guid.shape[-1] == cfg.grid
    assert hint.min().item() >= 0.0, "a ResNet BasicBlock hint must be post-ReLU (non-negative)"
    rg = HintRegressor(guid.size(1), guid.size(-1), hint.size(1), hint.size(-1), act="relu")
    out = rg(guid)
    assert out.shape == hint.shape, (out.shape, hint.shape)
    assert out.min().item() >= 0.0, "Sec 2.2: regressor must match the hint's non-linearity"
    print(f"  regressor {rg.kind} ({n_params(rg):.2f}M): guided -> {tuple(out.shape)} == hint ✅")
    # stage 1: gradients reach the guided half + regressor, and NOTHING after it
    L1 = hint_loss(hint, rg(stu.forward_guided(x)))
    L1.backward()
    gp = {id(p) for p in stu.guided_parameters()}
    after = [n for n, p in stu.named_parameters() if id(p) not in gp and p.grad is not None]
    assert not after, f"stage-1 grad leaked past the guided layer: {after}"
    assert all(p.grad is not None for p in rg.parameters())
    assert stu.blocks[len(stu.blocks) // 2].n1.weight.grad is None and stu.head.weight.grad is None
    print(f"  stage1 L_HT={L1.item():.4f}; grads confined to guided half + regressor ✅")
    # stage 2: Eq.2 = CE + lambda * H(P_T^tau, P_S^tau), lambda annealed linearly to 0
    y2 = torch.randint(0, cfg.num_classes, (4,))
    s_lg, t_lg = stu(x)[1], tch(x)[1].detach()
    L2 = F.cross_entropy(s_lg, y2) + fitnets_lambda_at(0, 100, 4.0, 1.0) * \
        fitnets_kd_loss(s_lg, t_lg, 3.0, False)
    L2.backward()
    assert stu.head.weight.grad is not None, "stage 2 must train the whole student"
    # H(P,P) == entropy of P  ->  the CE form is exact, and tau^2 rescaling is off by default
    self_ce = fitnets_kd_loss(t_lg, t_lg, 3.0, False)
    ent = -(F.softmax(t_lg / 3.0, -1) * F.log_softmax(t_lg / 3.0, -1)).sum(-1).mean()
    assert torch.allclose(self_ce, ent, atol=1e-5)
    # Appendix A.1.2/A.2: lambda 4 -> 1 LINEARLY, and it FLOORS AT 1 -- never 0. The teacher's
    # soft labels stay on at unit weight at convergence; decaying to 0 would end stage 2 as plain
    # label supervision and is a different method.
    assert abs(fitnets_lambda_at(0, 100, 4.0, 1.0) - 4.0) < 1e-9
    assert abs(fitnets_lambda_at(50, 100, 4.0, 1.0) - 2.5) < 1e-9
    assert abs(fitnets_lambda_at(100, 100, 4.0, 1.0) - 1.0) < 1e-9
    assert abs(fitnets_lambda_at(500, 100, 4.0, 1.0) - 1.0) < 1e-9, "must HOLD at the floor"
    assert Cfg().fitnets_tau == 3.0, "Appendix A.1.2/A.2/A.4 all state tau = 3"
    assert Cfg().fitnets_lambda == 4.0 and Cfg().fitnets_lambda_end == 1.0
    assert float(rg.r.weight.abs().max()) <= 0.005 + 1e-9, "Alg.1 line 3 init: U(-0.005, 0.005)"
    print(f"  stage2 L_KD={L2.item():.3f}; H(P,P)==entropy ✅; tau=3 ✅; "
          f"lambda 4.0->2.5->1.0 and holds ✅; W_r ~ U(-0.005,0.005) ✅")
    # H-GKD objective port: FIFO queue, Pearson-over-queue, dense raw MSE
    print("=== SMOKE: H-GKD (Yang 2023) objective port ===")
    q = MemoryQueue(4, 5)
    assert q.keys().shape == (0, 4)
    q.enqueue(torch.ones(3, 4))
    assert int(q.filled) == 3 and int(q.ptr) == 3 and q.keys().shape == (3, 4)
    q.enqueue(torch.full((4, 4), 2.0))                       # wraps: writes 3,4 then 0,1
    assert int(q.filled) == 5 and int(q.ptr) == 2, (int(q.filled), int(q.ptr))
    for i in (3, 4, 0, 1):                                   # the four freshly written slots
        assert torch.equal(q.queue[i], torch.full((4,), 2.0)), i
    assert torch.equal(q.queue[2], torch.ones(4)), "slot 2 must still hold the OLDEST entry"
    q2 = MemoryQueue(4, 3); q2.enqueue(torch.arange(20.).reshape(5, 4))   # batch > K keeps the tail
    assert int(q2.filled) == 3 and torch.equal(q2.queue[-1], torch.arange(16., 20.))
    q3 = MemoryQueue(4, 5); q3.enqueue(torch.randn(2, 4))
    q4 = MemoryQueue(4, 5); q4.load_state_dict(q3.state_dict())
    assert torch.equal(q3.keys(), q4.keys()) and int(q4.ptr) == int(q3.ptr)
    print("  queue: fill / FIFO wrap / batch>K / state_dict round-trip ✅")
    # Pearson: identical -> +1, negated -> -1  =>  L_sim in [-1, 1], minimised at agreement
    u = torch.randn(3, 7)
    assert torch.allclose(pearson_rows(u, u), torch.ones(3), atol=1e-5)
    assert torch.allclose(pearson_rows(u, -u), -torch.ones(3), atol=1e-5)
    keys = F.normalize(torch.randn(6, cfg.embed_dim), dim=-1)
    te = F.normalize(torch.randn(4, cfg.embed_dim), dim=-1)
    assert abs(float(hgkd_sim_loss(te, te.clone(), keys, 0.07)) + 1.0) < 1e-4, \
        "L_sim must be exactly -1 when the student reproduces the teacher's distribution"
    # tau=0.009 at this scale really is degenerate -- this is the diagnostic's whole point
    pt = ((te @ keys.t()) / 0.009).softmax(-1)
    print(f"  Pearson +1/-1 ✅; L_sim(t,t)=-1 ✅; mean max P^T @tau=0.009 = "
          f"{pt.max(-1).values.mean():.3f} (near 1.0 => degenerate, as flagged)")
    # L_feat: DENSE (every position counts) and computed on NORMALISED features (Appendix)
    tg, sg = torch.randn(2, 64, cfg.embed_dim), torch.randn(2, 64, cfg.embed_dim)
    assert float(hgkd_feat_loss(tg, tg)) == 0.0
    m = torch.zeros(2, 64, dtype=torch.bool); m[:, :32] = True
    sg2 = tg.clone(); sg2[~m] += 5.0                          # errors ONLY at visible positions
    assert float(hgkd_feat_loss(tg, sg2)) > 0, "L_feat must be dense, not masked-only"
    assert torch.allclose(hgkd_norm_grid(tg, "l2_token").norm(dim=-1),
                          torch.ones(2, 64), atol=1e-5)
    assert torch.equal(hgkd_norm_grid(tg, "none"), tg)
    try:
        hgkd_norm_grid(tg, "bogus"); raise SystemExit("hgkd_norm_grid accepted a bad mode")
    except ValueError:
        pass
    assert Cfg().hgkd_feat_norm == "l2_token" and Cfg().hgkd_mask_teacher is False
    # normalisation is what keeps L_feat commensurable with the bounded L_sim in their
    # UNWEIGHTED sum -- on raw features the ratio explodes and the similarity term vanishes
    tn, sn = hgkd_norm_grid(tg, "l2_token"), hgkd_norm_grid(sg, "l2_token")
    print(f"  L_feat dense ✅; normalised {float(hgkd_feat_loss(tn, sn)):.5f} vs raw "
          f"{float(hgkd_feat_loss(tg, sg)):.3f} -- the Appendix says NORMALISED ✅")
    # one full step through the real towers
    tch2, stu2 = make_encoder("cnn", cfg), make_encoder("vit", cfg)
    pred2 = Predictor(cfg); qq = MemoryQueue(cfg.embed_dim, 64)
    with torch.no_grad():
        tgrid = hgkd_norm_grid(tch2(x)[0], "l2_token")
    sgrid = hgkd_norm_grid(pred2(stu2.forward_context(x, mask), mask), "l2_token")
    te2 = F.normalize(tgrid.mean(1), dim=-1); se2 = F.normalize(sgrid.mean(1), dim=-1)
    qq.enqueue(te2)
    Lh = hgkd_sim_loss(te2, se2, qq.keys(), 0.07) + hgkd_feat_loss(tgrid, sgrid)
    Lh.backward()
    assert stu2.blocks[0].n1.weight.grad is not None and pred2.mask_token.grad is not None
    assert all(p.grad is None for p in tch2.parameters()), "the teacher must stay frozen"
    print(f"  full step L_sim+L_feat={Lh.item():.3f}; grads reach student+predictor, "
          f"teacher untouched ✅")
    # OFA-KD: loss identity vs the official code, branch construction, gradient routing
    print("=== SMOKE: OFA-KD (Hao 2023, official port) ===")
    C = cfg.num_classes
    sl, tl = torch.randn(6, C), torch.randn(6, C)
    tgt = F.one_hot(torch.randint(0, C, (6,)), C).float()
    # bit-for-bit against the official ofa_loss(), transcribed literally
    def _official(ls, lt, mask, eps, T=1.0):
        ps, pt = F.softmax(ls / T, 1), F.softmax(lt / T, 1)
        prod = (pt + mask) ** eps
        return torch.sum(-(prod - mask) * torch.log(ps), -1).mean()
    for gm in (1.0, 1.1, 1.5, 2.0):
        assert torch.allclose(ofa_loss(sl, tl, tgt, gm), _official(sl, tl, tgt, gm), atol=1e-5), gm
    # gamma=1 must collapse to PURE teacher cross-entropy -- no ground-truth term. This is the
    # property that proves the official loss is NOT paper Eq.6 (which would leave -log p^s_chat).
    pure = torch.sum(-F.softmax(tl, 1) * F.log_softmax(sl, 1), -1).mean()
    assert torch.allclose(ofa_loss(sl, tl, tgt, 1.0), pure, atol=1e-5), \
        "at gamma=1 the official OFA loss is plain soft-KD; the label term is added separately"
    # gamma>1 up-weights the target class only when the teacher is confident there
    conf = torch.zeros(1, C); conf[0, 0] = 20.0                      # teacher ~certain of class 0
    unsure = torch.zeros(1, C)                                       # teacher uniform
    m0 = F.one_hot(torch.zeros(1, dtype=torch.long), C).float()
    st = torch.randn(1, C)
    d_conf = float(ofa_loss(st, conf, m0, 2.0) - ofa_loss(st, conf, m0, 1.0))
    d_uns = float(ofa_loss(st, unsure, m0, 2.0) - ofa_loss(st, unsure, m0, 1.0))
    assert d_conf > d_uns, "a confident teacher must gain more target weight than an unsure one"
    assert torch.allclose(ofa_target_mask((torch.tensor([3]), torch.tensor([7]), 0.9), C, "cpu"),
                          F.one_hot(torch.tensor([3]), C).float())   # lam>=0.5 -> y_a
    assert torch.allclose(ofa_target_mask((torch.tensor([3]), torch.tensor([7]), 0.1), C, "cpu"),
                          F.one_hot(torch.tensor([7]), C).float())   # lam<0.5  -> y_b
    print(f"  ofa_loss == official implementation for gamma in (1, 1.1, 1.5, 2) ✅; "
          f"gamma=1 -> pure soft-KD ✅; confidence gating ✅; mixup target=argmax ✅")
    # branch wiring: official stage->block table, block counts, cls-token readout, no norm
    assert OFA_VIT_STAGE_IDX == {1: 1, 2: 3, 3: 9, 4: 11}, "official stage_info table for ViT-S"
    stu3 = make_encoder("vit", cfg)
    lg, fts = stu3.forward_ofa(x, [1, 3, 9, 11])
    assert lg.shape == (4, C) and set(fts) == {1, 3, 9, 11}
    # forward_ofa MUST return exactly the logits forward() would, or the OFA loss on the "final
    # head" would be training a different function than eval_one measures.
    with torch.no_grad():
        stu3.eval()
        assert torch.allclose(stu3.forward_ofa(x, [])[0], stu3(x)[1], atol=1e-6), \
            "forward_ofa logits diverge from forward() logits"
        stu3.train()
    assert all(v.shape == (4, cfg.grid ** 2 + 1, cfg.embed_dim) for v in fts.values())
    brs = {s: OFAExitBranch(cfg.embed_dim, max(4 - s, 1), C) for s in (1, 2, 3, 4)}
    assert [len(brs[s].blocks) for s in (1, 2, 3, 4)] == [3, 2, 1, 1], "max(4-stage,1)"
    bl = brs[1](fts[1]); assert bl.shape == (4, C)
    (bl.sum() + lg.sum()).backward()
    assert stu3.blocks[0].n1.weight.grad is not None and brs[1].fc.weight.grad is not None
    assert stu3.blocks[11].n1.weight.grad is not None, "the main head path must also train"
    print(f"  stages {OFA_VIT_STAGE_IDX} ✅; branch depths [3,2,1,1] ✅; "
          f"cls readout {tuple(bl.shape)} ✅; grads reach student + branches ✅")
    # CRD: NCE loss identity, memory mechanics, penultimate features
    print("=== SMOKE: CRD (Tian 2020, official port) ===")
    # penultimate features must be the pre-classifier vector AND give identical logits
    ec, ev = make_encoder("cnn", cfg).eval(), make_encoder("vit", cfg).eval()
    with torch.no_grad():
        fc_, lc_ = ec.forward_feat(x); fv_, lv_ = ev.forward_feat(x)
        assert fc_.shape == (4, 512) and fv_.shape == (4, cfg.embed_dim), (fc_.shape, fv_.shape)
        assert torch.allclose(lc_, ec(x)[1], atol=1e-6) and torch.allclose(lv_, ev(x)[1], atol=1e-6), \
            "forward_feat logits must equal forward() logits"
    ec.train(); ev.train()
    print(f"  feat dims: cnn(penultimate)={fc_.size(1)} vit(cls)={fv_.size(1)}; "
          f"logits identical to forward() ✅")
    # crd_contrast_loss == the official ContrastLoss, transcribed literally
    ND = 500
    xx = torch.rand(6, 33, 1) * 0.01 + 1e-4
    def _official_contrast(x_, n_data, eps=1e-7):
        bsz = x_.shape[0]; m = x_.size(1) - 1
        Pn = 1 / float(n_data)
        P_pos = x_.select(1, 0)
        log_D1 = torch.div(P_pos, P_pos.add(m * Pn + eps)).log_()
        P_neg = x_.narrow(1, 1, m)
        log_D0 = torch.div(P_neg.clone().fill_(m * Pn), P_neg.add(m * Pn + eps)).log_()
        return -(log_D1.sum(0) + log_D0.view(-1, 1).sum(0)) / bsz
    assert torch.allclose(crd_contrast_loss(xx, ND), _official_contrast(xx.clone(), ND), atol=1e-6)
    # it is an NCE binary bound, NOT softmax InfoNCE: a perfect positive with dead negatives -> 0
    perfect = torch.zeros(2, 33, 1); perfect[:, 0] = 1e6
    assert float(crd_contrast_loss(perfect, ND)) < 1e-3
    print(f"  crd_contrast_loss == official ContrastLoss ✅; NCE bound (not InfoNCE) ✅")
    # memory: unit-norm init by construction, Z frozen after the first call, EMA update
    mem = ContrastMemory(64, ND, 8, 0.1, 0.5)
    assert abs(float(mem.memory_v1.pow(2).sum(1).mean()) - 1.0) < 0.1, \
        "stdv=1/sqrt(D/3) makes rows unit-norm in expectation"
    v1 = F.normalize(torch.randn(3, 64), dim=1); v2 = F.normalize(torch.randn(3, 64), dim=1)
    yy = torch.tensor([0, 1, 2]); ii = torch.stack([torch.arange(9) % ND for _ in range(3)])
    ii[:, 0] = yy
    o1, o2 = mem(v1, v2, yy, ii)
    Z1, Z2 = float(mem.params[2]), float(mem.params[3])
    assert Z1 > 0 and Z2 > 0 and o1.shape == (3, 9, 1)
    mem(v1, v2, yy, ii)
    assert float(mem.params[2]) == Z1 and float(mem.params[3]) == Z2, "Z must be frozen after step 1"
    assert torch.allclose(mem.memory_v1[yy].pow(2).sum(1), torch.ones(3), atol=1e-5), \
        "memory rows must stay on the unit sphere after the EMA update"
    m2 = ContrastMemory(64, ND, 8, 0.1, 0.5); m2.load_state_dict(mem.state_dict())
    assert float(m2.params[2]) == Z1, "Z must survive checkpointing"
    print(f"  memory: unit-norm init ✅; Z frozen after step 1 (Z1={Z1:.1f}) ✅; "
          f"EMA keeps unit norm ✅; state_dict round-trip ✅")
    # negatives come from OTHER classes only (Table 6's y_i != y_j policy)
    tgt = np.array([0, 0, 1, 1, 2, 2] * 4)
    ds = CRDSampleDataset([(torch.zeros(1), int(t)) for t in tgt], tgt, 5, 0)
    _, tt, ix, si = ds[0]
    assert si[0] == 0 and len(si) == 6
    assert all(tgt[j] != tt for j in si[1:].tolist()), "every negative must be a different class"
    assert len(set(si[1:].tolist())) == 5, "without replacement when K <= |cls_negative|"
    # negatives must be RE-DRAWN each epoch. A worker-local generator seeded from a fixed value
    # would silently hand out identical negatives forever; this is the check for that.
    set_seed(0); ds_a = CRDSampleDataset([(torch.zeros(1), int(t)) for t in tgt], tgt, 5, 0)
    ep1 = ds_a[0][3].tolist()
    ds_b = CRDSampleDataset([(torch.zeros(1), int(t)) for t in tgt], tgt, 5, 0)  # fresh worker copy
    ep2 = ds_b[0][3].tolist()
    assert ep1 != ep2, "negatives are frozen across epochs -- the sampler RNG is mis-seeded"
    set_seed(0); ds_c = CRDSampleDataset([(torch.zeros(1), int(t)) for t in tgt], tgt, 5, 0)
    assert ds_c[0][3].tolist() == ep1, "sampling must stay reproducible from cfg.seed"
    print(f"  sampler: positive=self ✅; all {len(si)-1} negatives are different-class ✅; "
          f"no replacement ✅; re-drawn per epoch ✅; reproducible from seed ✅")
    # full symmetric loss, gradient routing
    cfg_c = Cfg(num_classes=cfg.num_classes, crd_feat_dim=64, crd_k=8, crd_t=0.1, crd_m=0.5)
    crdl = CRDLoss(cfg.embed_dim, 512, cfg_c, ND)      # student=ViT 384, teacher=CNN 512
    fs = torch.randn(3, cfg.embed_dim, requires_grad=True); ft = torch.randn(3, 512)
    Lc = crdl(fs, ft, yy, ii)
    Lc.backward()
    assert Lc.dim() == 0 and fs.grad is not None
    assert crdl.embed_s.linear.weight.grad is not None and crdl.embed_t.linear.weight.grad is not None
    print(f"  CRDLoss symmetric (s+t) = {float(Lc):.3f}; grads reach features + BOTH embeds ✅")
    # MCL: SupCon-across-networks identity, sampler, projection head
    print("=== SMOKE: MCL (Yang 2022, official port) ===")
    B, D, TAU, KDT = 8, 16, 0.1, 3.0
    lb2 = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])                  # MPerClassSampler(m=2) layout
    z = [F.normalize(torch.randn(B, D), dim=1) for _ in range(2)]
    def _official_supmcl(embeddings, labels, tau, kd_T):
        """literal transcription of SupMCL.forward (losses/cifar_sup_mcl_loss.py)"""
        n = len(embeddings); lab = labels.unsqueeze(0)
        intra = torch.eq(lab, lab.T).float() - torch.eye(lab.size(1))
        diag = 1. - torch.eye(lab.size(1))
        kl = lambda s, t: F.kl_div(F.log_softmax(s / kd_T, 1), F.softmax(t / kd_T, 1),
                                   reduction="batchmean") * kd_T ** 2
        inter, s_icl = [], 0.
        for a in range(n):
            for b_ in range(a + 1, n):
                ij = torch.mm(embeddings[a], embeddings[b_].T) / tau
                ji = torch.mm(embeddings[b_], embeddings[a].T) / tau
                inter += [ij, ji]
                s_icl = s_icl + kl(ij, ji.detach()) + kl(ji, ij.detach())
        def sc(lg):
            lp = lg - torch.log((torch.exp(lg) * diag).sum(1, keepdim=True))
            return -((intra * lp).sum(1) / intra.sum(1)).mean()
        icl_ = sum(sc(l) for l in inter)
        intra_lg = [torch.mm(e, e.T) / tau for e in embeddings]
        s_vcl = 0.
        for a in range(n):
            for b_ in range(n):
                if a != b_: s_vcl = s_vcl + kl(intra_lg[a], intra_lg[b_].detach())
        return sum(sc(l) for l in intra_lg), s_vcl, icl_, s_icl
    got = mcl_sup_loss(z, lb2, TAU, KDT)
    exp_ = _official_supmcl(z, lb2, TAU, KDT)
    for nm, g_, e_ in zip(("vcl", "soft_vcl", "icl", "soft_icl"), got, exp_):
        assert torch.allclose(torch.as_tensor(g_), torch.as_tensor(e_), atol=1e-4), (nm, g_, e_)
    print(f"  vcl/soft_vcl/icl/soft_icl == official SupMCL ✅ "
          f"({', '.join(f'{float(v):.3f}' for v in got)})")
    # THE defining property: the same-image cross-network pair is NOT a positive. Boosting the
    # diagonal of the cross-network similarity must make the ICL loss WORSE, whereas our own
    # infonce_loss (whose positive IS the diagonal) must get better.
    za = F.normalize(torch.randn(B, D), dim=1)
    same = [za, za.clone()]                                        # perfectly aligned diagonals
    shuf = [za, za[torch.tensor([1, 0, 3, 2, 5, 4, 7, 6])]]        # diagonal -> the class partner
    icl_same, icl_shuf = float(mcl_sup_loss(same, lb2, TAU, KDT)[2]), float(mcl_sup_loss(shuf, lb2, TAU, KDT)[2])
    assert icl_shuf < icl_same, "MCL's positive must be the same-CLASS partner, not the same image"
    g3 = za.unsqueeze(1).expand(-1, 4, -1)
    nce_same = float(infonce_loss(g3, g3.clone(), None, TAU))
    nce_shuf = float(infonce_loss(g3, g3[torch.tensor([1, 0, 3, 2, 5, 4, 7, 6])], None, TAU))
    assert nce_same < nce_shuf, "our infonce_loss's positive IS the diagonal"
    print(f"  positive-set inversion confirmed: MCL ICL same-image={icl_same:.3f} > "
          f"class-partner={icl_shuf:.3f}; our infonce same-image={nce_same:.3f} < "
          f"class-partner={nce_shuf:.3f} ✅")
    # no same-class positive in the batch -> the SupCon term is undefined; must raise, not NaN
    try:
        mcl_sup_loss(z, torch.arange(B), TAU, KDT); raise SystemExit("missing sampler not caught")
    except RuntimeError as e:
        assert "sampler" in str(e)
    # MPerClassSampler: every batch is (batch/m) classes x m, reproducible, varies per epoch
    labs = np.repeat(np.arange(10), 20)
    sp = MPerClassSampler(labs, 2, 8, len(labs), seed=0)
    e1 = list(sp); e2 = list(sp)
    assert len(e1) % 8 == 0 and len(e1) == len(sp)
    for k in range(0, len(e1), 8):
        blk = labs[np.array(e1[k:k + 8])]
        u, c = np.unique(blk, return_counts=True)
        assert len(u) == 4 and (c == 2).all(), (u, c)
    assert e1 != e2, "sampler must reshuffle each epoch"
    assert list(MPerClassSampler(labs, 2, 8, len(labs), seed=0)) == e1, "must be seed-reproducible"
    print(f"  MPerClassSampler: {len(e1)//8} batches of 4 classes x 2 ✅; per-epoch reshuffle ✅; "
          f"reproducible ✅")
    for bad in [dict(m=3, batch_size=8), dict(m=2, batch_size=4096)]:
        try:
            MPerClassSampler(labs, bad.get("m", 2), bad["batch_size"], len(labs)); raise SystemExit("no guard")
        except ValueError:
            pass
    # 2-layer MLP head, L2-normalised, and gradients reach both encoders' heads
    emb = MCLEmbed(512, 128)
    assert len([mm for mm in emb.proj_head if isinstance(mm, nn.Linear)]) == 2
    oo = emb(torch.randn(5, 512))
    assert torch.allclose(oo.norm(dim=1), torch.ones(5), atol=1e-5)
    zz = [MCLEmbed(512, 32)(torch.randn(B, 512)), MCLEmbed(384, 32)(torch.randn(B, 384))]
    sum(mcl_sup_loss(zz, lb2, TAU, KDT)).backward()
    print(f"  MCLEmbed: 2-layer MLP ✅, L2-normalised ✅; backward through all four terms ✅")
    # Swin cross-arch baseline compatibility (CRD/MCL/FitNets)
    print("=== SMOKE: Swin forward_feat / forward_hint / guided_parameters ===")
    esw = make_encoder("swin", cfg).eval()
    with torch.no_grad():
        fsw, lsw = esw.forward_feat(x)
        assert fsw.shape == (4, 8 * 96) and torch.allclose(lsw, esw(x)[1], atol=1e-6)
    esw.train()
    hsw, gsw = esw.forward_hint(x), esw.forward_guided(x)
    assert hsw.shape == gsw.shape == (4, 192, 8, 8)
    assert torch.equal(hsw, gsw)
    gp = {id(p) for p in esw.guided_parameters()}
    Lh = hsw.pow(2).mean(); Lh.backward()
    after = [n for n, p in esw.named_parameters()
             if id(p) not in gp and p.grad is not None and "head" not in n]
    print(f"  forward_feat dim={fsw.shape[1]} logits match forward() ✅; "
          f"hint==guided {tuple(hsw.shape)} ✅; guided_parameters isolate stage0+1 "
          f"({'✅' if not after else '⚠ leaked: ' + str(after)})")
    # relative position bias sanity: shifting content inside a window must change attention
    print("=== SMOKE: relative position bias (windowed attention) ===")
    wa = WinAttn(32, 4, ws=4)
    xb = torch.randn(2, 16, 32)
    out1 = wa(xb)
    xb2 = xb.clone(); xb2[:, [0, 1]] = xb2[:, [1, 0]]     # swap two in-window positions
    out2 = wa(xb2)
    assert not torch.allclose(out1[:, 0], out2[:, 1], atol=1e-4), \
        "output must depend on POSITION, not just content, once RPB is present"
    assert wa.relative_position_bias_table.shape == (49, 4)   # (2*4-1)^2=49, heads=4
    print("  RPB breaks position-permutation invariance ✅; table shape (2ws-1)^2 x heads ✅")
    print("=== SMOKE PASSED ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--archs", type=str, default="cnn,vit",
                    help="enabled architectures, e.g. 'cnn,vit' (now) or 'cnn,vit,swin' (later)")
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--epochs", type=int, default=100, help="e.g. 70 to cut compute ~30%")
    ap.add_argument("--no-frozen", action="store_true", help="skip the frozen-KD baseline")
    ap.add_argument("--no-ablations", action="store_true", help="skip the headline-pair ablations")
    ap.add_argument("--only", type=str, default="",
                    help="comma-separated tag filter (substring by default; slice across accounts)")
    ap.add_argument("--exact", action="store_true", help="treat --only as EXACT tag(s), not substrings")
    args = ap.parse_args()

    if args.smoke:
        smoke(); raise SystemExit
    archs = tuple(a.strip() for a in args.archs.split(",") if a.strip())
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    SWEEP = build_sweep(archs, seeds, args.epochs,
                        ablations=not args.no_ablations, frozen=not args.no_frozen)
    toks = [t.strip() for t in args.only.split(",") if t.strip()]
    def _match(c):
        if not toks:
            return True
        return c.tag in toks if args.exact else any(t in c.tag for t in toks)
    sel = [c for c in SWEEP if _match(c)]
    if args.list:
        for c in sel:
            print(f"{c.tag:30s} s{c.seed} {c.mode:7s} ep{c.epochs}")
        print(f"total {len(sel)} runs  (archs={archs}, seeds={seeds}, epochs={args.epochs})")
    else:
        for c in sel:
            main(c)   # restart-safe: each resumes its own ckpt, finished ones skip
