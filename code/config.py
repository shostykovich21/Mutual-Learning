"""
Every setting the method uses. The defaults are the headline run:

    ResNet-18 63.69 / ViT-Small 65.38  (Tiny-ImageNet test accuracy, seed 0)
    log: results/runs/Our-Method/tiny-imagenet/
         tin__r18-vit__bridge_tok__a0.5_l0.5_m0.5_indiv_r18-0.5-0.5-ramp_vit-1.0-1.0-noramp__s0/

Side A is always ResNet-18 and side B is always ViT-Small.
"""
import os
from dataclasses import dataclass, replace

KD_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Config:
    # ---- data: Tiny-ImageNet, 200 classes, 64x64 ----
    data_root: str = os.path.join(KD_ROOT, "data")
    out_dir: str = os.path.join(KD_ROOT, "code", "runs")
    num_classes: int = 200
    img_size: int = 64
    val_fraction: float = 0.1     # 10% of train held out for model selection (same split for every seed)

    # ---- shared latent grid: both nets output 8x8 = 64 tokens of 384 dims ----
    grid: int = 8
    embed_dim: int = 384

    # ---- the bridge (masked cross-prediction) ----
    bridge: str = "infonce_token"  # "infonce_token" = ours; "mse_token_norm" = squared-error control
    mask_ratio: float = 0.5        # fraction of the 64 positions hidden (32 per image)
    tau: float = 0.1               # InfoNCE temperature
    pred_depth: int = 2            # transformer blocks in each predictor

    # ---- the logit term (DML) ----
    dml_T: float = 1.0             # softmax temperature for the KL

    # ---- per-side weights.  L_A gets alpha_a, lam_a, ramp_a; L_B gets alpha_b, lam_b, ramp_b ----
    alpha_a: float = 0.5           # ResNet-18: weight on KL(p_ViT || p_R18)
    lam_a: float = 0.5             # ResNet-18: weight on its bridge loss (R18 predicts ViT's hidden tokens)
    ramp_epochs_a: int = 15        # ResNet-18: fade its auxiliary terms in over 15 epochs
    alpha_b: float = 1.0           # ViT: weight on KL(p_R18 || p_ViT)
    lam_b: float = 1.0             # ViT: weight on its bridge loss (ViT predicts R18's hidden tokens)
    ramp_epochs_b: int = 0         # ViT: no ramp, full weight from step 0

    # ---- recipe, identical for every method and baseline in the paper ----
    epochs: int = 70
    batch_size: int = 128
    lr: float = 5e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 10
    grad_clip: float = 1.0
    mix_prob: float = 0.5          # half the batches get MixUp or CutMix
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 1.0
    label_smoothing: float = 0.1

    # ---- infra ----
    amp: bool = True               # mixed precision (CUDA only)
    grad_ckpt: bool = True         # ViT activation checkpointing: memory only, never changes results
    num_workers: int = 4
    seed: int = 0


# Named settings -> (overrides, run folder under results/runs/**/, note).
# `python code/results.py` prints the logged accuracy of each one.
_BAL = dict(alpha_a=0.5, lam_a=0.5, alpha_b=0.5, lam_b=0.5)          # balanced: same weights both sides
_MAX = dict(alpha_a=1.0, lam_a=1.0, alpha_b=1.0, lam_b=1.0)
_NORAMP = dict(ramp_epochs_a=0, ramp_epochs_b=0)
_RAMP = dict(ramp_epochs_a=15, ramp_epochs_b=15)

PRESETS = {
    # --- the method ---
    "headline":        ({}, "tin__r18-vit__bridge_tok__a0.5_l0.5_m0.5_indiv_r18-0.5-0.5-ramp_vit-1.0-1.0-noramp",
                        "per-side weights: the headline"),
    "balanced_noramp": ({**_BAL, **_NORAMP}, "tin__r18-vit__bridge_tok__a0.5_l0.5_m0.5_noramp",
                        "reference row for the ablations below"),
    "max_noramp":      ({**_MAX, **_NORAMP}, "tin__r18-vit__bridge_tok__a1.0_l1.0_m0.5_noramp", ""),
    "balanced_ramp":   ({**_BAL, **_RAMP}, "tin__r18-vit__bridge_tok__a0.5_l0.5_m0.5",
                        "pre-reset code (results/RESULTS.md, open problem A)"),
    "max_ramp":        ({**_MAX, **_RAMP}, "tin__r18-vit__bridge_tok__a1.0_l1.0_m0.5",
                        "pre-reset code, seeds 1-2 only (open problem A)"),
    # --- ablations: balanced, no ramp, one thing changed ---
    "mse_control":     ({**_BAL, **_NORAMP, "bridge": "mse_token_norm"},
                        "tin__r18-vit__bridge_msetoknorm__a0.5_l0.5_m0.5_noramp",
                        "squared error instead of InfoNCE (no negatives)"),
    "bridge_only":     ({**_BAL, **_NORAMP, "alpha_a": 0.0, "alpha_b": 0.0},
                        "tin__r18-vit__bridge_tok__a0.0_l0.5_m0.5_noramp", "logit term off"),
    "logits_only":     ({**_BAL, **_NORAMP, "lam_a": 0.0, "lam_b": 0.0},
                        "tin__r18-vit__dml__a0.5_noramp", "bridge off (= our DML term alone)"),
    "no_mask":         ({**_BAL, **_NORAMP, "mask_ratio": 0.0},
                        "tin__r18-vit__bridge_tok__a0.5_l0.5_m0.0_noramp", "nothing hidden: plain alignment"),
    "heavy_mask":      ({**_BAL, **_NORAMP, "mask_ratio": 0.75},
                        "tin__r18-vit__bridge_tok__a0.5_l0.5_m0.75_noramp", "75% hidden"),
}


def get_config(preset="headline", **overrides):
    cfg = replace(Config(), **PRESETS[preset][0])
    return replace(cfg, **overrides)
