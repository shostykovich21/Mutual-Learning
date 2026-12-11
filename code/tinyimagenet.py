"""
Tiny-ImageNet loading and the MixUp/CutMix used by every run.

Splits:
  train : 90% of the official train/ folder           (90,000 images)
  val   : the other 10%, used ONLY to pick the epoch   (10,000)
  test  : the official val/ folder (test/ has no labels) (10,000)
The train/val split uses a fixed generator (seed 0), so every seed sees the same partition;
seeds change only the initialisation, augmentation and batch order.
"""
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader
from torchvision import transforms

MEAN, STD = (0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)


def build_transforms(cfg):
    train_tf = transforms.Compose([
        transforms.RandomCrop(cfg.img_size, padding=8),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.25),
    ])
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return train_tf, eval_tf


class TinyImageNetTest(torch.utils.data.Dataset):
    """The official val/ folder, used as the test set."""
    def __init__(self, root, class_to_idx, tf):
        self.tf, self.samples = tf, []
        with open(os.path.join(root, "val", "val_annotations.txt")) as f:
            for line in f:
                fn, wnid = line.split("\t")[:2]
                self.samples.append((os.path.join(root, "val", "images", fn), class_to_idx[wnid]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        from PIL import Image
        path, y = self.samples[i]
        return self.tf(Image.open(path).convert("RGB")), y


def seed_worker(_):
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)


def build_loaders(cfg):
    root = os.path.join(cfg.data_root, "tiny-imagenet-200")
    if not os.path.isdir(os.path.join(root, "train")):
        raise FileNotFoundError(f"{root} not found. Get http://cs231n.stanford.edu/tiny-imagenet-200.zip")
    train_tf, eval_tf = build_transforms(cfg)
    full_train = torchvision.datasets.ImageFolder(os.path.join(root, "train"), train_tf)
    val_view = torchvision.datasets.ImageFolder(os.path.join(root, "train"), eval_tf)  # same images, no aug
    test = TinyImageNetTest(root, full_train.class_to_idx, eval_tf)

    n = len(full_train); n_val = int(round(n * cfg.val_fraction))
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(0)).tolist()   # seed-independent
    train_set = torch.utils.data.Subset(full_train, idx[n_val:])
    val_set = torch.utils.data.Subset(val_view, idx[:n_val])

    g = torch.Generator(); g.manual_seed(cfg.seed)          # shuffle/augmentation order follows the seed
    return (DataLoader(train_set, cfg.batch_size, True, num_workers=cfg.num_workers, pin_memory=True,
                       drop_last=True, generator=g, worker_init_fn=seed_worker),
            DataLoader(val_set, 256, False, num_workers=cfg.num_workers, pin_memory=True),
            DataLoader(test, 256, False, num_workers=cfg.num_workers, pin_memory=True))


def fake_loaders(cfg, n_train=32, n_eval=16):
    """Random images with the real shapes, for --smoke."""
    gen = torch.Generator().manual_seed(1234)               # never touches the global RNG
    def ds(n):
        return torch.utils.data.TensorDataset(torch.randn(n, 3, cfg.img_size, cfg.img_size, generator=gen),
                                              torch.randint(0, cfg.num_classes, (n,), generator=gen))
    g = torch.Generator(); g.manual_seed(cfg.seed)
    return (DataLoader(ds(n_train), cfg.batch_size, True, drop_last=True, generator=g),
            DataLoader(ds(n_eval), n_eval, False), DataLoader(ds(n_eval), n_eval, False))


# ---------------------------------------------------------------- MixUp / CutMix
def mix_batch(x, y, cfg):
    """With probability mix_prob, MixUp or CutMix (50/50). Returns the mixed images and
    (y_a, y_b, lam): the loss is lam * CE(y_a) + (1 - lam) * CE(y_b)."""
    if random.random() >= cfg.mix_prob:
        return x, (y, y, 1.0)
    perm = torch.randperm(x.size(0), device=x.device)
    if random.random() < 0.5 and cfg.mixup_alpha > 0:                     # MixUp
        lam = float(np.random.beta(cfg.mixup_alpha, cfg.mixup_alpha))
        x = lam * x + (1 - lam) * x[perm]
    else:                                                                 # CutMix
        lam = float(np.random.beta(cfg.cutmix_alpha, cfg.cutmix_alpha))
        H, W = x.shape[2:]; r = math.sqrt(1 - lam)
        cw, ch = int(W * r), int(H * r); cx, cy = random.randint(0, W), random.randint(0, H)
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, W)
        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, H)
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1 - ((x2 - x1) * (y2 - y1) / (H * W))                       # area actually pasted
    return x, (y, y[perm], lam)


def mix_ce(logits, mix_y, label_smoothing):
    ya, yb, lam = mix_y
    return lam * F.cross_entropy(logits, ya, label_smoothing=label_smoothing) + \
        (1 - lam) * F.cross_entropy(logits, yb, label_smoothing=label_smoothing)
