import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import torchvision


#  ResNet-18
def _remask(feat, keep):
    """Zero the hidden positions again at this feature map's resolution."""
    return feat * F.interpolate(keep, size=feat.shape[-2:], mode="nearest")


class ResNet18(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.img_size // cfg.grid == 8, "64px with three stride-2 stages lands on 8x8"
        m = torchvision.models.resnet18(weights=None)                                       # from scratch
        m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)                                     # CIFAR stem: keep 64x64
        m.maxpool = nn.Identity()
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu)                                   # 64x64
        self.layer1, self.layer2, self.layer3, self.layer4 = m.layer1, m.layer2, m.layer3, m.layer4  # 64,32,16,8
        self.proj = nn.Conv2d(512, cfg.embed_dim, 1)                                                 # tokens: 512 -> 384 per position
        self.head = nn.Linear(512, cfg.num_classes)
        self.grid = cfg.grid

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)   # (B, 512, 8, 8)
        z = self.proj(x)                                                                 # (B, 384, 8, 8)
        logits = self.head(x.mean(dim=(2, 3))) # each channel averaged over the 64 positions  x: (128, 512, 8, 8) -> x.mean (128, 512) --> logits: (128, 200)
        return z.flatten(2).transpose(1, 2), logits                                      # z: (128, 384, 8, 8)  →  (128, 384, 64)   →  (128, 64, 384)

    def forward_context(self, x, mask):
        """Sparse-convolution context (as in SparK).

        A convolution sees its neighbours, so just zeroing the hidden pixels at the input is not
        enough: by layer 4 the visible positions would have mixed in features computed next to
        hidden ones. So the hidden positions are zeroed again after EVERY residual block.

        BatchNorm runs in eval mode here. Otherwise half-zero images would update the running
        mean/variance, and test-time accuracy drops by about 12 points (we hit this bug)."""
        if mask is None or not bool(mask.any()):                   # mask ratio 0: nothing hidden
            return self.forward(x)[0]
        B, g = x.size(0), self.grid
        keep = (~mask).float().view(B, 1, g, g)                    # 1 = visible.  (128, 64) -> (128, 1, 8, 8)
        x = x * F.interpolate(keep, size=x.shape[-2:], mode="nearest")  # 8x8 keep 64x64 img input
        bns = [m for m in self.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]  # list of every BatchNorm layer in the ResNet
        was_training = [b.training for b in bns]

#   ┌────────────┬───────┬───────────────────────────────────────────────────┬────────────────────────────┐
#   │ b.training │ Mode  │                  Normalises with                  │ Updates running stats?     │
#   ├────────────┼───────┼───────────────────────────────────────────────────┼────────────────────────────┤
#   │ True       │ train │ this batch's mean and variance, per channel       │ yes                        │
#   ├────────────┼───────┼───────────────────────────────────────────────────┼────────────────────────────┤
#   │ False      │ eval  │ the stored running mean and variance, per channel │ no                         │
#   └────────────┴───────┴───────────────────────────────────────────────────┴────────────────────────────┘

        for b in bns:
            b.eval()
        try:
            x = self.stem(x); x = _remask(x, keep)
            for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
                for block in layer:
                    x = block(x); x = _remask(x, keep)
            c = self.proj(x); c = _remask(c, keep)
        finally:
            for b, t in zip(bns, was_training):   # zip (BN_1, True), (BN_2, True), …, (BN_20, True)
                b.train(t)                        # Each BN layer gets its own saved value (t/f) back
        return c.flatten(2).transpose(1, 2)



#  ViT-Small
class MHSA(nn.Module):
    """Multi-head self-attention. With lsa=True (Locality Self-Attention): a learnable
    temperature, and each token is barred from attending to itself, which sharpens attention
    on small data."""
    def __init__(self, dim, heads=6, lsa=False):
        super().__init__()
        self.heads, self.dh = heads, dim // heads # 384/6 = 64
        self.qkv = nn.Linear(dim, dim * 3) # 384 -> 1152
        self.proj = nn.Linear(dim, dim)
        self.lsa = lsa
        self.scale = nn.Parameter(torch.tensor(self.dh ** -0.5)) if lsa else self.dh ** -0.5

    def forward(self, x):
        B, N, C = x.shape # 128, 64, 384
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4) # 3, 128, 6 (heads), 64 (N), 64 (dh)
        q, k, v = qkv[0], qkv[1], qkv[2] # 128, 6, 64, 64 (128 images → 6 heads each → 64 tokens each → 64 numbers per token)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # for each head and img: q @ k.transpose(-2, -1): 64 tokens x 64 dims * 64 dims x 64 tokens --> 64x64 attention scores.  
                                                       # attn -> (128, 6, N, N), i.e. (image, head, query token, key token)
        if self.lsa:
            attn = attn.masked_fill(torch.eye(N, device=x.device, dtype=torch.bool), float("-inf"))
        attn = attn.softmax(-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(B, N, C))

#   A (3 tok × 3 tok):          V (3 tok × 2 dims):
#          t0   t1   t2                 d0   d1
#   t0  [ 0.7  0.2  0.1 ]        t0  [  1    4  ]
#   t1  [ 0.1  0.1  0.8 ]        t1  [  2    5  ]
#   t2  [ 0.3  0.3  0.4 ]        t2  [  3    6  ]

#   Token 0's row [0.7, 0.2, 0.1] is used on both columns:
#   - d0: 0.7·1 + 0.2·2 + 0.1·3 = 1.4
#   - d1: 0.7·4 + 0.2·5 + 0.1·6 = 4.4
# 1.4 + 4.4 = 5.8, which is the first row of the output (5.8, 17.8). The other rows are computed similarly.
# 
# (N tokens × N tokens) @ (N tokens × 64 dims
# representations for each token obtained --> attn (128, 6, N, N)  @  v (128, 6, N, 64)  =  (128, 6 heads, N tokens, 64)  →(transpose)  (128, N tokens, 6 heads, 64) --> reshape (128, N tokens, 384 dims) (just concat)  →  proj  (128, N tokens, 384 dims) (mix the heads)


class Block(nn.Module):
    """Pre-norm transformer block. Also used by the predictors (without LSA)."""
    def __init__(self, dim, heads=6, mlp=4.0, lsa=False):
        super().__init__()
        self.n1 = nn.LayerNorm(dim); self.attn = MHSA(dim, heads, lsa=lsa)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp)), nn.GELU(), nn.Linear(int(dim * mlp), dim))
        #   x        (384,)
        #   W.T      (384, 1536)
        #   x @ W.T  (1536,)      1536 numbers out of 384 in

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class SPT(nn.Module):
    """Shifted Patch Tokenization: concatenate the image with 4 diagonally shifted copies
    (by half a patch) before patchifying, so each token also sees its neighbours' pixels."""
    def __init__(self, in_ch, dim, patch):
        super().__init__()
        self.s = max(1, patch // 2)
        self.proj = nn.Conv2d(in_ch * 5, dim, patch, patch)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        s = self.s
        xs = [x] + [torch.roll(x, shifts=sh, dims=(2, 3)) for sh in [(s, s), (s, -s), (-s, s), (-s, -s)]]
        return self.norm(self.proj(torch.cat(xs, dim=1)).flatten(2).transpose(1, 2))


class ViTSmall(nn.Module):
    def __init__(self, cfg, depth=12, heads=6):
        super().__init__()
        n = cfg.grid * cfg.grid                                    # 64 patch tokens
        self.patch_embed = SPT(3, cfg.embed_dim, cfg.img_size // cfg.grid)
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, cfg.embed_dim))
        self.blocks = nn.ModuleList([Block(cfg.embed_dim, heads, lsa=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.head = nn.Linear(cfg.embed_dim, cfg.num_classes)
        self.grad_ckpt = cfg.grad_ckpt
        nn.init.trunc_normal_(self.pos, std=0.02); nn.init.trunc_normal_(self.cls, std=0.02)

    def _run(self, seq):
        for blk in self.blocks:
            seq = torch.utils.checkpoint.checkpoint(blk, seq, use_reentrant=False) \
                if (self.grad_ckpt and self.training) else blk(seq)
        return self.norm(seq)

    def forward(self, x):
        x = self.patch_embed(x)                                                # (B, 64, 384)
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], 1) + self.pos   # (B, 65, 384)
        x = self._run(x)
        return x[:, 1:], self.head(x[:, 0])                                    # patch tokens, CLS logits

    def forward_context(self, x, mask):
        """Token-drop context (as in I-JEPA / MAE): the hidden tokens are removed and the
        encoder runs on the visible ones only, so attention cannot reach a hidden patch.
        Pixels are zeroed first too, because SPT's shifted copies would otherwise carry pixels
        of a hidden patch into its visible neighbour's token."""
        if mask is None or not bool(mask.any()):
            return self.forward(x)[0]
        B = x.size(0); D = self.pos.size(-1); N = self.pos.size(1) - 1; g = int(N ** 0.5)
        keep = (~mask).float().view(B, 1, g, g)
        x = x * F.interpolate(keep, size=x.shape[-2:], mode="nearest")
        tokens = self.patch_embed(x)
        nv = N - int(mask[0].sum().item())                         # every image hides the same count
        vis_idx = (~mask).float().argsort(dim=1, descending=True)[:, :nv]     # indices of visible tokens
        gidx = vis_idx.unsqueeze(-1).expand(-1, -1, D)
        tok_vis = torch.gather(tokens, 1, gidx)
        pos_vis = torch.gather(self.pos[:, 1:, :].expand(B, -1, -1), 1, gidx)  # keep each token's position
        cls = self.cls.expand(B, -1, -1) + self.pos[:, :1, :]
        seq = self._run(torch.cat([cls, tok_vis + pos_vis], 1))    # (B, 1 + nv, 384)
        full = torch.zeros(B, N, D, device=x.device, dtype=seq.dtype)
        full.scatter_(1, gidx, seq[:, 1:, :])                      # back onto the 8x8 grid, zeros at hidden
        return full
