# The method: ResNet-18 ↔ ViT-Small mutual-learning bridge

This folder holds just the mutual-learning bridge between ResNet-18 and ViT-Small on Tiny-ImageNet. It is about 700 lines across 5 files, cut out of a 7,400-line research script (not included here) that also carries every baseline, Swin, MLP-Mixer, other datasets, and the Kaggle and Drive plumbing.

**It is the same code, not a rewrite.** An equivalence check (kept with the research script, not in this repo) runs the original's own `train_mutual()` and this folder's `train()` side by side on the same data. It checks the headline and four ablations:
- the initial weights are bit-identical;
- the weights after training are bit-identical;
- the accuracies are identical.

The parameter names match too, so the real checkpoints load here unchanged. Changing even τ from 0.1 to 0.11 makes the check fail, so it is not passing vacuously.

## Reading order (about 30 minutes)

| # | File | What to look at |
|---|---|---|
| 1 | `train.py` → `mutual_step` (line 79) | **The whole method in one function**, in 5 numbered steps |
| 2 | `bridge.py` | mask, predictor, per-token InfoNCE, DML KL, ramp |
| 3 | `models.py` | the two encoders. The interesting parts are the two `forward_context` methods. |
| 4 | `config.py` | headline values, plus one preset per row of the results table |
| 5 | `train.py` → `train` (line 120) | the loop and model selection (`best_ind`) |
| 6 | `tinyimagenet.py` | data, splits, MixUp/CutMix. Standard, so skim it. |

`results.py` prints the logged numbers; it needs the run logs under `results/runs/`, which are not in this repo.

## The objective, term by term

$$\mathcal{L}_A = \mathrm{CE}(f_A(x),y) + r_A(t)\big[\alpha_A\,\mathrm{KL}(\mathrm{sg}[p_B]\,\|\,p_A) + \lambda_A\,\mathcal{L}_{A\to B}\big]$$
$$\mathcal{L}_B = \mathrm{CE}(f_B(x),y) + r_B(t)\big[\alpha_B\,\mathrm{KL}(\mathrm{sg}[p_A]\,\|\,p_B) + \lambda_B\,\mathcal{L}_{B\to A}\big]$$

A is ResNet-18 and B is ViT-Small. The training loss is $\mathcal{L}_A + \mathcal{L}_B$, minimised with one optimiser and one backward pass.

| Term | Code |
|---|---|
| target tokens $z_A, z_B$ (full image) and logits | `ResNet18.forward`, `ViTSmall.forward` |
| CE on MixUp/CutMix labels | `mix_ce`, step 2 of `mutual_step` |
| $\mathrm{KL}(\mathrm{sg}[p_B]\,\|\,p_A)$ | `dml_kl` (detaches the peer) |
| context tokens $c_A, c_B$ (masked image) | `ResNet18.forward_context`, `ViTSmall.forward_context` |
| $\hat z_B = g_{A\to B}(c_A, M)$ | `Predictor` |
| $\mathcal{L}_{A\to B}$, per-token InfoNCE | `infonce_token_loss` (detaches the target) |
| $r(t)$ | `aux_ramp` |
| per-side weights | step 5 of `mutual_step`; values in `config.py` |

Headline: ResNet-18 uses α = λ = 0.5 with a 15-epoch ramp. The ViT uses α = λ = 1.0 with no ramp. Mask ratio is 0.5, τ = 0.1, and training runs 70 epochs.

## One batch, with shapes

```
x                  (128, 3, 64, 64)    after MixUp/CutMix (half the batches)
mask               (128, 64) bool      32 of the 64 positions hidden, the SAME mask for both nets
z_A, z_B           (128, 64, 384)      full-image tokens (targets)
logits_A, logits_B (128, 200)
c_A, c_B           (128, 64, 384)      masked-image tokens, zero at hidden positions
zhat_B = g_AB(c_A) (128, 64, 384)      A's guess of B's tokens (mask token at hidden spots)
InfoNCE            K = 128 x 32 = 4096 hidden tokens -> 4096 x 4096 cosine matrix,
                   positives on the diagonal, everything else is a negative
```

Parameters: ResNet-18 has 11.5 M, ViT-Small 21.8 M, and each predictor 3.6 M. The predictors are thrown away after training, so inference costs exactly a plain ResNet-18 or ViT-Small.

## Results (from the logs; run `python3 code/results.py`)

| Setting | ResNet-18 | ViT-Small | Seeds |
|---|--:|--:|---|
| ResNet-18 alone / ViT-Small alone | 63.01 ± 0.31 | 48.30 ± 0.11 | 0,1,2 |
| DML (as published) | 63.53 | 57.56 | 0 |
| **Ours, per-side (headline)** | **63.69** | **65.38** | 0 |
| Ours, balanced, no ramp (ablation reference) | 62.66 | 61.24 | 0 |
| squared error instead of InfoNCE | 63.02 | 56.47 | 0 |
| bridge only (α = 0) | 61.78 | 56.74 | 0 |
| logits only (λ = 0) | 62.90 | 55.06 | 0 |
| no mask (ρ = 0) | 62.95 | 58.73 | 0 |
| heavy mask (ρ = 0.75) | 62.97 | 60.33 | 0 |

Each number is test accuracy at that network's own best-validation epoch.

## Why it is built this way (likely questions)

**Why predict the other network's tokens, instead of matching features directly?**
- A CNN and a ViT trained from scratch share no coordinate system: feature 17 means nothing in common between them.
- The predictor is a small learned translator, so neither network has to adopt the other's basis.
- Masking makes it a prediction problem, not a copy. To fill in a hidden patch, a network must model what the image contains there.
- Evidence: with nothing hidden, the ViT gets 58.73 vs 61.24.

**Why InfoNCE and not squared error?**
- With unit vectors, ‖p − t‖² = 2 − 2cos(p, t). Squared error is therefore only the *alignment* half of InfoNCE.
- InfoNCE's denominator adds the other half: each prediction must also be *distinguishable* from the other 4,095 tokens.
- Removing it costs the ViT 4.77 points (61.24 → 56.47).
- Adding back a variance hinge doesn't recover it (56.57). That rules out per-dimension collapse as the explanation. It does **not** rule out dimensional collapse, which would need a covariance term.

**Why are other positions of the same image negatives?**
A prediction that only knew "this is a dog" would match every patch of the dog image equally well. Making those patches negatives forces each prediction to be specific to its location.

**Why stop the gradient on the target?**
- Without it, each network could move its own targets toward whatever the other predicts. Both would drift toward something easy to predict.
- With it, each network learns only from its own prediction error. The objective also splits exactly in two: everything in $\mathcal{L}_A$ reaches only ResNet-18 and $g_{A\to B}$.
- That split is why per-side weights are legitimate and not a hack. They are two separate objectives that happen to share a backward pass.

**Why does the CNN's masked pass re-zero after every block, with BatchNorm in eval mode?**
- Convolutions mix neighbours. Zeroing only the input lets visible positions pick up features computed next to hidden ones by layer 4. That is leakage, and it makes the task trivial.
- If BatchNorm sees half-blank images in train mode, its running statistics are corrupted, and test accuracy drops by about 12 points. We hit this exact bug.

**Why does the ViT drop tokens, and also zero pixels?**
- Dropping hidden tokens (as in I-JEPA and MAE) means attention cannot reach them.
- SPT builds each token from its own pixels plus shifted copies of its neighbours. Without zeroing, a visible token would carry pixels of a hidden neighbour.
- `leakage_check` replaces every hidden pixel with noise and confirms that no visible token changes. Both nets score exactly 0 before training starts.

**Why the same mask for both networks?**
- Both produce an 8×8 grid over the same 64×64 image, so position *i* is the same 8×8-pixel patch in both.
- With one mask, a hidden position is hidden from both. Each network predicts the other's view of a region that neither has seen.

**Why the ramp, and why only on the ResNet side?**
- At step 0 both networks are random, so imitating the peer's logits and tokens means imitating noise.
- Our reading: ResNet-18 is the stronger network (63.0 alone vs 48.3), so it has more to lose from imitating an untrained ViT. The weaker ViT benefits from the CNN's signal from the start.
- Observed: with the ramp, balanced weights give the ViT 58.40; without it, 61.24.
- Caveat: the with-ramp rows were trained on the pre-reset code (see below), so this comparison isn't yet within one code version.

**How is the reported number selected?**
- Each network is reported at **its own** best-validation epoch, on a validation split carved out of train. The test set is never used to choose.
- This matches every reference implementation and the solo baselines, and you deploy one network, not the pair.

**Is the comparison fair?**
Every method and baseline uses the same recipe:
- 70 epochs;
- AdamW at lr 5e-4, with a cosine schedule and 10 warmup epochs;
- RandAugment, random erasing and label smoothing;
- MixUp/CutMix with p = 0.5;
- the same train/val/test split.

## Known weaknesses (say them before they are asked)

These caveats apply to the table above.
- **The headline is one seed, and the per-side setting was chosen after seeing the other runs.** Its lead over DML on the ViT (65.38 vs 57.56, 7.8 points) is far above seed noise (0.01–0.83), so the direction is safe; the exact value is not. The fix is seeds 1–2.
- **The with-ramp rows (58.40, 61.96) are pre-reset code.** The fix is to rerun them on current code.
- **Every ablation is one seed.**
- **Same-family pair:** on ResNet-18 ↔ ResNet-10 the method is *below* DML. The gain shows up across architectures (CNN ↔ ViT), not within one family.

## What was left out (it is all in the full research script)

- Every baseline: DML as published, KDCL, SwitOKD, ADM, MCL, CRD, Hinton KD, DeiT, FitNets, OFA, RSD, H-GKD.
- The other encoders (Swin, MLP-Mixer, ResNet-10/34/50) and datasets (CIFAR-100, Food-101, FGVC, Flowers).
- Experimental knobs never in a reported result: guided masking, the relational channel and scaffolding.
- Checkpointing, resume, run naming, and the Kaggle/Drive plumbing.

## Running

```bash
python3 code/train.py --smoke                 # 2 tiny epochs on random data, CPU, ~15 s
python3 code/train.py                         # the headline run (GPU; ~70 epochs)
python3 code/train.py --preset mse_control    # any row of the table
python3 code/results.py                       # logged numbers for every preset
```
