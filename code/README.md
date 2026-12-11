# ResNet-18 ↔ ViT-Small mutual learning with a masked token bridge

## Code layout

| File | Contents |
|---|---|
| `train.py` | `mutual_step` (line 79) computes the full loss for one batch in 5 steps; `train` (line 120) is the training loop and model selection |
| `bridge.py` | mask sampling, the predictor, per-token InfoNCE, the DML KL term and the ramp |
| `models.py` | ResNet-18 and ViT-Small, each with a `forward_context` for the masked pass |
| `config.py` | default hyperparameters and one preset per row of the results table |
| `tinyimagenet.py` | data loading, splits and MixUp/CutMix |
| `results.py` | prints the logged numbers (needs the run logs under `results/runs/`, not included) |

## Objective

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

Default setting: ResNet-18 uses α = λ = 0.5 with a 15-epoch ramp, ViT-Small uses α = λ = 1.0 with no ramp. Mask ratio 0.5, τ = 0.1, 70 epochs.

## Shapes for one batch

```
x                  (128, 3, 64, 64)    after MixUp/CutMix (half the batches)
mask               (128, 64) bool      32 of the 64 positions hidden, same mask for both nets
z_A, z_B           (128, 64, 384)      full-image tokens (targets)
logits_A, logits_B (128, 200)
c_A, c_B           (128, 64, 384)      masked-image tokens, zero at hidden positions
zhat_B = g_AB(c_A) (128, 64, 384)      A's prediction of B's tokens (mask token at hidden positions)
InfoNCE            K = 128 x 32 = 4096 hidden tokens -> 4096 x 4096 cosine matrix,
                   positives on the diagonal, all other entries negatives
```

Parameters: ResNet-18 11.5 M, ViT-Small 21.8 M, each predictor 3.6 M. The predictors are discarded after training, so inference cost is that of a plain ResNet-18 or ViT-Small.

## Results

Run `python3 code/results.py` to reproduce the table from the logs.

| Setting | ResNet-18 | ViT-Small | Seeds |
|---|--:|--:|---|
| ResNet-18 alone / ViT-Small alone | 63.01 ± 0.31 | 48.30 ± 0.11 | 0,1,2 |
| DML | 63.53 | 57.56 | 0 |
| **Ours, per-side weights** | **63.69** | **65.38** | 0 |
| Ours, balanced weights, no ramp | 62.66 | 61.24 | 0 |
| squared error instead of InfoNCE | 63.02 | 56.47 | 0 |
| bridge only (α = 0) | 61.78 | 56.74 | 0 |
| logits only (λ = 0) | 62.90 | 55.06 | 0 |
| no mask (ρ = 0) | 62.95 | 58.73 | 0 |
| heavy mask (ρ = 0.75) | 62.97 | 60.33 | 0 |

Each number is test accuracy at that network's own best-validation epoch.

## Design notes

**Cross-prediction instead of direct feature matching.** A CNN and a ViT trained from scratch don't share a feature basis, so matching their features directly forces one into the other's coordinates. A small predictor translates between them instead. Masking turns this into a prediction task: to fill in a hidden patch, a network has to model what the image contains there. With nothing hidden, the ViT drops from 61.24 to 58.73.

**InfoNCE rather than squared error.** For unit vectors, ‖p − t‖² = 2 − 2cos(p, t), so squared error only covers the alignment part of InfoNCE. The denominator also requires each prediction to be distinguishable from the other 4,095 tokens. Dropping it costs the ViT 4.77 points (61.24 → 56.47). Adding a variance hinge back does not recover it (56.57), which rules out per-dimension collapse but not dimensional collapse.

**Same-image negatives.** A prediction that only encodes "this is a dog" would match every patch of the dog image. Using the other patches of the same image as negatives makes each prediction specific to its position.

**Stop-gradient on targets.** Without it, each network could move its own targets toward whatever the other predicts, and both would drift toward something easy to predict. With it, everything in $\mathcal{L}_A$ reaches only ResNet-18 and $g_{A\to B}$, so the objective splits into two independent parts that share a backward pass. This is what allows separate weights per side.

**Masked pass in the CNN.** Convolutions mix neighbouring positions, so zeroing only the input lets hidden content leak into visible positions by layer 4. Hidden positions are zeroed again after every block. BatchNorm runs in eval mode during this pass, since half-blank images otherwise corrupt its running statistics (this cost about 12 points of test accuracy before it was fixed).

**Masked pass in the ViT.** Hidden tokens are dropped, as in I-JEPA and MAE, so attention cannot reach them. Hidden pixels are also zeroed, because SPT builds each token from shifted copies of its neighbours' pixels. `leakage_check` replaces every hidden pixel with noise and verifies that no visible token changes; both networks pass with a difference of exactly 0.

**One mask for both networks.** Both produce an 8×8 grid over the same 64×64 image, so position *i* is the same patch in both. Each network predicts the other's representation of a region neither of them saw.

**Ramp on the ResNet side only.** At the start both networks are random, so imitating the peer means imitating noise. ResNet-18 is the stronger model (63.0 alone vs 48.3), so it has more to lose from following an untrained ViT, while the ViT benefits from the CNN's signal early. With the ramp, balanced weights give the ViT 58.40; without it, 61.24. The with-ramp runs were trained on an earlier version of the code, so this comparison should be rerun.

**Model selection.** Each network is reported at its own best-validation epoch, on a validation split held out from train. The test set is never used for selection.

**Training recipe.** All methods and baselines use the same setup: 70 epochs, AdamW at lr 5e-4 with cosine decay and 10 warmup epochs, RandAugment, random erasing, label smoothing, MixUp/CutMix with p = 0.5, and the same train/val/test split.

## Limitations

- The main result is a single seed, and the per-side weights were chosen after the other runs. The gap over DML on the ViT (65.38 vs 57.56) is much larger than the seed-to-seed spread (0.01–0.83), but seeds 1–2 are still needed.
- The with-ramp results (58.40, 61.96) come from an earlier version of the code and need to be rerun.
- All ablations are single-seed.
- For a same-family pair (ResNet-18 ↔ ResNet-10) the method is below DML. The gain appears across architectures, not within one.

## Not included

The full research code also covers:
- baselines: DML, KDCL, SwitOKD, ADM, MCL, CRD, Hinton KD, DeiT, FitNets, OFA, RSD, H-GKD;
- other encoders (Swin, MLP-Mixer, ResNet-10/34/50) and datasets (CIFAR-100, Food-101, FGVC, Flowers);
- experimental options not used in any reported result (guided masking, a relational channel, scaffolding);
- checkpointing, resuming and cloud-notebook tooling.

## Running

```bash
python3 code/train.py --smoke                 # 2 short epochs on random data, CPU, ~15 s
python3 code/train.py                         # main run (GPU, 70 epochs)
python3 code/train.py --preset mse_control    # any row of the table
python3 code/results.py                       # logged numbers for every preset
```
