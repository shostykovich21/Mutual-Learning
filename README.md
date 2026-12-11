# Mutual Learning

Cross-architecture mutual learning between a ResNet-18 and a ViT-Small on Tiny-ImageNet: DML logit exchange plus a masked, per-token InfoNCE bridge in which each network predicts the other's hidden patch tokens.

- `code/`: the method (about 700 lines). Start with `code/README.md`.
- `paper/`: LaTeX source, figures and PDF.

```bash
python3 code/train.py --smoke     # 2 tiny epochs on random data, CPU
python3 code/train.py             # headline run (GPU); expects Tiny-ImageNet at data/tiny-imagenet-200
```
