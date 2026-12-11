"""
Prints the logged result of every preset in config.py, read straight from the run logs in
results/runs/. Each net is reported at its own best-validation epoch (`best_ind`), mean +- sample
std over the seeds that exist.

    python code/results.py
"""
import glob
import json
import os
import statistics

from config import KD_ROOT, PRESETS

RUNS = os.path.join(KD_ROOT, "results", "runs")

REFERENCE = [  # baselines the method is compared against (same recipe)
    ("ResNet-18 alone", "tin__r18__solo", "a"),
    ("ViT-Small alone", "tin__vit__solo", "a"),
    ("DML (as published)", "tin__r18-vit__dml_official", "ab"),
]


def seeds_of(tag):
    out = {}
    for d in glob.glob(os.path.join(RUNS, "**", f"{tag}__s[0-9]"), recursive=True):
        log = glob.glob(os.path.join(d, "*log.json"))[0]
        out[int(d[-1])] = json.load(open(log))
    return dict(sorted(out.items()))


def fmt(vals):
    if not vals:
        return "—"
    return f"{vals[0]:.2f}" if len(vals) == 1 else f"{statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f}"


def row(label, tag, two_nets=True, note=""):
    logs = seeds_of(tag)
    if not logs:
        return f"| {label} | missing | | | `{tag}` |"
    if two_nets:
        a = [d["best_ind"]["test_a"] for d in logs.values()]
        b = [d["best_ind"]["test_b"] for d in logs.values()]
    else:
        a, b = [d["best"]["test"] for d in logs.values()], []
    seeds = ",".join(map(str, logs))
    return f"| {label} | {fmt(a)} | {fmt(b)} | {seeds} | {note} |"


if __name__ == "__main__":
    print("| setting | ResNet-18 | ViT-Small | seeds | note |\n|---|--:|--:|---|---|")
    for label, tag, nets in REFERENCE:
        line = row(label, tag, two_nets=(nets == "ab"))
        if label.startswith("ViT"):                  # solo ViT: put its number in the ViT column
            parts = line.split(" | "); parts[1], parts[2] = "—", parts[1]; line = " | ".join(parts)
        print(line)
    for name, (_, tag, note) in PRESETS.items():
        print(row(f"`{name}`", tag, note=note))
