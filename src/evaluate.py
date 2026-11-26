"""Evaluate a trained model on the held-out test split.

    python -m src.evaluate
    python -m src.evaluate --checkpoint models/baseline_cnn.pt

Writes to reports/: classification report, confusion matrix and a grid of misclassified images.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tqdm import tqdm

from . import config
from .data import limit_per_class, load_splits, make_loaders
from .model import get_device, load_checkpoint, pretty_name


@torch.no_grad()
def predict_all(model, loader, device):
    preds, labels = [], []
    for x, y in tqdm(loader, desc="test"):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x.to(device))
        preds.append(out.argmax(1).cpu())
        labels.append(y)
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()


def plot_confusion(cm, names, path):
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion matrix (row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_misclassified(samples, preds, labels, names, path, max_images=16):
    wrong = np.flatnonzero(preds != labels)[:max_images]
    if len(wrong) == 0:
        return
    cols = 4
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(Image.open(samples[i][0]).convert("RGB"))
        ax.set_title(f"true: {names[labels[i]]}\npred: {names[preds[i]]}", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    p.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit-per-class", type=int, default=None)
    args = p.parse_args()

    device = get_device()
    model, class_names = load_checkpoint(args.checkpoint, device)
    _, splits = load_splits(args.data_dir)
    if args.limit_per_class:
        splits = {k: limit_per_class(v, args.limit_per_class) for k, v in splits.items()}
    _, _, test_dl = make_loaders(splits, args.batch_size, args.num_workers, device.type == "cuda")

    preds, labels = predict_all(model, test_dl, device)
    names = [pretty_name(c) for c in class_names]
    present = sorted(set(labels))

    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    report = classification_report(labels, preds, labels=present,
                                   target_names=[names[i] for i in present], digits=4)

    stem = args.checkpoint.stem
    out = config.REPORTS_DIR
    out.mkdir(exist_ok=True)
    (out / f"{stem}_classification_report.txt").write_text(
        f"Test accuracy: {acc:.4f}\nMacro F1: {macro_f1:.4f}\n\n{report}")
    plot_confusion(confusion_matrix(labels, preds, labels=range(len(names))), names,
                   out / f"{stem}_confusion_matrix.png")
    plot_misclassified(test_dl.dataset.samples, preds, labels, names, out / f"{stem}_misclassified.png")

    print(report)
    print(f"Test accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}")
    print(f"Reports saved in {out}")


if __name__ == "__main__":
    main()
