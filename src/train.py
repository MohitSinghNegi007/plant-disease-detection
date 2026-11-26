"""Train the classifier.

    python -m src.train                                # EfficientNet-B0, full dataset
    python -m src.train --limit-per-class 100 --epochs 3   # quick smoke test
    python -m src.train --arch simple_cnn --out models/baseline_cnn.pt   # baseline from scratch
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from tqdm import tqdm

from . import config
from .data import limit_per_class, make_loaders, make_splits, save_splits
from .model import ARCHS, build_model, get_device, save_checkpoint, set_backbone_trainable


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, desc=""):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, desc=desc, leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x)
                loss = criterion(out, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


def plot_history(history, path):
    epochs = range(1, len(history) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, [h["train_loss"] for h in history], label="train")
    ax1.plot(epochs, [h["val_loss"] for h in history], label="val")
    ax1.set(title="Loss", xlabel="epoch")
    ax2.plot(epochs, [h["train_acc"] for h in history], label="train")
    ax2.plot(epochs, [h["val_acc"] for h in history], label="val")
    ax2.set(title="Accuracy", xlabel="epoch")
    for ax in (ax1, ax2):
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    p.add_argument("--arch", choices=ARCHS, default="efficientnet_b0")
    p.add_argument("--out", type=Path, default=config.CHECKPOINT)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--freeze-epochs", type=int, default=2,
                   help="epochs training only the new head before unfreezing the backbone")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit-per-class", type=int, default=None)
    args = p.parse_args()

    torch.manual_seed(config.SEED)
    device = get_device()
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    classes, splits = make_splits(args.data_dir)
    save_splits(classes, splits, args.data_dir)
    if args.limit_per_class:
        splits = {k: limit_per_class(v, args.limit_per_class) for k, v in splits.items()}
    print(f"{len(classes)} classes | train {len(splits['train'])} | val {len(splits['val'])} | test {len(splits['test'])}")

    train_dl, val_dl, _ = make_loaders(splits, args.batch_size, args.num_workers, device.type == "cuda")
    model = build_model(len(classes), arch=args.arch).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    transfer = args.arch == "efficientnet_b0"
    freeze_epochs = min(args.freeze_epochs, args.epochs) if transfer else 0

    def make_optimizer(lr, n_epochs):
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1))

    if freeze_epochs:
        # phase 1: only the new classification head learns, the pre-trained features stay fixed
        set_backbone_trainable(model, False)
        optimizer, scheduler = make_optimizer(args.lr, freeze_epochs)
    else:
        optimizer, scheduler = make_optimizer(args.lr, args.epochs)

    config.REPORTS_DIR.mkdir(exist_ok=True)
    history, best_acc = [], 0.0
    for epoch in range(args.epochs):
        if transfer and epoch == freeze_epochs and freeze_epochs:
            # phase 2: fine-tune the whole network with a smaller learning rate
            set_backbone_trainable(model, True)
            optimizer, scheduler = make_optimizer(args.lr / 10, args.epochs - freeze_epochs)
            print("Unfroze backbone for fine-tuning")

        start = time.time()
        train_loss, train_acc = run_epoch(model, train_dl, criterion, device, optimizer, scaler,
                                          desc=f"epoch {epoch + 1} train")
        val_loss, val_acc = run_epoch(model, val_dl, criterion, device, desc=f"epoch {epoch + 1} val")
        scheduler.step()

        history.append({"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})
        print(f"epoch {epoch + 1}/{args.epochs}  train loss {train_loss:.3f} acc {train_acc:.4f}  "
              f"val loss {val_loss:.3f} acc {val_acc:.4f}  ({time.time() - start:.0f}s)")

        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(model, classes, args.arch, args.out)
            print(f"  saved best model -> {args.out}")

    stem = args.out.stem
    (config.REPORTS_DIR / f"{stem}_history.json").write_text(json.dumps(history, indent=2))
    plot_history(history, config.REPORTS_DIR / f"{stem}_curves.png")
    print(f"Best val accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
