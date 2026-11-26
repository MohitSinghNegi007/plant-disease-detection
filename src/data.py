"""Dataset loading, stratified train/val/test split and data augmentation."""
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from . import config


def train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(config.IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD),
    ])


def resize_crop():
    """Resize + centre crop: exactly the region of the image the model sees at inference."""
    return transforms.Compose([
        transforms.Resize(int(config.IMG_SIZE * 1.14)),
        transforms.CenterCrop(config.IMG_SIZE),
    ])


def eval_transform():
    return transforms.Compose([
        resize_crop(),
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD),
    ])


class ImageList(Dataset):
    """A dataset built from a list of (path, label) pairs."""

    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def make_splits(data_dir, val_size=0.15, test_size=0.15, seed=config.SEED):
    """Scan class folders and split them 70/15/15, keeping class proportions (stratified)."""
    folder = datasets.ImageFolder(data_dir)
    if not folder.samples:
        raise FileNotFoundError(f"No images found in {data_dir}")
    paths, labels = zip(*folder.samples)

    train_p, rest_p, train_y, rest_y = train_test_split(
        paths, labels, test_size=val_size + test_size, stratify=labels, random_state=seed)
    val_p, test_p, val_y, test_y = train_test_split(
        rest_p, rest_y, test_size=test_size / (val_size + test_size), stratify=rest_y, random_state=seed)

    splits = {
        "train": list(zip(train_p, train_y)),
        "val": list(zip(val_p, val_y)),
        "test": list(zip(test_p, test_y)),
    }
    return folder.classes, splits


def limit_per_class(samples, n, seed=config.SEED):
    """Keep at most n images per class (for quick experiments on a slow machine)."""
    by_class = defaultdict(list)
    for s in samples:
        by_class[s[1]].append(s)
    rng = random.Random(seed)
    out = []
    for items in by_class.values():
        rng.shuffle(items)
        out.extend(items[:n])
    return out


def save_splits(classes, splits, data_dir, path=config.SPLITS_FILE):
    data_dir = Path(data_dir)
    payload = {
        "classes": classes,
        "splits": {k: [[str(Path(p).relative_to(data_dir)), y] for p, y in v] for k, v in splits.items()},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload))


def load_splits(data_dir, path=config.SPLITS_FILE):
    payload = json.loads(Path(path).read_text())
    data_dir = Path(data_dir)
    splits = {k: [(str(data_dir / p), y) for p, y in v] for k, v in payload["splits"].items()}
    return payload["classes"], splits


def make_loaders(splits, batch_size=32, num_workers=4, pin_memory=False):
    def loader(name, transform, shuffle):
        return DataLoader(ImageList(splits[name], transform), batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers, pin_memory=pin_memory, persistent_workers=num_workers > 0)

    return (loader("train", train_transform(), True),
            loader("val", eval_transform(), False),
            loader("test", eval_transform(), False))
