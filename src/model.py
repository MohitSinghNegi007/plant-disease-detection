"""Models: a small CNN trained from scratch (baseline) and EfficientNet-B0 (transfer learning)."""
import torch
from torch import nn
from torchvision import models

from . import config

ARCHS = ("efficientnet_b0", "simple_cnn")


def get_device():
    """Use the GPU if it actually works (an outdated driver can report CUDA but fail on first use)."""
    if torch.cuda.is_available():
        try:
            torch.ones(1, device="cuda")
            return torch.device("cuda")
        except RuntimeError as e:
            raise SystemExit(
                f"GPU found but not usable: {str(e).splitlines()[0]}\n"
                "Fix: update the NVIDIA driver (https://www.nvidia.com/Download/index.aspx), or\n"
                "run on CPU by hiding the GPU first:  $env:CUDA_VISIBLE_DEVICES=\"-1\"  (PowerShell)")
    return torch.device("cpu")


class SimpleCNN(nn.Module):
    """Baseline: 4 conv blocks trained from scratch, to show what transfer learning adds."""

    def __init__(self, num_classes):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                        nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(num_classes, arch="efficientnet_b0", pretrained=True):
    if arch == "simple_cnn":
        return SimpleCNN(num_classes)
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))
    return model


def set_backbone_trainable(model, trainable):
    for p in model.features.parameters():
        p.requires_grad = trainable


def save_checkpoint(model, class_names, arch, path=config.CHECKPOINT):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "class_names": class_names,
        "arch": arch,
        "img_size": config.IMG_SIZE,
    }, path)


def load_checkpoint(path=config.CHECKPOINT, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = build_model(len(ckpt["class_names"]), arch=ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["class_names"]


def pretty_name(class_name):
    """'Tomato___Late_blight' -> 'Tomato - Late blight'"""
    plant, _, disease = class_name.partition("___")
    plant = plant.replace(",", "").replace("_", " ")
    disease = disease.replace("_", " ").strip()
    return f"{plant} - {disease}" if disease else plant
