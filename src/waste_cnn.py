from pathlib import Path
import tempfile

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


ARCHITECTURES = ("mobilenet_v3_small", "efficientnet_b0")
NORMALIZE = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
INFERENCE = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(), NORMALIZE,
])


def active_full_run(folder):
    pointer = folder / "active_run.txt"
    if not pointer.is_file():
        return folder
    relative = Path(pointer.read_text(encoding="utf-8").strip())
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid full-data run path")
    return folder / relative


def activate_full_run(folder, run):
    for name in ("evaluation_model.pt", "deployed.pt", "metrics.json"):
        if not (run / name).is_file():
            raise FileNotFoundError(run / name)
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False, encoding="utf-8") as stream:
        stream.write(run.relative_to(folder).as_posix())
    Path(stream.name).replace(folder / "active_run.txt")


def build(arch, classes, pretrained=False):
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {arch}")
    model = getattr(models, arch)(weights="DEFAULT" if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, classes)
    return model


def predict_image(model, image, temperature):
    # Obtain gradients only for this request, without shared hooks or mutable state.
    with torch.enable_grad():
        fmap = model.features(INFERENCE(image).unsqueeze(0)).detach().requires_grad_(True)
        logits = model.classifier(model.avgpool(fmap).flatten(1))[0]
        probabilities = (logits / temperature).softmax(0)
        winner = int(probabilities.argmax())
        gradient, = torch.autograd.grad(logits[winner], fmap)
        heat = (gradient.mean((2, 3), keepdim=True) * fmap).sum(1).relu()[0].detach().numpy()
    preview = image.copy()
    preview.thumbnail((640, 480))
    if heat.max() <= 0:
        return probabilities.detach().numpy(), preview, None
    mask = Image.fromarray((255 * heat / heat.max()).astype("uint8")).resize(preview.size, Image.Resampling.BILINEAR)
    opacity = mask.point(lambda v: int(0.68 * v))
    overlay = Image.composite(Image.new("RGB", preview.size, "#ff3615"), preview, opacity)
    return probabilities.detach().numpy(), preview, overlay


def load_checkpoint(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build(checkpoint["architecture"], len(checkpoint["labels"]))
    model.load_state_dict(checkpoint["state"])
    return model.eval(), checkpoint["labels"], checkpoint["temperature"], checkpoint["threshold"]
