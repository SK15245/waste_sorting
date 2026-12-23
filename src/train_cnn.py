"""Train two ImageNet models on the existing group-aware RealWaste split."""
import paths
import argparse
import csv
import io
import json
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torchvision import transforms

from waste_cnn import ARCHITECTURES, INFERENCE, NORMALIZE, build


ROOT = paths.ROOT
AUGMENT = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.78, 1.0), ratio=(0.90, 1.1)),
    transforms.RandomHorizontalFlip(), transforms.RandomRotation(12),
    transforms.ColorJitter(0.16, 0.16, 0.12), transforms.ToTensor(), NORMALIZE,
])


def read_images(manifest, archive):
    with manifest.open(encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if r["domain"] == "RealWaste"]
    labels = sorted({r["label"] for r in rows})
    splits = {p: [] for p in ("train", "validation", "test")}
    with zipfile.ZipFile(archive) as z:
        for r in rows:
            with Image.open(io.BytesIO(z.read(r["path"]))) as source:
                img = ImageOps.exif_transpose(source).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            splits[r["split"]].append((img, labels.index(r["label"])))
    return splits, labels


@torch.no_grad()
def encode(trunk, data, transform, device, batch):
    encoded = []
    for i in range(0, len(data), batch):
        x = torch.stack([transform(img) for img, _ in data[i:i+batch]]).to(device)
        encoded.append(trunk(x).half().cpu())
    return torch.cat(encoded), torch.tensor([target for _, target in data])


def forward_tail(model, x):
    for block in list(model.features.children())[-2:]:
        x = block(x)
    return model.classifier(model.avgpool(x).flatten(1))


@torch.no_grad()
def logits_for(model, dataset, device, batch):
    model.eval()
    return torch.cat([forward_tail(model, chunk.to(device, dtype=torch.float32)).cpu()
                      for chunk in dataset[0].split(batch)])


def metric(y, logits):
    return float(f1_score(y.numpy(), logits.argmax(1).numpy(), average="macro"))


def fit(arch, data, labels, run, device, batch):
    started = time.perf_counter()
    model = build(arch, len(labels), pretrained=True).to(device).eval()
    model.requires_grad_(False)
    trunk = model.features[:-2].eval()
    # Cache only the frozen trunk. The two train views are never used for validation or test.
    print(f"\n[{arch}] Preparing features for original train images, augmented train images, and validation...", flush=True)
    train_x, train_y = encode(trunk, data["train"], INFERENCE, device, batch)
    aug_x, aug_y = encode(trunk, data["train"], AUGMENT, device, batch)
    x, y = torch.cat([train_x, aug_x]), torch.cat([train_y, aug_y])
    del train_x, aug_x
    val = encode(trunk, data["validation"], INFERENCE, device, batch)
    counts = torch.bincount(y)
    criterion = nn.CrossEntropyLoss(weight=(len(y) / (len(labels) * counts)).to(device))
    best_score, history = -1.0, []
    for stage, rate, epochs in [("head", 0.001, 4), ("last_blocks", 0.00025, 9)]:
        model.classifier.requires_grad_(True)
        if stage == "last_blocks":
            model.features[-2:].requires_grad_(True)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=rate)
        stale = 0
        for epoch in range(1, epochs + 1):
            model.eval()
            model.classifier.train()
            if stage == "last_blocks":
                model.features[-2:].train()
            loss_sum = torch.zeros((), device=device)
            for ids in torch.randperm(len(y)).split(batch):
                logits = forward_tail(model, x[ids].to(device, dtype=torch.float32))
                loss = criterion(logits, y[ids].to(device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_sum += loss.detach() * len(ids)
            evaluated = logits_for(model, val, device, batch)
            score = metric(val[1], evaluated)
            train_loss = float(loss_sum / len(y))
            history.append(dict(stage=stage, epoch=epoch, learning_rate=rate, train_loss=train_loss, validation_macro_f1=score))
            print(f"{arch:20} | {stage:12} | epoch {epoch:2}/{epochs} | lr {rate:g} | train loss {train_loss:.4f} | val Macro-F1 {score:.4f}", flush=True)
            if score > best_score:
                best_score, stale = score, 0
                best = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                stale += 1
            if stale >= 3:
                break
        model.load_state_dict(best)
    torch.save(best, run / f"{arch}.pt")
    return dict(validation_macro_f1=best_score, seconds=round(time.perf_counter()-started, 1), epochs=history)


def calibrate(logits, y):
    # Temperature and confidence policy are chosen on validation only.
    temperatures = [float(t) for t in np.geomspace(.45, 3.0, 80)]
    temp = min(temperatures, key=lambda t: float(nn.functional.cross_entropy(logits/t, y)))
    confidence, predicted = (logits/temp).softmax(1).max(1)
    for threshold in np.arange(.40, 1, .01):
        mask = confidence >= threshold
        if mask.sum() >= 30 and float((predicted[mask] == y[mask]).float().mean()) >= .90:
            return temp, float(threshold)
    return temp, 1.01


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--realwaste", type=Path, default=paths.REALWASTE_ZIP)
    parser.add_argument("--results", type=Path, default=paths.RESULTS)
    parser.add_argument("--batch", type=int, default=48)
    args = parser.parse_args()
    torch.set_num_threads(3)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.hub.set_dir(str(ROOT / ".cache" / "torch"))
    print(f"Training on {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}", flush=True)
    data, labels = read_images(paths.MANIFEST, args.realwaste)
    print("RealWaste:", ", ".join(f"{p}={len(images)}" for p, images in data.items()), f"| classes={len(labels)} | batch={args.batch}", flush=True)
    print("Stage 1: classifier only. Stage 2: classifier + last two feature blocks.", flush=True)
    run = args.results / "cnn_runs" / time.strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True)
    scores = {}
    for arch in ARCHITECTURES:
        scores[arch] = fit(arch, data, labels, run, device, args.batch)
        (run / "training.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    winner = max(scores, key=lambda key: scores[key]["validation_macro_f1"])
    model = build(winner, len(labels)).to(device).eval()
    state = torch.load(run / f"{winner}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    validation = encode(model.features[:-2], data["validation"], INFERENCE, device, args.batch)
    temp, threshold = calibrate(logits_for(model, validation, device, args.batch), validation[1])
    test = encode(model.features[:-2], data["test"], INFERENCE, device, args.batch)
    logits = logits_for(model, test, device, args.batch)
    confidence, predictions = (logits/temp).softmax(1).max(1)
    accepted = confidence >= threshold
    report = dict(winner=winner, classes=labels, test_count=len(predictions),
                  validation_macro_f1=scores[winner]["validation_macro_f1"],
                  macro_f1=metric(test[1], logits), accuracy=accuracy_score(test[1], predictions),
                  temperature=temp, threshold=threshold, accepted=int(accepted.sum()),
                  accepted_accuracy=float((predictions[accepted]==test[1][accepted]).float().mean()) if accepted.any() else None,
                  confusion_matrix=confusion_matrix(test[1],predictions).tolist())
    (run / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp = run / "selected.pt"
    torch.save(dict(architecture=winner, labels=labels, state=state, temperature=temp, threshold=threshold), tmp)
    paths.MODELS.mkdir(parents=True, exist_ok=True)
    tmp.replace(paths.CNN_MODEL)
    print(f"Selected {winner}; test Macro-F1={report['macro_f1']:.4f}; threshold={threshold:.2f}", flush=True)
    from plot_training import plot
    plot(run)
    print(f"Training curves: {run / 'training_curves.png'}", flush=True)


if __name__ == "__main__":
    main()
