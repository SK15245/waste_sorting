"""Fine-tune a saved RealWaste classifier and compare it on the original validation split."""
import argparse
import csv
import io
import json
import random
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from train_cnn import AUGMENT, calibrate, encode, forward_tail, logits_for, metric
from paths import CNN_MODEL, MANIFEST, REALWASTE_ZIP, RESULTS
from waste_cnn import INFERENCE, build




def read_split(rows, archive, split, labels):
    images = []
    for row in rows:
        if row["domain"] == "RealWaste" and row["split"] == split:
            with Image.open(io.BytesIO(archive.read(row["path"]))) as image:
                image = ImageOps.exif_transpose(image).convert("RGB").resize(
                    (224, 224), Image.Resampling.BILINEAR
                )
            images.append((image, labels.index(row["label"])))
    if not images:
        raise ValueError(f"Missing RealWaste split: {split}")
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CNN_MODEL)
    parser.add_argument("--realwaste", type=Path, default=REALWASTE_ZIP)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(3)
    random.seed(43)
    np.random.seed(43)
    torch.manual_seed(43)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    labels = checkpoint["labels"]
    model = build(checkpoint["architecture"], len(labels)).to(device)
    model.load_state_dict(checkpoint["state"])
    model.eval().requires_grad_(False)
    print(f"Loaded {args.checkpoint} | {checkpoint['architecture']} | "
          f"{torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU'}", flush=True)
    parent = RESULTS / "continuations"
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    print(f"Run: {run}", flush=True)
    with MANIFEST.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    with zipfile.ZipFile(args.realwaste) as archive:
        train = read_split(rows, archive, "train", labels)
        validation = read_split(rows, archive, "validation", labels)
    batch = 48
    rate = 0.00005
    trunk = model.features[:-2].eval()
    val = encode(trunk, validation, INFERENCE, device, batch)
    initial = metric(val[1], logits_for(model, val, device, batch))
    print(f"Train: {len(train)} | validation: {len(validation)} | starting val Macro-F1: {initial:.4f}", flush=True)
    regular, targets = encode(trunk, train, INFERENCE, device, batch)
    augmented, _ = encode(trunk, train, AUGMENT, device, batch)
    features = torch.cat([regular, augmented])
    del regular, augmented
    targets = targets.repeat(2)
    counts = torch.bincount(targets, minlength=len(labels))
    if (counts == 0).any():
        raise ValueError("Training split is missing a checkpoint class")
    criterion = nn.CrossEntropyLoss(weight=(len(targets) / (len(labels) * counts)).to(device))
    model.classifier.requires_grad_(True)
    model.features[-2:].requires_grad_(True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=rate)
    best, best_epoch = initial, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.eval()
        model.features[-2:].train()
        model.classifier.train()
        total = torch.zeros((), device=device)
        for indices in torch.randperm(len(targets)).split(batch):
            logits = forward_tail(model, features[indices].to(device, dtype=torch.float32))
            loss = criterion(logits, targets[indices].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(indices)
        val_logits = logits_for(model, val, device, batch)
        score = metric(val[1], val_logits)
        train_loss = float(total / len(targets))
        history.append(dict(epoch=epoch, train_loss=train_loss, validation_macro_f1=score))
        print(f"Epoch {epoch}/{args.epochs} | loss {train_loss:.4f} | val Macro-F1 {score:.4f}", flush=True)
        if score > best:
            best, best_epoch = score, epoch
            temp, threshold = calibrate(val_logits, val[1])
            candidate = dict(architecture=checkpoint["architecture"], labels=labels, state=model.state_dict(),
                             temperature=temp, threshold=threshold)
            torch.save(candidate, run / "candidate.tmp")
            (run / "candidate.tmp").replace(run / "candidate.pt")
        summary = dict(source=str(args.checkpoint.resolve()), architecture=checkpoint["architecture"],
                       learning_rate=rate, batch_size=batch, seed=43, initial_validation_macro_f1=initial,
                       best_validation_macro_f1=best, best_epoch=best_epoch, epochs=history)
        (run / "training.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if epoch - best_epoch >= 3:
            print("Early stopping: 3 epochs without validation improvement.", flush=True)
            break
    print(f"Best epoch: {best_epoch} | val Macro-F1 {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
