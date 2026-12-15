"""Analyze both ML10 archives and fit the classical SVM baseline on CPU."""
import argparse
import csv
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.fft import dctn
from sklearn.manifold import TSNE
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.feature import hog, local_binary_pattern
from threadpoolctl import threadpool_limits

from paths import MANIFEST, REALWASTE_ZIP, RESULTS, SVM_MODEL, TRASHNET_ZIP

COMMON = ["cardboard", "glass", "metal", "paper", "plastic"]
PARTS = ["train", "validation", "test"]
SEED = 42


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def histogram(values, bins, upper):
    counts = np.histogram(values, bins=bins, range=(0, upper))[0]
    return counts / counts.sum()


def features(image):
    small = image.resize((96, 96), Image.Resampling.BILINEAR)
    hsv = np.asarray(small.convert("HSV"))
    gray = np.asarray(small.convert("L"))
    color = [histogram(channel, 16, 256) for channel in hsv.transpose(2, 0, 1)]
    joint = np.histogramdd(hsv.reshape(-1, 3), bins=(8, 4, 4), range=((0, 256),) * 3)[0]
    shape = hog(gray, orientations=9, pixels_per_cell=(24, 24), cells_per_block=(2, 2))
    texture = local_binary_pattern(gray, 8, 1, method="uniform")
    return np.concatenate([*color, joint.ravel() / joint.sum(), shape, histogram(texture, 10, 10)])


def phash(image):
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low = dctn(np.asarray(gray, dtype=float), type=2)[:8, :8]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def scan(archives, output):
    rows, vectors, errors = [], [], []
    rng = np.random.default_rng(SEED)
    for domain, archive in archives.items():
        with zipfile.ZipFile(archive) as source:
            files = sorted(p for p in source.namelist() if p.lower().endswith((".jpg", ".jpeg", ".png"))
                           and "__MACOSX" not in p and not PurePosixPath(p).name.startswith("._"))
            by_label = defaultdict(list)
            for path in files:
                by_label[PurePosixPath(path).parent.name.lower()].append(path)
            labels = sorted(by_label)
            page = Image.new("RGB", (1050, 105 * len(labels)), "white")
            draw = ImageDraw.Draw(page)
            positions = {}
            for line, label in enumerate(labels):
                draw.text((4, 105 * line), label, fill="black")
                samples = rng.choice(by_label[label], min(10, len(by_label[label])), replace=False)
                positions.update({p: (col * 105, line * 105 + 18) for col, p in enumerate(samples)})
            for p in files:
                try:
                    with Image.open(io.BytesIO(source.read(p))) as raw:
                        img = ImageOps.exif_transpose(raw).convert("RGB")
                except (OSError, ValueError, zipfile.BadZipFile) as exc:
                    errors.append(dict(domain=domain, path=p, error=str(exc)))
                    continue
                thumb = img.resize((96, 96), Image.Resampling.BOX)
                rgb = np.asarray(thumb).mean(axis=(0, 1))
                rows.append(dict(domain=domain, path=p, label=PurePosixPath(p).parent.name.lower(),
                                 width=img.width, height=img.height, brightness=round(float(np.asarray(thumb.convert("L")).mean()), 2),
                                 red=round(rgb[0], 2), green=round(rgb[1], 2), blue=round(rgb[2], 2),
                                 phash=f"{phash(img):016x}"))
                vectors.append(features(img))
                if p in positions:
                    page.paste(ImageOps.contain(img, (101, 83)), positions[p])
            page.save(output / f"samples_{domain}.jpg", quality=87)
    (output / "decode_errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows, np.asarray(vectors, dtype=np.float32)


def split_groups(rows, output):
    hashes = np.array([int(r["phash"], 16) for r in rows], dtype=np.uint64)
    parents = list(range(len(rows)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    pairs = []
    for i, value in enumerate(hashes):
        distance = np.bitwise_count(hashes[:i] ^ value)
        for other in np.flatnonzero(distance <= 5):
            j = int(other)
            parents[root(i)] = root(j)
            pairs.append(dict(image_a=rows[j]["path"], image_b=rows[i]["path"], distance=int(distance[j])))
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    sizes = Counter((r["domain"], r["label"]) for r in rows)
    ratios = np.array([0.70, 0.15, 0.15])
    remaining = {key: total * ratios for key, total in sizes.items()}
    order = list(groups.items())
    np.random.default_rng(SEED).shuffle(order)
    order.sort(key=lambda item: -len(item[1]))
    for group, indices in order:
        counts = Counter((rows[i]["domain"], rows[i]["label"]) for i in indices)
        gain = sum(n * (2 * remaining[key] - n) / sizes[key] for key, n in counts.items())
        part = int(np.argmax(gain))
        for key, n in counts.items():
            remaining[key][part] -= n
        for i in indices:
            rows[i].update(group=group, split=PARTS[part])
    with (output / "near_duplicates.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image_a", "image_b", "distance"])
        writer.writeheader()
        writer.writerows(pairs)
    table(MANIFEST, rows)
    for key in sorted(sizes):
        subset = [r for r in rows if (r["domain"], r["label"]) == key]
        assert {r["split"] for r in subset} == set(PARTS), key
    return pairs


def summarize(rows, output):
    stats = []
    for domain in sorted({r["domain"] for r in rows}):
        for label in ["ALL"] + sorted({r["label"] for r in rows if r["domain"] == domain}):
            subset = [r for r in rows if r["domain"] == domain and label in ("ALL", r["label"])]
            sizes = Counter(f"{r['width']}x{r['height']}" for r in subset)
            stats.append(dict(domain=domain, label=label, total=len(subset), dimensions=json.dumps(sizes),
                              **{p: sum(r["split"] == p for r in subset) for p in PARTS},
                              **{k: round(float(np.mean([r[k] for r in subset])), 2) for k in ["brightness", "red", "green", "blue"]}))
    table(output / "image_stats.csv", stats)


def review_pairs(rows, pairs, archives, output):
    if not pairs:
        return
    # Include both close matches and candidates near the threshold.
    ordered = sorted(pairs, key=lambda p: int(p["distance"]))
    indices = np.linspace(0, len(ordered) - 1, min(12, len(ordered)), dtype=int)
    lookup = {r["path"]: r for r in rows}
    page = Image.new("RGB", (780, ((len(indices) + 2) // 3) * 148), "white")
    draw = ImageDraw.Draw(page)
    for tile, index in enumerate(indices):
        pair = ordered[index]
        left, top = tile % 3 * 260, tile // 3 * 148
        for col, field in enumerate(["image_a", "image_b"]):
            row = lookup[pair[field]]
            with zipfile.ZipFile(archives[row["domain"]]) as source:
                with Image.open(io.BytesIO(source.read(row["path"]))) as image:
                    thumbnail = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), (125, 106))
                    page.paste(thumbnail, (left + col * 129, top))
            draw.text((left + col * 129, top + 108), row["label"], fill="black")
        draw.text((left, top + 124), f"Pair {index + 1} | Hamming {pair['distance']}", fill="black")
    page.save(output / "near_duplicate_samples.jpg", quality=88)


def embedding(rows, x, output):
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(8, 5))
    selections, names = [], []
    for domain in ["RealWaste", "TrashNet"]:
        for label in COMMON:
            idx = [i for i,r in enumerate(rows) if (r["domain"], r["label"], r["split"]) == (domain, label, "train")]
            selected = rng.choice(idx, min(80, len(idx)), replace=False)
            selections.extend(selected)
            names.extend([domain] * len(selected))
    scaled = StandardScaler().fit_transform(x[selections])
    coords = TSNE(n_components=2, random_state=SEED, init="pca", perplexity=30).fit_transform(scaled)
    for domain in ["RealWaste", "TrashNet"]:
        points = coords[np.array(names) == domain]
        ax.scatter(*points.T, s=13, alpha=.65, label=domain)
    ax.set(title="t-SNE của đặc trưng HSV, HOG và LBP trên 5 lớp chung", xlabel="t-SNE 1", ylabel="t-SNE 2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "tsne.png", dpi=140)
    plt.close(fig)


def evaluate(rows, x, output):
    domains = np.array([r["domain"] for r in rows])
    parts = np.array([r["split"] for r in rows])
    y = np.array([r["label"] for r in rows])
    results = []
    for source, shared in [("RealWaste", False), ("RealWaste", True), ("TrashNet", True)]:
        keep = np.isin(y, COMMON) if shared else np.ones(len(y), dtype=bool)
        train = (domains == source) & (parts == "train") & keep
        val = (domains == source) & (parts == "validation") & keep
        classes = sorted(set(y[train]))
        best_score = -1
        for cost in [1, 10]:
            model = make_pipeline(StandardScaler(), SVC(C=cost, class_weight="balanced", cache_size=350))
            model.fit(x[train], y[train])
            score = f1_score(y[val], model.predict(x[val]), average="macro")
            if score > best_score:
                best, best_score, best_cost = model, score, cost
        if not shared:
            joblib.dump(best, SVM_MODEL, compress=3)
        for target in (["RealWaste", "TrashNet"] if shared else [source]):
            test = (domains == target) & (parts == "test") & keep
            pred = best.predict(x[test])
            results.append(dict(source=source, target=target, classes=len(classes), train=int(train.sum()),
                                validation=int(val.sum()), test=int(test.sum()), C=best_cost,
                                validation_macro_f1=round(best_score, 4),
                                macro_f1=round(f1_score(y[test], pred, labels=classes, average="macro"), 4),
                                accuracy=round(accuracy_score(y[test], pred), 4)))
            if not shared:
                fig, ax = plt.subplots(figsize=(9, 7))
                ConfusionMatrixDisplay.from_predictions(y[test], pred, labels=classes, ax=ax, xticks_rotation=55, cmap="Blues", colorbar=False)
                ax.set(title="RealWaste · SVM · Tập kiểm thử", xlabel="Dự đoán", ylabel="Nhãn thực")
                fig.tight_layout()
                fig.savefig(output / "confusion.png", dpi=140)
                plt.close(fig)
    table(output / "metrics.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--realwaste", type=Path, default=REALWASTE_ZIP)
    parser.add_argument("--trashnet", type=Path, default=TRASHNET_ZIP)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    for folder in (args.output, MANIFEST.parent, SVM_MODEL.parent):
        folder.mkdir(parents=True, exist_ok=True)
    archives = {"RealWaste": args.realwaste, "TrashNet": args.trashnet}
    rows, x = scan(archives, args.output)
    pairs = split_groups(rows, args.output)
    review_pairs(rows, pairs, archives, args.output)
    summarize(rows, args.output)
    print(f"{len(rows)} images, {len(pairs)} candidate pairs", flush=True)
    with threadpool_limits(limits=2):
        embedding(rows, x, args.output)
        evaluate(rows, x, args.output)


if __name__ == "__main__":
    main()
