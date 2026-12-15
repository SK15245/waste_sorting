"""Vẽ loss và Macro-F1 từng epoch từ lịch sử train thật."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot(run):
    histories = json.loads((run / "training.json").read_text(encoding="utf-8"))
    names = {"mobilenet_v3_small": "MobileNetV3-Small", "efficientnet_b0": "EfficientNet-B0"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for (key, info), color in zip(histories.items(), ["#007883", "#ae4d17"]):
        history = info["epochs"]
        for ax, metric in zip(axes, ["train_loss", "validation_macro_f1"]):
            epochs = list(range(1, len(history) + 1))
            ax.plot(epochs, [row[metric] for row in history], color=color, marker="o", ms=4, label=names[key])
            start = next(i for i, row in enumerate(history) if row["stage"] == "last_blocks")
            ax.scatter(epochs[start], history[start][metric], s=95, facecolors="none", edgecolors=color, zorder=3)
    for ax, title in zip(axes, ["Loss trên tập train", "Macro-F1 trên tập validation"]):
        ax.set(title=title, xlabel="Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=.24)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("ML10 · Vòng tròn rỗng đánh dấu lúc bắt đầu tinh chỉnh các khối cuối", fontsize=13)
    fig.savefig(run / "training_curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    plot(parser.parse_args().run)
