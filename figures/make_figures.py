"""Generate figures for the CVPR assignment paper."""
from pathlib import Path

import matplotlib
matplotlib.use("Pdf")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def barplot(path, labels, values, colors, chance=50.0, ylim=(0, 100), ylabel="Accuracy (%)"):
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.6)
    ax.axhline(chance, color="0.35", linestyle="--", linewidth=1.0, label=f"chance ({chance:g}%)")
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.tick_params(axis="x", labelsize=9)
    ax.tick_params(axis="y", labelsize=9)
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


barplot(
    ROOT / "decoding_accuracy.pdf",
    ["Cereal/\nMilk", "Lemon/\nLime", "Carrot/\nCucumber", "Chips/\nTeapot"],
    [93.75, 68.75, 37.5, 40.625],
    ["#4C78A8", "#F2A93B", "#C44E52", "#C44E52"],
    chance=50.0,
)

barplot(
    ROOT / "session_control.pdf",
    ["Same-session\ntraining", "Cross-session\ntraining", "Historical\nfull model"],
    [29.17, 58.33, 45.83],
    ["#C44E52", "#4C78A8", "#8C8C8C"],
    chance=50.0,
)

barplot(
    ROOT / "execution_gap.pdf",
    ["Interface\nselection", "Closed-loop\nstrict cabinet", "Fresh-scene\nallocation"],
    [13.76, 0.0, -0.0635],
    ["#4C78A8", "#C44E52", "#C44E52"],
    chance=0.0,
    ylim=(-2, 15),
    ylabel="Reported gain (percentage points)",
)

print("wrote decoding_accuracy.pdf, session_control.pdf, execution_gap.pdf")
