from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def add_box(ax, x, y, w, h, title, body, facecolor):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.0,
        edgecolor="#5f6871",
        facecolor=facecolor,
    )
    ax.add_patch(patch)
    ax.text(x + 0.018, y + h - 0.045, title, ha="left", va="top", fontsize=9.5, fontweight="bold", color="#24313d")
    ax.text(x + 0.018, y + h - 0.105, body, ha="left", va="top", fontsize=8.3, color="#33414d", linespacing=1.22)


def add_arrow(ax, xy1, xy2):
    ax.add_patch(
        FancyArrowPatch(
            xy1,
            xy2,
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=1.3,
            color="#6c7884",
            shrinkA=2,
            shrinkB=2,
        )
    )


def main():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
        }
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    add_box(
        ax,
        0.04,
        0.56,
        0.16,
        0.22,
        "Public spatial data",
        "OSM roads and facilities\nOSM water features\nWorldPop 2020 population",
        "#edf3f7",
    )
    add_box(
        ax,
        0.33,
        0.56,
        0.16,
        0.22,
        "Preprocessing",
        "89 demand cells\n80 candidate sites\nRoad-network distance matrix",
        "#eef6ea",
    )
    add_box(
        ax,
        0.62,
        0.56,
        0.16,
        0.22,
        "Optimization",
        "2-layer GAT embeddings\nGAT-guided NSGA-II\nGreedy, p-median,\nplain NSGA-II",
        "#f8efe6",
    )
    add_box(
        ax,
        0.17,
        0.18,
        0.20,
        0.22,
        "Evaluation",
        "Coverage\nMean distance\nAccessibility inequality\nKnee-solution comparison",
        "#f3edf8",
    )
    add_box(
        ax,
        0.52,
        0.18,
        0.25,
        0.22,
        "Interpretation and explanation",
        "SHAP and local explanation\nAccessibility maps\nCandidate-site profiles\nNo counterfactual module",
        "#f8f3df",
    )

    add_arrow(ax, (0.20, 0.67), (0.33, 0.67))
    add_arrow(ax, (0.49, 0.67), (0.62, 0.67))
    add_arrow(ax, (0.70, 0.56), (0.67, 0.40))
    add_arrow(ax, (0.52, 0.29), (0.37, 0.29))
    add_arrow(ax, (0.27, 0.40), (0.27, 0.56))

    ax.text(
        0.5,
        0.94,
        "Figure 1. Public-data rerun workflow used for the revised manuscript",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#1d2a35",
    )
    ax.text(
        0.5,
        0.08,
        "Public-data rerun focused on measurable optimization trade-offs and surrogate explanations.",
        ha="center",
        va="center",
        fontsize=9.3,
        color="#465360",
    )

    stem = "F2_public_rerun_fig1_schematic_2026-07-18"
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.svg", bbox_inches="tight")


if __name__ == "__main__":
    main()
