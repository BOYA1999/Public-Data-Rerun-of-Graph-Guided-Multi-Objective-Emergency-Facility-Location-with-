from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.cm import ScalarMappable
import run_public_rerun as rerun


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "artifacts"
RUNS = sorted(RUN_ROOT.glob("run_*"))
if not RUNS:
    raise RuntimeError("No artifacts/run_* directory found. Run src/run_public_rerun.py first.")
RUN_DIR = RUNS[-1]
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
STYLE = None
DISTANCE_CMAP = LinearSegmentedColormap.from_list(
    "distance_muted",
    ["#eff3b2", "#b7ddb1", "#6cc4bd", "#2c91bf", "#253494"],
)
DELTA_CMAP = LinearSegmentedColormap.from_list(
    "delta_muted",
    ["#2166ac", "#8bbbd3", "#d8d4c8", "#e89a7a", "#a50026"],
)
DELTA_BIN_COLORS = ["#2f6f9f", "#9fc5d7", "#d7d1c2", "#e8a184", "#b2182b"]
DELTA_BIN_LABELS = [
    "GAT worse >3 km",
    "GAT worse 1-3 km",
    "Similar +/-1 km",
    "GAT better 1-3 km",
    "GAT better >3 km",
]


def load_inputs():
    summary = json.loads((RUN_DIR / "run_summary.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(RUN_DIR / "baseline_metrics.csv")
    shap_df = pd.read_csv(RUN_DIR / "shap_importance.csv")
    lime_df = pd.read_csv(RUN_DIR / "local_linear_explanation.csv")
    demand = gpd.read_file(RUN_DIR / "demand_cells.geojson")
    candidates = gpd.read_file(RUN_DIR / "candidate_sites.geojson")
    distance_matrix = np.load(RUN_DIR / "distance_matrix_km.npy")
    return summary, metrics, shap_df, lime_df, demand, candidates, distance_matrix


def apply_style():
    plt.style.use("default")
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "#fcfcfb",
            "figure.facecolor": "white",
            "grid.color": "#d9dee4",
            "grid.alpha": 0.45,
            "axes.grid": False,
        }
    )


def human_feature_name(name: str) -> str:
    mapping = {
        "mean_support_pop": "Support population",
        "mean_degree": "Road-node degree",
        "mean_center_distance": "Distance to center",
        "mean_water_distance": "Distance to water",
        "dispersion_km": "Spatial dispersion",
    }
    return mapping.get(name, name)


def save_figure(fig, stem: str):
    png = OUT_DIR / f"{stem}.png"
    pdf = OUT_DIR / f"{stem}.pdf"
    svg = OUT_DIR / f"{stem}.svg"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    return png, pdf, svg


def prepare_method_context(summary, demand, candidates, distance_matrix):
    cfg = summary["config"]
    weights = demand["population"].to_numpy(dtype=float)
    k = int(cfg["n_facilities"])
    threshold = float(cfg["service_distance_km"])
    greedy_idx = rerun.greedy_selection(distance_matrix, weights, k, threshold)
    pmedian_idx = rerun.solve_pmedian(distance_matrix, weights, k)
    gat_idx = summary["best_guided_selected_indices"]

    demand_proj = demand.to_crs(32649).copy()
    candidates_proj = candidates.to_crs(32649).copy()
    center_point = demand_proj.geometry.union_all().centroid
    demand_proj["center_distance_km"] = (
        demand_proj.geometry.centroid.distance(center_point) / 1000.0
    )
    candidates_proj["center_distance_km"] = (
        candidates_proj.geometry.distance(center_point) / 1000.0
    )
    return {
        "weights": weights,
        "k": k,
        "threshold": threshold,
        "greedy_idx": greedy_idx,
        "pmedian_idx": pmedian_idx,
        "gat_idx": gat_idx,
        "demand_proj": demand_proj,
        "candidates_proj": candidates_proj,
    }


def nearest_distance_series(distance_matrix, selected_idx):
    return np.min(distance_matrix[:, selected_idx], axis=1)


def add_panel_label(ax, label: str):
    ax.text(
        -0.13,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left",
    )


def draw_map(summary, demand, candidates):
    fig, ax = plt.subplots(figsize=(6.6, 4.9))
    guided_idx = summary["best_guided_selected_indices"]
    demand = demand.to_crs(4326)
    candidates = candidates.to_crs(4326)
    selected = candidates.iloc[guided_idx].copy()
    others = candidates.drop(index=guided_idx)

    demand_plot = demand.plot(
        column="population",
        ax=ax,
        cmap="YlGnBu",
        linewidth=0.25,
        edgecolor="#f5f5f5",
        alpha=0.92,
        legend=True,
        legend_kwds={"label": "Population per 4-km cell", "shrink": 0.72},
    )
    others.plot(ax=ax, color="#88929d", markersize=10, alpha=0.35, linewidth=0)
    selected.plot(ax=ax, color="#b65f4b", markersize=38, marker="^", edgecolor="white", linewidth=0.5)
    ax.set_title("Study window and selected GAT-NSGA-II sites")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(False)
    legend_handles = [
        Patch(facecolor="#7cb7d4", edgecolor="none", label="Demand cells"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#88929d", markersize=5, alpha=0.45, label="Candidate sites"),
        Line2D([0], [0], marker="^", color="white", markerfacecolor="#b65f4b", markersize=7, label="Selected GAT sites"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", frameon=True)
    fig.tight_layout()
    return fig


def draw_pareto(summary, metrics):
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    run_metrics = summary["best_methods"]
    # Guided front is not stored explicitly; use method points and guided best highlight.
    # This figure focuses on the final method trade-offs from the rerun.
    points = metrics.copy()
    points["equity_score"] = 1.0 - points["gini"]
    palette = {
        "Random-best": "#a8a29e",
        "Greedy": "#c98c2c",
        "p-median": "#5d7fa3",
        "NSGA-II": "#1f5c91",
        "GAT-NSGA-II": "#b65f4b",
    }
    ax.scatter(points["coverage"], points["gini"], s=56, c=points["method"].map(palette), zorder=3)
    for _, row in points.iterrows():
        dx = 0.004
        dy = 0.004 if row["method"] != "NSGA-II" else -0.006
        ax.text(row["coverage"] + dx, row["gini"] + dy, row["method"], fontsize=8, color=palette[row["method"]])
    ax.plot(
        [points.loc[points["method"] == "NSGA-II", "coverage"].iloc[0], points.loc[points["method"] == "GAT-NSGA-II", "coverage"].iloc[0]],
        [points.loc[points["method"] == "NSGA-II", "gini"].iloc[0], points.loc[points["method"] == "GAT-NSGA-II", "gini"].iloc[0]],
        color="#c8ccd1",
        linewidth=1.0,
        zorder=1,
    )
    ax.annotate(
        "Shorter distance,\nnot a clean win",
        xy=(
            points.loc[points["method"] == "GAT-NSGA-II", "coverage"].iloc[0],
            points.loc[points["method"] == "GAT-NSGA-II", "gini"].iloc[0],
        ),
        xytext=(0.642, 0.338),
        textcoords="data",
        fontsize=7.5,
        arrowprops={"arrowstyle": "-", "color": "#7a7a7a", "lw": 0.8},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#d4d4d4"},
    )
    ax.set_title("Coverage-equity trade-off")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Gini (lower is better)")
    ax.set_xlim(0.63, 0.77)
    ax.set_ylim(0.21, 0.35)
    ax.grid(axis="both", alpha=0.15)
    fig.tight_layout()
    return fig


def draw_baseline_comparison(metrics):
    order = ["Random-best", "Greedy", "p-median", "NSGA-II", "GAT-NSGA-II"]
    metrics = metrics.set_index("method").loc[order].reset_index()
    palette = {
        "Random-best": "#b9b3ac",
        "Greedy": "#c98c2c",
        "p-median": "#6487a8",
        "NSGA-II": "#1f5c91",
        "GAT-NSGA-II": "#b65f4b",
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 3.0), sharey=True)
    specs = [
        ("coverage", "Coverage", True),
        ("gini", "Gini", False),
        ("mean_distance", "Mean distance (km)", False),
    ]
    y = np.arange(len(metrics))
    for ax, (col, title, higher_better) in zip(axes, specs):
        vals = metrics[col].to_numpy()
        ax.hlines(y, np.min(vals), vals, color="#d9dcdf", linewidth=1.3)
        ax.scatter(vals, y, s=48, c=metrics["method"].map(palette), zorder=3)
        ax.set_title(title)
        ax.set_yticks(y)
        ax.set_yticklabels(metrics["method"] if ax is axes[0] else [])
        if ax is axes[0]:
            ax.tick_params(axis="y", pad=6)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.15)
        pad = 0.02 if col != "mean_distance" else 0.12
        ax.set_xlim(vals.min() - pad, vals.max() + pad)
        best_idx = int(np.argmax(vals) if higher_better else np.argmin(vals))
        ax.scatter(vals[best_idx], y[best_idx], s=82, facecolors="none", edgecolors="#303030", linewidth=0.9, zorder=4)
    fig.suptitle("Method comparison", y=0.98, fontsize=10)
    fig.subplots_adjust(left=0.22, right=0.99, top=0.80, bottom=0.16, wspace=0.12)
    return fig


def draw_shap(shap_df):
    shap_df = shap_df.copy()
    shap_df["label"] = shap_df["feature"].map(human_feature_name)
    shap_df = shap_df.sort_values("mean_abs_shap", ascending=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.barh(shap_df["label"], shap_df["mean_abs_shap"], color="#6f95b3")
    ax.set_title("Global surrogate feature influence")
    ax.set_xlabel("Mean |SHAP|")
    ax.grid(axis="x", alpha=0.15)
    fig.tight_layout()
    return fig


def draw_local_explanation(lime_df):
    lime_df = lime_df.copy()
    lime_df["label"] = lime_df["feature"].map(human_feature_name)
    lime_df = lime_df.sort_values("coefficient")
    colors = ["#8d9aa5" if v < 0 else "#b65f4b" for v in lime_df["coefficient"]]
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.axvline(0, color="#444444", linewidth=0.8)
    ax.barh(lime_df["label"], lime_df["coefficient"], color=colors)
    ax.set_title("Local linear explanation for the selected GAT site set")
    ax.set_xlabel("Coefficient sign and magnitude")
    ax.grid(axis="x", alpha=0.15)
    fig.tight_layout()
    return fig


def plot_map_panel(ax, summary, demand, candidates):
    guided_idx = summary["best_guided_selected_indices"]
    demand = demand.to_crs(4326)
    candidates = candidates.to_crs(4326)
    selected = candidates.iloc[guided_idx].copy()
    others = candidates.drop(index=guided_idx)
    demand.plot(
        column="population",
        ax=ax,
        cmap="YlGnBu",
        linewidth=0.22,
        edgecolor="#f4f4f4",
        alpha=0.95,
        legend=False,
    )
    others.plot(ax=ax, color="#9aa3aa", markersize=9, alpha=0.38, linewidth=0)
    selected.plot(ax=ax, color="#b65f4b", markersize=34, marker="^", edgecolor="white", linewidth=0.45)
    ax.set_title("Study window and selected sites")
    ax.set_xlabel("")
    ax.set_ylabel("Lat")
    ax.grid(False)
    legend_handles = [
        Patch(facecolor="#7cb7d4", edgecolor="none", label="Demand cells"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#9aa3aa", markersize=4.5, alpha=0.5, label="Candidates"),
        Line2D([0], [0], marker="^", color="white", markerfacecolor="#b65f4b", markersize=6.5, label="Selected GAT"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", frameon=True)


def plot_pareto_panel(ax, metrics):
    points = metrics.copy()
    palette = {
        "Random-best": "#b9b3ac",
        "Greedy": "#c98c2c",
        "p-median": "#6487a8",
        "NSGA-II": "#1f5c91",
        "GAT-NSGA-II": "#b65f4b",
    }
    ax.scatter(points["coverage"], points["gini"], s=50, c=points["method"].map(palette), zorder=3)
    for _, row in points.iterrows():
        dx = 0.004
        dy = 0.004 if row["method"] != "NSGA-II" else -0.006
        ax.text(row["coverage"] + dx, row["gini"] + dy, row["method"], fontsize=8, color=palette[row["method"]])
    ax.plot(
        [points.loc[points["method"] == "NSGA-II", "coverage"].iloc[0], points.loc[points["method"] == "GAT-NSGA-II", "coverage"].iloc[0]],
        [points.loc[points["method"] == "NSGA-II", "gini"].iloc[0], points.loc[points["method"] == "GAT-NSGA-II", "gini"].iloc[0]],
        color="#c8ccd1",
        linewidth=1.0,
        zorder=1,
    )
    ax.annotate(
        "Shorter distance,\nnot a clean win",
        xy=(
            points.loc[points["method"] == "GAT-NSGA-II", "coverage"].iloc[0],
            points.loc[points["method"] == "GAT-NSGA-II", "gini"].iloc[0],
        ),
        xytext=(0.642, 0.338),
        textcoords="data",
        fontsize=7.5,
        arrowprops={"arrowstyle": "-", "color": "#7a7a7a", "lw": 0.8},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#d4d4d4"},
    )
    ax.set_title("Coverage-equity trade-off")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Gini")
    ax.set_xlim(0.63, 0.77)
    ax.set_ylim(0.21, 0.35)
    ax.grid(axis="both", alpha=0.15)


def plot_metric_panel(ax, metrics, metric, title, higher_better):
    order = ["Random-best", "Greedy", "p-median", "NSGA-II", "GAT-NSGA-II"]
    metrics = metrics.set_index("method").loc[order].reset_index()
    palette = {
        "Random-best": "#b9b3ac",
        "Greedy": "#c98c2c",
        "p-median": "#6487a8",
        "NSGA-II": "#1f5c91",
        "GAT-NSGA-II": "#b65f4b",
    }
    y = np.arange(len(metrics))
    vals = metrics[metric].to_numpy()
    ax.hlines(y, np.min(vals), vals, color="#d9dcdf", linewidth=1.2)
    ax.scatter(vals, y, s=46, c=metrics["method"].map(palette), zorder=3)
    best_idx = int(np.argmax(vals) if higher_better else np.argmin(vals))
    ax.scatter(vals[best_idx], y[best_idx], s=80, facecolors="none", edgecolors="#303030", linewidth=0.9, zorder=4)
    ax.set_title(title)
    ax.set_yticks(y)
    ax.set_yticklabels(metrics["method"])
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.15)


def plot_utility_panel(ax, metrics):
    order = ["Random-best", "Greedy", "p-median", "NSGA-II", "GAT-NSGA-II"]
    metrics = metrics.set_index("method").loc[order].reset_index()
    utility = metrics["coverage"] - 0.15 * metrics["mean_distance"] - metrics["gini"]
    palette = ["#b9b3ac", "#c98c2c", "#6487a8", "#1f5c91", "#b65f4b"]
    y = np.arange(len(metrics))
    ax.barh(y, utility, color=palette, height=0.55)
    ax.axvline(0, color="#303030", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(metrics["method"])
    ax.invert_yaxis()
    ax.set_title("Composite utility")
    ax.set_xlabel("Coverage - 0.15 x distance - Gini")
    ax.grid(axis="x", alpha=0.15)
    best_idx = int(np.argmax(utility.to_numpy()))
    ax.scatter(utility.iloc[best_idx], y[best_idx], s=80, facecolors="none", edgecolors="#303030", linewidth=0.9, zorder=4)


def plot_shap_panel(ax, shap_df):
    shap_df = shap_df.copy()
    shap_df["label"] = shap_df["feature"].map(human_feature_name)
    shap_df = shap_df.sort_values("mean_abs_shap", ascending=True)
    ax.barh(shap_df["label"], shap_df["mean_abs_shap"], color="#6f95b3")
    ax.set_title("Global surrogate feature influence")
    ax.set_xlabel("Mean |SHAP|")
    ax.grid(axis="x", alpha=0.15)


def plot_local_panel(ax, lime_df):
    lime_df = lime_df.copy()
    lime_df["label"] = lime_df["feature"].map(human_feature_name)
    lime_df = lime_df.sort_values("coefficient")
    colors = ["#8d9aa5" if v < 0 else "#b65f4b" for v in lime_df["coefficient"]]
    ax.axvline(0, color="#444444", linewidth=0.8)
    ax.barh(lime_df["label"], lime_df["coefficient"], color=colors)
    ax.set_title("Local linear explanation")
    ax.set_xlabel("Coefficient")
    ax.grid(axis="x", alpha=0.15)


def plot_candidate_scatter(ax, candidates, selected_idx):
    candidates = candidates.to_crs(4326).copy()
    candidates["selected"] = False
    candidates.loc[selected_idx, "selected"] = True
    nonsel = candidates[~candidates["selected"]]
    sel = candidates[candidates["selected"]]
    ax.scatter(
        nonsel["water_distance_km"],
        nonsel["support_pop"] / 1_000_000.0,
        s=20,
        color="#a4adb5",
        alpha=0.45,
        label="Candidates",
    )
    ax.scatter(
        sel["water_distance_km"],
        sel["support_pop"] / 1_000_000.0,
        s=34,
        color="#b65f4b",
        marker="^",
        label="Selected GAT",
    )
    ax.set_title("Support population versus water distance")
    ax.set_xlabel("Distance to water (km)")
    ax.set_ylabel("Support population (millions)")
    ax.grid(axis="both", alpha=0.15)
    ax.legend(frameon=True, loc="upper right")


def plot_candidate_center_panel(ax, candidates, selected_idx):
    candidates = candidates.to_crs(4326).copy()
    candidates["selected"] = False
    candidates.loc[selected_idx, "selected"] = True
    x = np.arange(len(candidates))
    vals = candidates["support_pop"] / 1_000_000.0
    order = np.argsort(vals.to_numpy())
    vals = vals.iloc[order].to_numpy()
    flags = candidates["selected"].iloc[order].to_numpy()
    colors = np.where(flags, "#b65f4b", "#aab3bb")
    ax.scatter(np.arange(len(vals)), vals, c=colors, s=np.where(flags, 34, 18), alpha=0.9)
    ax.set_title("Selected sites favor higher support population")
    ax.set_xlabel("Candidate rank by support population")
    ax.set_ylabel("Support population (millions)")
    ax.grid(axis="y", alpha=0.15)


def plot_distance_map(ax, demand, distance_km, title):
    panel = demand.to_crs(4326).copy()
    panel["distance_km"] = distance_km
    norm = Normalize(vmin=float(np.min(distance_km)), vmax=float(np.max(distance_km)))
    panel.plot(
        column="distance_km",
        ax=ax,
        cmap=DISTANCE_CMAP,
        norm=norm,
        linewidth=0,
        edgecolor="none",
        antialiased=False,
    )
    add_bottom_colorbar(ax, ScalarMappable(norm=norm, cmap=DISTANCE_CMAP), "km")
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Lat")
    ax.tick_params(axis="both", labelsize=7)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.set_aspect("equal")
    ax.grid(False)


def plot_delta_map(ax, demand, delta_km, title):
    panel = demand.to_crs(4326).copy()
    panel["delta_bin"] = bin_delta(delta_km)
    panel.plot(
        column="delta_bin",
        ax=ax,
        cmap=ListedColormap(DELTA_BIN_COLORS),
        vmin=-0.5,
        vmax=4.5,
        linewidth=0,
        edgecolor="none",
        antialiased=False,
    )
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Lat")
    ax.tick_params(axis="both", labelsize=7)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.set_aspect("equal")
    ax.grid(False)


def plot_weighted_cdf(ax, distances_by_method, weights):
    palette = {
        "Greedy": "#c98c2c",
        "p-median": "#6487a8",
        "GAT-NSGA-II": "#b65f4b",
    }
    for method, distances in distances_by_method.items():
        order = np.argsort(distances)
        x = distances[order]
        w = weights[order]
        y = np.cumsum(w) / np.sum(w)
        ax.plot(x, y, color=palette[method], linewidth=2.0, label=method)
    ax.set_title("Weighted access CDF")
    ax.set_xlabel("Nearest-facility distance (km)")
    ax.set_ylabel("Cumulative population share")
    ax.grid(axis="both", alpha=0.15)
    ax.legend(frameon=True, loc="lower right")


def bin_delta(delta_km):
    return np.digitize(delta_km, [-3.0, -1.0, 1.0, 3.0], right=False)


def plot_population_delta_summary(ax, delta_by_baseline, weights):
    methods = list(delta_by_baseline.keys())
    y = np.arange(len(methods))
    left = np.zeros(len(methods))
    summary = {label: [] for label in DELTA_BIN_LABELS}
    for delta in delta_by_baseline.values():
        total = float(np.sum(weights))
        bins = bin_delta(delta)
        for i, label in enumerate(DELTA_BIN_LABELS):
            summary[label].append(float(np.sum(weights[bins == i]) / total))
    for label, color in zip(DELTA_BIN_LABELS, DELTA_BIN_COLORS):
        vals = np.array(summary[label])
        ax.barh(y, vals, left=left, color=color, height=0.45, label=label)
        for yi, lft, val in zip(y, left, vals):
            if val >= 0.10:
                ax.text(lft + val / 2, yi, f"{val * 100:.0f}%", ha="center", va="center", fontsize=7)
        left += vals
    ax.set_title("Population-weighted delta classes")
    ax.set_xlabel("")
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="x", alpha=0.15)
    ax.legend(frameon=True, loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2, fontsize=7)


def add_bottom_colorbar(ax, mappable, label):
    cbar = ax.figure.colorbar(mappable, ax=ax, orientation="horizontal", fraction=0.045, pad=0.16)
    cbar.ax.tick_params(labelsize=6, length=2)
    cbar.set_label(label, fontsize=6)


def collect_method_candidate_table(candidates_proj, method_idx_map):
    rows = []
    for method, idxs in method_idx_map.items():
        chosen = candidates_proj.iloc[idxs].copy()
        chosen["method"] = method
        rows.append(chosen)
    return pd.concat(rows, ignore_index=True)


def plot_support_rank_panel(ax, candidates, method_idx_map):
    candidates = candidates.copy()
    candidates["source_idx"] = np.arange(len(candidates))
    candidates = candidates.sort_values("support_pop").reset_index(drop=True)
    candidates["rank"] = np.arange(1, len(candidates) + 1)
    ax.scatter(
        candidates["rank"],
        candidates["support_pop"] / 1_000_000.0,
        s=16,
        color="#bcc4cb",
        alpha=0.8,
        label="All candidates",
    )
    style_map = {
        "Greedy": ("#c98c2c", "o"),
        "p-median": ("#6487a8", "s"),
        "GAT-NSGA-II": ("#b65f4b", "^"),
    }
    original_order = candidates.index.to_list()
    for method, idxs in method_idx_map.items():
        color, marker = style_map[method]
        subset = candidates[candidates["source_idx"].isin(idxs)].copy()
        ax.scatter(
            subset["rank"],
            subset["support_pop"] / 1_000_000.0,
            s=42,
            color=color,
            marker=marker,
            alpha=0.95,
            label=method,
        )
    ax.set_title("Selected sites along the support-population rank")
    ax.set_xlabel("Candidate rank by support population")
    ax.set_ylabel("Support population (millions)")
    ax.grid(axis="y", alpha=0.15)
    ax.legend(frameon=True, loc="upper left")


def plot_method_distribution_panel(ax, method_table, column, title, ylabel):
    order = ["Greedy", "p-median", "GAT-NSGA-II"]
    palette = {
        "Greedy": "#c98c2c",
        "p-median": "#6487a8",
        "GAT-NSGA-II": "#b65f4b",
    }
    scale = 1_000_000.0 if column == "support_pop" else 1.0
    grouped = [method_table.loc[method_table["method"] == method, column].to_numpy() / scale for method in order]
    parts = ax.boxplot(grouped, tick_labels=order, patch_artist=True, widths=0.55, showfliers=False)
    for patch, method in zip(parts["boxes"], order):
        patch.set_facecolor(palette[method])
        patch.set_alpha(0.35)
        patch.set_edgecolor(palette[method])
    for median in parts["medians"]:
        median.set_color("#303030")
        median.set_linewidth(1.2)
    for i, method in enumerate(order, start=1):
        vals = method_table.loc[method_table["method"] == method, column].to_numpy() / scale
        jitter = np.linspace(-0.10, 0.10, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, color=palette[method], s=22, alpha=0.85, zorder=3)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.15)
    ax.tick_params(axis="x", rotation=12)


def draw_figure4_composite(summary, demand, candidates, distance_matrix, context):
    gat_distance = nearest_distance_series(distance_matrix, context["gat_idx"])
    greedy_distance = nearest_distance_series(distance_matrix, context["greedy_idx"])
    pmedian_distance = nearest_distance_series(distance_matrix, context["pmedian_idx"])

    fig = plt.figure(figsize=(7.8, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.42)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    plot_distance_map(ax_a, demand, gat_distance, "GAT distance")
    greedy_delta = greedy_distance - gat_distance
    pmedian_delta = pmedian_distance - gat_distance
    plot_delta_map(ax_b, demand, greedy_delta, "Greedy - GAT")
    plot_delta_map(ax_c, demand, pmedian_delta, "p-median - GAT")
    plot_population_delta_summary(
        ax_d,
        {
            "vs Greedy": greedy_delta,
            "vs p-median": pmedian_delta,
        },
        context["weights"],
    )

    for label, ax in zip(["A", "B", "C", "D"], [ax_a, ax_b, ax_c, ax_d]):
        add_panel_label(ax, label)
    fig.suptitle(
        "Figure 4. Regional accessibility trade-offs from the public-data rerun",
        y=0.975,
        fontsize=10.5,
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.11)
    return fig


def draw_figure5_composite(summary, candidates, context):
    method_idx_map = {
        "Greedy": context["greedy_idx"],
        "p-median": context["pmedian_idx"],
        "GAT-NSGA-II": context["gat_idx"],
    }
    method_table = collect_method_candidate_table(context["candidates_proj"], method_idx_map)

    fig = plt.figure(figsize=(7.2, 6.5))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    plot_support_rank_panel(ax_a, candidates, method_idx_map)
    ax_a.set_title("Support-population rank of selected sites")
    plot_method_distribution_panel(ax_b, method_table, "support_pop", "Selected-site support population", "Support population (millions)")
    plot_method_distribution_panel(ax_c, method_table, "water_distance_km", "Selected-site distance to water", "Distance to water (km)")
    plot_method_distribution_panel(ax_d, method_table, "center_distance_km", "Selected-site distance to center", "Distance to center (km)")

    for label, ax in zip(["A", "B", "C", "D"], [ax_a, ax_b, ax_c, ax_d]):
        add_panel_label(ax, label)
    fig.suptitle(
        "Figure 5. Different strategies target distinct candidate-site profiles",
        y=0.99,
        fontsize=11,
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.08)
    return fig


def draw_figure2_composite(summary, metrics, demand, candidates):
    fig = plt.figure(figsize=(7.2, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0], hspace=0.34, wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    sub = gs[1, :].subgridspec(1, 3, wspace=0.20)
    ax_c = fig.add_subplot(sub[0, 0])
    ax_d = fig.add_subplot(sub[0, 1])
    ax_e = fig.add_subplot(sub[0, 2])

    plot_map_panel(ax_a, summary, demand, candidates)
    plot_pareto_panel(ax_b, metrics)
    plot_metric_panel(ax_c, metrics, "coverage", "Coverage", True)
    plot_metric_panel(ax_d, metrics, "gini", "Gini", False)
    plot_metric_panel(ax_e, metrics, "mean_distance", "Mean distance (km)", False)

    for label, ax in zip(["A", "B", "C", "D", "E"], [ax_a, ax_b, ax_c, ax_d, ax_e]):
        add_panel_label(ax, label)
    fig.suptitle(
        "Figure 2. Public-data rerun shows a mixed GAT effect rather than a clean improvement",
        y=0.99,
        fontsize=11,
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.93, bottom=0.07)
    return fig


def draw_figure3_composite(summary, shap_df, lime_df, candidates):
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    selected_idx = summary["best_guided_selected_indices"]

    plot_shap_panel(ax_a, shap_df)
    plot_local_panel(ax_b, lime_df)
    plot_candidate_scatter(ax_c, candidates, selected_idx)
    plot_candidate_center_panel(ax_d, candidates, selected_idx)

    for label, ax in zip(["A", "B", "C", "D"], [ax_a, ax_b, ax_c, ax_d]):
        add_panel_label(ax, label)
    fig.suptitle(
        "Figure 3. Explanations from the public-data rerun emphasize support population and site accessibility",
        y=0.99,
        fontsize=11,
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.92, bottom=0.08)
    return fig


def write_catalog(exports: dict):
    note = {
        "source_data": str(RUN_DIR),
        "generating_script": str(Path(__file__).resolve()),
        "surface_class": "paper_main",
        "main_claim": "The public-data rerun is informative but does not show a clean GAT-guided win over plain NSGA-II.",
        "self_review_fix": "Reduced clutter, added direct labels, added spatial map, and separated main and appendix figures.",
        "exports": exports,
    }
    (OUT_DIR / "F2_public_rerun_figure_catalog_2026-07-18.json").write_text(
        json.dumps(note, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main():
    apply_style()
    summary, metrics, shap_df, lime_df, demand, candidates, distance_matrix = load_inputs()
    context = prepare_method_context(summary, demand, candidates, distance_matrix)
    exports = {}
    figures = {
        "F2_public_rerun_fig2_composite_2026-07-18": draw_figure2_composite(summary, metrics, demand, candidates),
        "F2_public_rerun_fig3_composite_2026-07-18": draw_figure3_composite(summary, shap_df, lime_df, candidates),
        "F2_public_rerun_fig4_composite_2026-07-18": draw_figure4_composite(summary, demand, candidates, distance_matrix, context),
        "F2_public_rerun_fig5_composite_2026-07-18": draw_figure5_composite(summary, candidates, context),
        "F2_public_rerun_fig1_map_2026-07-18": draw_map(summary, demand, candidates),
        "F2_public_rerun_fig2_pareto_2026-07-18": draw_pareto(summary, metrics),
        "F2_public_rerun_fig3_baselines_2026-07-18": draw_baseline_comparison(metrics),
        "F2_public_rerun_fig4_shap_2026-07-18": draw_shap(shap_df),
        "F2_public_rerun_figS1_local_explanation_2026-07-18": draw_local_explanation(lime_df),
    }
    for stem, fig in figures.items():
        png, pdf, svg = save_figure(fig, stem)
        exports[stem] = {"png": str(png), "pdf": str(pdf), "svg": str(svg)}
        plt.close(fig)
    write_catalog(exports)


if __name__ == "__main__":
    main()
