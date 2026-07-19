from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from scipy.stats import wilcoxon
from sklearn.preprocessing import StandardScaler

import run_public_rerun as rerun


ROOT = Path(__file__).resolve().parent
SOURCE_RUN = ROOT / "artifacts" / "run_1784373694"
OUT_ROOT = ROOT / "artifacts" / "repeated_experiments"
FIG_ROOT = ROOT / "figures"
PAIRED_SEEDS = [42] + list(range(1001, 1030))
GRAPH_VARIANTS = ["full", "geo", "feature", "self"]
GUIDED_FRACTIONS = [0.2, 0.4, 0.6, 0.8]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    p.add_argument("--paired-seeds", type=int, default=30)
    p.add_argument("--ablation-seeds", type=int, default=20)
    p.add_argument("--out-dir", type=Path, default=None)
    return p.parse_args()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def reset_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_archived_inputs(source_run: Path):
    summary = json.loads((source_run / "run_summary.json").read_text(encoding="utf-8"))
    demand = gpd.read_file(source_run / "demand_cells.geojson").to_crs(32649)
    candidates = gpd.read_file(source_run / "candidate_sites.geojson").to_crs(32649)
    distance_matrix = np.load(source_run / "distance_matrix_km.npy")
    cfg = rerun.Config(**summary["config"])
    return cfg, summary, demand, candidates, distance_matrix


def build_demand_features(demand: gpd.GeoDataFrame) -> np.ndarray:
    cent = demand.geometry.centroid
    raw = pd.DataFrame(
        {
            "log_population": np.log1p(demand["population"].to_numpy(dtype=float)),
            "centroid_x_km": cent.x.to_numpy(dtype=float) / 1000.0,
            "centroid_y_km": cent.y.to_numpy(dtype=float) / 1000.0,
            "cell_area_km2": demand.geometry.area.to_numpy(dtype=float) / 1_000_000.0,
        }
    )
    return StandardScaler().fit_transform(raw.to_numpy(dtype=float))


def graph_adjacency(cells: gpd.GeoDataFrame, features: np.ndarray, variant: str) -> np.ndarray:
    n = len(cells)
    geo = np.zeros((n, n), dtype=np.float32)
    sindex = cells.sindex
    for i, geom in enumerate(cells.geometry):
        for j in sindex.intersection(geom.bounds):
            if i != j and (geom.touches(cells.geometry.iloc[j]) or geom.intersects(cells.geometry.iloc[j])):
                geo[i, j] = 1.0
    geo = np.maximum(geo, geo.T)

    feat = np.zeros((n, n), dtype=np.float32)
    distances = cdist(features, features)
    k = min(4, n - 1)
    for i in range(n):
        feat[i, np.argsort(distances[i])[1 : k + 1]] = 1.0
    feat = np.maximum(feat, feat.T)

    if variant == "full":
        adjacency = np.maximum(geo, feat)
    elif variant == "geo":
        adjacency = geo
    elif variant == "feature":
        adjacency = feat
    elif variant == "self":
        adjacency = np.zeros((n, n), dtype=np.float32)
    else:
        raise ValueError(variant)
    np.fill_diagonal(adjacency, 1.0)
    return adjacency


def build_candidate_features(demand, candidates, distance_matrix):
    weights = demand["population"].to_numpy(dtype=float)
    cand_cent = candidates.geometry
    demand_cent = demand.geometry.centroid
    center = demand.geometry.union_all().centroid
    support_pop = np.asarray(
        [(weights[distance_matrix[:, j] <= 5.0]).sum() for j in range(distance_matrix.shape[1])],
        dtype=float,
    )
    center_distance = np.asarray([geom.distance(center) / 1000.0 for geom in cand_cent], dtype=float)
    dispersion = np.asarray(
        [np.mean(cand_cent.distance(geom)) / 1000.0 for geom in cand_cent],
        dtype=float,
    )
    raw = pd.DataFrame(
        {
            "support_pop": support_pop,
            "water_distance_km": candidates["water_distance_km"].to_numpy(dtype=float),
            "node_degree": candidates["node_degree"].to_numpy(dtype=float),
            "center_distance_km": center_distance,
            "dispersion_anchor_km": dispersion,
        }
    )
    nearest_cell = np.argmin(
        cdist(
            np.column_stack([cand_cent.x.to_numpy(dtype=float), cand_cent.y.to_numpy(dtype=float)]),
            np.column_stack([demand_cent.x.to_numpy(dtype=float), demand_cent.y.to_numpy(dtype=float)]),
        ),
        axis=1,
    )
    return raw, nearest_cell


def candidate_embeddings(demand_embeddings, nearest_cell, candidate_feature_df):
    scaled = StandardScaler().fit_transform(candidate_feature_df.to_numpy(dtype=float))
    return np.column_stack([demand_embeddings[nearest_cell], scaled])


def train_embeddings(features, adjacency, cfg):
    if np.count_nonzero(np.triu(adjacency, 1)) == 0:
        model = rerun.DenseGAT(features.shape[1], cfg.gat_hidden, cfg.gat_output)
        x = torch.tensor(features, dtype=torch.float32)
        a = torch.tensor(adjacency, dtype=torch.bool)
        with torch.no_grad():
            return model(x, a).cpu().numpy()
    return rerun.train_gat_embeddings(features, adjacency, cfg)


def best_from_nsga(label, distance_matrix, weights, cfg, embeddings):
    front, _ = rerun.run_nsga(
        label,
        distance_matrix,
        weights,
        cfg.service_distance_km,
        cfg.n_facilities,
        embeddings,
        cfg,
    )
    solutions = [
        {"selected": rerun.set_from_individual(ind), "metrics": tuple(float(x) for x in ind.fitness.values)}
        for ind in front
    ]
    return rerun.choose_knee_solution(solutions)


def row_from_solution(seed, method, solution, timings):
    cov, dist, gin = solution["metrics"]
    return {
        "seed": seed,
        "method": method,
        "coverage": cov,
        "mean_distance": dist,
        "gini": gin,
        "selected_indices": " ".join(map(str, solution["selected"])),
        **timings,
    }


def paired_runs(seeds, cfg, features, full_adj, nearest_cell, cand_features, distance_matrix, weights):
    rows = []
    selected_seed42 = {}
    for seed in seeds:
        reset_seed(seed)
        t0 = time.perf_counter()
        demand_emb = train_embeddings(features, full_adj, cfg)
        gat_train_s = time.perf_counter() - t0
        emb = candidate_embeddings(demand_emb, nearest_cell, cand_features)

        reset_seed(seed)
        t0 = time.perf_counter()
        plain = best_from_nsga("standard", distance_matrix, weights, cfg, emb)
        plain_search_s = time.perf_counter() - t0

        reset_seed(seed)
        t0 = time.perf_counter()
        guided = best_from_nsga("guided", distance_matrix, weights, cfg, emb)
        guided_search_s = time.perf_counter() - t0

        rows.append(
            row_from_solution(
                seed,
                "plain NSGA-II",
                plain,
                {
                    "gat_train_s": 0.0,
                    "nsga_search_s": plain_search_s,
                    "total_s": plain_search_s,
                },
            )
        )
        rows.append(
            row_from_solution(
                seed,
                "GAT-guided NSGA-II",
                guided,
                {
                    "gat_train_s": gat_train_s,
                    "nsga_search_s": guided_search_s,
                    "total_s": gat_train_s + guided_search_s,
                },
            )
        )
        if seed == 42:
            selected_seed42 = {
                "plain_nsga_ii": plain["selected"],
                "gat_guided_nsga_ii": guided["selected"],
            }
        print(f"paired seed {seed} complete", flush=True)
    return pd.DataFrame(rows), selected_seed42


def graph_ablation(seeds, cfg, features, nearest_cell, cand_features, distance_matrix, weights, demand):
    rows = []
    for seed in seeds:
        for variant in GRAPH_VARIANTS:
            adj = graph_adjacency(demand, features, variant)
            reset_seed(seed)
            t0 = time.perf_counter()
            demand_emb = train_embeddings(features, adj, cfg)
            gat_train_s = time.perf_counter() - t0
            emb = candidate_embeddings(demand_emb, nearest_cell, cand_features)
            reset_seed(seed)
            t0 = time.perf_counter()
            sol = best_from_nsga("guided", distance_matrix, weights, cfg, emb)
            search_s = time.perf_counter() - t0
            cov, dist, gin = sol["metrics"]
            rows.append(
                {
                    "seed": seed,
                    "graph_variant": variant,
                    "coverage": cov,
                    "mean_distance": dist,
                    "gini": gin,
                    "gat_train_s": gat_train_s,
                    "nsga_search_s": search_s,
                    "total_s": gat_train_s + search_s,
                    "selected_indices": " ".join(map(str, sol["selected"])),
                }
            )
        print(f"graph ablation seed {seed} complete", flush=True)
    return pd.DataFrame(rows)


def fraction_ablation(seeds, cfg, features, full_adj, nearest_cell, cand_features, distance_matrix, weights):
    rows = []
    for seed in seeds:
        reset_seed(seed)
        t0 = time.perf_counter()
        demand_emb = train_embeddings(features, full_adj, cfg)
        gat_train_s = time.perf_counter() - t0
        emb = candidate_embeddings(demand_emb, nearest_cell, cand_features)
        for frac in GUIDED_FRACTIONS:
            local_cfg = rerun.Config(**asdict(cfg))
            local_cfg.guided_fraction = frac
            reset_seed(seed)
            t0 = time.perf_counter()
            sol = best_from_nsga("guided", distance_matrix, weights, local_cfg, emb)
            search_s = time.perf_counter() - t0
            cov, dist, gin = sol["metrics"]
            rows.append(
                {
                    "seed": seed,
                    "guided_fraction": frac,
                    "coverage": cov,
                    "mean_distance": dist,
                    "gini": gin,
                    "gat_train_s": gat_train_s,
                    "nsga_search_s": search_s,
                    "total_s": gat_train_s + search_s,
                    "selected_indices": " ".join(map(str, sol["selected"])),
                }
            )
        print(f"guided-fraction ablation seed {seed} complete", flush=True)
    return pd.DataFrame(rows)


def paired_stats(df):
    wide = df.pivot(index="seed", columns="method", values=["coverage", "mean_distance", "gini"])
    rows = []
    for metric in ["coverage", "mean_distance", "gini"]:
        plain = wide[(metric, "plain NSGA-II")].to_numpy(dtype=float)
        guided = wide[(metric, "GAT-guided NSGA-II")].to_numpy(dtype=float)
        delta = guided - plain
        try:
            stat, p = wilcoxon(guided, plain, zero_method="wilcox")
        except ValueError:
            stat, p = 0.0, 1.0
        rows.append(
            {
                "metric": metric,
                "plain_mean": float(np.mean(plain)),
                "plain_sd": float(np.std(plain, ddof=1)),
                "guided_mean": float(np.mean(guided)),
                "guided_sd": float(np.std(guided, ddof=1)),
                "mean_delta_guided_minus_plain": float(np.mean(delta)),
                "sd_delta": float(np.std(delta, ddof=1)),
                "wilcoxon_statistic": float(stat),
                "wilcoxon_p": float(p),
            }
        )
    deltas = wide.copy()
    deltas[("delta", "coverage")] = wide[("coverage", "GAT-guided NSGA-II")] - wide[("coverage", "plain NSGA-II")]
    deltas[("delta", "mean_distance")] = wide[("mean_distance", "GAT-guided NSGA-II")] - wide[("mean_distance", "plain NSGA-II")]
    deltas[("delta", "gini")] = wide[("gini", "GAT-guided NSGA-II")] - wide[("gini", "plain NSGA-II")]
    delta_df = pd.DataFrame(
        {
            "seed": wide.index,
            "delta_coverage": deltas[("delta", "coverage")].to_numpy(dtype=float),
            "delta_mean_distance": deltas[("delta", "mean_distance")].to_numpy(dtype=float),
            "delta_gini": deltas[("delta", "gini")].to_numpy(dtype=float),
        }
    )
    return pd.DataFrame(rows), delta_df


def summarize_group(df, key):
    out = (
        df.groupby(key)[["coverage", "mean_distance", "gini", "gat_train_s", "nsga_search_s", "total_s"]]
        .agg(["mean", "std"])
    )
    out.columns = [f"{metric}_{stat}" for metric, stat in out.columns]
    return out.reset_index()


def nearest_distances(distance_matrix, selected_text):
    idx = [int(x) for x in selected_text.split()]
    return np.min(distance_matrix[:, idx], axis=1)


def add_label(ax, label):
    ax.text(-0.12, 1.05, label, transform=ax.transAxes, fontweight="bold", fontsize=11, va="top")


def draw_figure4(out_dir, paired_df, deltas_df, demand, candidates, distance_matrix):
    seed42 = paired_df[paired_df["seed"] == 42].set_index("method")
    plain_sel = seed42.loc["plain NSGA-II", "selected_indices"]
    guided_sel = seed42.loc["GAT-guided NSGA-II", "selected_indices"]
    d_plain = nearest_distances(distance_matrix, plain_sel)
    d_guided = nearest_distances(distance_matrix, guided_sel)
    improvement = d_plain - d_guided

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4), constrained_layout=True)
    methods = ["plain NSGA-II", "GAT-guided NSGA-II"]
    colors = ["#6f7f8f", "#b65f4b"]
    for ax, metric, title in zip(
        axes[0],
        ["coverage", "mean_distance", "gini"],
        ["Coverage", "Mean distance", "Weighted Gini"],
    ):
        stats = paired_df.groupby("method")[metric].agg(["mean", "std"]).loc[methods]
        ax.bar([0, 1], stats["mean"], yerr=stats["std"], color=colors, capsize=3)
        ax.set_xticks([0, 1], ["Plain", "GAT-guided"])
        ax.set_title(title)
        add_label(ax, chr(ord("A") + list(axes[0]).index(ax)))

    repeat_index = np.arange(1, len(deltas_df) + 1)
    axes[1, 0].axhline(0, color="#333333", lw=0.8)
    axes[1, 0].scatter(repeat_index, deltas_df["delta_mean_distance"], color="#b65f4b", s=24)
    axes[1, 0].set_title("Paired distance delta")
    axes[1, 0].set_xlabel("Repeated run index")
    axes[1, 0].set_ylabel("GAT - plain (km)")
    add_label(axes[1, 0], "D")

    plot_demand = demand.to_crs(4326).copy()
    plot_cand = candidates.to_crs(4326).copy()
    plot_demand["plain_distance"] = d_plain
    plot_demand["distance_gain"] = improvement
    plot_demand.plot(column="plain_distance", ax=axes[1, 1], cmap="YlGnBu", linewidth=0.25, edgecolor="white", legend=True)
    plot_cand.iloc[[int(x) for x in plain_sel.split()]].plot(ax=axes[1, 1], color="#333333", marker="s", markersize=25)
    axes[1, 1].set_title("Seed 42 plain distance")
    axes[1, 1].set_axis_off()
    add_label(axes[1, 1], "E")

    plot_demand.plot(column="distance_gain", ax=axes[1, 2], cmap="RdBu", linewidth=0.25, edgecolor="white", legend=True)
    plot_cand.iloc[[int(x) for x in guided_sel.split()]].plot(ax=axes[1, 2], color="#b65f4b", marker="^", markersize=30)
    axes[1, 2].set_title("Seed 42 distance gain and GAT sites")
    axes[1, 2].set_axis_off()
    add_label(axes[1, 2], "F")

    png = out_dir / "Figure4_repeated_experiment.png"
    pdf = out_dir / "Figure4_repeated_experiment.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def draw_figure5(out_dir, paired_df, graph_df, fraction_df, candidates):
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), constrained_layout=True)

    graph_summary = graph_df.groupby("graph_variant")["mean_distance"].agg(["mean", "std"]).loc[GRAPH_VARIANTS]
    axes[0, 0].bar(graph_summary.index, graph_summary["mean"], yerr=graph_summary["std"], color="#7895b2", capsize=3)
    axes[0, 0].set_title("Graph ablation: mean distance")
    axes[0, 0].set_ylabel("km")
    add_label(axes[0, 0], "A")

    fraction_summary = fraction_df.groupby("guided_fraction")["mean_distance"].agg(["mean", "std"])
    axes[0, 1].plot(fraction_summary.index * 100, fraction_summary["mean"], marker="o", color="#b65f4b")
    axes[0, 1].fill_between(
        fraction_summary.index * 100,
        fraction_summary["mean"] - fraction_summary["std"],
        fraction_summary["mean"] + fraction_summary["std"],
        color="#b65f4b",
        alpha=0.18,
    )
    axes[0, 1].set_title("Guided fraction ablation")
    axes[0, 1].set_xlabel("Guided initial population (%)")
    axes[0, 1].set_ylabel("Mean distance (km)")
    add_label(axes[0, 1], "B")

    seed42 = paired_df[paired_df["seed"] == 42].set_index("method")
    plain_idx = [int(x) for x in seed42.loc["plain NSGA-II", "selected_indices"].split()]
    gat_idx = [int(x) for x in seed42.loc["GAT-guided NSGA-II", "selected_indices"].split()]
    feature_df = candidates[["support_pop", "water_distance_km", "node_degree"]].copy()
    feature_df["group"] = "All candidates"
    selected_plain = feature_df.iloc[plain_idx].copy()
    selected_plain["group"] = "Plain selected"
    selected_gat = feature_df.iloc[gat_idx].copy()
    selected_gat["group"] = "GAT selected"
    long = pd.concat([feature_df, selected_plain, selected_gat], ignore_index=True)
    long["support_pop_million"] = long["support_pop"] / 1_000_000.0
    groups = ["All candidates", "Plain selected", "GAT selected"]
    data = [long.loc[long["group"] == g, "support_pop_million"] for g in groups]
    axes[1, 0].boxplot(data, tick_labels=["All", "Plain", "GAT"], patch_artist=True)
    axes[1, 0].set_title("Candidate support-population distribution")
    axes[1, 0].set_ylabel("million people within 5 km")
    add_label(axes[1, 0], "C")

    plain_set, gat_set = set(plain_idx), set(gat_idx)
    overlap = [len(plain_set - gat_set), len(plain_set & gat_set), len(gat_set - plain_set)]
    axes[1, 1].bar(["Plain only", "Overlap", "GAT only"], overlap, color=["#6f7f8f", "#8a9a5b", "#b65f4b"])
    axes[1, 1].set_title("Seed 42 selected-site overlap")
    axes[1, 1].set_ylabel("facility count")
    for i, v in enumerate(overlap):
        axes[1, 1].text(i, v + 0.1, str(v), ha="center")
    add_label(axes[1, 1], "D")

    png = out_dir / "Figure5_ablation_and_overlap.png"
    pdf = out_dir / "Figure5_ablation_and_overlap.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def main():
    args = parse_args()
    run_id = f"repeat_{int(time.time())}"
    out_dir = args.out_dir or (OUT_ROOT / run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    FIG_ROOT.mkdir(parents=True, exist_ok=True)

    cfg, source_summary, demand, candidates, distance_matrix = load_archived_inputs(args.source_run)
    weights = demand["population"].to_numpy(dtype=float)
    features = build_demand_features(demand)
    full_adj = graph_adjacency(demand, features, "full")
    cand_features, nearest_cell = build_candidate_features(demand, candidates, distance_matrix)
    paired_seed_list = PAIRED_SEEDS[: args.paired_seeds]
    ablation_seed_list = paired_seed_list[: args.ablation_seeds]

    paired_df, selected_seed42 = paired_runs(
        paired_seed_list, cfg, features, full_adj, nearest_cell, cand_features, distance_matrix, weights
    )
    paired_df.to_csv(out_dir / "paired_30_seed_results.csv", index=False)
    stats_df, deltas_df = paired_stats(paired_df)
    stats_df.to_csv(out_dir / "paired_wilcoxon_summary.csv", index=False)
    deltas_df.to_csv(out_dir / "paired_seed_deltas.csv", index=False)

    graph_df = graph_ablation(
        ablation_seed_list, cfg, features, nearest_cell, cand_features, distance_matrix, weights, demand
    )
    graph_df.to_csv(out_dir / "graph_ablation_20_seed_results.csv", index=False)
    summarize_group(graph_df, "graph_variant").to_csv(out_dir / "graph_ablation_summary.csv", index=False)

    fraction_df = fraction_ablation(
        ablation_seed_list, cfg, features, full_adj, nearest_cell, cand_features, distance_matrix, weights
    )
    fraction_df.to_csv(out_dir / "guided_fraction_ablation_20_seed_results.csv", index=False)
    summarize_group(fraction_df, "guided_fraction").to_csv(out_dir / "guided_fraction_ablation_summary.csv", index=False)

    fig4 = draw_figure4(out_dir, paired_df, deltas_df, demand, candidates, distance_matrix)
    fig5 = draw_figure5(out_dir, paired_df, graph_df, fraction_df, candidates)

    manifest = {
        "run_id": run_id,
        "source_run": str(args.source_run),
        "config": asdict(cfg),
        "paired_seeds": paired_seed_list,
        "ablation_seeds": ablation_seed_list,
        "selected_seed42": selected_seed42,
        "outputs": {
            "paired_results": "paired_30_seed_results.csv",
            "paired_wilcoxon_summary": "paired_wilcoxon_summary.csv",
            "paired_seed_deltas": "paired_seed_deltas.csv",
            "graph_ablation": "graph_ablation_20_seed_results.csv",
            "guided_fraction_ablation": "guided_fraction_ablation_20_seed_results.csv",
            "figure4": [str(x.name) for x in fig4],
            "figure5": [str(x.name) for x in fig5],
        },
        "feature_boundary": (
            "Repeated runs use archived demand geometry, archived population, archived candidate attributes, "
            "and archived distance matrix. Demand graph features are reconstructed from archived geometry/population "
            "because the original rerun did not export the full demand-feature matrix."
        ),
        "self_loop_ablation_boundary": (
            "The self-loop-only graph has no off-diagonal positive edges for the original link-prediction GAT loss; "
            "therefore this ablation uses the deterministic self-loop GAT forward embeddings without edge-prediction updates."
        ),
        "claim_boundary": "No counterfactual scenario is included.",
    }
    write_json(out_dir / "run_manifest.json", manifest)
    print(f"repeat_run_dir\t{out_dir}", flush=True)


if __name__ == "__main__":
    main()
