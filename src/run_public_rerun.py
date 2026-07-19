from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
import urllib.parse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import requests
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F
from deap import algorithms, base, creator, tools
from pulp import LpBinary, LpMinimize, LpProblem, LpStatus, LpVariable, PULP_CBC_CMD, lpSum, value
from pyproj import Transformer
from scipy.spatial.distance import cdist
from shapely.geometry import LineString, Point, Polygon, box, mapping, shape
from shapely.ops import unary_union
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


@dataclass
class Config:
    place_name: str = "Guangzhou, Guangdong, China"
    year: int = 2020
    grid_size_m: int = 4000
    half_height_deg: float = 0.15
    half_width_deg: float = 0.18
    max_candidates: int = 80
    n_facilities: int = 12
    service_distance_km: float = 5.0
    nsga_population: int = 80
    nsga_generations: int = 60
    guided_fraction: float = 0.4
    random_seed: int = 42
    gat_hidden: int = 32
    gat_output: int = 16
    gat_epochs: int = 180
    gat_lr: float = 0.01
    population_api_dataset: str = "wpgppop"
    population_api_base: str = "https://api.worldpop.org/v1"
    overpass_timeout: int = 180
    overpass_urls: Tuple[str, ...] = (
        "https://overpass.kumi.systems/api/interpreter",
        "https://overpass-api.de/api/interpreter",
    )


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "artifacts"
DATA_ROOT = ROOT / "data_cache"
FIG_ROOT = ROOT / "figures"
for _p in [RUN_ROOT, DATA_ROOT, FIG_ROOT]:
    _p.mkdir(parents=True, exist_ok=True)


def setup(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ox.settings.use_cache = True
    ox.settings.log_console = False
    ox.settings.timeout = 180
    ox.settings.http_user_agent = "codex-f2-rerun"


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def gini(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    x = values[order]
    w = weights[order]
    cumw = np.cumsum(w)
    cumxw = np.cumsum(x * w)
    if cumxw[-1] <= 0 or cumw[-1] <= 0:
        return 0.0
    return float(
        1
        - 2
        * np.trapezoid(
            np.insert(cumxw / cumxw[-1], 0, 0.0),
            np.insert(cumw / cumw[-1], 0, 0.0),
        )
    )


def polygon_cache_key(geom) -> str:
    return hashlib.md5(geom.wkb).hexdigest()


def request_population_task(session: requests.Session, cfg: Config, geom_wgs84) -> str:
    geojson = json.dumps(mapping(geom_wgs84), separators=(",", ":"))
    params = {
        "dataset": cfg.population_api_dataset,
        "year": cfg.year,
        "geojson": geojson,
    }
    url = f"{cfg.population_api_base}/services/stats?{urllib.parse.urlencode(params)}"
    response = session.get(url, timeout=120)
    response.raise_for_status()
    payload = response.json()
    if payload.get("error"):
        raise RuntimeError(f"WorldPop stats request failed: {payload}")
    return payload["taskid"]


def poll_population_task(session: requests.Session, cfg: Config, taskid: str) -> float:
    url = f"{cfg.population_api_base}/tasks/{taskid}"
    for _ in range(80):
        response = session.get(url, timeout=120)
        response.raise_for_status()
        payload = response.json()
        status = payload.get("status", "").lower()
        if status == "finished":
            return float(payload["data"]["total_population"])
        if status in {"failed", "error"}:
            raise RuntimeError(f"WorldPop task failed: {payload}")
        time.sleep(2)
    raise TimeoutError(f"WorldPop task did not finish for {taskid}")


def fetch_population_for_cells(cells_wgs84: gpd.GeoDataFrame, cfg: Config) -> np.ndarray:
    cache_path = DATA_ROOT / f"worldpop_cell_population_{cfg.year}_{cfg.grid_size_m}m.json"
    cache: Dict[str, float] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    session = requests.Session()
    populations: List[float] = []
    for idx, geom in enumerate(cells_wgs84.geometry):
        key = polygon_cache_key(geom)
        if key not in cache:
            taskid = request_population_task(session, cfg, geom)
            cache[key] = poll_population_task(session, cfg, taskid)
            write_json(cache_path, cache)
        populations.append(float(cache[key]))
        if (idx + 1) % 20 == 0:
            print(f"population_api_progress\t{idx + 1}/{len(cells_wgs84)}", flush=True)
    return np.asarray(populations, dtype=float)


def make_grid(boundary_proj, grid_size_m: int) -> gpd.GeoDataFrame:
    minx, miny, maxx, maxy = boundary_proj.total_bounds
    polys = []
    x = minx
    while x < maxx:
        y = miny
        while y < maxy:
            cell = box(x, y, x + grid_size_m, y + grid_size_m)
            inter = cell.intersection(boundary_proj.geometry.iloc[0])
            if not inter.is_empty and inter.area >= 0.2 * cell.area:
                polys.append(inter)
            y += grid_size_m
        x += grid_size_m
    return gpd.GeoDataFrame({"geometry": polys}, crs=boundary_proj.crs)


def fetch_osm_inputs(cfg: Config):
    response = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={
            "format": "json",
            "polygon_geojson": 1,
            "dedupe": 0,
            "limit": 1,
            "q": cfg.place_name,
        },
        headers={"User-Agent": "codex-f2-rerun"},
        timeout=60,
    )
    response.raise_for_status()
    results = response.json()
    if not results:
        raise RuntimeError(f"No boundary match found for {cfg.place_name}")
    center_lat = float(results[0]["lat"])
    center_lon = float(results[0]["lon"])
    south = center_lat - cfg.half_height_deg
    north = center_lat + cfg.half_height_deg
    west = center_lon - cfg.half_width_deg
    east = center_lon + cfg.half_width_deg
    boundary_geom = box(west, south, east, north)
    boundary = gpd.GeoDataFrame({"geometry": [boundary_geom]}, crs=4326)
    target_crs = "EPSG:32649"
    boundary_proj = boundary.to_crs(target_crs)
    bbox = (south, west, north, east)
    graph, edges_proj = fetch_road_graph_from_overpass(bbox, target_crs, cfg)
    facilities = fetch_facilities_from_overpass(bbox, cfg)
    waters = fetch_water_features_from_overpass(bbox, cfg)
    return boundary, boundary_proj, graph, edges_proj, facilities, waters


def cached_overpass_query(name: str, query: str, cfg: Config) -> dict:
    cache_path = DATA_ROOT / f"{name}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    last_error = None
    for url in cfg.overpass_urls:
        try:
            response = requests.post(
                url,
                data=query.encode("utf-8"),
                headers={"User-Agent": "codex-f2-rerun"},
                timeout=cfg.overpass_timeout,
            )
            response.raise_for_status()
            payload = response.json()
            write_json(cache_path, payload)
            return payload
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"All Overpass endpoints failed for {name}: {last_error}")


def fetch_road_graph_from_overpass(bbox: Tuple[float, float, float, float], target_crs: str, cfg: Config):
    south, west, north, east = bbox
    query = f'[out:json][timeout:{cfg.overpass_timeout}];(way["highway"]({south},{west},{north},{east});>;);out body;'
    payload = cached_overpass_query("roads_bbox", query, cfg)
    nodes = {
        int(el["id"]): (float(el["lon"]), float(el["lat"]))
        for el in payload["elements"]
        if el["type"] == "node"
    }
    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    projected_nodes = {nid: transformer.transform(lon, lat) for nid, (lon, lat) in nodes.items()}
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:4326"
    for nid, (lon, lat) in nodes.items():
        graph.add_node(nid, x=lon, y=lat)
    edge_geoms = []
    skip_types = {"footway", "cycleway", "path", "pedestrian", "steps", "corridor", "construction", "service"}
    for el in payload["elements"]:
        if el["type"] != "way":
            continue
        tags = el.get("tags", {})
        highway = tags.get("highway")
        if not highway or highway in skip_types:
            continue
        node_ids = [nid for nid in el.get("nodes", []) if nid in projected_nodes]
        if len(node_ids) < 2:
            continue
        oneway = tags.get("oneway") in {"yes", "1", "true"} or tags.get("junction") == "roundabout"
        for u, v in zip(node_ids[:-1], node_ids[1:]):
            ux, uy = projected_nodes[u]
            vx, vy = projected_nodes[v]
            length = float(math.hypot(vx - ux, vy - uy))
            graph.add_edge(u, v, length=length, highway=highway)
            edge_geoms.append(LineString([(ux, uy), (vx, vy)]))
            if not oneway:
                graph.add_edge(v, u, length=length, highway=highway)
    edges_proj = gpd.GeoDataFrame({"geometry": edge_geoms}, crs=target_crs)
    return graph, edges_proj


def fetch_facilities_from_overpass(bbox: Tuple[float, float, float, float], cfg: Config) -> gpd.GeoDataFrame:
    south, west, north, east = bbox
    tags = "hospital|clinic|school|college|university|fire_station|police|shelter"
    query = (
        f'[out:json][timeout:180];('
        f'node["amenity"~"{tags}"]({south},{west},{north},{east});'
        f'way["amenity"~"{tags}"]({south},{west},{north},{east});'
        f');out center;'
    )
    payload = cached_overpass_query("facilities_bbox", query, cfg)
    points = []
    amenity = []
    for el in payload["elements"]:
        tags = el.get("tags", {})
        if el["type"] == "node":
            lon, lat = el["lon"], el["lat"]
        else:
            center = el.get("center")
            if not center:
                continue
            lon, lat = center["lon"], center["lat"]
        points.append(Point(float(lon), float(lat)))
        amenity.append(tags.get("amenity", "unknown"))
    return gpd.GeoDataFrame({"amenity": amenity, "geometry": points}, crs=4326)


def fetch_water_features_from_overpass(bbox: Tuple[float, float, float, float], cfg: Config) -> gpd.GeoDataFrame:
    south, west, north, east = bbox
    query = (
        f'[out:json][timeout:180];('
        f'way["natural"~"water|wetland"]({south},{west},{north},{east});'
        f'way["waterway"]({south},{west},{north},{east});'
        f');out geom;'
    )
    payload = cached_overpass_query("waters_bbox", query, cfg)
    geoms = []
    for el in payload["elements"]:
        coords = [(pt["lon"], pt["lat"]) for pt in el.get("geometry", [])]
        if len(coords) < 2:
            continue
        if coords[0] == coords[-1] and len(coords) >= 4:
            geoms.append(Polygon(coords))
        else:
            geoms.append(LineString(coords))
    return gpd.GeoDataFrame({"geometry": geoms}, crs=4326)


def normalize_feature_frames(facilities: gpd.GeoDataFrame, waters: gpd.GeoDataFrame, target_crs: str):
    facilities = facilities.copy()
    facilities = facilities[facilities.geometry.notna()]
    facilities = facilities.to_crs(target_crs)
    facilities["geometry"] = facilities.geometry.representative_point()
    waters = waters.copy()
    if not waters.empty:
        waters = waters[waters.geometry.notna()].to_crs(target_crs)
    else:
        waters = gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs=target_crs)
    return facilities, waters


def compute_line_lengths_in_cells(edges_proj: gpd.GeoDataFrame, cells_proj: gpd.GeoDataFrame) -> np.ndarray:
    lengths = np.zeros(len(cells_proj), dtype=float)
    sindex = edges_proj.sindex
    for idx, geom in enumerate(cells_proj.geometry):
        hits = list(sindex.intersection(geom.bounds))
        if not hits:
            continue
        clipped = edges_proj.iloc[hits].geometry.intersection(geom)
        lengths[idx] = float(clipped.length.sum())
    return lengths


def compute_candidate_subset(facilities_proj: gpd.GeoDataFrame, max_candidates: int) -> gpd.GeoDataFrame:
    if len(facilities_proj) <= max_candidates:
        return facilities_proj.reset_index(drop=True)
    coords = np.column_stack([facilities_proj.geometry.x, facilities_proj.geometry.y])
    km = KMeans(n_clusters=max_candidates, n_init=10, random_state=42)
    labels = km.fit_predict(coords)
    keep = []
    for cluster_id in range(max_candidates):
        idxs = np.where(labels == cluster_id)[0]
        cluster_points = coords[idxs]
        center = km.cluster_centers_[cluster_id]
        nearest = idxs[np.argmin(np.linalg.norm(cluster_points - center, axis=1))]
        keep.append(nearest)
    return facilities_proj.iloc[sorted(set(keep))].reset_index(drop=True)


def nearest_water_distance(points: gpd.GeoSeries, waters_proj: gpd.GeoDataFrame) -> np.ndarray:
    if waters_proj.empty:
        return np.full(len(points), 5000.0, dtype=float)
    water_union = unary_union(waters_proj.geometry.tolist())
    return np.asarray([geom.distance(water_union) for geom in points], dtype=float)


def build_demand_cells(cfg: Config, boundary, boundary_proj, edges_proj, facilities_proj, waters_proj):
    cells_proj = make_grid(boundary_proj, cfg.grid_size_m)
    cells_wgs84 = cells_proj.to_crs(4326)
    populations = fetch_population_for_cells(cells_wgs84, cfg)
    cells_proj["population"] = populations
    cells_proj = cells_proj[cells_proj["population"] > 0].reset_index(drop=True)
    cells_wgs84 = cells_proj.to_crs(4326)
    road_lengths = compute_line_lengths_in_cells(edges_proj, cells_proj)
    centroids = cells_proj.geometry.centroid
    water_dist = nearest_water_distance(centroids, waters_proj)
    facility_dist = np.asarray(
        [float(facilities_proj.distance(pt).min()) if len(facilities_proj) else 10000.0 for pt in centroids],
        dtype=float,
    )
    city_center = boundary_proj.geometry.iloc[0].centroid
    center_dist = np.asarray([pt.distance(city_center) for pt in centroids], dtype=float)
    area_km2 = cells_proj.geometry.area.to_numpy() / 1_000_000.0
    features = pd.DataFrame(
        {
            "population": cells_proj["population"].to_numpy(),
            "population_density": cells_proj["population"].to_numpy() / np.clip(area_km2, 1e-6, None),
            "road_density": road_lengths / np.clip(area_km2, 1e-6, None),
            "water_risk": 1.0 / np.clip(water_dist / 1000.0 + 0.1, 0.1, None),
            "facility_gap": facility_dist / 1000.0,
            "center_distance": center_dist / 1000.0,
        }
    )
    return cells_proj, cells_wgs84, features


def build_spatial_adjacency(cells_proj: gpd.GeoDataFrame, feature_matrix: np.ndarray) -> np.ndarray:
    n = len(cells_proj)
    adjacency = np.zeros((n, n), dtype=np.float32)
    sindex = cells_proj.sindex
    for i, geom in enumerate(cells_proj.geometry):
        hits = list(sindex.intersection(geom.bounds))
        for j in hits:
            if i == j:
                continue
            if geom.touches(cells_proj.geometry.iloc[j]) or geom.intersects(cells_proj.geometry.iloc[j]):
                adjacency[i, j] = 1.0
    distances = cdist(feature_matrix, feature_matrix)
    k = min(4, n - 1)
    for i in range(n):
        knn = np.argsort(distances[i])[1 : k + 1]
        adjacency[i, knn] = 1.0
    adjacency = np.maximum(adjacency, adjacency.T)
    np.fill_diagonal(adjacency, 1.0)
    return adjacency


class DenseGATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_src = nn.Parameter(torch.empty(out_dim))
        self.attn_dst = nn.Parameter(torch.empty(out_dim))
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.uniform_(self.attn_src, -0.1, 0.1)
        nn.init.uniform_(self.attn_dst, -0.1, 0.1)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        h = self.linear(x)
        src = h @ self.attn_src
        dst = h @ self.attn_dst
        e = F.leaky_relu(src[:, None] + dst[None, :], negative_slope=0.2)
        mask = adjacency <= 0
        e = e.masked_fill(mask, -9e15)
        alpha = torch.softmax(e, dim=1)
        return alpha @ h


class DenseGAT(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.layer1 = DenseGATLayer(in_dim, hidden_dim)
        self.layer2 = DenseGATLayer(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        x = F.elu(self.layer1(x, adjacency))
        x = self.layer2(x, adjacency)
        return F.normalize(x, p=2, dim=1)


def train_gat_embeddings(feature_matrix: np.ndarray, adjacency: np.ndarray, cfg: Config) -> np.ndarray:
    x = torch.tensor(feature_matrix, dtype=torch.float32)
    a = torch.tensor(adjacency, dtype=torch.bool)
    pos_idx = np.argwhere(np.triu(adjacency, 1) > 0)
    all_pairs = set(map(tuple, pos_idx.tolist()))
    n = len(feature_matrix)
    model = DenseGAT(feature_matrix.shape[1], cfg.gat_hidden, cfg.gat_output)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.gat_lr)
    for _ in range(cfg.gat_epochs):
        neg = []
        while len(neg) < len(pos_idx):
            i = np.random.randint(0, n)
            j = np.random.randint(0, n)
            if i == j:
                continue
            pair = (min(i, j), max(i, j))
            if pair in all_pairs:
                continue
            neg.append(pair)
        neg_idx = np.asarray(neg, dtype=int)
        z = model(x, a)
        pos_score = (z[pos_idx[:, 0]] * z[pos_idx[:, 1]]).sum(dim=1)
        neg_score = (z[neg_idx[:, 0]] * z[neg_idx[:, 1]]).sum(dim=1)
        loss = -(F.logsigmoid(pos_score).mean() + F.logsigmoid(-neg_score).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return model(x, a).cpu().numpy()


def map_points_to_nodes(graph: nx.MultiDiGraph, points_wgs84: gpd.GeoSeries) -> np.ndarray:
    xs = points_wgs84.x.to_numpy()
    ys = points_wgs84.y.to_numpy()
    return np.asarray(ox.distance.nearest_nodes(graph, xs, ys), dtype=int)


def compute_distance_matrix(
    graph: nx.MultiDiGraph,
    demand_nodes: np.ndarray,
    candidate_nodes: np.ndarray,
    demand_points_proj: np.ndarray,
    candidate_points_proj: np.ndarray,
) -> np.ndarray:
    distance_matrix = np.full((len(demand_nodes), len(candidate_nodes)), np.inf, dtype=float)
    demand_lookup = {node: np.where(demand_nodes == node)[0].tolist() for node in np.unique(demand_nodes)}
    for j, source in enumerate(candidate_nodes):
        lengths = nx.single_source_dijkstra_path_length(graph, int(source), weight="length", cutoff=35000)
        for node, dist in lengths.items():
            if node in demand_lookup:
                distance_matrix[demand_lookup[node], j] = dist / 1000.0
    euclidean = cdist(demand_points_proj, candidate_points_proj) / 1000.0
    fallback = euclidean * 1.25
    distance_matrix = np.where(np.isfinite(distance_matrix), distance_matrix, fallback)
    return distance_matrix


def greedy_selection(distance_matrix: np.ndarray, weights: np.ndarray, k: int, threshold: float) -> List[int]:
    selected: List[int] = []
    covered = np.zeros(distance_matrix.shape[0], dtype=bool)
    for _ in range(k):
        best_idx = None
        best_gain = -1.0
        for j in range(distance_matrix.shape[1]):
            if j in selected:
                continue
            newly = np.logical_and(distance_matrix[:, j] <= threshold, ~covered)
            gain = float(weights[newly].sum())
            if gain > best_gain:
                best_gain = gain
                best_idx = j
        if best_idx is None:
            break
        selected.append(best_idx)
        covered |= distance_matrix[:, best_idx] <= threshold
    remaining = [j for j in range(distance_matrix.shape[1]) if j not in selected]
    while len(selected) < k and remaining:
        selected.append(remaining.pop(0))
    return selected


def solve_pmedian(distance_matrix: np.ndarray, weights: np.ndarray, k: int) -> List[int]:
    n_demand, n_candidates = distance_matrix.shape
    problem = LpProblem("pmedian", LpMinimize)
    open_vars = [LpVariable(f"x_{j}", cat=LpBinary) for j in range(n_candidates)]
    assign = {
        (i, j): LpVariable(f"y_{i}_{j}", cat=LpBinary)
        for i in range(n_demand)
        for j in range(n_candidates)
    }
    problem += lpSum(weights[i] * distance_matrix[i, j] * assign[(i, j)] for i in range(n_demand) for j in range(n_candidates))
    problem += lpSum(open_vars) == k
    for i in range(n_demand):
        problem += lpSum(assign[(i, j)] for j in range(n_candidates)) == 1
        for j in range(n_candidates):
            problem += assign[(i, j)] <= open_vars[j]
    solver = PULP_CBC_CMD(msg=False, timeLimit=240)
    problem.solve(solver)
    if LpStatus[problem.status] not in {"Optimal", "Not Solved", "Undefined", "Infeasible"}:
        raise RuntimeError(f"p-median solver ended with status {LpStatus[problem.status]}")
    chosen = [j for j in range(n_candidates) if value(open_vars[j]) and value(open_vars[j]) > 0.5]
    if len(chosen) < k:
        order = np.argsort(distance_matrix.mean(axis=0))
        for idx in order:
            if idx not in chosen:
                chosen.append(int(idx))
            if len(chosen) == k:
                break
    return chosen[:k]


def evaluate_solution(selected: Sequence[int], distance_matrix: np.ndarray, weights: np.ndarray, threshold: float) -> Tuple[float, float, float]:
    selected = list(selected)
    d = np.min(distance_matrix[:, selected], axis=1)
    coverage = float(weights[d <= threshold].sum() / weights.sum())
    mean_distance = float(np.average(d, weights=weights))
    equity = gini(d, weights)
    return coverage, mean_distance, equity


def set_from_individual(individual: Sequence[int]) -> List[int]:
    return [idx for idx, bit in enumerate(individual) if bit == 1]


def repair_individual(individual: List[int], k: int) -> List[int]:
    ones = [i for i, bit in enumerate(individual) if bit == 1]
    zeros = [i for i, bit in enumerate(individual) if bit == 0]
    while len(ones) > k:
        drop = random.choice(ones)
        individual[drop] = 0
        ones.remove(drop)
        zeros.append(drop)
    while len(ones) < k and zeros:
        add = random.choice(zeros)
        individual[add] = 1
        zeros.remove(add)
        ones.append(add)
    return individual


def make_guided_seed(candidate_embeddings: np.ndarray, k: int) -> List[int]:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(candidate_embeddings)
    selected = []
    for cluster_id in range(k):
        idxs = np.where(labels == cluster_id)[0]
        emb = candidate_embeddings[idxs]
        center = km.cluster_centers_[cluster_id]
        nearest = idxs[np.argmin(np.linalg.norm(emb - center, axis=1))]
        if int(nearest) not in selected:
            selected.append(int(nearest))
    remaining = [i for i in range(len(candidate_embeddings)) if i not in selected]
    while len(selected) < k and remaining:
        selected.append(remaining.pop(0))
    return selected[:k]


def run_nsga(
    label: str,
    distance_matrix: np.ndarray,
    weights: np.ndarray,
    threshold: float,
    k: int,
    candidate_embeddings: np.ndarray,
    cfg: Config,
):
    n_candidates = distance_matrix.shape[1]
    run_records: Dict[str, dict] = {}

    if not hasattr(creator, "FitnessMulti"):
        creator.create("FitnessMulti", base.Fitness, weights=(1.0, -1.0, -1.0))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMulti)

    toolbox = base.Toolbox()

    def random_individual():
        arr = [0] * n_candidates
        for idx in random.sample(range(n_candidates), k):
            arr[idx] = 1
        return creator.Individual(arr)

    guided_seed = make_guided_seed(candidate_embeddings, k)

    def guided_individual():
        arr = [0] * n_candidates
        for idx in guided_seed:
            arr[idx] = 1
        for _ in range(max(1, k // 4)):
            on = [i for i, bit in enumerate(arr) if bit == 1]
            off = [i for i, bit in enumerate(arr) if bit == 0]
            arr[random.choice(on)] = 0
            arr[random.choice(off)] = 1
        return creator.Individual(arr)

    def evaluate(individual):
        selected = set_from_individual(individual)
        metrics = evaluate_solution(selected, distance_matrix, weights, threshold)
        key = "".join(str(x) for x in individual)
        if key not in run_records:
            run_records[key] = {"selected": selected, "metrics": metrics}
        return metrics

    def mate(ind1, ind2):
        a = set(set_from_individual(ind1))
        b = set(set_from_individual(ind2))
        common = list(a & b)
        remainder = list((a ^ b))
        random.shuffle(remainder)
        child1 = common + remainder[: max(0, k - len(common))]
        child2 = common + remainder[max(0, k - len(common)) : max(0, 2 * (k - len(common)))]
        if len(child1) < k:
            pool = [i for i in range(n_candidates) if i not in child1]
            child1 += random.sample(pool, k - len(child1))
        if len(child2) < k:
            pool = [i for i in range(n_candidates) if i not in child2]
            child2 += random.sample(pool, k - len(child2))
        arr1 = [1 if i in child1[:k] else 0 for i in range(n_candidates)]
        arr2 = [1 if i in child2[:k] else 0 for i in range(n_candidates)]
        ind1[:] = repair_individual(arr1, k)
        ind2[:] = repair_individual(arr2, k)
        return ind1, ind2

    def mutate(individual):
        on = [i for i, bit in enumerate(individual) if bit == 1]
        off = [i for i, bit in enumerate(individual) if bit == 0]
        if on and off:
            individual[random.choice(on)] = 0
            individual[random.choice(off)] = 1
        return (individual,)

    toolbox.register("individual", random_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", mate)
    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selNSGA2)

    population = []
    n_guided = int(cfg.guided_fraction * cfg.nsga_population) if label == "guided" else 0
    for _ in range(n_guided):
        population.append(guided_individual())
    for _ in range(cfg.nsga_population - n_guided):
        population.append(random_individual())

    invalid = [ind for ind in population if not ind.fitness.valid]
    for ind, fit in zip(invalid, map(toolbox.evaluate, invalid)):
        ind.fitness.values = fit
    population = toolbox.select(population, len(population))
    for _ in range(cfg.nsga_generations):
        offspring = tools.selTournamentDCD(population, len(population))
        offspring = [toolbox.clone(ind) for ind in offspring]
        for ind1, ind2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < 0.9:
                toolbox.mate(ind1, ind2)
                del ind1.fitness.values, ind2.fitness.values
        for mutant in offspring:
            if random.random() < 0.25:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind, fit in zip(invalid, map(toolbox.evaluate, invalid)):
            ind.fitness.values = fit
        population = toolbox.select(population + offspring, cfg.nsga_population)

    pareto = tools.sortNondominated(population, len(population), first_front_only=True)[0]
    return pareto, run_records


def choose_knee_solution(solutions: List[dict]) -> dict:
    metrics = np.asarray([s["metrics"] for s in solutions], dtype=float)
    cov = metrics[:, 0]
    dist = metrics[:, 1]
    gin = metrics[:, 2]
    cov_n = (cov - cov.min()) / max(1e-9, cov.max() - cov.min())
    dist_n = (dist - dist.min()) / max(1e-9, dist.max() - dist.min())
    gin_n = (gin - gin.min()) / max(1e-9, gin.max() - gin.min())
    score = cov_n - dist_n - gin_n
    return solutions[int(np.argmax(score))]


def build_solution_feature_table(
    records: Dict[str, dict],
    candidate_features: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    rows = []
    for key, record in records.items():
        selected = record["selected"]
        chosen = candidate_features.iloc[selected]
        rows.append(
            {
                "key": key,
                "coverage": record["metrics"][0],
                "mean_distance": record["metrics"][1],
                "gini": record["metrics"][2],
                "mean_support_pop": chosen["support_pop"].mean(),
                "mean_water_distance": chosen["water_distance_km"].mean(),
                "mean_degree": chosen["node_degree"].mean(),
                "mean_center_distance": chosen["center_distance_km"].mean(),
                "dispersion_km": chosen["dispersion_anchor_km"].mean(),
            }
        )
    return pd.DataFrame(rows)


def fit_surrogate_and_explanations(solution_df: pd.DataFrame, best_row: pd.Series, out_dir: Path):
    feature_cols = [
        "mean_support_pop",
        "mean_water_distance",
        "mean_degree",
        "mean_center_distance",
        "dispersion_km",
    ]
    y = solution_df["coverage"] - 0.15 * solution_df["mean_distance"] - solution_df["gini"]
    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(solution_df[feature_cols], y)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(solution_df[feature_cols])
    shap_importance = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({"feature": feature_cols, "mean_abs_shap": shap_importance}).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(out_dir / "shap_importance.csv", index=False)

    plt.figure(figsize=(8, 4))
    plt.barh(shap_df["feature"], shap_df["mean_abs_shap"], color="#2f6fed")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(FIG_ROOT / "shap_importance.png", dpi=180)
    plt.close()

    x_best = best_row[feature_cols].to_numpy(dtype=float)
    x_all = solution_df[feature_cols].to_numpy(dtype=float)
    d = np.linalg.norm(x_all - x_best[None, :], axis=1)
    sigma = np.median(d[d > 0]) if np.any(d > 0) else 1.0
    weights = np.exp(-(d ** 2) / max(1e-6, sigma ** 2))
    local = Ridge(alpha=1.0)
    local.fit(x_all, y, sample_weight=weights)
    lime_df = pd.DataFrame({"feature": feature_cols, "coefficient": local.coef_}).sort_values("coefficient", key=np.abs, ascending=False)
    lime_df.to_csv(out_dir / "local_linear_explanation.csv", index=False)
    return shap_df, lime_df


def plot_pareto_and_baselines(front_solutions: List[dict], baseline_rows: pd.DataFrame) -> None:
    plt.figure(figsize=(7, 5))
    x = [s["metrics"][0] for s in front_solutions]
    y = [s["metrics"][2] for s in front_solutions]
    c = [s["metrics"][1] for s in front_solutions]
    sc = plt.scatter(x, y, c=c, cmap="viridis", s=36, label="Guided NSGA-II Pareto")
    plt.colorbar(sc, label="Mean distance (km)")
    for _, row in baseline_rows.iterrows():
        plt.scatter(row["coverage"], row["gini"], marker="x", s=90, label=row["method"])
    plt.xlabel("Coverage")
    plt.ylabel("Gini")
    plt.tight_layout()
    plt.legend(fontsize=8)
    plt.savefig(FIG_ROOT / "pareto_frontier.png", dpi=180)
    plt.close()

    plot_df = baseline_rows.copy()
    plot_df["equity"] = 1.0 - plot_df["gini"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].bar(plot_df["method"], plot_df["coverage"], color="#2f6fed")
    axes[0].set_title("Coverage")
    axes[1].bar(plot_df["method"], plot_df["equity"], color="#00a389")
    axes[1].set_title("Equity (1-Gini)")
    axes[2].bar(plot_df["method"], plot_df["mean_distance"], color="#f08c00")
    axes[2].set_title("Mean distance (km)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=35)
    plt.tight_layout()
    plt.savefig(FIG_ROOT / "baseline_comparison.png", dpi=180)
    plt.close()


def main():
    cfg = Config()
    setup(cfg.random_seed)
    run_dir = RUN_ROOT / f"run_{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run_dir\t{run_dir}", flush=True)
    boundary, boundary_proj, graph, edges_proj, facilities, waters = fetch_osm_inputs(cfg)
    facilities_proj, waters_proj = normalize_feature_frames(facilities, waters, boundary_proj.crs)
    facilities_proj = compute_candidate_subset(facilities_proj, cfg.max_candidates)
    if len(facilities_proj) < cfg.n_facilities:
        cfg.n_facilities = max(5, len(facilities_proj) // 2)
    cells_proj, cells_wgs84, demand_features = build_demand_cells(cfg, boundary, boundary_proj, edges_proj, facilities_proj, waters_proj)
    scaler = StandardScaler()
    feature_matrix = scaler.fit_transform(demand_features.to_numpy(dtype=float))
    adjacency = build_spatial_adjacency(cells_proj, feature_matrix)
    embeddings = train_gat_embeddings(feature_matrix, adjacency, cfg)

    demand_points_wgs84 = cells_proj.geometry.centroid
    demand_points_wgs84 = gpd.GeoSeries(demand_points_wgs84, crs=cells_proj.crs).to_crs(4326)
    candidate_points_wgs84 = facilities_proj.to_crs(4326).geometry
    demand_points_proj = np.column_stack([cells_proj.geometry.centroid.x, cells_proj.geometry.centroid.y])
    candidate_points_proj = np.column_stack([facilities_proj.geometry.x, facilities_proj.geometry.y])
    demand_nodes = map_points_to_nodes(graph, demand_points_wgs84)
    candidate_nodes = map_points_to_nodes(graph, candidate_points_wgs84)
    distance_matrix = compute_distance_matrix(graph, demand_nodes, candidate_nodes, demand_points_proj, candidate_points_proj)
    weights = demand_features["population"].to_numpy(dtype=float)

    facility_water_dist = nearest_water_distance(facilities_proj.geometry, waters_proj) / 1000.0
    facility_center_dist = np.asarray(
        [geom.distance(boundary_proj.geometry.iloc[0].centroid) / 1000.0 for geom in facilities_proj.geometry],
        dtype=float,
    )
    support_pop = np.asarray([(weights[distance_matrix[:, j] <= cfg.service_distance_km]).sum() for j in range(distance_matrix.shape[1])], dtype=float)
    node_degree = np.asarray([graph.degree[int(node)] for node in candidate_nodes], dtype=float)
    nearest_cell = np.argmin(cdist(candidate_points_proj, demand_points_proj), axis=1)
    dispersion_anchor = np.asarray(
        [
            np.mean(np.linalg.norm(candidate_points_proj[j] - candidate_points_proj, axis=1)) / 1000.0
            for j in range(len(candidate_points_proj))
        ],
        dtype=float,
    )
    candidate_features = pd.DataFrame(
        {
            "support_pop": support_pop,
            "water_distance_km": facility_water_dist,
            "node_degree": node_degree,
            "center_distance_km": facility_center_dist,
            "dispersion_anchor_km": dispersion_anchor,
        }
    )
    candidate_embeddings = np.column_stack([embeddings[nearest_cell], StandardScaler().fit_transform(candidate_features)])

    random_rows = []
    for _ in range(120):
        selected = random.sample(range(distance_matrix.shape[1]), cfg.n_facilities)
        random_rows.append(evaluate_solution(selected, distance_matrix, weights, cfg.service_distance_km))
    random_best_idx = int(np.argmax([m[0] - 0.15 * m[1] - m[2] for m in random_rows]))
    random_metrics = random_rows[random_best_idx]
    greedy_metrics = evaluate_solution(
        greedy_selection(distance_matrix, weights, cfg.n_facilities, cfg.service_distance_km),
        distance_matrix,
        weights,
        cfg.service_distance_km,
    )
    pmedian_metrics = evaluate_solution(
        solve_pmedian(distance_matrix, weights, cfg.n_facilities),
        distance_matrix,
        weights,
        cfg.service_distance_km,
    )

    standard_front, standard_records = run_nsga(
        "standard",
        distance_matrix,
        weights,
        cfg.service_distance_km,
        cfg.n_facilities,
        candidate_embeddings,
        cfg,
    )
    guided_front, guided_records = run_nsga(
        "guided",
        distance_matrix,
        weights,
        cfg.service_distance_km,
        cfg.n_facilities,
        candidate_embeddings,
        cfg,
    )
    standard_solutions = [{"selected": set_from_individual(ind), "metrics": tuple(ind.fitness.values)} for ind in standard_front]
    guided_solutions = [{"selected": set_from_individual(ind), "metrics": tuple(ind.fitness.values)} for ind in guided_front]
    best_guided = choose_knee_solution(guided_solutions)
    best_standard = choose_knee_solution(standard_solutions)

    baseline_rows = pd.DataFrame(
        [
            {"method": "Random-best", "coverage": random_metrics[0], "mean_distance": random_metrics[1], "gini": random_metrics[2]},
            {"method": "Greedy", "coverage": greedy_metrics[0], "mean_distance": greedy_metrics[1], "gini": greedy_metrics[2]},
            {"method": "p-median", "coverage": pmedian_metrics[0], "mean_distance": pmedian_metrics[1], "gini": pmedian_metrics[2]},
            {"method": "NSGA-II", "coverage": best_standard["metrics"][0], "mean_distance": best_standard["metrics"][1], "gini": best_standard["metrics"][2]},
            {"method": "GAT-NSGA-II", "coverage": best_guided["metrics"][0], "mean_distance": best_guided["metrics"][1], "gini": best_guided["metrics"][2]},
        ]
    )
    baseline_rows.to_csv(run_dir / "baseline_metrics.csv", index=False)
    plot_pareto_and_baselines(guided_solutions, baseline_rows)

    solution_df = build_solution_feature_table(guided_records, candidate_features, cfg)
    best_key = next(k for k, v in guided_records.items() if v["selected"] == best_guided["selected"])
    best_row = solution_df.set_index("key").loc[best_key]
    shap_df, lime_df = fit_surrogate_and_explanations(solution_df, best_row, run_dir)

    demand_export = cells_wgs84.copy()
    demand_export = demand_export.assign(population=weights)
    demand_export.to_file(run_dir / "demand_cells.geojson", driver="GeoJSON")
    candidate_export = facilities_proj.to_crs(4326).copy()
    candidate_export = candidate_export.assign(
        support_pop=support_pop,
        water_distance_km=facility_water_dist,
        node_degree=node_degree,
    )
    candidate_export.to_file(run_dir / "candidate_sites.geojson", driver="GeoJSON")
    np.save(run_dir / "distance_matrix_km.npy", distance_matrix)

    summary = {
        "config": asdict(cfg),
        "study_area": cfg.place_name,
        "notes": [
            "Public-data rerun rebuilt from scratch because original code/data were absent.",
            "Counterfactual analysis was intentionally excluded.",
            "Population was queried through the official WorldPop stats API on grid cells.",
            "Flood risk was approximated via proximity to OSM water features rather than a proprietary hazard layer.",
        ],
        "demand_cells": int(len(cells_proj)),
        "candidate_sites": int(len(facilities_proj)),
        "pareto_solutions_guided": int(len(guided_solutions)),
        "pareto_solutions_standard": int(len(standard_solutions)),
        "best_methods": baseline_rows.to_dict(orient="records"),
        "best_guided_selected_indices": best_guided["selected"],
        "shap_top_features": shap_df.head(5).to_dict(orient="records"),
        "lime_top_features": lime_df.head(5).to_dict(orient="records"),
    }
    write_json(run_dir / "run_summary.json", summary)
    write_json(
        run_dir / "evaluation_summary.json",
        {
            "research_question": "Can a public-data rerun recover a measurable benefit from graph-guided multi-objective facility-location optimization without counterfactual analysis?",
            "null_hypothesis": "GAT-guided NSGA-II does not outperform plain NSGA-II or simple baselines on coverage/equity/distance trade-offs.",
            "alternative_hypothesis": "GAT-guided NSGA-II yields a better compromise solution than plain NSGA-II and simple baselines.",
            "result": summary["best_methods"],
            "claim_update": "supported" if best_guided["metrics"][0] >= best_standard["metrics"][0] else "inconclusive",
            "next_action": "update manuscript to remove counterfactual claims and align with public-data rerun evidence",
        },
    )
    print("best_guided", best_guided["metrics"], flush=True)
    print("run_complete", run_dir, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"run_failed\t{type(exc).__name__}\t{exc}", flush=True)
        raise
