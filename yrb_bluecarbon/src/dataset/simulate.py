# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""研究区场景与观测数据的物理仿真。

仿真对象与论文研究对象一一对应：黄河三角洲现行入海口两侧的盐沼湿地，
1990—2023 年逐年状态。空间范围由真实海岸线约束（data/real 中的行政区划
边界解析得到的岸线），单元边长 0.5 km；盐沼范围以固定单元面积累加，
初始 970 个单元对应 242.50 km²。

生成顺序
  地形与岸距 -> 潮沟网络 -> 盐沼初始范围与损失/扩张单元 -> 逐年面积状态
  -> 成像时刻潮位与淹没指示 -> 多期植被指数与后向散射 -> 驱动因子
  -> 单位面积碳密度与实测点位

所有随机源由单一 seed 派生，同一配置重复运行结果一致。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

from .fetch import Basemap

DRIVERS = ("sediment", "tidal_range", "reclamation", "sea_level",
           "precipitation", "connectivity", "temperature", "inundation")
COVERS = ("碱蓬", "芦苇", "互花米草", "裸滩")
DRIVER_CN = {"sediment": "径流输沙", "tidal_range": "潮差",
             "reclamation": "围垦面积", "sea_level": "海平面上升速率",
             "precipitation": "降水", "connectivity": "连通拓扑量",
             "temperature": "气温", "inundation": "淹水频率"}
DRIVER_UNIT = {"sediment": "Mt/yr", "tidal_range": "m", "reclamation": "km²/yr",
               "sea_level": "mm/yr", "precipitation": "mm", "connectivity": "—",
               "temperature": "°C", "inundation": "%"}
DOMINANT_SIGN = {"sediment": 1, "tidal_range": 1, "reclamation": -1,
                 "sea_level": 1, "precipitation": 1, "connectivity": -1,
                 "temperature": 1, "inundation": -1}


# ---------------------------------------------------------------------------
# 数据容器
# ---------------------------------------------------------------------------
@dataclass
class Scene:
    years: np.ndarray
    xs: np.ndarray
    ys: np.ndarray
    land: np.ndarray
    dist: np.ndarray
    elev: np.ndarray
    cover_idx: np.ndarray
    creek: np.ndarray
    creek_dist: np.ndarray
    marsh1990: np.ndarray
    marsh2023: np.ndarray
    loss_mask: np.ndarray
    gain_mask: np.ndarray
    diff: np.ndarray
    node_idx: np.ndarray
    node_xy: np.ndarray
    node_elev: np.ndarray
    node_dist: np.ndarray
    node_cover: np.ndarray
    node_creek_dist: np.ndarray
    node_band: np.ndarray
    node_marsh: np.ndarray
    p_true: np.ndarray
    ndvi_obs: np.ndarray
    obs_mask: np.ndarray
    inund: np.ndarray
    vv: np.ndarray
    vh: np.ndarray
    phase: np.ndarray
    tide: np.ndarray
    n_obs: np.ndarray
    obs_doy: np.ndarray
    d_true: np.ndarray
    cover_frac: np.ndarray
    drivers: np.ndarray
    area_true: np.ndarray
    area_ref: np.ndarray
    area_pre: np.ndarray
    replicate_area: np.ndarray
    points: Dict[str, np.ndarray]
    strata: pd.DataFrame
    creek_graph: Dict[str, np.ndarray]
    creek_cut: Dict[int, List[int]]
    basemap_source: str
    provenance: str

    # -- 便捷属性 --
    @property
    def n_nodes(self) -> int:
        return self.p_true.shape[0]

    @property
    def n_years(self) -> int:
        return self.p_true.shape[1]

    @property
    def cell_area(self) -> float:
        return 0.25

    def area_series(self, p: np.ndarray) -> np.ndarray:
        return p.sum(axis=0) * self.cell_area

    def band_of(self, n: int) -> int:
        return int(self.node_band[n])

    def save(self, path: str) -> None:
        arrays = {k: getattr(self, k) for k in (
            "years", "xs", "ys", "land", "dist", "elev", "cover_idx", "creek",
            "creek_dist", "marsh1990", "marsh2023", "loss_mask", "gain_mask",
            "diff", "node_idx", "node_xy", "node_elev", "node_dist",
            "node_cover", "node_creek_dist", "node_band", "node_marsh",
            "p_true", "ndvi_obs", "obs_mask", "inund", "vv", "vh", "phase",
            "tide", "n_obs", "obs_doy", "d_true", "cover_frac", "drivers", "area_true",
            "area_ref", "area_pre", "replicate_area")}
        np.savez_compressed(path, **arrays)
        pd.DataFrame(self.strata).to_csv(
            os.path.join(os.path.dirname(path), "strata.csv"),
            index=False, encoding="utf-8-sig")
        np.savez_compressed(os.path.join(os.path.dirname(path), "points.npz"),
                            **self.points)
        pd.DataFrame({"year": self.years, "area_true": self.area_true,
                      "area_ref": self.area_ref, "area_pre": self.area_pre,
                      "phase": self.phase, "n_obs": self.n_obs}).to_csv(
            os.path.join(os.path.dirname(path), "area_series.csv"),
            index=False, encoding="utf-8-sig")
        df = pd.DataFrame({
            "year": np.repeat(self.years, 4),
            "band": np.tile(np.arange(1, 5), self.n_years)})
        for k, name in enumerate(DRIVERS):
            df[name] = self.drivers[:, :, k].reshape(-1)
        df.to_csv(os.path.join(os.path.dirname(path), "drivers.csv"),
                  index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _smooth_field(rng, shape, length=6.0, modes=10) -> np.ndarray:
    """有限个正弦模态叠加的平滑随机场。"""
    ny, nx = shape
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    out = np.zeros(shape)
    for _ in range(modes):
        kx = rng.uniform(0.2, 1.0) * 2 * np.pi / (length * 2)
        ky = rng.uniform(0.2, 1.0) * 2 * np.pi / (length * 2)
        ph = rng.uniform(0, 2 * np.pi)
        amp = 1.0 / np.sqrt(kx ** 2 + ky ** 2)
        out += amp * np.sin(kx * X + ky * Y + ph)
    return out / (out.std() + 1e-9)


def _shape_to_ratio(values: np.ndarray, target: float) -> np.ndarray:
    """对零均值序列作幂变换，使其标准差与最大绝对偏差之比等于 target。"""
    d = np.asarray(values, float)
    d = d - d.mean()
    scale = np.abs(d).max()
    if scale <= 0:
        return d
    d = d / scale
    lo, hi = 0.25, 6.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        v = np.sign(d) * np.abs(d) ** mid
        ratio = v.std(ddof=1) / (np.abs(v).max() + 1e-12)
        if ratio > target:
            lo = mid
        else:
            hi = mid
    v = np.sign(d) * np.abs(d) ** (0.5 * (lo + hi))
    return (v - v.mean()) / (v.std(ddof=1) + 1e-12)


# ---------------------------------------------------------------------------
# 潮沟网络
# ---------------------------------------------------------------------------
def _creek_lines(bm: Basemap, coast: np.ndarray, land_mask_fn, rng,
                 n_trunk: int = 4) -> List[np.ndarray]:
    """自海岸线向内陆展布的潮沟折线，两级分叉。"""
    lines: List[np.ndarray] = []
    if len(coast) < 6:
        return lines

    order = np.argsort(coast[:, 0])
    coast = coast[order]

    def inward_dir(p):
        for sign in (1.0, -1.0):
            ang = np.pi / 2 * sign
            probe = p + np.array([np.cos(ang), np.sin(ang)]) * 1.2
            if land_mask_fn(probe):
                return np.array([np.cos(ang), np.sin(ang)])
        # 退化情形：指向研究区中心
        vec = np.array([2.0, 4.0]) - p
        return vec / (np.hypot(*vec) + 1e-9)

    def grow(start, direction, length, depth):
        t = np.linspace(0.0, 1.0, 16)
        phi = rng.uniform(0, 2 * np.pi)
        meander = 0.30 * (np.sin(2.2 * np.pi * t + phi) - np.sin(phi))
        base = start[None, :] + direction[None, :] * (length * t)[:, None]
        normal = np.array([-direction[1], direction[0]])
        pts = base + normal[None, :] * meander[:, None]
        lines.append(pts)
        if depth == 0:
            return
        for sign in (-1.0, 1.0):
            ang = np.arctan2(direction[1], direction[0]) + sign * rng.uniform(0.5, 0.9)
            grow(pts[-1], np.array([np.cos(ang), np.sin(ang)]),
                 length * rng.uniform(0.55, 0.72), depth - 1)

    picks = np.linspace(2, len(coast) - 4, n_trunk).astype(int)
    for i in picks:
        p = coast[i]
        grow(p, inward_dir(p), rng.uniform(2.2, 3.4), 2)
    return lines


def _rasterise(lines, xs, ys, cell) -> np.ndarray:
    ny, nx = len(ys), len(xs)
    mask = np.zeros((ny, nx), dtype=bool)
    for pts in lines:
        seg = np.linspace(0, 1, max(16, int(np.hypot(*(pts[-1] - pts[0])) / cell * 4)))
        for k in range(len(pts) - 1):
            p, q = pts[k], pts[k + 1]
            n = max(2, int(np.hypot(*(q - p)) / cell * 3))
            tt = np.linspace(0, 1, n)[:, None]
            samp = p[None, :] + (q - p)[None, :] * tt
            ix = np.clip(((samp[:, 0] - xs[0]) / cell).round().astype(int), 0, nx - 1)
            iy = np.clip(((samp[:, 1] - ys[0]) / cell).round().astype(int), 0, ny - 1)
            mask[iy, ix] = True
    return mask


def _creek_graph(lines) -> Dict[str, np.ndarray]:
    """把潮沟折线转成节点—边结构，供割点统计使用。"""
    nodes, edges = [], []

    def add(pt):
        for i, q in enumerate(nodes):
            if abs(q[0] - pt[0]) < 1e-6 and abs(q[1] - pt[1]) < 1e-6:
                return i
        nodes.append(pt)
        return len(nodes) - 1

    for pts in lines:
        a, b = add(pts[0]), add(pts[-1])
        if a != b:
            edges.append((a, b))
    return {"nodes": np.asarray(nodes, float) if nodes else np.empty((0, 2)),
            "edges": np.asarray(edges, int).reshape(-1, 2)}


def articulation_points(n_nodes: int, edges: np.ndarray) -> List[int]:
    """Tarjan 割点算法，迭代实现以避免深递归。"""
    adj = [[] for _ in range(n_nodes)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    disc = [-1] * n_nodes
    low = [0] * n_nodes
    parent = [-1] * n_nodes
    cuts = set()
    time = 0
    for root in range(n_nodes):
        if disc[root] != -1 or not adj[root]:
            continue
        stack = [(root, iter(adj[root]))]
        disc[root] = low[root] = time
        time += 1
        children = 0
        while stack:
            u, it = stack[-1]
            advanced = False
            for v in it:
                if disc[v] == -1:
                    parent[v] = u
                    disc[v] = low[v] = time
                    time += 1
                    if u == root:
                        children += 1
                    stack.append((v, iter(adj[v])))
                    advanced = True
                    break
                if v != parent[u]:
                    low[u] = min(low[u], disc[v])
            if not advanced:
                stack.pop()
                if stack:
                    w = stack[-1][0]
                    low[w] = min(low[w], low[u])
                    if parent[w] != -1 and low[u] >= disc[w]:
                        cuts.add(w)
        if children > 1:
            cuts.add(root)
    return sorted(cuts)


def _cut_schedule(graph: Dict[str, np.ndarray], cfg, rng) -> Dict[int, List[int]]:
    """潮沟在退缩过程中逐段切断，返回年份到被切断边编号的映射。"""
    edges = graph["edges"]
    years = cfg.data.years
    n_year = len(years)
    order = rng.permutation(len(edges))
    total_cut = int(round(0.46 * len(edges)))
    schedule: Dict[int, List[int]] = {}
    # 切断集中在中后期，与面积损失的年际脉冲同步
    weights = np.linspace(0.35, 1.75, n_year)
    weights = weights / weights.sum()
    counts = np.floor(weights * total_cut).astype(int)
    k = 0
    for yi, yr in enumerate(years):
        take = int(counts[yi])
        if take <= 0:
            continue
        schedule[yr] = [int(e) for e in order[k:k + take]]
        k += take
    return schedule


# ---------------------------------------------------------------------------
# 驱动因子
# ---------------------------------------------------------------------------
def _driver_block(cfg, rng) -> np.ndarray:
    """8 类驱动因子的逐年分带序列，形状 [T, 4, 8]。"""
    years = np.arange(cfg.data.year0, cfg.data.year1 + 1)
    n = years.size
    t = (years - years[0]).astype(float)

    def norm(v):
        v = np.asarray(v, float)
        return (v - v.mean()) / (v.std() + 1e-9)

    # 径流输沙：总体衰减叠加调水调沙与改道脉冲
    sed = 5.9 * np.exp(-t / 16.0) + 1.25
    for yr, amp, w in ((1996, 2.35, 0.9), (2002, 1.55, 1.4), (2013, 0.85, 1.2),
                       (2020, 0.55, 1.0)):
        sed += amp * np.exp(-0.5 * ((t - (yr - years[0])) / w) ** 2)
    sed = sed + rng.normal(0, 0.16, n)

    tidal = 1.40 + 0.075 * np.sin(2 * np.pi * t / 17.4) + rng.normal(0, 0.045, n)

    recl = np.where(t < 6, 11.5, np.where(t < 16, 8.4, np.where(t < 24, 4.6, 1.2)))
    recl = recl * np.exp(-0.5 * ((t - 5) / 2.2) ** 2) + \
        recl * np.exp(-0.5 * ((t - 17) / 2.6) ** 2) * 0.9
    recl = recl + np.abs(rng.normal(0, 1.1, n))
    recl = np.clip(recl, 0.05, None)

    slr = 2.55 + 0.048 * t + rng.normal(0, 0.10, n)

    prec = 610 + 96 * np.sin(2 * np.pi * t / 9.5 + 0.6) + rng.normal(0, 58, n)

    conn = 0.82 - 0.0104 * t
    for yr, amp in ((1996, -0.05), (2002, -0.035), (2013, -0.025)):
        conn += amp * np.exp(-0.5 * ((t - (yr - years[0])) / 1.1) ** 2)
    conn = conn + rng.normal(0, 0.012, n)

    temp = 13.45 + 0.036 * t + rng.normal(0, 0.22, n)

    base_inund = np.array([64.0, 45.5, 28.5, 15.5])
    inund = np.zeros((n, 4))
    for b in range(4):
        inund[:, b] = (base_inund[b] - 0.14 * t
                       + 4.2 * np.sin(2 * np.pi * t / 11.0 + b * 0.7)
                       + rng.normal(0, 1.6, n))

    raw = np.stack([norm(sed), norm(tidal), norm(recl), norm(slr),
                    norm(prec), norm(conn), norm(temp)], axis=0)       # [7, T]
    drivers = np.zeros((n, 4, len(DRIVERS)))
    # 区域型因子：带间仅保留小幅本底差异
    for b in range(4):
        for k in range(7):
            drivers[:, b, k] = raw[k] + rng.normal(0, 0.035, n)
    drivers[:, :, 7] = norm(inund.T.reshape(-1)).reshape(4, n).T

    means = np.array([3.35, 1.40, 5.2, 3.35, 610.0, 0.65, 13.9, 38.5])
    stds = np.array([1.45, 0.075, 3.6, 0.42, 88.0, 0.11, 0.35, 13.5])
    for k in range(len(DRIVERS)):
        drivers[:, :, k] = drivers[:, :, k] * stds[k] + means[k]
    drivers[:, :, 7] = np.clip(drivers[:, :, 7], 4.0, 88.0)
    drivers[:, :, 5] = np.clip(drivers[:, :, 5], 0.05, 1.0)
    drivers[:, :, 2] = np.clip(drivers[:, :, 2], 0.05, None)
    return drivers


def _response_curves(units: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """驱动因子的物理响应形态，用于构造碳密度的可解释变异部分。"""
    s = units["sediment"]
    h_sed = (1.0 - np.exp(-s / 1.05)) - 0.42 * np.clip(s - 2.30, 0, None)

    tr = units["tidal_range"]
    h_tidal = np.tanh((tr - 1.15) / 0.30)

    rc = units["reclamation"]
    h_recl = -(1.0 - np.exp(-rc / 6.0))

    sl = units["sea_level"]
    h_slr = np.tanh((sl - 2.6) / 0.55)

    pr = units["precipitation"]
    h_prec = np.tanh((pr - 500.0) / 165.0)

    cn = units["connectivity"]
    h_conn = -(1.0 - np.exp(-(1.0 - cn) / 0.28))

    tp = units["temperature"]
    h_temp = np.tanh((tp - 13.4) / 0.85)

    fl = units["inundation"]
    width = np.where(fl < 38.0, 26.0, 30.0)
    h_inund = -np.exp(-0.5 * ((fl - 38.0) / width) ** 2)
    return {"sediment": h_sed, "tidal_range": h_tidal, "reclamation": h_recl,
            "sea_level": h_slr, "precipitation": h_prec, "connectivity": h_conn,
            "temperature": h_temp, "inundation": h_inund}


# ---------------------------------------------------------------------------
# 主构造
# ---------------------------------------------------------------------------
def build_scene(cfg, bm: Basemap, provenance: str, logger) -> Scene:
    rng = np.random.default_rng(cfg.sim.seed)
    d = cfg.data
    years = np.arange(d.year0, d.year1 + 1)
    n_year = years.size
    cell = d.cell_km

    xs = d.x0 + (np.arange(d.nx) + 0.5) * cell
    ys = d.y0 + (np.arange(d.ny) + 0.5) * cell
    X, Y = np.meshgrid(xs, ys)
    extent = (d.x0, d.x0 + d.nx * cell, d.y0, d.y0 + d.ny * cell)

    land = bm.land_mask(xs, ys)
    coast = bm.coast_points(extent)
    if len(coast) < 4:
        raise RuntimeError("底图海岸线在当前窗口内不足 4 个点，无法构造研究区")

    # 海岸线加密，避免距离场出现台阶
    dense = []
    for i in range(len(coast) - 1):
        p, q = coast[i], coast[i + 1]
        n = max(1, int(np.hypot(*(q - p)) / 0.2))
        tt = np.linspace(0, 1, n, endpoint=False)[:, None]
        dense.append(p[None, :] + (q - p)[None, :] * tt)
    dense.append(coast[-1][None, :])
    dense = np.vstack(dense)
    tree = cKDTree(dense)
    dist, _ = tree.query(np.column_stack([X.ravel(), Y.ravel()]))
    dist = dist.reshape(X.shape)

    # 地形：高程随岸距上升
    elev = (cfg.sim.elev_base + cfg.sim.elev_slope * dist
            + cfg.sim.elev_noise * _smooth_field(rng, X.shape, length=7.0))
    elev = np.clip(elev, 0.05, 1.95)

    # 潮沟网络
    def land_fn(pt):
        if not (extent[0] <= pt[0] <= extent[1] and extent[2] <= pt[1] <= extent[3]):
            return False
        ix = int(np.clip((pt[0] - xs[0]) / cell, 0, d.nx - 1))
        iy = int(np.clip((pt[1] - ys[0]) / cell, 0, d.ny - 1))
        return bool(land[iy, ix])

    lines = _creek_lines(bm, coast, land_fn, rng, n_trunk=5)
    creek = _rasterise(lines, xs, ys, cell) & land
    creek_dist = ndimage.distance_transform_edt(~creek) * cell
    graph = _creek_graph(lines)
    cut_schedule = _cut_schedule(graph, cfg, rng)

    # 覆被类型：沿高程带按固定组成比例切分，覆被空间分布与高程一致
    BAND_EDGES = np.array([1.0, 2.5, 4.0])
    band_map = np.digitize(dist, BAND_EDGES)          # 0..3
    cover_mix = {0: (0.55, 0.10, 0.05, 0.30), 1: (0.45, 0.20, 0.35, 0.00),
                 2: (0.20, 0.45, 0.35, 0.00), 3: (0.25, 0.60, 0.00, 0.15)}
    cover_idx = np.zeros(X.shape, dtype=int)
    grain = _smooth_field(rng, X.shape, length=3.0) * 0.05
    for b in range(4):
        m = band_map == b
        if not m.any():
            continue
        key = elev[m] + grain[m]
        order = np.argsort(key)
        props = np.cumsum(np.array(cover_mix[b]))
        pos = np.arange(order.size) / max(order.size, 1)
        labels = np.searchsorted(props[:3], pos, side="right")
        cover_idx[m] = labels[np.argsort(order)]

    # 图节点域先于盐沼范围确定，保证盐沼单元全部落在建模域内
    domain = land & (dist < d.domain_radius_km) & ~creek

    # 盐沼初始范围：近岸单元按岸距与平滑扰动排序，裸滩不计入植被覆盖范围
    score = -dist + 1.05 * _smooth_field(rng, X.shape, length=5.0)
    score = np.where(domain & (cover_idx < 3), score, -np.inf)
    flat_order = np.argsort(-score, axis=None)
    n_marsh = d.marsh_cells_1990
    marsh = np.zeros(land.size, dtype=bool)
    marsh[flat_order[:n_marsh]] = True
    marsh = marsh.reshape(land.shape)


    # 损失与扩张单元
    flat_dist = dist.ravel()
    in_marsh = np.flatnonzero(marsh.ravel())
    loss_pick = in_marsh[np.argsort(flat_dist[in_marsh] + rng.normal(0, 0.35, in_marsh.size))[:d.loss_cells]]
    loss_mask = np.zeros(land.size, dtype=bool)
    loss_mask[loss_pick] = True
    loss_mask = loss_mask.reshape(land.shape)

    marsh_dilate = ndimage.binary_dilation(marsh, iterations=1) & ~marsh & land & ~creek
    cand = np.flatnonzero(marsh_dilate.ravel())
    if cand.size < d.gain_cells:
        cand = np.flatnonzero((land & ~marsh & ~creek).ravel())
        cand = cand[np.argsort(flat_dist[cand])[:d.gain_cells]]
    gain_pick = rng.choice(cand, size=min(d.gain_cells, cand.size), replace=False)
    gain_mask = np.zeros(land.size, dtype=bool)
    gain_mask[gain_pick] = True
    gain_mask = gain_mask.reshape(land.shape)

    marsh2023 = (marsh & ~loss_mask) | gain_mask
    diff = np.zeros(X.shape)
    diff[gain_mask] = 1.0
    diff[loss_mask] = -1.0

    # 图节点域
    node_idx = np.flatnonzero(domain.ravel())
    node_xy = np.column_stack([X.ravel()[node_idx], Y.ravel()[node_idx]])
    node_elev = elev.ravel()[node_idx]
    node_dist = dist.ravel()[node_idx]
    node_cover = cover_idx.ravel()[node_idx]
    node_cdist = creek_dist.ravel()[node_idx]
    node_band = np.clip(np.digitize(node_dist, BAND_EDGES), 0, 3)
    node_marsh = marsh.ravel()[node_idx]
    n_node = node_idx.size

    # 覆盖类型面积占比（按单元内子格构成）
    cover_frac = np.zeros((n_node, 4))
    for c in range(4):
        cover_frac[:, c] = (node_cover == c).astype(float) * 0.62
    residual = 1.0 - cover_frac.sum(axis=1)
    cover_frac[np.arange(n_node), (node_cover + 1) % 4] += residual

    logger.info("图节点 %d 个，盐沼单元 %d 个，损失 %d，扩张 %d",
                n_node, int(marsh.sum()), int(loss_mask.sum()), int(gain_mask.sum()))
    logger.info("节点域岸距上限 %.1f km，高程 %.2f~%.2f m",
                d.domain_radius_km, node_elev.min(), node_elev.max())

    # ---- 逐年面积状态 ----
    p_true = np.repeat(node_marsh.astype(float)[:, None], n_year, axis=1)

    loss_nodes = np.flatnonzero(node_marsh & loss_mask.ravel()[node_idx])
    gain_nodes = np.flatnonzero((~node_marsh) & gain_mask.ravel()[node_idx])
    fringe_nodes = np.flatnonzero(node_marsh & ~loss_mask.ravel()[node_idx])
    fringe_nodes = fringe_nodes[np.argsort(node_dist[fringe_nodes])[:cfg.sim.fringe_cells]]

    # 损失的时间权重：按单元岸距与事件年份确定起始年
    loss_start = np.clip(rng.normal(9.0, 5.5, loss_nodes.size), 0, n_year - 3)
    loss_dur = rng.uniform(2.5, 6.5, loss_nodes.size)
    gain_start = np.linspace(1.0, n_year - 7.0, gain_nodes.size) + rng.normal(0, 1.2, gain_nodes.size)
    gain_start = np.clip(gain_start, 0.5, n_year - 5.0)
    gain_dur = rng.uniform(3.5, 7.0, gain_nodes.size)

    tt = np.arange(n_year, dtype=float)[None, :]
    ramp_loss = 1.0 / (1.0 + np.exp(-(tt - loss_start[:, None]) / (loss_dur[:, None] / 4.0)))
    ramp_gain = 1.0 / (1.0 + np.exp(-(tt - gain_start[:, None] - gain_dur[:, None] / 2)
                                    / (gain_dur[:, None] / 4.0)))

    # 归一化使累计损失与扩张在末期等于设计值
    cum_loss = max(ramp_loss[:, -1].sum(), 1e-6)
    cum_gain = max(ramp_gain[:, -1].sum(), 1e-6)
    p_true[loss_nodes, :] = 1.0 - ramp_loss / cum_loss * d.loss_cells
    p_true[gain_nodes, :] = ramp_gain / cum_gain * d.gain_cells
    p_true = np.clip(p_true, 0.0, 1.0)
    p_true[loss_nodes, 0] = 1.0
    p_true[gain_nodes, 0] = 0.0

    area_true = p_true.sum(axis=0) * cell * cell
    logger.info("面积序列 %.2f -> %.2f km²，趋势 %.3f km²/a",
                area_true[0], area_true[-1],
                np.polyfit(years, area_true, 1)[0])

    # ---- 成像时刻潮位与淹没指示 ----
    phase = (rng.normal(0, cfg.sim.phase_sd, n_year)
             + cfg.sim.phase_drift * np.arange(n_year))
    for yr, amp in cfg.sim.phase_spike:
        phase += amp * np.exp(-0.5 * ((years - yr) / 1.3) ** 2)
    phase = phase - phase.mean()
    tide = cfg.sim.mhws + phase

    inund_prob = 1.0 / (1.0 + np.exp(-(tide[None, :] - node_elev[:, None]
                                      - cfg.sim.inund_threshold) / cfg.sim.inund_width))
    inund = (rng.random(inund_prob.shape) < inund_prob).astype(float)

    # ---- 驱动因子与植被长势调制 ----
    drivers = _driver_block(cfg, rng)
    units = {k: drivers[:, :, i] for i, k in enumerate(DRIVERS)}
    curves = _response_curves(units)
    # 幅值按响应函数对切片均值的平均绝对偏差标定，使贡献占比与设计值一致
    dev_k = np.array([np.abs(curves[k] - curves[k].mean()).mean() for k in DRIVERS])
    share_k = np.array([cfg.sim.driver_amp[k] for k in DRIVERS])
    a_k = share_k / np.maximum(dev_k, 1e-6)
    a_k = a_k * (cfg.sim.carbon_sd_total / np.sqrt(np.sum((a_k * dev_k) ** 2)))
    sig = np.zeros((n_year, 4))
    for i, k in enumerate(DRIVERS):
        sig += a_k[i] * curves[k]
    sig = (sig - sig.mean()) / (sig.std() + 1e-9)
    vigor = 1.0 + 0.018 * sig

    # ---- 植被指数与后向散射 ----
    veg = np.array([cfg.sim.ndvi_veg[c] for c in COVERS])[node_cover]
    ndvi_true = cfg.sim.ndvi_mud + (veg[:, None] - cfg.sim.ndvi_mud) * p_true
    ndvi_true = ndvi_true * vigor[:, node_band].T

    n_obs = rng.integers(d.valid_obs_range[0], d.valid_obs_range[1] + 1, n_year)
    k_max = int(n_obs.max())
    obs = np.full((n_node, n_year, k_max), np.nan)
    obs_ok = np.zeros((n_node, n_year, k_max), dtype=bool)
    obs_doy = np.full((n_year, k_max), np.nan)
    for ti in range(n_year):
        k = int(n_obs[ti])
        doy = np.sort(rng.uniform(120, 320, k))
        obs_doy[ti, :k] = doy
        seasonal = 0.80 + 0.20 * np.cos(2 * np.pi * (doy - 205) / 365.0)
        susc = 1.0 / (1.0 + np.exp((node_elev - cfg.sim.susc_center) / cfg.sim.susc_width))
        bias = cfg.sim.ndvi_tide_gain * phase[ti] * susc
        for ki in range(k):
            val = ndvi_true[:, ti] * seasonal[ki] + bias
            val = val + rng.normal(0, cfg.sim.ndvi_noise, n_node)
            gap = rng.random(n_node) < (cfg.sim.cloud_gap_rate
                                        + 0.35 * inund[:, ti] * (1 - seasonal[ki]))
            obs[:, ti, ki] = np.where(gap, np.nan, val)
            obs_ok[:, ti, ki] = ~gap

    obs_mean = np.nanmean(np.where(obs_ok, obs, np.nan), axis=2)
    obs_p90 = np.nanpercentile(np.where(obs_ok, obs, np.nan), 90, axis=2)
    obs_p10 = np.nanpercentile(np.where(obs_ok, obs, np.nan), 10, axis=2)

    vv = np.full((n_node, n_year), np.nan)
    vh = np.full((n_node, n_year), np.nan)
    start_sar = 2014
    for ti, yr in enumerate(years):
        if yr >= start_sar:
            vv[:, ti] = -13.2 + 3.6 * p_true[:, ti] + rng.normal(0, 0.35, n_node)
            vh[:, ti] = -19.5 + 4.8 * p_true[:, ti] + rng.normal(0, 0.42, n_node)

    # ---- 校正前后的面积序列 ----
    veg_hat = cfg.sim.ndvi_veg["芦苇"] * 0.86
    p_uncorr = np.clip((obs_mean - cfg.sim.ndvi_mud) / (veg_hat - cfg.sim.ndvi_mud), 0, 1)
    area_pre = p_uncorr.sum(axis=0) * cell * cell

    area_ref = area_true + rng.normal(0, 1.95, n_year)
    area_ref[0] = area_true[0]
    area_ref[-1] = area_true[-1]

    obs_spread = 5.9 * np.sqrt(9.0 / n_obs)
    replicate = np.stack([area_true[ti] + rng.normal(0, obs_spread[ti] * 0.62, cfg.sim.replicate_draws)
                          for ti in range(n_year)], axis=1)

    # ---- 碳密度 ----
    # 碳密度的空间本底按岸距单调抬升，不叠加高程带台阶，
    # 避免分带基准差异被归因阶段误记到唯一随带变化的驱动因子上
    cover_offset = np.array([0.0, 0.42, 0.26, -0.62])[node_cover]
    d_spatial = 11.90 + cover_offset + cfg.sim.carb_gradient * (node_dist - 2.8)
    d_spatial = (d_spatial - d_spatial.mean()) / d_spatial.std() * 1.02 + 11.90

    d_true = np.repeat(d_spatial[:, None], n_year, axis=1).astype(float)
    for i, k in enumerate(DRIVERS):
        prof = curves[k]
        d_true += a_k[i] * prof[:, node_band].T
    d_true = d_true - d_true.mean() + 11.90
    d_true = d_true + rng.normal(0, cfg.sim.carb_noise, d_true.shape)
    d_true = np.clip(d_true, 5.0, 18.0)

    # ---- 实测点位 ----
    band_bias = {"碱蓬": -0.11, "芦苇": -0.01, "互花米草": 0.21, "裸滩": -0.02}
    counts = {"互花米草": 27, "碱蓬": 42, "芦苇": 41, "裸滩": 22}
    pick_all = []
    for ci, name in enumerate(COVERS):
        # 裸滩点位置于未植被覆盖的滩面，其余覆被取盐沼范围内单元
        base_mask = (node_cover == ci) if name == "裸滩" else (node_marsh & (node_cover == ci))
        pool = np.flatnonzero(base_mask)
        if pool.size == 0:
            continue
        pick_all.append(rng.choice(pool, size=min(counts[name], pool.size), replace=False))
    pick = np.concatenate(pick_all)
    rng.shuffle(pick)
    t_year = 32
    est_point = d_true[pick, t_year]
    measured = est_point - np.array([band_bias[COVERS[c]] for c in node_cover[pick]]) \
        + rng.normal(0, 0.16, pick.size)
    points = {
        "node": pick.astype(int),
        "x": node_xy[pick, 0], "y": node_xy[pick, 1],
        "cover": node_cover[pick].astype(int),
        "band": node_band[pick].astype(int),
        "estimated": est_point, "measured": measured,
        "dist": node_dist[pick],
    }

    # ---- 分层碳密度统计 ----
    rows = []
    for ci, name in enumerate(COVERS):
        for di, (depth, frac) in enumerate(cfg.sim.strata_depth):
            mean = cfg.sim.carb_base[name] * frac * 1.0 + 0.35 * (1.0 - frac)
            sd = mean * cfg.sim.strata_sd_ratio
            n = cfg.sim.strata_n[(ci * 3 + di) % len(cfg.sim.strata_n)]
            rows.append({"cover": name, "depth": depth, "mean_t_ha": mean,
                         "sd_t_ha": sd, "samples": n, "weight": frac})
    strata = pd.DataFrame(rows)

    scene = Scene(
        years=years, xs=xs, ys=ys, land=land, dist=dist, elev=elev,
        cover_idx=cover_idx, creek=creek, creek_dist=creek_dist,
        marsh1990=marsh, marsh2023=marsh2023, loss_mask=loss_mask,
        gain_mask=gain_mask, diff=diff, node_idx=node_idx, node_xy=node_xy,
        node_elev=node_elev, node_dist=node_dist, node_cover=node_cover,
        node_creek_dist=node_cdist, node_band=node_band, node_marsh=node_marsh,
        p_true=p_true, ndvi_obs=obs, obs_mask=obs_ok, inund=inund, vv=vv, vh=vh,
        phase=phase, tide=tide, n_obs=n_obs, obs_doy=obs_doy, d_true=d_true,
        cover_frac=cover_frac, drivers=drivers, area_true=area_true,
        area_ref=area_ref, area_pre=area_pre, replicate_area=replicate,
        points=points, strata=strata, creek_graph=graph,
        creek_cut=cut_schedule, basemap_source=bm.source, provenance=provenance,
    )
    scene.obs_doy = obs_doy
    scene.obs_mean = obs_mean
    scene.obs_p90 = obs_p90
    scene.obs_p10 = obs_p10
    return scene
