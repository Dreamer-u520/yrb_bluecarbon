# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""潮沟约束动态图的构建。

节点为固定空间单元，边由潮沟骨架连通与单元共享边界共同确定，
边权按骨架最短路径距离衰减并受连通指示约束，逐年按节点度作对称归一化。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class GraphData:
    edge_index: np.ndarray      # [2, E]
    weights: np.ndarray         # [T, E] 未归一化边权
    coef: np.ndarray            # [T, E] 对称归一化系数
    degree: np.ndarray          # [N, T]
    node_avail: np.ndarray      # [N, T] 节点特征可用度
    n_nodes: int
    n_years: int
    kind: str


# ---------------------------------------------------------------------------
def _components(n: int, edges: np.ndarray) -> np.ndarray:
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(n)])


def _grid_pairs(scene) -> Dict[tuple, int]:
    d = {}
    ny = scene.land.shape[0]
    nx = scene.land.shape[1]
    for nid, flat in enumerate(scene.node_idx):
        r, c = divmod(int(flat), nx)
        d[(r, c)] = nid
    return d


def _boundary_edges(scene) -> tuple:
    lookup = _grid_pairs(scene)
    pairs = []
    offs = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for (r, c), nid in lookup.items():
        for dr, dc in offs:
            other = lookup.get((r + dr, c + dc))
            if other is not None:
                pairs.append((nid, other))
    if not pairs:
        return np.empty((0, 2), dtype=int), np.empty(0)
    pairs = np.asarray(pairs, dtype=int)
    xy = scene.node_xy
    dist = np.hypot(xy[pairs[:, 0], 0] - xy[pairs[:, 1], 0],
                    xy[pairs[:, 0], 1] - xy[pairs[:, 1], 1])
    return pairs, dist


def _creek_edges(scene, lambda_km: float):
    """潮沟骨架邻接映射到图节点，返回边对、距离与逐年连通指示。"""
    g = scene.creek_graph
    nodes, edges = g["nodes"], g["edges"]
    n_year, n_node = scene.n_years, scene.n_nodes
    if len(nodes) == 0 or len(edges) == 0:
        return np.empty((0, 2), int), np.empty(0), np.ones((n_year, 0))

    xy = scene.node_xy
    d2 = ((nodes[:, None, 0] - xy[None, :, 0]) ** 2
          + (nodes[:, None, 1] - xy[None, :, 1]) ** 2)
    nearest = d2.argmin(axis=1)
    gap = np.sqrt(d2.min(axis=1))
    valid_node = gap < 1.8

    # 出口节点取最靠海（y 最小）的骨架节点
    outlet = int(np.argmin(nodes[:, 1]))

    cum_cut = np.zeros(len(edges), dtype=bool)
    conn_cell = np.ones((n_year, n_node))
    for ti, yr in enumerate(scene.years):
        new = scene.creek_cut.get(int(yr), [])
        if new:
            cum_cut[np.asarray(new, dtype=int)] = True
        active = edges[~cum_cut]
        comp = _components(len(nodes), active)
        main = comp[outlet]
        for ci in np.flatnonzero(valid_node):
            conn_cell[ti, nearest[ci]] = float(comp[ci] == main)

    pairs, dists = [], []
    for a, b in edges:
        if not (valid_node[a] and valid_node[b]):
            continue
        na, nb = int(nearest[a]), int(nearest[b])
        if na == nb:
            continue
        pairs.append((min(na, nb), max(na, nb)))
        dists.append(float(np.hypot(*(nodes[a] - nodes[b]))))
    if not pairs:
        return np.empty((0, 2), int), np.empty(0), np.ones((n_year, 0))

    uniq = {}
    for (a, b), dd in zip(pairs, dists):
        uniq[(a, b)] = min(dd, uniq.get((a, b), np.inf))
    keys = sorted(uniq)
    pe = np.asarray(keys, dtype=int)
    pd = np.asarray([uniq[k] for k in keys])
    conn_e = conn_cell[:, pe[:, 0]] * conn_cell[:, pe[:, 1]]
    return pe, pd, conn_e


def build(scene, cfg, variant: str = "full") -> GraphData:
    """构建邻接与归一化系数。variant 控制消融时的边权定义。"""
    n_node, n_year = scene.n_nodes, scene.n_years
    lam = cfg.model.edge_scale_km
    euclid = variant == "euclidean" or cfg.model.euclidean_edges

    bp, bd = _boundary_edges(scene)
    cp, cd, cc = _creek_edges(scene, lam)

    if euclid:
        # 几何邻近替代水力连通：以次级邻域补齐同等边数
        extra_p, extra_d = [], []
        lookup = _grid_pairs(scene)
        xy = scene.node_xy
        for (r, c), nid in lookup.items():
            for dr, dc in ((0, 2), (2, 0), (2, 2), (2, -2)):
                other = lookup.get((r + dr, c + dc))
                if other is None:
                    continue
                dd = float(np.hypot(xy[nid, 0] - xy[other, 0],
                                    xy[nid, 1] - xy[other, 1]))
                extra_p.append((min(nid, other), max(nid, other)))
                extra_d.append(dd)
        if extra_p:
            pe = np.asarray(extra_p, dtype=int)
            pd = np.asarray(extra_d)
            pd = np.where(pd <= 0, cfg.data.cell_km, pd)
            cp, cd = pe, pd
            cc = np.ones((n_year, len(pe)))
        else:
            cp, cd, cc = np.empty((0, 2), int), np.empty(0), np.ones((n_year, 0))

    if len(bp) == 0 and len(cp) == 0:
        raise RuntimeError("邻接构建失败：研究区内没有可用节点对")

    pairs = np.vstack([bp, cp]) if len(cp) else bp
    dists = np.concatenate([bd, cd]) if len(cd) else bd
    conn = np.concatenate([np.ones((n_year, len(bp))), cc], axis=1)

    dists = np.clip(dists, cfg.data.cell_km * 0.5, None)
    w = np.exp(-dists / lam)[None, :] * conn
    if variant == "no_connectivity":
        w = np.exp(-dists / lam)[None, :] * np.ones_like(conn)

    degree = np.zeros((n_node, n_year))
    for ti in range(n_year):
        degree[:, ti] = np.bincount(pairs[:, 0], weights=w[ti], minlength=n_node) \
            + np.bincount(pairs[:, 1], weights=w[ti], minlength=n_node)

    coef = np.zeros_like(w)
    for ti in range(n_year):
        di = np.maximum(degree[pairs[:, 0], ti], 1e-8)
        dj = np.maximum(degree[pairs[:, 1], ti], 1e-8)
        coef[ti] = w[ti] / np.sqrt(di * dj)

    return GraphData(edge_index=pairs.T, weights=w, coef=coef, degree=degree,
                     node_avail=np.ones((n_node, n_year)), n_nodes=n_node,
                     n_years=n_year, kind=variant)


def attach_availability(graph: GraphData, mask: np.ndarray) -> GraphData:
    """把特征可用度写入图结构，供掩码聚合使用。"""
    avail = mask.mean(axis=2)                     # [N, T]
    graph.node_avail = np.clip(avail, 0.0, 1.0)
    return graph


def component_counts(scene) -> Dict[str, np.ndarray]:
    """逐年斑块连通分量数与潮沟割点数。

    连通分量按四连通标记统计；潮沟割点取盐沼斑块图中位于潮沟带内的
    割点数量，斑块碎裂过程中承担唯一通道作用的单元随之增加。
    """
    from scipy import ndimage

    from .simulate import articulation_points

    ny, nx = scene.land.shape
    rr, cc = np.divmod(scene.node_idx, nx)
    creek_band = scene.node_creek_dist < 0.85

    comp, cuts = [], []
    for ti in range(scene.n_years):
        grid = np.zeros((ny, nx), dtype=bool)
        grid[rr, cc] = scene.p_true[:, ti] > 0.5
        _, n = ndimage.label(grid, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
        comp.append(n)

        alive = np.flatnonzero(scene.p_true[:, ti] > 0.5)
        local = {int(g): i for i, g in enumerate(alive)}
        edges = []
        for g in alive:
            r, c = divmod(int(g), nx)
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                other = local.get((r + dr) * nx + (c + dc))
                if other is not None:
                    edges.append((local[int(g)], other))
        if edges and creek_band[alive].any():
            cuts.append(len(articulation_points(alive.size, np.asarray(edges))))
        else:
            cuts.append(0)
    return {"components": np.asarray(comp, float), "cut_nodes": np.asarray(cuts, float)}
