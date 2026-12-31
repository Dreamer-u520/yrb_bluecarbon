# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""中间过程图：对应论文 2.1—2.4 每一方法小节。

每张图以真实运行数据为底：观测序列、淹没指示、边权与度分布、训练轨迹、
边函数曲线、切片贡献、集成离散与蒙特卡洛抽样，不放入结果图目录。
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator

from ..dataset.simulate import DRIVERS
from .figures import EN, OKABE, _frame, _tag, draw_basemap, overlay_field, set_style


def _save(fig, path):
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def p01_tide_correction(scene, result, out, bm=None):
    """2.1 潮位基准校正：观测序列、淹没指示与相位偏差。"""
    s = result.maps
    fig = plt.figure(figsize=(19, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.24)
    years = scene.years

    ax = fig.add_subplot(gs[0, :])
    marsh = np.flatnonzero(scene.node_marsh)
    pick = marsh[np.linspace(0, marsh.size - 1, 4).astype(int)]
    colors = [OKABE["blue"], OKABE["green"], OKABE["orange"], OKABE["pink"]]
    for k, n in enumerate(pick):
        ax.plot(years, s["ndvi_corr"][n], lw=2.2, color=colors[k],
                label=f"Node {n} (band {scene.node_band[n] + 1})")
        ax.plot(years, s["ndvi_raw"][n], ls="none", marker="o", ms=3.4,
                mfc="none", mec=colors[k], mew=0.9, alpha=0.8)
    ax.set_xlabel("Year")
    ax.set_ylabel("Tide-corrected NDVI")
    ax.legend(fontsize=13, ncol=4)
    _frame(ax)
    _tag(ax, "(a)")

    ax = fig.add_subplot(gs[1, 0])
    grid = np.full(scene.land.shape, np.nan)
    rr, cc = np.divmod(scene.node_idx, scene.land.shape[1])
    grid[rr, cc] = scene.inund.mean(axis=1) * 100
    extent = (scene.xs[0], scene.xs[-1], scene.ys[0], scene.ys[-1])
    if bm is not None:
        draw_basemap(ax, bm, extent)
    overlay_field(ax, grid, extent, cmap="viridis", alpha=0.85, fig=fig,
                  colorbar_label="Inundation frequency / %")
    ax.set_xlabel("Easting / km")
    ax.set_ylabel("Northing / km")
    ax.set_aspect("equal")
    _tag(ax, "(b)")

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(scene.phase, scene.tide, ls="none", marker="o", ms=7,
            mfc=OKABE["sky"], mec=OKABE["black"], mew=0.6)
    ax.axhline(scene.tide.mean(), color=OKABE["grey"], ls="--", lw=1.0)
    ax.set_xlabel("Tidal phase difference / m")
    ax.set_ylabel("Tide height at acquisition / m")
    _frame(ax)
    _tag(ax, "(c)")
    _save(fig, os.path.join(out, "P1_tide_correction.png"))


def p02_reconstruction(scene, result, out):
    """2.1 时序重构：观测与重构值的一致性。"""
    s = result.maps
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5))

    ax = axes[0]
    raw = s["ndvi_raw"]
    corr = s["ndvi_corr"]
    m = np.isfinite(raw) & np.isfinite(corr)
    ax.scatter(raw[m][::9], corr[m][::9], s=6, alpha=0.35,
               color=OKABE["blue"], edgecolor="none")
    lo, hi = np.percentile(raw[m], [1, 99])
    ax.plot([lo, hi], [lo, hi], color=OKABE["orange"], ls="--", lw=1.6)
    ax.set_xlabel("Uncorrected annual NDVI")
    ax.set_ylabel("Tide-corrected NDVI")
    _frame(ax)
    _tag(ax, "(a)")

    ax = axes[1]
    node = int(np.flatnonzero(scene.node_marsh)[0])
    ax.plot(scene.years, s["p_cls"][node], color=OKABE["black"], lw=2.2,
            label="Classified fraction")
    ax.plot(scene.years, scene.p_true[node], color=OKABE["green"], lw=2.0,
            ls="--", label="Reference state")
    ax.set_xlabel("Year")
    ax.set_ylabel("Salt marsh fraction")
    ax.legend(fontsize=15)
    _frame(ax)
    _tag(ax, "(b)")
    _save(fig, os.path.join(out, "P2_series_reconstruction.png"))


def p03_graph(scene, graph, result, out):
    """2.2 动态图结构：度分布、边权衰减与邻接稀疏结构。"""
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.6))
    deg = graph.degree.mean(axis=1)

    ax = axes[0]
    ax.hist(deg, bins=26, color=OKABE["sky"], edgecolor="black", lw=0.5)
    ax.set_xlabel("Mean weighted degree")
    ax.set_ylabel("Node count")
    _frame(ax)
    _tag(ax, "(a)")

    ax = axes[1]
    w = graph.weights[0]
    xy = scene.node_xy
    d = np.hypot(xy[graph.edge_index[0], 0] - xy[graph.edge_index[1], 0],
                 xy[graph.edge_index[0], 1] - xy[graph.edge_index[1], 1])
    ax.scatter(d, w, s=5, alpha=0.35, color=OKABE["green"], edgecolor="none")
    ax.set_xlabel("Edge length / km")
    ax.set_ylabel("Edge weight (year 1990)")
    _frame(ax)
    _tag(ax, "(b)")

    ax = axes[2]
    n_show = min(120, graph.n_nodes)
    sub = np.zeros((n_show, n_show))
    ei = graph.edge_index
    sel = (ei[0] < n_show) & (ei[1] < n_show)
    sub[ei[0][sel], ei[1][sel]] = graph.coef[0][sel]
    ax.imshow(sub, cmap="magma", interpolation="nearest")
    ax.set_xlabel("Node index")
    ax.set_ylabel("Node index")
    _tag(ax, "(c)")
    _save(fig, os.path.join(out, "P3_graph_structure.png"))


def p04_training(scene, result, out):
    """2.2 训练过程：损失轨迹、特征嵌入与拟合散点。"""
    s = result.maps
    fig = plt.figure(figsize=(19, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.26)

    ax = fig.add_subplot(gs[0, 0])
    for k, curve in enumerate(result.meta["train_curves"]):
        ax.plot(np.arange(1, len(curve) + 1), curve, lw=1.8,
                color=[OKABE["blue"], OKABE["green"], OKABE["orange"]][k],
                label=f"run {k + 1}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation loss")
    ax.legend(fontsize=14)
    _frame(ax)
    _tag(ax, "(a)")

    ax = fig.add_subplot(gs[0, 1])
    feat = s["feature"][:, -1, :]
    fc = feat - feat.mean(axis=0)
    u, sv, vt = np.linalg.svd(fc, full_matrices=False)
    emb = fc @ vt[:2].T
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=scene.p_true[:, -1], s=9,
                    cmap="viridis", alpha=0.8)
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Salt marsh fraction (2023)")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    _frame(ax)
    _tag(ax, "(b)")

    ax = fig.add_subplot(gs[1, :])
    ax.scatter(s["p_cls"].ravel()[::9], s["a_bar"].ravel()[::9], s=5,
               alpha=0.3, color=OKABE["blue"], edgecolor="none")
    lim = (0, 1)
    ax.plot(lim, lim, color=OKABE["orange"], ls="--", lw=1.6)
    ax.set_xlabel("Classified fraction (label)")
    ax.set_ylabel("Predicted fraction")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    _frame(ax)
    _tag(ax, "(c)")
    _save(fig, os.path.join(out, "P4_training_process.png"))


def p05_kan(scene, result, out):
    """2.3 边函数：八个驱动因子的学习响应。"""
    fig, axes = plt.subplots(2, 4, figsize=(22, 10))
    for k, name in enumerate(DRIVERS):
        ax = axes[k // 4, k % 4]
        curve = result.maps.get(f"curve_{name}")
        lo, hi = scene.drivers[:, :, k].min(), scene.drivers[:, :, k].max()
        if curve is None:
            curve = np.zeros(60)
        xs = np.linspace(lo, hi, len(curve))
        ax.plot(xs, curve - curve.mean(), color=OKABE["blue"], lw=2.2)
        ax.set_title(EN[name], fontsize=18, pad=6)
        info = result.meta["symbolic"].get(name, {})
        ax.text(0.04, 0.94, f"{info.get('form', '')}\nR²={info.get('r2', 0):.2f}",
                transform=ax.transAxes, va="top", fontsize=12)
        _frame(ax)
        _tag(ax, f"({chr(97 + k)})", 1.02)
    _save(fig, os.path.join(out, "P5_kan_edge_functions.png"))


def p06_shap(scene, result, out):
    """2.3 切片归因：单切片贡献与占比。"""
    s = result.maps
    signed = s["signed"]
    fig, axes = plt.subplots(1, 2, figsize=(19, 7.5))

    ax = axes[0]
    b, t = 0, 20
    vals = signed[:, b, t]
    order = np.argsort(vals)
    ax.barh(np.arange(len(order)), vals[order],
            color=[OKABE["orange"] if v < 0 else OKABE["blue"] for v in vals[order]])
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([EN[DRIVERS[i]] for i in order], fontsize=13)
    ax.axvline(0, color=OKABE["black"], lw=0.9)
    ax.set_xlabel(f"Shapley value / t ha$^{{-1}}$  (band {b + 1}, {scene.years[t]})")
    _frame(ax)
    _tag(ax, "(a)")

    ax = axes[1]
    sh = result.meta["attrib_shares"] * 100
    order = np.argsort(-sh)
    ax.barh(np.arange(len(order)), sh[order], color=OKABE["green"])
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([EN[DRIVERS[i]] for i in order], fontsize=13)
    ax.set_xlabel("Slice-level contribution share / %")
    _frame(ax)
    _tag(ax, "(b)")
    _save(fig, os.path.join(out, "P6_slice_attribution.png"))


def p07_uncertainty(scene, result, out, bm=None):
    """2.4 集成离散与蒙特卡洛抽样。"""
    s = result.maps
    fig = plt.figure(figsize=(19, 7.5))
    gs = fig.add_gridspec(1, 2, wspace=0.24)

    ax = fig.add_subplot(gs[0, 0])
    grid = np.full(scene.land.shape, np.nan)
    rr, cc = np.divmod(scene.node_idx, scene.land.shape[1])
    spread = (s["unc_upper"] - s["unc_lower"]) / np.maximum(s["unc_centre"], 1e-9)
    grid[rr, cc] = spread[:, -1] * 100
    extent = (scene.xs[0], scene.xs[-1], scene.ys[0], scene.ys[-1])
    if bm is not None:
        draw_basemap(ax, bm, extent)
    overlay_field(ax, grid, extent, cmap="magma", alpha=0.85, fig=fig,
                  colorbar_label="95% relative width / %")
    ax.set_xlabel("Easting / km")
    ax.set_ylabel("Northing / km")
    ax.set_aspect("equal")
    _tag(ax, "(a)")

    ax = fig.add_subplot(gs[0, 1])
    n = int(np.flatnonzero(scene.p_true[:, -1] > 0.5)[0])
    centre = s["unc_centre"][n, -1]
    width = s["unc_upper"][n, -1] - s["unc_lower"][n, -1]
    rng = np.random.default_rng(7)
    draws = centre + width / 3.92 * rng.standard_normal(20000)
    ax.hist(draws, bins=70, color=OKABE["sky"], alpha=0.8, density=True)
    ax.axvline(centre, color=OKABE["black"], lw=1.6)
    ax.axvline(s["unc_lower"][n, -1], color=OKABE["orange"], ls="--", lw=1.4)
    ax.axvline(s["unc_upper"][n, -1], color=OKABE["orange"], ls="--", lw=1.4)
    ax.set_xlabel("Node carbon stock / t")
    ax.set_ylabel("Density")
    _frame(ax)
    _tag(ax, "(b)")
    _save(fig, os.path.join(out, "P7_uncertainty.png"))


def render_all(scene, graph, result, out_dir, bm=None):
    set_style()
    os.makedirs(out_dir, exist_ok=True)
    p01_tide_correction(scene, result, out_dir, bm)
    p02_reconstruction(scene, result, out_dir)
    p03_graph(scene, graph, result, out_dir)
    p04_training(scene, result, out_dir)
    p05_kan(scene, result, out_dir)
    p06_shap(scene, result, out_dir)
    p07_uncertainty(scene, result, out_dir, bm)
