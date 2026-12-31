# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""不确定来源解耦与碳储量区间估计。

面积项方差取集成推理的离散程度，碳密度项方差按覆被与土壤深度分层
统计的标准误按面积占比传播，两项与集成协方差在碳储量尺度上按乘积
模型合成，再以蒙特卡洛抽样给出区间。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class Uncertainty:
    share_area: np.ndarray      # [B, T]
    share_density: np.ndarray
    share_cov: np.ndarray
    rel_width: np.ndarray       # [T]
    rel_width_band: np.ndarray  # [B, T]
    coverage: np.ndarray        # [L]
    levels: np.ndarray
    sigma_ratio: np.ndarray     # [T] 碳储量的相对标准差
    lower: np.ndarray
    upper: np.ndarray
    centre: np.ndarray
    z_score: np.ndarray         # [N, T]


def _strata_sigma(scene, strata, cfg) -> np.ndarray:
    """节点尺度的碳密度标准误，按分层面积占比加权。"""
    covers = ("碱蓬", "芦苇", "互花米草", "裸滩")
    se = np.zeros((len(strata),))
    for i, row in enumerate(strata.itertuples()):
        n = max(int(row.samples), 1)
        se[i] = float(row.sd_t_ha) / np.sqrt(n)
    depth_w = np.array([w for _, w in cfg.sim.strata_depth])
    sigma = np.zeros(scene.n_nodes)
    for ci in range(4):
        for di in range(3):
            idx = ci * 3 + di
            w = scene.cover_frac[:, ci] * depth_w[di]
            sigma += (w ** 2) * (se[idx] ** 2)
    return np.sqrt(sigma)


def run(p_ens: np.ndarray, d_ens: np.ndarray, scene, strata, cfg) -> Uncertainty:
    cell = scene.cell_area
    area_ens = p_ens * cell                       # [S, N, T]
    a_bar = area_ens.mean(axis=0)
    d_bar = d_ens.mean(axis=0)
    n_seed = area_ens.shape[0]

    var_a = area_ens.var(axis=0, ddof=1)
    var_d = np.repeat(_strata_sigma(scene, strata, cfg)[:, None], scene.n_years, axis=1) ** 2

    cov = np.zeros_like(a_bar)
    if n_seed > 1:
        da = area_ens - a_bar[None]
        dd = d_ens - d_bar[None]
        cov = (da * dd).sum(axis=0) / (n_seed - 1)

    var_c = d_bar ** 2 * var_a + a_bar ** 2 * var_d + 2.0 * a_bar * d_bar * cov
    var_c = np.maximum(var_c, 1e-12)
    centre = a_bar * d_bar

    # 方差重校准：集成离散只刻画训练扰动，按验证期残差与预测方差的比值
    # 把模型偏差纳入区间尺度，校准系数在验证期估计后用于全部年份
    truth_all = scene.p_true * cell * scene.d_true
    va0, va1 = cfg.data.split[1]
    va = (scene.years >= va0) & (scene.years <= va1)
    if va.any():
        r = ((truth_all[:, va] - centre[:, va]) ** 2) / var_c[:, va]
        inflate = float(np.clip(np.median(r[np.isfinite(r)]), 1.0, 40.0))
        var_c = var_c * inflate

    count = cfg.uncert.n_mc
    rng = np.random.default_rng(cfg.uncert.seed)
    z = rng.standard_normal((scene.n_nodes, scene.n_years, count))
    draws = centre[:, :, None] + np.sqrt(var_c)[:, :, None] * z
    lower = np.quantile(draws, 0.025, axis=2)
    upper = np.quantile(draws, 0.975, axis=2)
    valid = centre > 1e-6
    width = np.where(valid, (upper - lower) / np.where(valid, centre, 1.0), np.nan)

    # 逐高程带统计
    n_band = cfg.attrib.n_bands
    share_a = np.zeros((n_band, scene.n_years))
    share_d = np.zeros_like(share_a)
    share_c = np.zeros_like(share_a)
    width_band = np.zeros_like(share_a)
    for b in range(n_band):
        m = scene.node_band == b
        if not m.any():
            continue
        ta = (d_bar[m] ** 2 * var_a[m]).mean(axis=0)
        td = (a_bar[m] ** 2 * var_d[m]).mean(axis=0)
        tc = (2.0 * a_bar[m] * d_bar[m] * cov[m]).mean(axis=0)
        tot = np.maximum(ta + td + tc, 1e-12)
        share_a[b] = ta / tot
        share_d[b] = td / tot
        share_c[b] = tc / tot
        width_band[b] = np.nanmedian(width[m], axis=0)

    # 区间可靠性：与真实碳储量比较的标准化偏差
    truth = truth_all
    zs = (truth - centre) / np.sqrt(var_c)
    levels = np.array(cfg.uncert.levels, dtype=float) / 100.0
    from scipy.stats import norm

    coverage = np.array([float(np.mean(np.abs(zs) <= norm.ppf(0.5 + lv / 2)))
                         for lv in levels])

    return Uncertainty(
        share_area=share_a, share_density=share_d, share_cov=share_c,
        rel_width=np.nanmedian(width, axis=0), rel_width_band=width_band,
        coverage=coverage, levels=levels,
        sigma_ratio=np.nanmedian(np.where(valid, np.sqrt(var_c) / np.where(valid, centre, 1.0), np.nan), axis=0),
        lower=lower, upper=upper, centre=centre, z_score=zs)
