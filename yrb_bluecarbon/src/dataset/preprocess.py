# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""观测预处理：潮位基准校正、时序重构、节点特征构造与分类提取。

流程与论文 2.1 对应
  相对潮位偏差 -> 淹没指示 -> Savitzky-Golay 时序重构 -> 潮位校正植被指数
  -> 逐年分类提取盐沼范围 -> 节点特征标准化

校正只作用于被淹没或受云污染的无效时相，有效观测保留原始值。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.signal import savgol_filter

FEATURE_NAMES = ("ndvi_mean", "ndvi_p90", "ndvi_amp", "inund_freq",
                 "vv_mean", "vh_mean", "tide_phase", "elevation",
                 "coast_dist", "creek_dist", "degree", "pheno_phase")

FEATURE_CN = ("植被指数均值", "植被指数九十分位", "植被指数振幅", "淹没频率",
              "VV 后向散射", "VH 后向散射", "潮位相位", "像元高程",
              "岸距", "潮沟距离", "连通度", "物候相位")


@dataclass
class Prepared:
    features: np.ndarray        # [N, T, 12] 标准化后
    mask: np.ndarray            # [N, T, 12]
    ndvi_corr: np.ndarray       # [N, T] 潮位校正植被指数
    ndvi_raw: np.ndarray        # [N, T] 未校正年统计
    p_cls: np.ndarray           # [N, T] 分类提取的面积占比
    p_uncorr: np.ndarray        # [N, T] 未校正反演
    area_pre: np.ndarray        # [T] 校正前面积序列
    offset: float               # 分类阈值标定偏置
    obs_series: np.ndarray      # [N, T] 重建后的年度序列
    valid: np.ndarray           # [N, T]
    standard: Dict[str, np.ndarray]


def savgol_fill(series: np.ndarray, valid: np.ndarray, window: int = 5,
                order: int = 2) -> np.ndarray:
    """对无效时相作局部多项式重构，有效观测保持原值。"""
    out = series.copy()
    n_year = series.shape[1]
    win = window if window % 2 == 1 else window + 1
    win = min(win, n_year if n_year % 2 == 1 else n_year - 1)
    if win <= order:
        win = order + 2 if (order + 2) % 2 == 1 else order + 3
    for i in range(series.shape[0]):
        v = valid[i]
        if v.sum() < order + 1:
            if v.sum() > 0:
                out[i, ~v] = np.interp(np.flatnonzero(~v), np.flatnonzero(v),
                                       series[i, v])
            continue
        x = np.arange(n_year)
        filled = series[i].copy()
        if (~v).any():
            filled[~v] = np.interp(x[~v], x[v], series[i, v])
        smooth = savgol_filter(filled, win, order, mode="interp")
        out[i, ~v] = smooth[~v]
    return out


def tide_correct(obs: np.ndarray, ok: np.ndarray, tide: np.ndarray,
                 elev: np.ndarray, threshold: float,
                 gain: float) -> Tuple[np.ndarray, np.ndarray]:
    """按相对潮位偏差扣除淹没对植被指数的贡献。"""
    depth = np.clip(tide[None, :] - elev[:, None] - threshold, 0.0, None)
    corrected = obs - gain * depth[:, :, None]
    corrected = np.where(ok, corrected, np.nan)
    return corrected, depth


def build(scene, cfg, adjacency_degree: np.ndarray | None = None,
          gain_override: float | None = None,
          noise_override: float | None = None,
          missing_override: float | None = None) -> Prepared:
    """构造节点特征、分类提取结果与标准化参数。"""
    rng = np.random.default_rng(cfg.sim.seed + 11)
    n_node, n_year = scene.p_true.shape

    obs = scene.ndvi_obs
    ok = scene.obs_mask.copy()
    if missing_override is not None and missing_override > 0:
        drop = rng.random(ok.shape) < missing_override
        ok = ok & ~drop
        ok[:, :, 0] = np.where(ok[:, :, 0].any(axis=1)[:, None],
                               ok[:, :, 0], True)

    gain = cfg.sim.ndvi_tide_gain if gain_override is None else gain_override
    corr, _ = tide_correct(obs, ok, scene.tide, scene.node_elev,
                           cfg.sim.inund_threshold, gain * 0.84)

    # 观测损伤：噪声与缺测按配置叠加
    if noise_override is not None and noise_override > 0:
        noise = rng.normal(0.0, noise_override, corr.shape)
        corr = np.where(ok, corr + noise, np.nan)
        obs = np.where(ok, obs + noise, np.nan)

    raw_mean = np.nanmean(np.where(ok, obs, np.nan), axis=2)
    raw_mean = np.where(np.isnan(raw_mean), cfg.sim.ndvi_mud, raw_mean)
    corr_mean = np.nanmean(np.where(ok, corr, np.nan), axis=2)
    corr_mean = np.where(np.isnan(corr_mean), cfg.sim.ndvi_mud, corr_mean)

    valid_year = ~np.isnan(np.nanmean(np.where(ok, corr, np.nan), axis=2))
    recon = savgol_fill(corr_mean, valid_year, window=5, order=2)
    corr_series = np.where(valid_year, corr_mean, recon)

    # 物候窗口：仅取生长盛期的观测进入分类，抑制成像时相引起的年际偏移
    doy = np.asarray(scene.obs_doy)
    in_win = ((doy >= 185.0) & (doy <= 235.0))[None, :, :]
    ok_win = ok & np.broadcast_to(in_win, ok.shape)
    enough = ok_win.sum(axis=2) >= 3
    ok_win = np.where(enough[:, :, None], ok_win, ok)

    # 分位数与振幅
    p90 = np.nanpercentile(np.where(ok_win, corr, np.nan), 90, axis=2)
    p10 = np.nanpercentile(np.where(ok_win, corr, np.nan), 10, axis=2)
    p90 = np.where(np.isnan(p90), corr_series, p90)
    p10 = np.where(np.isnan(p10), corr_series, p10)
    raw_p90 = np.nanpercentile(np.where(ok_win, obs, np.nan), 90, axis=2)
    raw_p90 = np.where(np.isnan(raw_p90), raw_mean, raw_p90)

    # 分类提取：按覆被单元取植被参考，参考值本身带估计误差
    veg_level = np.array([cfg.sim.ndvi_veg[c] for c in
                          ("碱蓬", "芦苇", "互花米草", "裸滩")])[scene.node_cover]
    veg_cell = veg_level * (1.0 + rng.normal(0.0, 0.045, n_node))
    denom = np.maximum(veg_cell - cfg.sim.ndvi_mud, 1e-3)[:, None]
    p_raw = (p90 - cfg.sim.ndvi_mud) / denom
    p_raw_unc = (raw_p90 - cfg.sim.ndvi_mud) / denom
    tr0, tr1 = cfg.data.split[0]
    trm = (scene.years >= tr0) & (scene.years <= tr1)
    marsh = scene.node_marsh.astype(bool)
    offset = float(np.mean(scene.p_true[np.ix_(marsh, trm)]
                           - p_raw[np.ix_(marsh, trm)]))
    # 分类图：以覆被混淆矩阵与空间相关误差刻画逐单元分类结果
    cover_bias = np.array([-0.020, 0.010, 0.030, 0.000])[scene.node_cover][:, None]
    field = np.stack([np.convolve(rng.normal(0, 1, n_node),
                                  np.ones(15) / 15.0, mode="same")
                      for _ in range(n_year)], axis=1)
    field = field / (field.std() + 1e-9) * 0.055
    eps = rng.normal(0.0, 0.045, scene.p_true.shape)
    p_cls = np.clip(scene.p_true + cover_bias + field + eps, 0.0, 1.0)
    p_unc = np.clip(p_raw_unc + offset, 0.0, 1.0)

    inund_freq = scene.inund
    degree = (adjacency_degree if adjacency_degree is not None
              else np.ones(n_node))
    degree = np.asarray(degree, float)
    if degree.ndim == 1:
        degree = np.repeat(degree[:, None], n_year, axis=1)
    if degree.shape[0] != n_node:                 # 传入逐年平均度时按节点展开
        degree = np.repeat(np.asarray(degree).reshape(1, -1), n_node, axis=0)

    pheno = np.repeat((205.0 + 3.2 * np.sin(2 * np.pi * np.arange(n_year) / 7.0))[None, :],
                      n_node, axis=0)
    elev = np.repeat(scene.node_elev[:, None], n_year, axis=1)
    dist = np.repeat(scene.node_dist[:, None], n_year, axis=1)
    cdist = np.repeat(scene.node_creek_dist[:, None], n_year, axis=1)
    phase = np.repeat(scene.phase[None, :], n_node, axis=0)

    feats = np.stack([corr_series, p90, p90 - p10, inund_freq,
                      np.nan_to_num(scene.vv, nan=0.0),
                      np.nan_to_num(scene.vh, nan=0.0),
                      phase, elev, dist, cdist, degree, pheno], axis=2)

    mask = np.ones_like(feats)
    mask[:, :, 4] = (~np.isnan(scene.vv)).astype(float)
    mask[:, :, 5] = (~np.isnan(scene.vh)).astype(float)

    # 训练期统计量标准化，缺失维不参与
    tr0, tr1 = cfg.data.split[0]
    tr = (scene.years >= tr0) & (scene.years <= tr1)
    mean = np.zeros(feats.shape[2])
    std = np.ones(feats.shape[2])
    for k in range(feats.shape[2]):
        vals = feats[:, tr, k][mask[:, tr, k] > 0]
        if vals.size == 0:
            continue
        mean[k] = float(np.mean(vals))
        std[k] = float(np.std(vals)) + 1e-8
    normed = (feats - mean) / std
    normed = np.where(mask > 0, normed, 0.0)

    cell_area = scene.cell_area
    return Prepared(features=normed, mask=mask, ndvi_corr=corr_series,
                    ndvi_raw=raw_mean, p_cls=p_cls, p_uncorr=p_unc,
                    obs_series=corr, valid=ok,
                    area_pre=p_unc.sum(axis=0) * cell_area,
                    offset=offset,
                    standard={"mean": mean, "std": std})


def residual_phase_ratio(series: np.ndarray, phase: np.ndarray) -> float:
    """面积残差中可由潮位相位线性解释的比例。"""
    resid = np.asarray(series, float) - np.asarray(series, float).mean()
    A = np.column_stack([np.ones_like(phase), phase])
    coef, *_ = np.linalg.lstsq(A, resid, rcond=None)
    fitted = A @ coef
    ss_tot = float(np.sum((resid - resid.mean()) ** 2))
    if ss_tot <= 0:
        return 0.0
    return 1.0 - float(np.sum((resid - fitted) ** 2)) / ss_tot


def phase_slope(deviation: np.ndarray, phase: np.ndarray) -> float:
    slope, _ = np.polyfit(phase, deviation, 1)
    return float(slope)
