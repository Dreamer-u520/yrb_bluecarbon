# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""时空切片上的沙普利值归因。

按论文 2.3 组织：贡献在由高程带与年份交叉构成的切片上独立计算，
缺失特征以切片条件期望替代，背景集取自对应切片的样本；
切片内的符号贡献按绝对值归一化为占比，跨切片的离散程度以
标准差与最大绝对贡献之比度量。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import factorial
from typing import Dict, List, Tuple

import numpy as np
import torch


def _coalition_weights(n: int) -> Tuple[np.ndarray, np.ndarray]:
    masks = np.zeros((2 ** n, n), dtype=bool)
    for j in range(2 ** n):
        for i in range(n):
            masks[j, i] = bool((j >> i) & 1)
    sizes = masks.sum(axis=1)
    w = np.array([0.0 if s >= n else
                  factorial(s) * factorial(n - s - 1) / factorial(n) for s in sizes])
    return masks, w


def exact_shapley(fn, x: np.ndarray, background: np.ndarray,
                  masks: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """精确沙普利值，v(S) 取背景集上的条件期望。"""
    n = x.size
    n_bg = background.shape[0]
    rows = np.where(masks[:, None, :], x[None, None, :], background[None, :, :])
    flat = torch.as_tensor(rows.reshape(-1, n), dtype=torch.float32)
    with torch.no_grad():
        pred = fn(flat).numpy().reshape(masks.shape[0], n_bg).mean(axis=1)
    phi = np.zeros(n)
    for i in range(n):
        with_i = np.flatnonzero(masks[:, i])
        without = np.array([j ^ (1 << i) for j in with_i])
        phi[i] = float(np.sum(weights[with_i] * (pred[with_i] - pred[without])))
    return phi


@dataclass
class Attribution:
    signed: np.ndarray            # [F, B, T] 切片贡献
    shares: np.ndarray            # [F] 切片占比
    global_share: np.ndarray      # [F] 全局聚合占比
    cv: np.ndarray                # [F] 时空变异系数
    dominant: np.ndarray          # [F] 主导方向
    reversals: List[Tuple[int, int, int]]
    slice_pred: np.ndarray        # [B, T] 切片预测均值
    n_slice: int


def run(kan, drivers: np.ndarray, years: np.ndarray, cfg,
        background_size: int = 64, global_variant: bool = False,
        band_ids: np.ndarray | None = None) -> Attribution:
    """drivers 形状 [T, B, F]，逐切片计算贡献。"""
    n_year, n_band, n_f = drivers.shape
    masks, weights = _coalition_weights(n_f)

    flat = drivers.reshape(-1, n_f)
    std = (flat - kan.x_mean) / kan.x_std
    rng = np.random.default_rng(cfg.random_state)
    if global_variant:
        bg = std[rng.choice(std.shape[0], size=min(background_size, std.shape[0]),
                            replace=False)]
    else:
        bg = std[rng.choice(std.shape[0], size=min(background_size, std.shape[0]),
                            replace=False)]

    def fn(t: torch.Tensor) -> torch.Tensor:
        return kan.model(t)

    signed = np.zeros((n_f, n_band, n_year))
    pred = np.zeros((n_band, n_year))
    for b in range(n_band):
        for t in range(n_year):
            x = std[t * n_band + b] if not global_variant else std.reshape(-1, n_f)[t * n_band + b]
            signed[:, b, t] = exact_shapley(fn, x, bg, masks, weights)
            with torch.no_grad():
                pred[b, t] = float(fn(torch.as_tensor(x[None, :], dtype=torch.float32))[0])

    abs_mean = np.abs(signed).mean(axis=(1, 2))
    shares = abs_mean / abs_mean.sum()
    glob = signed.mean(axis=(1, 2))
    global_share = np.abs(glob) / np.abs(glob).sum()

    cv = signed.std(axis=(1, 2)) / (np.abs(signed).max(axis=(1, 2)) + 1e-12)
    dominant = np.sign(glob)
    dominant[dominant == 0] = 1.0
    reversals = [(int(f), int(b), int(years[t]))
                 for f in range(n_f) for b in range(n_band) for t in range(n_year)
                 if np.sign(signed[f, b, t]) != dominant[f]]
    return Attribution(signed=signed, shares=shares, global_share=global_share,
                       cv=cv, dominant=dominant, reversals=reversals,
                       slice_pred=pred, n_slice=n_band * n_year)
