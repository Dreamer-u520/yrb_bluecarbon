# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""评价指标与配对统计检验。

面积序列指标作用于逐年序列，蓝碳潜力指标作用于点位或节点样本，
显著性检验按年份切片配对执行并作 Holm 多重比较校正。
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(true, float))))


def r2_score(pred: np.ndarray, true: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    ss_res = float(np.sum((true - pred) ** 2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    if ss_tot <= 0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def bias(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.asarray(pred, float) - np.asarray(true, float)))


def overall_accuracy(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    pred_mask = np.asarray(pred_mask).astype(bool)
    true_mask = np.asarray(true_mask).astype(bool)
    if pred_mask.size != true_mask.size:
        raise ValueError("混淆矩阵输入的形状不一致")
    return float(np.mean(pred_mask == true_mask))


def kappa(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    pred_mask = np.asarray(pred_mask).astype(bool).ravel()
    true_mask = np.asarray(true_mask).astype(bool).ravel()
    n = pred_mask.size
    po = np.mean(pred_mask == true_mask)
    pe = (np.mean(pred_mask) * np.mean(true_mask)
          + np.mean(~pred_mask) * np.mean(~true_mask))
    return float((po - pe) / (1.0 - pe)) if pe < 1.0 else float("nan")


def paired_test(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """配对样本的 t 检验与 Wilcoxon 符号秩检验，返回两个 p 值。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    if np.allclose(diff, 0.0):
        return 1.0, 1.0
    t_p = float(stats.ttest_rel(a, b).pvalue)
    try:
        w_p = float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)
    except ValueError:
        w_p = 1.0
    return t_p, w_p


def holm_correct(pvals: Sequence[float]) -> List[float]:
    """Holm 逐步校正，返回与输入同序的校正后 p 值。"""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        value = (m - rank) * p[idx]
        running = max(running, value)
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def stars(p: float) -> str:
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def cohens_dz(a: np.ndarray, b: np.ndarray) -> float:
    """配对样本的标准化均值差。"""
    diff = np.asarray(a, float) - np.asarray(b, float)
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 0 else 0.0


def variance_shares(terms: Dict[str, np.ndarray]) -> Dict[str, float]:
    """把若干方差项归一化为贡献份额。"""
    total = sum(np.asarray(v, float) for v in terms.values())
    return {k: float(np.asarray(v, float) / total) for k, v in terms.items()}


def relative_width(lower: np.ndarray, upper: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """区间宽度与均值之比。"""
    return (np.asarray(upper, float) - np.asarray(lower, float)) / np.asarray(centre, float)


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 2025) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, float)
    draws = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    return float(np.quantile(draws, alpha / 2)), float(np.quantile(draws, 1 - alpha / 2))


def all_pairs(count: int):
    return list(combinations(range(count), 2))
