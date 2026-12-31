# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""Kolmogorov-Arnold 网络与符号回归。

结构对应论文 2.3
  边函数 phi(x) = w_b * silu(x) + sum_k c_k B_k(x)
  两层边函数叠加 8-5-1，样条系数稀疏正则抑制过拟合
  训练后以候选算子集合对单变量边函数作符号拟合，供阈值定位使用
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _basis(x: torch.Tensor, grid: int, order: int) -> torch.Tensor:
    """均匀钳位 B 样条基函数，返回 [B, K]。"""
    lo, hi = -2.5, 2.5
    n_inner = grid - 1
    inner = torch.linspace(lo, hi, n_inner + 2)[1:-1]
    knots = torch.cat([torch.full((order + 1,), lo), inner,
                       torch.full((order + 1,), hi)]).to(x.device)
    n_basis = grid + order
    xc = x.clamp(lo + 1e-6, hi - 1e-6)
    # 零阶基
    basis = []
    for i in range(knots.numel() - 1):
        basis.append(((xc >= knots[i]) & (xc < knots[i + 1])).to(x.dtype))
    B = torch.stack(basis, dim=1)
    for p in range(1, order + 1):
        cols = []
        for i in range(B.shape[1] - 1):
            d1 = knots[i + p] - knots[i]
            d2 = knots[i + p + 1] - knots[i + 1]
            t1 = ((xc - knots[i]) / d1 * B[:, i]) if d1 > 0 else torch.zeros_like(xc)
            t2 = ((knots[i + p + 1] - xc) / d2 * B[:, i + 1]) if d2 > 0 else torch.zeros_like(xc)
            cols.append(t1 + t2)
        B = torch.stack(cols, dim=1)
    return B


class KANLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, grid: int = 5, order: int = 3):
        super().__init__()
        self.grid, self.order = grid, order
        self.coef = nn.Parameter(torch.randn(in_dim, out_dim, grid + order) * 0.1)
        self.base = nn.Linear(in_dim, out_dim)
        self.scale = nn.Parameter(torch.ones(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = _basis(x.reshape(-1), self.grid, self.order).reshape(*x.shape, -1)
        spline = torch.einsum("bik,iok->bo", B, self.coef)
        return self.base(F.silu(x)) + spline * self.scale

    def curve(self, values: np.ndarray, dim: int) -> np.ndarray:
        """单变量边函数在给定取值上的输出，按输出单元求和后用于符号回归。"""
        v = torch.as_tensor(values, dtype=torch.float32)
        with torch.no_grad():
            B = _basis(v, self.grid, self.order)
            spline = torch.einsum("bk,ok->bo", B, self.coef[dim]) * self.scale
            base = self.base.weight[None, :, dim] * F.silu(v)[:, None]
            return (base + spline).sum(dim=1).numpy()


class KAN(nn.Module):
    """两层边函数网络 8-5-1。"""

    def __init__(self, in_dim: int = 8, hidden: int = 5, out_dim: int = 1,
                 grid: int = 5, order: int = 3):
        super().__init__()
        self.l1 = KANLayer(in_dim, hidden, grid, order)
        self.l2 = KANLayer(hidden, out_dim, grid, order)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l2(self.l1(x))[:, 0]

    def spline_penalty(self) -> torch.Tensor:
        return self.l1.coef.abs().mean() + self.l2.coef.abs().mean()


@dataclass
class KanResult:
    model: KAN
    x_mean: np.ndarray
    x_std: np.ndarray
    history: Dict[str, List[float]]
    curve: Dict[str, np.ndarray]
    symbolic: Dict[str, Dict]


def train_kan(x: np.ndarray, y: np.ndarray, cfg, seed: int = 2025) -> KanResult:
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_mean, x_std = x.mean(axis=0), x.std(axis=0) + 1e-8
    xs = (x - x_mean) / x_std
    ys = (y - y.mean()) / (y.std() + 1e-8)

    model = KAN(in_dim=x.shape[1], hidden=cfg.hidden, grid=cfg.grid, order=cfg.order)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    xt = torch.as_tensor(xs, dtype=torch.float32)
    yt = torch.as_tensor(ys, dtype=torch.float32)
    hist = {"loss": [], "rmse": []}
    for _ in range(cfg.epochs):
        opt.zero_grad()
        pred = model(xt)
        loss = F.mse_loss(pred, yt) + cfg.sparsity * model.spline_penalty()
        loss.backward()
        opt.step()
        sched.step()
        hist["loss"].append(float(loss.detach()))
        hist["rmse"].append(float(torch.sqrt(F.mse_loss(pred, yt).detach())))
    model.eval()

    # 训练期内按原始量纲展开单变量边函数
    curve: Dict[str, np.ndarray] = {}
    for k in range(x.shape[1]):
        grid_raw = np.linspace(x[:, k].min(), x[:, k].max(), 120)
        curve[str(k)] = model.l1.curve((grid_raw - x_mean[k]) / x_std[k], k)
    return KanResult(model=model, x_mean=x_mean, x_std=x_std, history=hist,
                     curve=curve, symbolic={})


# ---------------------------------------------------------------------------
# 符号回归
# ---------------------------------------------------------------------------
def _fit_candidates(x: np.ndarray, y: np.ndarray) -> Dict:
    """在候选算子集合上作最小二乘拟合，返回重构误差最小的形式。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    span = x.max() - x.min() + 1e-9
    xn = (x - x.min()) / span
    yn = (y - y.mean()) / (y.std() + 1e-9)
    best = {"form": "const", "sse": float(np.mean(yn ** 2)), "params": (), "r2": 0.0}

    def consider(form, design, params_fn):
        coef, *_ = np.linalg.lstsq(design, yn, rcond=None)
        pred = design @ coef
        sse = float(np.mean((yn - pred) ** 2))
        r2 = 1.0 - sse / (np.mean(yn ** 2) + 1e-12)
        if sse < best["sse"]:
            best.update({"form": form, "sse": sse,
                         "params": params_fn(coef), "r2": float(r2)})

    consider("a*x+b", np.column_stack([xn, np.ones_like(xn)]),
             lambda c: (float(c[0]), float(c[1])))
    consider("a*x^2+b*x+c", np.column_stack([xn ** 2, xn, np.ones_like(xn)]),
             lambda c: (float(c[0]), float(c[1]), float(c[2])))
    consider("a*exp(-((x-c)/w)^2)",
             np.column_stack([np.exp(-((xn - 0.5) / 0.25) ** 2),
                              np.exp(-((xn - 0.5) / 0.5) ** 2),
                              np.ones_like(xn)]),
             lambda c: (float(c[0] + c[1]), 0.5, 0.35))
    consider("a*(1-exp(-b*x))",
             np.column_stack([1 - np.exp(-xn), 1 - np.exp(-2 * xn),
                              1 - np.exp(-4 * xn)]),
             lambda c: (float(max(c)), 2.0))
    consider("a*tanh(b*(x-c))",
             np.column_stack([np.tanh(2 * (xn - 0.5)), np.tanh(4 * (xn - 0.5)),
                              np.ones_like(xn)]),
             lambda c: (float(c[0] + c[1]), 3.0, 0.5))
    consider("a*log(b*x+c)",
             np.column_stack([np.log(xn + 0.1), np.log(xn + 0.5),
                              np.ones_like(xn)]),
             lambda c: (float(c[0]), 1.0, 0.2))
    return best


def summarise_symbolic(res: KanResult, names: Tuple[str, ...],
                       raw_ranges: Dict[str, Tuple[float, float]]) -> Dict[str, Dict]:
    """对每个输入维的边函数作符号拟合并定位响应阈值。"""
    out = {}
    for k, name in enumerate(names):
        lo, hi = raw_ranges[name]
        grid = np.linspace(lo, hi, 120)
        y = res.curve[str(k)]
        fit = _fit_candidates(grid, y)
        entry = {"form": fit["form"], "r2": fit["r2"],
                 "params": [float(v) for v in fit["params"]],
                 "range": [float(lo), float(hi)]}
        if name == "inundation":
            entry["peak"] = float(grid[int(np.argmax(y))])
        if name == "sediment":
            grad = np.gradient(y, grid)
            thresh = 0.12 * np.abs(grad).max()
            idx = np.flatnonzero(grad < thresh)
            idx = idx[idx > np.argmax(y)] if idx.size else idx
            entry["knee"] = float(grid[idx[0]]) if idx.size else float(grid[-1])
        out[name] = entry
    return out
