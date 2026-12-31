# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""时空图神经网络：加权图卷积 + 膨胀因果卷积的双分支输出。

结构对应论文 2.2
  年度动态图 -> 对称归一化 -> 两层图卷积 -> 三层膨胀因果卷积 -> 面积占比与碳密度两支
图卷积在掩码聚合下进行：缺失维不参与权重更新，分母按可用度重标定。
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..dataset.graph import GraphData


def build_sparse(graph: GraphData, device="cpu"):
    """把逐年邻接拼成块对角稀疏矩阵，返回 (矩阵, 归一化分母)。"""
    n, t_num = graph.n_nodes, graph.n_years
    ei = graph.edge_index
    avail = graph.node_avail                       # [N, T]
    rows, cols, vals = [], [], []
    for ti in range(t_num):
        base = ti * n
        rows.append(base + ei[0])
        cols.append(base + ei[1])
        vals.append(graph.coef[ti] * avail[ei[1], ti])
        rows.append(base + np.arange(n))
        cols.append(base + np.arange(n))
        vals.append(avail[:, ti])

    idx = np.stack([np.concatenate(rows), np.concatenate(cols)])
    values = np.concatenate(vals).astype(np.float32)
    flat_row = idx[0]
    div = np.bincount(flat_row, weights=values, minlength=n * t_num).astype(np.float32)
    div = np.maximum(div, 1e-6)
    tensor = torch.sparse_coo_tensor(
        torch.as_tensor(idx, dtype=torch.long),
        torch.as_tensor(values), size=(n * t_num, n * t_num)).coalesce()
    return tensor.to(device), torch.as_tensor(div, device=device)


class SparseGraphConv(nn.Module):
    """掩码聚合的对称归一化图卷积。"""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor, adj: torch.Tensor, div: torch.Tensor):
        msg = torch.sparse.mm(adj, x) / div[:, None]
        return self.lin(msg) + self.bias


class DilatedCausalConv(nn.Module):
    """沿年份的膨胀因果卷积，左侧补零保证因果性。

    以移位的拼接加线性映射实现，等价于膨胀卷积，矩阵乘形式在 CPU 上更快。
    """

    def __init__(self, channels: int, kernel: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.kernel = kernel
        self.dilation = dilation
        self.pad = (kernel - 1) * dilation
        self.lin = nn.Linear(channels * kernel, channels)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, t_num = x.shape
        xp = F.pad(x, (self.pad, 0), mode="replicate")
        parts = [xp[:, :, self.pad - i * self.dilation: self.pad - i * self.dilation + t_num]
                 for i in range(self.kernel)]
        y = self.lin(torch.cat(parts, dim=1).transpose(1, 2)).transpose(1, 2)
        y = F.gelu(y)
        y = self.drop(y)
        y = y + x
        return self.norm(y.transpose(1, 2)).transpose(1, 2)


class STGNN(nn.Module):
    """双分支时空图网络。"""

    def __init__(self, in_dim: int = 12, hidden: int = 48, gcn_layers: int = 2,
                 kernel: int = 3, dilations: Tuple[int, ...] = (1, 2, 4),
                 dropout: float = 0.1, use_graph: bool = True,
                 density_scale: float = 16.0):
        super().__init__()
        self.use_graph = use_graph
        self.density_scale = density_scale
        layers = []
        dim = in_dim
        for _ in range(max(1, gcn_layers)):
            layers.append(SparseGraphConv(dim, hidden))
            dim = hidden
        self.gcn = nn.ModuleList(layers)
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden))
        self.temporal = nn.ModuleList([
            DilatedCausalConv(hidden, kernel, d, dropout) for d in dilations])
        self.head_area = nn.Conv1d(hidden, 1, 1)
        self.head_density = nn.Conv1d(hidden, 1, 1)
        # 输入直连支路，保留逐单元可分部分；卷积支路小初始化，专门学习时空残差
        self.skip_area = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                       nn.Linear(hidden, 1))
        self.skip_density = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                          nn.Linear(hidden, 1))
        for head in (self.head_area, self.head_density):
            nn.init.normal_(head.weight, std=1e-2)
            nn.init.zeros_(head.bias)

    def encode(self, x: torch.Tensor, adj, div, n_nodes: int, n_years: int):
        if self.use_graph:
            h = x
            for layer in self.gcn:
                h = F.gelu(layer(h, adj, div))
        else:
            h = self.mlp(x)
        h = h.view(n_years, n_nodes, -1).permute(1, 2, 0)      # [N, C, T]
        for block in self.temporal:
            h = block(h)
        return h

    def forward(self, x: torch.Tensor, adj=None, div=None,
                n_nodes: Optional[int] = None, n_years: Optional[int] = None):
        h = self.encode(x, adj, div, n_nodes, n_years)
        skip_a = self.skip_area(x).view(n_years, n_nodes).T
        skip_d = self.skip_density(x).view(n_years, n_nodes).T
        area = torch.sigmoid(self.head_area(h)[:, 0, :] + skip_a)
        dens = self.head_density(h)[:, 0, :] + skip_d
        return area, dens


class MLPBaselineNet(nn.Module):
    """逐节点多层感知机，用于去图结构对照。"""

    def __init__(self, in_dim: int = 12, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 2))

    def forward(self, x, adj=None, div=None, n_nodes=None, n_years=None):
        out = self.net(x).view(n_years, n_nodes, 2).permute(2, 1, 0)
        return torch.sigmoid(out[0]), F.softplus(out[1]) * 1.0


def masked_mse(pred: torch.Tensor, target: torch.Tensor,
               weight: torch.Tensor) -> torch.Tensor:
    diff = (pred - target) ** 2 * weight
    return diff.sum() / (weight.sum() + 1e-8)
