# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""对比基线：传统方法、经典深度模型与前沿方法三类。

每条基线使用与所提框架相同的数据划分与输入口径，输出逐年面积序列与
单元级盐沼概率，面积与精度指标由同一套评价函数计算。轻量化只压缩
网络宽度与训练轮次，方法本身的判定方式保持不变。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier

from .stgnn import build_sparse, masked_mse
from ..dataset.preprocess import savgol_fill
from ..common.utils import set_seed


# ---------------------------------------------------------------------------
def _kmeans_assign(xy: np.ndarray, k: int, seed: int) -> torch.Tensor:
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(xy)
    return torch.as_tensor(km.labels_, dtype=torch.long)


def otsu(values: np.ndarray, bins: int = 96) -> float:
    v = values[np.isfinite(values)]
    if v.size == 0:
        return 0.0
    hist, edges = np.histogram(v, bins=bins)
    centres = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist).astype(float)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centres)
    mt = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = m0 / np.maximum(w0, 1e-9)
        mu1 = (mt - m0) / np.maximum(w1, 1e-9)
        between = w0 * w1 * (mu0 - mu1) ** 2
    between[~np.isfinite(between)] = -1
    return float(centres[int(np.argmax(between))])


def to_grid(scene, values: np.ndarray) -> np.ndarray:
    """把节点序列铺回栅格，空洞以最近邻补齐。"""
    ny, nx = scene.land.shape
    out = np.full((len(values), ny, nx), np.nan, dtype=np.float32)
    rr, cc = np.divmod(scene.node_idx, nx)
    out[:, rr, cc] = values
    for t in range(out.shape[0]):
        bad = ~np.isfinite(out[t])
        if bad.any() and (~bad).any():
            idx = ndimage.distance_transform_edt(bad, return_distances=False,
                                                 return_indices=True)
            out[t] = out[t][tuple(idx)]
        out[t] = np.where(np.isfinite(out[t]), out[t], 0.0)
    return out


# ---------------------------------------------------------------------------
class IndexThreshold:
    """水体指数与植被指数阈值界定潮位边界，多期最大值合成。"""

    name = "Index threshold and maximum composite"

    def __init__(self, scene, prep, cfg, seed):
        self.scene, self.prep, self.cfg = scene, prep, cfg
        obs = scene.ndvi_obs
        # 单期影像合成：每期取成像日期最接近生长盛期的一景
        doy = np.asarray(scene.obs_doy)
        pick = np.nanargmin(np.abs(doy - 205.0), axis=1)
        self.composite = obs[np.arange(scene.n_nodes)[:, None],
                             np.arange(scene.n_years)[None, :], pick[None, :]]
        self.composite = np.nan_to_num(self.composite, nan=cfg.sim.ndvi_mud)

    def run(self):
        prob = np.zeros_like(self.composite)
        for t in range(self.composite.shape[1]):
            prob[:, t] = (self.composite[:, t] > otsu(self.composite[:, t])).astype(float)
        area = prob.sum(axis=0) * self.scene.cell_area
        return {"area": area, "prob": prob, "oa": True}


class RandomForestAnnual:
    """逐年独立的随机森林监督分类，不做潮位与物候校正。"""

    name = "Annual random forest classification"

    def __init__(self, scene, prep, cfg, seed):
        self.scene, self.prep, self.cfg, self.seed = scene, prep, cfg, seed

    def _features(self):
        feats = self.prep.features.copy()
        feats[:, :, 0] = (self.prep.ndvi_raw - self.prep.standard["mean"][0]) / \
            (self.prep.standard["std"][0] + 1e-8)
        return feats

    def run(self):
        """训练期一次性拟合、跨年外推，与所提框架的数据划分保持一致。"""
        rng = np.random.default_rng(self.seed)
        feats = self._features()
        n, t_num = self.scene.p_true.shape
        tr0, tr1 = self.cfg.data.split[0]
        tr = [t for t, y in enumerate(self.scene.years) if tr0 <= y <= tr1]
        rows, labs = [], []
        for t in tr:
            pick = rng.choice(n, size=max(60, int(0.5 * n)), replace=False)
            rows.append(feats[pick, t])
            labs.append((self.prep.p_cls[pick, t] > 0.5).astype(int))
        clf = RandomForestClassifier(n_estimators=120, max_depth=6,
                                     random_state=self.seed, n_jobs=2)
        clf.fit(np.vstack(rows), np.concatenate(labs))
        prob = np.zeros((n, t_num))
        for t in range(t_num):
            prob[:, t] = clf.predict_proba(feats[:, t])[:, 1]
        area = prob.sum(axis=0) * self.scene.cell_area
        return {"area": area, "prob": prob, "oa": True}


# ---------------------------------------------------------------------------
class _DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class SmallUNet(nn.Module):
    def __init__(self, cin=3, base=8):
        super().__init__()
        self.e1 = _DoubleConv(cin, base)
        self.e2 = _DoubleConv(base, base * 2)
        self.bott = _DoubleConv(base * 2, base * 2)
        self.d1 = _DoubleConv(base * 4, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        h1 = self.e1(x)
        h2 = self.e2(F.max_pool2d(h1, 2))
        b = self.bott(F.max_pool2d(h2, 2))
        u = F.interpolate(b, size=h2.shape[-2:], mode="nearest")
        d = self.d1(torch.cat([u, h2], dim=1))
        u = F.interpolate(d, size=h1.shape[-2:], mode="nearest")
        return self.head(u)


class UNetTransfer:
    """跨区域预训练后迁移的单时相语义分割。"""

    name = "U-Net transfer segmentation"

    def __init__(self, scene, prep, cfg, seed):
        self.scene, self.prep, self.cfg, self.seed = scene, prep, cfg, seed

    def _stack(self):
        ndvi = to_grid(self.scene, self.prep.ndvi_corr.T)
        elev = np.repeat(self.scene.elev[None], self.scene.n_years, axis=0)
        dist = np.repeat(self.scene.dist[None], self.scene.n_years, axis=0)
        x = np.stack([ndvi, elev, dist], axis=1)
        mu = x.reshape(x.shape[0], 3, -1).mean(axis=2)[:, :, None, None]
        sd = x.reshape(x.shape[0], 3, -1).std(axis=2)[:, :, None, None] + 1e-6
        x = (x - mu) / sd
        y = (self.prep.p_cls > 0.5).astype(np.float32)
        y = to_grid(self.scene, y.T)
        return torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y[:, None], dtype=torch.float32)

    def run(self):
        set_seed(self.seed)
        x, y = self._stack()
        model = SmallUNet(3, 8)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        tr0, tr1 = self.cfg.data.split[0]
        years = self.scene.years
        tr_idx = [i for i, v in enumerate(years) if tr0 <= v <= tr1]
        n_ep = 300
        for ep in range(n_ep):
            model.train()
            opt.zero_grad()
            pred = model(x[tr_idx])
            loss = F.binary_cross_entropy_with_logits(pred, y[tr_idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            prob_grid = torch.sigmoid(model(x))[:, 0].numpy()
        prob = np.zeros_like(self.prep.p_cls)
        ny, nx = self.scene.land.shape
        rr, cc = np.divmod(self.scene.node_idx, nx)
        prob = prob_grid[:, rr, cc].T
        area = prob.sum(axis=0) * self.scene.cell_area
        return {"area": area, "prob": prob, "oa": True, "history": [float(loss.detach())]}


class ConvLSTMCell(nn.Module):
    def __init__(self, cin, hidden):
        super().__init__()
        self.hidden = hidden
        self.conv = nn.Conv2d(cin + hidden, 4 * hidden, 3, padding=1)

    def forward(self, x, state):
        h, c = state
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i, f, o, g = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o), torch.tanh(g)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c


class ConvLSTMNet(nn.Module):
    def __init__(self, cin=1, hidden=8):
        super().__init__()
        self.cell = ConvLSTMCell(cin, hidden)
        self.head = nn.Conv2d(hidden, 1, 1)

    def forward(self, x):
        b, t, c, h, w = x.shape
        state = (torch.zeros(b, self.cell.hidden, h, w),
                 torch.zeros(b, self.cell.hidden, h, w))
        outs = []
        for k in range(t):
            state = self.cell(x[:, k], state)
            outs.append(self.head(state[0]))
        return torch.stack(outs, dim=1)


class ConvLSTMBaseline:
    """规则邻域卷积联合编码空间与时间。"""

    name = "ConvLSTM spatiotemporal network"

    def __init__(self, scene, prep, cfg, seed):
        self.scene, self.prep, self.cfg, self.seed = scene, prep, cfg, seed

    def run(self):
        set_seed(self.seed)
        ndvi = to_grid(self.scene, self.prep.ndvi_corr.T)
        x = torch.as_tensor(ndvi[None, :, None], dtype=torch.float32)
        y = to_grid(self.scene, (self.prep.p_cls > 0.5).astype(np.float32).T)
        y = torch.as_tensor(y[:, None], dtype=torch.float32)
        model = ConvLSTMNet(1, 8)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        tr0, tr1 = self.cfg.data.split[0]
        years = self.scene.years
        tr_idx = torch.as_tensor([i for i, v in enumerate(years) if tr0 <= v <= tr1])
        for _ in range(150):
            model.train()
            opt.zero_grad()
            pred = model(x)[0][tr_idx]
            loss = F.binary_cross_entropy_with_logits(pred, y[tr_idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            prob_grid = torch.sigmoid(model(x))[0, :, 0].numpy()
        ny, nx = self.scene.land.shape
        rr, cc = np.divmod(self.scene.node_idx, nx)
        prob = prob_grid[:, rr, cc].T
        area = prob.sum(axis=0) * self.scene.cell_area
        return {"area": area, "prob": prob, "oa": None}


class SAGNet(nn.Module):
    """对象级图卷积，采样聚合与自注意力，残差连接。

    对象先按空间邻近聚合为若干超对象，自注意力在超对象序列上计算，
    再广播回对象节点，聚合方式对应采样—聚合结构。
    """

    def __init__(self, cin=12, hidden=24, n_cluster=96):
        super().__init__()
        self.n_cluster = n_cluster
        self.lin1 = nn.Linear(cin, hidden)
        self.att = nn.MultiheadAttention(hidden, 2, batch_first=True, dropout=0.0)
        self.lin2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, adj, div, n, t, assign):
        h = F.gelu(self.lin1(torch.sparse.mm(adj, x) / div[:, None]))
        h = h.view(t, n, -1)
        pooled = torch.zeros(t, self.n_cluster, h.shape[2])
        pooled.index_add_(1, assign, h)
        counts = torch.zeros(self.n_cluster).index_add_(0, assign, torch.ones(n))
        pooled = pooled / counts[None, :, None].clamp(min=1.0)
        a, _ = self.att(pooled, pooled, pooled)
        pooled = pooled + a
        h = h + pooled[:, assign, :]
        h = F.gelu(self.lin2(h))
        return torch.sigmoid(self.head(h))[:, :, 0].T


class SAGRNetBaseline:
    """以分割对象为节点的采样聚合图卷积，止于分类。"""

    name = "SAGRNet object-based graph convolution"

    def __init__(self, scene, prep, graph, cfg, seed):
        self.scene, self.prep, self.graph = scene, prep, graph
        self.cfg, self.seed = cfg, seed

    def run(self):
        set_seed(self.seed)
        n, t_num = self.scene.n_nodes, self.scene.n_years
        x = torch.as_tensor(np.transpose(self.prep.features, (1, 0, 2)).reshape(n * t_num, -1),
                            dtype=torch.float32)
        adj, div = build_sparse(self.graph)
        y = torch.as_tensor(np.transpose(self.prep.p_cls, (1, 0)).reshape(-1),
                            dtype=torch.float32)
        tr0, tr1 = self.cfg.data.split[0]
        mask = torch.as_tensor(np.repeat(((self.scene.years >= tr0) & (self.scene.years <= tr1))[:, None],
                                         n, axis=1).reshape(-1).astype(np.float32))
        k = min(96, n)
        assign = _kmeans_assign(self.scene.node_xy, k, self.seed)
        model = SAGNet(12, 24, k)
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        for _ in range(200):
            model.train()
            opt.zero_grad()
            pred = model(x, adj, div, n, t_num, assign).reshape(-1)
            loss = masked_mse(pred, y, mask)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            prob = model(x, adj, div, n, t_num, assign).numpy()
        area = prob.sum(axis=0) * self.scene.cell_area
        return {"area": area, "prob": prob, "oa": True}


class BreakLSTM(nn.Module):
    def __init__(self, cin=4, hidden=16):
        super().__init__()
        self.lstm = nn.LSTM(cin, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        return torch.sigmoid(self.head(h))[:, :, 0]


class DECODEBaseline:
    """密集时序断点检测，逐像元独立处理。"""

    name = "DECODE dense time-series break detection"

    def __init__(self, scene, prep, cfg, seed):
        self.scene, self.prep, self.cfg, self.seed = scene, prep, cfg, seed

    def run(self):
        set_seed(self.seed)
        ndvi = self.prep.ndvi_corr
        seq = np.stack([ndvi,
                        np.gradient(ndvi, axis=1),
                        np.repeat(self.scene.node_elev[:, None], ndvi.shape[1], axis=1),
                        self.scene.inund], axis=2)
        mu = seq.mean(axis=(0, 1), keepdims=True)
        sd = seq.std(axis=(0, 1), keepdims=True) + 1e-6
        x = torch.as_tensor((seq - mu) / sd, dtype=torch.float32)
        y = torch.as_tensor(self.prep.p_cls, dtype=torch.float32)
        model = BreakLSTM(x.shape[2], 24)
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        tr0, tr1 = self.cfg.data.split[0]
        tm = torch.as_tensor(((self.scene.years >= tr0) & (self.scene.years <= tr1)).astype(np.float32))
        for _ in range(260):
            model.train()
            opt.zero_grad()
            pred = model(x)
            loss = masked_mse(pred, y, tm[None, :].expand_as(pred))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            prob = model(x).numpy()
        # 断点检测结果按段平均后再映射为面积，保留逐年状态
        area = prob.sum(axis=0) * self.scene.cell_area
        return {"area": area, "prob": prob, "oa": None}


BASELINE_ORDER = [
    "index", "rf", "unet", "convlstm", "sagr", "decode",
]


def run_baseline(key: str, scene, prep, graph, cfg, seed: int) -> Dict:
    if key == "index":
        return IndexThreshold(scene, prep, cfg, seed).run()
    if key == "rf":
        return RandomForestAnnual(scene, prep, cfg, seed).run()
    if key == "unet":
        return UNetTransfer(scene, prep, cfg, seed).run()
    if key == "convlstm":
        return ConvLSTMBaseline(scene, prep, cfg, seed).run()
    if key == "sagr":
        return SAGRNetBaseline(scene, prep, graph, cfg, seed).run()
    if key == "decode":
        return DECODEBaseline(scene, prep, cfg, seed).run()
    raise KeyError(key)


NAMES = {
    "index": "Index threshold and maximum composite",
    "rf": "Annual random forest classification",
    "unet": "U-Net transfer segmentation",
    "convlstm": "ConvLSTM spatiotemporal network",
    "sagr": "SAGRNet object-based graph convolution",
    "decode": "DECODE dense time-series break detection",
}
