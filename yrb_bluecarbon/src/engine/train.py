# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""训练与推理：单种子训练、集成推理、权重存档。

训练目标为面积占比与碳密度两路的均方误差，两路权重相等，
以验证期损失执行早停，余弦退火调度学习率。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import torch.nn.functional as F

from ..models.stgnn import STGNN, build_sparse, masked_mse
from ..common.utils import set_seed


@dataclass
class TrainResult:
    area: np.ndarray
    density: np.ndarray
    history: Dict[str, List[float]] = field(default_factory=dict)
    best_epoch: int = 0
    best_val: float = float("inf")
    model_path: Optional[str] = None


def prepare_tensors(scene, prep, graph, cfg, device="cpu") -> Dict:
    n, t_num = scene.n_nodes, scene.n_years
    x = torch.as_tensor(np.transpose(prep.features, (1, 0, 2)).reshape(n * t_num, -1),
                        dtype=torch.float32)
    adj, div = build_sparse(graph, device)
    area_lab = torch.as_tensor(prep.p_cls, dtype=torch.float32)
    d_mean, d_std = float(scene.d_true.mean()), float(scene.d_true.std() + 1e-6)
    dens_lab = torch.as_tensor((scene.d_true - d_mean) / d_std, dtype=torch.float32)
    dens_w = torch.ones((scene.n_nodes, scene.n_years), dtype=torch.float32)
    years = scene.years
    tr0, tr1 = cfg.data.split[0]
    va0, va1 = cfg.data.split[1]
    te0, te1 = cfg.data.split[2]
    tm = torch.as_tensor(((years >= tr0) & (years <= tr1)).astype(np.float32))
    # 验证集取训练期内随机 12% 的节点—年份样本，避免三年窗口的早停抖动
    rng = np.random.default_rng(cfg.train.seeds[0])
    hold = torch.as_tensor((rng.random((n, t_num)) < 0.12).astype(np.float32))
    vm_year = torch.as_tensor(((years >= tr0) & (years <= tr1)).astype(np.float32))
    vm = hold * vm_year[None, :]
    tm = tm * (1.0 - hold)
    tem = torch.as_tensor(((years >= te0) & (years <= te1)).astype(np.float32))
    tr_sel = (tm if tm.dim() == 2 else tm[None, :].expand(n, t_num)) > 0
    area_var = torch.as_tensor(float(area_lab[tr_sel].var()) + 1e-6)
    dens_var = torch.as_tensor(float(dens_lab[tr_sel].var()) + 1e-6)
    return {"x": x, "adj": adj, "div": div, "area_lab": area_lab,
            "area_var": area_var, "dens_var": dens_var,
            "d_mean": d_mean, "d_std": d_std,
            "dens_lab": dens_lab, "dens_w": dens_w,
            "train_mask": tm, "val_mask": vm, "test_mask": tem,
            "n_nodes": n, "n_years": t_num}


def _warm_start(model, data) -> None:
    """以训练期最小二乘解初始化两条直连支路，卷积支路零初始化。"""
    n, t_num = data["n_nodes"], data["n_years"]
    x = data["x"].numpy()
    tmb = data["train_mask"].numpy() > 0
    if tmb.ndim == 1:
        tmb = np.repeat(tmb[:, None], n, axis=1)
    rows = tmb.T.reshape(-1)
    xs = x[rows]
    xt = torch.as_tensor(xs, dtype=torch.float32)
    for module, key in ((model.skip_area, "area_lab"), (model.skip_density, "dens_lab")):
        raw = data[key].numpy().T.reshape(-1)[rows]
        # 面积占比头带 sigmoid，热启动在 logit 尺度上求解；碳密度为线性输出
        if key == "area_lab":
            ys = np.log(np.clip(raw, 0.01, 0.99) / (1.0 - np.clip(raw, 0.01, 0.99)))
        else:
            ys = raw
        with torch.no_grad():
            act = F.gelu(module[0](xt)).numpy()
        A = np.column_stack([act, np.ones(act.shape[0])])
        coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
        with torch.no_grad():
            module[2].weight.copy_(torch.as_tensor(coef[:-1][None, :], dtype=torch.float32))
            module[2].bias.copy_(torch.as_tensor(float(coef[-1]), dtype=torch.float32))


def _loss(pred_area, pred_dens, data, mask, cfg):
    """两路损失按目标方差归一后等权相加，避免量纲差异主导梯度。"""
    m = mask if mask.dim() == 2 else mask[None, :]
    la = masked_mse(pred_area, data["area_lab"], m.expand_as(pred_area))
    ld = masked_mse(pred_dens, data["dens_lab"],
                    m.expand_as(pred_dens) * data["dens_w"])
    la = la / data["area_var"]
    ld = ld / data["dens_var"]
    return cfg.train.loss_weight_area * la + cfg.train.loss_weight_density * ld


def train_one(cfg, data, seed: int, variant: str = "full",
              save_path: Optional[str] = None,
              epochs: Optional[int] = None,
              keep_history: bool = True) -> TrainResult:
    set_seed(seed)
    n, t_num = data["n_nodes"], data["n_years"]
    dilations = (1, 1, 1) if variant == "fixed_dilation" else cfg.model.dilations
    model = STGNN(in_dim=cfg.model.in_dim, hidden=cfg.model.hidden,
                  gcn_layers=cfg.model.gcn_layers, kernel=cfg.model.kernel_size,
                  dilations=dilations, dropout=cfg.model.dropout,
                  use_graph=(variant != "no_graph"),
                  density_scale=cfg.model.density_scale)
    _warm_start(model, data)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr,
                           weight_decay=cfg.train.weight_decay)
    n_epoch = epochs or cfg.train.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epoch)

    best, best_state, best_epoch, wait = float("inf"), None, 0, 0
    hist = {"train_loss": [], "val_loss": [], "area_rmse": [], "dens_rmse": []}
    for ep in range(n_epoch):
        model.train()
        opt.zero_grad()
        area, dens = model(data["x"], data["adj"], data["div"], n, t_num)
        loss = _loss(area, dens, data, data["train_mask"], cfg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            area_v, dens_v = model(data["x"], data["adj"], data["div"], n, t_num)
            val = _loss(area_v, dens_v, data, data["val_mask"], cfg)
        if keep_history:
            hist["train_loss"].append(float(loss.detach()))
            hist["val_loss"].append(float(val))
            vm_t = data["val_mask"]
            m = (vm_t if vm_t.dim() == 2 else vm_t[None, :].expand_as(area_v)) > 0
            hist["area_rmse"].append(float(torch.sqrt(((area_v - data["area_lab"]) ** 2)[m].mean())))
            hist["dens_rmse"].append(float(torch.sqrt(((dens_v - data["dens_lab"]) ** 2)[m].mean())))
        if float(val) < best - 1e-6:
            best, best_epoch, wait = float(val), ep + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.train.patience and ep + 1 >= cfg.train.min_epochs:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        area, dens = model(data["x"], data["adj"], data["div"], n, t_num)
    area = area.numpy()
    dens = dens.numpy() * data["d_std"] + data["d_mean"]

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({"state_dict": model.state_dict(),
                    "config": {"in_dim": cfg.model.in_dim, "hidden": cfg.model.hidden,
                               "gcn_layers": cfg.model.gcn_layers,
                               "kernel": cfg.model.kernel_size,
                               "dilations": dilations,
                               "use_graph": variant != "no_graph",
                               "density_scale": cfg.model.density_scale},
                    "seed": seed, "variant": variant, "best_epoch": best_epoch},
                   save_path)
    return TrainResult(area=area, density=dens, history=hist,
                       best_epoch=best_epoch, best_val=best, model_path=save_path)


def run_ensemble(cfg, data, seeds, tag: str = "full", variant: str = "full",
                 logger=None) -> Tuple[np.ndarray, np.ndarray, List[TrainResult]]:
    """多种子集成推理，返回堆叠的面积占比与碳密度。"""
    areas, dens, results = [], [], []
    for k, seed in enumerate(seeds):
        path = os.path.join(cfg.checkpoints, f"{tag}_seed{seed}.pth")
        res = train_one(cfg, data, seed, variant=variant, save_path=path)
        areas.append(res.area)
        dens.append(res.density)
        results.append(res)
        if logger:
            logger.info("  [%s] 种子 %d 最优轮次 %d，验证损失 %.5f，面积占比 RMSE %.4f",
                        tag, seed, res.best_epoch, res.best_val,
                        float(np.sqrt(np.mean((res.area - data["area_lab"].numpy()) ** 2))))
    return np.stack(areas), np.stack(dens), results


def load_model(cfg, path: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    conf = ckpt["config"]
    model = STGNN(in_dim=conf["in_dim"], hidden=conf["hidden"],
                  gcn_layers=conf["gcn_layers"], kernel=conf["kernel"],
                  dilations=tuple(conf["dilations"]),
                  use_graph=conf["use_graph"],
                  density_scale=conf["density_scale"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
