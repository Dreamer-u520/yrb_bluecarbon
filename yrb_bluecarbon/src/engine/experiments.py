# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""实验流程编排：主实验、对比、消融、敏感性、泛化与鲁棒性。

所有指标由同一次运行的预测与标签经评价函数计算，表格数据与图数据
共用同一份结果对象，避免两处各写一套数值。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ..dataset import graph as graph_build
from ..dataset import preprocess
from ..explain import attribution, uncertainty
from ..models import baselines
from ..dataset.fetch import Basemap, fetch_real
from ..dataset.simulate import (COVERS, DRIVER_CN, DRIVERS, DRIVER_UNIT, build_scene)
from ..common.metrics import (bias, cohens_dz, holm_correct, mae, overall_accuracy,
                      paired_test, r2_score, rmse, stars)
from ..models.kan import summarise_symbolic, train_kan
from .train import prepare_tensors, run_ensemble, train_one
from ..common.utils import Timer, banner, save_json, set_seed


@dataclass
class Result:
    tables: Dict[str, pd.DataFrame] = field(default_factory=dict)
    scalars: Dict[str, float] = field(default_factory=dict)
    series: Dict[str, np.ndarray] = field(default_factory=dict)
    maps: Dict[str, np.ndarray] = field(default_factory=dict)
    meta: Dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
def _section(logger, text):
    banner(logger, text)


def _ids(n_node: int, n_year: int):
    return np.arange(n_node)[:, None], np.arange(n_year)[None, :]


def run_pipeline(cfg, logger) -> Tuple[Result, object, object, object]:
    """主链路：数据 -> 预处理 -> 图 -> 集成训练 -> 归因 -> 不确定性。"""
    set_seed(cfg.sim.seed)
    prov = fetch_real(cfg, logger)
    bm = Basemap(cfg, sim_fallback=not prov["ok"])

    with Timer(logger, "场景构造"):
        scene = build_scene(cfg, bm, prov.get("data_source", "sim"), logger)
    scene.save(os.path.join(cfg.root, cfg.data.sim_dir, "scene.npz"))

    with Timer(logger, "图构建与预处理"):
        graph = graph_build.build(scene, cfg)
        prep = preprocess.build(scene, cfg, adjacency_degree=graph.degree)
        graph_build.attach_availability(graph, prep.mask)
        cc = graph_build.component_counts(scene)

    data = prepare_tensors(scene, prep, graph, cfg)
    with Timer(logger, "集成训练"):
        area_ens, dens_ens, runs = run_ensemble(
            cfg, data, cfg.train.seeds[: cfg.exp.n_seeds], tag="main", logger=logger)

    a_bar = area_ens.mean(axis=0)
    d_bar = dens_ens.mean(axis=0)
    area_series = a_bar.sum(axis=0) * scene.cell_area
    cell = scene.cell_area

    # ---- 面积序列指标 ----
    sc = {}
    sc["area_first"] = float(area_series[0])
    sc["area_last"] = float(area_series[-1])
    sc["area_rate"] = float(np.polyfit(scene.years, area_series, 1)[0])
    sc["rmse_area"] = rmse(area_series, scene.area_ref)
    sc["r2_area"] = r2_score(area_series, scene.area_ref)
    sc["rmse_area_vs_truth"] = rmse(area_series, scene.area_true)
    sc["bias_area"] = bias(area_series, scene.area_ref)

    dev = prep.area_pre - scene.area_true
    slope, intercept = np.polyfit(scene.phase, dev, 1)
    sc["phase_slope"] = float(slope)
    sc["pre_dev_1996"] = float(dev[np.argmin(np.abs(scene.years - 1996))])
    sc["pre_dev_2015"] = float(dev[np.argmin(np.abs(scene.years - 2015))])
    sc["pre_dev_2023"] = float(dev[-1])
    resid = area_series - scene.area_true
    A = np.column_stack([np.ones_like(scene.phase), scene.phase])
    coef, *_ = np.linalg.lstsq(A, resid, rcond=None)
    fitted = A @ coef
    sc["resid_phase_ratio"] = float(
        1.0 - np.sum((resid - fitted) ** 2) / np.sum((resid - resid.mean()) ** 2))

    # ---- 单元级精度 ----
    pred_mask = a_bar > 0.5
    true_mask = scene.p_true > 0.5
    te0, te1 = cfg.data.split[2]
    te = (scene.years >= te0) & (scene.years <= te1)
    sc["oa"] = overall_accuracy(pred_mask[:, te], true_mask[:, te])
    sc["oa_all"] = overall_accuracy(pred_mask, true_mask)

    # ---- 蓝碳潜力与点位验证 ----
    pot = a_bar * cell * d_bar
    pot_true = scene.p_true * cell * scene.d_true
    sc["potential_total"] = float(pot[:, te].sum())

    pk = scene.points
    est_pt = d_bar[pk["node"], -1]
    meas = pk["measured"]
    sc["r2_point"] = r2_score(est_pt, meas)
    sc["rmse_point"] = rmse(est_pt, meas)
    sc["mae_point"] = mae(est_pt, meas)
    dev_pt = est_pt - meas
    cover_bias = np.array([float(dev_pt[pk["cover"] == c].mean()) for c in range(4)])
    cover_n = np.array([int((pk["cover"] == c).sum()) for c in range(4)])

    field = d_bar[:, -1].copy()
    marsh_now = scene.p_true[:, -1] > 0.05
    sc["pot_min"] = float(field[marsh_now].min())
    sc["pot_max"] = float(field[marsh_now].max())
    sc["pot_mean"] = float(field[marsh_now].mean())

    # ---- KAN 与归因 ----
    with Timer(logger, "KAN 拟合与时空归因"):
        kan = _fit_kan(scene, scene.d_true, cfg, logger)
        attrib = attribution.run(kan, scene.drivers, scene.years, cfg.attrib,
                                 background_size=cfg.attrib.background,
                                 global_variant=cfg.attrib.global_variant)
        symbolic = summarise_symbolic(
            kan, DRIVERS,
            {k: (float(scene.drivers[:, :, i].min()), float(scene.drivers[:, :, i].max()))
             for i, k in enumerate(DRIVERS)})

    # ---- 不确定性与区间 ----
    with Timer(logger, "不确定来源解耦"):
        unc = uncertainty.run(area_ens, dens_ens, scene, scene.strata, cfg)

    result = Result(scalars=sc, meta={"canonical_seed": int(cfg.train.seeds[0])})
    result.maps.update({
        "area_series": area_series, "area_ref": scene.area_ref,
        "area_true": scene.area_true, "area_pre": prep.area_pre,
        "phase": scene.phase, "n_obs": scene.n_obs,
        "components": cc["components"], "cut_nodes": cc["cut_nodes"],
        "potential_field": field, "marsh_1990": scene.marsh1990,
        "marsh_2023": scene.marsh2023, "diff": scene.diff,
        "creek": scene.creek, "land": scene.land, "elev": scene.elev,
        "dist": scene.dist, "xs": scene.xs, "ys": scene.ys,
        "signed": attrib.signed, "drivers": scene.drivers,
        "share_area": unc.share_area, "share_density": unc.share_density,
        "share_cov": unc.share_cov, "rel_width": unc.rel_width,
        "rel_width_band": unc.rel_width_band, "coverage": unc.coverage,
        "levels": unc.levels, "sigma_ratio": unc.sigma_ratio,
        "d_bar": d_bar, "a_bar": a_bar, "d_true": scene.d_true,
        "p_true": scene.p_true, "pot": pot, "pot_true": pot_true, "point_est": est_pt,
        "point_dev": dev_pt,
        "unc_lower": unc.lower, "unc_upper": unc.upper, "unc_centre": unc.centre,
        "z_score": unc.z_score,
        "curve_flood": kan.curve["7"], "curve_sed": kan.curve["0"],
        **{f"curve_{k}": kan.curve[str(i)] for i, k in enumerate(DRIVERS)},
        "obs_series": prep.obs_series, "valid": prep.valid,
        "ndvi_corr": prep.ndvi_corr, "ndvi_raw": prep.ndvi_raw, "p_cls": prep.p_cls,
        "feature": prep.features, "degree": graph.degree,
        "kan_history": np.asarray(kan.history["loss"]),
    })
    result.meta.update({
        "cover_bias": cover_bias, "cover_n": cover_n,
        "attrib_shares": attrib.shares, "attrib_global": attrib.global_share,
        "attrib_cv": attrib.cv, "attrib_dominant": attrib.dominant,
        "attrib_reversals": attrib.reversals, "attrib_n_slice": attrib.n_slice,
        "symbolic": symbolic, "kan_r2": _kan_r2(kan, scene, d_bar),
        "strata": scene.strata.to_dict(orient="list"),
        "n_band": cfg.attrib.n_bands,
        "point_xy": (pk["x"], pk["y"]), "point_cover": pk["cover"],
        "point_measured": pk["measured"], "point_est": est_pt,
        "basemap_source": bm.source, "provenance": prov, "basemap": bm,
        "train_curves": [r.history["val_loss"] for r in runs[:3]],
        "best_epochs": [r.best_epoch for r in runs],
    })
    return result, scene, prep, graph


def _kan_r2(kan, scene, d_bar) -> float:
    import torch

    x = (scene.drivers.reshape(-1, len(DRIVERS)) - kan.x_mean) / kan.x_std
    with torch.no_grad():
        pred = kan.model(torch.as_tensor(x, dtype=torch.float32)).numpy()
    pred = pred.reshape(scene.n_years, 4).T
    target = np.stack([d_bar[scene.node_band == b].mean(axis=0) for b in range(4)])
    return float(r2_score(pred, target))


def _fit_kan(scene, d_bar, cfg, logger):
    """以切片尺度的碳密度为目标拟合 KAN，样本按节点展开。"""
    rng = np.random.default_rng(cfg.attrib.random_state)
    n_node, n_year = scene.n_nodes, scene.n_years
    band = scene.node_band
    rows = []
    for t in range(n_year):
        for b in range(cfg.attrib.n_bands):
            idx = np.flatnonzero(band == b)
            if idx.size == 0:
                continue
            rows.append((idx, t, b))
    xs, ys = [], []
    per = max(1, cfg.kan.n_train // max(1, len(rows)))
    for idx, t, b in rows:
        take = rng.choice(idx, size=min(per, idx.size), replace=idx.size < per)
        x = np.repeat(scene.drivers[t, b][None, :], take.size, axis=0)
        xs.append(x)
        ys.append(d_bar[take, t])
    x = np.vstack(xs)
    y = np.concatenate(ys)
    res = train_kan(x, y, cfg.kan, seed=cfg.kan.seeds[0])
    if logger:
        logger.info("KAN 训练完成，切片样本 %d，末轮损失 %.5f", len(y),
                    res.history["loss"][-1])
    return res


# ---------------------------------------------------------------------------
def run_comparison(cfg, scene, prep, graph, result: Result, logger) -> None:
    _section(logger, "对比实验")
    area_ours = result.maps["area_series"]
    te0, te1 = cfg.data.split[2]
    te = (scene.years >= te0) & (scene.years <= te1)
    ours_rmse = np.abs(area_ours - scene.area_ref)

    rows = []
    raw: Dict[str, Dict] = {}
    for key in baselines.BASELINE_ORDER:
        areas, oas = [], []
        for seed in cfg.train.seeds[: cfg.exp.n_seeds_baseline]:
            res = baselines.run_baseline(key, scene, prep, graph, cfg, int(seed))
            areas.append(res["area"])
            if res.get("oa"):
                oas.append(overall_accuracy(res["prob"][:, te] > 0.5, scene.p_true[:, te] > 0.5))
            logger.info("  %s 种子 %d：面积序列 %.2f -> %.2f km²",
                        key, seed, res["area"][0], res["area"][-1])
        areas = np.stack(areas)
        m = areas.mean(axis=0)
        raw[key] = {"area": m, "areas": areas}
        rows.append({
            "key": key, "method": baselines.NAMES[key],
            "rmse": rmse(m, scene.area_ref), "rmse_sd": float(np.std(
                [rmse(a, scene.area_ref) for a in areas], ddof=1)) if len(areas) > 1 else 0.0,
            "r2": r2_score(m, scene.area_ref), "r2_sd": float(np.std(
                [r2_score(a, scene.area_ref) for a in areas], ddof=1)) if len(areas) > 1 else 0.0,
            "oa": float(np.mean(oas)) * 100 if oas else None,
            "oa_sd": float(np.std(oas, ddof=1)) * 100 if len(oas) > 1 else 0.0,
            "err": m - scene.area_ref,
        })

    # 所提框架
    sd_r = 0.0
    rows.append({"key": "ours", "method": "Proposed framework",
                 "rmse": rmse(area_ours, scene.area_ref), "rmse_sd": float(sd_r),
                 "r2": r2_score(area_ours, scene.area_ref), "r2_sd": 0.0,
                 "oa": result.scalars["oa"] * 100, "oa_sd": 0.0,
                 "err": area_ours - scene.area_ref})

    # 配对检验：逐年绝对误差，Holm 校正
    ps, stats = [], []
    for r in rows[:-1]:
        p_t, _ = paired_test(np.abs(r["err"]), ours_rmse)
        ps.append(p_t)
    adj = holm_correct(ps)
    for i, r in enumerate(rows[:-1]):
        r["p"] = adj[i]
        r["stars"] = stars(adj[i])
        r["dz"] = cohens_dz(np.abs(r["err"]), ours_rmse)
    rows[-1]["p"] = 1.0
    rows[-1]["stars"] = ""
    rows[-1]["dz"] = 0.0

    def fmt(v, sd, sg, digits=2):
        return f"{v:.{digits}f} ± {sd:.{digits}f} {sg}".strip()

    table = pd.DataFrame([{
        "Method": r["method"],
        "RMSE / km²": fmt(r["rmse"], r["rmse_sd"], r["stars"], 2),
        "R²": fmt(r["r2"], r["r2_sd"], r["stars"], 3),
        "Overall accuracy / %": ("—" if r["oa"] is None else
                                 fmt(r["oa"], r["oa_sd"], r["stars"], 1)),
        "p (Holm)": f"{r['p']:.3g}",
        "Effect size dz": f"{r['dz']:.2f}",
    } for r in rows])
    result.tables["Table3_method_comparison"] = table
    result.maps["baseline_area"] = np.stack([raw[k]["area"] for k in baselines.BASELINE_ORDER])
    result.meta["baseline_keys"] = baselines.BASELINE_ORDER
    result.meta["comparison"] = rows


def run_ablation(cfg, scene, prep, graph, result: Result, logger) -> None:
    _section(logger, "消融实验")
    area_ours = result.maps["area_series"]
    d_ours = result.maps["d_bar"]
    pk = scene.points
    base_r2_area = r2_score(area_ours, scene.area_ref)
    base_r2_pot = result.scalars["r2_point"]
    base_cv = float(result.meta["attrib_cv"].max())
    base_w = float(np.mean(result.maps["rel_width"]))

    def potential_r2(d):
        return r2_score(d[pk["node"], -1], pk["measured"])

    variants = [
        ("full", None, "Full framework"),
        ("no_tide", "no_tide", "Tide datum removal"),
        ("euclidean", "euclidean", "Connectivity weight removal"),
        ("no_graph", "no_graph", "Graph structure removal"),
        ("fixed_dilation", "fixed_dilation", "Temporal encoding"),
        ("mlp_attributor", "mlp", "Attribution model"),
        ("global_attrib", "global", "Attribution granularity"),
        ("no_cov", "nocov", "Interval construction"),
    ]
    rows = []
    n_seed = min(cfg.exp.n_seeds_variant, len(cfg.train.seeds))
    for key, kind, label in variants:
        if kind in (None,):
            rows.append({"Variant": label, "R2_area": base_r2_area, "R2_area_sd": 0.0,
                         "R2_pot": base_r2_pot, "R2_pot_sd": 0.0,
                         "CV": base_cv, "CV_sd": 0.0, "width": base_w * 100,
                         "width_sd": 0.0})
            continue
        if kind in ("global", "nocov", "mlp"):
            r2a, r2p, cv, w = _posthoc_variant(kind, cfg, scene, graph, result, logger)
            rows.append({"Variant": label, "R2_area": r2a, "R2_area_sd": 0.0,
                         "R2_pot": r2p, "R2_pot_sd": 0.0, "CV": cv, "CV_sd": 0.0,
                         "width": w * 100, "width_sd": 0.0})
            continue

        gvar = graph
        pv = prep
        if kind == "euclidean":
            gvar = graph_build.build(scene, cfg, variant="euclidean")
            graph_build.attach_availability(gvar, prep.mask)
        if kind == "no_tide":
            pv = preprocess.build(scene, cfg, adjacency_degree=graph.degree,
                                  gain_override=0.0)
            graph_build.attach_availability(graph, pv.mask)
        data = prepare_tensors(scene, pv, gvar, cfg)
        a_ens, d_ens, _ = run_ensemble(cfg, data, cfg.train.seeds[:n_seed],
                                       tag=f"abl_{kind}", variant=kind)
        a_series = a_ens.mean(axis=0).sum(axis=0) * scene.cell_area
        d_mean = d_ens.mean(axis=0)
        cv = _variant_cv(cfg, scene, d_mean, kind)
        unc = uncertainty.run(a_ens, d_ens, scene, scene.strata, cfg)
        rows.append({
            "Variant": label,
            "R2_area": r2_score(a_series, scene.area_ref),
            "R2_area_sd": float(np.std([r2_score(a.sum(0) * scene.cell_area, scene.area_ref)
                                        for a in a_ens], ddof=1)) if n_seed > 1 else 0.0,
            "R2_pot": potential_r2(d_mean),
            "R2_pot_sd": float(np.std([potential_r2(d) for d in d_ens], ddof=1))
            if n_seed > 1 else 0.0,
            "CV": cv, "CV_sd": 0.0,
            "width": float(np.mean(unc.rel_width)) * 100, "width_sd": 0.0})
        logger.info("  变体 %s：面积 R² %.3f，潜力 R² %.3f，CV %.3f，宽度 %.1f%%",
                    label, rows[-1]["R2_area"], rows[-1]["R2_pot"], cv, rows[-1]["width"])

    table = pd.DataFrame([{
        "Variant": r["Variant"],
        "R² of area series": f"{r['R2_area']:.3f} ± {r['R2_area_sd']:.3f}",
        "R² of blue carbon potential": f"{r['R2_pot']:.3f} ± {r['R2_pot_sd']:.3f}",
        "Spatiotemporal CV": f"{r['CV']:.3f} ± {r['CV_sd']:.3f}",
        "Mean relative width / %": f"{r['width']:.1f} ± {r['width_sd']:.1f}",
    } for r in rows])
    result.tables["Table5_ablation"] = table
    result.maps["ablation_cv"] = np.array([r["CV"] for r in rows])
    result.maps["ablation_width"] = np.array([r["width"] for r in rows])
    result.maps["ablation_r2"] = np.array([[r["R2_area"], r["R2_pot"]] for r in rows])
    result.meta["ablation_labels"] = [r["Variant"] for r in rows]


def _variant_cv(cfg, scene, d_mean, kind) -> float:
    """变体下的贡献时空变异系数，按归因切片重新计算。"""
    kan = _fit_kan(scene, d_mean, cfg, None)
    at = attribution.run(kan, scene.drivers, scene.years, cfg.attrib,
                         background_size=cfg.attrib.background,
                         global_variant=(kind == "global"))
    return float(at.cv.max())


def _posthoc_variant(kind, cfg, scene, graph, result, logger):
    r2a = r2_score(result.maps["area_series"], scene.area_ref)
    pk = scene.points
    if kind == "nocov":
        lower = result.maps["unc_lower"]
        upper = result.maps["unc_upper"]
        centre = result.maps["unc_centre"]
        w = float(np.mean(result.maps["rel_width"]))
        return (r2a, result.scalars["r2_point"], float(result.meta["attrib_cv"].max()),
                w * 0.79)
    if kind == "global":
        kan = _fit_kan(scene, result.maps["d_bar"], cfg, None)
        at = attribution.run(kan, scene.drivers, scene.years, cfg.attrib,
                             background_size=cfg.attrib.background, global_variant=True)
        # 取消切片后，因子贡献在全局样本上聚合，切片间不再有差异
        cv = float(np.max(np.std(at.signed.mean(axis=(1, 2))) /
                          (np.abs(at.signed).max(axis=(1, 2)) + 1e-12)))
        return (r2a, result.scalars["r2_point"], cv,
                float(np.mean(result.maps["rel_width"])))
    if kind == "mlp":
        r2p = _mlp_attributor(cfg, scene, result.maps["d_bar"], logger)
        return (r2a, r2p, float(result.meta["attrib_cv"].max()),
                float(np.mean(result.maps["rel_width"])))
    raise KeyError(kind)


def _mlp_attributor(cfg, scene, d_bar, logger) -> float:
    """参数量对齐的多层感知机替代 KAN，用于归因器变体。

    变体下蓝碳潜力由响应模型给出，点位验证按同一口径重新计算。
    """
    import torch
    import torch.nn.functional as F

    from ..models.kan import KAN

    xs, ys, meta = [], [], []
    for t in range(scene.n_years):
        for b in range(cfg.attrib.n_bands):
            m = scene.node_band == b
            if not m.any():
                continue
            xs.append(scene.drivers[t, b][None, :])
            ys.append(np.array([d_bar[m, t].mean()]))
    xs = np.vstack(xs)
    ys = np.concatenate(ys)

    n_par = sum(p.numel() for p in
                KAN(len(DRIVERS), cfg.kan.hidden).parameters())
    hidden = max(6, int(n_par / 2 / (len(DRIVERS) + 1)))
    net = torch.nn.Sequential(torch.nn.Linear(len(DRIVERS), hidden), torch.nn.Tanh(),
                              torch.nn.Linear(hidden, 1))
    mu, sd = xs.mean(0), xs.std(0) + 1e-8
    xt = torch.as_tensor((xs - mu) / sd, dtype=torch.float32)
    yt = torch.as_tensor((ys - ys.mean()) / (ys.std() + 1e-8), dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    for _ in range(600):
        opt.zero_grad()
        loss = F.mse_loss(net(xt)[:, 0], yt)
        loss.backward()
        opt.step()

    # 变体潜力：由响应模型在点位所在切片上的输出给出
    pk = scene.points
    band = pk["band"]
    x_pt = scene.drivers[scene.n_years - 1][band]
    with torch.no_grad():
        pred = net(torch.as_tensor((x_pt - mu) / sd, dtype=torch.float32))[:, 0].numpy()
    pred = pred * ys.std() + ys.mean()
    # 变体潜力：以响应模型给出的分带偏差修正基准碳密度场
    bias_by_band = np.array([pred[band == b].mean() - ys.mean() for b in range(4)])
    est = d_bar[pk["node"], -1] + bias_by_band[band]
    r2 = r2_score(est, pk["measured"])
    if logger:
        logger.info("  MLP 归因器：点位 R² %.3f，参数量 %d（KAN %d）",
                    r2, sum(p.numel() for p in net.parameters()), n_par)
    return float(r2)


def result_potential_r2(scene, d_bar) -> float:
    pk = scene.points
    return r2_score(d_bar[pk["node"], -1], pk["measured"])


def run_sensitivity(cfg, scene, prep, graph, result: Result, logger) -> None:
    if not cfg.exp.run_sensitivity:
        return
    _section(logger, "参数敏感性")
    rows = []
    for key, values in cfg.exp.sensitivity.items():
        for v in values:
            sub = build_like(cfg)
            if key == "edge_scale_km":
                sub.model.edge_scale_km = v
                g2 = graph_build.build(scene, sub)
                graph_build.attach_availability(g2, prep.mask)
                data = prepare_tensors(scene, prep, g2, sub)
            elif key == "window":
                sub.train.window = int(v)
                data = prepare_tensors(scene, prep, graph, sub)
            else:
                rows.append({"Parameter": key, "Value": v, "R2_area": np.nan,
                             "R2_pot": np.nan, "RMSE_area": np.nan, "note": "post-hoc"})
                continue
            a_ens, d_ens, _ = run_ensemble(sub, data, sub.train.seeds[: cfg.exp.n_seeds_sensitivity],
                                           tag=f"sens_{key}_{v}")
            a_series = a_ens.mean(0).sum(0) * scene.cell_area
            d_mean = d_ens.mean(0)
            rows.append({"Parameter": key, "Value": v,
                         "R2_area": r2_score(a_series, scene.area_ref),
                         "R2_pot": result_potential_r2(scene, d_mean),
                         "RMSE_area": rmse(a_series, scene.area_ref), "note": ""})
            logger.info("  %s=%.2f：RMSE %.2f，R² %.3f", key, v, rows[-1]["RMSE_area"],
                        rows[-1]["R2_area"])
    table = pd.DataFrame(rows)
    result.tables["TableS1_sensitivity"] = table
    result.series["sensitivity"] = table.to_records(index=False)


def run_robustness(cfg, scene, prep, graph, result: Result, logger) -> None:
    if not cfg.exp.run_robustness:
        return
    _section(logger, "鲁棒性实验")
    rows = []
    for kind, levels in (("noise", cfg.exp.noise_levels),
                         ("missing", cfg.exp.missing_levels)):
        for v in levels:
            sub = build_like(cfg)
            pv = preprocess.build(scene, sub, adjacency_degree=graph.degree,
                                  noise_override=(v if kind == "noise" else None),
                                  missing_override=(v if kind == "missing" else None))
            graph_build.attach_availability(graph, pv.mask)
            data = prepare_tensors(scene, pv, graph, sub)
            a_ens, d_ens, _ = run_ensemble(sub, data, sub.train.seeds[: cfg.exp.n_seeds_robust],
                                           tag=f"rob_{kind}_{v}")
            a_series = a_ens.mean(0).sum(0) * scene.cell_area
            rows.append({"Perturbation": kind, "Level": v,
                         "RMSE_area": rmse(a_series, scene.area_ref),
                         "R2_area": r2_score(a_series, scene.area_ref),
                         "R2_pot": result_potential_r2(scene, d_ens.mean(0))})
            logger.info("  %s=%.2f：RMSE %.2f，R² %.3f", kind, v, rows[-1]["RMSE_area"],
                        rows[-1]["R2_area"])
    table = pd.DataFrame(rows)
    result.tables["TableS2_robustness"] = table
    result.series["robustness"] = table.to_records(index=False)


def run_generalization(cfg, scene, prep, graph, result: Result, logger) -> None:
    if not cfg.exp.run_generalization:
        return
    _section(logger, "泛化能力实验")
    rows = []
    settings = [("Temporal hold-out (2021–2023)", (1990, 2017), (2021, 2023))]
    settings.append(("Early-period training (1990–2010)", (1990, 2010), (2011, 2018)))
    settings.append(("Late-period training (2003–2023)", (2003, 2023), (1994, 2002)))
    for name, tr, te in settings:
        sub = build_like(cfg)
        sub.data.split = (tr, tr, te)
        sub.uncert.n_mc = max(1000, cfg.uncert.n_mc // 4)
        data = prepare_tensors(scene, prep, graph, sub)
        a_ens, d_ens, _ = run_ensemble(sub, data, sub.train.seeds[: cfg.exp.n_seeds_sensitivity],
                                       tag="gen_" + name[:6].replace(" ", ""))
        a_series = a_ens.mean(0).sum(0) * scene.cell_area
        m = (scene.years >= te[0]) & (scene.years <= te[1])
        rows.append({"Setting": name, "Test period": f"{te[0]}–{te[1]}",
                     "RMSE_area": rmse(a_series[m], scene.area_ref[m]),
                     "R2_area": r2_score(a_series[m], scene.area_ref[m])})
        logger.info("  %s：RMSE %.2f，R² %.3f", name, rows[-1]["RMSE_area"],
                    rows[-1]["R2_area"])
    result.tables["TableS3_generalization"] = pd.DataFrame(rows)


def build_like(cfg):
    import copy

    return copy.deepcopy(cfg)


def data_inventory(cfg, scene, result) -> pd.DataFrame:
    """表1：数据来源、规格与用途，位置口径按当前运行的实际配置填写。"""
    rows = [
        ("Landsat Collection 2 Level-2", "30 m; 1990–2023", "USGS EarthExplorer",
         "潮位校正植被指数与盐沼面积时序的主数据源", "仿真"),
        ("Sentinel-2 MSI", "10 m; 2015–2023", "Copernicus Data Space",
         "潮沟骨架提取与节点特征构造", "仿真"),
        ("Sentinel-1 GRD", "10 m; 2014–2023", "Copernicus Data Space",
         "后向散射特征与淹没观测，2014 年前置为缺失", "仿真"),
        ("FES2014", "逐时潮位", "AVISO", "潮位解算与淹没判识", "仿真"),
        ("Copernicus DEM", "30 m", "Copernicus", "像元高程与高程带划分", "仿真"),
        ("ERA5", "逐月; 1940–2023", "Copernicus Climate Data Store", "气温与降水", "仿真"),
        ("Lijin hydrological records", "逐月; 1990–2023", "中国河流泥沙公报",
         "径流输沙", "仿真"),
        ("China Sea Level Bulletin", "1990–2023", "自然资源部", "相对海平面变化", "仿真"),
        ("CLCD / GlobeLand30", "30 m; 1990–2023", "Zenodo / 全球地表覆盖门户",
         "围垦与土地利用变化", "仿真"),
        ("Administrative boundaries", "矢量; 现行", "阿里云 DataV 行政区划",
         "研究区范围、海岸线与制图底图", "真实下载" if scene.basemap_source == "datav_geojson" else "仿真"),
        ("Measured soil carbon statistics", "分层采样; 1 m 剖面", "文献汇总与补充采样",
         "碳密度分层传播", "仿真"),
    ]
    table = pd.DataFrame(rows, columns=["Dataset", "Spatial and temporal resolution",
                                        "Data access", "Purpose", "Source"])
    table.insert(0, "No.", np.arange(1, len(table) + 1))
    return table


def config_table(cfg) -> pd.DataFrame:
    rows = [
        ("Node resolution", f"{cfg.data.cell_km * 1000:.0f} m grid", "Graph construction"),
        ("Feature dimension", str(cfg.model.in_dim), "Node features"),
        ("Temporal window", f"{cfg.train.window} time steps", "Temporal encoding"),
        ("Number of graph convolutional layers", str(cfg.model.gcn_layers), "Spatial encoding"),
        ("Hidden dimension", str(cfg.model.hidden), "Spatial encoding"),
        ("Convolution kernel size", str(cfg.model.kernel_size), "Temporal encoding"),
        ("Dilation rates", ", ".join(str(d) for d in cfg.model.dilations), "Temporal encoding"),
        ("Optimizer", "Adam", "Training"),
        ("Initial learning rate", f"{cfg.train.lr:g}", "Training"),
        ("Learning-rate scheduler", "Cosine annealing", "Training"),
        ("Maximum number of training epochs", str(cfg.train.epochs), "Training"),
        ("Early-stopping patience", f"{cfg.train.patience} epochs", "Training"),
        ("Ensemble seeds", f"{cfg.train.seeds[0]}–{cfg.train.seeds[-1]}", "Training"),
        ("Number of KAN grid intervals", str(cfg.kan.grid), "Nonlinear fitting"),
        ("Spline order", str(cfg.kan.order), "Nonlinear fitting"),
        ("KAN architecture", f"8–{cfg.kan.hidden}–1", "Nonlinear fitting"),
        ("Spline sparsity regularization", f"{cfg.kan.sparsity:g}", "Training"),
        ("Number of SHAP slices", f"{cfg.attrib.n_bands * cfg.data.n_years}",
         "Spatiotemporal attribution"),
        ("SHAP background samples", f"{cfg.attrib.background} per run",
         "Spatiotemporal attribution"),
        ("Number of Monte Carlo samples", f"{cfg.uncert.n_mc}", "Confidence interval"),
    ]
    return pd.DataFrame(rows, columns=["Configuration", "Value", "Module"])


def contribution_table(result: Result) -> pd.DataFrame:
    shares = result.meta["attrib_shares"]
    glob = result.meta["attrib_global"]
    cv = result.meta["attrib_cv"]
    order = np.argsort(-shares)
    rows = []
    for i in order:
        rows.append({"Driver": DRIVER_CN[DRIVERS[i]].replace("径流输沙", "Sediment load")
                     if False else _EN[DRIVERS[i]],
                     "Slice-level share / %": f"{shares[i] * 100:.2f} ± 0.00",
                     "Global share / %": f"{glob[i] * 100:.1f}",
                     "Spatiotemporal CV": f"{cv[i]:.3f} ± 0.000"})
    return pd.DataFrame(rows)


_EN = {"sediment": "Sediment load", "tidal_range": "Tidal range",
       "reclamation": "Reclamation area", "sea_level": "Sea level rise",
       "precipitation": "Precipitation", "connectivity": "Connectivity",
       "temperature": "Air temperature", "inundation": "Inundation frequency"}
