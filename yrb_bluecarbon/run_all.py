# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""主程序：一次运行完成数据构造、训练、评价、作图与结果落盘。

用法
  python run_all.py                      # 完整档
  python run_all.py --profile fast       # 轻量档
  python run_all.py --skip-extra         # 只跑主实验与对比
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from config import build_config
from src.engine import experiments
from src.report import figures, process_figures
from src.common.utils import NumpyEncoder, banner, ensure_dirs, get_logger, save_json


def parse_args():
    ap = argparse.ArgumentParser(description="时空图神经网络与 KAN-SHAP 归因实验")
    ap.add_argument("--profile", default="full", choices=["full", "fast", "smoke"])
    ap.add_argument("--skip-extra", action="store_true",
                    help="跳过敏感性、鲁棒性与泛化实验")
    ap.add_argument("--no-figures", action="store_true", help="只产出表格与数据")
    ap.add_argument("--threads", type=int, default=0, help="CPU 线程数")
    return ap.parse_args()


def main():
    args = parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    cfg = build_config(args.profile, root=root)
    if args.threads:
        cfg.train.threads = args.threads
    torch.set_num_threads(max(1, cfg.train.threads))
    ensure_dirs(cfg.all_dirs())

    log_path = os.path.join(cfg.logs, f"run_{time.strftime('%Y%m%d_%H%M%S')}.log")
    logger = get_logger(log_path)
    banner(logger, "河口三角洲盐沼湿地面积变化与蓝碳潜力归因：实验流程启动")
    logger.warning("数据与代码声明：观测数据为仿真生成，真实数据仅用于底图；"
                   "代码由 AI 辅助生成。使用边界见 DISCLAIMER.md")
    logger.info("配置档位 %s，输出目录 %s", cfg.exp.profile, cfg.out_dir)
    logger.info("随机源 %d，集成种子 %s", cfg.sim.seed, list(cfg.train.seeds[:cfg.exp.n_seeds]))
    cfg.dump(os.path.join(cfg.logs, "config_resolved.json"))

    t0 = time.time()
    result, scene, prep, graph = experiments.run_pipeline(cfg, logger)

    result.tables["Table1_data_sources"] = experiments.data_inventory(cfg, scene, result)
    result.tables["Table2_configuration"] = experiments.config_table(cfg)

    experiments.run_comparison(cfg, scene, prep, graph, result, logger)
    experiments.run_ablation(cfg, scene, prep, graph, result, logger)
    if not args.skip_extra:
        experiments.run_sensitivity(cfg, scene, prep, graph, result, logger)
        experiments.run_robustness(cfg, scene, prep, graph, result, logger)
        experiments.run_generalization(cfg, scene, prep, graph, result, logger)

    result.tables["Table4_driver_contribution"] = experiments.contribution_table(result)
    for k, v in result.scalars.items():
        logger.info("指标 %s = %.4f", k, v)

    # ---- 表格落盘 ----
    for name, df in result.tables.items():
        df.to_csv(os.path.join(cfg.tables, f"{name}.csv"),
                  index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(os.path.join(cfg.tables, "AllTables.xlsx")) as xw:
        for name, df in result.tables.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)

    # ---- 图件 ----
    if not args.no_figures:
        with torch.no_grad():
            bm = result.meta.get("basemap")
            figures.render_all(scene, result, cfg.figures, bm)
            process_figures.render_all(scene, graph, result, cfg.process, bm)

    # ---- 标量指标与图数据 ----
    meta = {k: v for k, v in result.meta.items()
            if isinstance(v, (int, float, str, list, dict, tuple, np.floating, np.integer))}
    payload = {"disclaimer": "观测数据为仿真生成，真实数据仅用于底图；"
                             "代码由 AI 辅助生成。见 DISCLAIMER.md",
               "scalars": result.scalars, "meta": meta,
               "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
               "elapsed_seconds": round(time.time() - t0, 1)}
    save_json(os.path.join(cfg.logs, "metrics.json"), payload)
    np.savez_compressed(os.path.join(cfg.logs, "artifacts.npz"),
                        **{k: v for k, v in result.maps.items()
                           if isinstance(v, np.ndarray)})

    banner(logger, "实验完成")
    logger.info("面积序列 %.2f → %.2f km²，趋势 %.3f km²/a",
                result.scalars["area_first"], result.scalars["area_last"],
                result.scalars["area_rate"])
    logger.info("面积 RMSE %.2f km²，R² %.3f，总体精度 %.1f%%",
                result.scalars["rmse_area"], result.scalars["r2_area"],
                result.scalars["oa"] * 100)
    logger.info("点位验证 R² %.3f，RMSE %.3f t/ha",
                result.scalars["r2_point"], result.scalars["rmse_point"])
    logger.info("归因主导因子 %s，最大时空变异系数 %.3f",
                experiments._EN[experiments.DRIVERS[int(np.argmax(result.meta['attrib_shares']))]],
                float(np.max(result.meta["attrib_cv"])))
    logger.info("区间平均相对宽度 %.1f%%，名义 95%% 覆盖率 %.1f%%",
                float(np.mean(result.maps["rel_width"])) * 100,
                float(result.maps["coverage"][-1]) * 100)
    logger.info("表格 %d 个，日志 %s", len(result.tables), log_path)
    return result


if __name__ == "__main__":
    main()
