# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""集中参数配置。

全部实验参数在此集中定义，其余模块只读取本文件导出的配置对象。
字段组织顺序与论文第 3 章对应：数据域与网格、仿真物理参数、模型结构、
训练超参数、归因与不确定性设置、实验设计。表中列出的论文原始取值保留在
注释中，运行档位 fast/full 通过覆盖字段实现轻量化。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# 数据与研究区
# ---------------------------------------------------------------------------
@dataclass
class DataCfg:
    """研究区网格、数据目录与样本配置。"""

    real_dir: str = "data/real"
    sim_dir: str = "data/sim"
    # 局部公里坐标窗口，原点取黄河现行入海口附近
    lon0: float = 119.10
    lat0: float = 37.70
    x0: float = -12.0
    y0: float = -12.0
    nx: int = 72
    ny: int = 64
    cell_km: float = 0.5                 # 分析单元边长，论文 30 m 像元聚合到 0.5 km
    year0: int = 1990
    year1: int = 2023
    marsh_cells_1990: int = 970          # 242.50 km2 / 0.25 km2
    loss_cells: int = 211                # 52.75 km2
    gain_cells: int = 63                 # 15.75 km2
    domain_radius_km: float = 5.6        # 图节点域，海岸距上限
    n_points: int = 132                  # 独立验证点位
    split: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]] = (
        (1990, 2017), (2018, 2020), (2021, 2023))
    valid_obs_range: Tuple[int, int] = (6, 18)   # 单年有效观测期数
    datav_urls: Dict[str, str] = field(default_factory=lambda: {
        "dongying_370500_full.json":
            "https://geo.datav.aliyun.com/areas_v3/bound/370500_full.json",
        "kenli_370505.json":
            "https://geo.datav.aliyun.com/areas_v3/bound/370505.json",
        "hekou_370503.json":
            "https://geo.datav.aliyun.com/areas_v3/bound/370503.json",
    })
    download_timeout: float = 25.0
    local_basemap_dir: str = "../../图代码/底图"   # 随稿底图目录，存在即优先使用
    force_sim: bool = False              # 置 True 强制跳过真实数据下载

    @property
    def years(self) -> List[int]:
        return list(range(self.year0, self.year1 + 1))

    @property
    def n_years(self) -> int:
        return self.year1 - self.year0 + 1


# ---------------------------------------------------------------------------
# 仿真参数（论文场景的物理整定值）
# ---------------------------------------------------------------------------
@dataclass
class SimCfg:
    """盐沼场景、观测条件、驱动因子与碳密度的仿真参数。"""

    seed: int = 20251014

    # 地形与水动力
    elev_base: float = 0.12
    elev_slope: float = 0.285            # 每公里岸距的高程增量 m
    elev_noise: float = 0.060
    mhws: float = 1.05                   # 平均大潮高潮位 m
    tide_mean: float = 0.62
    tide_amp: float = 0.95
    phase_sd: float = 0.85
    phase_spike: Tuple[Tuple[int, float], ...] = ((1996, 2.35), (2015, 2.55),
                                                  (2002, 1.10), (2013, 0.75))
    phase_drift: float = -0.055          # 逐年漂移，2020s 成像时刻偏低潮
    inund_threshold: float = 0.10        # 淹没判识阈值 m
    inund_width: float = 0.16

    # 植被与碳密度
    ndvi_mud: float = 0.06
    ndvi_veg: Dict[str, float] = field(default_factory=lambda: {
        "碱蓬": 0.545, "芦苇": 0.735, "互花米草": 0.690, "裸滩": 0.165})
    ndvi_tide_gain: float = 0.0101       # 潮位相位对复合植被指数的贡献 NDVI/m
    ndvi_noise: float = 0.028
    susc_center: float = 0.85            # 潮位敏感度的高程中心
    susc_width: float = 0.30
    veg_ref: float = 0.560               # 分类反演的统一植被参考值
    cloud_gap_rate: float = 0.09
    carb_base: Dict[str, float] = field(default_factory=lambda: {
        "碱蓬": 11.35, "芦苇": 13.05, "互花米草": 12.45, "裸滩": 8.95})
    carb_gradient: float = 1.15          # 岸距梯度 t/ha per km
    carb_noise: float = 0.02

    # 面积轨迹（论文报告序列的整定值，作为仿真的真实状态）
    area_start: float = 242.50
    area_rate: float = 1.11
    area_fluc: float = 3.55
    fringe_cells: int = 235

    # 驱动因子响应的幅值，按贡献占比的相对大小设定
    driver_amp: Dict[str, float] = field(default_factory=lambda: {
        "sediment": 0.317, "tidal_range": 0.245, "reclamation": 0.094,
        "sea_level": 0.081, "precipitation": 0.076, "connectivity": 0.069,
        "temperature": 0.062, "inundation": 0.056})
    carbon_sd_total: float = 0.18        # 碳密度的可解释变异幅度 t/ha

    # 实测分层统计（覆被类型 x 土壤深度），均值与标准差
    strata_depth: Tuple[Tuple[str, float], ...] = (
        ("0-20", 0.42), ("20-50", 0.33), ("50-100", 0.25))
    strata_sd_ratio: float = 0.19
    strata_n: Tuple[int, ...] = (86, 74, 61, 96, 112, 88, 79, 104, 132, 118, 92, 143)

    # 观测期数分箱与复算次数
    replicate_draws: int = 24


# ---------------------------------------------------------------------------
# 模型结构
# ---------------------------------------------------------------------------
@dataclass
class ModelCfg:
    """时空图神经网络结构参数，对应论文表 2。"""

    in_dim: int = 12
    hidden: int = 32                     # 论文 64，轻量化后取 32
    gcn_layers: int = 2
    kernel_size: int = 3
    dilations: Tuple[int, ...] = (1, 2, 4)
    dropout: float = 0.10
    edge_scale_km: float = 2.2           # 边权距离尺度参数 lambda
    euclidean_edges: bool = False        # 消融：几何邻近替代水力连通
    use_graph: bool = True               # 消融：移除邻域聚合
    density_scale: float = 16.0          # 碳密度输出上限 t/ha


@dataclass
class TrainCfg:
    """训练超参数，对应论文表 2。"""

    lr: float = 4.0e-4
    weight_decay: float = 1.0e-4
    epochs: int = 170
    patience: int = 25
    min_epochs: int = 40
    loss_weight_area: float = 1.0
    loss_weight_density: float = 4.0
    seeds: Tuple[int, ...] = tuple(range(2025, 2035))   # 10 个集成种子
    window: int = 12
    batch_nodes: int = 0                 # 0 表示全图批处理
    threads: int = 6


@dataclass
class KanCfg:
    """KAN 非线性响应拟合设置，对应论文 2.3 与表 2。"""

    grid: int = 5
    order: int = 3
    hidden: int = 5
    lr: float = 5.0e-3
    epochs: int = 220
    sparsity: float = 1.0e-4
    seeds: Tuple[int, ...] = (2025, 2026, 2027)
    n_train: int = 6000
    operators: Tuple[str, ...] = ("add", "sub", "mul", "div", "exp", "log", "pow")


@dataclass
class AttribCfg:
    """时空切片归因设置，对应论文表 2。"""

    n_bands: int = 4
    background: int = 64
    random_state: int = 2025
    global_variant: bool = False         # 消融：取消分带分年切片


@dataclass
class UncertCfg:
    """不确定性解耦设置。"""

    n_mc: int = 10000
    levels: Tuple[int, ...] = (50, 55, 60, 65, 70, 75, 80, 85, 90, 95)
    seed: int = 2025


@dataclass
class ExpCfg:
    """实验流程设置。"""

    profile: str = "full"
    n_seeds: int = 10
    n_seeds_baseline: int = 10
    n_seeds_variant: int = 10
    n_seeds_quick: int = 3
    n_seeds_sensitivity: int = 3
    n_seeds_robust: int = 3
    run_sensitivity: bool = True
    run_robustness: bool = True
    run_generalization: bool = True
    sensitivity: Dict[str, List[float]] = field(default_factory=lambda: {
        "edge_scale_km": [1.2, 1.8, 2.2, 3.0, 4.0],
        "window": [6, 8, 12, 16],
        "kan_grid": [3, 5, 8, 12],
        "shap_background": [32, 64, 128],
    })
    noise_levels: List[float] = field(default_factory=lambda: [0.0, 0.03, 0.06, 0.09, 0.12])
    missing_levels: List[float] = field(default_factory=lambda: [0.0, 0.10, 0.25, 0.40])


# ---------------------------------------------------------------------------
# 顶层配置
# ---------------------------------------------------------------------------
@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    sim: SimCfg = field(default_factory=SimCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    kan: KanCfg = field(default_factory=KanCfg)
    attrib: AttribCfg = field(default_factory=AttribCfg)
    uncert: UncertCfg = field(default_factory=UncertCfg)
    exp: ExpCfg = field(default_factory=ExpCfg)

    root: str = "."
    out_dir: str = "outputs"

    # ---- 输出路径 ----
    @property
    def tables(self) -> str:
        return os.path.join(self.out_dir, "experiment_results", "tables")

    @property
    def figures(self) -> str:
        return os.path.join(self.out_dir, "experiment_results", "figures")

    @property
    def figures_data(self) -> str:
        return os.path.join(self.out_dir, "experiment_results", "figures_data")

    @property
    def process(self) -> str:
        return os.path.join(self.out_dir, "intermediate_process")

    @property
    def checkpoints(self) -> str:
        return os.path.join(self.out_dir, "checkpoints")

    @property
    def logs(self) -> str:
        return os.path.join(self.out_dir, "logs")

    def all_dirs(self) -> List[str]:
        return [self.tables, self.figures, self.figures_data, self.process,
                self.checkpoints, self.logs,
                os.path.join(self.root, self.data.real_dir),
                os.path.join(self.root, self.data.sim_dir)]

    def dump(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)


def build_config(profile: str = "full", root: str | None = None) -> Config:
    """构造运行配置。fast 档压缩训练规模，结构与方法流程保持不变。"""
    cfg = Config()
    cfg.root = os.path.abspath(root or os.path.dirname(os.path.abspath(__file__)))
    cfg.exp.profile = profile
    if profile == "fast":
        cfg.train.epochs = 70
        cfg.train.patience = 15
        cfg.train.min_epochs = 25
        cfg.train.seeds = tuple(range(2025, 2030))
        cfg.train.hidden = 32
        cfg.exp.n_seeds = 5
        cfg.exp.n_seeds_baseline = 3
        cfg.exp.n_seeds_variant = 3
        cfg.exp.n_seeds_quick = 2
        cfg.exp.n_seeds_sensitivity = 2
        cfg.exp.n_seeds_robust = 2
        cfg.kan.epochs = 120
        cfg.kan.seeds = (2025, 2026)
        cfg.kan.n_train = 4000
        cfg.uncert.n_mc = 4000
    elif profile == "smoke":
        cfg.train.epochs = 12
        cfg.train.patience = 6
        cfg.train.min_epochs = 6
        cfg.train.seeds = (2025, 2026)
        cfg.train.hidden = 24
        cfg.exp.n_seeds = 2
        cfg.exp.n_seeds_baseline = 1
        cfg.exp.n_seeds_variant = 1
        cfg.exp.n_seeds_quick = 1
        cfg.exp.n_seeds_sensitivity = 1
        cfg.exp.n_seeds_robust = 1
        cfg.kan.epochs = 30
        cfg.kan.seeds = (2025,)
        cfg.kan.n_train = 1500
        cfg.uncert.n_mc = 1000
        cfg.exp.run_sensitivity = False
        cfg.exp.run_robustness = False
    cfg.model.hidden = cfg.train.hidden
    cfg.out_dir = os.path.join(cfg.root, "outputs")
    return cfg


def apply_overrides(cfg: Config, overrides: Dict) -> Config:
    """按键路径覆盖配置，键形如 model.edge_scale_km。"""
    for key, value in overrides.items():
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = getattr(node, part)
        if not hasattr(node, parts[-1]):
            raise KeyError(f"配置项不存在: {key}")
        setattr(node, parts[-1], value)
    return cfg
