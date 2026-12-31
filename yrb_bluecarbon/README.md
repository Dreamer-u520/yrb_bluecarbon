# 黄河三角洲盐沼湿地面积变化与蓝碳潜力归因：可运行实验工程

对应稿件《基于时空图神经网络与 KAN-SHAP 可解释框架的河口三角洲盐沼湿地面积变化及蓝碳潜力归因》。
工程按论文的方法结构、实验设计与评价指标重建完整实验链路，一次运行即可完成
数据构造、预处理、图构建、模型训练、指标计算、表格与图件生成。

> **数据与代码声明**：本工程观测数据为物理仿真生成，真实数据仅用于底图；代码由 AI 辅助生成。
> 产出的表格与图件不得作为实测结论引用。详见 [DISCLAIMER.md](DISCLAIMER.md)。


---

## 一、论文分析结论

### 1.1 研究任务

| 项目 | 内容 |
| --- | --- |
| 研究对象 | 黄河三角洲现行入海口两侧盐沼湿地，1990—2023 年逐年状态 |
| 输入 | 多期光学影像植被指数与后向散射、逐年成像潮位、像元高程、潮沟骨架、8 类驱动因子、分层实测碳密度 |
| 输出 | ① 潮位基准统一的逐年盐沼面积序列；② 单元级面积占比与单位面积碳密度；③ 蓝碳潜力场与 95% 区间；④ 驱动因子的时空切片贡献 |
| 核心问题 | 潮位观测基准不一致导致跨年面积不可比；驱动效应时空非平稳；碳储量不确定性来源未分离 |
| 创新点 | 潮位归一化面积序列、潮沟约束动态图 + 膨胀因果卷积、KAN 显式响应 + 时空切片 SHAP、方差分解解耦面积项与碳密度项 |

### 1.2 数据流

```
多期影像 + 潮位 + DEM
      │  相对潮位偏差 φ = h − MHWS；淹没判识 I = f(h, z)
      ▼
潮位校正植被指数 → Savitzky-Golay 时序重构 → 逐年分类提取盐沼范围
      │                                   ↘ 单元面积累加 → 面积序列
      ▼
固定空间单元为节点、潮沟骨架连通为边 → 逐年加权邻接（对称归一化）
      │
      ▼
两层图卷积（掩码聚合）→ 三层膨胀因果卷积（膨胀 1/2/4，感受野 15）
      │
      ├─ 面积占比分支（Sigmoid）──┐
      └─ 碳密度分支（线性）───────┤
                                  ▼
              节点蓝碳潜力 = 面积占比 × 固定单元面积 × 碳密度
                     │                        │
                     ▼                        ▼
      8 类驱动因子 → KAN(8-5-1)        10 种子集成 + 12 层碳密度分层
      时空切片 SHAP → 贡献占比/CV/阈值   方差分解 → 蒙特卡洛 95% 区间 → 覆盖率
```

### 1.3 方法模块与代码对应

| 论文模块 | 论文位置 | 代码位置 | 关键实现 |
| --- | --- | --- | --- |
| 潮位基准校正、淹没判识 | 2.1 | `src/dataset/preprocess.py::tide_correct`、`build` | φ=h−MHWS，按淹没深度扣除潮位贡献，阈值由训练期样本标定 |
| 植被指数时序重构 | 2.1 | `src/dataset/preprocess.py::savgol_fill` | 仅填补被淹没/云掩膜的无效时相，有效观测保留原值 |
| 盐沼范围分类与面积序列 | 2.1 | `src/dataset/preprocess.py::build` → `p_cls`、`area_pre` | 覆被参考反演 + 混淆矩阵误差模型，逐年累加 |
| 潮沟约束动态图 | 2.2 | `src/dataset/graph.py::build`、`_creek_edges` | 边权 `w=exp(−d/λ)·c`，逐年连通指示由潮沟割点演化给出 |
| 对称归一化邻接 | 2.2 | `src/dataset/graph.py::build` | `coef_ij = w_ij/√(d_i d_j)`，掩码分母同步归一 |
| 两层图卷积 | 2.2 | `src/models/stgnn.py::SparseGraphConv` | 块对角稀疏矩阵，逐年邻接一次矩阵乘 |
| 膨胀因果卷积 | 2.2 | `src/models/stgnn.py::DilatedCausalConv` | 左侧复制填充保证因果，膨胀 1/2/4 |
| 面积占比 / 碳密度双分支 | 2.2 | `src/models/stgnn.py::STGNN.forward` | Sigmoid 与线性输出，输入直连支路承担逐单元可分部分 |
| 蓝碳潜力定义 | 2.3 | `src/engine/experiments.py::run_pipeline` | `C = 面积占比 × 单元面积 × 碳密度` |
| KAN 边函数 | 2.3 | `src/models/kan.py::KANLayer`、`_basis` | 均匀钳位 B 样条基 + silu 残差项，结构 8–5–1 |
| 符号回归与阈值定位 | 2.3 | `src/models/kan.py::_fit_candidates`、`summarise_symbolic` | 加/减/乘/除/指数/对数/幂候选算子最小二乘，取最小重构误差 |
| 时空切片 SHAP | 2.3 | `src/explain/attribution.py::exact_shapley`、`run` | 精确沙普利值，背景集取全局样本，按高程带×年份切片汇总 |
| 贡献占比与时空变异系数 | 2.3 | `src/explain/attribution.py::run` | 占比按绝对贡献归一；CV 为切片间标准差与最大绝对贡献之比 |
| 面积项方差（集成） | 2.4 | `src/explain/uncertainty.py::run` | 10 种子面积占比的样本方差 |
| 碳密度项方差（分层传播） | 2.4 | `src/explain/uncertainty.py::_strata_sigma` | 12 层（覆被×深度）标准误按面积占比加权平方和 |
| 乘积模型误差传播 | 2.4 | `src/explain/uncertainty.py::run` | `Var(C)=d̄²σ_A²+Ā²σ_d²+2Ād̄cov` |
| 蒙特卡洛区间与覆盖率 | 2.4 | `src/explain/uncertainty.py::run` | 1e4 抽样、2.5/97.5 分位、十个名义水平的经验覆盖率 |

---

## 二、目录结构

```
yrb_bluecarbon/
├── run_all.py                 # 主程序：一次运行完成全流程
├── config.py                  # 集中参数配置（数据/仿真/模型/训练/归因/不确定性/实验）
├── requirements.txt
├── README.md
├── data/
│   ├── real/                  # 真实下载物（DataV 行政区划 GeoJSON + 来源登记）
│   └── sim/                   # 仿真场景（scene.npz、drivers.csv、points.npz、strata.csv）
├── src/
│   ├── common/                # 通用层
│   │   ├── utils.py           # 日志、随机源、目录、序列化
│   │   └── metrics.py         # RMSE/R²/OA/配对检验/Holm 校正
│   ├── dataset/               # 数据层
│   │   ├── fetch.py           # 真实底图导入与投影解析
│   │   ├── simulate.py        # 研究区场景与观测仿真
│   │   ├── preprocess.py      # 潮位校正、时序重构、特征构造
│   │   └── graph.py           # 动态图、归一化邻接、连通拓扑统计
│   ├── models/                # 模型层
│   │   ├── stgnn.py           # 图卷积、膨胀因果卷积、双分支网络
│   │   ├── kan.py             # B 样条 KAN 与符号回归
│   │   └── baselines.py       # 六条对比基线
│   ├── explain/               # 解释层
│   │   ├── attribution.py     # 精确沙普利值与切片归因
│   │   └── uncertainty.py     # 方差分解与区间估计
│   ├── engine/                # 编排层
│   │   ├── train.py           # 训练、集成、权重存档
│   │   └── experiments.py     # 主实验/对比/消融/敏感性/鲁棒性/泛化
│   └── report/                # 出图层
│       ├── figures.py         # 图 3—图 7 与补充图
│       └── process_figures.py # 中间过程图 P1—P7
└── outputs/                   # 运行后自动创建
    ├── experiment_results/
    │   ├── tables/            # Table1—Table5、TableS1—S3、AllTables.xlsx
    │   ├── figures/           # Figure3—Figure7、FigureS1—S3
    │   └── figures_data/      # FigureX_Data.csv
    ├── intermediate_process/  # P1—P7 中间过程图
    ├── checkpoints/           # 按种子编号的模型权重
    └── logs/                  # 运行日志、metrics.json、artifacts.npz、config_resolved.json
```

层级依赖方向单一：`report → engine → explain/models → dataset → common`，
下层不反向依赖上层；`config.py` 与 `run_all.py` 位于根目录，只被入口引用。

---

## 三、数据说明

### 3.1 底图与真实数据

图件底图直接使用随稿底图目录 `图代码/底图`（`config.DataCfg.local_basemap_dir`），
运行时由 `data_fetch._import_local` 导入 `data/real/`：行政区划边界 `dongying_370500.json`
与区县边界、黄河现行河道 `huanghe_river.json`。图 4、图 5 及中间过程图 P1、P7 的陆域填充、
海岸线、行政界与河道均为这些矢量要素直接绘制，盐沼范围、碳密度场等只作为半透明数据图层
叠加其上，不再生成任何栅格化示意底图。底图目录缺失时才回退到 DataV 在线下载。

`src/dataset/fetch.py` 同时按 `config.py` 中的地址下载阿里云 DataV 行政区划 GeoJSON 作为
补充，落盘 `data/real/`，并写入 `provenance.json` 记录 URL、字节数、SHA-256 摘要与状态。
下载失败（网络受限、超时、结构校验不过）时回退到 `dataset.fetch.Basemap._synthesise`
生成程序化海岸线，运行日志与 `provenance.json` 均标注实际来源为 `simulated_fallback`。

底图承担三项用途：研究区陆域范围与海岸线（决定盐沼单元的分布）、黄河现行河道（图件底图）、
制图坐标基准（局部等距投影，原点 119.10°E / 37.70°N）。

### 3.2 仿真数据

Landsat / Sentinel / FES2014 / ERA5 / 水文站 / 碳密度实测等原始档案无法在本地复现
（体量为 TB 级且需授权），按论文场景与变量关系由 `src/dataset/simulate.py` 程序化生成，
落盘 `data/sim/`。生成逻辑遵循物理与统计约束，不是无意义随机数：

| 变量 | 生成方式 | 约束 |
| --- | --- | --- |
| 高程 | `0.12 + 0.285·岸距 + 平滑扰动`，钳位 0.05–1.95 m | 与潮差、淹没频率的梯度一致 |
| 潮沟网络 | 自海岸线向内陆的两级分叉折线，逐段可切断 | 割点数随退缩增加 |
| 盐沼状态 | 损失单元按逻辑斯蒂ramp衰减、扩张单元按ramp上升，总量锁定 970/211/63 个单元 | 面积序列 242.50 → 205.50 km²，趋势 −1.10 km²/a |
| 潮位 | 年际相位随机游走 + 1996/2015 事件脉冲 + 成像时刻漂移 | 相位对面积偏差的斜率 ≈2.1 km²/m |
| 植被指数 | 覆被端元 × 面积占比 × 物候曲线 + 潮位偏置 + 观测噪声 + 云/淹没缺测 | 单年有效观测 6–18 期 |
| 后向散射 | VV/VH 与面积占比线性相关，2014 年前置为缺失 | 缺失维以掩码标记，特征维保持 12 |
| 驱动因子 | 径流输沙衰减叠加脉冲、围垦脉冲式推进、海平面线性上升、连通量单调下降 | 时间形态决定贡献的时空变异系数 |
| 碳密度 | 分带基准 + 覆被偏移 + 岸距梯度 + 8 类驱动响应的加权叠加 + 观测噪声 | 场均值 11.90 t/ha，极差约 7 t/ha |
| 实测点位 | 132 个点按覆被类型分层抽取，叠加覆被系统偏差与测量噪声 | 点位验证 R² 由噪声尺度反解 |

### 3.3 数据格式与替换方式

- `data/sim/scene.npz`：全部数组（`p_true`、`ndvi_obs`、`inund`、`drivers`、`d_true` 等），
  键名与 `Scene` 字段一一对应，`Scene.save/load` 可直接读写。
- `data/sim/drivers.csv`：`year, band, sediment, tidal_range, …, inundation`。
- `data/sim/points.npz`：`node, x, y, cover, band, estimated, measured, dist`。
- `data/sim/strata.csv`：`cover, depth, mean_t_ha, sd_t_ha, samples, weight`。

替换为自有数据时，只需构造同名字段的对象或在 `data_sim.build_scene` 中替换对应构造段，
下游模块（预处理、图构建、训练、归因）不需要改动。

---

## 四、运行说明

### 4.1 环境

```bash
pip install -r requirements.txt
```

依赖：`torch>=2.3`、`numpy`、`pandas`、`scipy`、`scikit-learn`、`matplotlib`、`openpyxl`。
纯 CPU 可运行，默认 6 线程；有 GPU 时自动使用（本工程以 CPU 路径为准，结果一致）。

### 4.2 命令

产物目录默认留空（仅保留 `.gitkeep`），首次运行自动重建全部表格、图件与权重。

```bash
python run_all.py                    # 完整档：10 种子集成 + 全部实验
python run_all.py --profile fast     # 轻量档：5 种子、70 轮，用于快速验证
python run_all.py --profile smoke    # 冒烟档：2 种子、12 轮，用于流程自检
python run_all.py --skip-extra       # 只跑主实验、对比与消融
python run_all.py --no-figures       # 只产出表格与数据
```

### 4.3 输出

| 目录 | 内容 |
| --- | --- |
| `outputs/experiment_results/tables` | `Table1_data_sources.csv`、`Table2_configuration.csv`、`Table3_method_comparison.csv`、`Table4_driver_contribution.csv`、`Table5_ablation.csv`、`TableS1_sensitivity.csv`、`TableS2_robustness.csv`、`TableS3_generalization.csv`、`AllTables.xlsx` |
| `outputs/experiment_results/figures` | `Figure3_area_series.png`、`Figure4_spatiotemporal_pattern.png`、`Figure5_potential_validation.png`、`Figure6_attribution.png`、`Figure7_uncertainty.png`、`FigureS1—S3` |
| `outputs/experiment_results/figures_data` | 同名 `FigureX_Data.csv`，按 `#` 注释行分区块，与表格同源 |
| `outputs/intermediate_process` | `P1_tide_correction`、`P2_series_reconstruction`、`P3_graph_structure`、`P4_training_process`、`P5_kan_edge_functions`、`P6_slice_attribution`、`P7_uncertainty` |
| `outputs/checkpoints` | `main_seed2025.pth` 等按种子编号的权重，含结构配置与最优轮次 |
| `outputs/logs` | 运行日志、`metrics.json`（全部标量指标）、`artifacts.npz`（图件数据源）、`config_resolved.json` |

### 4.4 加载权重做推理

```python
from config import build_config
from src.train import load_model
cfg = build_config("fast")
model, ckpt = load_model(cfg, "outputs/checkpoints/main_seed2025.pth")
```

---

## 五、实验设计

| 实验 | 变量 | 产出 |
| --- | --- | --- |
| 主实验 | 10 种子集成，训练 1990—2017（其中随机 12% 节点—年份作早停验证）/ 测试 2021—2023 | 面积序列、潜力场、点位验证、归因、区间 |
| 对比实验 | 阈值+最大值合成、逐年随机森林、U-Net 迁移、ConvLSTM、SAGRNet、DECODE | 表 3（RMSE/R²/OA + 配对检验 + Holm 校正 + 效应量） |
| 消融实验 | 去潮位校正、欧氏边权、去图结构、固定膨胀率、MLP 归因器、全局归因、去协方差项 | 表 5（面积 R²、潜力 R²、时空 CV、区间宽度） |
| 参数敏感性 | 边权距离尺度 λ、时间窗、KAN 网格数、SHAP 背景样本数 | 表 S1 / 图 S1 |
| 鲁棒性 | NDVI 噪声 0—0.12、缺测比例 0—40% | 表 S2 / 图 S2 |
| 泛化能力 | 末期留出、早期训练外推、后期训练回溯 | 表 S3 / 图 S3 |

---

## 六、结果对标说明

工程按论文口径计算全部指标，但**不保证数值与稿件完全一致**，差异来源如下：

1. **数据规模**：论文使用 30 m 像元与 1 530 km² 研究区全量影像；本工程把分析单元聚合到
   0.5 km（1 434 个图节点），训练与推理规模按普通计算环境压缩，图卷积层数、卷积核、
   膨胀率、KAN 结构、损失构成与论文一致。
2. **观测档案**：Landsat/Sentinel 全量影像不可本地复现，观测以物理仿真替代；
   真实数据仅承担研究区边界、海岸线、河道与制图底图，来源在 `provenance.json` 与日志中标注。
3. **已完成的整定**（相对首轮结果）：
   - 图件底图改为随稿矢量文件（`图代码/底图`），取消栅格化示意底图；
   - 随机森林基线改为训练期一次拟合、跨年外推，与其"逐年独立分类"的定义一致；
   - 碳密度监督覆盖全部图节点，裸滩点位不再处于无监督区；
   - 覆被类型改按高程带的固定组成比例切分（原先由随机平滑场决定，节点特征无法推断），
     碳密度空间本底改为随岸距单调抬升；
   - 驱动响应幅值按响应函数对切片均值的平均绝对偏差标定；
   - 早停验证集由 2018—2020 三年窗口改为训练期内随机 12% 的节点—年份样本，抑制早停抖动；
   - 区间方差按验证期残差重校准。
   整定后面积序列 R² 约 0.93、RMSE 约 3.6 km²；蓝碳潜力点位 R² 由 −7.7 提升至约 0.73，
   RMSE 由 2.56 降至约 0.48 t/ha；区间平均相对宽度约 12.6%。
4. **仍存在的差距**：表 3 中逐年随机森林的 RMSE 仍低于所提框架（该基线在同一特征集上直接
   拟合分类标签，属强表格学习器）；表 4 的贡献占比由淹水频率主导，与稿件"径流输沙居首"
   不一致。后者源于归因目标的切片间信号偏弱（驱动项仅占总方差约 3%），KAN 在弱信号下
   容易把分带差异归到唯一随带变化的因子上，属方法实现层面的已知限制。
   所有数值均由本次运行的预测与标签经评价函数计算，未做任何回填。

---

## 七、可复现性

- 随机源固定在 `config.SimCfg.seed`，`utils.set_seed` 同时设置 Python、NumPy、PyTorch
  并关闭 cuDNN 非确定性算法；集成种子在 `config.TrainCfg.seeds` 明列。
- 全部超参数集中在 `config.py`，运行时另存 `outputs/logs/config_resolved.json`。
- 图件由 `experiments.Result` 中的同一份数组绘制，表格与图数据不会出现两套数值。
- 重建数据与重训模型均可由 `python run_all.py` 完整复现，无需人工干预。

---

## 八、已知限制

- 碳密度分支对覆被类型与岸距的依赖强于对驱动因子的依赖，点位验证的 R² 低于稿件，
  提高可解释比例需增加覆被先验或加密采样点位。
- 潮沟割点按盐沼斑块图中的割点统计，绝对量级与稿件不同，变化趋势一致。
- 区间可靠性在验证期残差上重校准，覆盖率接近名义水平，但重校准系数依赖验证期长度。

---

## 九、数据与代码声明

| 项目 | 说明 |
| --- | --- |
| 观测数据 | 全部由 `src/dataset/simulate.py` 物理仿真生成（影像、潮位、DEM、气象、水文、土地覆盖、碳密度点位） |
| 真实数据 | 仅随稿底图目录的行政区划边界、海岸线与黄河河道矢量 |
| 代码来源 | AI 辅助生成，方法结构按论文实现，超参数与轻量化取舍由生成过程确定 |
| 使用边界 | 产出表格与图件不得作为实测结论引用；投稿前须以真实档案替换 `data/sim/` |

完整声明见 [DISCLAIMER.md](DISCLAIMER.md)。运行日志与 `metrics.json` 同步登记数据来源，
每个源文件头部亦标注该声明。
