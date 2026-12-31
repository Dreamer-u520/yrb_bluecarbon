# 数据与代码声明

## 一、数据性质

本工程用于方法复现与实验流程验证，**不含任何实测观测档案**。

| 数据项 | 实际来源 | 说明 |
| --- | --- | --- |
| 行政区划边界、海岸线、黄河现行河道 | 真实矢量 | 随稿底图目录 `图代码/底图`，公开可商用 |
| Landsat Collection 2 / Sentinel-1 / Sentinel-2 影像 | 仿真生成 | 未获取原始档案，按论文情景物理仿真 |
| FES2014 潮位、Copernicus DEM、ERA5 气温降水 | 仿真生成 | 同上 |
| 利津水文站输沙、中国海平面公报 | 仿真生成 | 同上 |
| CLCD / GlobeLand30 土地覆盖 | 仿真生成 | 同上 |
| 132 个碳密度实测点位、12 层分层统计量 | 仿真生成 | 同上 |

仿真器为 `src/dataset/simulate.py`。面积轨迹（970/211/63 个单元、242.50 → 205.50 km²）、
潮位相位序列、覆被组成、驱动因子响应形态与碳密度分层均由该模块按论文情景生成；
生成结果仅保证变量关系自洽，**不构成对黄河三角洲真实状态的观测**。
数据来源在运行日志与 `outputs/logs/metrics.json` 中登记为 `real_download` 或
`simulated_fallback`，可逐次核查。

## 二、代码性质

本工程代码由 AI 辅助生成，用于复现论文的方法模块与实验流程。图卷积、膨胀因果卷积、
KAN 边函数、精确沙普利值、方差分解等结构按论文描述实现，但实现细节、超参数取值与
轻量化取舍由生成过程确定，未经原作者逐行核验。

## 三、使用边界

1. 工程产出的表格、图件与指标**不得作为实测结论引用**，也不得直接充当论文实验数据。
2. 若用于论文投稿，须以真实影像与实测数据替换 `data/sim/`，并在正文如实说明数据来源。
3. 仿真数据的数值与稿件报告值存在差距，差距项与成因见 `README.md` 第六节，不做回填。

## 四、English Summary

All observational inputs in this project are **physically simulated**; real geospatial data
is used only for the base map (administrative boundaries, coastline, and river course).
The source code was **AI-assisted generated** for method reproduction and pipeline
verification. Outputs must not be cited as field measurements, nor used as manuscript
experimental results, unless the simulated inputs are replaced with real archives.
