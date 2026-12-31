# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""结果图件：图 3—图 7 与补充图。

图内文本统一 Times New Roman，导出 600 dpi，色板为色盲友好集；
每张图同时导出对应的图数据 CSV，与表格共用同一结果对象。
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator

from ..dataset.simulate import DRIVER_CN, DRIVERS

OKABE = {"blue": "#0072B2", "orange": "#D55E00", "green": "#009E73",
         "pink": "#CC79A7", "sky": "#56B4E9", "yellow": "#E69F00",
         "grey": "#8C8C8C", "black": "#000000"}
EN = {"sediment": "Sediment load", "tidal_range": "Tidal range",
      "reclamation": "Reclamation area", "sea_level": "Sea level rise",
      "precipitation": "Precipitation", "connectivity": "Connectivity",
      "temperature": "Air temperature", "inundation": "Inundation frequency"}


def set_style():
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 22,
        "axes.unicode_minus": False,
        "axes.linewidth": 1.1,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "legend.frameon": False,
    })


def _frame(ax, grid: bool = True):
    for spine in ax.spines.values():
        spine.set_linewidth(1.1)
    if grid:
        ax.grid(True, which="major", ls="--", lw=0.6, alpha=0.45)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def _tag(ax, text: str, y: float = 1.03):
    ax.text(0.5, y, text, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=22)


def _save(fig, path: str, blocks: List[tuple]) -> None:
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    csv_path = path.replace(os.sep + "figures" + os.sep,
                            os.sep + "figures_data" + os.sep)
    csv_path = csv_path.replace(".png", "_Data.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        for title, df in blocks:
            f.write(f"# {title}\n")
            df.to_csv(f, index=False)
            f.write("\n")


def _coast(ax, scene, **kw):
    ny, nx = scene.land.shape
    ax.contour(np.arange(nx), np.arange(ny), scene.land.astype(float),
               levels=[0.5], colors=OKABE["black"], linewidths=1.0, **kw)



# ---------------------------------------------------------------------------
# 底图：行政区划边界、海岸线与黄河河道取自随稿底图目录的矢量文件，
# 不生成任何栅格化的示意底图；盐沼范围仅作为数据图层叠加其上。
# ---------------------------------------------------------------------------
def draw_basemap(ax, bm, extent, coast_lw: float = 1.4):
    from matplotlib.patches import Polygon

    for ring in bm.land_rings:
        ax.add_patch(Polygon(ring, closed=True, facecolor="#F5F3ED",
                             edgecolor="none", zorder=0))
    for group in bm.border_groups:
        ax.plot(group[:, 0], group[:, 1], color="#B8B8B8", lw=0.9,
                ls=(0, (4, 3)), zorder=1)
    for seg in bm.river:
        ax.plot(seg[:, 0], seg[:, 1], color=OKABE["blue"], lw=2.0, zorder=2,
                solid_capstyle="round")
    for group in bm.coast_groups:
        ax.plot(group[:, 0], group[:, 1], color=OKABE["black"], lw=coast_lw,
                zorder=3, solid_capstyle="round")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])


def overlay_field(ax, values, extent, cmap="YlGn", vmin=None, vmax=None,
                  alpha=0.82, sigma=0.9, colorbar_label=None, fig=None,
                  smooth=True):
    """把单元尺度场以平滑边界的半透明图层叠加到矢量底图上。"""
    from scipy.ndimage import gaussian_filter

    grid = np.asarray(values, dtype=float)
    finite = np.isfinite(grid)
    if not finite.all():
        from scipy import ndimage
        idx = ndimage.distance_transform_edt(~finite, return_distances=False,
                                             return_indices=True)
        filled = grid[tuple(idx)]
        mask = finite.astype(float)
    else:
        filled, mask = grid, np.ones_like(grid)
    if smooth:
        shown = gaussian_filter(filled, 0.6, mode="nearest")
        mask = gaussian_filter(mask, sigma, mode="nearest")
    else:
        shown = filled
    cmap_obj = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
    norm_vmin = np.nanmin(shown) if vmin is None else vmin
    norm_vmax = np.nanmax(shown) if vmax is None else vmax
    rgba = cmap_obj(matplotlib.colors.Normalize(norm_vmin, norm_vmax)(shown))
    rgba[..., 3] = np.clip(mask, 0, 1) * alpha
    ax.imshow(rgba, origin="lower", extent=extent, interpolation="bilinear",
              zorder=2)
    mappable = matplotlib.cm.ScalarMappable(
        norm=matplotlib.colors.Normalize(norm_vmin, norm_vmax), cmap=cmap_obj)
    if colorbar_label and fig is not None:
        cb = fig.colorbar(mappable, ax=ax, fraction=0.026, pad=0.015)
        cb.set_label(colorbar_label)
    return mappable


def draw_creeks(ax, scene, extent, color=None, lw: float = 1.1):
    xs = np.linspace(extent[0], extent[1], scene.land.shape[1])
    ys = np.linspace(extent[2], extent[3], scene.land.shape[0])
    ax.contour(xs, ys, scene.creek.astype(float), levels=[0.5],
               colors=color or OKABE["sky"], linewidths=lw, zorder=2)


def figure3(scene, result, out):
    """面积序列对照与相位响应。"""
    years = scene.years
    s = result.maps
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.34)

    ax = fig.add_subplot(gs[0])
    spread = 1.96 * np.std(scene.replicate_area, axis=0)
    ax.fill_between(years, scene.area_ref - spread, scene.area_ref + spread,
                    color=OKABE["sky"], alpha=0.30, lw=0, label="Observed spread")
    ax.plot(years, scene.area_ref, ls=(0, (6, 3)), lw=2.0, color=OKABE["black"],
            label="Reference observations")
    ax.plot(years, s["area_series"], ls="-", lw=2.4, color=OKABE["blue"],
            label="Tide-normalized series")
    ax.plot(years, s["area_pre"], ls="none", marker="o", ms=6, mfc="none",
            mec=OKABE["grey"], mew=1.4, label="Pre-correction series")
    for k, y in enumerate((1996, 2015)):
        ax.axvline(y, color=OKABE["orange"], lw=1.0, ls=":", alpha=0.85,
                   label="Event years" if k == 0 else None)
    ax.set_xlim(1989.5, 2023.5)
    ax.set_xticks(np.arange(1990, 2024, 5))
    ax.set_xlabel("Year")
    ax.set_ylabel("Salt marsh area / km²")
    ax.legend(fontsize=15, loc="lower left", ncol=3)
    _frame(ax)
    _tag(ax, "(a)")

    ax2 = fig.add_subplot(gs[1])
    dev = s["area_pre"] - scene.area_true
    ax2.axhline(0.0, color=OKABE["grey"], lw=0.8, ls="--")
    k, b = np.polyfit(scene.phase, dev, 1)
    xs = np.linspace(scene.phase.min() * 1.1, scene.phase.max() * 1.1, 50)
    ax2.plot(xs, k * xs + b, lw=2.0, color=OKABE["orange"], label="Linear fit")
    ax2.plot(scene.phase, dev, ls="none", marker="o", ms=8, mfc=OKABE["blue"],
             mec=OKABE["black"], mew=0.8, alpha=0.85, label="Annual samples")
    ax2.set_xlabel("Tidal phase difference / m")
    ax2.set_ylabel("Area deviation before correction / km²")
    ax2.legend(fontsize=17, loc="upper left")
    ax2.text(0.97, 0.04,
             f"Slope {k:.2f} km²/m\nResidual ratio "
             f"{result.scalars['resid_phase_ratio'] * 100:.1f}%",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=17)
    _frame(ax2)
    _tag(ax2, "(b)")

    # 冗余观测分箱箱线
    bins = [(6, 8), (9, 11), (12, 14), (15, 30)]
    labels = ["6-8", "9-11", "12-14", "≥15"]
    data, table_rows = [], []
    for (lo, hi), lab in zip(bins, labels):
        m = (scene.n_obs >= lo) & (scene.n_obs <= hi)
        if not m.any():
            continue
        vals = (scene.replicate_area[:, m] - scene.area_true[m][None, :]).ravel()
        vals = np.abs(vals)
        data.append(vals)
        table_rows.append({"ObservationBin": lab, "Max": vals.max(),
                           "Median": float(np.median(vals)),
                           "LowerQuartile": float(np.percentile(vals, 25)),
                           "UpperQuartile": float(np.percentile(vals, 75)),
                           "Mean": float(vals.mean()), "Count": int(vals.size)})
    axi = ax2.inset_axes([0.70, 0.62, 0.26, 0.32])
    bp = axi.boxplot(data, widths=0.6, patch_artist=True,
                     medianprops=dict(color=OKABE["black"], lw=1.5),
                     flierprops=dict(marker="o", ms=3, mfc="none",
                                     mec=OKABE["orange"], mew=0.8))
    for patch in bp["boxes"]:
        patch.set_facecolor(OKABE["green"])
        patch.set_alpha(0.65)
    axi.set_xticklabels(labels[:len(data)], fontsize=11)
    axi.set_ylabel("Spread / km²", fontsize=12, labelpad=1)
    axi.set_xlabel("Valid observations", fontsize=12, labelpad=1)
    axi.tick_params(labelsize=11)
    axi.grid(True, ls="--", lw=0.5, alpha=0.4)

    blocks = [
        ("Block A  annual area series  (panel a)",
         pd.DataFrame({"Year": years, "Reference_km2": scene.area_ref,
                       "Corrected_km2": s["area_series"],
                       "PreCorrection_km2": s["area_pre"],
                       "SpreadLower_km2": scene.area_ref - spread,
                       "SpreadUpper_km2": scene.area_ref + spread,
                       "Phase_m": scene.phase})),
        ("Block B  tidal phase response  (panel b)",
         pd.DataFrame({"Phase_m": scene.phase,
                       "Deviation_km2": dev})),
        ("Block C  redundancy bins  (panel b inset)",
         pd.DataFrame(table_rows)),
    ]
    _save(fig, os.path.join(out, "Figure3_area_series.png"), blocks)
    return pd.DataFrame(blocks[0][1])


def figure4(scene, result, out, bm=None):
    """面积变化的时空格局与连通结构响应。"""
    s = result.maps
    years = scene.years
    fig = plt.figure(figsize=(20, 15))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.05], hspace=0.30,
                          wspace=0.24)
    extent = (scene.xs[0], scene.xs[-1], scene.ys[0], scene.ys[-1])
    land_rings = bm.land_rings if bm is not None else []
    coast = bm.coast_groups if bm is not None else []

    def map_panel(ax, mask, title, color):
        if bm is not None:
            draw_basemap(ax, bm, extent)
        overlay_field(ax, np.where(mask, 1.0, np.nan), extent, cmap="YlGn",
                      vmin=0, vmax=2, alpha=0.85)
        draw_creeks(ax, scene, extent)
        if bm is None:
            ax.imshow(np.where(scene.land, 0.35, 0.85), cmap="Greys", vmin=0,
                      vmax=1, origin="lower", extent=extent)
        ax.set_xlabel("Easting / km")
        ax.set_ylabel("Northing / km")
        ax.set_title(title, fontsize=20, pad=6)
        ax.set_aspect("equal")

    ax = fig.add_subplot(gs[0, 0])
    map_panel(ax, scene.marsh1990, f"(a) 1990   {scene.marsh1990.sum() * 0.25:.2f} km²",
              OKABE["green"])
    ax = fig.add_subplot(gs[0, 1])
    map_panel(ax, scene.marsh2023, f"(b) 2023   {scene.marsh2023.sum() * 0.25:.2f} km²",
              OKABE["green"])

    ax = fig.add_subplot(gs[1, 0])
    if bm is not None:
        draw_basemap(ax, bm, extent)
    else:
        ax.imshow(np.where(scene.land, 0.35, 0.85), cmap="Greys", vmin=0, vmax=1,
                  origin="lower", extent=extent)
    change = np.where(scene.diff > 0, 1.0, np.where(scene.diff < 0, -1.0, np.nan))
    overlay_field(ax, change, extent, cmap="RdBu", vmin=-1, vmax=1, alpha=1.0,
                  sigma=0.35, smooth=False)
    draw_creeks(ax, scene, extent)
    loss = float((scene.diff < 0).sum()) * 0.25
    gain = float((scene.diff > 0).sum()) * 0.25
    ax.set_title(f"(c) 1990–2023 change   loss {loss:.2f}, gain {gain:.2f} km²",
                 fontsize=19, pad=6)
    ax.set_xlabel("Easting / km")
    ax.set_ylabel("Northing / km")
    ax.set_aspect("equal")

    ax = fig.add_subplot(gs[1, 1])
    rel = (s["area_series"] - s["area_series"][0]) / s["area_series"][0] * 100
    ax.plot(years, rel, color=OKABE["blue"], lw=2.4, marker="o", ms=4,
            label="Area change")
    ax.set_xlabel("Year")
    ax.set_ylabel("Area change relative to 1990 / %", color=OKABE["blue"])
    ax.tick_params(axis="y", colors=OKABE["blue"])
    ax2 = ax.twinx()
    ax2.plot(years, s["components"], color=OKABE["green"], lw=2.0, ls="--",
             label="Marsh components")
    ax2.plot(years, s["cut_nodes"], color=OKABE["orange"], lw=2.0, ls="-.",
             label="Creek cut nodes")
    ax2.set_ylabel("Connectivity metrics", color=OKABE["black"])
    lines = [Line2D([], [], color=OKABE["blue"], lw=2.2),
             Line2D([], [], color=OKABE["green"], lw=2.0, ls="--"),
             Line2D([], [], color=OKABE["orange"], lw=2.0, ls="-.")]
    ax.legend(lines, ["Area change", "Marsh components", "Creek cut nodes"],
              fontsize=15, loc="upper right")
    _frame(ax)
    _tag(ax, "(d)")

    ax = fig.add_subplot(gs[2, :])
    loss_self, loss_prop, gain_y = [], [], []
    prev = scene.p_true[:, 0]
    for t in range(scene.n_years):
        cur = scene.p_true[:, t]
        dec = np.clip(prev - cur, 0, None) * 0.25
        near = scene.node_creek_dist < 0.9
        loss_prop.append(float(dec[near].sum()))
        loss_self.append(float(dec[~near].sum()))
        gain_y.append(float((np.clip(cur - prev, 0, None) * 0.25).sum()))
        prev = cur
    loss_self = np.asarray(loss_self)
    loss_prop = np.asarray(loss_prop)
    gain_y = np.asarray(gain_y)
    ax.bar(years, loss_self, color=OKABE["orange"], label="Patch degradation")
    ax.bar(years, loss_prop, bottom=loss_self, color=OKABE["yellow"],
           label="Connectivity break")
    ax.plot(years, gain_y, color=OKABE["green"], lw=2.2, marker="s", ms=4,
            label="Annual gain")
    ax.set_xlabel("Year")
    ax.set_ylabel("Area / km²")
    ax.legend(fontsize=16, ncol=3, loc="upper left")
    _frame(ax)
    _tag(ax, "(e)")

    total = loss_self.sum() + loss_prop.sum()
    blocks = [
        ("Block A  annual loss decomposition and gain  (panel e)",
         pd.DataFrame({"Year": years, "LossSelf_km2": loss_self,
                       "LossPropagated_km2": loss_prop, "Gain_km2": gain_y})),
        ("Block B  connectivity series  (panel d)",
         pd.DataFrame({"Year": years, "AreaRelative_pct": rel,
                       "MarshComponents": s["components"],
                       "CreekCutNodes": s["cut_nodes"]})),
        ("Block C  raster statistics",
         pd.DataFrame([
             {"Item": "Marsh1990_km2", "Value": float(scene.marsh1990.sum()) * 0.25},
             {"Item": "Marsh2023_km2", "Value": float(scene.marsh2023.sum()) * 0.25},
             {"Item": "Loss_km2", "Value": loss},
             {"Item": "Gain_km2", "Value": gain},
             {"Item": "DegradationGainRatio", "Value": loss / max(gain, 1e-9)},
             {"Item": "ShareSelf", "Value": float(loss_self.sum() / total)},
             {"Item": "SharePropagated", "Value": float(loss_prop.sum() / total)},
             {"Item": "Components1990", "Value": float(s["components"][0])},
             {"Item": "Components2023", "Value": float(s["components"][-1])},
             {"Item": "CutNodes1990", "Value": float(s["cut_nodes"][0])},
             {"Item": "CutNodes2023", "Value": float(s["cut_nodes"][-1])},
         ])),
    ]
    _save(fig, os.path.join(out, "Figure4_spatiotemporal_pattern.png"), blocks)
    return float(loss_self.sum() / total)


def figure5(scene, result, out, bm=None):
    """蓝碳潜力空间格局与样点验证。"""
    s = result.maps
    pk = scene.points
    fig = plt.figure(figsize=(20, 13))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.30,
                          wspace=0.26)
    extent = (scene.xs[0], scene.xs[-1], scene.ys[0], scene.ys[-1])

    ax = fig.add_subplot(gs[0, :])
    if bm is not None:
        draw_basemap(ax, bm, extent)
    grid = np.full(scene.land.shape, np.nan)
    rr, cc = np.divmod(scene.node_idx, scene.land.shape[1])
    grid[rr, cc] = np.where(scene.p_true[:, -1] > 0.05, s["potential_field"], np.nan)
    overlay_field(ax, grid, extent, cmap="cividis", alpha=0.86,
                  colorbar_label="Blue carbon potential / t ha$^{-1}$", fig=fig)
    draw_creeks(ax, scene, extent, color="white", lw=1.0)
    if bm is not None:
        for group in bm.coast_groups:
            ax.plot(group[:, 0], group[:, 1], color=OKABE["black"], lw=1.4,
                    zorder=3, solid_capstyle="round")
    ax.contour(np.linspace(extent[0], extent[1], scene.land.shape[1]),
               np.linspace(extent[2], extent[3], scene.land.shape[0]),
               scene.dist, levels=[1.0, 2.5, 4.0], colors="white",
               linewidths=1.1, linestyles="--", zorder=3)
    sc = ax.scatter(pk["x"], pk["y"], c=s["point_dev"], cmap="coolwarm",
                    s=np.clip(pk["measured"] * 6, 12, 90), edgecolor="black",
                    linewidth=0.5, vmin=-0.6, vmax=0.6, zorder=4)
    cb2 = fig.colorbar(sc, ax=ax, fraction=0.023, pad=0.015)
    cb2.set_label("Estimated minus measured / t ha$^{-1}$")
    ax.set_xlabel("Easting / km")
    ax.set_ylabel("Northing / km")
    ax.set_aspect("equal")
    _tag(ax, "(a)")

    ax = fig.add_subplot(gs[1, 0])
    vmin = min(pk["measured"].min(), s["point_est"].min()) - 0.3
    vmax = max(pk["measured"].max(), s["point_est"].max()) + 0.3
    ax.plot([vmin, vmax], [vmin, vmax], color=OKABE["grey"], lw=1.2, ls="--")
    cols = [OKABE["blue"], OKABE["green"], OKABE["pink"], OKABE["yellow"]]
    for c in range(4):
        m = pk["cover"] == c
        ax.scatter(pk["measured"][m], s["point_est"][m], s=42, alpha=0.85,
                   color=cols[c], edgecolor="black", linewidth=0.4,
                   label=["Suaeda", "Phragmites", "Spartina", "Bare flat"][c])
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_xlabel("Measured / t ha$^{-1}$")
    ax.set_ylabel("Estimated / t ha$^{-1}$")
    ax.legend(fontsize=14, loc="upper left")
    ax.text(0.97, 0.05,
            f"R² {result.scalars['r2_point']:.2f}\n"
            f"RMSE {result.scalars['rmse_point']:.2f} t ha$^{{-1}}$\n"
            f"MAE {result.scalars['mae_point']:.2f} t ha$^{{-1}}$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=16)
    _frame(ax)
    _tag(ax, "(b)")

    ax = fig.add_subplot(gs[1, 1])
    bias = np.asarray(result.meta["cover_bias"])
    n = np.asarray(result.meta["cover_n"])
    ax.bar(np.arange(4), bias, color=[OKABE["blue"], OKABE["green"],
                                      OKABE["pink"], OKABE["yellow"]],
           edgecolor="black", lw=0.8, width=0.6)
    ax.axhline(0, color=OKABE["black"], lw=0.9)
    for i, (v, cnt) in enumerate(zip(bias, n)):
        ax.text(i, v + (0.02 if v >= 0 else -0.03), f"n = {cnt}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=15)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(["Suaeda", "Phragmites", "Spartina", "Bare flat"],
                       fontsize=18)
    ax.set_ylabel("Mean deviation / t ha$^{-1}$")
    _frame(ax)
    _tag(ax, "(c)")

    blocks = [
        ("Block A  potential field summary",
         pd.DataFrame([
             {"Item": "Min_t_ha", "Value": result.scalars["pot_min"]},
             {"Item": "Max_t_ha", "Value": result.scalars["pot_max"]},
             {"Item": "Mean_t_ha", "Value": result.scalars["pot_mean"]},
             {"Item": "Range_t_ha", "Value": result.scalars["pot_max"]
              - result.scalars["pot_min"]},
         ])),
        ("Block B  validation points",
         pd.DataFrame({"x": pk["x"], "y": pk["y"], "cover": pk["cover"],
                       "band": pk["band"], "measured": pk["measured"],
                       "estimated": s["point_est"],
                       "deviation": s["point_dev"]})),
        ("Block C  cover-type deviation  (panel c)",
         pd.DataFrame({"Cover": ["Suaeda", "Phragmites", "Spartina", "Bare flat"],
                       "MeanDeviation_t_ha": bias, "Points": n})),
    ]
    _save(fig, os.path.join(out, "Figure5_potential_validation.png"), blocks)


def figure6(scene, result, out):
    """驱动因子贡献的时空非平稳归因。"""
    s = result.maps
    signed = s["signed"]
    years = scene.years
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.36,
                          wspace=0.28)

    vmax = float(np.abs(signed).max())
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    order = np.argsort(-np.abs(signed).mean(axis=(1, 2)))
    for b in range(4):
        ax = fig.add_subplot(gs[0, b])
        im = ax.imshow(signed[order, b, :], aspect="auto", cmap="RdBu_r",
                       norm=norm, extent=(years[0] - 0.5, years[-1] + 0.5,
                                          len(order) - 0.5, -0.5))
        for fi, i in enumerate(order):
            for ti, y in enumerate(years):
                if np.sign(signed[i, b, ti]) != np.sign(signed[i, b, :].mean()):
                    ax.plot(y, fi, marker="o", ms=5, mfc="none",
                            mec=OKABE["black"], mew=1.0)
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels([EN[DRIVERS[i]] for i in order], fontsize=12)
        ax.set_xlabel("Year")
        ax.set_title(f"Band {b + 1}", fontsize=19, pad=6)
        _tag(ax, f"({chr(97 + b)})", 1.06)
    cax = fig.add_axes([0.92, 0.60, 0.012, 0.28])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Signed contribution / t ha$^{-1}$")

    ax = fig.add_subplot(gs[1, :2])
    x = np.linspace(scene.drivers[:, :, 7].min(), scene.drivers[:, :, 7].max(), 120)
    curve_flood = np.interp(x, np.linspace(scene.drivers[:, :, 7].min(),
                                          scene.drivers[:, :, 7].max(),
                                          len(s["curve_flood"])), s["curve_flood"])
    ax.plot(x, curve_flood, color=OKABE["blue"], lw=2.4)
    peak = result.meta["symbolic"]["inundation"].get("peak", np.nan)
    ax.axvline(peak, color=OKABE["orange"], ls="--", lw=1.4,
               label=f"Threshold {peak:.1f}%")
    ax.set_xlabel("Inundation frequency / %")
    ax.set_ylabel("Edge function output")
    ax.legend(fontsize=15)
    _frame(ax)
    _tag(ax, "(e)")

    ax = fig.add_subplot(gs[1, 2:])
    lo, hi = scene.drivers[:, :, 0].min(), scene.drivers[:, :, 0].max()
    xx = np.linspace(lo, hi, 120)
    curve_sed = np.interp(xx, np.linspace(lo, hi, len(s["curve_sed"])), s["curve_sed"])
    ax.plot(xx, curve_sed, color=OKABE["green"], lw=2.4)
    knee = result.meta["symbolic"]["sediment"].get("knee", np.nan)
    ax.axvline(knee, color=OKABE["orange"], ls="--", lw=1.4,
               label=f"Saturation {knee:.2f} Mt/yr")
    ax.set_xlabel("Sediment load / Mt yr$^{-1}$")
    ax.set_ylabel("Edge function output")
    ax.legend(fontsize=15)
    _frame(ax)
    _tag(ax, "(f)")

    blocks = [
        ("Block A  signed contribution matrix  [band, year]",
         pd.DataFrame([(EN[DRIVERS[i]], b + 1, int(y), float(signed[i, b, ti]))
                       for i in order for b in range(4)
                       for ti, y in enumerate(years)],
                      columns=["Driver", "Band", "Year", "Contribution"])),
        ("Block B  driver summary",
         pd.DataFrame({"Driver": [EN[d] for d in DRIVERS],
                       "Share_pct": result.meta["attrib_shares"] * 100,
                       "GlobalShare_pct": result.meta["attrib_global"] * 100,
                       "CV": result.meta["attrib_cv"]})),
        ("Block C  response curves",
         pd.DataFrame({"Inundation_pct": x, "Response_flood": curve_flood,
                       "Sediment_Mt": xx, "Response_sediment": curve_sed})),
    ]
    _save(fig, os.path.join(out, "Figure6_attribution.png"), blocks)


def figure7(scene, result, out):
    """不确定来源构成与区间可靠性。"""
    s = result.maps
    years = scene.years
    bands = np.arange(4)
    rep = (1996, 2013, 2023)
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.34,
                          wspace=0.24)

    ax = fig.add_subplot(gs[0, 0])
    width = 0.2
    idx = [int(np.argmin(np.abs(years - r))) for r in rep]
    for k, t in enumerate(idx):
        ax.bar(bands + (k - 1) * width, s["share_area"][:, t] * 100, width,
               color=OKABE["blue"], label="Area term" if k == 0 else None)
        ax.bar(bands + (k - 1) * width, s["share_density"][:, t] * 100, width,
               bottom=s["share_area"][:, t] * 100, color=OKABE["green"],
               label="Density term" if k == 0 else None)
        ax.bar(bands + (k - 1) * width, s["share_cov"][:, t] * 100, width,
               bottom=(s["share_area"][:, t] + s["share_density"][:, t]) * 100,
               color=OKABE["orange"], label="Covariance" if k == 0 else None)
    ax.set_xticks(bands)
    ax.set_xticklabels([f"Band {b + 1}" for b in bands])
    ax.set_ylabel("Variance share / %")
    ax.legend(fontsize=14, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    _frame(ax)
    _tag(ax, "(a)", 1.10)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(years, s["rel_width"] * 100, color=OKABE["blue"], lw=2.4, marker="o",
            ms=4, label="All bands")
    for b in range(4):
        ax.plot(years, s["rel_width_band"][b] * 100, lw=1.2, ls="--",
                color=OKABE["grey"], alpha=0.8,
                label="Per band" if b == 0 else None)
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean relative width / %")
    ax.legend(fontsize=15)
    _frame(ax)
    _tag(ax, "(b)")

    ax = fig.add_subplot(gs[1, 0])
    ax.plot([0.45, 1.0], [0.45, 1.0], color=OKABE["grey"], ls="--", lw=1.2)
    ax.plot(s["levels"], s["coverage"], color=OKABE["blue"], lw=2.4, marker="o",
            ms=6, label="Empirical coverage")
    ax.set_xlabel("Nominal coverage level")
    ax.set_ylabel("Empirical coverage")
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.45, 1.02)
    ax.legend(fontsize=15, loc="upper left")
    _frame(ax)
    _tag(ax, "(c)")

    ax = fig.add_subplot(gs[1, 1])
    z = s["z_score"]
    ax.hist(z[np.isfinite(z)].ravel(), bins=60, density=True, color=OKABE["sky"],
            alpha=0.75, edgecolor="none")
    xs = np.linspace(-4, 4, 200)
    ax.plot(xs, np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi), color=OKABE["black"],
            lw=1.8, ls="--", label="Standard normal")
    ax.set_xlabel("Standardized deviation")
    ax.set_ylabel("Density")
    ax.legend(fontsize=15)
    _frame(ax)
    _tag(ax, "(d)")

    blocks = [
        ("Block A  variance shares  (panel a)",
         pd.DataFrame({"Band": np.tile(bands + 1, len(rep)),
                       "Year": np.repeat(rep, 4),
                       "ShareArea_pct": s["share_area"][:, idx].T.reshape(-1) * 100,
                       "ShareDensity_pct": s["share_density"][:, idx].T.reshape(-1) * 100,
                       "ShareCov_pct": s["share_cov"][:, idx].T.reshape(-1) * 100})),
        ("Block B  relative width  (panel b)",
         pd.DataFrame({"Year": years, "AllBands_pct": s["rel_width"] * 100,
                       **{f"Band{b + 1}_pct": s["rel_width_band"][b] * 100
                          for b in range(4)}})),
        ("Block C  coverage calibration  (panel c)",
         pd.DataFrame({"Nominal": s["levels"], "Empirical": s["coverage"]})),
    ]
    _save(fig, os.path.join(out, "Figure7_uncertainty.png"), blocks)


# ---------------------------------------------------------------------------
def figureS1(result, out):
    df = result.tables.get("TableS1_sensitivity")
    if df is None or df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for ax, key, label in ((axes[0], "edge_scale_km", "Edge distance scale λ / km"),
                           (axes[1], "window", "Temporal window / steps")):
        sub = df[(df["Parameter"] == key) & df["R2_area"].notna()]
        if sub.empty:
            continue
        ax.plot(sub["Value"], sub["R2_area"], marker="o", lw=2.2,
                color=OKABE["blue"])
        ax.set_xlabel(label)
        ax.set_ylabel("R² of area series")
        _frame(ax)
    _tag(axes[0], "(a)")
    _tag(axes[1], "(b)")
    _save(fig, os.path.join(out, "FigureS1_sensitivity.png"),
          [("Block A  parameter sensitivity", df)])


def figureS2(result, out):
    df = result.tables.get("TableS2_robustness")
    if df is None or df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for ax, key, label in ((axes[0], "noise", "NDVI noise (standard deviation)"),
                           (axes[1], "missing", "Missing observation fraction")):
        sub = df[df["Perturbation"] == key]
        ax.plot(sub["Level"], sub["RMSE_area"], marker="o", lw=2.2,
                color=OKABE["orange"], label="RMSE / km²")
        ax.plot(sub["Level"], sub["R2_area"], marker="s", lw=2.2,
                color=OKABE["blue"], label="R²")
        ax.set_xlabel(label)
        ax.legend(fontsize=15)
        _frame(ax)
    _tag(axes[0], "(a)")
    _tag(axes[1], "(b)")
    _save(fig, os.path.join(out, "FigureS2_robustness.png"),
          [("Block A  robustness", df)])


def figureS3(result, out):
    df = result.tables.get("TableS3_generalization")
    if df is None or df.empty:
        return
    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(df))
    ax.bar(x - 0.18, df["R2_area"], width=0.34, color=OKABE["blue"],
           label="R²")
    ax.bar(x + 0.18, df["RMSE_area"] / 10, width=0.34, color=OKABE["yellow"],
           label="RMSE / 10 km²")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Test period"], fontsize=17)
    ax.set_ylabel("Score")
    ax.legend(fontsize=15)
    _frame(ax)
    _tag(ax, "(a)")
    _save(fig, os.path.join(out, "FigureS3_generalization.png"),
          [("Block A  generalization", df)])


def render_all(scene, result, out_dir: str, bm=None) -> None:
    set_style()
    os.makedirs(out_dir, exist_ok=True)
    figure3(scene, result, out_dir)
    figure4(scene, result, out_dir, bm)
    figure5(scene, result, out_dir, bm)
    figure6(scene, result, out_dir)
    figure7(scene, result, out_dir)
    figureS1(result, out_dir)
    figureS2(result, out_dir)
    figureS3(result, out_dir)
