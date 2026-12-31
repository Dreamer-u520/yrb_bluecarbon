# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""真实地理数据获取与底图解析。

数据来源
  行政区划边界：阿里云 DataV 行政区划 GeoJSON 服务，公开可商用
    https://geo.datav.aliyun.com/areas_v3/bound/370500_full.json
  黄河现行河道：河口区与垦利区公共边界段，由同一源数据解析得到

下载物落在 data/real/，只在首次运行时写入，之后按文件存在性跳过。
网络受限或数据校验失败时回退到 data/sim/ 下的程序化海岸线，并在
运行日志与数据说明中标注实际来源。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 下载
# ---------------------------------------------------------------------------
def _download(url: str, dest: str, timeout: float) -> Tuple[bool, str]:
    tmp = dest + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
        if len(payload) < 512:
            raise ValueError("响应体过小")
        data = json.loads(payload.decode("utf-8"))
        if data.get("type") != "FeatureCollection" or not data.get("features"):
            raise ValueError("非 FeatureCollection 结构")
        with open(tmp, "wb") as f:
            f.write(payload)
        os.replace(tmp, dest)
        return True, "ok"
    except Exception as exc:                      # 网络、超时、解析任一失败即回退
        if os.path.exists(tmp):
            os.remove(tmp)
        return False, f"{type(exc).__name__}: {exc}"


def _import_local(cfg, real_dir: str, logger) -> Dict:
    """导入随稿底图目录中的矢量文件，避免重复生成底图。"""
    local = os.path.abspath(os.path.join(cfg.root, cfg.data.local_basemap_dir))
    if not os.path.isdir(local):
        return {}
    records = {}
    for name in os.listdir(local):
        if not name.endswith(".json"):
            continue
        src = os.path.join(local, name)
        dst = os.path.join(real_dir, name)
        if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
            with open(src, "rb") as f:
                payload = f.read()
            with open(dst, "wb") as f:
                f.write(payload)
        records[name] = {"url": src, "bytes": os.path.getsize(dst),
                         "status": "local_copy"}
        logger.info("随稿底图导入：%s（%d 字节）", name, os.path.getsize(dst))
    return records


def fetch_real(cfg, logger) -> Dict:
    """下载真实边界数据并登记来源，返回可用性字典。"""
    real_dir = os.path.join(cfg.root, cfg.data.real_dir)
    os.makedirs(real_dir, exist_ok=True)
    records, ok_all = {}, True
    if cfg.data.force_sim:
        logger.info("配置要求强制仿真，跳过真实数据下载")
        return {"ok": False, "records": {}, "reason": "forced_sim"}

    local = _import_local(cfg, real_dir, logger)
    if local:
        records.update(local)

    for name, url in cfg.data.datav_urls.items():
        dest = os.path.join(real_dir, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 512:
            with open(dest, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()[:16]
            records[name] = {"url": url, "bytes": os.path.getsize(dest),
                             "sha256_16": digest, "status": "cached"}
            logger.info("真实数据已存在：%s（%d 字节）", name, os.path.getsize(dest))
            continue
        ok, msg = _download(url, dest, cfg.data.download_timeout)
        if ok:
            with open(dest, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()[:16]
            records[name] = {"url": url, "bytes": os.path.getsize(dest),
                             "sha256_16": digest, "status": "downloaded"}
            logger.info("真实数据下载成功：%s（%d 字节，sha256 %s）",
                        name, os.path.getsize(dest), digest)
        else:
            ok_all = False
            records[name] = {"url": url, "status": "failed", "error": msg}
            logger.warning("真实数据下载失败：%s（%s），回退仿真底图", name, msg)

    prov = {"ok": ok_all, "records": records,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "data_source": "real_download" if ok_all else "simulated_fallback"}
    with open(os.path.join(real_dir, "provenance.json"), "w", encoding="utf-8") as f:
        json.dump(prov, f, ensure_ascii=False, indent=2)
    return prov


# ---------------------------------------------------------------------------
# 投影与底图
# ---------------------------------------------------------------------------
class Basemap:
    """研究区底图：陆域多边形、海岸线分组、河道路由。"""

    def __init__(self, cfg, sim_fallback: bool):
        self.cfg = cfg
        self.lon0 = cfg.data.lon0
        self.lat0 = cfg.data.lat0
        self.km_lon = 111.32 * np.cos(np.radians(self.lat0))
        self.km_lat = 110.57
        self.source = "simulated_fallback"
        self.land_rings: List[np.ndarray] = []
        self.coast_groups: List[np.ndarray] = []
        self.border_groups: List[np.ndarray] = []
        self.river: List[np.ndarray] = []
        if not sim_fallback:
            try:
                self._load_real()
                self.source = "datav_geojson"
            except Exception:
                self.land_rings, self.coast_groups = [], []
                self._synthesise()
        else:
            self._synthesise()

    # -- 投影 --
    def to_km(self, lon, lat):
        x = (np.asarray(lon, float) - self.lon0) * self.km_lon
        y = (np.asarray(lat, float) - self.lat0) * self.km_lat
        return x, y

    # -- 真实数据 --
    def _read(self, name: str) -> Dict:
        base = os.path.join(self.cfg.root, self.cfg.data.real_dir)
        candidates = [name, name.replace("dongying_370500_full", "dongying_370500"),
                      name.replace("hekou_370503", "dy_370503"),
                      name.replace("kenli_370505", "dy_370505")]
        for cand in candidates:
            path = os.path.join(base, cand)
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    return json.load(f)
        raise FileNotFoundError(name)

    def _rings_of(self, feature) -> List[np.ndarray]:
        geom = feature["geometry"]
        coords = geom["coordinates"]
        polys = [coords] if geom["type"] == "Polygon" else coords
        out = []
        for poly in polys:
            for ring in poly:
                arr = np.asarray(ring, float)
                if arr.shape[0] < 3:
                    continue
                x, y = self.to_km(arr[:, 0], arr[:, 1])
                out.append(np.column_stack([x, y]))
        return out

    def _load_real(self) -> None:
        city = self._read("dongying_370500_full.json")
        rings = []
        for feat in city["features"]:
            rings.extend(self._rings_of(feat))
        if not rings:
            raise ValueError("市域边界为空")
        # 外环按面积排序，最大的若干环用于点在内判定
        rings.sort(key=lambda r: -abs(_signed_area(r)))
        self.land_rings = rings

        paths = [_ring_path(r) for r in rings]
        for ring in rings:
            coast, border = self._split_ring(ring, paths)
            if coast is not None and len(coast) >= 2:
                self.coast_groups.append(coast)
            if border is not None and len(border) >= 2:
                self.border_groups.append(border)

        rp = os.path.join(self.cfg.root, self.cfg.data.real_dir, "huanghe_river.json")
        if os.path.exists(rp):
            with open(rp, encoding="utf-8") as f:
                data = json.load(f)
            parts = []
            for seg in data.get("parts", []):
                arr = np.asarray(seg, float)
                if arr.shape[0] < 2:
                    continue
                x, y = self.to_km(arr[:, 0], arr[:, 1])
                parts.append(np.column_stack([x, y]))
            self.river = parts

        # 黄河现行河道取河口区与垦利区的公共边界段
        try:
            a = [r for f in self._read("hekou_370503.json")["features"]
                 for r in self._rings_of(f)]
            b = [r for f in self._read("kenli_370505.json")["features"]
                 for r in self._rings_of(f)]
            if not self.river:
                self.river = _shared_border(a, b, tol=0.35)
        except Exception:
            pass

    def _split_ring(self, ring: np.ndarray, paths, probe_km: float = 0.8):
        """按外法向探测把环拆成海岸线与陆域边界。"""
        if _signed_area(ring) < 0:
            ring = ring[::-1]
        n = len(ring)
        coast, border = [], []
        for i in range(n):
            p = ring[i]
            q = ring[(i + 1) % n]
            tang = q - p
            norm = np.hypot(*tang)
            if norm < 1e-9:
                continue
            tang = tang / norm
            out = np.array([tang[1], -tang[0]])
            probe = p + out * probe_km
            inside = any(path.contains_point(probe) for path in paths)
            (border if inside else coast).append(p)
        return (np.asarray(coast) if coast else None,
                np.asarray(border) if border else None)

    # -- 回退：程序化海岸线 --
    def _synthesise(self) -> None:
        """在无网络时按三角洲轮廓构造岸线与陆域多边形。

        岸线由入海口两侧的弧形岸段叠加分汊口构成，陆域取岸线以北
        的矩形区域的并集，保证近岸单元判定与真实底图的构图关系一致。
        """
        xs = np.linspace(-14.0, 22.0, 220)
        north = 6.2 + 2.4 * np.exp(-((xs - 4.0) / 5.0) ** 2)
        lobe = 1.15 * np.sin(2.0 * np.pi * (xs + 3.0) / 17.0)
        south = -6.0 + 0.9 * np.sin(2.0 * np.pi * (xs - 1.0) / 23.0)
        coast_n = np.column_stack([xs, north + lobe])
        coast_s = np.column_stack([xs, south])
        # 河口岸段：入海口处岸线内凹
        mouth = np.column_stack([np.linspace(3.2, 5.6, 12),
                                 5.0 + 0.25 * np.cos(np.linspace(0, np.pi, 12))])
        self.coast_groups = [coast_n, coast_s, mouth]
        border = np.column_stack([np.linspace(-14.0, 22.0, 60),
                                  np.full(60, 12.0)])
        self.border_groups = [border]

        ring = np.vstack([coast_n, [[22.0, 12.0], [-14.0, 12.0]], coast_n[:1]])
        self.land_rings = [ring]
        self.river = [np.column_stack([np.linspace(4.4, 4.2, 30),
                                       np.linspace(12.0, 5.2, 30)])]

    # -- 查询 --
    def land_mask(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        paths = [_ring_path(r) for r in self.land_rings]
        X, Y = np.meshgrid(xs, ys)
        pts = np.column_stack([X.ravel(), Y.ravel()])
        inside = np.zeros(pts.shape[0], dtype=bool)
        for path in paths:
            inside |= path.contains_points(pts)
        return inside.reshape(len(ys), len(xs))

    def coast_points(self, extent) -> np.ndarray:
        x0, x1, y0, y1 = extent
        keep = []
        for g in self.coast_groups:
            m = ((g[:, 0] >= x0) & (g[:, 0] <= x1) & (g[:, 1] >= y0) & (g[:, 1] <= y1))
            if m.sum() >= 2:
                keep.append(g[m])
        if not keep:
            for g in self.coast_groups:
                keep.append(g)
        return np.vstack(keep) if keep else np.empty((0, 2))


def _signed_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ring_path(ring: np.ndarray):
    from matplotlib.path import Path

    return Path(ring)


def _shared_border(rings_a, rings_b, tol: float = 0.35) -> List[np.ndarray]:
    pa = np.vstack(rings_a) if rings_a else np.empty((0, 2))
    pb = np.vstack(rings_b) if rings_b else np.empty((0, 2))
    if pa.size == 0 or pb.size == 0:
        return []
    keep = []
    for pt in pa:
        d = np.min(np.hypot(pb[:, 0] - pt[0], pb[:, 1] - pt[1]))
        if d < tol:
            keep.append(pt)
    if len(keep) < 2:
        return []
    pts = np.asarray(keep)
    return [pts[np.argsort(pts[:, 1])]]
