# -*- coding: utf-8 -*-
# 数据与代码声明：本工程观测数据为物理仿真生成，真实数据仅用于底图；
# 代码由 AI 辅助生成。使用边界见根目录 DISCLAIMER.md。
"""通用工具：日志、随机源、目录、JSON 序列化。"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any, Dict

import numpy as np


def ensure_dirs(paths) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)


def set_seed(seed: int) -> None:
    """固定 Python、NumPy、PyTorch 三处随机源并关闭非确定性算法。"""
    import random

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def get_logger(logfile: str, name: str = "yrb") -> logging.Logger:
    """控制台与文件双通道日志，文件按 UTF-8 写出。"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)-5s %(message)s",
                            datefmt="%H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(logfile, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


class Timer:
    """段落计时器，用于日志中的阶段耗时。"""

    def __init__(self, logger: logging.Logger, label: str):
        self.logger = logger
        self.label = label

    def __enter__(self):
        self.t0 = time.time()
        self.logger.info(">>> %s 开始", self.label)
        return self

    def __exit__(self, *exc):
        self.logger.info("<<< %s 完成，耗时 %.1f s", self.label, time.time() - self.t0)
        return False


class NumpyEncoder(json.JSONEncoder):
    def default(self, o: Any):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.ndarray,)):
            return o.tolist()
        if isinstance(o, tuple):
            return list(o)
        return super().default(o)


def save_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)


def load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def banner(logger: logging.Logger, text: str) -> None:
    logger.info("=" * 68)
    logger.info(text)
    logger.info("=" * 68)
