"""Shared helpers: config loading, setting ids, text normalisation, statistics."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path) -> dict:
    with open(ROOT / path if not Path(path).is_absolute() else path) as f:
        cfg = yaml.safe_load(f)
    cfg["_paths"] = {k: ROOT / v for k, v in cfg["paths"].items()}
    return cfg


def setting_id(s: dict) -> str:
    return f"nfe{int(s['nfe'])}_cfg{float(s['cfg']):g}_ref{s['ref']}"


def unique_settings(cfg: dict) -> list[dict]:
    """All (nfe, cfg, ref) points needed by the ablations, without duplicates."""
    seen, out = set(), []
    for abl in cfg["ablations"].values():
        for v in abl["values"]:
            s = dict(cfg["base"])
            s[abl["key"]] = v
            sid = setting_id(s)
            if sid not in seen:
                seen.add(sid)
                out.append({**s, "setting": sid})
    return out


def load_manifest(cfg: dict) -> dict:
    return json.loads((cfg["_paths"]["subset_dir"] / "manifest.json").read_text())


# ---------------------------------------------------------------- text
try:
    import zhconv
except ImportError:  # pragma: no cover
    zhconv = None

_KEEP = re.compile(r"[一-鿿A-Za-z0-9]")


def normalize_zh(text: str) -> str:
    """Traditional -> simplified, drop punctuation/whitespace, lowercase."""
    if zhconv is not None:
        text = zhconv.convert(text, "zh-cn")
    return "".join(_KEEP.findall(text)).lower()


def is_clean_zh(text: str) -> bool:
    """Only CJK characters and common punctuation (no digits / latin)."""
    return re.fullmatch(r"[一-鿿，。、？！：；“”‘’《》（）—…]+", text) is not None


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    r, h = normalize_zh(ref), normalize_zh(hyp)
    return edit_distance(r, h) / max(len(r), 1)


# ---------------------------------------------------------------- stats
def mean_ci(x, conf: float = 0.95) -> tuple[float, float, float]:
    """Mean and t-based confidence interval (lo, hi)."""
    from scipy import stats

    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    m = float(x.mean()) if len(x) else float("nan")
    if len(x) < 2:
        return m, float("nan"), float("nan")
    h = stats.sem(x) * stats.t.ppf((1 + conf) / 2, len(x) - 1)
    return m, m - h, m + h
