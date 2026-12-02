"""Aggregate metrics.csv -> summary.csv (per setting) and paired_diffs.csv (vs base)."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import load_config, mean_ci, setting_id, unique_settings

METRICS = ["cer", "sim_heldout", "sim_ref", "utmos", "rtf", "gen_sec"]


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    res = cfg["_paths"]["results_dir"]
    df = pd.read_csv(res / "metrics.csv", dtype={"speaker": str})

    order = [s["setting"] for s in unique_settings(cfg)] + ["human"]
    rows = []
    for sid in order:
        g = df[df.setting == sid]
        if g.empty:
            continue
        r = {"setting": sid, "nfe": g.nfe.iloc[0], "cfg": g.cfg.iloc[0], "ref": g.ref.iloc[0], "n": len(g)}
        for m in METRICS:
            mu, lo, hi = mean_ci(g[m]) if g[m].notna().any() else (np.nan,) * 3
            r |= {m: mu, f"{m}_lo": lo, f"{m}_hi": hi}
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(res / "summary.csv", index=False, float_format="%.4f")
    print(summ[["setting", "n", "cer", "sim_heldout", "sim_ref", "utmos", "rtf"]].to_string(index=False))

    # Paired differences against the base setting (same speaker, text and seed).
    base = setting_id(cfg["base"])
    key = ["speaker", "tid"]
    b = df[df.setting == base].set_index(key)
    diffs = []
    for name, abl in cfg["ablations"].items():
        for v in abl["values"]:
            s = dict(cfg["base"]) | {abl["key"]: v}
            sid = setting_id(s)
            if sid == base:
                continue
            o = df[df.setting == sid].set_index(key)
            j = b.merge(o, left_index=True, right_index=True, suffixes=("_base", ""))
            r = {"ablation": name, "setting": sid, "base": base, "n_pairs": len(j)}
            for m in ["cer", "sim_heldout", "sim_ref", "utmos", "rtf"]:
                mu, lo, hi = mean_ci(j[m] - j[f"{m}_base"])
                r |= {f"d_{m}": mu, f"d_{m}_lo": lo, f"d_{m}_hi": hi}
            r["speedup_vs_base"] = j["gen_sec_base"].sum() / j["gen_sec"].sum()
            diffs.append(r)
    pd.DataFrame(diffs).to_csv(res / "paired_diffs.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(diffs)[["setting", "d_cer", "d_sim_heldout", "d_utmos", "speedup_vs_base"]]
          .to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)
