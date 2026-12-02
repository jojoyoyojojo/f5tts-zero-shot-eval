"""Aggregate listening-test CSVs (listening_test/responses/*.csv).

Outputs listening_test/results.csv and prints a markdown table with
  * MOS (naturalness) and SMOS (similarity): mean and 95% t-CI over all ratings
  * UTMOS and SIM of exactly the same 18 audio files, and the system rankings
  * item-level Spearman correlation between mean MOS and UTMOS (18 items)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from common import load_config, mean_ci  # noqa: E402


def main(cfg_path: str, resp_dir: str | None):
    cfg = load_config(cfg_path)
    here = cfg["_paths"]["listening_dir"]
    resp = Path(resp_dir) if resp_dir else here / "responses"
    files = sorted(resp.glob("*.csv"))
    if not files:
        print(f"no responses in {resp}")
        return
    r = pd.concat([pd.read_csv(f, dtype={"speaker": str, "rater": str}) for f in files], ignore_index=True)
    r = r.dropna(subset=["naturalness", "similarity"]).drop_duplicates(["rater", "stim_id"], keep="last")
    n_raters, n_items = r.rater.nunique(), r.stim_id.nunique()

    m = pd.read_csv(cfg["_paths"]["results_dir"] / "metrics.csv", dtype={"speaker": str})
    obj = m.rename(columns={"tid": "sentence_id", "setting": "system"})[
        ["system", "speaker", "sentence_id", "utmos", "sim_ref"]]
    items = r[["system", "speaker", "sentence_id"]].drop_duplicates().merge(obj, how="left")

    rows = []
    for system, g in r.groupby("system", sort=False):
        mos, mos_lo, mos_hi = mean_ci(g.naturalness)
        smos, smos_lo, smos_hi = mean_ci(g.similarity)
        it = items[items.system == system]
        rows.append(dict(system=system, n_ratings=len(g), mos=mos, mos_lo=mos_lo, mos_hi=mos_hi,
                         smos=smos, smos_lo=smos_lo, smos_hi=smos_hi,
                         utmos=it.utmos.mean(), sim=it.sim_ref.mean()))
    out = pd.DataFrame(rows)
    for col in ["mos", "smos", "utmos", "sim"]:
        out[f"rank_{col}"] = out[col].rank(ascending=False).astype(int)
    out = out.sort_values("mos", ascending=False)
    out.to_csv(here / "results.csv", index=False, float_format="%.4f")

    per_item = r.groupby(["system", "speaker", "sentence_id"]).naturalness.mean().reset_index().merge(items)
    rho, p = stats.spearmanr(per_item.naturalness, per_item.utmos)

    print(f"raters: {n_raters}   audio files rated: {n_items}   ratings: {len(r)}\n")
    print("| System | MOS (95% CI) | SMOS (95% CI) | UTMOS | SIM vs ref | Rank MOS / UTMOS |")
    print("|---|---|---|---|---|---|")
    for _, x in out.iterrows():
        print(f"| {x.system} | {x.mos:.2f} [{x.mos_lo:.2f}, {x.mos_hi:.2f}] | "
              f"{x.smos:.2f} [{x.smos_lo:.2f}, {x.smos_hi:.2f}] | {x.utmos:.2f} | {x.sim:.3f} | "
              f"{x.rank_mos} / {x.rank_utmos} |")
    same = list(out.sort_values("mos", ascending=False).system) == list(out.sort_values("utmos", ascending=False).system)
    print(f"\nSystem ranking by MOS {'matches' if same else 'differs from'} the UTMOS ranking.")
    print(f"Item-level Spearman(MOS, UTMOS) over {len(per_item)} items: rho={rho:.2f} (p={p:.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--responses", default=None, help="directory of rater CSVs")
    a = ap.parse_args()
    main(a.config, a.responses)
