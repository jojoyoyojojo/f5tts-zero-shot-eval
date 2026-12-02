"""One figure per ablation: CER / SIM / UTMOS / RTF, mean with 95% CI."""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import load_config, setting_id  # noqa: E402

SERIES = "#2a78d6"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
PANELS = [("cer", "CER ↓", True), ("sim_heldout", "SIM (vs held-out rec.) ↑", False),
          ("utmos", "UTMOS ↑", False), ("rtf", "RTF ↓ (M5 Air, MPS)", False)]
XLABEL = {"nfe": "NFE (ODE steps)", "cfg": "CFG strength", "ref": "Reference length"}
REF_LABEL = {"short": "~3 s", "long": "~10 s"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
})


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    res, figs = cfg["_paths"]["results_dir"], cfg["_paths"]["figures_dir"]
    figs.mkdir(parents=True, exist_ok=True)
    summ = pd.read_csv(res / "summary.csv").set_index("setting")
    human = summ.loc["human"] if "human" in summ.index else None

    for name, abl in cfg["ablations"].items():
        vals = abl["values"]
        ids = [setting_id(dict(cfg["base"]) | {abl["key"]: v}) for v in vals]
        sub = summ.loc[ids]
        xs = list(range(len(vals)))
        xt = [REF_LABEL.get(v, v) if abl["key"] == "ref" else f"{v:g}" for v in vals]
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), constrained_layout=True)
        for ax, (m, title, pct) in zip(axes, PANELS):
            k = 100 if pct else 1
            y, lo, hi = sub[m] * k, sub[f"{m}_lo"] * k, sub[f"{m}_hi"] * k
            ax.errorbar(xs, y, yerr=[y - lo, hi - y], color=SERIES, lw=2, marker="o", ms=8,
                        capsize=4, mec=SURFACE, mew=2)
            for x, v in zip(xs, y):
                ax.annotate(f"{v:.1f}%" if pct else f"{v:.3f}" if m.startswith("sim") else f"{v:.2f}", (x, v), xytext=(8, 4),
                            textcoords="offset points", fontsize=8.5, color=INK2)
            if human is not None and m in ("cer", "utmos") and pd.notna(human[m]):
                ax.axhline(human[m] * k, color=INK2, ls="--", lw=1)
                ax.annotate("human", (xs[-1], human[m] * k), xytext=(0, 3), textcoords="offset points",
                            ha="right", fontsize=8, color=INK2)
            ax.set_xticks(xs, xt)
            ax.set_xlim(-0.4, len(xs) - 0.6)
            ax.set_xlabel(XLABEL[abl["key"]])
            ax.set_title(title + (" (%)" if pct else ""), fontsize=10, loc="left")
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.tick_params(length=0)
        fixed = {k: v for k, v in cfg["base"].items() if k != abl["key"]}
        fixed_s = ", ".join(f"{k.upper()}={REF_LABEL.get(v, v)}" for k, v in fixed.items())
        fig.suptitle(f"Effect of {XLABEL[abl['key']].split(' (')[0]} ({fixed_s}; "
                     f"n={int(sub['n'].iloc[0])} utts/point, 95% CI)", x=0.01, ha="left", fontsize=11)
        out = figs / f"ablation_{name}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)
