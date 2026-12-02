"""One-command reproduction.

    python scripts/run_all.py --config configs/default.yaml

Every stage is incremental: the subset is selected once, existing audio is not
regenerated, and cached per-utterance metrics are reused.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from common import ROOT, load_config, load_manifest, setting_id

PY = sys.executable


def run(script: str, cfg: str, *extra: str):
    print(f"\n=== {script} ===", flush=True)
    subprocess.run([PY, str(ROOT / script), "--config", cfg, *extra], check=True, cwd=ROOT)


def export_samples(cfg: dict):
    """Copy a handful of generated (never dataset) clips into samples/."""
    man = load_manifest(cfg)
    out = ROOT / "samples"
    out.mkdir(exist_ok=True)
    picks = [next(s for s in man["speakers"] if s["gender"] == g) for g in ("female", "male")]
    variants = [("NFE=8", {"nfe": 8}), ("NFE=32 (base)", {}), ("CFG=1", {"cfg": 1.0}), ("~3 s ref", {"ref": "short"})]
    lines = ["# Generated samples\n",
             "All clips are F5-TTS outputs (no dataset audio). Reference speakers come from Seed-TTS eval test-zh.\n",
             "| File | Speaker | Setting | Text |", "|---|---|---|---|"]
    n = 0
    for spk in picks:
        t = next(t for t in man["texts"] if t["source"] == f"heldout:{spk['id']}")
        for label, delta in variants:
            if n >= cfg["samples"]["n"]:
                break
            sid = setting_id(dict(cfg["base"]) | delta)
            src = cfg["_paths"]["gen_dir"] / sid / f"{spk['id']}_{t['tid']}.wav"
            if not src.exists():
                continue
            name = f"{spk['gender']}_{sid}.wav"
            shutil.copy(src, out / name)
            lines.append(f"| [{name}]({name}) | {spk['gender']} | {label} | {t['text']} |")
            n += 1
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"exported {n} samples to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--reselect", action="store_true", help="re-run subset selection")
    a = ap.parse_args()
    cfg = load_config(a.config)

    if a.reselect or not (cfg["_paths"]["subset_dir"] / "manifest.json").exists():
        run("scripts/prepare_data.py", a.config)
    run("scripts/generate.py", a.config)
    run("scripts/evaluate.py", a.config)
    run("scripts/summarize.py", a.config)
    run("scripts/plot.py", a.config)
    run("listening_test/build.py", a.config)
    export_samples(cfg)
    if any((cfg["_paths"]["listening_dir"] / "responses").glob("*.csv")):
        run("listening_test/aggregate.py", a.config)


if __name__ == "__main__":
    main()
