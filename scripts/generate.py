"""Generate all utterances for every unique setting; skip files that already exist.

Loop order is (speaker, text) outer, settings inner, so all settings see the same
thermal state of the (fanless) machine and RTF comparisons stay fair. The same
seed is used for one (speaker, text) pair across settings, so differences between
settings are paired comparisons with common random numbers.
"""
from __future__ import annotations

import argparse
import csv
import time

import soundfile as sf
import torch

from common import load_config, load_manifest, setting_id, unique_settings

TIMING_FIELDS = ["setting", "speaker", "tid", "seed", "gen_sec", "audio_sec", "rtf"]


def sync(device: str):
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    man = load_manifest(cfg)
    subset, gen_dir = cfg["_paths"]["subset_dir"], cfg["_paths"]["gen_dir"]
    res_dir = cfg["_paths"]["results_dir"]
    res_dir.mkdir(parents=True, exist_ok=True)
    timing_path = res_dir / "timing.csv"
    settings = unique_settings(cfg)

    jobs = []
    for si, spk in enumerate(man["speakers"]):
        for ti, t in enumerate(man["texts"]):
            seed = cfg["seed"] + 1000 * si + ti
            for s in settings:
                out = gen_dir / s["setting"] / f"{spk['id']}_{t['tid']}.wav"
                if not out.exists():
                    jobs.append((spk, t, s, seed, out))
    print(f"{len(settings)} settings: {[s['setting'] for s in settings]}")
    print(f"{len(jobs)} utterances to generate")
    if not jobs:
        return

    from f5_tts.api import F5TTS

    mc = cfg["model"]
    tts = F5TTS(model=mc["name"], device=mc["device"])
    if mc.get("dtype", "float32") == "float16":
        tts.ema_model.transformer.half()
    quiet = lambda *a, **k: None  # noqa: E731

    def synth(spk, text, s, seed):
        ref = spk["refs"][s["ref"]]
        wav, sr, _ = tts.infer(
            ref_file=str(subset / ref["wav"]), ref_text=ref["text"], gen_text=text,
            nfe_step=int(s["nfe"]), cfg_strength=float(s["cfg"]),
            sway_sampling_coef=mc["sway_sampling_coef"], speed=mc["speed"],
            seed=seed, show_info=quiet, progress=None)
        return wav, sr

    # Warm-up (MPS kernel compilation) — not timed.
    for s in settings:
        synth(man["speakers"][0], "预热一下。", s, 0)

    new_file = not timing_path.exists()
    with open(timing_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TIMING_FIELDS)
        if new_file:
            w.writeheader()
        for i, (spk, t, s, seed, out) in enumerate(jobs):
            sync(mc["device"])
            t0 = time.perf_counter()
            wav, sr = synth(spk, t["text"], s, seed)
            sync(mc["device"])
            dt = time.perf_counter() - t0
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out, wav, sr)
            dur = len(wav) / sr
            w.writerow(dict(setting=s["setting"], speaker=spk["id"], tid=t["tid"], seed=seed,
                            gen_sec=round(dt, 4), audio_sec=round(dur, 3), rtf=round(dt / dur, 4)))
            f.flush()
            if i % 50 == 0:
                print(f"[{i+1}/{len(jobs)}] {s['setting']} {spk['id']} {t['tid']} "
                      f"{dt:.2f}s for {dur:.2f}s audio (RTF {dt/dur:.3f})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)
