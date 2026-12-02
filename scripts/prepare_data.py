"""Select the evaluation subset from Seed-TTS eval test-zh.

Each test-zh speaker has three transcribed utterances: one prompt (P) and two
ground-truth recordings (G1, G2). For every selected speaker we build

  * long ref  (~10 s): P + 0.25 s silence + Ga, transcripts concatenated
  * short ref (~3 s):  P cropped at an ASR word boundary near 3 s; only speakers
                       whose Whisper transcript of P matches the gold text exactly
                       are eligible, so the cropped transcript is exact
  * held-out  recording Gb: never shown to the model; its sentence is one of the
                       target texts, giving a real human recording for the
                       listening test and a fixed reference for SIM.

Gender is not in the metadata, so it is inferred from median F0 with a wide
margin (male < 145 Hz, female > 190 Hz).
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import tarfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from common import is_clean_zh, load_config, normalize_zh

SR = 24000


def ensure_raw(cfg: dict) -> Path:
    raw = cfg["_paths"]["raw_dir"]
    if (raw / "zh_meta.lst").exists() and (raw / "zh" / "wavs").exists():
        return raw
    from huggingface_hub import hf_hub_download

    dl_root = raw.parent
    for f in ["data/zh.tgz", "data/zh_meta.lst"]:
        hf_hub_download(cfg["data"]["hf_repo"], f, repo_type="dataset", local_dir=dl_root)
    with tarfile.open(raw / "zh.tgz") as t:
        t.extractall(raw, filter="data")
    return raw


def median_f0(wav: np.ndarray) -> float:
    f0, voiced, _ = librosa.pyin(wav, fmin=60, fmax=400, sr=SR, frame_length=1024)
    f0 = f0[voiced]
    return float(np.median(f0)) if len(f0) else float("nan")


def gold_prefix(gold: str, n_chars: int) -> str:
    """Prefix of `gold` containing exactly n_chars normalised characters."""
    count = 0
    for i, ch in enumerate(gold):
        if normalize_zh(ch):
            count += 1
            if count == n_chars:
                return gold[: i + 1]
    return gold


def crop_short(wav_path: Path, gold: str, target: float, asr_model: str):
    """Return (audio, text) of a ~target-second crop, or None if not exact."""
    import mlx_whisper

    res = mlx_whisper.transcribe(str(wav_path), path_or_hf_repo=asr_model,
                                 language="zh", word_timestamps=True)
    if normalize_zh(res["text"]) != normalize_zh(gold):
        return None
    words = [w for seg in res["segments"] for w in seg.get("words", [])]
    best, n_chars = None, 0
    for i, w in enumerate(words[:-1]):
        n_chars += len(normalize_zh(w["word"]))
        gap = words[i + 1]["start"] - w["end"]
        cut = w["end"] + min(gap, 0.12) / 2
        if 2.5 <= cut <= 3.5:
            score = abs(cut - target) - 0.5 * min(gap, 0.3)  # prefer natural pauses
            if best is None or score < best[0]:
                best = (score, cut, n_chars)
    if best is None:
        return None
    _, cut, n = best
    audio, _ = librosa.load(wav_path, sr=SR)
    seg = audio[: int(cut * SR)].copy()
    fade = int(0.02 * SR)
    seg[-fade:] *= np.linspace(1, 0, fade)
    text = gold_prefix(gold, n)
    if text[-1] not in "，。？！、；：":
        text += "。"
    return seg, text


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    dc = cfg["data"]
    raw = ensure_raw(cfg)
    out = cfg["_paths"]["subset_dir"]
    rng = random.Random(cfg["seed"])

    rows = [l.rstrip("\n").split("|") for l in open(raw / "zh_meta.lst", encoding="utf-8")]
    spk: dict[str, dict] = {}
    for utt, ptext, pwav, ttext in rows:
        s = spk.setdefault(utt.split("-")[0], {"P": (raw / pwav, ptext), "G": []})
        s["G"].append((raw / "zh" / "wavs" / f"{utt}.wav", ttext))

    dur = lambda p: sf.info(str(p)).duration  # noqa: E731
    lo, hi = dc["long_ref_sec"] - dc["long_ref_tol"], dc["long_ref_sec"] + dc["long_ref_tol"]
    tmin, tmax = dc["text_len"]

    candidates = []
    for sid, s in spk.items():
        p_wav, p_text = s["P"]
        if len(s["G"]) != 2 or dur(p_wav) < 3.8:
            continue
        for a, b in [(0, 1), (1, 0)]:
            ga, gb = s["G"][a], s["G"][b]
            total = dur(p_wav) + 0.25 + dur(ga[0])
            if lo <= total <= hi and is_clean_zh(gb[1]) and tmin <= len(normalize_zh(gb[1])) <= tmax \
                    and is_clean_zh(p_text) and is_clean_zh(ga[1]):
                candidates.append((sid, ga, gb, total))
                break
    rng.shuffle(candidates)
    print(f"{len(candidates)} speakers satisfy duration/text constraints")

    chosen = {"male": [], "female": []}
    need = {"male": dc["n_male"], "female": dc["n_female"]}
    for sid, ga, gb, total in candidates:
        if all(len(chosen[g]) >= need[g] for g in need):
            break
        p_wav, p_text = spk[sid]["P"]
        f0 = median_f0(librosa.load(p_wav, sr=SR)[0])
        gender = "male" if f0 < dc["f0_male_max"] else "female" if f0 > dc["f0_female_min"] else None
        if gender is None or len(chosen[gender]) >= need[gender]:
            continue
        short = crop_short(p_wav, p_text, dc["short_ref_sec"], cfg["eval"]["asr_model"])
        if short is None:
            continue
        chosen[gender].append(dict(sid=sid, f0=f0, ga=ga, gb=gb, short=short))
        print(f"  {sid}: {gender} (F0 {f0:.0f} Hz), long ref {total:.1f}s")

    if out.exists():
        shutil.rmtree(out)
    (out / "refs").mkdir(parents=True)
    (out / "heldout").mkdir()
    speakers = []
    for gender in ["female", "male"]:
        for c in chosen[gender]:
            sid = c["sid"]
            p_wav, p_text = spk[sid]["P"]
            p, _ = librosa.load(p_wav, sr=SR)
            a, _ = librosa.load(c["ga"][0], sr=SR)
            long_audio = np.concatenate([p, np.zeros(int(0.25 * SR), dtype=np.float32), a])
            sf.write(out / "refs" / f"{sid}_long.wav", long_audio, SR)
            sf.write(out / "refs" / f"{sid}_short.wav", c["short"][0], SR)
            shutil.copy(c["gb"][0], out / "heldout" / f"{sid}.wav")
            speakers.append({
                "id": sid, "gender": gender, "median_f0": round(c["f0"], 1),
                "refs": {
                    "long": {"wav": f"refs/{sid}_long.wav", "text": p_text + c["ga"][1],
                             "dur": round(len(long_audio) / SR, 2)},
                    "short": {"wav": f"refs/{sid}_short.wav", "text": c["short"][1],
                              "dur": round(len(c["short"][0]) / SR, 2)},
                },
                "heldout": {"wav": f"heldout/{sid}.wav", "text": c["gb"][1],
                            "dur": round(dur(c["gb"][0]), 2)},
            })

    # Target texts: the held-out sentences + random sentences from other speakers.
    texts = [{"tid": f"t{i:02d}", "text": s["heldout"]["text"], "source": f"heldout:{s['id']}"}
             for i, s in enumerate(speakers)]
    used_spk = {s["id"] for s in speakers}
    pool = sorted({t for sid, s in spk.items() if sid not in used_spk for _, t in s["G"]
                   if is_clean_zh(t) and tmin <= len(normalize_zh(t)) <= tmax})
    for t in rng.sample(pool, dc["n_texts"] - len(texts)):
        texts.append({"tid": f"t{len(texts):02d}", "text": t, "source": "test-zh"})

    manifest = {"speakers": speakers, "texts": texts}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"wrote {out/'manifest.json'}: {len(speakers)} speakers x {len(texts)} texts")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)
