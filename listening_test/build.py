"""Build the single-file listening test: listening_test/dist/listening_test.html.

6 sentences (each speaker's held-out sentence) x 3 systems (NFE=8, NFE=32, human).
All stimuli and references are loudness-matched (RMS) and embedded as base64 WAV,
so the page is one self-contained file that can be sent to raters.
The built file contains dataset audio and is therefore gitignored.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from common import load_config, load_manifest, setting_id  # noqa: E402

SR = 24000
TARGET_RMS = 0.06


def wav_b64(path: Path) -> str:
    y, _ = librosa.load(path, sr=SR)
    y = y * (TARGET_RMS / (np.sqrt(np.mean(y ** 2)) + 1e-9))
    peak = np.abs(y).max()
    if peak > 0.98:
        y *= 0.98 / peak
    buf = io.BytesIO()
    sf.write(buf, y, SR, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    man = load_manifest(cfg)
    P = cfg["_paths"]
    lt = cfg["listening_test"]
    here = P["listening_dir"]

    speakers = man["speakers"][: lt["n_sentences"]]
    stimuli, refs = [], {}
    for spk in speakers:
        t = next(t for t in man["texts"] if t["source"] == f"heldout:{spk['id']}")
        refs[spk["id"]] = wav_b64(P["subset_dir"] / spk["refs"]["long"]["wav"])
        for label, sysdef in lt["systems"].items():
            if sysdef == "human":
                path, system = P["subset_dir"] / spk["heldout"]["wav"], "human"
            else:
                system = setting_id(sysdef)
                path = P["gen_dir"] / system / f"{spk['id']}_{t['tid']}.wav"
            sid = hashlib.sha1(f"{spk['id']}|{system}".encode()).hexdigest()[:8]
            stimuli.append(dict(id=sid, sentence_id=t["tid"], speaker=spk["id"], system=system,
                                text=t["text"], audio=wav_b64(path)))

    test_id = hashlib.sha1("".join(s["id"] for s in stimuli).encode()).hexdigest()[:8]
    data = dict(test_id=test_id, refs=refs, stimuli=stimuli)
    html = (here / "template.html").read_text(encoding="utf-8")
    html = html.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False))
    out = here / "dist" / "listening_test.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding="utf-8")
    (here / "responses").mkdir(exist_ok=True)
    print(f"wrote {out} ({len(stimuli)} stimuli, {out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)
