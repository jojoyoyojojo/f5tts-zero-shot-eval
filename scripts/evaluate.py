"""Per-utterance metrics -> results/metrics.csv (incremental: computed rows are reused).

CER   mlx-whisper large-v3-turbo (zh), trad->simp, punctuation removed
SIM   cosine of WavLM-base-plus-sv x-vectors
        sim_heldout: vs the speaker's held-out recording (never seen by the model;
                     identical target for every setting -> fair across ref lengths)
        sim_ref:     vs the conditioning reference actually used (Seed-TTS style)
UTMOS utmos22_strong (tarepan/SpeechMOS)
"""
from __future__ import annotations

import argparse

import librosa
import numpy as np
import pandas as pd
import torch

from common import cer, load_config, load_manifest, unique_settings

KEY = ["setting", "speaker", "tid"]


class Scorer:
    def __init__(self, cfg):
        from transformers import AutoFeatureExtractor, WavLMForXVector

        ec = cfg["eval"]
        self.dev = ec["device"] if ec["device"] != "mps" or torch.backends.mps.is_available() else "cpu"
        self.asr_model = ec["asr_model"]
        self.fe = AutoFeatureExtractor.from_pretrained(ec["sim_model"])
        self.sv = WavLMForXVector.from_pretrained(ec["sim_model"]).to(self.dev).eval()
        self.mos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
        self._emb = {}

    def asr(self, path) -> str:
        import mlx_whisper

        return mlx_whisper.transcribe(str(path), path_or_hf_repo=self.asr_model, language="zh",
                                      condition_on_previous_text=False)["text"].strip()

    @torch.no_grad()
    def embed(self, path) -> np.ndarray:
        path = str(path)
        if path not in self._emb:
            w, _ = librosa.load(path, sr=16000)
            x = self.fe(w, sampling_rate=16000, return_tensors="pt").to(self.dev)
            e = self.sv(**x).embeddings[0]
            self._emb[path] = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
        return self._emb[path]

    def sim(self, a, b) -> float:
        return float(self.embed(a) @ self.embed(b))

    @torch.no_grad()
    def utmos(self, path) -> float:
        w, _ = librosa.load(str(path), sr=16000)
        return float(self.mos(torch.from_numpy(w)[None], 16000).item())


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    man = load_manifest(cfg)
    P = cfg["_paths"]
    subset, gen_dir, res_dir = P["subset_dir"], P["gen_dir"], P["results_dir"]
    out_csv = res_dir / "metrics.csv"
    texts = {t["tid"]: t for t in man["texts"]}

    items = []  # one dict per utterance to score
    for s in unique_settings(cfg):
        for spk in man["speakers"]:
            for t in man["texts"]:
                items.append(dict(setting=s["setting"], nfe=s["nfe"], cfg=s["cfg"], ref=s["ref"],
                                  speaker=spk["id"], gender=spk["gender"], tid=t["tid"], text=t["text"],
                                  wav=gen_dir / s["setting"] / f"{spk['id']}_{t['tid']}.wav",
                                  ref_wav=subset / spk["refs"][s["ref"]]["wav"],
                                  heldout_wav=subset / spk["heldout"]["wav"]))
    for spk in man["speakers"]:  # human upper bound: the held-out recordings
        tid = next(t["tid"] for t in man["texts"] if t["source"] == f"heldout:{spk['id']}")
        items.append(dict(setting="human", nfe=np.nan, cfg=np.nan, ref="long", speaker=spk["id"],
                          gender=spk["gender"], tid=tid, text=texts[tid]["text"],
                          wav=subset / spk["heldout"]["wav"],
                          ref_wav=subset / spk["refs"]["long"]["wav"], heldout_wav=None))

    old = pd.read_csv(out_csv, dtype={"speaker": str}) if out_csv.exists() else pd.DataFrame(columns=KEY)
    done = set(map(tuple, old[KEY].astype(str).values)) if len(old) else set()
    todo = [it for it in items if (it["setting"], it["speaker"], it["tid"]) not in done and it["wav"].exists()]
    missing = sum(not it["wav"].exists() for it in items)
    print(f"{len(items)} items, {len(done)} cached, {len(todo)} to score, {missing} audio files missing")

    rows = []
    if todo:
        sc = Scorer(cfg)
        for i, it in enumerate(todo):
            hyp = sc.asr(it["wav"])
            rows.append({k: it[k] for k in ["setting", "nfe", "cfg", "ref", "speaker", "gender", "tid", "text"]}
                        | dict(hyp=hyp, cer=cer(it["text"], hyp),
                               sim_heldout=sc.sim(it["wav"], it["heldout_wav"]) if it["heldout_wav"] else np.nan,
                               sim_ref=sc.sim(it["wav"], it["ref_wav"]),
                               utmos=sc.utmos(it["wav"])))
            if i % 100 == 0:
                print(f"[{i+1}/{len(todo)}] {it['setting']} {it['speaker']} {it['tid']} "
                      f"CER={rows[-1]['cer']:.3f} SIM={rows[-1]['sim_ref']:.3f} UTMOS={rows[-1]['utmos']:.2f}",
                      flush=True)

    df = pd.concat([old.drop(columns=["gen_sec", "audio_sec", "rtf"], errors="ignore"), pd.DataFrame(rows)],
                   ignore_index=True)
    timing_csv = res_dir / "timing.csv"
    if timing_csv.exists():
        tm = pd.read_csv(timing_csv, dtype={"speaker": str}).drop_duplicates(KEY, keep="last")
        df = df.merge(tm[KEY + ["gen_sec", "audio_sec", "rtf"]], on=KEY, how="left")
    order = {s["setting"]: i for i, s in enumerate(unique_settings(cfg))} | {"human": 99}
    df = df.sort_values(["setting", "speaker", "tid"], key=lambda c: c.map(order) if c.name == "setting" else c)
    df.to_csv(out_csv, index=False, float_format="%.4f")
    print(f"wrote {out_csv} ({len(df)} rows)")
    sim_calibration(cfg, man, res_dir)


def sim_calibration(cfg, man, res_dir):
    """Put the SIM scale in context: held-out human recording vs each speaker's long ref."""
    out = res_dir / "sim_calibration.csv"
    if out.exists():
        return
    sc = Scorer.__new__(Scorer)  # lightweight: only the SV model is needed
    from transformers import AutoFeatureExtractor, WavLMForXVector
    sc.dev = "cpu"
    sc.fe = AutoFeatureExtractor.from_pretrained(cfg["eval"]["sim_model"])
    sc.sv = WavLMForXVector.from_pretrained(cfg["eval"]["sim_model"]).eval()
    sc._emb = {}
    sub = cfg["_paths"]["subset_dir"]
    rows = []
    for a in man["speakers"]:
        for b in man["speakers"]:
            pair = "same speaker" if a["id"] == b["id"] else (
                "different speaker, same gender" if a["gender"] == b["gender"] else "different gender")
            rows.append(dict(heldout=a["id"], ref=b["id"], pair=pair,
                             sim=sc.sim(sub / a["heldout"]["wav"], sub / b["refs"]["long"]["wav"])))
    cal = pd.DataFrame(rows)
    cal.to_csv(out, index=False, float_format="%.4f")
    print(cal.groupby("pair").sim.agg(["mean", "min", "max", "count"]).round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)
