# How much do inference settings matter for zero-shot TTS? An F5-TTS ablation on Seed-TTS test-zh

This repo measures how the three main inference knobs of **F5-TTS** (flow-matching DiT, official `F5TTS_v1_Base` weights) trade quality against speed in **zero-shot Mandarin voice cloning**. The knobs are the number of ODE steps (NFE), classifier-free guidance (CFG) strength, and reference audio length. Everything runs on a laptop (M5 MacBook Air, 24 GB, PyTorch MPS), and the whole study reproduces with one command.

**TL;DR**: on this benchmark, **NFE 16 is a free 2× speed-up.** Its CER is within 0.1 pp of NFE 32 (5.9% vs 6.0%, paired 95% CI of the difference [−0.24, +0.07] pp), with the same speaker similarity. Dropping to NFE 8 gives another 2× but costs measurable quality (CER +1.0 pp, UTMOS −0.30).

<p align="center"><img src="figures/ablation_nfe.png" width="100%"></p>

## Motivation

Flow-matching TTS models generate speech by integrating an ODE, so inference cost is linear in the number of function evaluations (NFE). For deployment the practical questions are:

1. How few steps can we take before intelligibility, speaker similarity or naturalness degrade?
2. Does the default guidance strength matter?
3. How much reference audio does a user need to record?

Papers usually report a single operating point on datacenter GPUs. This study answers these questions with confidence intervals, paired comparisons and a blind listening test.

## Setup

| | |
|---|---|
| Model | F5-TTS `F5TTS_v1_Base` (official checkpoint), Vocos vocoder, sway sampling −1, Euler solver |
| Hardware | Apple M5 MacBook Air (fanless), 24 GB, PyTorch 2.15 MPS. DiT in fp16 (see [note](#a-note-on-fp16-on-mps)) |
| Data | [Seed-TTS eval](https://github.com/BytedanceSpeech/seed-tts-eval) **test-zh** subset: **M = 6 speakers** (3 F / 3 M) × **N = 30 sentences**, fully crossed, so **180 utterances per setting** |
| Settings | NFE ∈ {8, 16, 32} @ CFG 2; CFG ∈ {1, 2, 3} @ NFE 32; reference ≈3 s vs ≈10 s @ NFE 32, CFG 2. Shared points are generated once: **6 settings, 1,080 utterances** |
| Base point | NFE 32, CFG 2, ≈10 s reference (F5-TTS defaults) |

**How the subset is built** ([`scripts/prepare_data.py`](scripts/prepare_data.py)). Every test-zh speaker has three transcribed recordings: one prompt and two ground-truth utterances. For each selected speaker:

- **≈10 s reference**: the prompt and one ground-truth utterance concatenated (9.5–10.3 s), with their transcripts joined.
- **≈3 s reference**: the prompt cropped at a Whisper word boundary near 3 s (2.7–3.1 s). Only speakers whose Whisper transcript of the prompt matches the gold text exactly are eligible, so the cropped transcript is exact.
- **Held-out recording**: the remaining utterance is never shown to the model. Its sentence is one of the 30 targets, which gives (a) a real human recording of the same sentence for the listening test and (b) a fixed target for speaker similarity.
- **Gender** is not in the metadata. It is inferred from median F0 with a wide margin (male < 145 Hz: 104–132 Hz; female > 190 Hz: 207–281 Hz).
- The other 24 target sentences are random test-zh sentences (10–40 characters, no digits or Latin) from other speakers.

**Paired design.** Each (speaker, sentence) pair uses the same random seed in every setting. Differences between settings are therefore paired comparisons with common random numbers, and the CIs on differences are much tighter than the marginal CIs suggest.

**Fair timing.** Generation loops over (speaker, sentence) on the outside and settings on the inside, so all settings share the same thermal state of the fanless laptop. RTF = wall-clock synthesis time (model + vocoder, after warm-up, with `mps.synchronize`) ÷ output duration.

### Metrics

| Metric | Implementation |
|---|---|
| **CER** ↓ | `mlx-whisper` large-v3-turbo (zh). Traditional→simplified (`zhconv`), punctuation and whitespace removed, character edit distance. Mean of per-utterance CER |
| **SIM** ↑ | Cosine similarity of `microsoft/wavlm-base-plus-sv` x-vectors. **SIM (held-out)**: against the speaker's held-out recording, the same target for every setting (primary). **SIM (ref)**: against the conditioning reference actually used (Seed-TTS style) |
| **UTMOS** ↑ | `utmos22_strong` from [tarepan/SpeechMOS](https://github.com/tarepan/SpeechMOS) |
| **RTF** ↓ | see above |

All numbers are means with **95% t-intervals** over the 180 utterances (n = 6 for the human row).

**Reading the SIM scale.** WavLM-base-plus-sv cosines are compressed near 1 and are **not comparable to published Seed-TTS SIM numbers**, which use a WavLM-large ECAPA model. Calibration on the human recordings ([`results/sim_calibration.csv`](results/sim_calibration.csv)):

| Pair (held-out recording vs ≈10 s ref) | mean SIM | range |
|---|---|---|
| same speaker | 0.977 | 0.966–0.991 |
| different speaker, same gender | 0.848 | 0.736–0.942 |
| different gender | 0.628 | 0.502–0.738 |

On this scale, synthesized speech at 0.957 closes about 84% of the gap between a same-gender stranger (0.848) and the true speaker (0.977).

## Results

Full per-utterance data: [`results/metrics.csv`](results/metrics.csv). Per-setting summary: [`results/summary.csv`](results/summary.csv). Paired differences against the base point: [`results/paired_diffs.csv`](results/paired_diffs.csv).

| Setting | CER % ↓ | SIM (held-out) ↑ | SIM (ref) ↑ | UTMOS ↑ | RTF ↓ |
|---|---|---|---|---|---|
| NFE 8, CFG 2, 10 s ref | 7.1 [5.9, 8.3] | 0.944 [0.940, 0.949] | 0.943 [0.938, 0.949] | 2.83 [2.75, 2.92] | **0.68** [0.66, 0.70] |
| NFE 16, CFG 2, 10 s ref | **5.9** [4.9, 7.0] | 0.957 [0.954, 0.960] | 0.956 [0.952, 0.960] | **3.20** [3.14, 3.26] | 1.34 [1.30, 1.38] |
| **NFE 32, CFG 2, 10 s ref** (base) | 6.0 [5.0, 7.1] | 0.957 [0.954, 0.960] | 0.956 [0.952, 0.960] | 3.13 [3.07, 3.20] | 2.68 [2.60, 2.75] |
| NFE 32, CFG 1, 10 s ref | 6.7 [5.5, 7.9] | 0.958 [0.955, 0.961] | 0.956 [0.952, 0.960] | 3.14 [3.07, 3.20] | 2.68 [2.60, 2.75] |
| NFE 32, CFG 3, 10 s ref | 6.2 [5.1, 7.2] | 0.956 [0.953, 0.959] | 0.955 [0.951, 0.959] | 3.09 [3.03, 3.15] | 2.67 [2.60, 2.74] |
| NFE 32, CFG 2, **3 s ref** | 7.2 [6.0, 8.5] | 0.957 [0.955, 0.960] | 0.947 [0.943, 0.951] | 3.09 [3.03, 3.16] | 1.41 [1.38, 1.45] |
| Human (held-out recordings, n = 6) | 4.4 [0, 10.2] | – | 0.977 [0.969, 0.986] | 2.87 [2.48, 3.25] | – |

Paired differences against the base point (same speaker, sentence and seed; 95% CI):

| vs. base (NFE 32, CFG 2, 10 s) | ΔCER (pp) | ΔSIM (held-out) | ΔUTMOS | Speed-up |
|---|---|---|---|---|
| NFE 8 | **+1.04** [+0.33, +1.75] | **−0.013** [−0.017, −0.008] | **−0.30** [−0.38, −0.22] | 3.94× |
| NFE 16 | −0.09 [−0.24, +0.07] | −0.000 [−0.001, +0.000] | **+0.07** [+0.04, +0.09] | 2.00× |
| CFG 1 | **+0.69** [+0.08, +1.29] | +0.001 [−0.001, +0.002] | +0.00 [−0.03, +0.04] | 1.00× |
| CFG 3 | +0.13 [−0.36, +0.61] | −0.001 [−0.002, +0.001] | **−0.04** [−0.07, −0.01] | 1.00× |
| 3 s reference | **+1.22** [+0.41, +2.03] | +0.000 [−0.003, +0.004] | −0.04 [−0.09, +0.01] | 2.10× |

Bold marks differences whose CI excludes 0.

<p align="center"><img src="figures/ablation_cfg.png" width="100%"></p>
<p align="center"><img src="figures/ablation_ref.png" width="100%"></p>

### Conclusions

1. **NFE 16 matches NFE 32 at half the cost.** CER is 5.9% vs 6.0% (paired Δ −0.09 pp, CI [−0.24, +0.07]), SIM is identical (Δ < 0.001), and UTMOS is even slightly higher (+0.07). Runtime is exactly 2.0× lower. On this hardware NFE 16 is the better default.
2. **NFE 8 is where quality starts to break.** CER rises by 1.0 pp (+17% relative), UTMOS drops by 0.30, and speaker similarity drops by 0.013, about 10% of the same-speaker-vs-stranger gap. It is the only setting that runs faster than real time on this laptop (RTF 0.68).
3. **CFG strength is a minor knob, and it is free.** CFG 1 raises CER by 0.7 pp and CFG 3 slightly lowers UTMOS, so the default 2 is a sensible middle. In F5-TTS's formulation `pred + (pred − uncond)·w`, any w > 0 runs both branches, so RTF does not change with CFG strength.
4. **A 3 s reference is enough for voice identity but not for intelligibility.** Similarity to an unseen recording of the speaker is unchanged (Δ +0.000), but CER rises by 1.2 pp. One plausible mechanism: F5-TTS infers output duration from the reference's speaking rate, and the 3 s crops yield 11% shorter outputs (4.34 s vs 4.87 s on average), i.e. faster speech. The short reference also runs 2.1× faster because the attention sequence is shorter. The conditioning-reference SIM (0.947 vs 0.956) would wrongly suggest a similarity loss. That gap is an artifact of embedding a 3 s clip, which is why the held-out SIM is the primary metric.
5. **UTMOS should not be the final judge.** Synthetic speech at NFE 16/32 scores *higher* than the real human recordings (3.13–3.20 vs 2.87). The test-zh recordings are not studio quality, and UTMOS was trained on English. The blind listening test below checks whether the UTMOS ranking agrees with human listeners.

### Listening test

Six sentences (one held-out sentence per speaker) × three versions: **NFE 8**, **NFE 32** and the **human recording**, giving **18 stimuli**. Raters score each stimulus 1–5 for **naturalness** and **speaker similarity** against the speaker's reference. The page is a single self-contained HTML file with embedded, loudness-matched audio. Presentation order is randomized per rater and system labels are hidden. Progress is saved in the browser, and results are exported as CSV.

```bash
python listening_test/build.py            # -> listening_test/dist/listening_test.html (send this file to raters)
# put returned CSVs into listening_test/responses/, then:
python listening_test/aggregate.py        # MOS / SMOS with 95% CI, UTMOS & SIM of the same files, ranking agreement
```

`aggregate.py` reports per-system MOS and SMOS with 95% CIs, the UTMOS and SIM of exactly the same 18 files, whether the system ranking by MOS matches the ranking by UTMOS, and the item-level Spearman correlation between MOS and UTMOS.

> **Status:** the page is built and tested, but no human ratings have been collected yet. Results will be added here once they are in.

### Samples

[`samples/`](samples/) has 8 generated clips (no dataset audio): one female and one male speaker at NFE 8, NFE 32, CFG 1 and 3 s reference.

## Limitations

- **Small subset.** 6 speakers × 30 sentences from one test set (test-zh, read Mandarin). Speaker-level effects (e.g. the 3 s reference hurts the female speakers more: CER 8.4% vs 6.0% for males) rest on 3 speakers per gender and should not be over-read. The 180 utterances per setting are not fully independent, because they share 6 speakers and 30 sentences, so the CIs are somewhat optimistic.
- **ASR-based CER** includes Whisper errors. Even the human recordings get 4.4% CER (n = 6). Numbers are relative, not absolute intelligibility.
- **SIM model.** WavLM-base-plus-sv was specified for this study. Its scale is compressed (see the calibration above) and not comparable to the Seed-TTS SIM-o protocol.
- **UTMOS** was trained on English data and favors clean synthetic audio over real recordings, see conclusion 5.
- **Reference construction.** The ≈10 s reference concatenates two utterances with a 0.25 s pause. The ≈3 s reference is a mid-sentence crop. Neither is a natural single recording of that length.
- **One seed per pair, Euler solver, sway sampling −1.** Other solvers or sampling schedules may shift the NFE trade-off.
- **Hardware-specific RTF.** Absolute RTF is for an M5 MacBook Air with the DiT in fp16 (F5-TTS reports RTF ≈ 0.15 on an RTX 3090). Speed-up *ratios* are the transferable part.
- **The listening test** has no ratings yet (see above).

### A note on fp16 on MPS

On this PyTorch 2.15 MPS build, fp32 matmul ran at 0.8 TFLOPS vs 10.9 TFLOPS in fp16. With an fp32 DiT, one NFE 32 utterance took ~48 s. The DiT is therefore run in **fp16**, which is what F5-TTS itself does on CUDA GPUs. The mel frontend and the Vocos vocoder stay in fp32. This gave a 2.5× speed-up, and fp16 outputs transcribe correctly. All 1,080 utterances use the same precision. `model.dtype` in the config switches it back to fp32. Attention dominates the remaining time: MPS `scaled_dot_product_attention` was much slower on real activations than on random inputs of the same shape (~25 ms vs ~2 ms per call).

## Reproduce

Requires Apple Silicon (MPS for F5-TTS, MLX for Whisper), Python 3.11 and ffmpeg. About 3 h of generation plus 20 min of evaluation on an M5 Air.

```bash
conda create -n f5eval python=3.11 -y && conda activate f5eval
pip install -r requirements.txt
python scripts/run_all.py --config configs/default.yaml
```

`run_all.py` downloads test-zh from the Hugging Face mirror [`hhqx/seedtts_testset`](https://huggingface.co/datasets/hhqx/seedtts_testset), selects the subset, generates audio (existing files are skipped), scores every utterance (cached rows are reused), and writes the summaries, figures, listening test page and samples. Each stage can also be run on its own:

```
scripts/prepare_data.py    subset selection -> data/subset/manifest.json
scripts/generate.py        F5-TTS synthesis + timing -> outputs/wavs/, results/timing.csv
scripts/evaluate.py        CER / SIM / UTMOS -> results/metrics.csv, results/sim_calibration.csv
scripts/summarize.py       results/summary.csv, results/paired_diffs.csv
scripts/plot.py            figures/ablation_{nfe,cfg,ref}.png
listening_test/build.py    listening_test/dist/listening_test.html
listening_test/aggregate.py
```

Dataset audio, generated audio, the built listening test (which embeds dataset audio) and model weights are gitignored. The selected subset is fully determined by `seed` in [`configs/default.yaml`](configs/default.yaml), and [`results/metrics.csv`](results/metrics.csv) lists every speaker and sentence ID.

## Acknowledgements

[F5-TTS](https://github.com/SWivid/F5-TTS), [Seed-TTS eval](https://github.com/BytedanceSpeech/seed-tts-eval), [Whisper](https://github.com/openai/whisper) / [mlx-whisper](https://github.com/ml-explore/mlx-examples), [WavLM](https://huggingface.co/microsoft/wavlm-base-plus-sv), [UTMOS / SpeechMOS](https://github.com/tarepan/SpeechMOS). The code in this repo is MIT-licensed. The dataset and model weights keep their own licenses.
