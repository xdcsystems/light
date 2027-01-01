<!-- SPDX-License-Identifier: MIT -->
# Operator Protocols: Experiments B, C2, and D (Day-0 T7)

Compact operator checklists for Exp B (24 kHz single-speaker corpus + hardware acoustic loop preflight), Exp C2 (multi-speaker
speech corpus from public/internet MSWC-RU / Common Voice Russian, 0 live people), and Exp D (short multi-frame internet video
clips via CoolPi `VisionFoaLoop` + INT8), incorporating verified anti-confounder controls (Owner Directive 2027-01-01).

## 1. Experiment B -- 24 kHz Single-Speaker Audio & Hardware Acoustic Loop Preflight

### Pre-Run & Hardware Acoustic Loop Preflight
- [ ] Verify hardware `room_preflight` (`<= 10 min`, `room_preflight.json` + SHA-256) PASS: `speech_rms - noise_floor >= 30 dB`
  at `0.5 m` and `3.0 m`, ALSA AGC/denoise strictly `OFF`, `xrun == 0`, `DC-offset` within bound, voiced-tail `RT60` check, and
  `alsa_drift_guard == kOk`.
- [ ] Source corpus: public/studio single-speaker Russian speech corpus (`speaker_count == 1`; live owner voice recording is
  optional), uncompressed PCM (`lossy_codec == false`) at native `24000 Hz` (or `48000 Hz` with non-`boxcar` resampler),
  `max_peak_abs < 0.99`, `>= 60` words and `>= 10` minimal pairs.
- [ ] Verify `session_tract_lag_samples` via calibration impulse through the live audio path (`Vocos -> speaker -> room -> mic`)
  and periodic re-calibration (`<= 10 min` or on `kResyncRequired`); file-level gates remain `zero-shift`, per-word `log-RMS` is
  diagnostic-only.
- [ ] Lock splice config (`active_mask_policy`, `phase_align_enabled == true`, `xfade_frames in {0, 1, 2}`; ban `xfade_4` and
  `boxcar`) and HIL blanking (`blanking_window_ms >= playback_to_mic_ms + 80 ms`, daily `100%` `self_voice` probe).

### During Run & HIL Safety
- [ ] If running an optional live acoustic playback/recording session, keep `>= 2-3 s` `RT60`-decay pauses and 3-4 anchor words
  (start/middle/end; drift `|dF0| > 8-10%`, `|dRMS| > 3 dB`, or `|ddur| > 20%` invalidates the live session).
- [ ] Halt immediately if `self_voice_stdp_leak_frames > 0` or Larsen feedback triggers (`kill_switch <= 100 ms`, manual recovery).

### Post-Run QC
- [ ] Confirm `100%` `self_voice` flag coverage, zero clipped/NaN WAVs, and zero post-filtering/editing of raw WAVs.
- [ ] Run `capture_plan_preflight.py --experiment exp_b` -> must return `PASS`; record canonical `manifest_sha256`.

## 2. Experiment C2 -- Multi-Speaker Speech Corpus (Public Internet Corpus, 0 Live People)

### Pre-Run & Corpus Selection
- [ ] Source corpus: offline public/internet Russian speech corpus (`MSWC-RU` `CC-BY-4.0` with attribution / `Common Voice Russian`
  `CC0-1.0`, `license_spdx` recorded, **0 live people recruited in the room**), local NVMe 16 kHz mono PCM16 WAVs with unique utterance IDs.
- [ ] Confirm `>= 24` distinct held-out speakers (`>= 26` unique speakers total), `>= 768` held-out utterances, all 3 duration
  strata (`<0.35s`, `0.35..0.55s`, `>0.55s` with quota `> 0`), and all 3 mandatory controls (`silence`, `noise`, `pure_tone`).
- [ ] Restrict decisive encoders to Apache-2.0 / MIT weights (`DistilHuBERT L2` primary, `HuBERT-base L6` `30-50%` control);
  strictly ban `whisper` and `wavlm`; allow `mHuBERT-147` (`CC-BY-NC-SA-4.0`) ONLY as `reference_only: true` (non-decisive).

### Packing & Anti-Shortcut Controls
- [ ] Counterbalance randomized minimal-pair order across splits (`50% A->B` / `50% B->A`, seed recorded, members never adjacent)
  and keep carrier phrases lexically disjoint from target pairs; preserve natural `<150 ms` slices without trimming.
- [ ] Log any rejected corpus clips strictly pre-extractor (`stage: "pre_extractor"`, `reshoot_count <= 1`); zero cherry-picking
  after feature extraction and zero duplicate `utt_id` or PCM SHA-256 across splits.

### Post-Run QC
- [ ] Confirm zero duplicate utterance IDs, zero post-filtering on raw WAVs, order-effect regression negative, all 3 strata &
  controls present; run `capture_plan_preflight.py --experiment exp_c2` -> `PASS` and lock `manifest_sha256`.

### C2 Bench Contract (`speech_00c2_hearing_bench.py`)
- PASS / PARTIAL / KILL is decided only on the pre-registered `--primary-geometry` (default `5x256/24`); the other geometries are
  diagnostic rows. A shuffled-label leak in any decisive row still makes the run `INVALID`.
- `5x256/24` = `5x_onset_vad`: 10 ms energy VAD on the WAV (`--wav-root`; active when `RMS >= 0.08 * max`, `+-10 ms` pad) mapped
  onto the feature frames, uniform 5-split of that region from the onset, codes weighted `[0.35, 0.25, 0.15, 0.15, 0.10]`.
  Flat energy or fewer than 5 active frames: uniform 5-split of all frames. Without `--wav-root` the VAD uses the feature RMS
  (`vad_source: feature_rms_proxy`, not validated; do not use for T7). This is a reimplementation: frames are cropped after the
  encoder, and bit parity with the Colab Stage 21 run has not been checked.
- Feature JSON `_meta` must match the encoder registry: `layer_idx`, `model_rev` (currently the literal `pinned`) and
  `sample_rate_hz: 16000`. A missing or rejected `mhubert_147` reference file only marks its row `SKIPPED` / `INVALID`.

### MSWC-ru 30-Word Pilot (offline)
- Input: 16 kHz mono PCM16 WAV tree `<gender>/<speaker>/<session>/<word>/<utt>.wav` (or `--candidates-csv`), exactly 30 words,
  `>= 24` heldout speakers, `>= 768` heldout utterances, all 3 duration strata, unique `utt_id` = feature JSON key.
- MSWC ships fixed 1 s Opus clips: convert and trim them to the spoken word first, or the duration strata gate fails. Extract
  features from those same trimmed WAVs.
- Silence, white-noise and pure-tone controls are generated next to the manifest; the bench does not score them yet.

```bash
python3 -I scripts/run_mswc_ru_30w_pilot.py --wav-dir <nvme>/wav --ssl-features-dir <nvme>/feats --output-dir <nvme>/pilot
```

## 3. Experiment D -- Multi-Frame Internet Video Clips (`72/16` Vision SDR Gate)

### Pre-Run & Clip Sourcing (Owner Directive 2027-01-01)
- [ ] Physical 2-room tabletop Latin-square filming (`20` physical objects, `600 s` camera cooldown, `room_a`/`room_b` staging)
  is **superseded** by **short multi-frame internet video clips** processed through CoolPi `VisionFoaLoop` + INT8 detector
  (aligned with `Aurora_PostDay0_Training_and_Teacher_Design_Notes` Sections 2-3 and 6).
- [ ] Hardware `/dev/video20` readiness is validated separately by `collect_day0_t7_preflight.py --mode camera-preflight`
  (hardware check only; an Exp D PASS on internet clips does not measure live-camera accuracy)
  (`auto_exposure_disabled == true`, `manual_exposure_ms <= 30.0`, `awb_locked == true`, `focus_locked == true`).
- [ ] Curate `>= 20` object classes (`>= 12` COCO incl. `cls%64` collision pairs, `>= 4` intra-class similar pairs, `>= 4`
  `non_coco` objects), `>= 8` independent multi-frame clips/object (`num_frames >= 2`, `fps > 0`), with `>= 0.15` free
  background margin around `manual_bbox` and diverse backgrounds, lighting, scales (`0.5x`/`1.5x`), `center`/`corner` views,
  rotations, and `>= 1` partial occlusion in BOTH train and eval splits.

### Split & Anti-Shortcut Controls
- [ ] Enforce strict clip/source/channel disjointness (`session_id` = distinct source video/channel/upload) between `train`
  (60%) and `eval` (40%), with `>= 15` distinct source sessions per intra-class similar-pair member (`>= 40` independent eval
  probes/pair) and zero `clip_id` or `(object_id, session_id)` overlap.
- [ ] Extract `p4_vec_*` and `foa_bbox` strictly on CoolPi via C++ `VisionFoaLoop` + INT8 detector; store raw clips locally on
  NVMe only.

### Post-Run QC
- [ ] Run `exp_d_capture_validator.py` and `capture_plan_preflight.py --experiment exp_d --check-final-accept`
  (after the follow-up script PR adds `internet_clips` support; never fabricate `exposure_ms`).
- [ ] Verify zero background-cluster or exposure-vs-class shortcut (`p4_vec_bg` control, `shuffled-label Top-1 <= 0.10`),
  pre-extractor reject log only (ban post-hoc `foa_fallback_full` rejection, `reshoot_count <= 1`), and explicit Neon sign-off
  (`neon_signoff_status == "APPROVED"`).
