<!-- SPDX-License-Identifier: MIT -->
# Operator Capture Protocols: Experiments B, C2, and D

Compact operator checklists for Exp B (native 24 kHz single-speaker + HIL audio safety), Exp C2 (multi-speaker speech strata),
and Exp D (multi-frame Latin-square video capture), incorporating verified anti-confounder controls.

## 1. Experiment B -- Native 24 kHz Single-Speaker Audio & Self-Voice Safety

### Pre-Session
- [ ] Run `room_preflight` (`<= 10 min`, `room_preflight.json` + SHA-256) before EVERY session: `speech_rms - noise_floor >= 30 dB`
  at `0.5 m` and `3.0 m`, ALSA AGC/denoise strictly `OFF`, `xrun == 0`, `DC-offset` within bound, voiced-tail `RT60` check, and
  `alsa_drift_guard == kOk`.
- [ ] Confirm `speaker_count == 1`, fixed mic/speaker geometry, uncompressed PCM (`lossy_codec == false`) at native `24000 Hz`
  (or `48000 Hz` with non-`boxcar` resampler), `max_peak_abs < 0.99`, `>= 60` words and `>= 10` minimal pairs.
- [ ] Measure `session_tract_lag_samples` via calibration impulse through the live audio path (`Vocos -> speaker -> room -> mic`)
  and schedule periodic re-calibration (`<= 10 min` or on `kResyncRequired`); file-level gates remain `zero-shift`, per-word
  `log-RMS` is diagnostic-only.
- [ ] Lock splice config (`active_mask_policy`, `phase_align_enabled == true`, `xfade_frames in {0, 1, 2}`; ban `xfade_4` and
  `boxcar`) and HIL blanking (`blanking_window_ms >= playback_to_mic_ms + 80 ms`, daily `100%` `self_voice` probe).

### During Session
- [ ] Pause between words until the `RT60` tail decays to session noise floor (`>= 2-3 s` target) and repeat 3-4 anchor words
  (start/middle/end; drift `|dF0| > 8-10%`, `|dRMS| > 3 dB`, or `|ddur| > 20%` invalidates the entire session).
- [ ] Halt immediately if `self_voice_stdp_leak_frames > 0` or Larsen feedback triggers (`kill_switch <= 100 ms`, manual recovery).

### Post-Session QC
- [ ] Confirm `100%` `self_voice` flag coverage, zero clipped/NaN WAVs, and zero post-filtering/editing of raw WAVs.
- [ ] Run `capture_plan_preflight.py --experiment exp_b` -> must return `PASS`; record canonical `manifest_sha256`.

## 2. Experiment C2 -- Multi-Speaker Speech Corpus (Duration Strata & Controls)

### Pre-Session
- [ ] Run `room_preflight` before EVERY session; lock gain, sample rate, fixed `session_noise_floor_rms`, and unique utterance IDs.
- [ ] Confirm `>= 24` distinct new speakers, all 3 duration strata (`<0.35s`, `0.35..0.55s`, `>0.55s` with quota `> 0`), and all 3
  mandatory controls (`silence`, `noise`, `pure_tone`).
- [ ] Restrict decisive encoders to Apache-2.0 / MIT weights (`DistilHuBERT L2` primary, `HuBERT-base L6` `30-50%` control); strictly
  ban `whisper` and `wavlm`; allow `mHuBERT-147` (`CC-BY-NC-SA-4.0`) ONLY as `reference_only: true` (non-decisive R&D row).

### During Session
- [ ] Counterbalance randomized minimal-pair order across sessions (`50% A->B` / `50% B->A`, seed recorded, members never adjacent)
  and keep carrier phrases lexically disjoint from target pairs; preserve natural `<150 ms` slices without trimming.
- [ ] Enforce `>= 2-3 s` `RT60`-decay pauses and 3-4 anchor words per session; limit reshoots to `<= 1` per utterance and log
  rejections strictly pre-extractor (`stage: "pre_extractor"`). Any failed QC unit invalidates the whole session (no cherry-picking).

### Post-Session QC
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

## 3. Experiment D -- Multi-Frame Video Latin-Square Capture

### Pre-Session
- [ ] Run `exp_d_schedule_generator.py` with frozen `--seed` (`>= 20` objects, `>= 8` clips/object covering all 8
  `(bg, light, distance)` cells and balanced rotations, `>= 2` similar pairs with `>= 15` sessions each across both axes).
- [ ] Lock `schedule_sha256` and confirm `neon_signoff_required: true`.
- [ ] Lock manual camera settings: `auto_exposure_disabled == true`, `manual_exposure_ms <= 30.0`, `awb_locked == true`, manual
  focus locked by distance marker, artificial light only (no window/sunlight).
- [ ] Run pre-flight D: 30 s empty-scene LED `50/60 Hz` flicker check, operator shadow probe (empty scene with/without operator),
  `>= 0.15` free background margin around `manual_bbox`, and `>= 2` backgrounds x `>= 2` lighting x `>= 2` scene positions.

### During Session
- [ ] Follow exact session, day, `morning`/`evening`, and `room_a`/`room_b` order; NEVER film members of the same similar pair in
  adjacent clips or adjacent sessions (`>= 3` days and both rooms); honor `600 s` camera cooldown pauses between sessions.
- [ ] Block hand-in-frame shortcuts: mix `>= 2` entry protocols (hand from different sides, stand without hand, fake empty entry)
  plus clips with the object already resting in scene before recording starts; balance distances/angles inside BOTH train and test.
- [ ] Capture multi-frame clips (`num_frames >= 2`, `fps > 0`) covering `near`/`far`, `rot_0..rot_270`, and `>= 1` partial occlusion.

### Post-Session QC
- [ ] Run `exp_d_capture_validator.py` and `capture_plan_preflight.py --experiment exp_d --check-final-accept`.
- [ ] Verify train/test CCT overlap, zero background-cluster or exposure-vs-class shortcut, `reshoot_count <= 1`, pre-extractor
  reject log only (ban post-hoc `foa_fallback_full` rejection), and explicit Neon sign-off (`neon_signoff_status == "APPROVED"`).
