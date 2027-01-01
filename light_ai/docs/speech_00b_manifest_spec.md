<!-- SPDX-License-Identifier: MIT -->
# PR-SPEECH-00b: Experiment B Manifest, Audio Source & Unit-Slicing Specification

## 1. Audio Source Requirements
- **Format:** Uncompressed 24 kHz, mono, 16-bit signed little-endian PCM WAV (`SAMPLE_RATE_HZ =
  24000`, `HOP_LENGTH = 256`, `MEL_BINS = 100`; native 24 kHz or 48 kHz non-`boxcar` resampler
  only -- `16 -> 24 kHz` upsampling is a recorded dead end).
- **Corpus:** Public/studio single-speaker Russian speech corpus (single speaker, clean studio or
  public single-speaker recordings, no clipping, finite samples; live owner voice recording is
  optional; hardware acoustic loop preflight is documented in `docs/capture_protocols_b_c2_d.md`).
- **Minimum size:** At least `10` distinct target words (`MIN_WORDS = 10`), plus donor word
  recordings from the same speaker so every target word contains at least one **cross-file donor
  seam**.
- **Path containment:** All `ref_wav` and `source_wav` paths MUST be relative paths inside the
  manifest directory (no `..` traversal or symlinks escaping the root).

## 2. Mel-100 Unit-Slicing & Halo Margin Rules
Units are sliced in Vocos log-mel frame coordinates (`[start_frame, end_frame)`, half-open) computed
via `scripts/voice_bank/build_vlb1.py::compute_vocos_log_mel`:
1. **Cross-file donor requirement (Entry 104 B1):**
   - Every word MUST contain at least 2 units and at least 1 adjacent pair `(units[i-1], units[i])`
     where `units[i-1].source_wav.resolve() != units[i].source_wav.resolve()`.
   - Donor status is derived strictly from resolved `source_wav` paths (any JSON `is_donor` boolean
     is ignored).
   - A donor must be another recording: a unit whose WAV has the same PCM as the unit next to it, under
     another file name, is rejected.
   - Two words must not share a donor seam (the same two recordings cut at the same frames): it is one
     measurement and must not count twice, within one word either. A word may consist of units from
     other words only, as long as its donor seams are new. Do not cut near-duplicates (seams moved by a
     frame or two): the benchmark cannot detect them.
   - The F0 jump counts only when it was measured in at least half of the words (voiced sound on both
     sides of a donor seam). With fewer words the F0 jump is not reported and `PASS` is impossible;
     `KILL` is still possible by `r_mel` or PESQ. Choose voiced seams.
   - Every word needs its own reference recording: the same PCM under two word entries is rejected.
     Copies are found by exact PCM only; a copy with another gain or trimming is not detected.
2. **Duration preservation & halo margins (Entry 104 B2):**
   - Total concatenated frame count `sum(u.end_frame - u.start_frame)` should match
     `ref_mel.shape[0]` so `equal_only` PESQ-WB evaluates 100% of words.
   - To support duration-preserving `xfade_4` (`left_half = 2`, `right_half = 2`) without shortening
     the word:
     - First unit (`idx == 0`): `end_frame + 2 <= src_mel.shape[0]` and `end_frame - start_frame >=
       2`.
     - Interior units (`0 < idx < len(units) - 1`): `start_frame >= 2`, `end_frame + 2 <=
       src_mel.shape[0]`, and `end_frame - start_frame >= 4`.
     - Last unit (`idx == len(units) - 1`): `start_frame >= 2` and `end_frame - start_frame >= 2`.
3. **Recommended slicing workflow:**
   - Extract Mel-100 frames for all word WAVs using `build_vlb1.py::compute_vocos_log_mel`.
   - Choose phone/diphone boundary frames at low-energy or steady-state vowel transitions (e.g., via
     forced alignment or manual Praat/TextGrid boundaries converted by `frame = round(t_sec * 24000
     / 256)`).
   - Replace at least one target unit with a matching-phone unit sliced from a different word WAV
     (`donor_wav != ref_wav`), keeping the 2-frame halo margin available in the donor WAV.

4. **How to read `r_mel`:** it compares the jump between the two frames at the seam with the median
   jump inside units. A cross-fade spreads the jump over its window, so the same seam gives a much
   smaller `r_mel` in `xfade_4` than in `hard_concat`: it is the step the vocoder sees, not the
   difference between the two recordings.

## 3. JSON Manifest Schema & Example
```json
{
  "words": [
    {
      "word_id": "ru_mama_01",
      "ref_wav": "wavs/mama.wav",
      "units": [
        { "source_wav": "wavs/mama.wav", "start_frame": 0, "end_frame": 18 },
        { "source_wav": "wavs/papa.wav", "start_frame": 14, "end_frame": 34 }
      ]
    }
  ]
}
```

## 4. Verification & Self-Check
- Run unit tests: `python3 -I light_ai/scripts/test_speech_00b_vocos_concat_bench.py`
- Run real-path positive/negative/invalid self-check (no ONNX weights needed):
  `python3 light_ai/scripts/speech_00b_vocos_concat_bench.py --self-check`
- Full Experiment B run records `manifest_sha256`, per-word `wav_sha256`, `whole_ref_valid`, and
  donor-only vs. self-seam metrics.
