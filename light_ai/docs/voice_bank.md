<!-- SPDX-License-Identifier: MIT -->
# VLB1 Voice Latent Bank Builder

Offline toolchain for building and validating Producer A textless voice latent banks (`VLB1`) consumed by
`light_ai::audio::VoiceLatentBank` (`include/audio/voice_latent_bank.hpp`, `src/audio/voice_latent_bank.cpp`).

Audio slots contain **non-verbal vocalizations only** (no text, transcripts, or phrases on this path).

## Scripts

- `scripts/voice_bank/build_vlb1.py` -- strict manifest + WAV validator, Vocos 24 kHz log-mel extractor,
  and deterministic atomic `VLB1` writer (requires Python 3.9+ and `numpy`).
- `scripts/voice_bank/inspect_vlb1.py` -- full binary validator (matching `VoiceLatentBank::load_from_memory`)
  and slot table printer (Python 3.9+ standard library only).
- `scripts/voice_bank/test_voice_bank.py` -- self-contained test suite generating synthetic WAVs in temporary
  directories.

## Usage

Build a bank and companion JSON card:

```bash
python3 scripts/voice_bank/build_vlb1.py manifest.json -o aurora.vlb1 --created-epoch 1767225600
```

Options:
- `-o, --output PATH`: output `.vlb1` path (fails if it already exists unless `--force` is given).
- `--card PATH`: companion JSON card path (default: `<output>.card.json` or `.vlb1` replaced by `.card.json`).
- `--created-epoch INT`: uint64 Unix timestamp written to `header.created_epoch_s`
  (default `0` for byte-identical deterministic rebuilds).
- `--force`: allow overwriting existing output and card files.

Validate and inspect a bank:

```bash
python3 scripts/voice_bank/inspect_vlb1.py aurora.vlb1
python3 scripts/voice_bank/inspect_vlb1.py aurora.vlb1 --strict-coverage --json
```

Run the test suite:

```bash
python3 -I scripts/voice_bank/test_voice_bank.py
```

## Manifest Format

The manifest is a UTF-8 JSON array of 16 to 64 slot objects in slot-ID order (`0 .. slot_count - 1`).
Duplicate JSON keys, non-standard JSON constants (`NaN`, `Infinity`), missing fields, and any unknown fields
(including `text`, `transcript`, `phrase`) are rejected.

Each slot object requires exactly these six fields:

| Field | Type / Domain | Binary mapping |
|---|---|---|
| `wav` | Relative POSIX path inside manifest directory (no `..`, no symlinks, no backslashes) | Decoded to FP16 Mel frames |
| `tone` | `"calm"`, `"warm"`, `"curious"`, `"cautious"`, `"sleepy"` | `tone_tag` `0..4` |
| `scene` | `"any"` or integer `0..254` | `scene_tag` `0xFF` or `0..254` |
| `directives` | Non-empty unique list of `"respond"`, `"initiate"` | `directive_mask` bits `1<<1`, `1<<2` |
| `gain` | Finite number in `[0.0, 1.0]` | `base_gain_q15 = round(gain * 32767)` |
| `base_score` | Finite number in `[-1.0, 1.0]` | `base_score` (`float32`) |

Coverage requirements across the bank:
- Total slots: `16..64`.
- At least 3 slots for every tone (`calm`, `warm`, `curious`, `cautious`, `sleepy`).
- At least 1 `respond` slot and at least 1 `initiate` slot for every tone.

### Example Manifest Entry

```json
[
  {
    "wav": "clips/calm_00.wav",
    "tone": "calm",
    "scene": "any",
    "directives": ["respond", "initiate"],
    "gain": 0.85,
    "base_score": 0.10
  }
]
```

## WAV and Signal Quality Rules

Each WAV file must satisfy all rules without automatic resampling or conversion:
- Uncompressed PCM, 24000 Hz, mono (1 channel), 16-bit signed little-endian.
- Duration strictly in `0.1 .. 2.0` seconds (`2400 .. 48000` samples, yielding `10 .. 188` Mel frames `<= 512`).
- No clipping: fewer than 3 consecutive samples at int16 limits (`-32768` or `+32767`).
- RMS of `samples / 32768.0` at least `0.003` (and `<= 1.0`); stored in `energy_norm`.
- Absolute DC offset `|mean(samples / 32768.0)| <= 0.01`.

## Vocos 24 kHz Mel Transform

- Normalization: `x = pcm_int16 / 32768.0`
- Edge padding: reflect padding by `512` samples on both sides
- Framing: periodic Hann window of length `1024`, hop `256`, frame count `N // 256 + 1`
- Spectrum: STFT magnitude (`power = 1`, `513` bins)
- Filterbank: `100` triangular HTK Mel bands over `0 .. 12000 Hz`, unnormalized (`norm = None`)
- Compression: `ln(max(mel, 1e-7))`
- Storage: little-endian IEEE-754 `float16`, row-major `[frame][bin]` (`100` bins per frame)

## Binary Layout (`VLB1`, Little-Endian)

1. `LatentBankHeader` (64 bytes, `alignas(8)`):
   - `magic = 0x564C4231`, `version = 1`, `endian_marker = 0x1234`, `mel_bins = 100`, `max_frames = 512`
   - `flags = 0` (plasticity section omitted at build time; learned at runtime by the organism)
   - `crc32c_payload`: Castagnoli CRC-32C (`0x82F63B78`) over all bytes after the 64-byte header
   - `crc32c_header` (offset 52): Castagnoli CRC-32C over header bytes `0..51`
   - All reserved header fields zeroed
2. `LatentSlotMeta[slot_count]` (64 bytes each):
   - `topic_hash = 0`, sequential `slot_id = 0..slot_count-1`, contiguous `mel_offset_frames`
   - `flags = 1` (`kSlotFlagActive`), `reserved[32] = 0`
3. Mel pool (`total_mel_frames * 100 * 2` bytes): finite IEEE-754 `float16` values.
4. Optional `LatentSlotPlasticity[slot_count]` (40 bytes each, only when `flags & 1 != 0`;
   validated by `inspect_vlb1.py`, not emitted by `build_vlb1.py`).

## Companion JSON Card

Written atomically alongside the `.vlb1` file using temp file + `fsync` + rename. Contains:
- `bank_sha256`, `bank_bytes`, `created_epoch_s`, CRCs, transform parameters, slot/directive counts per tone
- Per-slot `wav_sha256` and numeric/tag metadata (no file paths and no personal names)
