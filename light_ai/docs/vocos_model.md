# Vocos Model for `VocosRknnBackend`

Prepared on 2026-12-25 for the Smoke Gate (`PR-SMOKE-01`). The one-frame model
passed the NPU check on 2026-12-25, see [below](#npu-check-of-the-one-frame-model). All other numbers were measured on x86.

## Source and Conversion

- Weights: [`charactr/vocos-mel-24khz`](https://huggingface.co/charactr/vocos-mel-24khz), MIT, revision `0feb3fdd`,
  `pytorch_model.bin` SHA-256 `97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a`.
- 24 kHz, 100 mel bins, `n_fft=1024`, hop `256`: the same values as `VoiceLatentBank` and `VocosIstft`.
- Exported part: backbone and `head.out`, before `exp` and iSTFT. Input `[1, 100, 1]`; output `[1, 1026, 1]`, 513 log-magnitude bins,
  then 513 phase bins (`PackedSingleTensor`). ONNX opset 17.
- Converter: `rknn-toolkit2 2.5.0`, `rk3588`, `float16`, `optimization_level=3`, no quantization.
- Result: `vocos_mel24k_t1_fp16_rk3588.rknn`, 27.7 MB, SHA-256
  `b73ea15649d2c9f14e07aab8f3310164d1e2ddad1d90d351210cf179cd78f88d`. It belongs in `misc/`
  with a `.sha256` file next to it; both are ignored by Git.
- Simulator against ONNX, 21 speech frames: largest log-magnitude difference `0.030`, phase `0.021`, all values finite.

## NPU Check of the One-Frame Model

`tools/vocos_npu_smoke`, commit `4145ec6`, 2026-12-25, `RKNN_NPU_CORE_2`, RKNPU driver 0.9.8, A55 cores, bridge stopped, settled at 40 C.
Three repeats of 3 cycles with 1000 frames, all **PASS**: 0 errors, 0 non-finite samples, `dmesg` clean. Limit: `p99` 10.67 ms.

| Repeat | NPU `p50`/`p99`/max | NPU + iSTFT `p50`/`p99`/max |
|---|---|---|
| 1 | `2.802`/`2.855`/`2.960 ms` | `2.960`/`3.008`/`3.124 ms` |
| 2 | `2.842`/`2.858`/`4.127 ms` | `2.993`/`3.009`/`4.277 ms` |
| 3 | `2.843`/`2.859`/`2.979 ms` | `2.993`/`3.010`/`3.156 ms` |

Load takes 76-93 ms, unload 23 ms. From the second cycle on about 27 MB of RSS and CMA stay allocated after unload; the third cycle adds
nothing. Audio quality is not checked by this tool.

## One Frame per Call Is Not Enough for Speech

The current contract sends one mel frame per call, but Vocos convolves over neighbouring frames. One 6 s speech sample (563 frames),
synthesized with the same math as `VocosIstft`; the last column is the mean spectrum difference from whole-phrase synthesis:

| Frames sent (past / future) | PESQ-WB | Extra latency | Spectrum difference |
|---|---|---|---|
| Whole phrase | 3.22 | - | 0 dB |
| 0 / 0 (current contract) | 1.27 | 0 ms | 7.07 dB |
| 2 / 2 | 2.12 | 21 ms | 3.65 dB |
| 4 / 4 | 2.37 | 43 ms | 3.25 dB |
| 8 / 8 | 2.68 | 85 ms | 2.38 dB |
| 16 / 0 | 1.21 | 0 ms | 5.37 dB |
| 16 / 2 | 2.49 | 21 ms | 3.27 dB |
| 16 / 4 | 2.58 | 43 ms | 2.83 dB |

The latency column applies to live input. `VoiceLatentBank` holds whole phrases in memory, so future frames are already available there.

The one-frame model is suitable for checking load, speed and unload on the NPU, not for speech. Limits: one speaker, one sample, no
listening test. Context input needs a new `VocosIoContract` and a decision before Producer A starts speaking (`PR-INT-05`).

## Full Context Gives Whole-Phrase Quality

Measured on x86 on 2026-12-25, eight LibriTTS-R speakers (one phrase each, 3.3-6.2 s, English), same PESQ-WB method, reference is the
original recording, edge frames repeated at both ends of a phrase:

| Frames sent (past / future) | Mean PESQ-WB | Lowest | Highest |
|---|---|---|---|
| Whole phrase | 3.62 | 2.95 | 4.09 |
| 0 / 0 | 1.23 | 1.12 | 1.32 |
| 4 / 4 | 1.93 | 1.49 | 2.40 |
| 8 / 8 | 2.52 | 2.00 | 3.18 |
| 16 / 4 | 2.48 | 1.74 | 3.06 |
| 16 / 8 | 2.92 | 2.39 | 3.52 |
| 12 / 12 | 3.06 | 2.66 | 3.42 |
| 27 / 27 | 3.64 | 3.07 | 4.09 |

27 frames per side is the whole receptive field of the network (nine convolutions of width 7), so the result matches whole-phrase
synthesis (largest output difference `0.0002`). One call can return `N` frames for `54 + N` input frames, which spreads the cost of the
context. Converted with the same toolkit and settings, input `[1, 100, 54 + N]`, output `[1, 1026, N]`:

| `N` | Input frames per output frame | Audio per call | Simulator vs PyTorch (log-magnitude / phase) | SHA-256 |
|---|---|---|---|---|
| 8 | 7.8 | 85 ms | 0.015 / 0.083 | `d16aad7f2f0f744d3c8dead40137ddb8095512f602b8324d219e95e4f6d41379` |
| 16 | 4.4 | 171 ms | 0.020 / 0.111 | `ccfcf4ec91ae0f02da063c7abd066f2037968c19d9d7ba714f861bb9d0a30f2b` |
| 32 | 2.7 | 341 ms | 0.020 / 0.111 | `a0cf5efe1e5ccf0c9d0228806490633e643356ea0ddd067407719985b979005d` |

The converted files, per-voice table, scripts and listening sample are in the [project Drive folder](https://drive.google.com/drive/folders/1-eCPlkOrRhfju9bXXla926b6dN-EaQL1) (owner access).
These files do not fit the one-frame contract of `4145ec6`; `PR-VOCOS-01` adds the window contract.

Measured on the board on 2026-12-25 (`RKNN_NPU_CORE_2`, FP32 input through `rknn_inputs_set`, A55 cores, bridge stopped, 39-40 C), three
repeats of 1000 calls each, 0 non-finite values, `dmesg` clean. Differences are against PyTorch on six windows of real speech:

| `N` | `p50` per call | Highest `p99` | Max | Audio time / `p99` | Largest log-magnitude / phase difference | RMS difference |
|---|---|---|---|---|---|---|
| 8 | 4.67-4.73 ms | 4.75 ms | 6.03 ms | 18x | 0.054 / 0.470 | 0.070 |
| 16 | 5.06-5.11 ms | 5.14 ms | 6.45 ms | 33x | 0.101 / 0.586 | 0.082 |
| 32 | 6.13-6.20 ms | 6.23 ms | 7.35 ms | 55x | 0.105 / 0.754 | 0.081 |

Random noise with the RMS of `N = 16` added to the PyTorch output lowers the mean PESQ-WB from 3.62 to 3.57 (x86, same eight voices).
`N = 16` is chosen for `PR-VOCOS-01`: almost the cost of 8, and less audio is discarded on barge-in than with 32.
No listening test and no Russian speech yet.

### Service code with the window model

`PR-VOCOS-01` (`118bb4c`), `tools/vocos_npu_smoke` with the `N = 16` model, 2026-12-25: `RKNN_NPU_CORE_2`, zero-copy buffers, A55 cores,
bridge stopped, 39.8 C, three repeats of 3 x 1000 calls. Limit: `p99` of one NPU call plus iSTFT of its first hop `<= 10.67 ms`.

| Repeat | NPU `p50` / `p99` / max | NPU + iSTFT `p50` / `p99` / max | NPU `p99` per frame | Errors / non-finite |
|---|---|---|---|---|
| 1 | 5.11 / 5.16 / 5.95 ms | 5.26 / 5.31 / 6.10 ms | 0.323 ms | 0 / 0 |
| 2 | 5.13 / 5.17 / 6.46 ms | 5.28 / 5.32 / 6.61 ms | 0.323 ms | 0 / 0 |
| 3 | 5.12 / 5.17 / 6.35 ms | 5.27 / 5.33 / 6.50 ms | 0.323 ms | 0 / 0 |

Verdict PASS. Load 78-99 ms, unload 23-24 ms. After the second load about 27 MB of CMA stays in use and does not grow, as with the
one-frame model. The inputs are random, so this run says nothing about sound quality.
