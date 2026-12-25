# Vocos Model for `VocosRknnBackend`

Prepared on 2026-12-25 for the Smoke Gate (`PR-SMOKE-01`). **Not run on the NPU yet**: everything below was measured on x86.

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
listening test, no NPU timing. Context input needs a new `VocosIoContract` and a decision before Producer A starts speaking (`PR-INT-05`).
