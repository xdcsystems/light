# Third-Party Licenses and Compliance Matrix

`light_ai` is licensed under the [MIT License](LICENSE). Because the Bio-AI architecture
integrates first-party MIT code, vendored open-source headers, isolated LGPLv3/GPLv3
components, proprietary RK3588 system drivers, and optional research/commercial model weights,
each layer enforces a strict licensing boundary audited by `scripts/audit_licenses.sh` and
`scripts/rules_lint.sh`.

## 1. License Isolation Matrix

| Component / Layer | License | Tracked in Git | Contour & Mandatory Rule |
|---|---|---|---|
| `light_ai` first-party (`include/`, `src/`, `modules/telemetry/`, `modules/ts_fanout/`, `modules/curiosity/`, `modules/seed_evolve/` (planned), `tests/`, `scripts/`, `tools/`) | **MIT** | Yes | Root [LICENSE](LICENSE); strict `-Werror`, 2-pass `clang-tidy`, `rules_lint.sh` (`U7 no-cyrillic`) |
| `externals/biocore/{CMakeLists.txt,include/biocore/*.hpp,src/*.cpp}` | **MIT** (`SPDX-License-Identifier: MIT`) | Yes | First-party MIT BioCore contour (`LIGHT_AI_WARN_FLAGS`, non-`SYSTEM` `PUBLIC` include, 2-pass `clang-tidy`) |
| `externals/biocore/third_party/bioneuroncore/*` (upstream `BioNeuronCore` + `evolution/orchestrator_evolution.cpp`) + `seed_genome.bion` | **Source-Available Non-Commercial / R&D** (Vitaly A. Feshin, MindCopy) | **No** (out-of-tree `-DBIOCORE_UPSTREAM_DIR=...` or private submodule) | Root MIT does not apply. Compiled with `-Wno-error`, `PRIVATE SYSTEM` includes, excluded from `clang-tidy`. `evolution/` restricted solely to `EXCLUDE_FROM_ALL` `modules/seed_evolve/` (planned; `no-evolution-leak`). Commercial use requires separate written agreement (Stage 5) |
| `kernels/*.{cl,clh}` (clean-room OpenCL 3.0 kernels) | **MIT** | Yes | Clean-room first-party OpenCL C 3.0 kernels (`#pragma OPENCL FP_CONTRACT OFF`, `U7 no-cyrillic`) |
| `externals/inih` (`ini.c`, `ini.h`) | **BSD-3-Clause** | Yes | Retain Ben Hoyt copyright notice ([`externals/inih/LICENSE.txt`](externals/inih/LICENSE.txt)); local `.clang-tidy` `Checks: '-*'` |
| `externals/opencl_headers` (`CL/*.h`) | **Apache-2.0** (The Khronos Group Inc.) | Yes | The Khronos Group Inc. OpenCL-Headers ([`externals/opencl_headers/LICENSE`](externals/opencl_headers/LICENSE)); `SYSTEM` include, local `.clang-tidy` `Checks: '-*'` |
| `include/core/glyph_font_table.hpp` (DejaVu Sans 2.37 bitmap data) | **Bitstream Vera + DejaVu (Public Domain)** | Yes (legacy until Stage 3 removal) | Retain [`externals/fonts/DejaVu-LICENSE`](externals/fonts/DejaVu-LICENSE) |
| `ffmpeg-rockchip` (`/opt/light_ai/deps`) | **LGPL-3.0** | No (built via `scripts/build_deps_opt.sh`) | Built strictly with `--enable-version3 --disable-gpl --disable-nonfree --enable-shared --enable-rkmpp --enable-rkrga --enable-libdrm`; strict `DT_RPATH=/opt/light_ai/deps/lib` + runtime `dl_iterate_phdr` check (`rpath_verify`); LGPLv3 Installation Information preserved |
| `OpenSSL 3.5 LTS` (The OpenSSL Project, https://github.com/openssl/openssl; `/opt/light_ai/deps/lib`) | **Apache-2.0** | No (built via `scripts/build_deps_opt.sh --only openssl3`) | Isolated in `/opt/light_ai/deps/lib` (`--openssldir=/etc/ssl`, LTS EOL 2030-04-08, `DT_RPATH`); `light-ai-curiosity` loads `libssl.so.3` via `dlopen`; system Debian 11 `libssl1.1` is EOL and forbidden |
| `libcurl >= 8.x`, `zlib`, `nghttp2`, `lexbor`, `abseil-cpp`, `webrtc-audio-processing-1`, `SpeexDSP` (`/opt/light_ai/deps`) | **MIT-like** / **zlib** / **BSD-3-Clause** / **Apache-2.0** | No (Stage 4 deps) | Isolated in `/opt/light_ai/deps` |
| `llama.cpp`, `sherpa-onnx`, `Silero VAD`, `CAM++ (ModelScope 200k)`, `Qwen2.5-0.5B` / `Qwen3-0.6B` | **MIT** / **Apache-2.0** | No | Commercial-safe open-source runtimes and weights |
| `vosk-ru` / `sherpa-onnx-streaming-zipformer-small-ru-vosk` (Alpha Cephei / k2-fsa, https://github.com/k2-fsa/sherpa-onnx) | **Apache-2.0** | No (deprecated/banned) | Deprecated 2026-12-26 (Zipformer/ShadowAsr removed from active voice pipeline; retained for historical attribution only) |
| `DistilHuBERT` (NTU Speech Lab / S3PRL, https://github.com/s3prl/s3prl) | **Apache-2.0** | No (out-of-tree weights) | Primary Exp C2 speech encoder (`L2` RKNN FP16 on `light-ai-voice`); out-of-tree weights isolated from MIT core |
| `HuBERT-base` (Meta AI, https://huggingface.co/facebook/hubert-base-ls960; fairseq code is MIT) | **Apache-2.0** (weights) | No (out-of-tree weights) | Control Exp C2 speech encoder (`L6` RKNN FP16); out-of-tree weights isolated from MIT core |
| `mHuBERT-147` (Marcely Zanon Boito et al., https://huggingface.co/utter-project/mHuBERT-147) | **CC-BY-NC-SA 4.0** | No (out-of-tree weights) | **Permitted for non-commercial R&D** (owner directive 2026-12-30); out-of-tree weights isolated from MIT core |
| `Vocos` (Charactr Inc. / Hubert Siuzdak, https://github.com/gemelo-ai/vocos) | **MIT** (code & pretrained weights) | No (out-of-tree weights) | Neural vocoder (`vocos_istft` clean-room MIT iSTFT in `src/audio/vocos_istft.cpp`; pretrained weights stay out-of-tree) |
| `openWakeWord` (David Scripka, https://github.com/dscripka/openWakeWord) | **Apache-2.0** (code) / **CC-BY-NC-SA 4.0** (pretrained models) | No | Non-commercial R&D KWS candidate (out-of-tree weights, isolated from MIT core) |
| `TEN VAD` (TEN-framework, https://github.com/TEN-framework/ten-vad) | **Apache-2.0** | No | Optional Cortex-A55 VAD candidate |
| `SQLite` | **Public Domain** | No (system lib) | Commercial-safe (loaded dynamically via `dlopen("libsqlite3.so.0")` solely in `light-ai-voice` for WAL `episodic.db`/`knowledge.db`; never linked into `light_ai` core, enforced by `strict_core=1`) |
| `YOLOv5s` (`misc/*.rknn`), `InsightFace` (optional) | **AGPL-3.0** / **NC Research** | No (`.gitignore`d) | R&D only on Stages 1-4; replaced or commercially licensed in Stage 5 |
| `rockchip_mpp`, `librga`, `libOpenCL.so.1` (Khronos ICD loader) | **Apache-2.0** | No (preinstalled OS / SDK libs) | Dynamic system libraries on RK3588; never redistributed in Git |
| `librknnrt`, `libmali` | **Proprietary** (Rockchip / ARM) | No (preinstalled OS drivers) | Proprietary NPU/GPU runtime libraries on RK3588; dynamically linked only, never redistributed in Git |
| `libEGL`, `libGLESv2`, `libgbm`, `libdrm` | **System display / DRM libraries** (MIT / Apache-2.0 / OS distro) | No (preinstalled OS libs) | Standard dynamic display/DRM libraries on RK3588; never redistributed in Git |
| `include/npu/coco_names.hpp` | **CC BY 4.0** | Yes | Standard 80 COCO class names |
| `include/audio/companion_s2s_*.hpp`, `src/audio/companion_s2s_*.cpp` (PR-W6-01 Companion S2S Producer B client & arbiter) | **MIT** | Yes | First-party clean-room MIT UDP wire protocol, SipHash-2-4, jitter buffer, and priority arbiter |
| External Companion S2S peers / neural audio codecs (e.g., `Moshi` / `Mimi` by Kyutai, https://github.com/kyutai-labs/moshi, CC-BY-4.0 / Apache-2.0; `Qwen2.5-Omni` by Alibaba Cloud / Qwen Team, https://github.com/QwenLM/Qwen2.5-Omni, Apache-2.0) | **CC-BY-4.0** / **Apache-2.0** / **Non-Commercial R&D** | **No** (out-of-tree remote/external peer) | Isolated across UDP wire boundary (`companion_s2s_wire.hpp`); zero linking or weight bundling inside `light_ai` MIT core |

## 2. Non-Commercial R&D Licensing & Attribution Policy

Aurora Bio-AI (`light_ai`) is a **non-commercial research (R&D) project**:
- Voice engines, wake-word/VAD/ASR models, neural audio codecs, and pretrained weights distributed under non-commercial or academic/research licenses (`CC-BY-NC`, `CC-BY-NC-SA 4.0`, `CC-BY-NC-ND`, `CPML`, or Source-Available Non-Commercial / R&D) are **explicitly permitted** during R&D stages (same precedent as Vitaly A. Feshin's `BioNeuronCore`).
- Every external component or pretrained model MUST be recorded in Section 1 with explicit **author, manufacturer/maintainer, upstream URL, and exact license**.
- External weights MUST remain out-of-tree (`.gitignore`d, never committed to Git), preserving clean MIT isolation in the first-party `light_ai` core. Copyleft (`GPL`/`AGPL`) engines run strictly in isolated OS processes.

## 3. Automated Enforcement
- `./scripts/audit_licenses.sh` verifies LGPLv3 `ffmpeg-rockchip`, strict `DT_RPATH=/opt/light_ai/deps/lib`
  (zero `RUNPATH`, zero `/usr/local/lib/libav*`, zero `libssl` in `light-ai-telemetry`),
  zero `orchestrator_evolution` symbols in linker map files, and `public-hygiene`.
- `./scripts/rules_lint.sh` enforces `no-cyrillic` (U7), `no-evolution-leak`, `piper-isolation`, and clean SDK include boundaries.
