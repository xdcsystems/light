# `light` — Autonomous Local-First Smart Home System (*"Butler" / «Дворецкий»*)

[![C++17](https://img.shields.io/badge/C%2B%2B-17-orange.svg)](light_ai/CMakeLists.txt)
[![Offline First](https://img.shields.io/badge/Cloud-Zero%20Cloud%20%7C%20100%25%20LAN-blue.svg)](#architecture--design-philosophy)
[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-77%20suites%20%2F%2011980%20checks-brightgreen.svg)](light_ai/docs/development.md#tests)
[![TSan](https://img.shields.io/badge/TSan-12%20suites%20%2F%206336%20checks-blue.svg)](light_ai/docs/development.md#tests)

A **100% autonomous, zero-cloud, serverless DIY Smart Home prototype** (first iteration: adaptive lighting) running strictly over a local home network — no internet access, no vendor cloud lock-in, and no expensive dedicated home server required.

Anyone can reproduce the system using documented off-the-shelf hardware and the open-source code in this repository. Each tier is deliberately implemented on a **different hardware class** to evaluate real-world capabilities, reliability boundaries, and combined **hardware (BOM) + engineering cost**.

---

## Architecture & Design Philosophy

```text
 [Tier 1: Real-Time MCU]           [Tier 2: Home Router Hub]             [Tier 3: Edge AI Brain ("Butler")]
  ESP32 + BH1750 (~$6)              OpenWrt MIPS Router (~$15)            RK3588 ARM64 NPU SBC (~$100-150)
  light_sensor/                     light_control/ + LuCI Web GUI         light_ai/
  - Zero heap/static allocs  --UDP--> - Non-blocking UDP :5005    <--LAN--> - Zero-copy dma-buf (0 OpenCV/GSt)
  - Zero raw pointers                 - UBus API + UCI settings             - V4L2/RTSP -> MPP -> RGA3 -> RKNN
  - Real-time lux sensing             - Scenes & brightness curves          - YOLOv5s INT8 + async OSNet Re-ID
                                      - Local Tuya v3.3 (AES-128)           - Mali G610 GLES -> MPP H.264
                                        (no Tuya cloud)                     - 66.1 FPS (3-cam 2x2 + Re-ID)
                                              |
                                              v
                                     Local Smart Dimmers / Lights
```

### Engineering & BOM Trade-Off Matrix

| Tier | Module | Target Hardware (Est. BOM) | OS / Runtime | Key Engineering Guarantees | Role |
|---|---|---|---|---|---|
| **Tier 1** | **[`light_sensor/`](light_sensor/README.md)** | ESP32 + BH1750 (`~$6`) | ESP-IDF 6.0.2 / POSIX / Stub CI | **Zero dynamic/static allocations, zero raw pointers** (stack & fixed buffers only); hardware-free stub test mode | Real-time ambient light acquisition |
| **Tier 2** | **[`light_control/`](light_control/README.md)** | TP-Link TL-WDR4300 v1 MIPS `ath79` (`~$15` used) | OpenWrt 23.05 (musl) + **`luci-app-light-control`** | **Zero heap/static allocations in core**, deterministic `uloop` shutdown (no `SIGKILL`), UBus/UCI, **local Tuya v3.3** (AES-128-ECB + CRC32 + heartbeat), full **LuCI Web UI** | Router-resident control hub, scenes & UI with no dedicated server |
| **Tier 3** | **[`light_ai/`](light_ai/README.md)** | Rockchip RK3588 SBC (`~$100–150`) | ARM64 Linux preempt (`SCHED_FIFO`) | **Zero-copy `dma-buf`**, no OpenCV/GStreamer, no virtual dispatch on frame path; **66.1 FPS** live 3-cam `2×2` + async Re-ID (`~6.1 ms/crop`), `1.0–1.4 ms` H.264 `DRM_PRIME` encode | **"Butler" («Дворецкий»)** — system brain, coordinator & edge vision |

---

## Verification & AI-Governed Engineering Discipline

Across the repository, reliability is enforced mechanically rather than by convention alone:
- **Deterministic Pre-PR Gate (`light_ai/`):** custom `clang-tidy` AST rules (`custom-no-new-delete`, `custom-no-smart-ptr`, `custom-no-static-*`, `custom-no-catch-all`, `banned-include`), **77 host unit suites (11,980 checks)**, **12 TSan suites (6,336 checks)**, and **2-pass `clang-tidy`** across **210+ merged PRs**.
- **Embedded Memory Discipline (`light_sensor/`, `light_control/`):** stack-only / fixed-buffer core logic built for 24/7 operation on constrained MCU and MIPS router RAM.
- **Hardware-Verified Status:** `light_sensor` and `light_control` (including LuCI Web UI) are hardware-prototyped and verified through initial bring-up; `light_ai` ("Butler") runs live multi-camera inference & streaming on RK3588 and is staged for full closed-loop integration with Tier 1 & Tier 2.

---

## Module Documentation
- **[`light_sensor/README.md`](light_sensor/README.md)** — ESP32 / POSIX BH1750 real-time sensor node & test builds.
- **[`light_control/README.md`](light_control/README.md)** — OpenWrt MIPS daemon, local Tuya v3.3 dimmer protocol, UBus/UCI, and LuCI package (`luci-app-light-control`).
- **[`light_ai/README.md`](light_ai/README.md)** — RK3588 zero-copy video analytics, Kalman + OSNet Re-ID, benchmarks, live captures, and [`CONTRIBUTING.md`](light_ai/CONTRIBUTING.md) coding gates.
