# Windows Viewer Notes (`mpv` on Legacy Hardware)

This document captures the verified client-side configuration for viewing the `light_ai` H.264/MPEG-TS TCP pull stream (`tcp://<board-ip>:1234`) on a legacy Windows laptop, originally recorded on 2026-10-31 and updated on 2026-11-24 for multi-view streaming and on 2026-11-29 for fastest-source pacing (`2000 kbps / gop 75`), zero-readahead `mpv` tuning, and 2.4 GHz Wi-Fi power-saving mitigation.

For general server-side stream options (`--net`, `--net-h264`, `--net-port`, `--net-bitrate`, `--net-fps`, `--net-gop`) and `ffplay` commands, see [README.md](../README.md).

## Multi-Viewer Streaming (`:1236` via `modules/ts_fanout`)

`light_ai` exposes a single-viewer TCP pull socket on port `1234`. To watch the live stream simultaneously from multiple PCs without altering the RT core, deploy [`modules/ts_fanout`](../modules/ts_fanout/README.md) on the efficiency cores (`127.0.0.1:1234 -> 0.0.0.0:1236`) and point all viewers (`mpv` or `ffplay`) to port `1236`:

```bash
ffplay -fflags nobuffer tcp://<board-ip>:1236
```

The relay stays idle on upstream until the first viewer connects and closes `127.0.0.1:1234` after `--idle-grace-ms` (`1500 ms`) when the last viewer disconnects, preserving `light_ai`'s on-demand encoder sleep.

## Test Machine & Stream Profile

- **Client hardware:** Intel Core 2 Duo T9550, ATI Mobility Radeon HD 3400 (legacy driver `8.970.100.0`, 2013-04-24 — final release for this series), DirectX 10.1 (exposes D3D11 feature level `10_1`), UVD+ H.264 decode via DXVA2, OpenGL without `WGL_NV_DX_interop`. On the decoder name: the HD 3400 is `RV620`, which [Wikipedia: Unified Video Decoder](https://en.wikipedia.org/wiki/Unified_Video_Decoder) puts in the first UVD generation (the HD 3000 variant is called UVD+; UVD 2 starts with `RS780` / `RV770`), and the Linux driver code for the first generation, [`uvd_v1_0.c`](https://code.woboq.org/linux/linux/drivers/gpu/drm/radeon/uvd_v1_0.c.html), names `RV620`. Earlier revisions of this page said UVD2. The driver above and the PCI ID (`1002:95c4`, A/B fact 1) are earlier records, not re-read in the 2026-11-30 audit, which could not reach this machine (see [the second viewer](#second-legacy-viewer-intel-gm965-audit-of-2026-11-30)).
- **Player:** Windows `mpv` (`v0.37+` / `0.41`, 32-bit or 64-bit; use `mpv.exe` for GUI/scheduled launch or `mpv.com` console host when interactive stdout/stderr logs are needed).
- **Stream:** H.264/MPEG-TS over TCP pull (`tcp://<board-ip>:1234?timeout=5000000`, confirmed by demuxer `"Found 'mpegts' at score=100"`), across canonical output canvases: 1-source follows the startup aspect of the source, before automatic rotation (4:3 `640x480`, 16:9 `640x360`, 9:16 `368x640` only with an explicit `--src-rot`, e.g. `0`; a portrait source under automatic rotation `640x480`; offline at startup `640x480`), `1280x480` (2-source side-by-side), and `1280x960` (3–4-source 2×2 grid).
- **Cadence & INI defaults:** Production defaults in `light_ai/config/light_ai.ini.example` set `net_fps = 0` (VFR follow-source), `net_bitrate = 2000` kbps, and `net_gop = 75`. Multi-view VFR is paced by the fastest active source, at most `~30 fps`. A source's period is the lower quartile (`p25`) of its last `21` frame intervals of `10–500 ms`; these bounds only select the intervals that enter the cadence statistics and drop no frame. `[perf] enc` prints the active step as `step=avg/max` (ms). Rate control runs at `nominal_fps=30`, so the elementary stream scales with the paced rate: about `2000 kbps` at `30 fps`, about `1333 kbps` at `20 fps` (single view too). A 1-camera USB capture on the board on 2026-11-29 (`640x480`, `gop 75`, `20.00 fps`, `614` frames) measured `1337.6 kbps` elementary stream (the formula gives `1333.3`) and `1.45 Mbps` on wire (MPEG-TS bytes, `8.5 %` over the elementary stream). An earlier 2-cam run on 2026-11-29 (`1280x480`, `28.2 fps` over an `18 s` capture) measured `1869 kbps` elementary stream and `2.03 Mbps` on wire. `net_gop = 75` keeps periodic IDR bursts about `2.5 s` apart at `30 fps` (`2.6–2.7 s` in that run, against about `1 s` for auto, which is `30` frames) to keep 2.4 GHz Wi-Fi queue spikes bounded. USB camera pacing is a discrete firmware state `{20, 25, 30}` FPS — minor cadence differences reflect camera pacing, not a player defect.

## Recommended Launch (Product Path: Software Decode + `direct3d` / Low-Latency `mpv`)

No `%APPDATA%\mpv\mpv.conf` is required (and `--no-config` isolates the viewer from any existing user config); pass all flags on the command line.

**Port:** the commands in this section show the board's own single-viewer port `:1234`. Where [`modules/ts_fanout`](../modules/ts_fanout/README.md) is deployed, the product viewer port is `:1236`; replace `1234` with `1236`.

**Verified low-latency one-shot (GUI / headless launch):**

```powershell
mpv.exe --no-config --no-terminal --force-window=no --idle=no --save-position-on-quit=no --no-resume-playback --no-audio --vo=direct3d --hwdec=no --cache=no --profile=low-latency --demuxer-readahead-secs=0 --demuxer-lavf-buffersize=4096 --framedrop=vo --keep-open=no "tcp://<board-ip>:1234?timeout=5000000"
```

*(Substitute `mpv.com` for `mpv.exe` when running interactively in a console window to see stdout/stderr output, or add `--log-file=C:\mpv64\mpv.log`.)*

**Auto-reconnect batch loop (`C:\mpv64\watch.bat`):**

```bat
@echo off
:loop
echo %date% %time% >> C:\mpv64\restarts.log
mpv.com --no-config --no-terminal --force-window=no --idle=no --save-position-on-quit=no --no-resume-playback --no-audio --vo=direct3d --hwdec=no --cache=no --profile=low-latency --demuxer-readahead-secs=0 --demuxer-lavf-buffersize=4096 --framedrop=vo --keep-open=no "tcp://<board-ip>:1234?timeout=5000000"
timeout /t 2 >nul
goto loop
```

**Optional alternatives:**

- **`gpu-next`/D3D11 (`mpv` 0.41+ on D3D10.1+ drivers):** Replace `--vo=direct3d` with `--vo=gpu-next` if you specifically want flip-model D3D11 presentation. `--vo=direct3d --hwdec=no` remains the verified low-overhead default across legacy Windows GPUs and 32-bit/64-bit `mpv` builds (no shader-compilation overhead or driver quirks).
- **OpenGL + `dxva2-copy` fallback (CPU unload at higher latency):**

```powershell
mpv.com --no-config --vo=gpu --gpu-api=opengl --gpu-context=win --hwdec=dxva2-copy --cache=no --profile=low-latency --demuxer-readahead-secs=0 --demuxer-lavf-buffersize=4096 --framedrop=vo --network-timeout=5 --opengl-swapinterval=0 tcp://<board-ip>:1234
```

### Option Rationale

- **`--demuxer-readahead-secs=0 --demuxer-lavf-buffersize=4096`:** Eliminates demuxer pre-buffering (`--profile=low-latency` alone can still accumulate readahead after transient Wi-Fi stalls) and caps `libavformat`'s AVIO read buffer to `4 KiB` so incoming TS packets reach the decoder immediately (`Total Cache` stays at `~8–11 KiB` / `0.0 s`).
- **`fflags` and the profile:** on the `mpv` `v0.37.0-709` build of the 2026-11-30 audit, `--profile=low-latency` already contains `demuxer-lavf-o-add=fflags=+nobuffer`, so adding `+nobuffer` again changes nothing. To override `fflags`, put the option **after** `--profile` (the audit placed all its variants after it and did not test the other order). `+nobuffer+noparse+nofillin` is **not** part of the recommended command: see the audit below.
- **`--framedrop=vo` (without `--untimed`):** Keeps `mpv` in timed PTS mode while permitting video-output frame drops to catch up cleanly after a brief network stall without building multi-second queue lag. **Never use `--untimed`**: it drains faster than real time, hits the live edge, and triggers `(Buffering)` every `2–3 s`.
- **`--no-config --save-position-on-quit=no --no-resume-playback --idle=no --keep-open=no --force-window=no --no-terminal --no-audio`:** Isolates playback from stale `%APPDATA%\mpv\mpv.conf` or `watch_later/` state, skips audio/window-idle overhead, and exits cleanly on socket drop so an external reconnect loop restarts immediately.
- **`?timeout=5000000` (or `--network-timeout=5`):** Sets a 5 s TCP socket timeout in `libavformat` (microseconds in the URL query parameter) so the player exits and reconnects cleanly when the board restarts or drops the socket.
- **`--vo=direct3d --hwdec=no`:** Deterministic software H.264 decode at `640x480` / `1280x480` (negligible CPU load) with minimal D3D9 presentation overhead and zero `dxva2-copy` GPU↔RAM bounce or `--hwdec=auto` probe delays. `d3d11va` is unsupported by the legacy HD 3400 driver and zero-copy `dxva2` is unreachable.
- **No `recv_buffer_size` trim or `opengl-swapinterval=0` on `direct3d`/`d3d11`:** Only needed for the OpenGL fallback; Nagle is already disabled (`TCP_NODELAY`) on the board side, and trimming receive buffers hurts IDR bursts.
- **Auto-reconnect loop:** `mpv`'s built-in `reconnect*` options apply only to HTTP, not raw `tcp://`. Press `q` in `mpv` to force an immediate reconnect, or close the console / `Ctrl+C` to stop.

## Receiver Wi-Fi & Power-Saving Tuning (2.4 GHz)

On 2.4 GHz (`802.11g/n`) links, default Windows power-saving settings introduce periodic `100–300+ ms` RTT spikes that trigger board-side `BasicPacketQueue` overflow flushes (`qflush`) and visible viewer stutter:

- **Disable WLAN Power Saving Mode (`Maximum Performance` / CAM = `0x0`):** Set Wireless Adapter Settings -> Power Saving Mode to `Maximum Performance` (`0x0`) on both AC and DC in the active power scheme (`powercfg` subgroup `19cbb8fa-5279-450e-9fac-8a3d5fedd0c1`, setting `12bbebe6-58d6-4636-95bb-3217ef867c1a`). This prevents 802.11 PSP sleep/beacon polling stalls.
- **Disable PCIe Link State Power Management (`ASPM = Off`, `0x0`):** Set PCI Express -> Link State Power Management to `Off` (`0x0`, subgroup `501a4d13-42af-4429-9fd1-a8218c268e20`, setting `ee12f906-d277-404b-b6da-e5fa1a576df5`) on AC and DC so the Wi-Fi NIC does not enter L0s/L1 sleep between packet bursts.
- **Disable AC display/video idle timeout:** Set `VIDEOIDLE = 0` on AC (`powercfg /SETACVALUEINDEX SCHEME_CURRENT SUB_VIDEO VIDEOIDLE 0`) for unattended monitoring.
- **Link hygiene:** Prefer wired Ethernet or 5 GHz when available; on 2.4 GHz, keep strong RSSI on a clear channel and avoid competing bulk traffic on the same link.

## Measured Latency (Timed Mode)

| Configuration | Observed Lag / Latency | Notes |
|---|---|---|
| Default `mpv` (cache enabled) | `2–3 s` | Demuxer/cache buffering |
| Legacy `--profile=low-latency --cache=no` (2026-11-01) | `~1 s` | Stopwatch estimate; board GOP 25 |
| `+ --hwdec=dxva2-copy` | Visibly worse | Two frame copies (`GPU -> RAM -> GPU`) |
| Board pipeline loopback (`640x480` 1-source, `2000 kbps / gop 50`) | `111.7 ms` median (`p90 112.0 ms`, `110.7–139.7 ms`) | Raw tagged MJPEG -> H.264/MPEG-TS TCP pull (`0` `qflush`/`clamp`) |
| Board pipeline loopback (`1280x480` 2-source, `2000 kbps / gop 50`) | `125.8 ms` median (`p90 127.7 ms`, `124.2–149.0 ms`) | Raw tagged MJPEG -> H.264/MPEG-TS TCP pull (`0` `qflush`/`clamp`) |
| Live 2.4 GHz soak with recommended `mpv` flags (`1280x480`, `2000 kbps / gop 50`) | `0` `(Buffering)`, `0` drops, `~8–11 KiB` (`0.0 s`) cache | Verified across `3h 48m` and continuous `16m+` runs |

Cross-check player:

```bash
ffplay -fflags nobuffer -rtbufsize 100k tcp://<board-ip>:1234
```

## Established A/B Facts

1. **`gpu-next` works on HD 3400 (`mpv` 0.41):** Initializes `d3d11` at feature level `10_1` (`1002:95c4`) with flip-model presentation and SPIR-V via `shaderc`.
2. **Zero-copy decode is unreachable:** Both `win/angle/dxinterop` and `d3d11va` fail on the legacy `8.970.100.0` driver.
3. **`dxva2-copy` is slower than software decode at `640x480`:** Two slow VRAM↔system-RAM copies increase end-to-end latency and emit `INVALID_ENUM` noise at texture creation. Keep only as a CPU-unload fallback.
4. **`--hwdec=auto` rejected:** Triggers four probe device creations per start; `--hwdec=no` makes startup deterministic.
5. **Initial `"non-existing PPS 0 referenced"`:** Normal mid-GOP join behavior; clears on the first received IDR keyframe.
6. **Startup time:** `~0.73 s` (TCP connect + wait for next IDR keyframe).
7. **Never use `--untimed` for live `tcp://` diagnostics:** `--untimed` consumes faster than real time, hits the live edge, and triggers periodic `(Buffering)` every `2–3 s`.
8. **Overlay stats (`i` or `Shift+I`):** Absence of `(hw)` after the codec name confirms software decode; `"Context: direct3d"` or `"Context: d3d11"` indicates the VO render context, and `Total Cache` / `Dropped Frames` confirm zero-backlog streaming.
9. **Board-side stream health (`master`):** With `TCP_NODELAY`, `64 KiB` `SO_SNDBUF`, `16 KiB` `TCP_NOTSENT_LOWAT`, `5 s` send timeout, `max_delay=0`, `flush_packets=1`, `+pat_pmt_at_frames+resend_headers`, `omit_video_pes_length=0` (video PES carry their length when it fits in 16 bits, so a `libavformat` demuxer no longer waits for the next frame's PES start to emit a packet: one frame less of demuxer hold; at about `29 fps` an offline paced `ffprobe` pipe replay of one board capture, against a copy with those lengths zeroed, gave `69.3 -> 33.4 ms` hold p50), `300 ms` `BasicPacketQueue` with `SessionPtsFilter` muxer-space flush rebase, and `2000 kbps / gop 75` multi-view defaults (the soak behind the following result ran with `gop 50` at about `20 fps` and was not repeated on a viewer with `gop 75` at the faster pace), timed mode with `--demuxer-readahead-secs=0 --demuxer-lavf-buffersize=4096 --framedrop=vo` ran with **zero** `(Buffering)` stalls (`~8–11 KiB` / `0.0 s` cache) and **zero** dropped frames. Separately, a `5 min` board loopback soak on 2026-11-29 (`gop 75`, `2` cameras, about `29.1 fps` out, `ffmpeg` as the consumer) had `0` `qflush` / `clamp` / `eagain` and `0` `ffmpeg` or app warnings; it covers no Wi-Fi, `mpv` or display ([state.md](state.md)).
10. **Render path A/B (`mpv` 0.41, `640x480` @ `20 FPS`):** `gpu-next/d3d11` (`~10.7–11.5 ms` fresh, `~1.5 ms` redraw) vs `gpu/opengl` (`~4.0–4.1 ms` fresh, `~0.15–0.26 ms` redraw); both are well within the `50 ms` budget with `0` dropped frames, while `--vo=direct3d` provides the lowest-overhead default across 32-bit/64-bit `mpv` builds.

## Second Legacy Viewer (Intel GM965): Audit of 2026-11-30

A different machine from the one above: Core 2 Duo T9500, Intel GM965 (`8086:2A02`, driver `8.15.10.2697`), Windows
build `19045`, `mpv` `v0.37.0-709-g765a43a0`, 802.11g at `54 Mbps`. Nothing here transfers to the ATI HD 3400.
Stream: `1280x480` through `:1236`. Method, tables and limits: [state.md](state.md), the end-to-end audit entry.

| Output | Live result on this GPU |
|---|---|
| `--vo=direct3d --hwdec=no` | Keeps up: `0` VO drops, `9`-`13 %` CPU. **Remains the recommendation** |
| `--vo=direct3d --hwdec=dxva2-copy` | DXVA2 does not initialise; automatic software fallback (only logged), no gain |
| `--vo=gpu --gpu-api=opengl` | Does not start: the desktop session offers OpenGL `1.1` |
| `--vo=gpu --gpu-api=d3d11` (with or without `--deband=yes`) | Too slow: lag passed `1.5 s`, `ts_fanout` dropped it within seconds |
| `--vo=gpu-next --hwdec=dxva2-copy` (software fallback) | Ran `40 s` without drops at about `644 ms` p50 lag |

Latency from the board's loopback output to the `mpv` frame on the `direct3d` baseline: p50 `43`-`64 ms` from one
connection to another. `+nobuffer+noparse+nofillin` gave p50 `28`-`53 ms`: better in two of three paired replicates and
worse in one, so it is not adopted. Removing `nobuffer` stayed inside the baseline spread. No micro-buffer variant was
needed. The viewer's launcher script was left unchanged (this machine has no `watch.bat`).

### Squares and Flat Black in Dark Areas

- **Board-side shadow clipping fixed in `fix/rga-color-range-and-vui` (see [state.md](state.md)).** At the time of the 2026-11-30 audit,
  the pipeline output `clip(Y, 16, 235)` of full-range camera JPEGs (`0`–`16` crushed to black; `--video-output-levels=limited` only raised
  black to gray). `fix/rga-color-range-and-vui` switched input and output colour-range conversion explicitly (`RgaResizer` ->
  `IM_YUV_TO_RGB_BT601_FULL`, `FrameComposer::flush_canvas()` -> `IM_RGB_TO_YUV_BT709_LIMIT`, `compose_idle()` ->
  `IM_YUV_TO_RGB_BT709_LIMIT`), verified on the board pipeline (`MJPEG -> light_ai -> H.264/TS`: gray-ramp MAE `9.02 -> 0.40`, source codes
  `0/4/8/12/16 -> 16/19/22/26/29`, colour-ramp MAE `<= 0.69`).
- **H.264 SPS VUI metadata fixed in `fix/rga-color-range-and-vui` (see [state.md](state.md)).** `h264_rkmpp` now writes SPS VUI tags
  natively (`video_full_range_flag=0` / `tv`, `primaries/transfer/matrix = 1/1/1` / `bt709`), replacing the untagged stream observed during
  the 2026-11-30 audit. **Caveat:** visual rendering of the new VUI tags on Windows 10 / Intel GM965 has not yet been re-checked live after
  `fix/rga-color-range-and-vui`.
- Block-boundary contrast in the dark region of one frame, offline: the decoded video `0.97` (`1.0` = no excess),
  `direct3d` `1.26` with more flat 8x8 blocks (`56 %` against `44 %`), `gpu` / `d3d11` `0.94`, with `--deband=yes`
  `0.91` and no flat blocks. The `gpu` / `d3d11` paths with less block contrast are not usable live on this GPU.
- Encoder quantization is not ruled out (block texture shows at `10x` gain; CBR / QP were not ablated). DXVA2 / EVR
  driver post-processing was not examined.

## Diagnostic Cheat Sheet (PowerShell)

```powershell
# Check board TCP port reachability
Test-NetConnection <board-ip> -Port 1234

# Inspect active power scheme WLAN Power Saving Mode and PCIe ASPM (expect 0x0)
powercfg /query SCHEME_CURRENT 19cbb8fa-5279-450e-9fac-8a3d5fedd0c1 12bbebe6-58d6-4636-95bb-3217ef867c1a
powercfg /query SCHEME_CURRENT 501a4d13-42af-4429-9fd1-a8218c268e20 ee12f906-d277-404b-b6da-e5fa1a576df5

# Create log directory (mpv does not create it automatically)
New-Item -ItemType Directory -Force C:\mpv64

# Decode + network only (no video output)
mpv.com --no-config --vo=null --profile=low-latency --demuxer-readahead-secs=0 --demuxer-lavf-buffersize=4096 tcp://<board-ip>:1234

# Probe the VFR MPEG-TS stream without false "non monotonically increasing dts" warnings
# (SPS carries nominal_fps=30, so a default "-f null" output gets tbn=1/30 and VFR steps < 33.3 ms collide;
#  use :1236 when connecting through modules/ts_fanout; -fps_mode needs FFmpeg 5.1 or newer, checked with the board's 8.1)
ffmpeg -i tcp://<board-ip>:1234 -fps_mode passthrough -enc_time_base:v demux -f null -

# Software GDI fallback (no GPU)
mpv.com --no-config --vo=gdi --profile=low-latency --demuxer-readahead-secs=0 --demuxer-lavf-buffersize=4096 tcp://<board-ip>:1234

# Measure startup timing ("playback restart complete" in log)
mpv.com --no-config --vo=null --frames=30 --profile=low-latency --log-file=C:\mpv64\log.txt tcp://<board-ip>:1234

# Verify option acceptance: no line may name an option you passed. For tcp:// input the audit build logged five libmpv
# defaults in every audit run (reconnect, reconnect_delay_max, user_agent, tls_verify, icy); those are expected
mpv.com --no-config -v --frames=1 --log-file=C:\mpv64\opt.log tcp://<board-ip>:1234
Select-String -Path C:\mpv64\opt.log -Pattern "Could not set"

# Toggle mpv OSD stats during live playback: press i or Shift+I
# Check GPU and driver version
Get-CimInstance Win32_VideoController | Format-List Name, DriverVersion, DriverDate
```

## Bio-AI Telemetry Endpoint (`light-ai-telemetry`)

The standalone A55 HTTP/SSE telemetry daemon (`light-ai-telemetry`) exposes read-only, zero-PII Bio-AI snapshots from the 4 KiB POSIX seqlock SHM (`TelemetrySnapshotShm`, ABI v3):

- `GET /health` -- liveness, SHM attach status, and snapshot freshness (`{"status":"ok","shm_attached":true,"age_ms":...}`). When no SHM segment is attached yet, returns HTTP `200` with `"shm_attached":false` (omitting `age_ms`). When attached, returns HTTP `503` with `"reason":"stale"` if snapshot age exceeds `1000 ms`, `ts_mono_ns == 0`, or SHM is unreadable (odd seqlock after `kill -9`, bad magic/ABI); omits `age_ms` whenever age is unknown.
- `GET /api/v1/snapshot` -- single ABI v3 JSON snapshot with top-level `age_ms` (Bearer token required when configured; returns HTTP `503` with `"reason":"stale"` when stale or unreadable, or `"error":"shm_unavailable"` when SHM is absent). Includes neuromodulators, phases, topology, perf, temps, RSS, curiosity, Tier 0 invariants, Tier 1 AdEx/Hybrid Bridge, Basal Ganglia, `CuratorVoice`, social reward / `da_stdp_gate`, `light-ai-voice` (`CORE_2`/ALSA/VAD/barge-in), `.bion` A/B slot / `ext_flags`, the `training` guard/supervision block (`session_id`, `lesson_seq`, 16-hex-digit `w_curr_fnv1a`, `state`, `nonfinite_mask`, scientific-notation `ion_drift_max`/`dw_mean_rel`/`dw_max_abs`, weight/rate/memory telemetry, `safe_hold_reason`), and `cluster_spike_hz[16]`.
- `GET /api/v1/stream` -- live Server-Sent Events (`event: telemetry`, up to 4 concurrent clients), including `age_ms` on each frame when `ts_mono_ns > 0` so host watchdogs detect a frozen `seq`. When SHM is unreadable or stale, the stream emits only keepalive comments (no `data:` frames), so an external guard must enforce its own receive timeout.

```bash
# Default bind_host is loopback (127.0.0.1:8088); access remotely via SSH tunnel
# (or set bind_host to a LAN interface with a Bearer token in telemetry.conf):
curl -sN -H "Authorization: Bearer <token>" http://127.0.0.1:8088/api/v1/stream
```

Live daemon population of `TelemetrySnapshotShm` from `light_ai` and `light-ai-voice` is wired in `PR-W5-01` (`PR-RUNTIME-DAEMON-1`).
