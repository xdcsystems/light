# State notes (`light_ai`)

The accumulating engineering record that used to live at the end of `README.md`:
current `master` baselines, verified RK3588 hardware/SDK traps, rejected dead-ends,
open risks, INT8 build history, and condensed decision logs. Section links map to
[Platform constraints](architecture.md#verified-hardware--sdk-constraints),
[INT8 build history](#int8-build-history-rknn-toolkit2-250-colab), and [roadmap.md](roadmap.md).

> **Doc budget:** keep `docs/state.md` `<= 1,200` lines. Update the snapshot below in place;
> append only architectural rationale, SDK traps, rejected dead-ends, open risks, and
> summary metrics (never raw multi-run tables or repeated `Full gate:` / `Not run:` blocks).
> Full raw history remains recoverable via `git log -p docs/state.md`.

## Current master Snapshot & Coverage Gaps

- **Verification gate (`master`, `BUILD_ON_A76=auto`):**
  - Host unit tests (`light_ai_tests`): **`77` suites / `11,980` checks** (`0` failed),
    including Layer B (`reference_chain`, `44` checks).
  - ThreadSanitizer (`light_ai_tests_tsan`): **`12` suites / `6,336` checks** (`0` failed).
  - Static analysis: 2-pass `clang-tidy` (`main` = `clang-tidy-11`, `rules` = `clang-tidy==23.1.4`
    in `venv/`, `98` self-test hits) **`0` findings**; `scripts/rules_lint.sh`
    **`272` files, `0` findings** (`7` allowed in `scripts/rules_allow.txt`).
- **Authoritative Layer A baseline:**
  - `tests/data/ref_evening.csv` (`1063` frames, `311,152` bytes), SHA-256
    `6bbc3d74bccfadb2be64fe7edcc00441cc07eef7282a754fc379983d11b3f24e`
    (`--pool 1` and `--pool 3` `cmp`-identical).
  - Re-baselined in `fix/rga-color-range-and-vui` after switching `RgaResizer` to
    `IM_YUV_TO_RGB_BT601_FULL` (`+12` new dark-silhouette `person` detections on formerly
    empty frames, `-3` borderline drops, net `557 -> 567` person detections on `566` frames).
  - *Superseded historical Layer A hashes (never cite as current):* v2 `dcdd7d98869860f8`
    (pre-BT.601-full) and v1 `f86d3d7873959289...` (pre-`BoxFilter`).
- **Active models (not tracked in Git; stored under `misc/`):**
  - **Detection:** `misc/yolov5s_relu_int8_mmse_v5.rknn`
    (`md5 7c5656dd6aace3d186cc832c1501d8a8`, 30 night + 20 day mixed MMSE calibration);
    `misc/yolov5s_relu.rknn` (FP16) serves as the accuracy reference.
  - **Re-ID (explicit split):** the CLI/config default in `include/config/config.hpp` is
    `./misc/osnet_x1_0_imagenet.rknn` (`~6.1 ms/crop`, clean separation at `--reid-thr 0.62`),
    whereas the currently verified board / `reid_smoke` model is
    `misc/osnet_x1_0_msmt17_bnneck_fused.rknn` (BN-folded, `cos(RKNN, ONNX) > 0.99`,
    `sim_aa = sim_bb = 1.0000`, `sim_ab = 0.1411`, `dim = 512`).
    `misc/osnet_x0_25_market.rknn` is retired (collapses to `0.896..0.933` under INT8).
- **Active `rtsp://` & streaming defaults:**
  - `--rtsp-transport tcp` (default; `auto` and `udp` remain explicit options), automatic
    `--rtsp-jitter-ms 150` when an `rtsp://` source is configured without an explicit override
    (logged once on stderr), and `~5 Mbit/s` target phone profile.
  - Production INI (`scripts/light_ai.ini.example`): `net_fps = 0` (VFR paced by fastest
    active source via `p25` over `21` intervals), `nominal_fps = 30`, `net_bitrate = 2000` kbps,
    `net_gop = 75`, `omit_video_pes_length = 0`, SPS VUI `tv` / `bt709`.
- **Memory & footprint:**
  - `sizeof(Pipeline) = 2,852,064 B` (`static_assert <= 4 MiB` stack guard in `src/main.cpp`),
    including `sizeof(GlobalTrackTable) = 537,864 B` (2-hit `UnboundPending` packed inside
    existing `LiveLocal` padding, `sizeof(LiveLocal) = 36 B`; `-512 B` from `birth_us` removal).
  - Typical 2-cam `--pool 3` + RTSP + Re-ID steady `VmRSS`: `~355–367 MiB`,
    `minflt = 0 majflt = 0`, `deadline_miss = 0` post-warmup.

### Known Test Coverage Gaps

Consolidated boundaries intentionally outside the host-only unit / TSan gate (verify
explicitly on the board whenever modifying the corresponding hardware or platform path):

- **SDK-bound hardware paths (not compiled into host `tests/`):** `RknnEngine`, `MppDecoder`,
  `MppH264Decoder`, `RgaResizer`, `FrameComposer`, `RkmppDrmPool`, `GpuBoxDrawer`,
  `H264Encoder`, `MuxSession`, `NetPreview`, `CameraV4L2`, and `Pipeline` live composition /
  release guards. Covered via board smoke runs, `build/reid_smoke`, `tools/ref_replay.sh`,
  and code review.
- **External Windows viewers & visual quality:**
  - Visual rendering of the new H.264 SPS VUI tags (`tv` / `bt709`) on Windows 10 / Intel
    GM965 has **not** been re-checked live after `fix/rga-color-range-and-vui`.
  - Everything specific to the ATI Mobility Radeon HD 3400 viewer (driver `8.970.100.0`,
    DXVA2, UVD+, `gpu-next`) was unreachable during the 2026-11-30 audit; glass-to-glass
    latency with an external camera and on-screen smoothness under RTSP + jitter pacing have
    not been measured.
- **Hardware fault injection & negative SDK paths:** `EGL_TIMEOUT_EXPIRED_KHR` fence retry,
  `RGA2 >= 4 GiB` non-`dma32` rejection in `FrameComposer`, `mpp_buffer_get` /
  `mpp_frame_init` / `mpp_packet_init_with_buffer` / `mpi_->enqueue` failures, `eventfd()` /
  `poll()` failures, `avcodec_open2` / `av_packet_copy_props` failures, `rknn_mem_sync`
  errors, and `valgrind` (not installed on board; RAII unwinding verified by review only).
- **Controlled network / DNS / RTSP edge cases:** DNS cancel mid-lookup and
  `~BufferedSocket()` `EAI_NOTCANCELED` wait, multi-`ai_next` live resolver walk, injected
  network delay/loss (`netem`), RTSP auth / AVCC extradata (`h264_mp4toannexb`) / B-frames /
  `1080p` / `>30 fps` / multi-RTSP sources / RTP timestamp wrap live, `udp`/`auto` with
  jitter buffer enabled, `RtpClock` `100 us` rise cap live (trace-modelled only), and
  `ts_fanout` padded-seam playback on a real viewer.
- **Colour, codec & multi-person field coverage:** `4:2:2` two-pass RGA (MPP rejected
  `ffmpeg` `yuvj422p`), numeric colour accuracy of `Bt601Limited` / `Bt709Limited` NV12 H.264
  through RGA, `PES_packet_length=0` exact `65,521 B` boundary, live multi-person replay of
  the multi-prototype Re-ID gallery / `BoxFilter` size profile / `kSwitchExtra` / 2-hit
  `UnboundNew` confirmation, and multi-hour soaks on the latest `master` build.

## Hardware / SDK Traps & Rejected Dead-Ends

Subsystem-grouped invariants and hard-won board findings (`RK3588`, `5.10.226-preempt #7`,
`rknpu v0.9.8`, `librknnrt 2.5.0`, `librga 1.10.6`, `HermanChen/mpp 20959ec3`,
`ffmpeg-rockchip 8.1.3`, Mali-G610 `libmali g13p0`).

### RKNN & `rknpu v0.9.8`

- **Concurrent core-2 NPU Kernel Oops (`rknpu v0.9.8`):**
  - Two or more concurrent `rknpu_submit_ioctl()` calls targeting the same NPU core trigger
    a kernel Oops in `rknpu_job_next.part.0+0x84` (NULL write into `todo_list`, ref
    `rockchip-linux/kernel#329`). Reached by `--pool 3` alongside a Re-ID context on
    `RKNN_NPU_CORE_AUTO`, or `--pool 0/1` with `--core 0` (`AUTO`) / `7`.
  - *Mitigation:* `reid_cfg::choose_reid_core_mask()` assigns Re-ID a fixed core (`core 0`
    for pool 1 with `--core 4`, else `core 2`). Whenever a YOLO engine can use core 2
    (`--pool 3`, or pool 1 with `--core 0|7`), both sides lock
    `InferencePool::shared_reid_mutex()` (`PiMutex`, `PTHREAD_PRIO_INHERIT`) strictly around
    `rknn_run()`. `PTHREAD_PRIO_INHERIT` lifts the A55 `SCHED_OTHER` `ReidWorker` to
    `SCHED_FIFO` prio 70 while an NPU worker waits on core 2; cores 0 and 1 never contend.
- **`rknn_dup_context()` safety invariant:**
  - `engines_[1..2]` duplicate `engines_[0]` strictly **before** any external IO memory
    (`setup_io()`) is allocated, query their own tensor attributes, and are destroyed
    strictly **before** `engines_[0]` (back-to-front teardown in `~InferencePool()`).
  - Saves `~15.3 MiB` `VmRSS` / `~13.3 MiB` `MemAvailable` with `0` inference-time penalty.
    Copy the handle rather than using `const_cast`.
- **Re-ID `size_with_stride` & `sync_input_from_device()` (and why YOLO omits input sync):**
  - After changing an input or output tensor's dtype (`FP16 -> UINT8` with
    `pass_through = 0`, or `to_fp16` / `keep_native_outputs`), `prepare_input_attr()` and
    `prepare_output_attr()` **must** update `attr.size_with_stride` alongside `attr.size`
    (`>= attr.size`); stale `FP16` `size_with_stride` (`196608` vs `98304` B) corrupts DMA
    bounds.
  - Because `ReidWorker` uses cacheable `system-dma32` input slots written by RGA via DMA,
    `ReidWorker` calls `RknnEngine::sync_input_from_device()` (`dma::DmaSync` read bracket +
    `dma::cache_drop`) before each `rknn_run()`. Without it, healthy BN-folded OSNet
    (`osnet_x1_0_msmt17_bnneck_fused.rknn`, `cos(RKNN, ONNX) > 0.99`) returns a valid vector
    on a slot's first run, then collapses embeddings to `0.96–0.988` from the 2nd run onward.
  - **Why YOLO omits `sync_input_from_device()`:** intentionally **NOT** added to the hot
    50 FPS INT8 YOLO path so detector inference pays zero extra DMA/cache-invalidation
    overhead without a proven need.
- **`sync_output()` & SDK error checking:**
  - `RknnEngine::sync_output()` returns `[[nodiscard]] Status` (checks `ctx_`, slot bounds,
    `rknn_mem_sync()` rc). `YoloDecode` clears output and returns `false` (`out.npu_ok = false`),
    `ReidWorker` skips `extract_embedding`, and both rate-limit `bind_input_slot` / `rknn_run`
    / `sync_output` error logs (`1` and every `64`th failure).
  - `make_reid_engine()` checks `set_core_mask()` `Status` (validating `rknn_core_mask`
    enumerators before casting) and rejects unsupported output dtypes at startup
    (`FLOAT32`/`FLOAT16`/`INT8`/`UINT8` only; `tensor_elem_bytes()` returns `0` for `INT4`
    and unknown types so `setup_outputs()` rejects them cleanly).
- **1.x-era `rknn_api.h` & Toolkit/Python quirks:**
  - Board header lacks `RKNN_QUERY_NUM_OUTPUT` — query output count via
    `RKNN_QUERY_IN_OUT_NUM`. `rknn_init(..., size = 0)` treats the pointer as a path string
    (passing path length reads the path bytes as model data: `"rknn model is too small"`).
  - `rknn-toolkit2 2.5.0` (Colab): no swap allowed -> `12 GB` RAM caps `mmse` calibration
    at `<= 50` 960p frames (`~48 min`). Verify `mmse` actually ran via input
    `scale ~0.004–0.0045` (flat `1/255 = 0.00392157` indicates default quantization).
    Toolkit quantizes outputs to INT8 by default; `RknnEngine` rewrites detector output attrs
    to `FLOAT16` so the runtime dequantizes into zero-copy buffers.
  - Python `RKNNLite` oracle requires raw `uint8` + `img[None]` with **no** `data_format`
    kwarg (3-D input or rejected kwarg silently returns `None`). ONNX FP32 reference
    (`yolov5s_relu.onnx`) requires `0..1` input (RKNN divides by `std=255` internally;
    feeding `0..255` saturates ONNX with phantom detections).

### RGA (`RGA2` / `RGA3`, `librga 1.10.6`)

- **Colour range & matrix contract (`fix/rga-color-range-and-vui`):**
  - `librga 1.10.6` defaults to **BT.601 limited range** when `color_space_mode` is unset,
    silently clipping full-range JPEG shadows (`Y <= 16 -> 16`, gray-ramp MAE `9.02`).
  - Current explicit mapping: `RgaResizer::resize()` uses `IM_YUV_TO_RGB_BT601_FULL` for
    full-range JPEG sources (or `Bt601Limited` / `Bt709Limited` for pre-decoded H.264 via
    `ResizeSrc::color_mode`); `FrameComposer::flush_canvas()` uses
    `IM_RGB_TO_YUV_BT709_LIMIT`; `compose_idle()` uses `IM_YUV_TO_RGB_BT709_LIMIT`.
  - `im2d_type.h` in `librga 1.10.6` lacks `BT.709 full`. **Never** apply a `_FULL` mode to
    the limited-range `IdlePlate`.
- **Three distinct RGA hardware facts (keep separate):**
  1. **Two-pass `RgaResizer::resize()` A/B (`PR-Sweep + PR-P2b`):** Both passes use one
     even aux size and explicit pass-1 rects; verified byte-identical (`fb888b8e20f2badf`)
     on `60` frames scaled to `5760x4320` (4:2:0, `--pool 3`). `ffmpeg -pix_fmt yuvj422p`
     (`2x2:1x2:1x2`) is rejected by MPP, so 4:2:2 two-pass remains unverified.
  2. **Two-pass Re-ID `crop_resize()` (`feat/reid-rga-twopass-crop`):** Detector inputs
     `> 8x..64x` the Re-ID input (e.g. `1280 -> 128x256`) allocate a dedicated unmapped
     RGB888 aux `dma-buf` (`media/dma_heap.hpp`: `system-dma32`, fallback `system`; never
     reuse NV12 `SourceGeom::aux_fd`). `RGA2` handles RGB888 crops (`< 68 px` or `dma32`)
     while `RGA3` handles `> 4 GiB` NV12 paths (`rga_limits::kMinPx = 68` is conservatively
     applied to both sides even though the librga guide lists `68x2`). Without
     `system-dma32`, two-pass crops with a side `< 68 px` fail and count as drops.
  3. **`RGA2` `dma32` gate in `FrameComposer` / `RkmppDrmPool` (`fix/dma-fd-audit-hardening`):**
     RGA2 MMU addresses `< 4 GiB` physical memory only. `RkmppDrmPool::alloc(..., dma32)`
     requests `MPP_BUFFER_TYPE_DRM | MPP_BUFFER_FLAGS_DMA32` (`0x00200000`) for
     `FrameComposer::canvas_` (fallback with warning). `FrameComposer::compose_tile()`
     propagates `tensor_dma32` and refuses `IM_SCHEDULER_RGA2_CORE0` (`log_.error()` +
     `Errc::Failed`) unless **both** `tensor_dma32` and `canvas_.is_dma32()` are true.
- **Core scheduling & stdout banner:** Pass `im_opt_t.core` per `improcess()` call (both
  `RGA3_CORE0` and `RGA3_CORE1` enabled); `imconfig(IM_CONFIG_SCHEDULER_CORE, ...)` was
  removed as a lower-priority thread default. Vendor `librga.so` prints an `rga_api version`
  banner to `stdout` on load.
- **Retired RGA acquire fences / fence fd handoff:** This board's RGA driver ignores
  acquire fences, so a fence fd handoff is not a valid synchronization mechanism on this
  board. Draw -> RGA/CPU ordering is `GpuBoxDrawer::sync_cpu()` only (backing the retired
  fence comment in `include/render/gpu_box_drawer.hpp`).

### MPP (JPEG & H.264) & `h264_rkmpp` / MPEG-TS

- **`MppH264Decoder` packet paths & timeout ABI:**
  - `mpp_put_packet` without an `MppBuffer` takes the copy path and returns
    `MPP_ERR_BUFFER_FULL` when full; attaching an `MppBuffer` blocks in `mpp_poll`.
    `MppH264Decoder` uses the copy path.
  - `MPP_SET_OUTPUT_TIMEOUT` ABI trap: `rk_mpi_cmd.h` documents `RK_S64`, whereas `mpp.c`
    reads 32-bit `MppPollType`. Passing an `RK_S64` object satisfies both on little-endian.
- **`MppDecoder` (JPEG) teardown & error discipline:**
  - Strip `KEY_INPUT_PACKET` and `KEY_OUTPUT_FRAME` task metas on both ports **before and
    after** `mpi_->reset()`, and release buffer holders before `mpp_destroy()`. Closes the
    phase-dependent `mpp_meta: put_meta invalid negative ref_count -1` / exit `Bus error`
    (`6fa82ac`, `3912b2b`).
  - Always check `mpp_frame_init()` and `mpi_->enqueue()`; bad/truncated MJPEG fragments
    without SOI/EOI return `Errc::Failed` (feeding `SourceChannel::dec_err_streak_`,
    `kDecErrMax = 4` -> `Lost`) instead of silent `Ok` with `fd = -1`.
  - Structural JPEG parsing (`core/jpeg_probe.hpp`) walks segment lengths to `SOS (0xFFDA)`
    so EXIF `APP1` thumbnails (`FFD8..FFD9`) never spoof boundaries, and propagates
    YUV420SP vs YUV422SP chroma to `RgaResizer`.
- **`MppH264Decoder` operational traps:**
  - `mpp_put_packet` may block after `eos` without `reset()` (`put_packet()` refuses until
    `reset()`). `MppH264Decoder::reset()` blocks unboundedly waiting for the hardware task
    already in flight — **never call on the RT frame thread**.
  - Split mode (`split_mode = true`) delays picture `N` until AU `N + 1` or `eos` and
    repeats `pts` on empty `eos`; `NetRtspSource` uses split mode **off** (whole AUs).
  - Every `DecodedFrame` must be released before `init()` / `teardown()` / destructor;
    `requeue()` must remain safe after teardown.
  - `get_frame()` can take up to `8 x 50 ms` when skipping frames; `kMaxDpbSlots = 16` risks
    DPB exhaustion on `refs ~ 16` streams.
  - Phone VUI reports `color_range=tv` with implausible `color_space=RGB`/`gbr` on 4:2:0 —
    always apply a height-based fallback (`Bt709Limited` / `Bt601Limited`).
- **`h264_rkmpp` encoder & `MuxSession`:**
  - VFR CBR budgets `bit_rate / nominal_fps` per frame (`nominal_fps = 30` in VFR avoids
    `~20%` overshoot at `30 fps`). Use `LOW_DELAY` drain, `AVDictionary` `rc_mode=CBR`,
    `AV_PICTURE_TYPE_I` + `AV_FRAME_FLAG_KEY`, and unref the preallocated `AVPacket` ring
    **before** `avcodec_free_context()`.
  - Keep `total_frames_sent_` (gates EOF `drain()`) separate from `session_frames_sent_`
    (VFR fallback PTS grid). `RkmppDrmPool` preallocates persistent `AVBufferRef*` wrappers
    for zero per-frame heap allocations in `prep_frame()`.
  - `h264_rkmpp` writes SPS VUI (`video_full_range_flag=0`, BT.709 `1/1/1`) natively without
    an `h264_metadata` bitstream filter.
  - `MuxSession` sets `omit_video_pes_length=0` (cuts `libavformat` demuxer hold by 1 frame:
    `-48.1 ms` @ 20 fps, `-35.9 ms` @ 29 fps), relying on `mpegtsenc`'s automatic
    `PES_packet_length=0` fallback above `65,527` B wire payload (`65,521` B raw H.264 with
    6-byte AUD; verified live up to `110,134` B).

### Mali EGL (`GpuBoxDrawer`)

- **Extension loading & context hygiene:** Load all extension entry points via
  `eglGetProcAddress` with null checks (`libmali` does not export all symbols); match
  extensions as whole tokens (never `strstr()`). Require `EGL_KHR_surfaceless_context` and
  `GL_OES_EGL_image`; keep `<GLES2/gl2ext.h>` for `GLeglImageOES`. Release `EGL_NO_CONTEXT`
  at the end of `init()` and `attach_slot()`.
- **Bounded fence wait (`sync_cpu()`):** Prefers `EGL_KHR_fence_sync`
  (`EGL_SYNC_FLUSH_COMMANDS_BIT_KHR`, removing redundant `glFlush()`). Waits `100 ms`, then
  does **at most 1 retry** (`250 ms`, `flags = 0`) strictly on `EGL_TIMEOUT_EXPIRED_KHR`
  (`350 ms` hard cap), **never** on `EGL_FALSE` (no `EGL_FOREVER_KHR`, no unbounded
  `glFinish()` fallback). Always destroys the sync object; `make_current()` failure triggers
  CPU fallback in `OverlaySink`.
- **2-plane baked glyph atlas (`GL_LUMINANCE_ALPHA`):** Outlines and fills live in
  interleaved `(L, A)` (`256x296x2 = 151,552` B, `3 px` zero border for `GL_LINEAR`) and
  render in **two text passes** (all outlines, then all fills; premultiplied
  `glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA)`). Single-pass per glyph lets glyph `k+1`'s
  outline overwrite glyph `k`'s fill.
- **DVFS counter blindness:** `debugfs mali0 dvfs_utilization` reads idle during live runs
  because the single batched draw call sits below DVFS tick granularity — not a dead drawer.

### FFmpeg 8.1.3, RTSP & Networking (`NetRtspSource`, `rtsp_jitter_pacer`, `RtpClock`)

- **FFmpeg RTSP / H.264 parser traps (checked in installed `129a3cf0d7` source):**
  - `rtpdec_h264.c` forces `AVSTREAM_PARSE_FULL`, holding AU `N` until AU `N + 1` starts
    (`~1` frame interval inside `av_read_frame()`, invisible to pipeline latency). Disabling
    the parser returns bare FU-A fragments without start codes or RTP marker / FU-A end bits.
  - `rtsp_transport=tcp` passes `timeout` (`4000 ms`) to `tcp.c` as `rw_timeout`, while
    `ff_network_wait_fd_timeout()` polls `AVIOInterruptCB` every `100 ms`. TEARDOWN uses its
    own `500 ms` deadline ignoring stop flags; `avformat_open_input()` frees ctx on failure.
  - `getaddrinfo()` in FFmpeg `tcp.c` blocks uninterruptibly (prefer numeric IPv4 for
    `rtsp://`; HTTP `BufferedSocket` uses bounded `getaddrinfo_a` in `100 ms` slices).
  - RTP loss is only logged (`RTP: missed N packets`) and caught via decoder `errinfo`. With
    one video stream (`allowed_media_types`), `rtpdec.c` computes `pts` from RTP timestamps
    without needing RTCP SR (`clock_resyncs=0` does not prove SRs arrived).
- **Jitter buffer & `RtpClock` invariants:**
  - When `B > 0`, **any AU (unit) `> 512 KiB`** in the jitter buffer is refused as corrupt
    and resets the decoder (vs. `4 MiB` at `B = 0`). `24` ring slots cap zero-jitter rate at
    `45 fps` @ `500 ms` or `60 fps` @ `350 ms`. The `25` unit buffers reserve `64 KiB` and
    grow once to `512 KiB` without shrinking (`12.5 MiB` max per source). `StackThread` keeps
    the pacer stack at `512 KiB` (avoiding `8 MiB` locked by `mlockall(MCL_FUTURE)`).
  - The timed wait in `platform/rtsp_jitter_wait.hpp` must wake strictly on `rx_done`
    **change** (level-testing `rx_done == true` spins). `notify_one()` runs unlocked only
    when empty, on resync, or on `due_changed_or_overflow()`.
  - `underruns` counts only units popped `> 5 ms` past `cap_us + B`. `RtpClock` rises by
    `1/128` capped at `100 us`/unit (`3.0 ms/s` @ `30 fps`, resyncs `> 2 s`); `aoi` and
    `skew` are **not comparable** with pre-`RtpClock` or pre-cap-change builds.
- **TCP / VFR / fan-out traps:**
  - `TcpPullServer::write_packet()` uses a chunk-wide deadline + `POLLOUT` drain loop
    (`WriteCtx`) because `libavformat`'s `flush_buffer` drops unsent tails on partial `send()`
    and restarting `SO_SNDTIMEO` per partial write lets slow viewers stall past `15 s`.
  - Probing VFR MPEG-TS with `ffmpeg -f null -` emits false `"non monotonically increasing
    dts"` warnings (`tbn=1/30` from `nominal_fps=30`); pass
    `-fps_mode passthrough -enc_time_base:v demux`.
  - `ts_fanout` syncs on 3 `0x47` bytes and pads cut packets on upstream close with `0xFF`
    stuffing (`ts_framing.hpp`).

### RT-Linux, Camera & Toolchain Traps

- **RT kernel & `cyclictest` records (`#33` vs. `#40`):**
  - Board runs `5.10.226-preempt #7 SMP PREEMPT` (`isolcpus=4-7 nohz_full=4-7 rcu_nocbs=4-7
    irqaffinity=0-3`) with a `350 us` `cyclictest` gate in `scripts/run_bench.sh` (vs.
    `642 us` on stock `PREEMPT_VOLUNTARY`).
  - While the earlier `soft-rtos` note attributed `218–281 us` peaks to accelerator hardirqs
    on `cpu4-7`, the later B3 IRQ-affinity A/B run reached `138 us` with **none** of the
    seven accelerator IRQs on `cpu4-7` (medians `61` vs `59 us`), leaving that attribution
    unconfirmed; `scripts/isolate_rt.sh` stays on **layout A**.
- **RT threads & memory locking:** Run `configure_rt_allocator()` (`mallopt`) before the
  first thread, `mlockall(MCL_CURRENT|MCL_FUTURE)` after `Pipeline` ctor, and
  `prefault_current_thread_stack(128 KiB)` per RT thread. `pin_current_thread_rt()` sets
  `SCHED_FIFO | SCHED_RESET_ON_FORK` on A76 (`4–7`) so child threads (`libanl`) start
  `SCHED_OTHER`; spawn `SourceProber` before pinning `pipeline main` (`cpu 4`, prio 80), and
  pin `AsyncLogSink`, `ReidWorker`, and `NetRtspSource` worker explicitly to A55 (`0–3`).
- **USB camera & CLI quirks:** `/dev/video20` auto-exposure ties FPS to lighting (`{20, 25,
  30}` discrete firmware states, no `exposure_auto_priority`, steady max `~25 fps` under
  test light) — never compare timings across lighting/kernel eras. Put `timeout` **inside**
  `sudo` (`sudo` does not relay signals from its own process group). Piping `stdout`
  block-buffers it, visually interleaving unbuffered `stderr` MPP deinit lines.
- **Compiler, CMake & Lint traps:**
  - GCC 10.2 (`aarch64`): no FP `std::from_chars` (use `strtof`); rejects
    `-mcpu=cortex-a76+cortex-a55` (use `-mtune=cortex-a76.cortex-a55`); rejects `= {}`
    default for nested structs with member initializers inside their enclosing class.
  - `clang-tidy-11` rejects dotted `-mtune=...cortex-a55` (stripped per run);
    `clang-tidy==23.1.4` lacks `canonicalDecl()` dynamic matcher; `util-linux 2.36.1`
    `taskset -c --` executes `--` as the program (omit `--`).
  - Pass `a76_slot.sh` via `CMAKE_RULE_LAUNCH_COMPILE` (global property), never
    `CMAKE_CXX_COMPILER_LAUNCHER` (pollutes `compile_commands.json`); unset
    `PKG_CONFIG_PATH` for the `AV` check so `-DFFMPEG_PKGCONF_DIR` wins; `rules_lint.sh`
    `sdk-include` blocks `<rga/...>` and bare MPP headers; `tidy_cache.py` `dir_stamp()`
    must not swallow `OSError` (risks false cache hits).

### Rejected Dead-Ends

Do not re-derive any approach already disproved by board ablation or specification:

1. **Cutting RTSP AU on a short FU-A fragment / `AVSTREAM_PARSE_NONE` bypass (`#64`):**
   `rtpdec_h264` emits bare FU-A fragments (`20` median / `49` max per picture) without
   start codes or RTP marker / FU-A end bits on `AVPacket`. Cutting on `< 1188 B` fragments
   is not guaranteed by RFC and truncates frames.
2. **Adaptive jitter target or `±2–5 %` soft pacing on periodic Wi-Fi sawtooth (`#64`):**
   Induces oscillation, micro-freezes while the target grows, and conflicts with
   `EncodePacer`. Fixed `cap_us + B` with immediate late decode is kept.
3. **Assuming RTSP alone removes input pauses without pacing (`#55`, `#58`, `#60`):** Raw
   RTSP counted `101–126` pauses `> 60 ms` per `60 s` vs. `89` on MJPEG (`16–17` vs
   `10 Mbit/s`); `Udp RcvbufErrors` stayed `0` in 2/3 lossy runs, dropping the larger
   receive-buffer hypothesis. Smoothing belongs in `--rtsp-jitter-ms` + `tcp`.
4. **`misc/osnet_x0_25_market.rknn` for Re-ID (`#24`):** Collapses same-person and
   different-person cosine similarities into `0.896..0.933` under INT8 quantization.
5. **Global / conditional Gamma 3.0 & adaptive band-median gain (`#03`):** Cut dark
   detections `310 -> 261 (-16%)`, killed stable `cls 58` (potted plant), lowered bright
   confidence (`0.448 -> 0.382`), added noise revivals, and invalidated INT8 calibration.
6. **Lock-free NPU slot-state handover (`#08`):** `rknn_run` and postprocess already run
   unlocked; atomic `QUEUED -> DONE` handover yields unmeasurable gain while risking
   memory-order and `pool_discard` reuse races.
7. **`std::optional` -> `std::unique_ptr` in `Pipeline` (`#16`):** Violates no-heap style
   and adds indirection in race-sensitive gating for only 4 of 17 composition-root includes.
8. **NEON `collect_head` / `draw_boxes_cpu`, `ci_find -> std::search`, optimistic `recv()`
   (`#22`):** `collect_head` is already `~0.1 ms` (channel-major, hardware `fcvt s0,h0`);
   `draw_boxes_cpu` does Porter-Duff alpha RMW (incompatible with `vst3_u8` overwrite) and
   already has CPU/GPU parity; `ci_find` has no locale/alloc issue; optimistic `recv()`
   breaks bounded-window timeout semantics.
9. **RGA `importbuffer_fd()` handle cache (`#39`):** Stand-alone `3 x 1920`-job A/B
   measured `<= 0.005 ms` median delta (`1.744–1.762` vs `1.746–1.758 ms`), far below the
   `0.3 ms` needed to justify a `PiMutex` cache and fd-reuse invalidation.
10. **Moving accelerator/NPU IRQs to A55 (`layout B` in `isolate_rt.sh`, `#40`):** `3`-pair
    ABAB gave `61` vs `59 us` median `cyclictest` (within spread, B3 hit `138 us`) with
    unchanged `step_p99`; layout A kept.
11. **`mpv` `--untimed`, `--hwdec=auto`, `dxva2-copy` default, and
    `+nobuffer+noparse+nofillin` (`#55`):** `--untimed` triggers `(Buffering)` every
    `2–3 s`; `--hwdec=auto` creates 4 probe devices; `dxva2-copy` is slower on HD 3400 and
    fails init on GM965; `+nobuffer+noparse+nofillin` won 2/3 paired GM965 replicates and
    lost 1 (overlapping spreads).
12. **`SCHED_OTHER` helper thread for `getaddrinfo_a()` (`#37`), single-pass baked glyphs
    (`#29`), CRTP-tag tidy rule (`#39–#40`), `NOLINT` on oversized `OptionRegistry` ctor
    (`#15`), and `const_cast` workarounds (`#20`, `#39`):** Disproved by ablation
    (`SCHED_RESET_ON_FORK` already keeps `libanl` `SCHED_OTHER`), rendering overlap,
    missing `canonicalDecl()` matcher, or project rules.

## Open Risks & Unverified Edges

Only genuinely unresolved risks are carried forward here (already-fixed items such as
`kSkipMax == kErrStreakMax == 4` from PR `#162` and `100 ms` `EMFILE/ENFILE` backoff in
`ts_fanout` are omitted):

- **Startup/shutdown & transport edges (`#35`, `#37`, `#38`, `#46`):**
  - An exception during `InferencePool::setup_io_shared()` skips `~InferencePool()`,
    leaving forward (unsafe) `std::vector` destruction order (`engines_[0]` destroyed
    before duplicate importers; startup-failure path only).
  - MPP behavior after a failed `info_change` buffer allocation (`mpp_buffer_get`) is not
    hardware-verified (code review shows `SourceChannel` clears `dec_ready_`, detaches, and
    re-initializes a fresh `MppDecoder`, so the pipeline does not rely on repeated
    `info_change`).
  - `~BufferedSocket()` waits without bound if `gai_cancel()` returns `EAI_NOTCANCELED`
    (bounded only by `/etc/resolv.conf` `timeout x attempts` to avoid UB freeing
    glibc-owned memory).
  - Possible TS-packet truncation in `ts_fanout` on upstream close before viewer resync:
    `fix/ts-fanout-and-pr161-polish` added `0xFF` stuffing (`ts_framing.hpp`) verified on
    loopback, but real-player playback across the padded seam and rollout to the installed
    `/usr/local/bin/light-ai-fanout` service remain unverified.
  - `rknn_dup_context()` concurrent multi-core execution and teardown order remain
    empirically verified on `librknnrt 2.5.0` only (official RKNN2 SDK PDF section `5.3.4`
    was not readable — re-verify on any `librknnrt` upgrade).
- **Colour range & VUI follow-ups (`#56`, `fix/rga-color-range-and-vui`):**
  - `--reid-thr 0.62` has not been re-validated on `IM_YUV_TO_RGB_BT601_FULL` tensor pixels
    (`crops = 0` in live smoke).
  - `-2.8 %` live FPS dip (`48.45 -> 47.11` mean over 4 runs) is not attributed (`rga` and
    `infer` stayed flat at `0.9..1.0` / `25.5..25.9 ms`; network phone delivery varied).
  - Accepted waiver on tracker `lag_p90` regression (`+1.13 px`, `11.304 -> 12.434 px`,
    present even without the `12` new detections) and single borderline `cls 72` drop;
    tracker / `BoxFilter` re-tuning and Layer B fixture re-cut are deferred.
  - Visual rendering of the new H.264 SPS VUI (`tv`, `bt709`) on Windows 10 / Intel GM965
    has not been re-checked live.
- **Hardware H.264 decoder edges (`#57`, `feat/mpp-h264-decoder-and-dmabuf-source`):**
  - Non-throttled warning on pre-decoded frames without a `dma-buf` (does not increment
    `SourceChannel::dec_err_streak_`).
  - `DPB = 16` (`kMaxDpbSlots`) was exercised only on `refs=1` and synthetic streams;
    high-reference (`refs ~ 16`) H.264 streams risk DPB exhaustion.
  - `Bt601Limited` / `Bt709Limited` numeric colour accuracy, `errinfo` / `discard` drop
    paths under controlled loss, and full-DPB (`16` held buffers) RAM budget with `RKVDEC`
    live (`~415 MiB` projected at `1080p`) are not hardware-verified.
- **RTSP source & jitter-buffer edges (`#58`, `#63`, `#64`):**
  - Post-loss freeze reached `1.58 s` — close to the `2 s` frame-thread stall-detector
    threshold (a longer GOP or second loss turns a freeze into a detach/re-attach).
  - MPP decoder threads are not pinned to A55 (only the `NetRtspSource` worker thread is).
  - `Udp RcvbufErrors` jumped `+2123` on relay disconnect (suspected unread socket before
    prober teardown; unverified).
  - Stall detector detaching while the RTSP worker thread is still alive was not exercised.
  - `512 KiB` AU ceiling at `B > 0` stalls streams with huge I-frames (refused as corrupt;
    `B = 0` allows `4 MiB`).
  - Jitter-ring buffers (`25` per `rtsp://` source) grow once from `64 KiB` to `512 KiB`
    and never shrink across reconnects (`12.5 MiB` worst-case steady state per source on
    long 24/7 runs).
  - `RtpClock` `100 us` rise cap and `udp`/`auto` with jitter buffer on have not been run
    live; `EncodePacer` `p25` lean on symmetric jitter for `< 30 fps` sources is unmeasured.
- **Re-ID, DMA & hardware-fault edges (`#68–#72`, `#74`):**
  - `size_with_stride` fix and `sync_input_from_device()` were not ablated separately.
  - Hardware fault-injection for `EGL_TIMEOUT_EXPIRED_KHR` fence retry and `RGA2 >= 4 GiB`
    non-`dma32` guard has not been exercised.
  - Multi-prototype Re-ID gallery, `BoxFilter` size profile, `kSwitchExtra`, and 2-hit
    `UnboundNew` confirmation have not yet been replayed on the 2-camera people clips or
    live multi-person scenes.
  - Minor residual edges: landscape `> 4:3` source rotated by `AutoOrient` uses less of
    `640x360` than of `640x480` (use explicit `--src-rot`); exact `65,521 B`
    `PES_packet_length=0` boundary untested; `cmp_max` bimodality root cause unattributed.

## Condensed Decision Log

Chronological milestones `#01–#83` (through `fix/cross-subsystem-boundary-hardening`). Raw multi-run
tables, superseded boilerplate, and patch-script postmortems are omitted; full raw history
remains in `git log -p docs/state.md`.

## INT8 build history (rknn-toolkit2 2.5.0, Colab)

- **`#01` Model lineage (`misc/`, Colab `rknn-toolkit2==2.5.0`, `artifacts/Untitled2.ipynb`
  transcribed in `M2.4-b (c)`, 34 code cells, confirming zero `runs/train` / `best.pt`):**
  - `yolov5s_relu.rknn`: FP16 non-quantized accuracy reference (`yolov5s_relu.onnx`, `28.9 MB`).
  - `yolov5s_relu_int8.rknn` (v1, default KLD, superseded after night ALARM: `~17 px` box
    shift, `dconf -0.04`).
  - `yolov5s_relu_int8_mmse.rknn` / `_v2.rknn`: `mmse`, 50 frames (`dataset_mix`); working
    model `2026-10-30..11-01`, superseded by `v5`.
  - `yolov5s_relu_int8_v3.rknn`: 60 day-4 daytime frames, canonical `1/255` (`0.00392157`)
    scale; closest INT8 fidelity to FP16 on small day objects, lower cup recall.
  - `yolov5s_relu_int8_v4.rknn`: `mmse` (`channel`, opt level 3, `48 min` on 50 frames of
    `dataset_day3`); day/dusk parity with v3 (dusk mean `0.491` vs `0.478`), isolated night
    single-frame collapse on `n2_cal_0040` (`cls 56`: v3 `0.3574`, mmse `0.3808`, v4 none;
    zone trace 20/23, 19/23, 20/23).
  - **`yolov5s_relu_int8_mmse_v5.rknn`** (working model, `md5 7c5656dd6aace3d186cc832c1501d8a8`,
    2026-11-01): `mmse` on mixed 30 night + 20 day frames. Sheds night noise tail vs v4
    (`385 -> 364` at conf `0.18`, upper bands identical, `0` class flips across `376` matched
    day boxes).
  - **Four-way day A/B (`M2.4-b (a)`, 2026-11-01):** FP16 infer `29.7–30.4 ms` vs INT8
    `~22.06 ms` (`+35–38%`), all camera-bound at `~25 FPS`. `mmse` boosts real cup recall
    (`90%` vs `13%` FP16) while under-scoring bowl/vase; night stability (`49/50`) drove the
    `mmse` / `v5` choice.
  - **`fp16-reference check`, v5 NIGHT half (2026-11-01, 600 frames each, `/dev/video20`,
    conf `0.25`, `--core 7`):** v5 == FP16 on main profile (chair `0.84–0.86` vs `0.86–0.89`,
    plant parity, blue vase labeled "bowl" `0.636` vs `0.727` median at `100%` presence,
    bottle labeled "vase" `93%` vs `100%` threshold edge); boxes within `~3 px`, `0` empty
    frames; infer `23.9–24.6` vs `29.4–30.5 ms` (`~20%` INT8 gain), sum `~39.8 ms` (`~25.2 FPS`).
- **`#02` INT8 vs FP32 validation (2026-10-26, `yolov5s_relu_int8_v2`, 50 `dataset_mix`
  frames):** `v2` matches ONNX FP32 within pixel geometry (`mean |dscore| 0.028`; `86/89`
  `96.6%` matched at `0.25`, `89/89` `100%` at `0.18` board conf); zero losses `>= 0.30`.
  Dark blindness (`n2_cal_0096`, `n2_cal_0152`) is identical in FP32 and INT8 (data/scene
  problem). Live night A/B still hit v2 ALARM (`-0.045`, vase missed), superseded by v3/v5.
- **`#03` Night session findings & dataset map (2026-10-26..30):** Documented datasets
  (`dataset_day2`, `dataset_day3`, `dataset_dusk` — exclude AE-settling `cal_0000.ppm`,
  `dataset_night` legacy row-tear dump, `dataset_mix`, v3 day-4 dump; no retrained FP32
  exists). Classified dark frames (backlit alive, gamma-revivable, row-tear dead) and
  rejected Gamma 3.0 & adaptive gain (see Rejected Dead-Ends).
- **`#04` NPU pool probe (2026-10-31, `tools/bench_npu_pool.cpp`):** 1x `rknn_init` + 2x
  `rknn_dup_context` pinned to cores `0/1/2` scaled `2.40–2.86x` (`22.5 ms` serial ->
  `9.39 / 7.86 ms` effective, `~67%` per core, DDR-bound). Prod `~29.5 ms` vs pure `22.5 ms`
  reflects `~7 ms` DDR contention with live capture/RGA/encode. Projected `yolov5m`
  (`~85 ms/core`) at `~30–35 ms` effective (`~20+ FPS`) at `+2` frames latency.
- **`#05` Pool oracle verification (2026-11-01, `tools/oracle_check.py`):** Verified 3-worker
  pool against RKNNLite on `--dump-cal` PPMs + `--box-log` (`base 7/8`, `pool 9/11` matched,
  `0` confident unmatched, `0` phantoms, `dconf <= 0.0003`, `IoU >= 0.94`; only residual was
  threshold-edge `cls 60` at `0.26–0.28`). Corrected throughput accounting: wall-clock
  `pool3 == pool1` (`~20 FPS` source-bound), while `45.9 ms` is the 3-frame in-flight window.
- **`#06` Pure-infer figure registry (reconcile, `M2.6 (c)`):**
  - Working formula: `prod_shown_infer ~= pure_infer + DDR contention + pacing-stall share`.
  - Isolated `tools/bench_npu` (`11-01`, `960p` INT8, quiet): **`15.67 ms` @ `--core 7`**
    (reconciles `15.4 ms` `720p` within `2%`, `1.40x` over `22.06 ms` @ 1 core);
    `tools/bench_npu_pool` serial core0: `22.5 ms`.
  - Prod steady-state (`960p` INT8): `~29.5 ms` (`22.5 + ~7 ms` DDR); `10/9/10%` NPU load
    across 3 cores; `~8%` user CPU (`vmstat`); Mali GPU counter-blind; `-mcpu=cortex-a76
    -mtune=cortex-a76.cortex-a55` A/B neutral (`~20.0 FPS` camera-bound).
- **`#07` Shutdown observations (2026-11-02 -> CLOSED 2026-11-09):** Phase-dependent
  `mpp_meta: put_meta invalid negative ref_count -1` / `mpp_mem_pool_put` and exit `Bus error`
  on Ctrl-C fixed by `b8b0bab` (`NetEncoder` EOF drain), `7c0d6d9`, `6fa82ac` (`MppDecoder`
  strips port task metas before and after `mpi_->reset`), and `3912b2b` (`NetEncoder`
  preallocated `AVPacket` ring drained before `avcodec_free_context`). Re-verified on 20x
  teardown loop and multi-connect runs (`0` warnings, exit `0`).
- **`#08` Pipeline unification (2026-11-03, `50ff7d4`, `4b50a36`, `11d6d67`):** Added
  `FrameTrace`, unified `pool 1` as a 1-slot ring (removing the duplicated single-context
  branch, `-168/+29`), introduced single-thread `PubFifo`, rejected lock-free slot-state
  handover, and measured `--pool 1 --core 7` (`22.5–23.5 ms` infer, `~39.6 ms` sum) as the
  lowest-latency single-camera mode.
- **`#09` Encoder lock split, mux decoupling, viewer gating & tidy pass (2026-11-03,
  `dbc6fbc`, `6535c60`, `0693149`):** Moved `prep_frame()` outside `mx_`; decoupled muxing
  onto `serve()` via a packet queue (PTS stamped before queue); added atomic viewer gating
  (`enc = 0.0` with no viewer while recognition continues); established lighting as a live
  test variable (auto-exposure `20 -> 25 FPS` dark vs light); split oversized `serve()` and
  reversed the earlier "no split" verdict for `run()` / `yolo_postprocess()`.
- **`#10–#11` Trail session & M6 closure (2026-11-04, `92bfa25`):** Verified M3.11 trails
  (`25.0 FPS`); split `run()` and `publish_oldest()` under tidy's 20-var / 200-line limits
  (`0` findings across 11 files); fixed a pre-existing stack-buffer overflow in the trail
  path (`samp[16]` passed with `dst_cap = 20` to `Tracker::recent_points`, clobbering return
  address at `n >= 61` history points -> `samp[20]`).
- **`#12` `fp16-reference check`, v5 DAY half (2026-11-04, closed):** Live 600-frame pair
  (`/dev/video20`, `960p`, daylight, `--core 7`, `pool 1`): v5 infer `23.5–23.8 ms` vs FP16
  `27.4–27.5 ms` (`~15%` gain), sum `39.7–40.1 ms` (`~25.2 FPS` both, cam-wait mirrored the
  infer delta). Chair / plant / blue vase at `100%` presence (`-0.02..-0.03`); bottle
  `32/40` vs `39/40` entirely at the `0.25` threshold edge (`0` losses `>= 0.30`). Closes
  `M2.6` with `int8_mmse_v5` as working model.
- **`#13` Tracker coasting fix & tidy gate (2026-11-04):** Diagnosed ID churn (`v = -926
  px/s`) as Kalman coasting during miss streaks (trails already received facts only). Added
  `kVClampPxs = 500` and `kMissVDrop = 90` (`0.90x`/miss; later `predict()` stops coasting
  at `miss >= 2`), holding `id=5` `240` frames live. Wired `scripts/tidy_run.sh` as a
  fail-closed gate in `scripts/build.sh` with `BUILD_TYPE` override.
- **`#14–#16` Audit batch of 7, parameter layer & include-graph revision (2026-11-07..08,
  `dc84c6c`, `5e1ab67`, `85cff49`, M3.6 A–E):** Added RAII `RkmppDrmPool<N>`, ctor
  exception guard after `workers_`, restored `kIoUGate (30)`, CPU/GPU draw & Porter-Duff
  trail alpha parity, `--frames` `>= 1` validation (`0` = run until Ctrl-C); extracted
  `OptionRegistry` + `ConfigFileLoader` (split ctor without `NOLINT`); moved `config/` and
  `Timings`, trimmed transitive includes, declined `optional -> unique_ptr`, and later
  extracted `BoxMapper`/`BoxSmoother` `.cpp` files.
- **`#17–#18` Full P0/P1/P2 audit & auto-geometry pass (2026-11-09, `fix/audit-p0`):**
  Closed teardown races, propagated YUV420/422 chroma + ARM64 cache/DMA sync brackets,
  exact `LbGeom` clamping, replaced `<map>` with zero-heap `std::array` tables; adopted
  ARMv8.2 `__fp16` decode, table-driven `ApplyFn` option dispatch, zero-alloc `AVBufferRef*`
  pool, `TcpPullServer`, structural JPEG validation, and automatic source geometry
  (abolishing `--w`/`--h`; live phone `http://<phone-ip>:8080/video` `720x1280` -> `368x640`
  at `30.5–31.6 FPS`).
- **`#19` P3 dedup, M5/M5.1–M5.4 closure & `OverlaySink` (2026-11-10, `d7591de`, `59e405e`):**
  Shared `jpeg_probe.hpp` / `box_math.hpp`; per-source `SourceSlot` + `LbGeom` gray refill +
  selective `pool_discard(src_idx)`; extracted `OverlaySink`; added `2x1` (`1280x480`) and
  `2x2` (`1280x960`) multi-view composition (`enc 0.9–1.3 ms`); non-blocking round-robin
  source polling + TCP backlog drain raised 2-cam throughput `39.81 -> 51.83 FPS`; `256 KiB`
  `kSockBuf`, complete-JPEG readiness, `drain_done_slots()`, and skip-draw when `boxes_.n ==
  0` cut `enc` to `0.6–0.9 ms` (`49.75 FPS`, `0` fence timeouts, `0` corrupt flashes).
- **`#20–#22` NO SIGNAL idle stream & external audit rounds (2026-11-12, `58d0ad6`,
  `1fec17d`, `455cd08`):** Added canonical canvas & zero-copy `NO SIGNAL` `idle_pool_`
  (initially `stb_easy_font`, honoring the `const_cast` ban via a fixed copy buffer;
  superseded by DejaVu in Stage C); fixed `TcpPullServer::write_packet` partial-send drop
  and M5 busy V4L2 node reservation; modernized idioms (median-of-5, `std::clamp`, narrow
  `string_view`, integer `from_chars`), added A76 pinning (`cpu 4–7`, `49.4 FPS`), and
  rejected NEON / `std::search` / optimistic `recv()`.
- **`#23` Stages 4–7 architecture & verification (`fix/audit-p0` @ `3ccd8ae`, PR `#73`,
  2026-11-13..17):** Decomposed `NetEncoder` (Stage 4: `EncoderConfig`..`SessionWarmup`,
  `= default` dtor, `200 ms` warmup) and `NetMjpegSource` (Stage 5: `ByteWindow`..
  `MjpegSlotPool`); Stage 6 split analytics/reporting + 2-pass tidy (`Threshold: 20`) +
  NVMe `storage_guard.sh`; Stage 7 unified `Status`/`Errc`, startup-only `throw_on`, exit
  codes `0..3`, `retry_listen()`, 3-head validation, and `noexcept` frame/thread paths
  (`49` unit suites / `7,307` checks, `4` TSan suites).
- **`#24` Audit P1 hardening, callouts & Re-ID (`fix/audit-p1` Stages 1–6, PRs `#74–#80`,
  2026-11-17):** Stages 1–4 hardened `BitmapFont`, `RknnEngine`, `StopFlag` wakeup +
  `TcpPullServer::abort_client()` (`19 s -> 4.25 s`), `H264Encoder::drain()` `LOW_DELAY` +
  `SessionPtsFilter`, `Tracker` (`kMaxMiss = 6`, `kHpDecayStreak`), `YoloDecoder`
  `stable_sort` NMS, and `BoxSmoother` (`cls != 0`). Stage 5 added `GlyphFont` + EN/RU
  non-overlapping callouts. **Stage 6 (`8c6b879`, PR `#79`)** added `GlobalTrackTable`,
  `BasicReidQueue` + `ReidWorker`, `RgaResizer::crop_resize()` (`RGA2`), `--src-rot`,
  `--reid-model`, `--reid-thr 0.62`, and 4-source `2x2` grid; validated
  `osnet_x1_0_imagenet.rknn` (`~6.1 ms/crop`) and rejected `osnet_x0_25_market.rknn`.
  PR `#80` added `AutoOrient`, `CalloutHistory` hysteresis, and default `--reid-model`.
- **`#25` Post-P1 operational hardening & Track A drills (PRs `#82–#83`, `fix/track-a-polish`,
  2026-11-17):** Added `--log-level`, `scripts/light_ai.ini.example`, and `scripts/run.sh`
  (unprivileged user launch via `video`+`render` groups); fixed `TcpPullServer::write_packet`
  chunk-wide deadline (`WriteCtx`, dropping stalled viewer cleanly at `15.7 s` instead of
  `21.7+ s`); verified `PacketQueue` overflow, USB replug (`39.90 FPS`, `1` recovery), and
  2-cam live people Re-ID (`http://<phone-ip>:8080/video` + USB, `49.92 FPS`, cross-camera
  `G=1` hand-off).
- **`#26–#27` Audit P2 PR 3 (`#91`) & follow-ups (`#97`, 2026-11-19..20):** Added
  `core/rga_limits.hpp`, stride propagation, `ParamSetCache` NAL-walk `is_idr`,
  **`core/box_filter.hpp` (`6dc6a14`)** (unified One-Euro + backlash dead-zone display
  filter cutting static `chair (56)` jitter mean `1.60 -> 0.95` px, p90 `4.25 -> 1.87` px;
  standing person `1.65 -> 1.01` px, p90 `2.95 -> 2.61` px in `tools/person_jitter.cpp`),
  plate-free DejaVu callouts with `--label-scale 1..4` (11 px default), float
  `CalloutItem::outline`, `constexpr` `BoxFilter` sets, and `sizeof(Pipeline) <= 4 MiB`
  `static_assert`.
- **`#28` Audit P2 Stage A (`fix/audit-p2-a`, `#106`, 2026-11-20):** Aligned VFR
  publish-time PTS comments, pruned dead `clipped`/`occluded` Re-ID fields (kept early
  refusal tested in `check_ch9_reid_gating`), added `noexcept` markers, and deleted unused
  accessors including `ReidWorker::feat_dim_` (eliminating pre-lifetime write UB).
- **`#29` Audit P2 Stage C (`fix/audit-p2-c`, `#108`, 2026-11-20):** Moved CPU overlay
  raster to `core/overlay_raster`; baked outlines into a 2-plane `(L, A)` `GL_LUMINANCE_ALPHA`
  DejaVu atlas rendered in 2 text passes (`kVertsPerCallout 1686 -> 384`, `sizeof(Pipeline)`
  `-208 KiB`); moved `IdlePlate` `NO SIGNAL` onto DejaVu (`158x22`, centered) and removed
  `BitmapFont` / `stb_easy_font.h`.
- **`#30` Audit P2 Stage D (`fix/audit-p2-d`, `#110`, 2026-11-20):** Added
  `core/perf_clock.hpp`, deduplicated `NetEncoder` publishers (`enter_session` /
  `compose_and_encode`), replaced 15-arg `RgaResizer::resize()` with struct params, unified
  `resize_into_slot()` and `NetMjpegSource::feed_part<Wait>`, and extracted
  `core/perf_reporter`.
- **`#31` Audit P2 Stage E (`fix/audit-p2-e`, `#112`, 2026-11-21):** Moved all root headers
  and `.cpp` files into domain folders (`app/`, `sys/`, `media/`, `npu/`, `render/`, `core/`,
  `source/`, `net/`, `config/`), renamed all 9 legacy `.h` headers to `.hpp`, and enforced
  one-way dependencies (`core <- config, media, sys <- source, npu, net <- render <- app <-
  main`) with stripped binaries `cmp`-identical (`light_ai` and `light_ai_tests`; symlink vs
  physical NVMe path difference noted for `__FILE__`). The full 65-line `Old -> new` rename
  table referenced by `AUDIT_REPORT.md` and `docs/roadmap.md` is recoverable via commit
  `00a8c26` (`git show 00a8c26:light_ai/docs/state.md` / `git log -p docs/state.md`).
- **`#32` Audit P2 pre-master tails (`fix/audit-p2-tails`, `#117`, 2026-11-21):** Verified
  `cmp_max` bimodality as pre-existing variance (not Stage D); added bounded `getaddrinfo_a`
  DNS (`BufferedSocket`), dynamic re-attach on source geometry change (`SourceChannel`),
  `sdk-include` lint rule, enumerator-safe `set_core_mask()`, `8x` Re-ID ratio guard
  (later extended to 64x in `#50`), and MJPEG body-start `PartDeadline`.
- **`#33` `soft-rtos` platform extraction & Phases 1–4 (`#119`, `#123–#130`, PRs
  `#127–#128`):** Extracted `platform/` (`JoiningThread`, `BufferedSocket`, `TcpPullServer`)
  and `app/` stage owners (`SourceSupervisor`, `Preprocessor`, `AnalyticsStage`,
  `StreamOutput`); added `scripts/isolate_rt.sh`, Stage F async `StreamOutput` (`SCHED_FIFO`
  60), capture `cap_us` + `300 ms` `BasicPacketQueue` age bound, stack prefault + `mallopt`,
  lock-free `AsyncLogSink` + `PiMutex`/`PiCondVar`, `SdWatchdog` (`WatchdogSec=5s`), and
  `5.10.226-preempt #7` kernel (`isolcpus=4-7`, native NVMe hwmon, `cyclictest` `642 ->
  218–281 us`, `350 us` gate). 1-hour A/B stress on `5.10.226-preempt`: `89,830` frames
  (`24.94 FPS`), `0` deadline misses, `0` page faults, `0` `qflush`, stable `~328 MiB` RSS.
- **`#34` Post-RTOS sprints, streaming stabilization & fan-out (PRs `#134–#141`):**
  Sprint 3 (`#134`) expanded to 6-slot NPU pool, both RGA3 cores, P5->P3 `YoloDecoder`,
  `64` global tracks, `16` tracks/cam, `BoxFilter` `dt >= 1e-3f`. PRs `#135–#137` added
  `SessionPtsFilter::rebase_flushed_key()` (`0` PTS jumps across 200k fuzz; `3h 48m` 2.4 GHz
  Wi-Fi soak with `0` `(Buffering)` / `0` drops; loopback `111.7 ms` 1-cam / `125.8 ms`
  2-cam). PRs `#138–#139` ran 4-source `89.01 FPS` soak and verified Stage 10 `EncodePacer`
  backpressure (`~360 kbps`, `qflush=0`). PRs `#140–#141` switched `SourceSet::wait_any()`
  to `::poll(2)` (`eagain ~1500 -> 0`), added `[perf] reid`, and shipped `modules/ts_fanout`
  (`:1234 -> :1236`, A55 `0.1%` CPU, `1500 ms` idle grace).
- **`#35–#38` Audit PR C, Hotfixes 1/2a/2b, Build acceleration & PR-P2a:**
  - **PR C:** Migrated 47 classes to CRTP `NonCopyable<T>` / `NonMovable<T>` (`-148` lines).
  - **Hotfix 1 (4 P0s):** Fixed `BasicSourceSet::stalled()` `out.src`, `MppDecoder::decode()`
    null-packet guard, `ts_fanout` `100 ms` `EMFILE`/`ENFILE` epoll backoff (`3.00 -> 0.00 s`
    CPU), and `BufferedSocket::send_all()` `5 s` cancellable deadline.
  - **Hotfix 2a (15 P1s):** Back-to-front `~InferencePool()`, `GpuBoxDrawer::make_current()`
    CPU fallback, `TensorRef::dma32`, `mallopt`/`mlockall` ordering, `TcpPullServer` accept
    hardening, `SdWatchdog` `WATCHDOG_PID` check, `BasicPreviewRing` lock-free swap,
    `BasicPacketQueue` unlocked notify, `ts_fanout` 3-byte sync.
  - **Build acceleration:** `BUILD_ON_A76=1` (`a76_slot.sh` via `CMAKE_RULE_LAUNCH_COMPILE`),
    `tidy_cache.py` preprocessor memo, and `-O2` tests cut whole gate `353.7 -> 119.8 s`
    (incremental `46.4 s`) and cold tidy `1555 -> 555 s` (`2.8x`).
  - **Hotfix 2b (2 arch P1s):** `SignalWaiter` `signalfd` + `eventfd` (removed `SIGUSR1` /
    `ProcessEnv::wake()`); `BufferedSocket::connect()` walks `ai_next`, and `SCHED_RESET_ON_FORK`
    keeps `libanl` workers `SCHED_OTHER` (redundant helper thread ablated out).
  - **PR-P2a (12 P2s):** Defensive input/overflow guards across `core/`/`config/`/`npu/`
    (`draw_boxes_cpu`, `YoloDecoder`, `parse_int`, `band_geom` `int64_t`, `us_to_90k`, HTTP
    status parser), `annexb::is_idr` unification, `NetPreview` `200 ms` backoff, `ts_fanout`
    fixed client pool + `3 s` connect timeout; verified with `100k`-step ASan+UBSan fuzzing.

### Milestones `#39–#55`: Audit Sweep, Pacing, 30 fps Verification & End-to-End Audit (2026-11-28..30)

- **`#39` PR-Sweep + PR-P2b (`fix/audit-sweep-p2b`, 2026-11-28):**
  - Consolidated `NetworkInit` in `OverlaySink`; fixed `a76_slot.sh` `taskset` invocation
    (no `--` on util-linux `2.36.1`); deferred CRTP-tag tidy rule (no `canonicalDecl()`).
  - Kept `rknn_dup_context()` (`-15.3 MiB` `VmRSS`, `-13.3 MiB` `MemAvailable`, unchanged
    `25.2 ms` infer); removed thread-default `imconfig()` in favor of per-job `im_opt_t.core`;
    verified two-pass `RgaResizer::resize()` byte-identical (`fb888b8e20f2badf`, `5760x4320`
    4:2:0, `--pool 3`); matched EGL/GLES extensions as whole tokens and removed redundant
    `glFlush()` in `draw_slot()`; rejected `importbuffer_fd()` cache (`<= 0.005 ms` delta).
- **`#40` PR-Polish + IRQ affinity A/B + 2-cam live validation (`fix/polish-and-irq-ab`,
  2026-11-28):**
  - Extracted `core/source_failure.hpp` with host tests.
  - Paired 3-run IRQ-affinity ABAB (`isolate_rt.sh` layout A vs moving all 7 accelerator /
    NPU IRQs to `0-3`): median `cyclictest` `61` vs `59 us` (below `20 us` threshold, B3
    spiked to `138 us` with `0` accelerator IRQs on `4-7`), `step_p99` identical (`52.1` vs
    `52.0 ms`) -> **layout A kept**.
  - 90 s 2-cam live validation (`s0` USB + `s1` phone, `:1236` fan-out): `49.33 FPS`, `0`
    fence timeouts, `0` warnings/errors, `minflt=majflt=0`, stable `VmRSS 334.8 MiB`;
    Wi-Fi ping (`1500` replies, `0.20%` loss, p50 `2.58` / p99 `73.2` / max `188.0 ms`)
    showed no `102.4 ms` PSP periodicity.
- **`#41` Video PES packet length (`fix/mux-pes-length`, 2026-11-28):** Set
  `omit_video_pes_length=0` in `MuxSession::setup_stream()`. Paced `ffprobe` pipe A/B
  measured `-48.1 ms` p50 demuxer hold at `20 fps` (`100.2 -> 52.1 ms`) and `-35.9 ms` at
  `29 fps` (`69.3 -> 33.4 ms`, `#48`), with automatic `PES_packet_length=0` fallback above
  `65,521 B` raw H.264.
- **`#42` `[perf]` dequeue latency telemetry (`feat/perf-dequeue-latency`, 2026-11-29):**
  Added `pub_avg/max` (`[perf] src`) and `lat_avg/max` (`[perf] enc`) from `dq_us`.
  Isolated `~12–14.5 ms` of 1-cam latency (`42.5` vs `~28 ms` compute) to `wait_any(20 ms)`
  sleeping until the next camera frame; ran read-only `mpv` mid-GOP reconnect probe.
- **`#43` Multi-view fastest-source pacing, `nominal_fps=30`, `net_gop=75`
  (`feat/pacer-fastest-multiview`, 2026-11-29):** Switched `EncodePacer` from slowest to
  fastest active source (`[33.3, 200 ms]`), raised VFR `nominal_fps` `25 -> 30` (preventing
  `~20%` CBR overshoot), and set INI `net_gop = 75` (`~2.5 s` IDR spacing). 2-cam output
  rose `25.0 -> 28.8 fps` (`2.03 Mbit/s` wire, largest IDR `43,055 B`).
- **`#44` NPU done wakeup & `dlat` split (`feat/npu-done-wake`, 2026-11-29):** Added
  `InferencePool::done_fd_` `eventfd` polled in `BasicSourceSet::wait_any()`, cutting 1-cam
  `pub_avg` `42.5 -> 28.1 ms` (`-14.4 ms`, matching `#42` prediction) and 2-cam `pub_avg` to
  `~28.3 ms`. Split `dlat_avg/max` (`flush_dirty()`) from `lat` (`publish()`).
- **`#45` Reliability bug batch (`fix/reliability-bugs-batch`, 2026-11-29):** Returned
  `Errc::Failed` from `MppDecoder::make_packet()` on invalid/truncated MJPEG (feeding
  `dec_err_streak_`); capped post-good-frame corrupt streak in `NetMjpegSource` so
  `kSkipMax == kErrStreakMax` no longer false-triggers `EIO`; split `kConnectMs` across
  `ai_next` addresses via `connect_slice_ms()`; called `stop_.request()` on `SignalWaiter`
  `quit_fd_` `POLLERR`/`POLLHUP`/`POLLNVAL`.
- **`#46` Docs sync, `ts_fanout` packet framing & build hygiene (`docs/sync-all-docs`,
  `fix/ts-fanout-and-pr161-polish`, `fix/build-cmake-and-tidy-cache`, 2026-11-29):**
  - Completed cut 188-byte TS packets on upstream close with `0xFF` stuffing
    (`modules/ts_fanout/ts_framing.hpp`, `50k`-step fuzz + loopback `0` broken cells vs
    `157` on `master`); replaced full-pool `1 ms` sleep with `wait_extra_fd()`; added
    `EncodeLatKind`; extended `rules_lint.sh` and tidy filters to `modules/`.
  - Removed hardcoded `-I/usr/include/rockchip` and forced `-O3` from `CMakeLists.txt`;
    added `dir_stamps` to `scripts/tidy_cache.py` memo.
- **`#47` Core runtime validation & live stream layout (`fix/core-runtime-validation`,
  `fix/stream-layout-and-session-pts`, 2026-11-29):**
  - Made `Pipeline::run()` run normal drain/summary on fatal step; rejected `--config ""`;
    guarded `tensor_elem_bytes()` against `INT4`/unknown and rejected unsupported Re-ID
    output dtypes at startup; excluded `--cal` disk I/O from `rga` timing; typed
    `Tracker::recent_points()` with `std::array`.
  - Split `H264Encoder::total_frames_sent_` vs `session_frames_sent_`; added
    `initial_enc_band()` (1 live source adopts startup geometry after `--src-rot`, while
    portrait + `AutoOrient` stays `640x480` to avoid double-letterboxing rotated video).
- **`#48` Board 30 fps verification (`docs/board-live-30fps-verification`, 2026-11-29):**
  - Offline `EncodePacer` replay attributed the `0.84–0.90 fps` 2-cam gap below `30 fps`
    to median-step upward bias (`0.60–0.63 fps`) plus 1-step phase reset (`0.15–0.51 fps`);
    live `--net-fps 30` control confirmed `+0.46 fps` (`29.16 -> 29.62 fps`).
  - `5 min` 2-cam loopback soak: `29.10 fps` mean, `0` errors / `qflush` / `clamp`,
    `VmRSS +12 KiB`. 1-cam USB `20.00 fps` capture confirmed bitrate formula (`1337.6 kbps`
    ES vs `1333.3`, `1.45 Mbps` wire). Throttled `50 KiB/s` client verified backpressure
    drop (`29.4 -> 4.6 fps`, `qflush = 0`) and recovery (`29.2 fps`). Live `10 Mbps` capture
    confirmed `PES_packet_length=0` fallback on `16` large frames up to `110,134 B`.
- **`#49–#52` Tracker clamp, 64x Re-ID crop, test gaps & `--box-log-ts` (2026-11-29):**
  - Scaled `Tracker` velocity clamp by frame diagonal (`tracker_v_clamp_pxs`, `500 px/s` at
    `1280x960`), sorted `compute_callouts` deterministically by `(display_id, id, gen)`, and
    set `PtsClock::kDefaultStep90k = 3000`.
  - Added two-pass RGB888 `system-dma32` aux crop for Re-ID (`> 8x..64x`) via shared
    `media/dma_heap.hpp` (`600k` ASan+UBSan fuzz + hardware RGA probe `0` pixel diff).
  - Closed host unit-test gaps (`8/9` mutants killed) and added `--box-log-ts` sidecar +
    `tools/person_jitter.cpp --ts --size`.
- **`#53–#54` Research tails, night recount & docs sync (`docs/research-and-valgrind-tail`,
  `docs/final-sync-after-wave`, 2026-11-29):** Documented RAII throw-path audit (`valgrind`
  absent), USB replug (`1` recovery), constant `performance` clocks (old `29 -> 22 ms` DVFS
  hypothesis closed as untestable), `tidy_cache.py` `NotADirectoryError`, conservative
  `68x68` RGA3 floor vs `68x2` guide, and corrected the 2026-10-30 night A/B recount
  (`95` matched, `7` v3-only, `11` v4-only; `n2_cal_0040` `0.3574` and `n2_cal_0112`
  `0.304` above `0.24`).
- **`#55` End-to-end stream & viewer audit (`docs/e2e-stream-and-viewer-audit`, 2026-11-30;
  the `end-to-end audit` entry):**
  - Audited reachable legacy viewer (Intel GM965 `8086:2A02`, Windows 10, `mpv v0.37.0-709`,
    802.11g; ATI HD 3400 unreachable): `--vo=direct3d --hwdec=no` (`43.4–63.5 ms` p50 from
    board loopback, `0` drops, `9–13%` CPU) stays recommended; `gpu/d3d11` stalls and is
    dropped by `ts_fanout`; `+nobuffer+noparse+nofillin` rejected (2/3 replicates won).
  - Four-link pause audit (`> 60 ms`): `22/30` (`73%`) client TCP pauses originated after
    board loopback (`ts_fanout` adds only `0.20 ms` p50), while the phone Wi-Fi uplink had
    the longest input pauses (`89` in `60 s`, max `220 ms`; USB `0`).
  - **Root-caused dark-area squares:** board pipeline output `clip(Y_in, 16, 235)` (MAE
    `9.02` vs linear full->limited, `35.1%` phone / `19.4%` USB pixels `<= 16`) with no SPS
    VUI (`video_signal_type_present_flag=0`); offline GM965 `direct3d` also raised 8x8
    boundary contrast (`1.26` vs `0.97` decoded / `0.94` `gpu/d3d11`).
  - Live phone RTSP probe (`16–17 Mbit/s`, GOP `50`, `color_range=tv`, implausible
    `color_space=gbr`) showed `101–126` pauses `> 60 ms` vs MJPEG `89`: gave **Go** for
    `MppH264Decoder + NetRtspSource` + pacing, noting RTSP alone will not remove pauses.

### Major Core Milestones `#56–#83` (2026-11-30..12-02)

#### `#56` RGA Colour Range / Matrix & H.264 VUI (`fix/rga-color-range-and-vui`, 2026-11-30)

- **Design:** Switched `RgaResizer::resize()` to explicit `IM_YUV_TO_RGB_BT601_FULL` for
  full-range JPEG inputs (replacing `librga`'s default BT.601 limited, which clipped dark
  shadows), `FrameComposer::flush_canvas()` to `IM_RGB_TO_YUV_BT709_LIMIT`, and
  `compose_idle()` to `IM_YUV_TO_RGB_BT709_LIMIT` (`include/net/stream_color.hpp`).
  `H264Encoder`, `EncoderFramePool`, and `MuxSession` declare matching `tv` / BT.709 color
  properties so `h264_rkmpp` emits SPS VUI natively (`video_signal_type_present_flag=1`,
  `video_full_range_flag=0`, primaries/transfer/matrix `1/1/1`) without an `h264_metadata`
  bitstream filter.
- **Pipeline ramp verification (`MJPEG -> light_ai -> H.264/TS`):**
  - Gray ramp MAE vs linear full->`16..235`: `9.02 -> 0.40` (max `17.18 -> 0.89`); source
    codes `0/4/8/12/16` map to `16/19/22/26/29` (was `16/16/16/16/16`).
  - Colour ramps: MAE `<= 0.69` across `Y/Cb/Cr` (`Cb/Cr` span `16..239`); `IdlePlate`
    unchanged (`Y` mode `127`, text min `15`).
  - Live dark-scene check (`90` decoded frames): pixels with `Y <= 16` fell `17.80% -> 0.059%`;
    `Y == 16` share of `Y <= 40` fell `56.28% -> 0.12%`.
- **YOLOv5 A/B & Layer A re-baseline (`tests/data/ref_evening.csv`):**
  - `person` detections `557 -> 567` (`+1.8%`, `566` frames): `+12` visually verified dark
    silhouettes on formerly empty frames (`conf 0.259..0.598`, median `0.457`), `-3`
    borderline drops (`0.251..0.273`), `554` matched pairs (`IoU` median `0.974`).
  - Standing `person` jitter improved `1.20 / 2.76 -> 1.07 / 2.56 px`, while tracker
    `lag_p90` rose `+1.13 px` (`11.304 -> 12.434 px`) and single borderline `cls 72`
    (`0.356`) dropped; review accepted both waivers and approved re-baselining Layer A to
    SHA-256 `6bbc3d74bccfadb2be64fe7edcc00441cc07eef7282a754fc379983d11b3f24e` (`311,152 B`).
  - 8-run live smoke showed an unattributed `-2.8%` total FPS dip (`48.45 -> 47.11`) with
    unchanged `rga` (`0.9..1.0 ms`) and `infer` (`25.5..25.9 ms`).

#### `#57` Hardware H.264 Decoder & Pre-Decoded `dma-buf` Sources (`feat/mpp-h264-decoder-and-dmabuf-source`, 2026-11-30)

- **Design:** Added `MppH264Decoder` (`media/mpp_h264_decoder.hpp`) using `decode_put_packet`
  (copy path -> `MPP_ERR_BUFFER_FULL` instead of blocking `mpp_poll`), `decode_get_frame`
  (`50 ms` timeout via `RK_S64`), DRM DPB group (`kMaxDpbSlots = 16`), linear NV12 output,
  and movable `DecodedFrame` buffer ownership. Extended `MediaSource` / `BasicSourceChannel`
  with the `predecoded()` contract (`dma-buf` fd, strides, format, `rga_limits::YuvColorMode`,
  and scoped `release_frame()` in `Pipeline::step()`).
- **Offline hardware verification (vs `libavcodec` per-frame MD5):**
  - `100%` bit-exact across phone RTSP `720x1280` (`120` frames, `1.54 / 1.65 / 3.00 ms`
    p50/p95/max), `1280x720` (`90`, `1.27 ms` p50), `1920x1080` (`30`, `2.12 ms` p50), and
    mid-stream `720p -> 1080p` info-change (`120` frames, `2` info changes), plus mid-stream
    `reset()` and full-queue retry recovery.
  - `/proc/self/fd` leak check: delta `0` across `10+` full decode/reset/teardown cycles.
- **RAM/CMA budget:** DPB upper bound `28.1 MiB` (`720p`) / `63.8 MiB` (`1080p`) + `4 MiB`
  staging; projected pipeline + `1080p` `RKVDEC` `~415 MiB` on `3.8 GB` board (`CmaAllocated`
  stayed `<= 3.8 MiB` despite `CmaFree = 0` from movable pages; zero allocation errors).

#### `#58` RTSP H.264 Network Source & `RtpClock` (`feat/rtsp-h264-network-source`, 2026-11-30)

- **Design:** Added `NetRtspSource` (`source/net_rtsp_source.hpp`): `libavformat` RTSP/RTP
  demuxer feeding whole AUs to `MppH264Decoder` (split mode off) on an A55 `SCHED_OTHER`
  worker, publishing into a latest-frame slot behind `eventfd` + `PiMutex`. Detach raises
  the worker stop flag without blocking the RT thread; join/close happen on next prober
  `setup_device()` or destructor. Added SDK-free `RtpClock` (`core/rtp_clock.hpp`) mapping
  RTP timestamps onto monotonic steady time, plus `pin_current_thread_to_little_cores()`.
- **RTSP source ablation (live 2-cam USB + phone `16 Mbit/s` UDP vs MJPEG baseline & A55 pin):**
  - Mode selected `Bt709Limited` via height fallback (phone VUI `color_space=RGB`), `AutoOrient`
    `270 deg`, total `52.5–53.6 FPS` (MJPEG `54.3`), `minflt=majflt=0`, `VmRSS 386–391 MiB`
    vs `330 MiB` MJPEG, clean `SIGINT` exit `< 0.46 s`.
  - Without loss, `s1 dq_max` stayed `96–117 ms` (comparable to MJPEG `95–156 ms`), confirming
    RTSP alone is not smoother. `11` UDP loss events (`74` packets in `100 s`) caused `8`
    decoder resets (`mpp_rkvdec2`) and `0.50–1.58 s` freezes with `0` `Udp RcvbufErrors` in
    2/3 runs (pre-socket loss).
  - A55 pin ablation showed unpinned `NetRtspSource` worker retained affinity `0-7` (including
    isolated A76 `4-7`), so `pin_current_thread_to_little_cores()` is kept. Relay-drop drill
    verified clean detach/re-attach (`Udp RcvbufErrors +2123`).

#### `#59–#62` Multi-View Flush Tick, `5 Mbit/s` Profile, `--rtsp-transport` & `p25` Pacer (2026-11-30..12-01)

- **`#59` Multi-view flush tick & `aoi`/`skew` (`feat/multicam-sync-and-pacing`):** Added
  `cap_us` plumbing, `[perf] enc aoi=` / `skew=`, `EncodePacer::next_tick_us()`, and timed
  `StreamOutput` waits (`2 ms` overdue retry floor; untimed when no viewer). `v4l2-ctl`
  confirmed USB `s0` maxes out at `~25 fps` (no `exposure_auto_priority`). Clean 4-slot ABAB
  kept the tick: `30–50 ms` share `76.8% -> 98.6%`, `>= 50 ms` intervals `11–14 -> 0`,
  `max_dt_enc_ms` `54.2 -> 41.3 ms`, viewer PTS stddev `6.3–6.5 -> 1.8–1.9 ms`, `aoi` flat.
- **`#60–#61` Phone `5 Mbit/s` & `--rtsp-transport` A/B (`feat/rtsp-transport-option`):**
  Lowering phone preset to `2500 Kbit/s` delivered `~5.0 Mbit/s` (GOP `50`, `~1.67 s`).
  Added `--rtsp-transport auto|tcp|udp`. 4-slot `tcp`/`udp` ABAB (`60 s` each) showed
  **`0` packet loss / `0` resets on `tcp`** vs `7` missed packets / `4` resets / `527–1408 ms`
  freezes on `udp` (`aoi` within `-2.0..+0.7 ms`). Initial preset criteria kept local config
  at `auto` (`tcp` missed `200 ms` `dq_max` by `5.1 ms` in 1/20 windows); superseded by
  `#65` (`tcp` default for Wi-Fi).
- **`#62` `EncodePacer` VFR `p25` cadence (`fix/vfr-pacer-jitter-resilience`):** Widened
  `kCadenceWindow` `7 -> 21` and switched from median to lower quartile `p25` (`max(1, n/4)`),
  plus `step=avg/max` telemetry (filtering `< 10 ms` / `> 500 ms` updates cadence stats only
  and never drops frames). 4-slot ABAB raised 2-cam `admit` `24.8 -> 29.5 fps` (`+4.6–4.9 fps`),
  cut `>= 50 ms` share `11% -> 1.4%`, and held `ΔPTS` drift to `+0.8 ms` over `53.6 s`.

#### `#63` RTSP Pre-Decode Jitter Buffer `--rtsp-jitter-ms` (`feat/rtsp-jitter-pacer`, 2026-12-01)

- **Design:** Added SDK-free `core/rtsp_jitter_pacer.hpp` (`24`-slot compressed AU ring,
  `512 KiB` AU ceiling, playout at `cap_us + B` via `RtpClock`; overflow skips to newest key
  frame or resets decoder; damaged unit clears ring; late units decode immediately without
  re-buffering; `underruns` counts `> 5 ms` late). Separated wait logic into
  `platform/rtsp_jitter_wait.hpp` (waking strictly on `rx_done` change to prevent tail-drain
  spin) and wired a second A55 pacer thread in `NetRtspSource` only when `B > 0`. Fixed
  stop-path race so worker exit raises `jitter_stop_` when app stop is set.
- **Verification & 6-slot live ABAB (`0` vs `150 ms`, `tcp`, `~5 Mbit/s`, `60 s` slots):**
  - Unit (`126` checks, incl. `24 h` `±100 ppm` drift & `100k`-step fuzz) + TSan (`33`
    checks) passed.
  - `s1 dq_max` median plunged **`160.8–172.5 ms -> 36.0–36.5 ms`** (max `186.5 -> 46.1–109.9 ms`),
    2-cam `admit` rose `29.4–29.6 -> 29.9–30.0 fps`, `step` locked at `33.3–33.4 ms`,
    `qflush = clamp = 0`, `resyncs = dropped = 0`, `jitter_max_q = 6`.
  - Latency cost was well below `150 ms`: `aoi` avg `+85.0–86.6 ms`, `skew` avg
    `+50.0–52.2 ms`. `AutoOrient` probes on `s0` caused all `deadline_miss` windows (`0`
    misses with `--src-rot 0`). Relay stall drill confirmed `2.0–2.1 s` watchdog detach and
    clean re-attach.

#### `#64` RTSP Jitter Pacer & `RtpClock` Tuning; Parser Bypass Rejected (`feat/rtsp-low-latency-pacer-opt`, 2026-12-01)

- **Parser bypass rejected:** Verified via `rtpdec_h264.c` source and live `ffprobe -fflags
  +noparse` (`1625` packets for `91` pictures, median `20` FU-A fragments/picture, no marker
  bit on `AVPacket`) that `AVSTREAM_PARSE_NONE` cannot assemble AUs earlier than PTS change,
  and cutting on `< 1188 B` fragments violates RFC. Raw RTP probe confirmed `~32 ms`
  (1 frame) sits between marker packet and next AU, requiring either an FFmpeg fork change
  or a custom RTP depacketizer.
- **Tuning applied:**
  - Slowed `RtpClock` upward drift to `1/128` capped at `100 us`/unit (`3.0 ms/s` @ `30 fps`;
    was `1/64`, `1000 us`), cutting p50 due-time offset by `4.3 ms` (`8.4 ms` p90) on the
    `3595`-picture trace with only `10 -> 11` underruns at `B = 150 ms`.
  - Added `platform/stack_thread.hpp` (`512 KiB` pacer stack instead of `8 MiB` locked by
    `mlockall`) and halved initial slot reserve `128 -> 64 KiB` (grow-once to `512 KiB`),
    shrinking `VmRSS` delta of `150 ms` buffer from `~+12 MiB` to **`+2.2–2.5 MiB`**.
  - Moved `notify_one()` outside `jitter_mx_` conditionally (empty/resync/due-change) and
    logged `net_jitter_max_ms`, 6-bin `net_jitter_hist`, and `jitter_buf_kb` on close.

#### `#65–#69` Wi-Fi Defaults, `BUILD_ON_A76=auto`, `--reid-log`, Multi-Prototype Re-ID & `BoxFilter` Split (2026-12-01)

- **`#65–#66` Defaults & build UX (`feat/rtsp-wifi-defaults`, `feat/build-a76-auto`):**
  Made `rtsp://` default to `tcp` + auto `150 ms` jitter buffer (with stderr warning when
  unset); added `scripts/a76_env.sh` (`BUILD_ON_A76=auto` default) and non-failing
  `light-ai-fanout` SHA-256 drift check in `scripts/build.sh`.
- **`#67` Re-ID decision log (`feat/reid-diag-log`):** Added `--reid-log <path>` 13-column
  CSV (`ReidDecision` POD) and built `build/person_jitter` via shared `light_ai_tracker`
  `OBJECT` library (`21` rows verified on Layer A replay).
- **`#68` Multi-prototype Re-ID gallery (`feat/reid-multiprototype-and-merge`):** Replaced
  single EMA vector with a **multi-prototype Re-ID gallery** (`4` prototypes/ID, `2`/camera),
  `40x112` aspect `1.0..4.5` crop quality gate, `cannot-link` mask, clone merge
  (`bound_merge`, `kSwitchMargin 0.10 -> 0.07`), and lower first-cross-camera threshold
  (`sizeof(GlobalTrackTable) = 538,376 B`, `sizeof(Pipeline) = 2,852,440 B`).
- **`#69` `BoxFilter` size profile & clone-merge guard (`fix/box-filter-size-split`):**
  Added separate `size_*` cutoff/dead-zone params (`0.6 Hz`, `beta 0.01`, `dz max(2.5 px,
  2%)`) to `kTrackBoxParams` targeting `w/h` breathing (`17–42%` less offline still jitter
  without centre lag); required `cur_sim >= thr - 0.05` before `try_merge_clone()` so
  tracker ID switches route to `bound_switch` instead of merging two people.

#### `#70` Re-ID Input DMA Sync & Stable `--pool 3` + Re-ID on `rknpu v0.9.8` (`fix/reid-input-sync-and-pool3-core2`, 2026-12-01)

- **Re-ID input corruption fix:** Updated `in_attr_.size_with_stride` after `FP16 -> UINT8`
  conversion (`196608 -> 98304 B`) and added `RknnEngine::sync_input_from_device()`
  (`dma::DmaSync` read bracket + `dma::cache_drop`) before each Re-ID `rknn_run()`, fixing
  cacheable `system-dma32` stale reads that caused `osnet_x1_0_msmt17_bnneck_fused.rknn`
  embeddings to collapse to `0.96–0.988` after a slot's first run.
- **Core-2 Kernel Oops fix:** Eliminated `rknpu_job_next.part.0+0x84` Oops under concurrent
  core submission by giving Re-ID a fixed core (`reid_cfg::choose_reid_core_mask`) and
  serializing core-2 `rknn_run()` calls via `InferencePool::shared_reid_mutex()` (`PiMutex`,
  `PTHREAD_PRIO_INHERIT`). Cores 0 and 1 never take the mutex.
- **A55 migration:** Moved `ReidWorker` to A55 (`pin_current_thread_to_little_cores()`,
  `SCHED_OTHER`, lifted to prio 70 by PI when an NPU worker waits) so its `< 0.05 ms` CPU
  work never competes with A76 RT threads.

#### `#71` Hardware Re-ID Smoke, Switch Margin & NPU Checklist (`fix/reid-guardrails-and-smoke`, 2026-12-01)

- Added `tools/reid_smoke.cpp` (`build/reid_smoke`, shared `light_ai_npu_io` `OBJECT` lib):
  crops synthetic `A1 -> B1 -> A2 -> B2` into slot 0 via RGA + `sync_input_from_device()`
  and checks `sim_aa, sim_bb > 0.99`, `sim_ab < 0.70`, finite norm (`osnet_x1_0_msmt17_bnneck_fused.rknn`
  PASS: `sim_aa = sim_bb = 1.0000`, `sim_ab = 0.1411`, `dim = 512`; `60 s` live `--pool 3`
  `49.89 FPS`, `0` kernel Oops).
- Added `kSwitchExtra = 0.07` bound-switch margin in `GlobalTrackTable::try_switch_bound()`,
  checked `set_core_mask()` `Status` in `make_reid_engine()`, and added the `Hardware NPU /
  Re-ID gate` to `CLAUDE.md` and `.claude/agents/commit-reviewer.md`.

#### `#72` DMA/fd Audit Hardening (`fix/dma-fd-audit-hardening`, 2026-12-01)

- **NPU output stride & sync status:** `prepare_output_attr()` updates `size_with_stride`
  alongside `size`; `RknnEngine::sync_output()` returns `[[nodiscard]] Status`, propagated
  through `YoloDecode` (`out.npu_ok`), `ReidWorker`, and `reid_smoke`. Deliberately kept
  `sync_input_from_device()` off the hot 50 FPS INT8 YOLO path. Added rate-limited (`1` and
  every `64`th) NPU SDK error logging (`bind_input_slot`, `rknn_run`, `sync_output`).
- **Bounded Mali fence retry:** `GpuBoxDrawer::sync_cpu()` adds one `250 ms` retry
  (`flags = 0`) strictly on `EGL_TIMEOUT_EXPIRED_KHR` (`350 ms` hard cap), never on
  `EGL_FALSE` and without unbounded `glFinish()`, always destroying the sync object.
- **RGA2 `dma32` gate & MPP error checks:** `RkmppDrmPool::alloc(..., dma32)` allocates
  `MPP_BUFFER_TYPE_DRM | MPP_BUFFER_FLAGS_DMA32` for `FrameComposer::canvas_` and refuses
  `IM_SCHEDULER_RGA2_CORE0` unless both `tensor_dma32` and `canvas_.is_dma32()` are true.
  Checked `mpp_frame_init()` and `mpi_->enqueue()` in `MppDecoder`. Verified via
  `reid_smoke` PASS and `60 s` live `--pool 3` (`19.82 FPS`, `0` kernel errors).

#### `#73–#74` `custom-no-cpp-record` & Re-ID 2-Hit `UnboundNew` Confirmation (2026-12-02)

- **`#73` (`refactor/tidy-no-cpp-record`):** Added `custom-no-cpp-record` to
  `scripts/tidy_rules.yaml` (`98` self-test hits, `266` lint files) forbidding
  `class`/`struct`/`union` definitions in `src/**/*.cpp` (`tests/*.cpp` exempt), and moved
  all 20 existing `.cpp` record definitions across 14 files into headers (including new
  `include/net/{av_dict_guard,tcp_reg,net_preview_detail}.hpp`). Live `60 s` 2-cam
  `--pool 3` + Re-ID (`s0` USB + `s1` RTSP): `49.87 FPS`, `crops=1..5`, `drops=0`, `0`
  warnings/errors, `0` kernel Oops.
- **`#74` (`fix/reid-new-confirm-hits`):** Added 2-hit `UnboundNew` confirmation
  (`reid_cfg::kNewConfirmHits = 2`, `ReidDecisionKind::UnboundPending` / `"unbound_pending"`,
  packed into existing `LiveLocal` padding — `sizeof(LiveLocal) == 36 B`,
  `sizeof(GlobalTrackTable) == 538,376 B` unchanged) and fixed `try_pick_crop()` retry
  backoff to `5 -> 10 -> 15` frames (`5` while `pending_new_hits > 0`), bringing the host
  gate to `76` unit suites / `11,535` checks and `12` TSan suites / `6,329` checks.

#### `#75` Dead-Code Sweep, Stateless `core/` & `config/` Dedup, and M1/M2 Hardening (`refactor/dead-code-and-core-dedup`, 2026-12-02)

- **Dead-code & test-only cleanup:** Removed obsolete `PtsClock` VFR flush-rebase helpers/fields,
  `SessionPtsFilter::on_submit_failed`, `AutoOrient::raw_portrait_`, `GlobalTrack::birth_us`
  (`sizeof(GlobalTrackTable) 538,376 -> 537,864 B`, `sizeof(Pipeline) 2,852,440 -> 2,852,064 B`),
  unused getters/includes across `core/`, `config/`, `media/`, `npu/`, `render/`, `net/`, `app/`,
  and obsolete 1-arg `BasicSessionGate::run`, `pin_current_thread_to_big_cores`, and
  `InferSlot::run` (migrated regression `#96` and TSan tests to live production APIs).
- **Stateless `core/` & `config/` dedup:** Consolidated `rga_limits::align16`, `steady_now_us()`,
  `track_accent_rgb()`, `LbGeom::operator==`/`!=`, 8-byte POD `ErrorThrottle`, seeded
  `CounterDelta(init)`, `MppDecoder::drop_packet()`, and zero-alloc `EnumEntry<E>`/`parse_enum`.
- **M1/M2 hardening:** Aligned `reid_cfg::choose_reid_core_mask()` to `pool_size < 3` (disjoint
  core 0 if `pool == 2` with `--core 4`), and throttled `MppH264Decoder::accept_frame()` bad-frame
  warnings to 1st and every 64th drop while preserving per-frame `dropped_` accounting.

#### `#76` Shared Re-ID Embedding Extraction & Overlay CPU Fallback Dedup (`refactor/reid-embedding-and-overlay-dedup`, 2026-12-02)

- **Shared Re-ID embedding extraction:** Extracted RKNN Re-ID output dequantization
  (`Float32`/`Float16`/`Int8`/`Uint8`), finiteness check, pre-normalization norm guard, and
  L2 normalization into SDK-free `include/core/reid_embedding.hpp` plus thin RKNN adapter
  `include/npu/reid_embedding.hpp`, reused by both `src/npu/reid_worker.cpp` and
  `tools/reid_smoke.cpp`.
- **Overlay CPU fallback dedup:** Extracted the duplicated `DmaSync` + `cache_drop` +
  `draw_boxes_cpu` + `draw_callouts_cpu` + `cache_clean` sequence in
  `src/render/overlay_sink.cpp` into private `OverlaySink::draw_cpu_fallback()` with
  private `OverlaySink::CpuDrawTarget` in `include/render/overlay_sink.hpp`.
- **Host test coverage & doc sync:** Added `check_reid_embedding_types` and
  `check_reid_embedding_errors` in `tests/test_global_track.cpp` plus the
  `choose_reid_core_mask(3, 4)` boundary check in `tests/test_reid_worker_tsan.cpp`
  (`76` unit suites / `11,592` checks, `12` TSan suites / `6,331` checks, `268` lint files).

#### `#77` `MediaSource` Variant Dispatch & Subsystem Helper Deduplication (`refactor/mediasource-and-subsystem-helpers`, 2026-12-02)

- **`MediaSource` variant dispatch (`TR-01`):** Added non-const `visit_or` and `visit_void`
  helpers in `include/source/media_source.hpp` and collapsed the remaining 10
  `try { std::visit(...); } catch (const std::bad_variant_access&)` dispatch blocks into
  concise `visit_or`/`visit_void` calls while preserving `noexcept` signatures (marking trivial
  `CameraV4L2`/`NetMjpegSource` `width()`, `height()`, and `aux_fd()` getters `noexcept`).
- **Subsystem helper deduplication (`source/`, `net/`, `platform/`, `sys/`, `core/`):**
  - `DUP-08`: Extracted `BufferedSocket::poll_out_until()` (`include/platform/buffered_socket.hpp`,
    `src/platform/buffered_socket.cpp`) shared by `wait_connect()` and `wait_writable()`.
  - `DUP-12`: Shared `xioctl_retry()` in `include/source/source_types.hpp`, reused by
    `CameraV4L2::xioctl_r()` and `usb_capture_node()` in `src/source/sources.cpp`.
  - `DUP-13`: Added `light_ai::platform::pin_current_thread_cores()` in
    `include/platform/cpu_pin.hpp`, reused by `pin_drainer_a55()` (`log_sink.hpp`) and
    `pin_current_thread_to_little_cores()` (`src/sys/cpu_affinity.cpp`).
  - `DUP-05`, `DUP-11`, `DUP-15`: Added `AvDictGuard::set()`/`set_int()` (`av_dict_guard.hpp`,
    reused in `mux_session.cpp`, `net_rtsp_source.cpp`, `h264_encoder.cpp`), overloaded
    `stream_color::apply_stream_color()` (`stream_color.hpp`, reused in `encoder_frame_pool.cpp`,
    `h264_encoder.cpp`, `mux_session.cpp`), and extracted `H264Encoder::idr_cooldown_elapsed()`.
  - `DUP-10`: Added optional `slice_ms = 100` parameter to `sleep_interruptible()`
    (`include/core/stop_flag.hpp`), replacing `retry_backoff()` in `src/net/net_preview.cpp`
    and raw `sleep_for` backoffs in `MuxSession::serve()` (`src/net/mux_session.cpp`).
- **Host tests & doc sync:** Added custom `slice_ms` early-wake and full-elapsed unit tests in
  `tests/test_stop_flag.cpp` (`76` unit suites / `11,596` checks, `12` TSan suites / `6,331`
  checks, `269` lint files).

#### `#78` `platform::UniqueFd` & `platform::EventFd` RAII Unification (`refactor/unique-fd-and-event-fd`, 2026-12-02)

- **New RAII primitives (`TR-02`, `DUP-06`):**
  - `include/platform/unique_fd.hpp`: non-template, move-only `light_ai::platform::UniqueFd`
    with zero inheritance and a mandatory self-reset guard (`if (fd_ == fd) return;`).
  - `include/platform/event_fd.hpp`: non-movable `light_ai::platform::EventFd` composed over
    `UniqueFd` (`open()`, `close()`, `fd()`, `valid()`, `signal()`, `drain()`), preserving
    `errno` on `eventfd()` failure and keeping `-Wunused-result` / `-Werror` clean.
- **Adoption across 11 sites (exact teardown orders preserved):**
  - `EventFd` (`3` classes): `SignalWaiter` (`WakeFd::ev` + `quit_fd_`, with `thread_.start(...)`
    moved to the constructor body because `quit_fd_.open()` is called there, eliminating
    init-order races), `NetRtspSource::event_fd_` (closed after worker/pacer join), and
    `InferencePool::done_fd_` (closed after worker joins).
  - `UniqueFd` (`8` fields): `SignalWaiter::sig_fd_`, `SdWatchdog::fd_`, `BufferedSocket::fd_`,
    `TcpPullServer::lfd_`, `CameraV4L2::fd_` (`VIDIOC_STREAMOFF` + `munmap` before `reset()`),
    `AnalyticsStage::ReidAuxBuf::fd`, `GpuBoxDrawer::State::gbm_fd` (`destroy_gbm_device` +
    `dlclose` before `reset()`), and `tools/reid_smoke.cpp` `DmaBuf::fd` (`munmap` before
    member destruction).
- **PR #197 nits & host tests:** Set `errno = EINVAL` on invalid bounds in
  `pin_current_thread_cores()` (`include/platform/cpu_pin.hpp`), tightened `slice_ms = 20`
  wake check and added `slice_ms <= 0` clamping tests in `tests/test_stop_flag.cpp`, removed
  redundant wildcard env rule from `.claude/settings.json`, and added the 77th suite
  `tests/test_unique_fd.cpp` (`77` unit suites / `11,658` checks, `12` TSan suites / `6,331`
  checks, `272` lint files).

#### `#79` SDK & Header Hygiene + PR #198 Follow-Ups (`refactor/sdk-header-hygiene`, 2026-12-02)

- **SDK hygiene (`LIB-01`..`LIB-04`):**
  - `LIB-01`: Replaced `wrapbuffer_fd` macro calls with direct `wrapbuffer_fd_t(fd, w, h, ws, hs, fmt)`
    in `src/media/rga_resizer.cpp` (dropped local `wrap()` helper & unused `<cstring>`, wrapped 2 lines
    `<= 140` cols) and `src/net/frame_composer.cpp` (reordered `fmt` arg `4 -> 6` at all 3 sites;
    kept `<cstring>` for `std::memset`).
  - `LIB-02`: Replaced `imStrError` with direct `imStrError_t` in `include/media/rga_status.hpp`
    (dropped unused `<cstring>`) and synced the doc comment in `include/net/frame_composer.hpp`.
  - `LIB-03`: Removed the 7 stale `#ifndef EGL_*` fallback macros (including wrong `0x31D6` for
    `EGL_PLATFORM_GBM_KHR`) from `src/render/gpu_box_drawer.cpp`; `<EGL/eglext.h>` defines all 7.
  - `LIB-04`: Replaced the 10 hand-mirrored EGL/GLES function pointer aliases in
    `include/render/gpu_box_drawer.hpp` / `src/render/gpu_box_drawer.cpp` with Khronos `PFN*PROC`.
- **PR #198 follow-ups:** Added `[[nodiscard]]` to `UniqueFd::release()`, documented `EAGAIN`
  saturation in `EventFd::signal()`, synced counts (`124` headers / `66` TUs) in `README.md` &
  `docs/architecture.md`, listed `cpu_pin.hpp`/`unique_fd.hpp`/`event_fd.hpp` in `platform/`, and
  corrected `#78` site/suite wording.
- **Verification:** `./scripts/build.sh` PASS (`77` unit / `11,658` checks, `12` TSan / `6,331`
  checks, 2-pass `clang-tidy` `0`, `rules-lint` `272` files / `0` findings / `7` allowed);
  `./build/reid_smoke` PASS (`sim_aa=1.0000`, `sim_bb=1.0000`, `sim_ab1=0.1411`, `sim_ab2=0.1411`);
  65 s live smoke (`--pool 3 --net --net-h264`, loopback TCP viewer) `rc=124`, Mali ES3 VAO + KHR
  fence active, `[perf] enc` `h264_max=1.2–2.3 ms`, `cmp_max=0.5–0.6 ms`, `ovl gpu_max=0.1–0.6 ms`,
  `sync_max=0.6–3.8 ms`, `ftmo=0`, `0` warn/err, steady `deadline_miss=0`, `minflt=0, majflt=0`,
  `0` new `dmesg` errors.

#### `#80` Parsing & Path Bug Fixes (`refactor/parsing-and-path-bugfixes`, 2026-12-02)

- **`STL-03` (`src/core/http_url.cpp`, `tests/test_http_url.cpp`):** Replaced `std::strtol` +
  `errno` and two temporary `std::string` allocations (`body`, `hp`) in `parse_http_url()` with
  `std::string_view` slicing and `std::from_chars()`. Kept the stale-`errno` check and added
  `+3` RFC 3986 / overflow port rejection checks (`+80`, leading space, 21-digit overflow).
- **`STL-04` (`src/app/analytics_stage.cpp`):** Replaced `path.rfind('.')` in `source_box_log()`
  with `std::filesystem::path` (`parent_path / (stem + suf + extension)`), fixing suffix
  placement on `./boxes`, dotted parent directories (`build/run.1/boxes`), and dotfiles.
- **`STL-07` (`src/source/sources.cpp`):** Switched `numeric_video_name()` to `std::string_view`
  + `std::from_chars()` into `unsigned` bounded by `INT_MAX`, eliminating silent `strtol` ->
  `int` overflow and removing unused `<algorithm>`, `<cctype>`, `<cstdlib>`.
- **Verification:** `./scripts/build.sh` PASS (`77` unit / `11,661` checks, `12` TSan / `6,331`
  checks, 2-pass `clang-tidy` `0`, `rules-lint` `272` files / `0` findings / `7` allowed); `20 s`
  smoke (`--device /dev/video99 --pool 3` + Re-ID) `rc=124` triggered fallback discovery to
  `/dev/video20` (`471` frames, `24.131 FPS`, `0` unexpected warnings/errors, `0` new `dmesg`
  errors).

#### `#81` Core `<charconv>` & RT STL Hygiene (`refactor/core-charconv-and-rt-stl`, 2026-12-02)

- **Core `<charconv>` (`STL-01`, `STL-02` — both kept, 0 `bugprone-exception-escape` on GCC 10.2.1 + `clang-tidy-11`):**
  - `STL-01` (`include/core/log.hpp`): Replaced `Log::Line::append_uint`/`append_int` digit loops with
    shared `append_num<T>` over `std::to_chars`, preserving `LLONG_MIN`, two's-complement signed hex,
    lowercase hex, RT zero-alloc, and `kBufSize` truncation.
  - `STL-02` (`src/core/glyph_font.cpp`): Rewrote `glyph_font::format_person()` with `std::string_view`,
    `std::memcpy`, and `std::to_chars`, preserving capacity guards, negative-ID clamping, UTF-8 RU
    prefix, and mid-number truncation.
- **RT loops, variant & RAII (`STL-05`, `STL-06`, `STL-08`, `STL-09`):**
  - `STL-05` (`include/app/stream_output.hpp`): Replaced `any_pending_locked()`/`slot_pending_locked()`
    loops with `std::any_of`.
  - `STL-06` (`include/source/media_source.hpp`): Replaced `set_wake_fd()`'s 3-way `std::get_if` ladder
    with `visit_void` and updated the dispatch summary (`17` uniform methods).
  - `STL-08` (`include/media/mpp_h264_decoder.hpp`): Rewrote `DecodedFrame` move members via
    `std::exchange` and `release()` via `*this = DecodedFrame {}`, dropping `take()`/`clear()` and dead
    destructor stores.
  - `STL-09` (`include/npu/inference_pool.hpp`): Replaced `any_slot_free_or_closed()` with `std::any_of`
    and `contains_src()` in `find_ready_fifo_pos()` with `std::find`.
- **Verification:** `./scripts/build.sh` PASS (`77` unit / `11,661` checks, `12` TSan / `6,331` checks,
  2-pass `clang-tidy` `0`, `rules-lint` `272` files / `0` findings / `7` allowed); `./build/reid_smoke`
  PASS (`sim_aa=1.0000`, `sim_bb=1.0000`, `sim_ab1=0.1411`, `sim_ab2=0.1411`); 65 s live smoke
  (`--device /dev/video20 --pool 3 --net --net-h264` + Re-ID, loopback viewer) `rc=124`, `1595` frames
  (`24.752 FPS`), `[perf] enc` `h264_max=1.2–1.4 ms`, `cmp_max=0.5–0.6 ms`, `ovl gpu_max=0.1–0.5 ms`,
  `sync_max=0.6–3.1 ms`, `ftmo=0`, `0` warn/err, steady `deadline_miss=0`, `minflt=0, majflt=0`, `0` new `dmesg` errors.

#### `#82` `ts_fanout` & Optional C++17 STL Hygiene (`refactor/fanout-and-optional-stl`, 2026-12-02)

- **`STL-10` (`modules/ts_fanout/ts_fanout.cpp`):** Rewrote `parse_endpoint()` and `parse_args()`
  (`--max-clients`, `--idle-grace-ms`) with `std::string_view` + `std::from_chars()`, eliminating
  two temporary `std::string` allocations, fixing `ERANGE` overflow checks, and rejecting
  `'+'`/leading whitespace while keeping NUL-terminated `host` for `::inet_pton`.
- **`STL-12` (`src/core/multipart_reader.cpp`):** Rewrote `parse_length()` with `std::string_view`
  OWS trimming and `std::from_chars()`, dropping `<climits>` while preserving RFC 7230 rejection.
- **`STL-13` (`src/core/auto_orient.cpp`):** Consolidated `{ 0, 90, 180, 270 }` into single-source
  `constexpr std::array<int, 4> kRotDeg` for `deg_to_idx()`, `idx_to_deg()`, and `set_exif_hint()`.
- **`STL-14` (`include/config/option_registry.hpp`, `src/config/option_registry.cpp`):** Moved the
  32-entry table from member `table_` to anonymous-namespace `constexpr kOptions` in `.rodata`.
- **`STL-17` (`include/net/h264_encoder.hpp`, `src/net/h264_encoder.cpp`):** Replaced
  `has_flush_idr_`/`last_flush_idr_at_` and `has_prev_fpts_`/`prev_fpts_` pairs with
  `std::optional`, using strictly `noexcept` observers (`has_value()`, `*`, `value_or()`, `reset()`).
- **Verification:** `./scripts/build.sh` PASS (`77` unit / `11,661` checks, `12` TSan / `6,331`
  checks, 2-pass `clang-tidy` `0`, `rules-lint` `272` files / `0` findings / `7` allowed);
  `light-ai-fanout` CLI smoke PASS (`--help`, rejects `+1234`, overflow `--max-clients`, `+100`);
  65 s live smoke (`--device /dev/video20 --pool 3 --net --net-h264` + Re-ID, loopback TCP viewer)
  `rc=124`, `1579` frames (`24.504 FPS`), `[perf] enc` `h264_max=1.2–1.5 ms`, `cmp_max=0.5–0.6 ms`,
  `ovl gpu_max=0.1–0.5 ms`, `sync_max=0.6–2.1 ms`, `ftmo=0`, `0` warn/err, steady
  `deadline_miss=0`, `minflt=0, majflt=0`, `0` new `dmesg` errors.

#### `#83` Cross-Subsystem Boundary Hardening B1–B6 & STL/SDK-First Rule (`fix/cross-subsystem-boundary-hardening`, 2026-12-02)

- **Audit verdict (B1–B6):** `0` `CRITICAL`, `1` `HIGH` (`C1`), `1` `HIGH/MEDIUM` (`A1`), `1` `MEDIUM/LOW` (`C2`),
  `8` confirmed `LOW` fixed (`A3`, `A4`, `B1`, `B2`, `B4`, `B5`, `B6`, `C4`), `3` anti-patterns explicitly rejected
  (`A2` no `glFlush`/`glFinish` on `EGL_NO_SYNC_KHR`, `B3` no `reset_stall_clocks` on failure per Audit M-12, `C5` no
  unconditional watchdog ping inside slot starvation loops).
- **Fixes applied:**
  - `C1` (`pipeline`, `preprocessor`): added `acquire_probe_slot(bool wait)` (never calls `publish_oldest()`);
    `probe_rot_batch()` submits wave-bounded batches, advances `off += sent`, and returns `!stop.requested() && off >= n_rots`.
  - `A1`/`A3` (`net_encoder`, `overlay_sink`): `OverlayDrawHook::fn` returns `bool`; `GpuDrawStatus` & `TensorDraw`
    distinguish `MakeCurrentFailed` (falls through to CPU overlay) from `SyncFailed` (skips encode/preview without
    mid-run `glFinish`/`drawer_->done()`).
  - `C2`/`B6`/`C4` (`tcp_pull_server`, `mux_session`, `net_preview`, `source_prober`, `pipeline`): migrated mutexes/condvars
    to `PiMutex`/`PiCondVar`, pinned `mux serve`/`preview serve`/`source prober` to A55 (`cpu 0-3`), reset `quit_` in
    `BasicSourceProber::start()`, removed 3 uninterruptible 500 ms sleeps in `MuxSession`.
  - `A4`/`B1`/`B2`/`B4`/`B5` (`stream_output`, `source_set`, `net_rtsp_source`): unlock `PiMutex` before timeout logs;
    check `rtsp_cancelled()` in `prime()`/`pump()`/`worker_loop()`; check `POLLERR|POLLHUP|POLLNVAL` before `POLLIN` on
    `wake_fd` and `extra_fd`; release `in_flight_` outside `mx_` in `take_latest()`; propagate fatal `get_frame` errors
    in `put_unit()`.
- **Regression tests & docs:** added C1/B2/B6 tests (`test_inference_pool`, `test_source_set`, `test_source_prober` incl.
  TSan) and documented the **STL / Linked-SDK First** rule in `CONTRIBUTING.md` and `CLAUDE.md`.
- **Verification:** `./scripts/build.sh` PASS (`77` unit / `11,718` checks, `12` TSan / `6,336` checks, 2-pass `clang-tidy`
  `0`, `rules-lint` `272` files / `0` findings / `7` allowed); `./build/reid_smoke` PASS (`sim_aa=sim_bb=1.0000`,
  `sim_ab=0.1411`); S1 65 s `--cpu-draw --pool 3` + Re-ID + H.264 TCP loopback viewer (`smoke_rc=124`, `1275` frames /
  `19.779 FPS`, `1102` decoded viewer frames, `4–6` dets/frame, `cmp_max=0.5 ms`, `h264_max=1.2 ms`, `0` warn/err, steady
  `deadline_miss=0`, `minflt=0, majflt=0`, `0` new `dmesg -T` errors).

#### `#84` Stage 1 (K4) Tracker Anti-Jitter & Cross-Camera Re-ID (`fix/k4-tracker-reid`, 2026-12-03)

- **Tracker anti-jitter (`include/core/box_filter.hpp`, `tests/test_box_filter.cpp`):** Added opt-in position-only speed
  taper (`dz_taper_lo_pxs` / `dz_taper_hi_pxs`, default `0`) and `tapered_dead_zone()`; `kTrackBoxParams` is now
  `CandF3_scale_aware` (`3.5 / 0.80`, `dz 2.5% / 3.5 px`, size `12% / 6.0 px`, taper `[15, 50] px/s`).
- **Cross-camera Re-ID (`global_track.{hpp,cpp}`, `reid_queue.hpp`, `analytics_stage.cpp`, `test_global_track.cpp`):**
  - Quantized `ReidProto::feat` to Q1.14 `int16_t` (`kProtosPerCam=4`, `kMaxProtos=8`, `kNewConfirmHits=3`,
    `sizeof(GlobalTrackTable)=573,896 B / 560.45 KiB`); `probe_pool_[16]` (`int8_t probe_slot`) pools multi-crop probes.
  - Plumbed `seed_ok` (`w >= 80 && ar <= 3.4` in `select_crops()`, keeping quality gate `40x112`, `ar<=4.5`, clipped/occluded
    unchanged): non-seed crops match without updating prototypes or minting GIDs.
  - Split same-cam vs cross-cam scoring (`xcam_thr = clamp(sim_thr - 0.20, 0.30, sim_thr)`, margin `0.06`), cross-cam
    `try_merge_clone()`, nascent-slot eviction on `BoundSwitch`, TTL `45 s` multi-cam / `20 s` single / `8 s` provisional.
- **PR #204 review fixes:** an unpooled crop (`!seed_ok`, or no pool slot) reports `probe_n = 0`, never the stale
  `pb.count`; a young slot (`samples < 3`) takes a prototype only from `cur_sim >= xcam_thr` (a crossing swap that does
  not switch no longer fuses two identities); with `probe_pool_` full a seed-quality track confirms on two consecutive
  hits of one candidate (no `UnboundPending` livelock; unseeded crops never take this path). Rejected: excluding slots
  with own-camera prototypes from the cross-camera ranking (replay `dev` `1 -> 2`, `holdout` `8 -> 9` GIDs: the same
  person re-entering a camera scores `~0.30-0.36` to its own prototypes); kept instead a post-ranking veto
  (`kSameCamVetoFloor = 0.30`) that leaves `xc_sec` (and `try_merge_clone()`) unchanged.
- **Offline K4 metrics:** `person_jitter` still-frozen `dev_s0` `89.62%` (`lag_p90=7.45 px`), `dev_s1` `96.51%`
  (`lag_p90=11.18 px`); `GlobalTrackTable` replay (`--reid-thr 0.56`): `dev` `3 -> 1` GID, `holdout` `18 -> 8` GIDs with
  cross-camera P1 (`G1`) / P2 (`G2`) unification (per-track GIDs unchanged by the review fixes).

#### `#85` Same-Cam Clone Healing & Guarded First-on-Cam Seeding (`fix/reid-clone-merge-and-cam-seed`, 2026-12-03)

- **Root causes (148 s live 2-cam test):** single-cam clones scored `0.77–0.90` to `G1` yet stayed split `75.6 s`
  (`try_merge_clone()` ranked only the cross-cam side); a `!seed_ok` cross-cam bind starved `G1` of a cam proto `27.9 s`.
- **Fixes (`global_track.cpp`):** `pick_merge_target()` prefers a same-cam target (`>= sim_thr + kSwitchExtra`, margin
  `kReidMargin`, older, unlinked) over the cross-cam one; `apply_bound_result()` seeds a camera's first prototype down
  to `xcam_thr` only as the uncontested best match (margin `>= kCrossCamMargin`). Replay: `dev@0.56` `1` GID,
  `holdout@0.56` `8` GIDs / `0` merges, `holdout@0.62` `BoundMerge=2`; `77` suites / `11,980` checks.
