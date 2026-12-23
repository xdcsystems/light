# `light_ai` -- Architecture, Modules & Platform Constraints

Deep technical reference for [`light_ai`](../README.md): module/header layout, error & exit-code contract, and verified RK3588
hardware/SDK constraints.

## Modules & Headers

The codebase contains **133 headers** under [`include/`](../include/) and **70 translation units** (69 under [`src/`](../src/) +
[`externals/inih/ini.c`](../externals/inih/ini.c)).

### Pipeline & Hardware Modules (`include/<folder>/`, `src/<folder>/`)

Every header lives in a domain folder (Stage E, #112); a header's `.cpp` sits in the same folder under `src/`, and only `src/main.cpp`
stays at the `src/` root. Includes spell the path from `include/` (`#include "media/rga_resizer.hpp"`). Folder dependencies point one
way:

```
core  <-  platform, config, media  <-  sys  <-  source, npu, net  <-  render  <-  app  <-  main
```

| Folder | Header | Responsibility |
|---|---|---|
| `app/` | `pipeline.hpp` | Top-level orchestration (`next_frame`, `step`, `publish_oldest`, A76 pinning, `mlockall`) |
| `app/` | `source_supervisor.hpp`, `preprocessor.hpp` | Capture/prober and RGA+NPU dispatch stage owners extracted from `Pipeline` |
| `app/` | `analytics_stage.hpp`, `bio_runtime_stage.hpp` | Tracker/analytics and Bio-AI runtime stage owners extracted from `Pipeline` |
| `app/` | `stream_output.hpp`, `console_reporter.hpp` | Overlay/network publish stage and throttled detection/track reporter (`id=G(L...)`) |
| `source/` | `sources.hpp`, `media_source.hpp` | Umbrella include and `std::variant` owner of `CameraV4L2`, `NetMjpegSource`, `NetRtspSource` |
| `source/` | `camera_v4l2.hpp`, `net_mjpeg_source.hpp` | USB MJPEG V4L2 capture (hot-replug) and HTTP multipart MJPEG client |
| `source/` | `net_rtsp_source.hpp` | RTSP H.264 pull via `libavformat` + `MppH264Decoder` + `RtspJitterPacer` (see notes) |
| `media/` | `mpp_decoder.hpp`, `rkmpp_drm_pool.hpp` | Rockchip MPP MJPEG -> YUV422SP/YUV420SP decoder and external DRM `dma-buf` pool |
| `media/` | `mpp_h264_decoder.hpp` | Rockchip MPP H.264 Annex-B decoder (`decode_put_packet`/`decode_get_frame`) -> NV12 DRM |
| `media/` | `rga_resizer.hpp`, `rga_status.hpp` | RGA3 letterbox/rot, RGB888 `crop_resize`, RGA2 `resize_to_y8` (DMA32), `rga_check` |
| `media/` | `dma_sync.hpp`, `dma_heap.hpp` | `DMA_BUF_IOCTL_SYNC` guard and shared dma-heap allocation (`dma::alloc_dma_heap_fd`) |
| `npu/` | `rknn_engine.hpp`, `rknn_tensor_attr.hpp` | RKNN zero-copy engine (DMA32 fail-closed, `DupContextTag`, no `CORE_AUTO`) |
| `npu/` | `inference_pool.hpp`, `infer_slot.hpp` | NPU pool (`--pool 2` pins `CORE_0/1`, 2 engines / 4 slots; `CORE_2` for voice) |
| `npu/` | `yolo_postprocess.hpp`, `coco_names.hpp` | Worker-local `YoloDecode` wrapper and 80-class COCO label lookup table |
| `npu/` | `cal_dumper.hpp` | `--dump-cal` / `--cal` PPM writer |
| `render/` | `box_smoother.hpp`, `box_mapper.hpp` | 32-slot non-person box smoother/coaster and track/trail/EN-RU callout mapper |
| `render/` | `overlay_sink.hpp`, `gpu_box_drawer.hpp` | Draw parity + net out; Mali-G610 EGL/GBM renderer (`EGL_KHR_fence_sync`) |
| `net/` | `net_encoder.hpp`, `net_preview.hpp` | `h264_rkmpp` MPEG-TS encoder facade (`= default` dtor) and raw RGB24 NUT preview server |
| `net/` | `tcp_avio.hpp`, `av_common.hpp`, `muxer_teardown.hpp` | FFmpeg AVIO over `TcpPullServer`, helpers, RAII muxer teardown |
| `platform/` | `joining_thread.hpp`, `stack_thread.hpp` | RAII threads and custom-stack `StackThread` |
| `platform/` | `cpu_pin.hpp`, `buffered_socket.hpp` | Thread CPU pinning (`pin_current_thread_cores`) and non-blocking buffered socket |
| `platform/` | `tcp_pull_server.hpp`, `log_sink.hpp` | Single-viewer TCP pull (`tcp_send.cpp`) and lock-free `AsyncLogSink` |
| `platform/` | `pi_mutex.hpp`, `rtsp_jitter_wait.hpp` | `PiMutex`/`PiCondVar` and RTSP jitter ring hand-off helpers |
| `platform/` | `unique_fd.hpp`, `event_fd.hpp`, `audit_file_sink.hpp` | POSIX fd RAII, `EventFd` RAII, durable `AuditFileSink` |
| `sys/` | `cpu_affinity.hpp`, `process_env.hpp` | Cortex-A76 affinity pinning & RT setup, signal mask + `SIGPIPE` setup |
| `sys/` | `signal_waiter.hpp`, `sd_watchdog.hpp` | `signalfd` + `eventfd` -> `StopFlag` bridge, systemd `NOTIFY_SOCKET` watchdog |

- **`NetRtspSource` (`source/net_rtsp_source.hpp`) notes:** Uses `libavformat` strictly as RTSP/RTP demuxer (`RtspTransport`: `tcp`
  default, `udp`, or `auto` = UDP then TCP) and `MppH264Decoder` (one access unit per packet) on an A55 `SCHED_OTHER` worker with
  latest-frame `dma-buf` hand-off (`PiMutex` + `eventfd`) and key-frame resync. FFmpeg's H.264 parser adds one frame interval inside
  `av_read_frame()` to reassemble FU-A fragments. `CliOptions::parse()` sets `--rtsp-jitter-ms` to `150` when an `rtsp://` source is
  configured without an explicit value (`NetRtspSource` constructor default stays `0`). With `--rtsp-jitter-ms > 0`, a second A55
  pacer `StackThread` (`512 KiB` stack) owns the decoder and drains `RtspJitterPacer` on `RtpClock` + delay (`25` buffers, `64 KiB`
  initial, growing up to `512 KiB` once: `<= 12.5 MiB` per source). Session summary `net_jitter_hist` bins `recv_us - cap_us` in ms:
  `[0, 30)`, `[30, 60)`, `[60, 90)`, `[90, 120)`, `[120, 150)`, `>= 150` (negative counts as `0`).
- **`RknnEngine` & `InferencePool` notes:** `RknnEngine` (`npu/rknn_engine.hpp`, `dup_context_tag.hpp`) supports `InputLayout::Rgb888Image`
  and 1D-4D `GenericTensor`, fails closed on `require_dma32=true` and `RKNN_NPU_CORE_AUTO`, provides `bind_input_slot`,
  `sync_input_from_device` / `sync_input_to_device`, `sync_output`, native or INT8->FP16 outputs, and `DupContextTag` for
  `rknn_dup_context`. `InferencePool` provides ordered FIFO dispatch with bounded `5 s` wait and `Abandoned` slot handoff; production
  `--pool 2` pins 2 engines / 4 slots to `CORE_0/1` leaving `CORE_2` exclusively for `light-ai-voice`.

### SDK-Free Pure-Logic Core (`include/core/`, `src/core/`)

`core/` depends only on the C++17 standard library (and `core/*`), allowing all pure logic to build and run on any host without
Rockchip or FFmpeg headers:

- **Primitives & Errors:** `status.hpp` (`Status`, `Errc`, `Sys`, `ErrnoText`), `log.hpp` (`Log`, thread-safe RAII `Line`),
  `stop_flag.hpp` (`StopFlag`, `sleep_interruptible`), `non_copyable.hpp` (`NonCopyable`, `NonMovable`: the only base classes allowed),
  `source_failure.hpp` (`SourceFailure`, `classify_source_failure`), `fixed_fmt.hpp`, `line_scan.hpp`, `perf_clock.hpp` (`ms_between`,
  `steady_us`, `MaxMs`, `CounterDelta`, `Lap`), `perf_reporter.hpp` (`[perf] src/enc/rt/reid` byte-pinned lines), `net_perf.hpp`
  (`LatencyStat`, `SourcePerfWindow`, `EncPerfWindow`, `ReidPerfWindow` zero-heap 5 s windows).
- **Geometry & Detection:** `geometry.hpp` (`LbGeom`, `band_geom`), `rga_limits.hpp` (RK3588 RGA pure limits: 68 px min side, 8x per
  pass, 16-aligned RGB888 stride, 64-byte-aligned Y8 stride, `plan_y8_blit`, `needs_two_pass`), `detection.hpp` (`Detection`, `DetList`),
  `frame_view.hpp` (`TensorRef` with `stride_bytes`, `TensorSet`, `FrameView`), `fp16.hpp` (`fp16_to_float`), `box_math.hpp` (`box_iou`,
  `box_iou_corners`, `greedy_iou_match`), `yolo_decoder.hpp` (`YoloDecoder`, `yolo_head_shape`, `Box::seq` NMS ordering).
- **Tracking, Re-ID & Overlay:** `track.hpp` (`TrackLife`, `TrajPoint`, `TrackState`, `TrajList`), `kalman_axis.hpp`, `associator.hpp`,
  `trail_window.hpp`, `box_filter.hpp` (`BoxFilter` One-Euro + backlash dead zone; `kTrackBoxParams` gives size axes `w, h` calmer
  `size_*` defaults: cutoff `0.6 Hz`, `beta 0.01`, speed cutoff `1.0 Hz`, dead zone `max(2.5 px, 2 %)`; unset `size_*` falls back to
  position), `gpu_box.hpp`, `glyph_font.hpp` + `glyph_font_table.hpp` (DejaVu Sans 147 glyphs, `256x296` 2-plane atlas `151,552 B`,
  zero-heap UTF-8, generated by `tools/gen_glyph_font.py`), `callout.hpp` (`compute_callouts`, `CalloutHistory`, `callout_text_scale`),
  `overlay_raster.hpp` (`draw_boxes_cpu`, `draw_callouts_cpu`), `auto_orient.hpp` (`AutoOrient`), `global_track.hpp`
  (`GlobalTrackTable`, `ReidDecision`, `ReidDecisionKind`).
- **Re-ID gallery (`GlobalTrackTable`):** `64` global ids, `45 s` TTL, zero heap (`538,376 B`), pipeline thread only. *Crop gate:*
  refuses crops `< 40x112` tensor px (or `< 1/8` Re-ID input) or H/W outside `1.0..4.5`, clipped, or occluded. *New-id confirmation:*
  `kNewConfirmHits = 2` consecutive unmatched crops (`unbound_pending` -> `unbound_new`); unbound retries back off `5 -> 10 -> 15`
  frames (holding `5` while `pending_new_hits > 0`). *Per-camera prototypes:* up to `4` L2-normalized prototypes (`2` per camera; `< 0.85`
  adds second, else EMA `0.20`). *`cannot-link`:* `uint64_t` mask per id cleared with slot. *Clone merge:* bound track merges into older
  id after `2` confirmations when candidate reaches `max(thr + 0.08, 0.70)` with margin `0.06`, unlinked, not bound on another camera,
  and own similarity `>= thr - 0.05` (`bound_merge`). *Switch:* weak binding (`< thr - 0.05`) switches after `2` confirmations with
  margin `0.07` and score `>= thr + 0.07` (`kSwitchExtra`). *Cross-camera first match:* threshold drops `0.08` (`0.10` single candidate,
  floor `0.45`), margin `0.05`.
- **Containers, Tracker & Timing:** `pod_list.hpp`, `pod_ring.hpp`, `throw_on.hpp` (startup `Status` -> exception bridge),
  `tracker.hpp` (16-slot Kalman + greedy IoU tracker: `kMaxTracks = 16`, `kMaxMiss = 6`; `light_ai_tracker` `OBJECT` library shared with
  `person_jitter`), `timings.hpp`, `frame_trace.hpp` (`avg/60` + `TOTAL`).
- **HTTP/MJPEG Parsing:** `byte_window.hpp`, `http_url.hpp`, `http_head.hpp`, `multipart_reader.hpp`, `jpeg_probe.hpp` (`SOFn` + EXIF
  `Orientation`), `rtp_clock.hpp` (`RtpClock`: `1/128` rise, `<= 100 us`, resync), `rtsp_jitter_pacer.hpp`.
- **Encoder/Stream State:** `encoder_config.hpp`, `param_set_cache.hpp`, `pts_clock.hpp` (`PtsClock`, `SessionPtsFilter`),
  `encode_pacer.hpp` (4-level transport backpressure hysteresis, `next_tick_us()`), `session_warmup.hpp`, `idle_plate.hpp`,
  `packet_queue.hpp`, `session_gate.hpp`, `preview_ring.hpp` (2-slot drop-oldest preview hand-off).

### Configuration, Source & Network Building Blocks

- **`include/config/`, `src/config/`:** `config.hpp` (`Config`, `InferConfig`, `CalConfig`, `StreamConfig`, `LabelLang`,
  `RtspTransport`), `option_registry.hpp` (32-entry `std::array` registry), `cli.hpp`, `config_file.hpp` (`inih`-backed INI loader).
- **`include/source/`, `src/source/`:** `source_types.hpp` (`SourceKind`, `SourceEndpoint`, `SourceGeom`), `source_channel.hpp`
  (`NeverAttached`/`Detached`/`Live`, `quarter_turn`, `needs_aux`), `source_set.hpp` (round-robin + `::poll(2)` + `2 s` stall),
  `source_prober.hpp` (`2 s` background re-attach), `usb_node_locator.hpp`, `mjpeg_slot_pool.hpp`.
- **`include/net/`, `src/net/`:** `stream_color.hpp` (limited-range BT.709 colorimetry), `network_init.hpp` (scoped FFmpeg network init
  for `OverlaySink` and `NetRtspSource`), `encoder_frame_pool.hpp` (4-slot NV12 DRM ring), `frame_composer.hpp`, `h264_encoder.hpp`,
  `av_packet.hpp`, `av_packet_queue.hpp`, `mux_session.hpp`.

## Error Model & Exit Codes

- **Recoverable errors (`Status`):** Modules return [`Status`](../include/core/status.hpp) (`Errc`: `Ok`, `Absent`, `Lost`, `Busy`,
  `Timeout`, `Unsupported`, `NoMemory`, `Invalid`, `Failed`, plus literal reason and optional `errno`/SDK code). Multi-branch outcomes
  (`FrameStatus`, `SourceChannel::Attach`, `HttpHead::Parse`) embed `Status` in their failure variant.
- **Startup-only exceptions:** [`throw_on`](../include/core/throw_on.hpp) converts non-OK `Status` into `std::runtime_error` only during
  initialization (constructors and `Pipeline` setup).
- **`noexcept` frame path & thread bodies:** No exceptions are thrown on the frame path (`bugprone-exception-escape` clean); its only
  `catch` clauses are typed `std::bad_variant_access` guards in `MediaSource` dispatchers
  ([`CONTRIBUTING.md`](../CONTRIBUTING.md#error--exception-model)).
- **Thread-safe logging (`Log`):** `const Log&` is injected from `main.cpp` (info -> `stdout`, warn/error -> `stderr`); production
  formats into a fixed stack buffer and pushes lock-free to `AsyncLogSink` (zero heap, zero mutex on frame path).

| Exit Code | Meaning | Source |
|---|---|---|
| `0` | Clean exit (`--help`/`-h`, completed `--frames N`, or `SIGINT`/`SIGTERM` graceful drain) | [`src/main.cpp`](../src/main.cpp) |
| `1` | Runtime fatal error (`Pipeline::run()` returned a non-OK `Status`) | [`src/main.cpp`](../src/main.cpp) |
| `2` | Invalid CLI flag, config file error, or bad test-runner option | [`src/main.cpp`](../src/main.cpp) |
| `3` | Startup failure (`std::exception` in `main()`: missing model, bad YOLOv5 head, HW init) | [`src/main.cpp`](../src/main.cpp) |

## Verified Hardware & SDK Constraints

- **VFR encoder pitfall:** Passing `framerate = 0/1` to `h264_rkmpp` triggers MPP's `65535` auto marker and collapses CBR bit allocation
  (`~83 kbps`). Follow-source (`--net-fps 0`) keeps nominal `30` fps on the rate controller while stamping per-dequeue `pts` (`1/90000`).
- **MPP alignment & logging:** Decoder output buffer heights must align to `16` (`1080 -> 1088`), and `mpp_buffer_group_get` must receive
  a non-null caller string (`__FUNCTION__`).
- **RGA3 vs. RGA2 & DMA32:** DMA allocations prefer `/dev/dma_heap/system-dma32` because RGA2 cannot map physical addresses above 4 GB.
  RGA3 scales at most `1/8` per axis (`1920x1080 -> 224x224` and `90 deg`/`270 deg` portrait downscales use 2-pass via `aux_fd`).
  Decoder NV12/letterbox/rotation jobs alternate `IM_SCHEDULER_RGA3_CORE0` / `IM_SCHEDULER_RGA3_CORE1` (`RgaResizer::next_rga3_core()`).
  `RgaResizer::crop_resize()` uses `IM_SCHEDULER_RGA3_CORE0` within RGA3 size limits (`can_use_rga3`) and falls back to
  `IM_SCHEDULER_RGA2_CORE0` for crops `< 68 px`; ratios over `8x` up to `64x` use two-pass RGB888 through a dedicated `dma32` aux buffer
  (`reid_aux_bytes()`, `reid_aux_side`).
- **RGA fill prohibited:** RGA hardware rectangle fill is unsupported on RGA3/RGA2E RGB888 (`imfill` crashed kernel: `Oops: 96000005`).
  Box/trail drawing uses Mali-G610 (`GpuBoxDrawer`) or CPU fallback (`--cpu-draw` / invalid tensor pitch `0x3003`).
- **USB2 camera firmware pacing:** Tested Canyon CNS-CWC5 (`1bcf:2283`, USB2 `480M`) delivers discrete `{20, 25, 30}` FPS states. Treat
  `20 FPS` as reliable under auto exposure; manual exposure with `exposure_absolute <= 300` (30 ms) set while streaming achieves `30 FPS`.
- **NPU multi-core behavior:** A single RKNN context does not parallelize layers across NPU cores. Multi-core throughput comes from
  parallel contexts; in production `light_ai --pool 2` pins 2 engines / 4 slots to `CORE_0/1` leaving `CORE_2` exclusively for
  `light-ai-voice`.
- **`rknpu v0.9.8` concurrent submits:** Two or more concurrent `rknpu_submit_ioctl()` calls on one NPU core cause a Kernel Oops
  (`rknpu_job_next.part.0+0x84`, [rockchip-linux/kernel#329](https://github.com/rockchip-linux/kernel/issues/329)). `RKNN_NPU_CORE_AUTO`
  (`--core 0`) fails closed in `RknnEngine::set_core_mask`, `InferencePool`, and CLI/INI parsing. Production split pins `light_ai` to
  `--pool 2` (`CORE_0/1` only) and reserves `CORE_2` exclusively for `light-ai-voice`, eliminating cross-process and same-core sharing.
- **RKNN input cache sync & DMA32:** `RknnEngine` input slots are cacheable `system-dma32` buffers (`require_dma32 = true` default,
  fail-closed with `Errc::NoMemory` / `Errc::Invalid`). RGA-written slots call `sync_input_from_device()` (`DC CIVAC`); CPU-written
  `GenericTensor` slots call `sync_input_to_device()` (`DC CVAC`). Bound UINT8 attributes carry `size_with_stride == size`.
- **YOLOv5s RKNN semantics:** `yolov5s_relu` outputs (`255` channels across `80x80`, `40x40`, `20x20` heads) are post-sigmoid (`0..1`).
  INT8 models (`v2`-`v5`) rewrite output `attr` to `FLOAT16` via `rknn_set_io_mem` for runtime per-channel dequantization.
- **Zero-copy H.264 input:** `h264_rkmpp` must receive `DRM_PRIME` descriptors with `16`-aligned vertical stride in both RGA destination
  and descriptor; system-memory frames force `av_hwframe_transfer_data` copies and cause `enc` latency drift (`1.8 -> 15 ms`).
