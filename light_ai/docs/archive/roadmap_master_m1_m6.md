# Roadmap (light_ai)

The milestone plan and the closed-milestone history that used to live
under `README.md`. References map to [Platform constraints](architecture.md#verified-hardware--sdk-constraints),
[Run & CLI Reference](../README.md#run--cli-reference), and [Windows Viewer Notes](viewer.md).

## Roadmap

- [x] M1: baseline run with mobilenet_v1, honest FPS measurement.

- [x] M1.5: per-stage timing (cam / decode / resize / infer) — bottleneck
      identified as the camera source.

- [x] M1.6: hardening — model dims from the model file, G_FMT verification,
      strict CLI parsing, error-path cleanup in the decoder, exact output
      buffer sizing. FPS unchanged (camera-bound, as expected).

- [x] M2-prep: 1080p pipeline end-to-end — MPP 1088-row alignment, RGA3
      two-pass resize (aux dma-buf from the decoder pool), RGA3 pin,
      5000-frame soak; camera ceiling mapped (exposure-dependent fps).

- [x] M2: yolo post-processing — decode 3 heads (255 = 3 anchors x 85, NCHW,
      fp16, post-sigmoid), obj*cls threshold (0.25), NMS (IoU 0.45),
      coordinate mapping via T; letterbox-geometry consistency check.
      Verified visually: /tmp/cal.ppm overlay with boxes re-mapped scene ->
      det (PNG writer in pure stdlib, no PIL in the venv). Night scene:
      two chairs (cls 56) with partial-overlap duplicate box, potted plant
      (cls 58) boxed correctly — COCO class ids match the scene, so the
      decode is verified semantically, not just geometrically. Duplicate
      boxes survive NMS at conf \~ 0.3 (IoU below threshold) — tunable via
      conf_thr/iou_thr if it matters. FPS ceiling is now infer (\~ 47 ms):
      post-processing is invisible in the timing sum.

- [x] M2.1: yolov5s_relu.rknn (640x640) on board — letterbox re-derived
      from the model (lb_top=140, lb_h=360, bars verified 128), RknnEngine
      N-output support, pipeline runs NPU-bound at \~ 16.8 FPS (720p evening).

- [x] M2-alt: tested yolov8n (fp16, same recipe) — infer 65 ms vs 47 ms
      yolov5s: the DFL head + flat (1,84,8400) output defeat the FLOPs
      advantage on the NPU (needed disable_rules=['seperate_conv_rs_split'],
      op fuse incomplete). Conclusion: lighter model is not the FPS lever;
      yolov5s stays. Next candidate lever: int8 quantization (needs a
      calibration dataset of night frames — dumper already exists).

- [x] M2.3: readable report (COCO-80 class names), CLI --conf/--iou with
      validation; cleanup: class-aware NMS, symmetric box clamping, letterbox
      geometry now read from RgaResizer (single source of truth).

- [x] M2.4: int8 quantization — CLOSED 2026-10-26 on v3 (day-4
      daytime recalibration). v3 recipe: calibrated on 60 fresh day-4
      daytime frames, quant config mean=0/std=255 -> canonical input scale
      1/255 (0.00392157, zp=-128); the "not 1/255 — fitted" caveat
      in Platform constraints applies to v2 only.
      Night A/B vs fp16 (3 sessions x 300 frames each, --core 7,
      conf 0.25, static evening scene; r3 final): stable objects
      (chair, potted plant) match fp16 100% by class in every
      session, box shift 0.8-1.3 px (day ref <=2), dconf mean
      +0.002..+0.010 (no systematic bias; v2: -0.045), vase visible
      in 17/20 steady blocks by v3 (r3; fp16: 16/20 in the same run;
      v2: 0/20). infer 24.8 vs 28.9 ms
      at 25-FPS pacing (\~ 15% int8 gain), FPS identical (source-
      bound) — headroom saved for M4. Working conf for v3: 0.25
      (vase 0.29-0.37 / bowl 0.33-0.45 in r3 whenever detected; both
      objects drop out entirely in 3/20 blocks — f60/f75/f135 — and
      fp16 drops them in 4 blocks of the same run: edge-object
      absence, not a conf shortfall).
      compare_night residual ALARM on r2/r3: confined to the conf
      band 0.18-0.45 (bowl/vase edge objects) where the fp16
      reference itself flickers between runs (bowl<->vase flips on
      the same box across sessions, duplicate conflicting-class
      boxes at f45 r3, conf dips below 0.25 in varying blocks);
      v3 holds these objects MORE consistently than fp16 — the
      binary verdict is too strict for the evening conf band,
      documented, not a defect. Two intermediate sessions were
      scene-contaminated (person crossed between the paired runs;
      also object layout changed between hours) — discarded;
      methodology lesson: A and B runs must capture the same static
      scene within one session.
      v2 verdict: night A/B re-run done 2026-10-26 — ALARM confirmed
      (systematic dconf -0.045, vase missed 20/20 steady blocks,
      bottle down to -0.24): the recalibration did not fix v2's
      night bias. v2 superseded by v3 for night scenes, file kept
      for reference. Fallback (path A) never needed for v3.

- [x] M2.4-b: model-optimization backlog (reconstructed 2026-10-28;
      CLOSED 2026-11-17): (a) DONE 2026-11-01: formal day A/B for v3 (see the
      v3-vs-fp16 day A/B in state.md; the prod delta is +34%: 29.5 vs 22.06 verified 2026-11-01); (b) MMSE
      re-quant with a larger sample budget — 50 samples fit the
      Colab 12 GB, 200 OOM (see the M2.4 recipe; an mmse model exists and is the working
      model since 2026-10-30 — see the int8 notes in Platform
      constraints). Update 2026-11-01: the budget stays capped at
      50 frames, but the composition changed — int8_mmse_v5 is
      mmse on a mixed 30-night + 20-day set and is the working
      model since 2026-11-01 (v4-vs-v5 A/B record in
      docs/state.md, INT8 build history); (c) DONE 2026-11-17:
      transcribed `artifacts/Untitled2.ipynb` (cells 0..33 cover
      Miniconda `rknn-toolkit2==2.5.0` setup, `convert.py` /
      `rebuild_int8.py` / `build_int8.py`, x86 simulator
      `accuracy_analysis` in `analyze.py`, and `onnxruntime` FP32
      `ref_eval.py` -> `ref_preds.csv`; cell 33 confirms no
      `runs/train` or `best.pt` exists — see `docs/state.md`,
      INT8 build history). Future labeled night-scene retraining
      would be a separate training milestone.

- [x] M2.5: multi-core NPU infer (--core, rknn_set_core_mask) — measured.
      Daytime A/B, 300 frames each, steady state (first 60-frame warmup
      block excluded): AUTO 25.1 ms infer, core0 25.1 ms (AUTO == core0 —
      the runtime already picked a single core), cores 012 21.2 ms (\~ 15%
      faster, consistent across all five blocks). FPS unchanged (\~ 30.2
      steady in all runs): the pipeline is source-bound at the camera's
      \~ 30 FPS cadence, sum stays 33.1 ms everywhere — the saved \~ 4 ms is
      headroom that pays off only when the source exceeds 30 FPS (M4).
      Recommended run flag: --core 7; default stays AUTO so the
      historical baseline remains reproducible. mpp_buffer init assert
      seen in every run incl. pre-patch smoke — benign so far;
      re-checked in the night A/B (2026-10-26): 2 asserts at startup
      of every run, A=2/B=2 in all compare outputs — still benign.
      Update 2026-10-27: root-caused — the prints were OUR OWN
      mpp_buffer_group_get calls with caller=nullptr (decoder x2,
      encoder x1); fixed by passing __FUNCTION__. Zero prints since,
      [timing] unchanged — see Platform constraints.
      Follow-up (same day): the 012 gain is CPU-frequency dependent.
      With CPU governors on performance, cores 012 reproduce 21.2 ms
      (steady 20.5-21.6) and AUTO stays 25.1 — both match the morning
      numbers exactly. After an idle period on the default governor,
      cores 012 degrade to \~ 25.1-26.0 (no gain at all), while AUTO is
      unaffected in both states: the multi-core split is coordinated by
      the CPU, so CPU performance is a prerequisite for the M2.5
      numbers. NPU/DDR governors = performance are confirmed harmless
      (AUTO baseline unchanged, 41.6C, npu 1 GHz, dmc 2400 MHz).
      NPU load during a cores-012 run (debugfs, sampled mid-run):
      Core0 20% / Core1 19% / Core2 16% — the work is actually spread
      across all three cores, evenly within counter resolution.
      Update 2026-10-30 (supersedes the spread reading): 1280x960
      pipeline, daytime, steady, mask A/B 600 frames each: --core 1
      32.5 ms / --core 3 32.6 / --core 7 30.0 (<=2.5 ms gain; the
      earlier 25.1->21.2 delta does not reproduce on v3/mmse at this
      pacing). Debugfs, --core 1: only Core0 busy \~ 30%, Core1/2 at
      zero — single-core execution; --core 7 reads \~ 11-13% per core
      (same total work through rotation/counter smoothing, not layer
      parallelism) — the earlier 20/19/16% reading is re-interpreted
      the same way. The 21.2 ms figure quoted in
      scripts/set_governors.sh belongs to the older setup.

- [x] M2.6: v4 recalibration under the 1280x960 pipeline + mmse A/B — CLOSED 2026-11-01 (last sub-item (c) done; see state.md registry)
      (plan fixed 2026-10-30). Quality-first framing: lighter models
      (yolov5n, 512x512) REJECTED by owner decision — see the 960p
      section; one model = one NPU core (Platform constraints), so
      FPS work is frozen at \~ 20 FPS source-bound. Steps:
      (a) DONE 2026-10-30: fresh dump from the 960p pipeline
      (--cal 100 --cal-interval 15, \~ 120 MB on /tmp, now
      dataset_day3) -> re-quant via the model-zoo convert.py with
      mmse -> yolov5s_relu_int8_v4.rknn (48 min Colab — see INT8
      build history);
      (b) DONE 2026-10-30: three-way A/B (v3/v4/int8_mmse) on the
      day, dusk and night dumps within one session — see docs/state.md (INT8 build history);
      (c) DONE 2026-11-01: bench_npu 15.67 ms @7 reproduces 15.4 @012 within 2% — outlier explained, not an artifact; parallel-contexts gain 1.40x confirmed vs 22.06 @1 (same session, quiet); integration remains M5;
      (d) DONE 2026-10-30 (INT8-vs-INT8): night A/B on dataset_mix,
      gamma 2.0, conf 0.18 — v4 == v3 except one isolated lost
      detection (n2_cal_0040; details in docs/state.md (INT8 build history).
      Remaining from (b)+(d): the owner's working-model call —
      MADE: int8_mmse 2026-10-30, superseded by int8_mmse_v5
      2026-11-01 (v4-vs-v5 night/day A/B, docs/state.md). Still
      open: a formal fp16-reference check for the current working
      model (v5) — CLOSED 2026-11-04, both halves done (night
      2026-11-01, day 2026-11-04; see below). The four-way day A/B
      of 2026-11-01 covered v3/mmse/v4 only. Progress 2026-11-01
      evening: the NIGHT half
      is done live (600 frames each, one static scene with the
      restored vase) — v5 == fp16, no ALARM; the soft mmse
      small-object signature confirmed (bowl \~ -0.07, presence
      100%); record in docs/state.md. CLOSED 2026-11-04: the DAY
      half is done live (600 frames each, one static day session,
      conf 0.25, --core 7; scene re-arranged since the night run --
      the blue vase moved to x \~ 325 and is labeled "bowl" there,
      bottle at x \~ 384) -- v5 == fp16 on the main object set (deltas
      -0.02..-0.03, 100% presence); the only material gap is bottle
      (mean -0.13, presence 80% vs 98%), entirely inside the
      threshold band. Full record: docs/state.md, "fp16-reference
      check, v5, DAY half". Registry candidate: under steady CFR the
      [timing] sum is a pacing constant; load is visible in infer
      and the mirrored cam only.

- [x] M3-alt: NV12-family model input — probed and closed negative. The
      RKNPU2 API on board (rknn_type.h / rknn_api.h) has no YUV tensor
      types: rknn_tensor_type is numeric only (FLOAT/INT/BFLOAT),
      rknn_tensor_fmt is layout only (NCHW/NHWC) — set_io_mem cannot
      declare an NV12 input, zero-copy YUV does not exist in this SDK.
      Confirmed against the full toolkit changelog (v0.6..2.5.0, no NV12
      entry) and the official demos (all do YUV->RGB via RGA/CPU). Even
      hypothetically the win is \~ 1 ms of rga (0.8 -> \~ 0.4) on a 39.8 ms
      frame (<2%): not worth a model rebuild + requantization. The real
      FPS lever is the model input size — see M3-alt2.

- [x] M3-alt2: yolov5s_relu_int8 @ 512x512 — closed by decision, not
      measured: smaller input means smaller grids (mid head 40x40 ->
      32x32), and losing small/distant objects at night is unacceptable
      for this task. The \~ 5 ms projected infer saving does not buy back
      the recall risk. 640x640 stays; model-side resize levers are
      exhausted — remaining FPS levers are on the platform side.

- [x] M3.5: netsend — network preview subsystem (design agreed
      2026-10-24). STATUS 2026-10-26 (day session, v2 model —
      superseded by v3 later the same day, see M2.4): phase A
      LIVE on both transports, PULL is the product.
      - h264 TCP pull (product path, VERIFIED live 2026-10-26):
        net_encoder listens on --net-port (default 1234), the viewer
        connects ffplay -fflags nobuffer tcp://<board-ip>:1234; the
        run command carries no addresses. One viewer; no encode until
        the first viewer connects (publish() sees a null context);
        a stalled viewer is dropped via `SO_SNDTIMEO` (2 s initially; retuned to 15 s on 2026-11-06), a viewer
        drop reopens the listener without touching the pipeline.
        Live log confirmed: listener up before the viewer, "viewer
        connected" at connect time, pipeline steady (\~ 26 FPS,
        sum \~ 38 ms).
      - Raw NUT (tensor path, --net): TCP server, 640x640 letterboxed
        rgb24; verified end-to-end in VLC. Demoted to diagnostic duty
        2026-10-26: \~ 246 Mbps (640x640 rgb24 @ 25 fps) vs \~ 12 Mbps
        h264 (default CBR; 2500 kbps is plenty) — fine for
        pixel-accurate debugging, but saturates a LAN link.
      - UDP push (--net-host <pc-ip>) stays the legacy opt-in (the
        Windows IPv6-bind lesson below applies to push mode only).
      NetControl DESCOPED (owner decision 2026-10-28): the pull
      model makes stream on/off implicit — publish() is a no-op
      with no viewer, a stalled viewer is dropped (SO_SNDTIMEO)
      and the listener reopens — no explicit control is needed;
      fps/quality are startup flags (--net-fps/--net-bitrate),
      per-run changes are not required. Revisit only if headless
      remote control (no SSH) or M5 per-stream control ever
      demands it. RTSP phase B and NetSink (RTSP/WebRTC) are DESCOPED
      (owner decision 2026-10-28): not needed in the foreseeable
      future — the h264 TCP pull is the final preview transport;
      revisit only with a concrete remote-viewing requirement.
      FrameTap full-frame path removed the same day (owner decision):
      publish_full_frame (clean
      stream without overlays) deleted from the code — the
      overlayed model-input stream is the only wanted preview;
      FrameTap as a design element dies with it.
      net/ family (design, after the descoping — see above):
      NetEncoder (libavcodec h264_rkmpp wrapper — the installed
      self-built ffmpeg (8.1 line, libavcodec 62.28.103, tip
      129a3cf0d7) has rkmpp ENCODERS, the hardware does the encode,
      zero-CPU like the MPP decoder; the tree carries the rkmpp EOS
      fixes also upstreamed as PR #273; qp_*/intra-refresh available,
      rc_mode REJECTED by the live encoder — see Platform
      NetSink (RTSP/WebRTC) — descoped 2026-10-28 with RTSP phase B
      (owner decision, see above; not a live plan). H.264 packets =
      second legal memcpy alongside the MJPEG packet.
      Preview path is strictly opt-in, never part of
      the standard run or benchmarks. Priority vs M4: owner decision
      — if netsend is a working tool, it goes first (it is also the
      debug tool for M4).
      History (dated facts kept as recorded):
      - 2026-10-24: phase A landed as raw NUT over TCP:1234, not the
        designed h264 first (libavformat 62 from the self-built
        ffmpeg 8.1, ABI pin, see Platform constraints); the tap was
        the designed full-frame tap was publish_full_frame
        (removed 2026-10-28 with the FrameTap descoping, see above).
      - 2026-10-25: live streaming verified (continuous frames with
        YOLO overlays; the earlier "first frame only" issue gone).
        h264_rkmpp MPEG-TS/UDP landed as the tensor path: the
        encoder publishes the NPU input tensor AFTER GPU box drawing
        (draw-fence poll before RGA), crops the visible letterbox band
        (srect y=[140,500) for the 640x640 tensor) and converts
        RGB888->NV12 1:1 into its own ping-pong NV12 dma-bufs. The
        stream is the band at its NATIVE size — 640x360 for 1280x720,
        no upscale (the x2 upscale was tried first and dropped: adds
        no detail, only bitrate and RGA work). Boxes ride into the
        stream for free. Muxer patch for late joiners: mpegts_flags
        +pat_pmt_at_frames, pat_period 0.1, sdt_period 0.25.
        Measured: 600-frame run, steady \~ 48 ms sum (\~ 20.8 FPS
        evening), the encode does not stall the pipeline.
      - Viewer-side lesson (UDP push, Windows): ffplay udp://@:1234
        binds :: (IPv6) and receives nothing — bind
        udp://0.0.0.0:1234 explicitly (verified via
        Get-NetUDPEndpoint). The 2026-10-25 UDP latency closure is
        M3.9, player-side.
      - A benign-looking mpp_buffer ref_count warning appears at
        shutdown on the rkmpp-encoder path (the init assert itself was
        root-caused and fixed 2026-10-27, see Platform
        constraints) — watch on future runs. Seen again on the
        2026-10-26 pull run, still benign.
        Update 2026-10-28 (closure): h264 pull run against the rebuilt
        binary (installed .103, EOS fixes f5f6da6337 + 129a3cf0d7),
        1200 frames, viewer attached from connect through shutdown —
        stderr clean, no ref_count warning at teardown (the final
        mpp_buffer line is the normal service_deinit info, not the
        warning). Note closed: the symptom was the encoder
        teardown/flush path, covered by the EOS fixes (PR #273).
        tools/test_rkmpp_flush.c removed with the closure.
      - 2026-10-28: encoder input switched to zero-copy DRM_PRIME
        (801ba85): the ping-pong NV12 dma-bufs are allocated with a
        16-aligned ver stride (360 -> 368 rows) and handed to
        h264_rkmpp as AVDRMFrameDescriptors (chroma plane at
        w * vstride); the wrapper imports the fd (mpp_buffer_import)
        — zero CPU pixel copies, the per-frame system-memory copy
        path is retired. Verified live (1200 frames, viewer
        attached): MPP accepts the descriptor geometry ("stride
        [640:368]"), enc flat 1.0-1.4 ms (the 1.8 -> \~ 15 ms drift
        is gone), colors clean on the stream. The earlier "missing
        hw_context" review hypothesis was disproven by reading
        rkmppenc.c — see Platform constraints, rkmpp encoder input.

- [x] M3.6 (closed negative): box drawing via RGA — planned, probed
      live with yolov5 detections, retired. The open check (a) turned
      out fatal: RGA fill is not routable on this board (see Platform
      constraints) — every imrectangle call failed with "invalid
      function policy", no boxes were drawn, and a standalone probe
      crashed the kernel. Never re-open. The useful findings survive:
      the 90-degree rotation myth was the improcess usage arg
      (IM_HAL_TRANSFORM_ROT_90), and box rects must be clipped to
      [lb_top, lb_top+lb_h) — the GPU path inherits both lessons.
      CPU drawing returned as the fallback (draw_boxes_cpu,
      pipeline.cpp).

- [x] M3.7: GPU box drawing (Mali G610, EGL/GBM) straight into the
      NPU tensor. The rknn tensor dma-buf is imported as an EGLImage
      (attachTensor); quads drawn with one draw call per frame; native
      fence sync; the h264 path orders GPU/RGA by poll() on the exported
      draw fence (this RGA driver ignores improcess acquire fences),
      syncCpu() remains for the CPU reader only. Y-orientation:
      GL origin (bottom-left) IS memory row 0 — no flip; the earlier
      mirrored boxes came from a probe that sat at the center row,
      which is symmetric under a flip and could not detect it (a live
      frame did). Outline 1 px (owner's pick, visually verified on
      live frames). Colors/geometry identical to the CPU fallback
      (scale = model_w/cam_w, lb_top, person red 255/64/64, chair
      green 64/255/64, others yellow). A/B, 240 frames each, viewer
      connected, steady blocks: CPU 38.0 ms (\~ 26.3 FPS) vs GPU
      38.3-38.6 ms (\~ 26.0) — timing parity; GPU wins on outline
      quality and zero CPU writes into the tensor. mpp_buffer init
      assert seen in every run incl. this milestone — confirmed
      benign. Update 2026-10-27: root-caused and closed — see
      Platform constraints (mpp_buffer_group caller).

- [x] M3.8: camera disconnect recovery (USB replug). dequeue() classifies
      the failure: ENODEV/EIO are recoverable, any other errno is a hard
      error ending the run with exit code 1 (run() -> -1, main() maps it).
      Recovery: up to 20 attempts x 1 s (the original 10x1 s window was
      too short — observed USB re-enumeration on this board took \~ 13 s);
      each attempt re-runs the full open+verify path (S_FMT, G_FMT
      check, REQBUFS, mmap, QBUF, STREAMON). Node discovery is outside
      the camera class (the mutable-node design was rejected and
      refactored away in the same revision): find_usb_capture_node()
      prefers the configured path, falls back to USB-filtered numeric
      /dev/video* candidates with a trial setup; the pipeline tracks `SourceSlot::node` (`srcs_`) and adopts a re-enumerated node (verified live: video20
      -> video21, recovery on attempt 13, stream continued, viewer
      re-synced via repeated PAT/PMT without a restart). Permanent
      unplug: gives up after 20 attempts, exit code 1 — verified. Known
      cosmetic (owner's call, left as is): the "scanning /dev/video*"
      line prints on every attempt. The no-heap constraint is a
      project rule now (see Rules of
      the project); the refactor record is closed.
      Post-recovery artifacts fixed (2026-10-25): a dying camera can
      emit a zero-size buffer and mid-stream JPEG fragments; MPP may
      decode a fragment "successfully" into garbage that RGA stretches
      into the NPU tensor, so YOLO hallucinated phantom boxes on the
      stream right after a replug. Fixes: zero-size frames skip the
      decode (pipeline), a 3-frame warm-up discard follows reconnect
      (pipeline, c870455), and the decoder rejects any packet without
      SOI as defense in depth (f0ff5bb). Verified live (video20 ->
      video21, recovery on attempt 9, \~ 2 s): clean stream after
      reconnect, no phantom boxes, recognition unchanged; the SOI
      guard did not trigger (the driver resumed with full frames).
      Startup fallback added (2026-10-25, 1f851e6): a configured node
      missing at launch (ENOENT, e.g. after a replug re-enumeration
      before the app starts) no longer aborts the run — the pipeline
      falls back to find_usb_capture_node() and adopts the winner
      (verified live: --device /dev/video20 with the camera
      re-enumerated on video21 -> "discovery adopted /dev/video21",
      normal start, detections live). Non-ENOENT open failures (busy,
      permissions) stay fatal: a silently substituted source is worse
      than a loud one.

- [x] M3.9: preview latency — closed 2026-10-25, player-side. Symptom:
      the UDP/MPEG-TS H.264 preview on the PC lagged reality by \~ 5 s
      while the pipeline itself runs \~ 48 ms end to end (cam \~ 17-28 +
      infer \~ 29) — the delay is transport/player-side, not the
      pipeline. Cause: ffplay defaults (analyzeduration 5000000 us = 5 s
      of probing plus input buffering; the player starts 5 s behind and
      keeps a buffer). Fix: the reference viewer invocation is now
      ffplay -fflags nobuffer -flags low_delay -framedrop -probesize 32
      -analyzeduration 0 -vf setpts=0 -f mpegts udp://0.0.0.0:1234
      (confirmed live: lag dropped drastically, hand-wave test). No code
      changes. Update 2026-10-26: with the h264 TCP pull the same
      no-buffering principles apply; the pull viewer command
      (ffplay -fflags nobuffer tcp://<board-ip>:1234) needs no input
      format flags — ffplay autodetects MPEG-TS. Follow-up if backlog
      ever accumulates: source pts from
      camera wallclock instead of the fixed 3600-tick step (21-26 real
      FPS vs 25 declared); muxer omit_video_pes_length stayed untouched at
      that time. Closed 2026-11-28 by PR #157: the MPEG-TS muxer now sets
      `omit_video_pes_length=0`.
      2026-10-31, from the mpv viewer session: the next latency front is
      the board encoder — GOP 25 frames or shorter (start and post-drop
      recovery are keyframe-bound), B-frames off, UDP/RTP instead of TCP
      (head-of-line blocking); see the Viewer section.

- [x] M3.10: detection smoothing — closed 2026-10-26. BoxSmoother
      (include/box_smoother.h): EMA on box coords (alpha=0.5,
      effective window \~ 2-3 frames), greedy IoU>0.3 + class match,
      miss<=2 decay, fixed 32-slot array, zero heap. Per-frame CSV
      via --box-log: raw jitter \~ 4 px per object -> \~ 2.5 px smoothed
      (\~ 1.5-1.7x); timing unchanged (26.2 FPS steady). Earlier \~ 17 px
      estimate superseded: it counted low-conf flicker
      (bottle<->vase flips, n=46 vs n=300).

- [x] M3.10-b: Kalman trajectory tracker (reconstructed 2026-11-04 --
      the subsystem had no roadmap record; it pre-dates M3.11):
      global greedy IoU association (pairs sorted descending by IoU) over a per-track constant-velocity
      Kalman filter (one 2-state filter per axis), ring trajectory
      per track (300 pts, \~ 12 s at 25 fps), no heap/statics
      (fixed-capacity members, project rules). Consumes the SMOOTHED
      detection list in publish_oldest(); VFR handled honestly -- dt
      from the real timestamps, clamped (kDtMaxMs=500).
      Size-consistency gate ([kSizeMin, kSizeMax] % of the track's
      EMA size): a partial half-out-of-frame box must not steal the
      IoU match and inject a velocity spike (live run 2026-11-03,
      id=4: v_y -182 px/s on a standing person). Tentative tracks
      confirm after kConfirmHits=3 consecutive matches; a confirmed
      track dies after kMaxMiss=15. Throttled report: every 15th
      frame, up to 8 tracks (id/state/c/v/n_pts).

- [x] M3.11: trajectory trail -- CLOSED 2026-11-04. Ring points
      rendered as 3x3 px GpuBoxes in the SAME batch as the detection
      boxes (no new primitive, no VBO layout change): Tracker gained
      the public recent_points(id, stride, dst, dst_cap) accessor
      (TrajPoint moved to the public section; the ring stays
      private). The pipeline maps samples with the SAME
      scene->tensor mapping as the box loop (x*s, y*s + lb_top);
      only TRACK_CONF tracks draw a trail; detection boxes win the
      128-box VBO budget (trail pushes stop at the cap; the CPU
      fallback draw_boxes_cpu inherits the trail for free). Palette
      by id % 8 (trail_color, visually disjoint from det_color;
      white -> dark red {200,0,0} after the live review -- white
      vanished on white walls). Tuning commit 8a89e0a: stride 8->4,
      cap 16->20 (\~ 3.2 s window at 25 fps), spatial dedup (a point
      is skipped if within 4 px of the previous point of the SAME
      track; dedup state is per-track, tracks never suppress each
      other), alpha fade step 16->10. Verified live (3000-frame run,
      h264 pull): trail geometry correct on stream screenshots, post
      0.7-1.1 ms / sum \~ 86.5 ms / 25.0 FPS unchanged -- GPU cost in
      noise. Commits: 91f751e (trail), 8a89e0a (tuning). Patch
      lesson (repeated): patch5 v1 anchored on the DESIGN sketch,
      not the inserted text -- aborted safely by the anchor check;
      anchors must be verified against the file as it IS.

- [x] Refactor audit (owner-requested, closed 2026-10-27): a full pass
      over the audit checklist, all findings fixed and verified live.
      - det_color -> switch (a469e06).
      - GpuBoxDrawer: the last raw owning pointer (pimpl State*) removed,
        State by value in the header; make_current/make_program/draw_quad
        became member functions (State is private — anon-namespace free
        functions lost access); zero new/delete left (185b843).
      - done() leak fix: GBM device destroy + gbm_fd close + dlclose now
        unconditional (init may fail after dlopen; the old early return
        on dpy==NO_DISPLAY leaked all three on that path) (ed523cf).
      - DetList/GpuBoxList: PodList<T, N> template through the
        postprocess -> smoother -> pipeline chain; per-frame detection
        buffers are preallocated Pipeline members; signatures switched
        to out-parameters (f501ea1).
      - Regression caught on the live run (see the buffer contract rule
        above): fixed in 705636b.
      - Heap scan after the pass: the only real allocations are
        rknn_engine out_attrs_/out_mems_ (init-time); zero heap traffic
        in the steady-state per-frame path.
      - Live verification (3000 frames, h264 pull, steady): det count
        2-6 per frame, person tracked in and out, sum \~ 48 ms \~ 20.8 FPS —
        parity with the M3.7-era baseline. Box jitter visibly reduced —
        a side effect: the 32-slot tracker no longer churns on \~ 30
        duplicate copies of one object per frame (the old accumulating
        DetList fed them to BoxSmoother every frame).
      - Spawn dedupe (2026-11-04): an unmatched detection overlapping
        an alive track above kSpawnDedupeGate (kIoUGate/2) is
        suppressed instead of spawning a duplicate track (commit
        f0972d9). Verified live: 1200- and 3000-frame runs, both
        logged suppressions were genuine duplicates of an active
        track; a new object entering over a coasting track is not
        yet stress-tested against this gate.

- [x] P0/P1 hardening pass (2026-11-02, CLOSED): a reliability review
      of the whole tree before the M5 refactor; every patch is an
      anchor-verified, all-or-nothing script; every change verified
      by build + live h264 runs (steady sum 95.2-95.8 ms / \~ 20.0 FPS
      unchanged across the series).
      Commits: 706f9e2 (P0-1), 5ccf687 (P0-3+3b), 2511123 (P0-5),
      89bd163 (P0-2/P1-1/P1-6), c129841 (P0-4/P1-6), eb86679 (P1-2),
      05f6d3d (P1-3), 15ffa5b (P1-4), ceec21d (P1-5/P1-7), plus the
      CMake and README doc commits.
      - P0-1 MppDecoder: the packet is drained per call on every
        path (error and success); on -6/-7 (output poll/dequeue
        failure) mpi->reset() runs first — the permanent -3 after
        a single -6 is gone.
      - P0-2 Pipeline: publish_oldest() bounded wait (5 s) with
        quit_ in the predicate; a timed-out slot is marked drop and
        freed by its worker after the in-flight rknn_run completes
        (never while the NPU reads the tensor).
      - P0-3(+3b) RknnEngine: non-copyable, safe move ctor (hollow
        shell, ctx_=0) — vector::reserve stays legal.
      - P0-4 main: --w/--h validated (16..8192, non-16-multiple
        warning; later abolished in 3c708ec — geometry derived from
        V4L2 G_FMT or JPEG SOFn).
      - P0-5 GpuBoxDrawer: attach_slot() geometry mismatch guard —
        the first attach fixes the shared geometry, any later
        mismatch fails loudly with partial attach cleanup.
      - P1-1 RgaResizer: letterbox geometry is a per-call LbGeom
        value carried through dispatch into the slot — the shared
        mutable members (a cross-thread race under --pool 3) are
        gone.
      - P1-2 yolo_postprocess: degenerate boxes (w/h <= 0) dropped
        before out.push().
      - P1-3 BoxSmoother: global greedy IoU matching (all (det,
        track) pairs sorted by IoU desc, assigned best-first)
        replaces the in-order scan; named class constants. Live:
        a person entering/leaving the scene no longer lets one
        detection steal a track.
      - P1-4 NetEncoder: the NV12 pool is three buffers deep (two
        could run out at the 3-deep rkmpp task queue when VFR
        frames arrive in clumps); the slot advance is modulus-based.
      - P1-5 CameraV4L2: teardown() on every setup_device error
        path after open(); CAP_STREAMING required in the usb node
        check; REQBUFS returning < 3 buffers warns loudly;
        teardown() skips empty slots instead of breaking early.
      - P1-6 graceful shutdown: SIGINT/SIGTERM set a stop flag and
        run() exits through the normal path (ring drain, TOTAL
        summary, encoder flush, camera STREAMOFF); verified live
        with a viewer attached.
      - P1-7(+7b) CameraV4L2: the consecutive-corrupt-buffer streak
        is a class member (survives dequeue() calls, reset only by
        a clean frame or reconnect()); the STREAMON call itself was
        briefly dropped by P1-7 and restored in P1-7b — caught by
        the compiler warning before any live disconnect.
      Declined by review as by-design: decoder/encoder network
      timeouts, socket close in the encoder destructor.
      Open leftovers: the `mpp_meta` `put_meta` negative `ref_count` at
  shutdown was CLOSED 2026-11-09 (`reset_and_strip` in `MppDecoder`,
  see `state.md`, `Shutdown observations`); `CONTRIBUTING.md`
  clarifies plain `constexpr` vs `enum` (`No statics`).

- [ ] M4: pipelining (async RGA), NPU/DDR governor = performance. Only pays
      off once the source delivers more than 30 FPS (infer headroom analysis:
      even a hypothetical 10-15 ms model@640x640 would fit the frame budget
      without pipelining while the source stays at 20-30 FPS — the measured
      yolov8n is 65 ms (M2-alt), so the figure is a target for a future
      lighter head, not a measurement).

- [x] M5: multi-camera (proposal, owner decision 2026-10-26, CLOSED 2026-11-10): 3x USB
      cameras from different room angles. Platform budget fits: 3x MJPEG
      \~ 3 MB/s on the shared USB2 half, MPP decode trivial. RGA needs core
      spreading — everything is pinned to RGA3 core0 today (imconfig);
      three single-pass 720p->640x640 jobs want RGA3 c0/c1 + RGA2E or the
      scheduler. NPU fits: \~ 3x current load is \~ 50% per core; pure infer
      is 15.4 ms/frame regardless of stream count — scheduling strategy
      (round-robin frames vs 3 RKNN contexts) is an open question.
      Update 2026-10-30: the one-model-one-core finding (Platform
      constraints) settles the scheduling question in favor of 3
      RKNN contexts with masks 1/2/4 — a single context never uses
      more than one core; single-context infer reads \~ 30 ms, so the
      3-context ceiling is \~ 90 FPS inference-side, camera pacing
      permitting.
      Update 2026-11-01: the 3-context worker pool is built and
      verified detection-correct by tools/oracle_check.py against
      an independent RKNNLite oracle on the live pipeline (base
      and pool runs, 960p): phantoms=0 in both, dconf <= 0.0003,
      IoU >= 0.94 on matched frames; residuals only at the 0.25
      threshold edge (cls 60) — see docs/state.md, Pool oracle
      verification. Effective pool throughput: 45.9 ms per 3
      in-flight frames \~ = 15.3 ms/frame, at the bench_npu 3-core
      ceiling (figure registry in docs/state.md). Remaining for
      M5 proper: the multi-camera refactor (per-cam cam+dec+rga
      chains) below — the single-camera pool pacing at the real
      camera cadence is implicitly proven by the same live runs.
      Update 2026-11-09..10 (config + `Pipeline` source slots + non-blocking
  dispatcher): `Config::sources` (`std::vector<SourceEndpoint>`,
  `SourceKind::V4L2` / `NetMjpeg`) accumulates any combination of
  repeatable `--device` and `--net-src` entries from INI or CLI
  (e.g. 1x USB + 2x HTTP MJPEG), and `Pipeline` held up to 3 active
  sources in `srcs_[kMaxSources]` *(raised to 4 sources / `2x2` grid in Stage 6)* (`std::variant<CameraV4L2, NetMjpegSource>`
  per slot, non-blocking round-robin `dequeue_next_source` with per-slot
  2 s stall watchdog `last_ok_tp`, independent reconnect and warmup).
  Closed 2026-11-10: per-source `MppDecoder`, `BoxSmoother`, `Tracker`,
  `LbGeom`, and `aux_fd` live in `Pipeline::SourceSlot`; verified live
  on 1280x960 V4L2 + 720x1280 NetMjpeg over 3000 frames at 49.75-51.83 FPS
  wall with eager DONE-slot draining, full-frame TCP readiness checks,
  latest-buffer V4L2 draining, and 0.6-0.9 ms GPU+RGA+H.264 multi-view encode.
      Pipeline refactor: an array of cam+dec+rga chains, each with its
      own dma-buf/tensor pool, plus a round-robin dispatcher; per-cam
      BoxSmoother. Fusion is NOT volumetric on this NPU (BEV/3D
      transformers are out of reach at 22 ms/infer): path A is one-time
      geometric calibration (chessboard or 4+ known floor points per
      camera) -> homography cam->floor plan -> box-bottom projection
      gives per-object (x, y) in meters; cross-camera track matching by
      world proximity + class; EMA reused as-is. Cheap first step:
      single-camera floor projection + minimap overlay in the stream.
      Known traps: per-camera night exposure differs -> per-cam
      conf/gamma tuning; 10 cm of calibration error is a permanent
      10 cm object error. Portability: moving to another room = geometry
      recalibration per camera (lighting-independent); model INT8
      recalibration only if the lighting regime differs materially
      (v1->v2 precedent), conf band re-checked from logs on day one.

- [x] M5.1: per-frame encoder band (recorded & closed 2026-11-10):
      injected per-frame `Slot::lb` into `NetEncoder::publish` / `prep_frame`.
      Matching aspects keep the 1:1 crop; mixed aspects (e.g. 1280x960 +
      720x1280 portrait) fit the source band into the encoder frame via
      `band_geom` and refill NV12 bars with gray 128 on geometry changes.
- [x] M5.2: shared-tensor letterbox bar refill (recorded & closed 2026-11-10):
      `RgaResizer` writes only `drect`; when alternating sources with
      different `LbGeom` share a slot tensor, `Pipeline::frame_dispatch`
      now refills the tensor with gray 128 (`DmaSync` + `cache_drop`)
      whenever `sl.lb != ss.lb`, eliminating cross-aspect bar ghosting.
      Multi-view composite canvas in `NetEncoder` closed 2026-11-10:
      `nsrc == 2` streams 1280x480 Side-by-Side (2x1), `nsrc == 3` streams
      1280x960 Grid (2x2) via a persistent 4th NV12 DRM buffer + RGA3
      `imcopy` (`enc=0.9-1.3 ms` over 3000 frames).
- [x] M5.3: narrow `pool_discard(int src_idx)` by `sl.src_idx` (recorded &
      closed 2026-11-10): mid-run recovery of one source now discards only
      in-flight slots of the failed source while preserving healthy
      neighbors' slots in `pub_` in FIFO order. Verified live via proxy
      drop/reconnect at \~50 FPS.
- [x] M5.4: `NetPreview` `--net-fps` pacing, `enc=` timing, and `--pool 3`
      single-core infer attribution (recorded & closed 2026-11-10):
      added `pace_fps_` / `next_send_us_` frame gating in `NetPreview`
      and wrapped `preview_->publish()` in `enc_ms`. Live 3-way A/B
      (1a no-viewer, 1b `--net-fps 5`, 1c `--net-fps 25`) confirmed that
      `infer ~45.6 ms` occurs under `--pool 3` even without `--net` (each
      pooled engine is pinned to a single NPU core 1/2/4 at low DVFS load
      vs `--pool 1 --core 7` \~23-25 ms; with 2 active cameras at \~50 FPS
      DVFS scales up and `--pool 3` infer drops to \~30.2-32.0 ms).
- [x] open q: CLI source order (closed 2026-11-10): verified in
      `src/config/cli.cpp` and `src/config/option_registry.cpp` — both
      `--device` and `--net-src` append to `cfg_.sources` in exact `argv`
      order.
- [x] MediaSource wrapper (proposal 3.1, recorded &
      closed 2026-11-10): include/media_source.hpp -- one concrete
      owner of the two source kinds. The std::variant moved into the
      wrapper's private: (project rule in [CONTRIBUTING.md](../CONTRIBUTING.md#coding-rules): no virtuals, no heap -- every
      per-source call is a one-line std::visit, static dispatch).
      with_src and all 9 call-site lambdas are gone from Pipeline
      (start_source, init_one_source, try_dequeue_round,
      dequeue_next_source, run, handle_source_failure); init-path
      escape hatches camera()/net() remain for USB node discovery
      only. Verified: build green, tidy 0 findings (all 21 .cpp),
      live smoke 900 frames V4L2 (geometry read, tracks, late-join,
      clean EOF drain), mixed-source V4L2 + net-src run (both
      use_camera/use_net branches, round-robin s0/s1, per-source
      tracks, Traj wraparound at pts=300, multi-view enc).
      Closed: live M5 `light-usb-replug` drill verified (`s0` detached -> `s1` uninterrupted -> `s0` re-attached).
- [x] PodRing<T, N> ring generalization (proposal 3.2, recorded &
      closed 2026-11-10): include/pod_ring.hpp, the ring twin of
      PodList<T, N> (push/pop/front/clear/size/empty/full, back(k)
      indexing from the end, push_slot() for an in-place fill).
      Absorbed all three hand-written rings: PubFifo (slot_ring.hpp
      -- the loud-log guards stay in the wrapper), Tracker::Traj
      (tracker.hpp -- recent_points() walks via back(k)),
      NetEncoder::pkts_ (net_encoder.h/.cpp -- push_slot() fill; the
      overflow policy unchanged verbatim: full-queue flush + forced
      IDR). Verified: build green, tidy 0 findings (all 21 .cpp),
      live smoke 2x900 frames (trails render, late-join wait_key_
      path, clean EOF drain, \~20 FPS unchanged). Closed: stalled-viewer probe confirmed `PacketQueue` overflow flush + forced IDR recovery.
- [x] Typed vstage in GpuBoxDrawer (proposal 3.3, recorded &
      closed 2026-11-10): State::vstage becomes
      std::array<BatchVert, GpuBoxList::cap * kVertsPerBox>.
      BatchVert + kVertsPerBox moved to the header (the .cpp's
      kVboBytes references them via GpuBoxDrawer::); the raw
      uint8_t[36864] buffer, the magic 36864, static_assert,
      alignas(4) and the reinterpret_cast are gone -- the size and
      layout are now compiler-derived from the struct definition.
      Bit-identical by construction: 128 x 24 verts x 12 B. The
      BGR/probe-calibration comment moved with the struct into the
      header. Verified: build green, tidy 0 findings (all 21 .cpp),
      live smoke 900 frames V4L2 (boxes, colors, trails rendered
      identically, clean EOF drain).

- [x] M6: toolchain hygiene (recorded 2026-10-27 by owner, restored
      from session notes 2026-10-28): (a) clang-format — one enforced
      style across the tree; the recurring whitespace-only artifacts
      (empty lines sneaking into headers, see the pipeline.hpp restore
      of 2026-10-28) are the symptom this closes; (b) gtest unit
      tests — GoogleTest against the pure-CPU logic that today is
      verified only by live runs: yolo postprocess decode (grid/anchor
      math, NMS, letterbox mapping T) and BoxSmoother (EMA, IoU
      matching, miss decay). Hardware stages (MPP/RGA/RKNN/encoder)
      stay out of unit scope — live-run territory. Open sub-questions:
      the exact .clang-format profile (reference files: gpu_box_drawer
      style per project rules) and the first covered module.
      *(Update 2026-11-17: `.clang-format` and 54 host unit-test suites + 5 TSan suites under `tests/` have landed across Stages 0–7 and `fix/audit-p1` Stages 1–6.)*

## Architectural Refactoring (Stages 0–7, 2026-11-12..17)

Completed on `fix/audit-p0` (up to `3ccd8ae`, PR #71; merged into `master` in PR #73). See [CLAUDE.md](../CLAUDE.md) and [state.md](state.md) for verification details.

- [x] **Stage 0 — Safety net & reference chain (PR #6, issue #32):**
      Extracted SDK-free domain types into `include/core/` and `src/core/`, added standalone host unit tests (`tests/CMakeLists.txt`), Layer A MJPEG replay (`misc/ref_evening.mjpeg` + `tests/data/ref_evening.csv`), and Layer B golden regression (`tests/test_reference_chain.cpp`).
- [x] **Stage 1 — Global state removal (PRs #7–#9, #51):**
      Replaced globals with `ProcessEnv` and `SignalWaiter` (`StopFlag`), grouped `Config` by consumer (`sources`, `InferConfig`, `CalConfig`, `StreamConfig`), and injected `const Log&` across all components (leaving `std::cout`/`std::cerr` ownership only in `src/main.cpp`).
- [x] **Stage 2 — `InferencePool` & `InferSlot` (PR #10):**
      Extracted NPU workers, per-core masks, ordered result FIFO, and `Abandoned` slot handoff out of `Pipeline`; `OverlaySink` consumes `FrameView` (`include/core/frame_view.hpp`).
- [x] **Stage 3 — Modular sources (issue #15, PRs #16–#17):**
      Introduced `SourceChannel` (`NeverAttached` / `Detached` / `Live`), `UsbNodeLocator` (USB-filtered `/dev/video*` probe), `SourceProber` (dedicated `2 s` re-attach thread), and `SourceSet` (round-robin + `2 s` stall recovery).
- [x] **Stage 4 — `NetEncoder` decomposition (issue #19, PRs #20–#22, #23, #24):**
      Decomposed the monolithic encoder into `EncoderConfig`, `StreamLayout`, `ParamSetCache`, `PtsClock`, `EncodePacer`, `BitmapFont`, `IdlePlate`, `EncoderFramePool` (4-slot NV12 DRM ring), `FrameComposer`, `PacketQueue`, `SessionGate`, `MuxSession`, `H264Encoder`, `NetworkInit`, and `SessionWarmup` (`~NetEncoder() = default`), plus IDR-on-session-start (#23) and `200 ms` multi-view `SessionWarmup` (#24).
- [x] **Stage 5 — `NetMjpegSource` modularization (issue #28, PRs #29–#30):**
      Split HTTP MJPEG pull into `ByteWindow`, `HttpUrl`, `HttpHead`, `MultipartReader` (`core/`), `BufferedSocket`, and `MjpegSlotPool` (`source/`), verified end-to-end over loopback and network drop drills.
- [x] **Stage 6 — Complexity reduction & two-pass tidy gate (issues #34, #39, #42, #43, #48, #51, #55, #37):**
      Extracted `YoloDecoder`, `KalmanAxis`, `Associator`, `TrailWindow`, `BoxMapper`, and `fixed_fmt.hpp`; enforced `readability-function-cognitive-complexity` (`Threshold: 20`) via two-pass `scripts/tidy_run.sh` (`clang-tidy-11` + `clang-tidy==23.1.4` with `build/tidy-cache`); enforced NVMe build storage guard (#48); fixed independent `--dump-cal`/`--cal` (#55) and aged-out `TrailWindow` restart (#37).
- [x] **Stage 7 — Unified `Status` error model & `noexcept` frame path (issue #61, PRs #62–#71):**
      Added `Status` / `Errc` / `ErrnoText` (`include/core/status.hpp`), startup-only `throw_on` (`include/throw_on.hpp`), exit codes `0..3`, `retry_listen()` busy-port recovery, startup 3-head `yolo_head_shape` check, and `noexcept` enforcement on frame paths and thread bodies (`49` unit suites / `7,307` checks + `4` TSan suites / `19` checks).


## Audit P1 Hardening, Accuracy, Labels & Re-ID (Stages 1–6, `fix/audit-p1`)

- [x] **Stage 1 — UB guards, `RknnEngine` I/O safety & `Tracker` tentative expiry (`3411069`, PR #74):**
      Clamped `BitmapFont` glyphs to ASCII `[32..126]`; checked `n_dims == 4` and `NHWC`/`NCHW` layout in `RknnEngine` before `setup_io()`, kept `ctx_ == 0` safe on moved-from engines; added `std::isfinite()` and `DetList::cap` guards in `YoloDecoder`/`Associator`; expired `TRACK_TENT` directly to `TRACK_FREE`.
- [x] **Stage 2 — Teardown wakeup, socket abort & concurrency (`5574053`, PR #75):**
      Connected `StopFlag` into `NetMjpegSource`/`BufferedSocket` (`AI_NUMERICHOST` + short poll slices); added `TcpPullServer::abort_client()` (`shutdown(fd, SHUT_RDWR)`, stalled-viewer teardown dropped from `19 s` to `4.248 s`); added epoch check in `SessionGate`, immediate `detach()` teardown, `kDecErrMax` recovery, and `EINTR`/`bytesused==0` V4L2 guards.
- [x] **Stage 3 — Encoder PTS/drain, pipeline stride/RGA & perf (`80d424e`, PR #76):**
      Forced `LOW_DELAY` drain and `AVDictionary` CBR/IDR in `H264Encoder`; added `SessionPtsFilter` (`pts_clock.hpp`) for viewer reconnects; propagated real `TensorRef::stride_bytes` across `OverlaySink`/`GpuBoxDrawer`/`NetPreview`; used grow-only `MppDecoder::pkt_buf_` and targeted `DmaSync`.
- [x] **Stage 4 — Accuracy, tracker tuning & V4L2 `device_caps` (`f1c224a`, PR #77):**
      Filtered metadata V4L2 nodes via `usb_cap_capture_streaming`; raised `Tracker::kMaxMiss` to `6`, disabled width/height growth on round-2 `anchor_clipped`, and added height-prior relaxation (`kHpDecayStreak = 8`); enabled `YoloDecoder` band-edge recall + deterministic `Box::seq` NMS; skipped `cls == 0` in `BoxSmoother`; re-baselined Layer A (`tests/data/ref_evening.csv`) and Layer B.
- [x] **Stage 5 — Non-overlapping EN/RU track callouts (`17ede94` + `b518c76`, PR #78):**
      Added `GlyphFont` (8x8 ASCII+Cyrillic `128x96` `GL_ALPHA` atlas, free functions) and `compute_callouts()` 14-candidate pill placer with `--label-lang en|ru`; batched `GpuBoxDrawer` (`4608` verts) and matched CPU fallback (`draw_callouts_cpu`); added `TrackState::global_id` (`display_id()`).
- [x] **Stage 6 — Cross-camera Re-ID, RGA rotation & 4-source grid (`8c6b879`, PR #79):**
      Added SDK-free `GlobalTrackTable` (`32` tracks, `45 s` TTL) + async `BasicReidQueue`/`ReidWorker` (4 zero-copy RKNN slots, `FP32`/`FP16`/`INT8`/`UINT8`); added per-call `RGA2` `crop_resize()` alongside `RGA3` `--src-rot 0|90|180|270` (plus `AutoOrient` auto-detection override); raised `kMaxSources` to `4` (`2x2` grid); defaulted `--reid-model` to `./misc/osnet_x1_0_imagenet.rknn` (`--reid-thr 0.62`), added `CalloutHistory` hysteresis, and logged `id=G(L...)` (`54` unit suites / `7,481` checks + `5` TSan suites / `22` checks).

## Audit P2 (#103 review, `fix/audit-p2`)

- [x] **Stage A — Comments, dead code and markers, no behaviour change (issue #106, `fix/audit-p2-a`):**
      VFR pts comments and log lines say the pts comes from the publish time (`fc334e4`); the MPP `teardown()` order rationale is restored; the always-false `clipped` / `occluded` Re-ID fields are removed and `check_ch9_reid_gating` tests the real refusal in `select_crops`; `noexcept` on the frame-path `Pipeline` methods; `choose_reid_core_mask` returns the `RKNN_NPU_CORE_*` names; unused accessors are removed, which also removes undefined behaviour in `ReidWorker` (`feat_dim_` written before its lifetime began); the push allow rule matches `fix/audit-p2-*` only. Verification: [state.md](state.md) (Stage A section).
- [x] **Stage C — One font: baked outline atlas, NO SIGNAL on the label font (issue #108, `fix/audit-p2-c`):**
      The callout outline is baked into a second plane of the DejaVu atlas (`tools/gen_glyph_font.py`: `(L, A)` = fill + the exact union of the former 8 offset passes, `GL_LUMINANCE_ALPHA`, `256x296`, `151,552` B); the text takes 2 passes (all outlines, then all fills) instead of 9, `kVertsPerCallout` `1686` -> `384`, `GpuBoxDrawer` `-208,320` B. The CPU raster moved into `core/overlay_raster.*` (host-tested, PPM dumps); `glyph_font::for_each_glyph` / `raster_text` are the one glyph walk of the GPU quads, the CPU callouts and `IdlePlate`. `NO SIGNAL` is drawn in the label font (21 px capitals, fill only, centered by its ink box); `BitmapFont` and `externals/fonts/stb_easy_font.h` are removed. Verification: [state.md](state.md) (Stage C section).
- [x] **Stage D — Dedup refactor, no behaviour change (issue #110, `fix/audit-p2-d`):**
      `NetEncoder`'s three publishers share one compose-and-encode tail (`enter_session`, `timed_compose`, `compose_and_encode`); `RgaResizer::resize` takes `ResizeSrc` / `CropImage` / `AuxImage` instead of 15 positional parameters; `Pipeline::resize_into_slot` serves `frame_dispatch` and the orient probe (the band is always `band_geom( oriented_dims( raw, rot ) )`, pinned against `SourceGeom::lb` by `test_source_channel`); `NetMjpegSource` has one part-feed loop over two wait policies (`PollWait`, `PartDeadline`); `core/perf_clock.hpp` (`ms_between`, `MaxMs`, `CounterDelta`, `Lap`) and `core/perf_reporter.*` (`PerfReporter`: the source window and both `[perf]` lines, format pinned byte for byte by `test_perf_reporter`) replace 6 `Pipeline` methods / 6 members and 5 `NetEncoder` members. Verification: [state.md](state.md) (Stage D section).
- [x] **Stage E — Header layout by domain folders, legacy `.h` -> `.hpp` (issue #112, `fix/audit-p2-e`):**
      Every root header and its `.cpp` move into `app/`, `sys/`, `media/`, `npu/`, `render/` (new), `core/`, `source/`, `net/`; only `src/main.cpp` stays at the `src/` root; the nine legacy `.h` become `.hpp`; `core-include` allows std and `core/*` only. `git mv` only: `light_ai` and `light_ai_tests` `cmp`-identical to the base. Old -> new table and verification: [state.md](state.md) (Stage E section).
- [x] **Pre-master tails (issue #117, `fix/audit-p2-tails`):**
      A hostname `--net-src` is resolved through `getaddrinfo_a`, bounded by `kConnectMs` and abandoned within `100 ms` on stop (a request glibc cannot cancel stays in `BufferedSocket`); a source back at another size re-attaches (the decoder is re-initialized, the camera and net-source size locks are gone); `rules_lint.sh` `sdk-include`; `RknnEngine::set_core_mask` names its cases; Re-ID stays off when its one-pass crops would exceed the RGA 8x limit; the MJPEG part deadline starts at the first body byte (headers: `kPollMs` from their first byte). `cmp_max` before / after Stage D overlaps (bimodal in both). Verification: [state.md](state.md) (pre-master tails section).

## Soft-RTOS & Preempt-Kernel Cycle (`#123`–`#131`)

- [x] **Soft-RTOS Phases 1–4 (`#123`–`#126`, PR `#127`, `#128`):**
      Added stack prefault, `mallopt` tuning, and RT page-fault/p99 telemetry (`#123`); lock-free `AsyncLogSink` and `PiMutex`/`PiCondVar` (`#124`); systemd `WatchdogSec=5s` `NOTIFY_SOCKET` client (`SdWatchdog`) and RT-throttling control (`#125`); and `cyclictest` jitter bench (`350 us` gate in `#128`).
- [x] **RK3588 `5.10.226-preempt` kernel transition & IRQ offload (`#126`, `#129`, `#130`):**
      Transitioned the board to `Linux 5.10.226-preempt #7 SMP PREEMPT` with cleaned `/proc/cmdline` (`isolcpus=4-7 nohz_full=4-7 rcu_nocbs=4-7 irqaffinity=0-3`) and offloaded GPU and `rkvenc-core` IRQs from CPU4 to A55 cores `0-3` (`#130`).
- [x] **Audit Sprint 1 (`#131`) & Sprint 2 (`5199fe5`, PR `#132`):**
      Sprint 1 (`dbe29bf`, `#131`) fixed RT hot-path and resilience issues across `StreamOutput`, `H264Encoder`, `SdWatchdog`, `CameraV4L2`, and `MuxSession`; Sprint 2 expanded TSan and RT verification to `71` unit suites / `9,617` checks + `11` TSan suites / `6,188` checks.

## Audit Sprint 3, PTS/Wi-Fi Streaming & Viewer Stabilization (`PR #134`–`#137`)

- [x] **Audit Sprint 3 — Scale & ML (`5bf52ce`, PR `#134`):**
      Closed C7/C8 with a 6-slot NPU tensor pool across 3 workers, per-source FIFO, `LbGeom` affinity with `next_slot_` rotation, `wait_any_slot_free()`, `SCHED_FIFO` removed from `ReidWorker`, both RGA3 cores (`CORE0`/`CORE1`) enabled, P5->P3 `YoloDecoder` with `kNmsTopK=384`, `sync_cam()` before `apply_result()`, `kMaxGlobalTracks=64`, `kMaxTracks=16`, `kConfMaxAgeMs=360`, and `BoxFilter` `dt >= 1e-3f`.
- [x] **PTS continuity & Wi-Fi streaming stabilization (`5556c4f` -> `2e3e762`, PRs `#135`, `#136`):**
      Eliminated `qflush=10..13` overflow loops and `+314..+722 ms` PTS jumps via `BasicPacketQueue::push(..., on_flush)` and `SessionPtsFilter::rebase_flushed_key()` in muxer space (0 jumps across a 200K fuzzer with 2,868 key-flushes), and added `--net-gop` (`net_gop=50`, `net_bitrate=2000` in `scripts/light_ai.ini.example`).
- [x] **Viewer tuning, documentation & `#105`/`#119` closure (`6988e11`, PR `#137`):**
      Documented low-latency `mpv` flags, Wi-Fi PSP / PCIe ASPM tuning, and multi-view settings in [`docs/viewer.md`](viewer.md); verified Victory Audit on `master @ 6988e11` (`10,085` unit checks, `6,207` TSan checks, `rules_lint.sh` and 2-pass `clang-tidy` 0 findings) and closed `#105` and `#119`.

## Next / Track A Follow-ups (Backlog)

- [x] **Stage 10 — Transport Backpressure & Adaptive Pacing (`1545f31`, PR `#139`):**
      Added 4-level queue-depth hysteresis in SDK-free `EncodePacer` + `NetEncoder` (`>= 24/32` pause -> `<= 12/32` resume, `1 s` sustained step-down, `8 s` clean recovery hold-down, instant `observe_flush()` escalation, epoch reset). Live `~360 kbps` throttled TCP test (2 sources): `qflush=0`, `pq_max=7/32`, recognition steady at `49.443 FPS`.
- [x] **Re-ID `[perf]` observability & V4L2 `poll(2)` wait (`a3a87c7`, PR `#140`):**
      Replaced idle `sleep_for(1 ms)` V4L2 polling in `SourceSet`/`SourceSupervisor` with event-driven `::poll(2)` (`wait_any()`, dropping `/dev/video20` `eagain` from `~1500/5 s` to `0` across 2- and 4-source runs) and added zero-alloc lock-free `[perf] reid` counters (`crops / drops / matches / ms_max`).
- [x] **Multi-viewer MPEG-TS fan-out relay (`694e35d`, PR `#141`):**
      Added standalone single-file C++17 `epoll_pwait` relay in [`modules/ts_fanout/`](../modules/ts_fanout/README.md) (`127.0.0.1:1234 -> 0.0.0.0:1236`, A55 `cpu 0-3`, `0.1%` CPU, on-demand upstream with `1500 ms` idle grace preserving `enc=0.0 ms`, `188 B` `0x47` packet alignment, per-client `256 KiB` ring buffers with zero HoL-blocking).

## Post-#141: Hardening, Code Audit and Latency Cycle (`PR #142`–`#173`)

- [x] **Hardening and tracker tuning (`PR #142`–`#146`):** V4L2 `O_NONBLOCK` and Stage 10 backpressure aligned with the 300 ms `PacketQueue` (`#142`); RT/network/CV/RK3588 hardening from a 6-domain engineering audit (`#143`); `eventfd` instead of the `SIGUSR1` poll wakeup, P3 hardening, `modules/` moved under `light_ai/` (`#144`); immediate non-blocking CPU fallback on a GPU fence failure (`#145`); Optuna Kalman and person-box filter parameters to cut lag (`#146`).
- [x] **Code audit refactors (`PR #147`–`#149`):** RAII, diagnostics and include cleanup (`#147`); deduplication (`#148`); `NonCopyable<T>` / `NonMovable<T>` bases (`#149`).
- [x] **Code audit fixes (`PR #150`–`#156`):** 4 P0 (`#150`); 15 P1 (`#151`); `BUILD_ON_A76=1` build launcher (`#152`); `signalfd` waiter and `BufferedSocket` DNS hardening (`#153`); 12 P2 (`#154`); review MINORs with 4 P3, and 4 P2 (`#155`); polish items, IRQ affinity A/B (baseline kept) and 2-camera live validation (`#156`).
- [x] **MPEG-TS video PES length (`PR #157`):** `omit_video_pes_length=0`, so video PES packets that fit carry `PES_packet_length` (closes the muxer note of M3.9).
- [x] **Latency telemetry and pacing (`PR #158`, `#159`):** dequeue -> publish and dequeue -> encode-entry latency in the `[perf]` lines (`#158`); multi-view VFR pacing by the fastest active source, VFR rate control at `nominal_fps=30`, `net_gop=75` in `scripts/light_ai.ini.example` (`#159`).
- [x] **Code-reuse rule (`PR #160`):** reuse existing types, helpers and functions before introducing new ones ([`CONTRIBUTING.md`](../CONTRIBUTING.md#coding-rules)).
- [x] **NPU done wakeup (`PR #161`):** the `InferencePool` completion `eventfd` (`done_fd_`) wakes `wait_any()`; `[perf] enc` reports `flush_dirty()` encodes separately as `dlat_avg` / `dlat_max`.
- [x] **Reliability bug batch (`PR #162`):** a truncated MJPEG fragment counts as a decode error, the net-source skip streak no longer raises a false `EIO` after a good frame, `connect()` shares its time budget among the resolved addresses, and a `quit_fd_` poll error requests stop. Records and `Not run` lists of this cycle: [state.md](state.md).
- [x] **Documentation sync (`PR #163`):** module map and counts, the typed-`catch` list (including the `MediaSource` `std::visit` dispatchers), `AUDIT_REPORT.md` and roadmap catch-up.
- [x] **`ts_fanout` framing and `#161` polish (`PR #164`):** on an upstream close a cut 188-byte TS packet is completed with `0xFF` stuffing, with a 50k-step fuzzer (`test_ts_fanout.cpp`); `wait_extra_fd()`, `wait_pool_slot`, `EncodeLatKind`.
- [x] **Build hygiene (`PR #165`):** `MPP` / `RGA` include and library dirs from `pkg-config`; the hardcoded `-O3` removed; `tidy_cache.py` invalidates on `dir_stamps`; `modules/` in the tidy header filters; `override CXXFLAGS` in the `ts_fanout` Makefile; public-safe allow rules in `.claude/settings.json`.
- [x] **Core runtime validation (`PR #166`):** a fatal step drains and prints the summaries; `--config ""` is an error; `tensor_elem_bytes()` lists the whole-byte types explicitly; RKNN and Re-ID output types are validated; the `cal_dumper_` work is outside `rga_ms`; `Tracker::recent_points()` takes a `std::array`; `BoxSmoother` constants are `constexpr`.
- [x] **Stream counters and layout (`PR #167`):** `H264Encoder` splits `total_frames_sent_` and `session_frames_sent_`; `initial_enc_band()` follows the geometry of a single live source and keeps 4:3 otherwise, including a portrait source with automatic rotation.
- [x] **Board verification at 30 fps (`PR #168`):** the 2-camera gap below 30 fps attributed to `EncodePacer` by an offline replay; 5-min soak, wire bitrate, live backpressure, demuxer hold and the live `PES_packet_length = 0` fallback. The recommended `fix/2cam-30fps-gap` follow-up is not part of `PR #163`–`#173`.
- [x] **Core tails (`PR #169`):** resolution-aware `tracker_v_clamp_pxs` (`500 px/s` at `1280x960`), callout order by `(display id, id, gen)`, `noexcept` `band_geom` with a 4:3 fallback below `68 px`, `PtsClock::kDefaultStep90k = 3000`.
- [x] **Two-pass Re-ID crop (`PR #170`):** RGB888 two-pass RGA crop for detector inputs up to `64×` the Re-ID input (`include/media/dma_heap.hpp`, `AuxImage::dma32`, 64-bit arithmetic in `rga_limits.hpp`).
- [x] **Host unit-test gaps (`PR #171`):** SDK-free tests for `kSpawnDedupeGate`, a spawn past a `TRACK_DEAD` ghost, 24 callout permutations, the `EncodePacer` sample window, step clamp and `40 ms` heavy head-age floor (`kHeavyVfrStepUs`), and `throw_on()`.
- [x] **Real timestamps for `person_jitter` (`PR #172`):** opt-in `--box-log-ts` sidecar (`<box-log>.ts`); `--ts` / `--size` in `tools/person_jitter.cpp`.
- [x] **Research notes and live tails (`PR #173`):** research notes, live board probes (`light-usb-replug`, live `--box-log-ts`, DVFS) and the night v3 / v4 / mmse recount; `valgrind` was not run. Records: [state.md](state.md).

## RTSP H.264 Ingest, Stream Colour and Pacing Cycle (`PR #174`–`#184`)

Records, A/B tables and `Not run` lists: [state.md](state.md). The `--rtsp-transport` and `--rtsp-jitter-ms` defaults named below are those of the entry's own PR; `#184` sets the current ones.

- [x] **Documentation sync (`0189d1b`, `PR #174`):** roadmap and audit status brought up to `PR #173`; the `--net-gop` auto and `--box-log-ts` defaults in the README; function-size limits in the code-reuse rule.
- [x] **End-to-end stream and viewer audit (`PR #175`, docs only):** pauses over `60 ms` on four links, an A/B on a legacy viewer, dark-area analysis, a live probe of the phone's RTSP stream, a partial latency budget and the Go/No-Go for the RTSP + MPP H.264 stage.
- [x] **Stream colour (`PR #176`):** MJPEG frames are converted to the NPU tensor as full-range BT.601; the H.264 stream is written and tagged as limited-range BT.709. Layer A re-based (`dcdd7d98869860f8` -> `6bbc3d74bccfadb2`) by a review decision that waived the `lag_p90` and single `cls 72` criteria. Live FPS is not shown to be preserved (total FPS mean `48.45` -> `47.11`, `4` + `4` runs).
- [x] **Hardware H.264 decoder (`PR #177`):** `MppH264Decoder` and the pre-decoded `dma-buf` source contract, groundwork with no user in that PR; the MJPEG path stayed byte-identical in Layer A (`--pool 1` and `3`).
- [x] **RTSP H.264 network source (`PR #178`):** `--net-src rtsp://`, with `libavformat` as the RTSP / RTP demuxer only, decoding on an A55 worker, and `core/rtp_clock.hpp` mapping RTP time to the steady clock. Known limit: FFmpeg's H.264 parser holds a unit until the next one begins (about one frame interval).
- [x] **Multi-view flush tick and telemetry (`PR #179`):** a deferred multi-view canvas is flushed on the pacer grid while a viewer is live; `[perf] enc` reports `aoi` and `skew`.
- [x] **`--rtsp-transport auto|tcp|udp` (`PR #180`):** forces one RTP transport with no fallback (default then: `auto`); live `udp` / `tcp` ABAB.
- [x] **VFR cadence under Wi-Fi jitter (`PR #181`):** `EncodePacer` takes the lower quartile of the last `21` accepted intervals instead of the median of `7`; `[perf] enc step=`. Live ABAB at `--net-fps 0`: `admit` `24.8 / 24.7` -> `29.4 / 29.6 fps`; encodes under `30 ms` apart became more frequent.
- [x] **RTSP jitter buffer (`PR #182`):** `--rtsp-jitter-ms` (default then: `0`), a `24`-slot pre-decode playout ring of compressed access units with a second A55 thread for the decoder.
- [x] **Jitter pacer and `RtpClock` tuning (`PR #183`):** `RtpClock` rises by `1/128` of the difference, `100 us` per unit at most; conditional pacer wakeup outside the lock; `512 KiB` pacer stack and `64 KiB` buffer reserves; jitter fields in the session summary. Bypassing FFmpeg's H.264 parser was rejected. The `100 us` cap was not run live.
- [x] **Wi-Fi defaults for `rtsp://` (`PR #184`):** `--rtsp-transport` defaults to `tcp`; with an `rtsp://` source and no explicit `--rtsp-jitter-ms` / `rtsp_jitter_ms` the buffer is `150 ms`, with a `config:` warning. At that point: `76` unit suites / `11,333` checks, `12` TSan suites / `6,321` checks, `rules_lint.sh` `263` files; no live run.
