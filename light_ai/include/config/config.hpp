// Config: the complete, validated parameter set of one run, grouped by the
// component that consumes it. Each consumer takes its own section by const
// reference, so a signature states exactly what the component depends on:
//   sources        -> Pipeline (source slots)
//   InferConfig    -> NPU pool and YOLO postprocess
//   CalConfig      -> CalDumper
//   StreamConfig   -> OverlaySink (preview/encoder, box drawing)
// Filled by CliOptions (argv + INI file through one OptionRegistry) and
// frozen afterwards. Plain data: no SDK dependencies, no option-parsing code.
//
// Source dimensions (camera G_FMT or network JPEG SOF) and model input
// dimensions (model input_attr) are read from the source and the model
// themselves, so --w/--h and --mw/--mh are intentionally absent: such a
// flag could only desynchronize RGA from the real tensor geometry.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/log.hpp"

enum class SourceKind : uint8_t
{
    V4L2,
    NetMjpeg,
    NetRtsp
};

// RTP transport of an rtsp:// source (--rtsp-transport, default tcp). Auto: UDP first, TCP when that attempt fails.
enum class RtspTransport : uint8_t
{
    Auto,
    Tcp,
    Udp
};

struct SourceEndpoint
{
    SourceKind kind = SourceKind::V4L2;
    std::string uri;       // V4L2 node (/dev/videoN) or http://host:port/path
    int rot_deg = 0;       // hardware RGA rotation: 0, 90, 180, or 270 degrees
    bool rot_auto = true;  // true = auto-detect orientation unless --src-rot explicitly overrides
    RtspTransport rtsp_transport = RtspTransport::Tcp;  // NetRtsp only; CliOptions::parse copies Config::rtsp_transport
    int rtsp_jitter_ms = 0;  // 0..500 ms; 0 = zero-buffer low-latency. NetRtsp only, copied like rtsp_transport
};

struct InferConfig
{
    std::string model = "./misc/yolov5s_relu_int8_mmse_v5.rknn";         // --model
    // Detection thresholds, CLI-tunable via --conf / --iou.
    float conf_thr = 0.25f;
    float iou_thr = 0.45f;
    // NPU core selection (--core): 1/2/4 = core 0/1/2, 3 = cores 0+1, 7 = cores 0+1+2
    // (rknn_set_core_mask; 0 = AUTO is rejected fail-closed). Ignored when pool > 1 (the pool pins its own).
    int core = 1;
    // Context pool (--pool, the CLI accepts 0|1|2|3):
    // 0/1   = ring of one (single engine, synchronous semantics);
    // 2     = two engines on one model, pinned to NPU cores 0+1 (core 2 stays free for voice/audio);
    // 3     = three engines on one model, pinned one per NPU core (0+1+2),
    //         inference moved to worker threads and overlapped with the rest.
    int pool = 0;
};

struct CalConfig
{
    bool dump_one = false;  // --dump-cal: dump one model-input frame to build/cal.ppm (or <dir>/cal.ppm)
    // Calibration dataset: --cal N saves up to N model-input frames
    // (one every --cal-interval frames) for int8 quantization.
    int frames = 0;
    int interval = 15;
    std::string dir;  // --cal-dir: overrides the series directory (default: dataset/) and the --dump-cal one (build/)
};

enum class LabelLang : uint8_t
{
    En,
    Ru
};

struct StreamConfig
{
    bool enabled = false;  // --net: preview server (raw rgb24 NUT, or h264 with --net-h264)
    int port = 1234;       // --net-port
    // Pacing of the preview stream, FPS (--net-fps). 0 = follow the source:
    // the encoder stamps pts from the publish times (VFR), night ~25, day
    // up to 30 -- no ctx rebuild, no fixed 25 ceiling.
    int fps = 25;
    bool h264 = false;         // --net-h264: h264_rkmpp + MPEG-TS instead of raw NUT
    int bitrate_kbps = 12000;  // --net-bitrate
    int gop = 0;               // --net-gop: 0 = auto (1 s at nominal/configured fps)
    std::string host;          // --net-host: UDP push destination; empty = TCP pull on port
    bool cpu_draw = false;                // --cpu-draw: force the CPU box-drawing path (A/B vs the GPU drawer)
    LabelLang label_lang = LabelLang::En; // --label-lang: callout text language (en | ru)
    int label_scale = 1;                  // --label-scale: callout text size 1..4 (11 px steps on the output tile)
};

struct BioConfig
{
    bool enabled = false;                             // --bio: enable BioEngine A76 RT runtime stage
    std::string state_dir = "/var/lib/light_ai/bion"; // --bio-state-dir: .bion A/B slots and post-mortems
    std::string emmc_backup_dir;                      // --bio-backup-dir: optional eMMC backup recovery dir
    std::string seed_genome_path;                     // --bio-seed-genome: optional read-only Gen-0 seed .bion
    std::string shm_name = "/light_ai_telemetry_v1";  // --bio-shm-name: POSIX SHM telemetry segment name
    std::string core_ipc_shm_name = "/light_ai_core_ipc_v1";  // CoreIpcShm POSIX SHM name (empty = disabled)
    int cpu = 5;                                      // --bio-cpu: A76 core 4..7 (pipeline main uses 4)
    int rt_prio = 75;                                 // --bio-rt-prio: SCHED_FIFO 0..99 (0 = SCHED_OTHER)
    int step_ms = 20;                                 // --bio-step-ms: RT tick period 1..1000 ms (50 Hz default)
    int neurons = 16;                                 // --bio-neurons: initial fresh connectome size 1..384
    int comps_per_neuron = 3;                         // compartments per neuron (matches kDefaultCompsPerNeuron)
    int synapses = 64;                                // initial fresh synapse count
    bool unlink_shm_on_exit = false;                  // internal/test opt-in: unlink SHM on clean shutdown
    bool sleep_scheduler_enabled = false;             // opt-in nocturnal sleep scheduler (RTC >= 2026)
    int sleep_window_start_hour_utc = 2;              // nocturnal sleep window start hour [0..23] UTC
    int sleep_window_end_hour_utc = 5;                // nocturnal sleep window end hour [0..23] UTC
    uint32_t sleep_min_inactivity_sec = 1800u;        // min idle duration before nocturnal sleep
    uint32_t checkpoint_interval_sec = 0u;            // periodic .bion checkpoint interval (0 = disabled)
    bool guard_required = false;                      // --bio-guard-required: 1 = guard SHM & slot write lock (G1..G4)
    std::string guard_shm_name = "/light_ai_guard_v1";  // --bio-guard-shm-name: GuardControlShm POSIX name (G2)
    uint32_t expected_genome_crc32c = 0u;             // --bio-expected-genome-crc32c: pinned genome CRC32C (G12)
    std::string meminfo_path = "/proc/meminfo";       // internal/test override for /proc/meminfo
    std::string cgroup_mem_path {};                   // internal/test override for cgroup v2 memory.current
    bool modular_cortex_enabled = false;              // PR-INT-09: opt-in 300K Profile A1 ModularCortexRuntime
    bool modular_use_opencl = false;                  // PR-INT-09: use Mali OpenCL 3.0 when BIOCORE_ENABLE_OPENCL=1
    uint32_t modular_scale_divisor = 1u;              // PR-INT-09: 1 = full 300K Profile A1; >1 for scaled tests
    bool modular_enable_int16_delta = true;           // PR-INT-09: post-init int16_delta (<= 7% / 21M)
    uint8_t modular_trace_mode = 1u;                  // PR-INT-09: 0=none, 1=Q1.14, 2=fp32, 3=Q2.13 SR
    uint64_t modular_trace_sr_seed = 0x9E3779B97F4A7C15uLL;  // PR-INT-09: deterministic seed for Q2.13 SR
    uint64_t modular_trainable_synapses = 0uLL;       // PR-INT-09: 0 = auto 7% cap (<= 21M)
    std::string sidecar_dir {};                       // PR-INT-09: optional .bion v16r3 NVMe sidecar dir
    bool modular_require_cma = true;                  // PR-INT-09: enforce CmaFree >= 150 MiB in preflight
};

struct Config
{
    // The jitter buffer CliOptions::parse() enables for an rtsp:// source when no layer set --rtsp-jitter-ms.
    enum
    {
        kDefaultRtspJitterMs = 150
    };

    // Ordered list of all configured video sources (M5 multi-camera).
    // Never empty after CliOptions::parse(): the default is one V4L2
    // source on /dev/video20. The single owner of "which sources" --
    // there are no separate primary-device / primary-url fields.
    std::vector<SourceEndpoint> sources;
    InferConfig infer;
    CalConfig cal;
    StreamConfig stream;
    BioConfig bio;
    // --allow-unlocked-mem: allow RT start without mlockall(MCL_CURRENT) (tests / non-CAP_IPC_LOCK).
    bool allow_unlocked_mem = false;
    // --rtsp-transport, one value for every rtsp:// source (copied into each SourceEndpoint).
    RtspTransport rtsp_transport = RtspTransport::Tcp;
    // --rtsp-jitter-ms, copied the same way. Not set by either layer: kDefaultRtspJitterMs with an rtsp:// source, else 0.
    int rtsp_jitter_ms = 0;        // 0..500 ms; 0 = zero-buffer low-latency
    bool rtsp_jitter_set = false;  // the INI file or the command line gave a valid value, 0 included

    // Diagnostic log verbosity threshold (--log-level); default Info.
    Log::Level log_level = Log::Level::Info;
    // 0 (the default) = run until Ctrl-C: SignalWaiter sets the stop
    // flag, run() drains and reports normally. An explicit --frames N
    // (>= 1) bounds the run; values < 1 are rejected loudly in cli.cpp.
    int frames = 0;
    // Per-frame box CSV for the jitter A/B (raw vs smoothed), --box-log.
    std::string box_log;
    // --box-log-ts: also write <box-log>.ts (frame,ts_us,src_w,src_h); needs box_log.
    bool box_log_ts = false;
};
