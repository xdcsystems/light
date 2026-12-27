#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>

#include "app/analytics_stage.hpp"
#include "app/bio_runtime_stage.hpp"
#include "app/maintenance_scheduler.hpp"
#include "app/sleep_activity_detector.hpp"
#include "app/preprocessor.hpp"
#include "app/source_supervisor.hpp"
#include "app/stream_output.hpp"
#include "config/config.hpp"
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/perf_reporter.hpp"
#include "core/status.hpp"
#include "core/stop_flag.hpp"
#include "core/thermal_policy.hpp"
#include "core/timings.hpp"
#include "core/vision_telemetry_tracker.hpp"
#include "npu/inference_pool.hpp"
#include "npu/rknn_engine.hpp"
#include "npu/yolo_postprocess.hpp"
#include "render/overlay_sink.hpp"
#include "sys/sd_watchdog.hpp"
#include "sys/thermal_sysfs.hpp"
#include "vision/vision_foa_loop.hpp"
#include "vision/vision_latent_sdr.hpp"

class Pipeline : private NonMovable<Pipeline>
{
    using NpuPool = InferencePool<RknnEngine, YoloDecode>;

    // Outcome of one frame-loop step (step()).
    enum class Step : uint8_t
    {
        Dispatched,  // a frame went to the pool: counts against --frames
        Skipped,     // nothing to count: empty packet, decode error, warm-up, a handled detach
        Stop,        // stop requested: leave through the drain/summary path
        Fatal        // unrecoverable source error: the reason travels in the Status out-param; run() returns it (exit code 1)
    };

    // Hands the buffer of a pre-decoded source back (SourceChannel::release_frame) when the scope that reads its fd
    // ends, on every path; a no-op for a packet source.
    class FrameRelease : private NonMovable<FrameRelease>
    {
    public:
        FrameRelease( SourceChannel& ch, const EncodedFrame& f ) noexcept : ch_( ch ), f_( f ) {}
        ~FrameRelease() { ch_.release_frame( f_ ); }

    private:
        SourceChannel& ch_;
        const EncodedFrame& f_;
    };

public:
    // stop: set by SignalWaiter on SIGINT/SIGTERM; log: the process diagnostics.
    // Both are owned by main() and outlive the Pipeline.
    Pipeline( const Config& cfg, const StopFlag& stop, const Log& log );
    ~Pipeline() = default;  // pool_ joins its workers before its engines die

    // Exits the frame loop through the normal drain/summary path once
    // the stop flag is set (graceful shutdown, P1-6). Status: Failed on a
    // frame-path fatal (exit code 1); a clean end is Ok even with zero
    // published frames.
    Status run();

private:
    // One frame: next_frame -> decode -> orient -> dispatch -> publish (pool 1).
    // st: the fatal reason, filled only on Step::Fatal (cleared at entry).
    Step step( int& ok, Status& st ) noexcept;
    // step()'s exit for a failed frame (f.st): Fatal with st filled, else Skipped after step_done_perf( t0 ).
    Step fail_or_skip( const EncodedFrame& f, PerfClock::time_point t0, Status& st, bool count_drop ) noexcept;
    void poll_maintenance_if_due( PerfClock::time_point now ) noexcept;
    void poll_thermal_step( uint64_t mono_ns ) noexcept;
    void poll_bio_maintenance_step( uint64_t mono_ns, light_ai::app::MaintenanceInputs& min_in ) noexcept;
    bool should_pace_thermal( PerfClock::time_point now, int& ok ) noexcept;
    void init_vision_stages( int model_w, int model_h ) noexcept;
    void step_foa_from_frame( const FrameView& view, int64_t pub_now_us, float frame_luma ) noexcept;
    void encode_and_push_vision_spikes( const FrameView& view, uint64_t capture_mono_ns ) noexcept;
    void note_bio_vision_activity( const FrameView& view, int64_t pub_now_us, float frame_luma, bool luma_valid ) noexcept;
    void feed_bio_arbiter_and_memory( const light_ai::app::SceneSummary& scene, uint64_t cap_ns ) noexcept;
    // The per-step upkeep of idle_perf() and step_done_perf(): watchdog ping, RT fault sample; returns now.
    PerfClock::time_point common_perf() noexcept;
    void step_done_perf( PerfClock::time_point t0 ) noexcept;
    void idle_perf() noexcept;
    void sync_and_orient( int src, int fd_src, int& ok ) noexcept;
    void drain_done_slots( int& ok ) noexcept;
    int publish_oldest() noexcept;  // collect -> analytics -> output; 1 if valid
    int acquire_slot( int& ok, LbGeom eff_lb = {} ) noexcept;
    int acquire_probe_slot( bool wait ) noexcept;
    void reset_source( int src ) noexcept;
    int64_t now_us() const noexcept;

private:
    Config cfg_;
    SourceSupervisor sources_;
    // NPU stage: declared before output_ so OverlaySink's GPU drawer (which
    // imports pool_'s tensors) is destroyed before the pool's engines die.
    NpuPool pool_;
    Preprocessor pre_;
    AnalyticsStage analytics_;
    StreamOutput output_;
    Timings t_;        // avg/60 + whole-run TOTAL; logs through log_
    InferResult res_;  // preallocated per-frame result buffer
    const StopFlag& stop_;
    const Log& log_;
    std::chrono::steady_clock::time_point t0_ {};  // run() start: pts base
    int64_t t0_cap_us_ = 0;
    PerfReporter perf_;
    SdWatchdog watchdog_;
    light_ai::app::BioRuntimeStage bio_;
    core::VisionTelemetryTracker vision_telem_ {};
    light_ai::sys::ThermalSysfs thermal_gov_ {};
    core::ThermalAction last_thermal_action_ {};
    light_ai::app::MaintenanceScheduler maint_sched_ {};
    light_ai::app::VisualActivityDetector visual_activity_ {};
    PerfClock::time_point last_frame_dispatch_ {};
    bool thermal_polled_ = false;
    bool has_dispatched_frame_ = false;
    light_ai::app::SceneAggregator bio_scene_ {};
    bool last_bio_sbf_armed_ = false;
    light_ai::vision::FoaController foa_ {};
    light_ai::vision::VisionSdrEncoder vision_sdr_ {};
    bool foa_enabled_ = false;
    bool vision_sdr_enabled_ = false;
    uint32_t foa_clamp_events_ = 0u;
    uint64_t last_foa_us_ = 0uLL;
    uint32_t vision_sdr_frame_seq_ = 0u;
};
