// SPDX-License-Identifier: MIT
// include/app/bio_runtime_stage.hpp
// BioEngine A76 RT runtime stage: runs BioEngine on a dedicated SCHED_FIFO | SCHED_RESET_ON_FORK
// A76 thread with 128 KiB stack prefault, publishes ABI v3 TelemetrySnapshotShm via POSIX SHM
// seqlock, tracks lock-free vision->brain telemetry, and executes deterministic shutdown
// (stop RT bio loop -> drain pm_slot_state_ -> final .bion A/B checkpoint -> unmap SHM).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "biocore/bio_engine.hpp"
#include "biocore/bion_ab_writer.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "config/config.hpp"
#include "core/ipc_contracts.hpp"
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "core/stop_flag.hpp"
#include "platform/joining_thread.hpp"

namespace light_ai::app
{
    // Lock-free seqlock payload for vision->brain telemetry handoff (32 B, 0 PII).
    struct alignas( 8 ) VisionTelemetryInput
    {
        uint32_t seq;
        uint32_t dropped_frames;
        uint32_t stale_frames;
        float vision_to_brain_p99_ms;
        uint32_t foa_clamp_events;
        float vision_fps;
        uint64_t capture_mono_ns;
    };
    static_assert( sizeof( VisionTelemetryInput ) == 32u );
    static_assert( offsetof( VisionTelemetryInput, seq ) == 0u );
    static_assert( std::is_trivially_copyable_v<VisionTelemetryInput> );

    class BioRuntimeStage : private NonMovable<BioRuntimeStage>
    {
    public:
        BioRuntimeStage( const BioConfig& cfg, const StopFlag& stop, const Log& log );
        ~BioRuntimeStage();

        // Startup: opens/maps POSIX SHM, runs BionAbWriter Recovery Ladder (or arms fresh state),
        // initializes CpuNeonFp64Backend + BioEngine, and publishes an initial ABI v3 snapshot.
        // No-op returning Ok when cfg.enabled == false.
        Status init();

        // Spawns the A76 RT BioEngine thread (prefault 128 KiB + SCHED_FIFO | SCHED_RESET_ON_FORK).
        Status start();

        // Deterministic shutdown order: stop RT bio loop -> drain pm_slot_state_ ->
        // final .bion A/B checkpoint -> publish final snapshot -> unmap (and optional unlink) SHM.
        // Idempotent and safe to invoke before destructor runs.
        Status shutdown() noexcept;

        // Lock-free, zero-heap, single-producer vision->brain handoff from the pipeline main thread.
        void note_vision_frame( uint64_t capture_mono_ns,
                                uint32_t dropped_frames,
                                uint32_t stale_frames,
                                float vision_to_brain_p99_ms,
                                uint32_t foa_clamp_events,
                                float vision_fps ) noexcept;

        bool enabled() const noexcept { return cfg_.enabled; }
        bool initialized() const noexcept { return initialized_; }
        bool running() const noexcept { return running_.load( std::memory_order_acquire ); }
        bool faulted() const noexcept { return faulted_.load( std::memory_order_acquire ); }
        void request_emergency_checkpoint() noexcept { emergency_ckpt_req_.store( true, std::memory_order_release ); }
        bool consume_emergency_checkpoint_ack() noexcept { return emergency_ckpt_ack_.exchange( false, std::memory_order_acq_rel ); }
        bool shutdown_completed() const noexcept { return shutdown_done_; }
        uint64_t ticks_completed() const noexcept { return ticks_completed_.load( std::memory_order_acquire ); }
        uint64_t snapshots_published() const noexcept { return snapshots_published_.load( std::memory_order_acquire ); }
        // Control-thread / post-shutdown read-only accessors (never mutated by the RT loop).
        biocore::BionSlotId active_bion_slot() const noexcept { return ab_writer_.active_slot(); }
        uint64_t active_bion_generation() const noexcept { return ab_writer_.active_generation_id(); }
        const std::string& last_postmortem_path() const noexcept { return last_pm_path_; }

    private:
        Status open_telemetry_shm() noexcept;
        void close_telemetry_shm() noexcept;
        Status init_backend_and_engine();
        void run_rt_loop() noexcept;
        void publish_snapshot( uint64_t mono_ns, uint64_t brain_inject_ns, float step_wall_ms ) noexcept;
        Status write_final_checkpoint() noexcept;
        bool stop_requested() const noexcept;

        BioConfig cfg_;
        const StopFlag& stop_;
        const Log& log_;
        biocore::CpuNeonFp64Backend backend_ {};
        biocore::BioEngine engine_ {};
        biocore::BionAbWriter ab_writer_;
        std::vector<uint8_t> bion_export_buf_ {};
        ipc::SeqlockBox<VisionTelemetryInput> vision_box_ {};
        void* shm_map_ = nullptr;
        std::size_t shm_bytes_ = 0u;
        JoiningThread rt_thread_ {};
        std::atomic<bool> local_stop_ { false };
        std::atomic<bool> running_ { false };
        std::atomic<bool> faulted_ { false };
        std::atomic<bool> emergency_ckpt_req_ { false };
        std::atomic<bool> emergency_ckpt_ack_ { false };
        std::atomic<uint64_t> ticks_completed_ { 0uLL };
        std::atomic<uint64_t> snapshots_published_ { 0uLL };
        uint64_t last_vision_capture_ns_ = 0uLL;
        uint32_t local_stale_frames_ = 0u;
        uint64_t last_inject_ns_ = 0uLL;
        float last_step_wall_ms_ = 0.0f;
        std::string last_pm_path_ {};
        bool initialized_ = false;
        bool shutdown_done_ = false;
    };

    static_assert( sizeof( BioRuntimeStage ) <= 128u * 1024u,
                   "BioRuntimeStage must stay compact to preserve Pipeline stack budget" );
}  // namespace light_ai::app
