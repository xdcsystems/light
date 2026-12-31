// SPDX-License-Identifier: MIT
// include/app/bio_runtime_stage.hpp
// BioEngine A76 RT runtime stage: runs BioEngine on a dedicated SCHED_FIFO | SCHED_RESET_ON_FORK
// A76 thread with 128 KiB stack prefault, consumes lock-free sensory spikes & thermal policy,
// hosts CoreIpcShm (light_ai <-> light-ai-voice), publishes ABI v3 TelemetrySnapshotShm via
// POSIX SHM seqlock, supports .bion v15 & v16 recovery/export without downgrade, and executes
// deterministic shutdown (stop RT bio loop -> drain pm_slot_state_ -> final .bion A/B checkpoint -> unmap SHM).
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <type_traits>
#include <deque>
#include <vector>

#include "app/bion_checkpoint_worker.hpp"
#include "app/modular_cortex_runtime.hpp"
#include "app/memory_index_bridge.hpp"
#include "app/sleep_activity_detector.hpp"
#include "biocore/basal_ganglia.hpp"
#include "biocore/bio_engine.hpp"
#include "biocore/bion_ab_writer.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/retina_temporal_diff.hpp"
#include "config/config.hpp"
#include "core/bg_autonomy_guard.hpp"
#include "core/bion_format_v16.hpp"
#include "core/ipc_contracts.hpp"
#include "core/log.hpp"
#include "core/nightly_sleep_fsm.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "core/stop_flag.hpp"
#include "core/teacher_attention_gate.hpp"
#include "core/thermal_policy.hpp"
#include "platform/joining_thread.hpp"
#include "platform/pi_mutex.hpp"
#include "platform/unique_fd.hpp"
#include "sys/bio_rate_monitor.hpp"
#include "sys/core_ipc_shm.hpp"
#include "sys/guard_shm_reader.hpp"

namespace light_ai::app
{
    inline constexpr uint32_t kMaxSensorySpikes = 208u;  // Strictly < BG motor slice [208, 256)
    inline constexpr std::size_t kRtJitterWindow = 256u;
    inline constexpr int64_t kMinValidEpochSec = ipc::kMinValidEpochSec;
    inline constexpr uint64_t kVoiceHeartbeatStaleNs = 3000000000uLL;  // 3 s OOM/stale voice cutoff
    inline constexpr uint32_t kMaxConsecutiveStepFailures = 3u;  // Risk #26 bounded step retry
    inline constexpr uint64_t kGuardInitPrimeBudgetMs = 50uLL;   // K-60 cold-start seqlock prime budget

    // Fail-closed cold-boot RTC/NTP validation helpers (year < 2026 defers nightly SWS/REM).
    bool is_wall_clock_synced( int64_t epoch_sec ) noexcept;
    bool allow_nightly_sleep_consolidation( int64_t epoch_sec ) noexcept;
    uint64_t validated_wall_clock_ns( int64_t tv_sec, int64_t tv_nsec ) noexcept;
    float compute_biocore_time_scale( const biocore::FastStepConfig& step_cfg,
                                      int wall_step_ms,
                                      bool stopped ) noexcept;
    bool is_in_nocturnal_window( int64_t epoch_sec, int start_hour_utc, int end_hour_utc ) noexcept;
    bool should_trigger_nightly_sleep( int64_t epoch_sec,
                                       uint64_t now_mono_ns,
                                       uint64_t last_activity_mono_ns,
                                       int64_t last_sleep_day_id,
                                       const BioConfig& cfg ) noexcept;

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

    // Lock-free seqlock payload for vision->brain sensory spike handoff (1264 B, 0 PII).
    // Indices are strictly in [0, kMaxSensorySpikes) so BG motor slice [208, 256) stays 0.0f.
    struct alignas( 8 ) SensorySpikePayload
    {
        uint32_t seq;
        uint32_t count;
        uint64_t capture_mono_ns;
        uint16_t neuron_indices[kMaxSensorySpikes];
        float input_currents_na[kMaxSensorySpikes];
    };
    static_assert( sizeof( SensorySpikePayload ) == 1264u );
    static_assert( offsetof( SensorySpikePayload, seq ) == 0u );
    static_assert( ( sizeof( SensorySpikePayload ) % sizeof( uint32_t ) ) == 0u );
    static_assert( std::is_trivially_copyable_v<SensorySpikePayload> );

    // Lock-free seqlock payload for thermal policy + zone temperatures handoff (32 B, 0 PII).
    struct alignas( 8 ) ThermalRuntimeInput
    {
        uint32_t seq;
        uint8_t thermal_level;
        uint8_t freeze_biocore_idle;
        uint8_t pause_curiosity;
        uint8_t pause_voice;
        float temp_soc_c;
        float temp_bigcore0_c;
        float temp_bigcore1_c;
        float temp_gpu_c;
        float temp_npu_c;
        float t_policy_c;
    };
    static_assert( sizeof( ThermalRuntimeInput ) == 32u );
    static_assert( offsetof( ThermalRuntimeInput, seq ) == 0u );
    static_assert( std::is_trivially_copyable_v<ThermalRuntimeInput> );

    // Lock-free seqlock payload for BG cognitive arbiter modulation handoff (64 B, 0 PII).
    struct alignas( 8 ) BgArbiterRuntimeInput
    {
        uint32_t seq;
        uint8_t speech_inhibit;
        uint8_t task_switch_requested;
        uint8_t pad[2];
        double acc_conflict;
        double pace_curiosity_drive;
        std::array<double, biocore::kBgChannelCount> eligibility;
    };
    static_assert( sizeof( BgArbiterRuntimeInput ) == 64u );
    static_assert( offsetof( BgArbiterRuntimeInput, seq ) == 0u );
    static_assert( std::is_trivially_copyable_v<BgArbiterRuntimeInput> );

    // Lock-free seqlock command for SBF interval timing arm/reset (24 B, 0 PII).
    struct alignas( 8 ) SbfCommandInput
    {
        uint32_t seq;
        uint8_t op;  // 0 = none, 1 = arm, 2 = reset
        uint8_t pad[3];
        double target_ms;
        double coincidence_threshold;
    };
    static_assert( sizeof( SbfCommandInput ) == 24u );
    static_assert( offsetof( SbfCommandInput, seq ) == 0u );
    static_assert( std::is_trivially_copyable_v<SbfCommandInput> );

    // Lock-free seqlock payload for one finished teacher episode (24 B, 0 PII).
    struct alignas( 8 ) TeacherEpisodeInput
    {
        uint32_t seq;
        float av_sync_score;
        float dr_ratio_db;
        float snr_db;
        uint8_t present;  // 0 = no episode yet (reset state)
        uint8_t explicit_lesson_marker;
        uint8_t pad[6];
    };
    static_assert( sizeof( TeacherEpisodeInput ) == 24u );
    static_assert( offsetof( TeacherEpisodeInput, seq ) == 0u );
    static_assert( std::is_trivially_copyable_v<TeacherEpisodeInput> );

    struct BioRuntimeStageTestPeer;

    class BioRuntimeStage : private NonMovable<BioRuntimeStage>
    {
    public:
        BioRuntimeStage( const BioConfig& cfg, const StopFlag& stop, const Log& log );
        ~BioRuntimeStage();

        // Startup: opens/maps POSIX SHM (telemetry + CoreIpcShm), runs BionAbWriter Recovery Ladder
        // (.bion v15 or v16), initializes CpuNeonFp64Backend + BioEngine, and publishes initial ABI v3 snapshot.
        // No-op returning Ok when cfg.enabled == false.
        Status init();

        // Spawns the A76 RT BioEngine thread (prefault 128 KiB + SCHED_FIFO | SCHED_RESET_ON_FORK).
        Status start();

        // Deterministic shutdown order: stop RT bio loop -> drain pm_slot_state_ ->
        // final .bion A/B checkpoint -> publish final snapshot -> unmap SHM.
        // Idempotent and safe to invoke before destructor runs.
        Status shutdown() noexcept;

        // Lock-free, zero-heap, single-producer vision->brain telemetry handoff.
        void note_vision_frame( uint64_t capture_mono_ns,
                                uint32_t dropped_frames,
                                uint32_t stale_frames,
                                float vision_to_brain_p99_ms,
                                uint32_t foa_clamp_events,
                                float vision_fps ) noexcept;

        // Lock-free, zero-heap, single-producer sensory spike handoff.
        // Enforces idx < kMaxSensorySpikes (BG [208, 256) == 0.0f) and finite currents.
        void note_sensory_spikes( uint64_t capture_mono_ns,
                                  const uint16_t* neuron_indices,
                                  const float* input_currents_na,
                                  std::size_t count ) noexcept;

        // PR-INT-07: Zero-alloc RetinaTemporalDiff Y8 feed and FOA corollary discharge wiring.
        // Calling notify_foa_corollary_discharge() immediately invalidates temporal history and
        // suppresses cross-modal binding for the 3-frame notch settle window until settled() == true.
        void notify_foa_corollary_discharge() noexcept;
        Status feed_retina_y8_frame( uint64_t capture_mono_ns,
                                     const uint8_t* y8,
                                     const biocore::RetinaGeometry& geo ) noexcept;
        bool retina_temporal_settled() const noexcept
        {
            return ( foa_cd_state_.load( std::memory_order_acquire ) & 1uLL ) != 0uLL;
        }
        bool crossmodal_binding_allowed() const noexcept
        {
            return initialized_ && ( ( foa_cd_state_.load( std::memory_order_acquire ) & 1uLL ) != 0uLL );
        }
        uint64_t foa_corollary_discharge_events() const noexcept
        {
            return foa_cd_events_.load( std::memory_order_acquire );
        }
        uint64_t retina_y8_frames_processed() const noexcept
        {
            return retina_y8_frames_.load( std::memory_order_acquire );
        }

        // Lock-free, zero-heap thermal governor handoff from Pipeline::poll_thermal_if_due().
        void note_thermal_action( const core::ThermalAction& action,
                                  const core::ThermalSample& sample ) noexcept;

        // Lock-free, zero-heap, single-producer, fail-closed BG cognitive arbiter input handoff (post-init).
        // Returns false without mutating state when disabled, uninitialized, or any input is non-finite / out of [0, 1].
        bool note_bg_arbiter_input( const std::array<double, biocore::kBgChannelCount>& eligibility,
                                    double acc_conflict,
                                    double pace_curiosity_drive,
                                    bool speech_inhibit,
                                    bool task_switch_requested ) noexcept;

        // Lock-free, zero-heap, single-producer SBF interval arm/reset commands (post-init, fail-closed).
        bool request_sbf_arm( double target_ms,
                              double coincidence_threshold = biocore::kSbfDefaultCoincidenceThreshold ) noexcept;
        bool request_sbf_reset() noexcept;
        void note_visual_presence( bool person_present, uint64_t mono_ns ) noexcept;
        // Lock-free, zero-heap, single-producer handoff of one finished teacher episode (post-init): one call per
        // episode, the RT tick routes the newest one. Non-finite signals are handed over on purpose: the gate then
        // fails closed, so a broken sensor ends a running lesson instead of leaving its decision in force.
        bool note_teacher_episode( const core::TeacherAttentionInput& episode ) noexcept;

        // Lock-free RSS handoff sampled off the RT thread (e.g. Pipeline::poll_thermal_if_due).
        void set_rss_kib( uint32_t kib ) noexcept { rss_kib_.store( kib, std::memory_order_release ); }
        void set_audit_log( core::AuditLog* log ) noexcept { engine_.set_audit_log( log ); }

        bool enabled() const noexcept { return cfg_.enabled; }
        bool initialized() const noexcept { return initialized_; }
        bool running() const noexcept { return running_.load( std::memory_order_acquire ); }
        bool faulted() const noexcept { return faulted_.load( std::memory_order_acquire ); }
        bool modular_cortex_ready() const noexcept
        {
            return !modular_rt_.empty() && modular_rt_[0].ready();
        }
        ModularCortexBudgetReport modular_cortex_budget() const noexcept
        {
            return modular_rt_.empty() ? ModularCortexBudgetReport {} : modular_rt_[0].budget();
        }
        uint64_t modular_cortex_steps_completed() const noexcept
        {
            return modular_steps_completed_.load( std::memory_order_acquire );
        }
        uint32_t modular_cortex_last_spikes() const noexcept
        {
            return modular_last_spikes_.load( std::memory_order_acquire );
        }
        bool wall_clock_synced() const noexcept { return wall_clock_synced_.load( std::memory_order_acquire ); }
        bool sleep_deferred_rtc() const noexcept { return sleep_deferred_rtc_.load( std::memory_order_acquire ); }

        // Risk #25b: fail-closed nightly SWS/REM entry points gated on RTC/NTP year >= 2026.
        Status run_nightly_sleep_consolidation_at( int64_t epoch_sec ) noexcept;
        Status run_nightly_sleep_consolidation() noexcept;
        // Non-RT control-thread pollers for nocturnal sleep and periodic .bion + eMMC backup checkpoints.
        bool poll_nightly_sleep_if_due( int64_t epoch_sec, uint64_t now_mono_ns ) noexcept;
        bool poll_periodic_checkpoint_if_due( uint64_t now_mono_ns ) noexcept;
        void request_periodic_checkpoint( bool run_emmc_backup ) noexcept;
        bool thermal_frozen() const noexcept { return thermal_freeze_idle_.load( std::memory_order_acquire ); }
        void request_emergency_checkpoint() noexcept
        {
            emergency_ckpt_req_seq_.fetch_add( 1uLL, std::memory_order_acq_rel );
        }
        void note_activity( uint64_t mono_ns ) noexcept;
        uint64_t last_activity_mono_ns() const noexcept
        {
            return last_activity_mono_ns_.load( std::memory_order_acquire );
        }
        // Test-only hook (call before init()) to inject disk latency or I/O errors into the async worker.
        using BionExportHookFn = Status ( * )( uint64_t gen_id,
                                               uint64_t timestamp_utc_ns,
                                               std::vector<uint8_t>& out_bytes,
                                               void* ctx ) noexcept;
        // Test-only hook (call before init()) to inject export failures on the RT thread.
        void set_checkpoint_export_hook_for_test( BionExportHookFn fn, void* ctx ) noexcept
        {
            test_ckpt_export_fn_ = fn;
            test_ckpt_export_ctx_ = ctx;
        }
        uint64_t checkpoint_exports_failed() const noexcept { return ckpt_worker_.export_failed_count(); }
        std::size_t checkpoint_stage_buffer_capacity( const std::size_t slot ) const noexcept
        {
            return ckpt_worker_.stage_buffer_capacity( slot );
        }
        const uint8_t* checkpoint_stage_buffer_data( const std::size_t slot ) const noexcept
        {
            return ckpt_worker_.stage_buffer_data( slot );
        }
        void set_checkpoint_write_hook_for_test( BionSlotWriteFn fn,
                                                 void* ctx,
                                                 uint64_t retry_min_interval_ns = 500000000uLL ) noexcept
        {
            test_ckpt_write_fn_ = fn;
            test_ckpt_write_ctx_ = ctx;
            test_ckpt_retry_interval_ns_ = retry_min_interval_ns;
        }
        uint64_t checkpoint_writes_failed() const noexcept { return ckpt_worker_.failed_count(); }
        // Test-only hooks (call only when !running()) for ion-drift telemetry and G10 perf verification.
        void debug_perturb_ion_for_test( std::size_t comp, uint32_t ion, double delta_mol ) noexcept;
        void run_weight_stats_for_test( uint64_t mono_ns ) noexcept;
        bool checkpoint_worker_busy() const noexcept { return ckpt_worker_.is_busy(); }
        void handle_checkpoint_write_done( const BionCheckpointRequestMeta& meta,
                                           const Status& write_status,
                                           biocore::BionSlotId written_slot ) noexcept;
        bool consume_emergency_checkpoint_ack() noexcept { return emergency_ckpt_ack_.exchange( false, std::memory_order_acq_rel ); }
        uint64_t slow_stdp_runs() const noexcept { return slow_stdp_runs_.load( std::memory_order_acquire ); }
        bool safe_hold_latched() const noexcept { return safe_hold_latched_.load( std::memory_order_seq_cst ); }
        uint32_t safe_hold_reason() const noexcept { return safe_hold_reason_.load( std::memory_order_acquire ); }
        bool rate_stop_active() const noexcept { return rate_stop_flag_.load( std::memory_order_acquire ); }
        uint32_t rate_stop_reason() const noexcept { return rate_stop_reason_.load( std::memory_order_acquire ); }
        uint64_t guard_session_id() const noexcept { return guard_session_id_.load( std::memory_order_acquire ); }
        bool guard_arming() const noexcept { return guard_arming_.load( std::memory_order_seq_cst ); }
        uint64_t periodic_checkpoints_completed() const noexcept
        {
            return periodic_ckpt_count_.load( std::memory_order_acquire );
        }
        int64_t last_sleep_day_id() const noexcept
        {
            return last_sleep_day_id_.load( std::memory_order_acquire );
        }
        bool shutdown_completed() const noexcept { return shutdown_done_; }
        uint64_t ticks_completed() const noexcept { return ticks_completed_.load( std::memory_order_acquire ); }
        uint64_t snapshots_published() const noexcept { return snapshots_published_.load( std::memory_order_acquire ); }
        uint64_t bg_arbiter_steps() const noexcept { return bg_arbiter_steps_.load( std::memory_order_acquire ); }
        const core::BgAutonomyGuard& bg_autonomy_guard() const noexcept { return bg_autonomy_guard_; }
        const light_ai::NightlySleepFsm& nightly_sleep_fsm() const noexcept { return nightly_sleep_fsm_; }
        // Both are owned by the RT tick: read them only when !running().
        const core::TeacherAttentionGate& teacher_attention_gate() const noexcept { return teacher_attention_gate_; }
        const core::TeacherAttentionDecision& last_teacher_decision() const noexcept { return last_teacher_decision_; }
        light_ai::NightlySleepPhase night_sleep_phase() const noexcept
        {
            return static_cast<light_ai::NightlySleepPhase>( night_sleep_phase_.load( std::memory_order_acquire ) );
        }
        core::BgActionDirective last_bg_directive() const noexcept
        {
            return static_cast<core::BgActionDirective>( last_bg_directive_.load( std::memory_order_acquire ) );
        }
        bool last_stn_brake() const noexcept { return last_stn_brake_.load( std::memory_order_acquire ); }
        bool last_speech_disinhibited() const noexcept
        {
            return last_speech_disinhibited_.load( std::memory_order_acquire );
        }
        bool last_sbf_interval_ready() const noexcept
        {
            return last_sbf_interval_ready_.load( std::memory_order_acquire );
        }
        float last_sbf_coincidence() const noexcept
        {
            return last_sbf_coincidence_.load( std::memory_order_acquire );
        }
        uint64_t bg_task_switch_count() const noexcept
        {
            return bg_task_switch_count_.load( std::memory_order_acquire );
        }
        uint64_t bg_pace_curiosity_count() const noexcept
        {
            return bg_pace_curiosity_count_.load( std::memory_order_acquire );
        }
        uint64_t curator_directives_pushed() const noexcept
        {
            return curator_directives_pushed_.load( std::memory_order_acquire );
        }
        bion::BionFormatTag active_bion_format() const noexcept { return active_bion_format_; }
        // Thread-safe atomic accessors backed by BionCheckpointWorker (ab_writer_ owned exclusively by worker).
        biocore::BionSlotId active_bion_slot() const noexcept { return ckpt_worker_.active_slot(); }
        uint64_t active_bion_generation() const noexcept { return ckpt_worker_.active_generation_id(); }
        const std::string& last_postmortem_path() const noexcept { return last_pm_path_; }

        // MemoryIndexBridge (0 libsqlite3 in light_ai): episode registration, trust/modality lookup,
        // and 2-phase post-sleep Tier 1 remap bound to .bion A/B checkpoint flip + CoreIpcShm publish.
        Status register_memory_episode( const MemoryBridgeEntry& entry,
                                        MemoryBridgeEntry& out_evicted,
                                        bool& out_did_evict ) noexcept;
        Status find_memory_episode_by_tier0_key( uint64_t tier0_key, MemoryBridgeEntry& out_entry ) const noexcept;
        Status find_trusted_memory_episode( uint64_t tier0_key, MemoryBridgeEntry& out_entry ) const noexcept;
        Status find_trusted_memory_episode_for_modality( uint64_t tier0_key,
                                                         uint8_t modality,
                                                         MemoryBridgeEntry& out_entry ) const noexcept;
        Status find_memory_episode_by_tier1_attr( uint32_t tier1_attr_id, MemoryBridgeEntry& out_entry ) const noexcept;
        Status stage_memory_tier1_remap( const Tier1RemapPair* pairs,
                                         std::size_t count,
                                         uint64_t target_bion_gen_id,
                                         double jaccard_score,
                                         bool sleep_gate_passed ) noexcept;
        void discard_memory_tier1_remap() noexcept;
        std::size_t memory_bridge_size() const noexcept;
        uint64_t memory_bridge_last_committed_gen() const noexcept;
        uint64_t memory_remap_commits() const noexcept { return remap_commits_.load( std::memory_order_acquire ); }
        uint64_t memory_remap_publishes() const noexcept
        {
            return remap_publishes_.load( std::memory_order_acquire );
        }

    private:
        friend struct BioRuntimeStageTestPeer;

        Status open_telemetry_shm() noexcept;
        void close_telemetry_shm() noexcept;
        void cleanup_init_resources() noexcept;
        Status start_checkpoint_worker();
        void reserve_checkpoint_buffers();
        bool export_retry_due( uint64_t now_mono_ns ) const noexcept;
        Status recover_bion_snapshot( const biocore::BionRecoveryResult& rec,
                                      bool& out_has_horizon,
                                      bion::BionHorizonContract& out_horizon );
        Status arm_fresh_backend_state();
        Status load_or_arm_backend_state( bool& out_has_horizon, bion::BionHorizonContract& out_horizon );
        Status init_backend_and_engine();
        Status init_modular_cortex_if_enabled() noexcept;
        void reset_runtime_state( uint64_t t_init ) noexcept;
        void reset_teacher_attention_state() noexcept;
        void reset_remap_guard_and_rate_state() noexcept;
        float step_bio_once( const biocore::FastStepConfig& step_cfg,
                             std::array<uint16_t, kMaxSensorySpikes>& idx_buf,
                             std::array<float, kMaxSensorySpikes>& cur_buf,
                             bool& out_step_ok,
                             uint32_t& out_spike_count,
                             bool& out_had_stimulus ) noexcept;
        void service_async_checkpoint_requests() noexcept;
        void submit_async_checkpoint( BionCheckpointKind kind,
                                      uint64_t target_req_seq,
                                      bool consume_backup ) noexcept;
        void sleep_until_monotonic_ns( uint64_t target_ns ) noexcept;
        void run_rt_loop() noexcept;
        void poll_guard_and_abort_sleep() noexcept;
        float execute_rt_tick_step( const biocore::FastStepConfig& step_cfg,
                                    uint64_t tick_start_ns,
                                    bool slow_stdp_due,
                                    std::array<uint16_t, kMaxSensorySpikes>& idx_buf,
                                    std::array<float, kMaxSensorySpikes>& cur_buf,
                                    bool& out_step_ok ) noexcept;
        std::size_t read_sanitized_spikes( uint16_t active_neurons,
                                           std::array<uint16_t, kMaxSensorySpikes>& out_idx,
                                           std::array<float, kMaxSensorySpikes>& out_cur ) noexcept;
        void record_rt_jitter_ms( float wake_jitter_ms ) noexcept;
        biocore::FastStepConfig make_tick_step_config( uint64_t mono_ns, bool& out_slow_stdp_due ) const noexcept;
        void init_memory_bridge();
        void commit_or_discard_memory_remap( bool ckpt_ok,
                                             bool wrote,
                                             uint64_t gen_id,
                                             uint64_t mono_ns,
                                             uint64_t snap_remap_prep_seq ) noexcept;
        void poll_memory_remap_ipc( uint64_t mono_ns, uint32_t voice_epoch ) noexcept;
        void clear_memory_bridge_buffers() noexcept;
        bool publish_committed_memory_remap_locked( uint64_t mono_ns ) noexcept;
        void enter_safe_hold( uint32_t reason ) noexcept;
        void poll_guard_control() noexcept;
        void prime_guard_control_on_init() noexcept;
        void discard_voice_social_rewards( uint64_t mono_ns, biocore::SocialRewardReject reason ) noexcept;
        void sync_voice_ipc_state( uint64_t mono_ns ) noexcept;
        void push_thermal_policy_if_needed( uint64_t mono_ns, uint8_t tlevel, uint32_t v_epoch ) noexcept;
        void init_weight_stats_buffers();
        void update_weight_stats_if_due( uint64_t mono_ns ) noexcept;
        void sample_guard_memory_once() noexcept;
        void flush_rate_stop_log() noexcept;
        void run_aux_loop() noexcept;
        void stop_aux_thread() noexcept;
        void handle_rate_observation( const biocore::FastStepConfig& step_cfg,
                                      uint32_t spike_count,
                                      bool had_stimulus ) noexcept;
        void fill_guard_and_training_snapshot( ipc::TelemetrySnapshotShm& snap,
                                               uint32_t& ext_flags ) const noexcept;
        void sync_core_ipc_tick( uint64_t mono_ns ) noexcept;
        void pause_bg_arbiter_state() noexcept;
        void commit_bg_arbiter_outcome( const Status& st, const biocore::BgArbiterStepResult& res ) noexcept;
        void step_bg_arbiter_tick() noexcept;
        void apply_bg_arbiter_directive( bool& out_wants_proactive,
                                         bool& out_is_curiosity ) noexcept;
        void maybe_push_curator_directive( uint64_t mono_ns,
                                           const ipc::CuratorDirectivePayload& dir ) noexcept;
        void step_curator_voice_tick( uint64_t mono_ns ) noexcept;
        bool poll_teacher_episode( biocore::CuratorInputs& cin ) noexcept;
        void route_teacher_episode( const biocore::CuratorInputs& cin, bool night_active ) noexcept;
        bool teacher_background_active() const noexcept;
        Status stage_memory_tier1_remap_locked( const Tier1RemapPair* pairs,
                                                std::size_t count,
                                                uint64_t target_bion_gen_id,
                                                double jaccard_score,
                                                bool sleep_gate_passed ) noexcept;
        void stage_live_sleep_tier1_remap() noexcept;
        void fill_thermal_snapshot( ipc::TelemetrySnapshotShm& snap ) noexcept;
        void fill_ipc_and_vision_snapshot( ipc::TelemetrySnapshotShm& snap,
                                           uint64_t mono_ns,
                                           uint64_t brain_inject_ns,
                                           uint32_t da_stdp_gate,
                                           uint32_t& ext_flags ) const noexcept;
        void publish_snapshot( uint64_t mono_ns,
                               uint64_t brain_inject_ns,
                               float step_wall_ms,
                               uint32_t da_stdp_gate,
                               const biocore::FastStepConfig& step_cfg ) noexcept;
        bool refresh_wall_clock_gate() noexcept;
        Status write_final_checkpoint() noexcept;
        bool stop_requested() const noexcept;

        BioConfig cfg_;
        const StopFlag& stop_;
        const Log& log_;
        biocore::CpuNeonFp64Backend backend_ {};
        biocore::BioEngine engine_ {};
        std::deque<ModularCortexRuntime> modular_rt_ {};
        biocore::BionAbWriter ab_writer_;
        BionExportHookFn test_ckpt_export_fn_ = nullptr;
        void* test_ckpt_export_ctx_ = nullptr;
        uint64_t last_export_fail_mono_ns_ = 0uLL;
        BionSlotWriteFn test_ckpt_write_fn_ = nullptr;
        void* test_ckpt_write_ctx_ = nullptr;
        uint64_t test_ckpt_retry_interval_ns_ = 500000000uLL;
        bion::BionFormatTag active_bion_format_ = bion::BionFormatTag::Unknown;
        std::vector<uint8_t> bion_export_buf_ {};
        std::size_t v16_reserve_bytes_ = 0u;
        std::array<std::vector<uint8_t>, 3> tier1_raw_sections_ {};
        std::array<uint32_t, 3> tier1_section_flags_ {};
        ipc::SeqlockBox<VisionTelemetryInput> vision_box_ {};
        ipc::SeqlockBox<SensorySpikePayload> spike_box_ {};
        biocore::RetinaTemporalDiff retina_tdiff_ {};
        std::array<float, kMaxSensorySpikes> retina_cur_scratch_ {};
        std::array<uint16_t, kMaxSensorySpikes> retina_idx_scratch_ {};
        std::array<float, kMaxSensorySpikes> retina_val_scratch_ {};
        std::atomic<uint64_t> foa_cd_state_ { 0uLL };  // bit 0 = settled, bits [63:1] = cd_epoch
        std::atomic<uint64_t> foa_cd_events_ { 0uLL };
        uint64_t retina_last_cd_epoch_ = 0uLL;
        std::atomic<uint64_t> retina_y8_frames_ { 0uLL };
        ipc::SeqlockBox<ThermalRuntimeInput> thermal_box_ {};
        ipc::SeqlockBox<BgArbiterRuntimeInput> bg_arbiter_box_ {};
        ipc::SeqlockBox<SbfCommandInput> sbf_cmd_box_ {};
        ipc::SeqlockBox<TeacherEpisodeInput> teacher_episode_box_ {};
        sys::CoreIpcShmHost core_ipc_ {};
        void* shm_map_ = nullptr;
        std::size_t shm_bytes_ = 0u;
        platform::UniqueFd shm_fd_ {};
        BionCheckpointWorker ckpt_worker_ {};
        JoiningThread rt_thread_ {};
        std::atomic<bool> local_stop_ { false };
        std::atomic<bool> running_ { false };
        std::atomic<bool> faulted_ { false };
        std::atomic<uint64_t> modular_steps_completed_ { 0uLL };
        std::atomic<uint32_t> modular_last_spikes_ { 0u };
        std::atomic<bool> wall_clock_synced_ { false };
        std::atomic<bool> sleep_deferred_rtc_ { true };
        std::atomic<uint8_t> thermal_level_ { 0u };
        std::atomic<bool> thermal_freeze_idle_ { false };
        std::atomic<uint64_t> emergency_ckpt_req_seq_ { 0uLL };
        std::atomic<bool> emergency_retry_needed_ { false };
        uint64_t last_submitted_emergency_seq_ = 0uLL;
        std::atomic<bool> emergency_ckpt_ack_ { false };
        std::atomic<uint64_t> ticks_completed_ { 0uLL };
        std::atomic<uint64_t> snapshots_published_ { 0uLL };
        std::array<float, kRtJitterWindow> jitter_ring_ {};
        std::array<float, kRtJitterWindow> jitter_scratch_ {};
        std::size_t jitter_head_ = 0u;
        std::size_t jitter_count_ = 0u;
        float cached_p99_jitter_ms_ = 0.0f;
        std::atomic<uint32_t> rss_kib_ { 0u };
        ThermalRuntimeInput last_thermal_input_ {};
        BgArbiterRuntimeInput last_arbiter_input_ {};
        biocore::BgArbiterConfig bg_arbiter_cfg_ {};
        core::BgAutonomyGuard bg_autonomy_guard_ {};
        light_ai::NightlySleepFsm nightly_sleep_fsm_ {};
        std::atomic<uint8_t> night_sleep_phase_ {
            static_cast<uint8_t>( light_ai::NightlySleepPhase::kIdle ) };
        std::atomic<bool> night_budget_reset_pending_ { false };
        core::TeacherAttentionGate teacher_attention_gate_ {};
        core::TeacherAttentionDecision last_teacher_decision_ {};
        bool has_teacher_decision_ = false;
        uint32_t last_teacher_episode_seq_ = 0u;
        biocore::SbfTimingState sbf_timing_ {};
        biocore::BgArbiterStepResult last_arbiter_result_ {};
        bool last_arbiter_ok_ = false;
        bool last_arbiter_failed_ = false;
        bool last_arbiter_paused_ = false;
        std::atomic<uint64_t> bg_arbiter_steps_ { 0uLL };
        std::atomic<uint8_t> last_bg_directive_ { static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ) };
        std::atomic<bool> last_stn_brake_ { false };
        std::atomic<bool> last_speech_disinhibited_ { false };
        std::atomic<bool> last_sbf_interval_ready_ { false };
        std::atomic<float> last_sbf_coincidence_ { 0.0f };
        uint32_t last_sbf_cmd_seq_ = 0u;
        uint64_t last_consumed_spike_capture_ns_ = 0uLL;
        std::atomic<uint32_t> last_seen_voice_epoch_ { 0u };
        uint32_t sr_popped_ = 0u;
        uint32_t sr_accepted_ = 0u;
        uint32_t sr_clamped_ = 0u;
        uint32_t sr_rejected_ = 0u;
        uint8_t last_pushed_thermal_level_ = 255u;
        uint64_t last_vision_capture_ns_ = 0uLL;
        uint32_t local_stale_frames_ = 0u;
        uint64_t last_inject_ns_ = 0uLL;
        float last_step_wall_ms_ = 0.0f;
        uint32_t last_da_stdp_gate_ = 0u;
        uint64_t last_slow_stdp_ns_ = 0uLL;
        uint32_t last_voice_dialog_fsm_ = 0u;
        bool voice_alive_cached_ = false;
        VoiceActivityDetector voice_activity_ {};
        std::atomic<uint64_t> last_activity_mono_ns_ { 0uLL };
        std::atomic<uint64_t> slow_stdp_runs_ { 0uLL };
        std::atomic<uint64_t> periodic_ckpt_req_seq_ { 0uLL };
        std::atomic<bool> periodic_ckpt_backup_req_ { false };
        std::atomic<bool> periodic_retry_needed_ { false };
        uint64_t last_submitted_periodic_seq_ = 0uLL;
        std::atomic<uint64_t> next_gen_id_ { 0uLL };
        std::atomic<uint64_t> periodic_ckpt_count_ { 0uLL };
        uint64_t last_periodic_ckpt_ns_ = 0uLL;
        std::atomic<int64_t> last_sleep_day_id_ { -1LL };
        uint32_t consecutive_step_failures_ = 0u;
        std::string last_pm_path_ {};
        mutable std::mutex memory_bridge_mx_ {};
        std::vector<MemoryIndexBridge> memory_bridge_ {};
        std::vector<ipc::MemoryRemapEntry> staged_remap_ipc_buf_ {};
        std::vector<ipc::MemoryRemapEntry> committed_remap_ipc_buf_ {};
        std::vector<Tier1RemapPair> sleep_remap_scratch_ {};
        uint32_t staged_remap_count_ = 0u;
        uint32_t committed_remap_count_ = 0u;
        uint64_t committed_remap_gen_id_ = 0uLL;
        std::atomic<uint32_t> last_remap_voice_epoch_ { 0u };
        bool memory_bridge_ready_ = false;
        bool memory_remap_staged_ = false;
        uint64_t remap_prep_seq_ = 0uLL;
        uint64_t staged_remap_prep_seq_ = 0uLL;
        std::atomic<uint64_t> remap_prep_seq_atomic_ { 0uLL };
        std::atomic<bool> remap_publish_pending_ { false };
        std::atomic<bool> remap_has_committed_ { false };
        std::atomic<uint64_t> remap_commits_ { 0uLL };
        std::atomic<uint64_t> remap_publishes_ { 0uLL };
        ::sys::GuardShmReader guard_shm_ {};
        std::atomic<bool> safe_hold_latched_ { false };
        std::atomic<uint32_t> safe_hold_reason_ { 0u };
        std::atomic<uint64_t> guard_session_id_ { 0uLL };
        std::atomic<bool> guard_arming_ { false };
        ::sys::BioRateMonitor rate_monitor_ {};
        std::atomic<bool> person_present_ { false };
        std::atomic<uint64_t> last_person_seen_ns_ { 0uLL };
        std::atomic<uint64_t> person_return_absence_ns_ { 0uLL };
        std::atomic<uint64_t> bg_task_switch_count_ { 0uLL };
        std::atomic<uint64_t> bg_pace_curiosity_count_ { 0uLL };
        std::atomic<uint64_t> curator_directives_pushed_ { 0uLL };
        ipc::CuratorDirectivePayload last_curator_directive_ {};
        ipc::CuratorDirectivePayload last_pushed_curator_dir_ {};
        uint64_t last_curator_eval_ns_ = 0uLL;
        uint64_t last_curator_push_ns_ = 0uLL;
        uint64_t last_voice_active_ns_ = 0uLL;
        uint32_t last_curator_voice_epoch_ = 0u;
        bool has_pushed_curator_dir_ = false;
        ::sys::BioRateOutcome last_rate_outcome_ {};
        std::atomic<bool> rate_stop_flag_ { false };
        std::atomic<uint32_t> rate_stop_reason_ { 0u };
        std::vector<double> w_snap_buf_ {};
        std::vector<uint8_t> w_snap_active_ {};
        std::vector<double> w_cur_buf_ {};
        std::vector<float> w_baseline_ {};
        std::vector<float> w_base_active_ {};
        std::vector<float> w_scratch_ {};
        uint64_t last_weight_stats_ns_ = 0uLL;
        ::sys::BioWeightStats cached_weight_stats_ {};
        double last_ion_drift_max_ = 0.0;
        std::atomic<uint32_t> cma_free_kib_ { 0u };
        std::atomic<uint32_t> mem_available_kib_ { 0u };
        std::atomic<uint32_t> cgroup_mem_kib_ { 0u };
        std::atomic<uint64_t> rate_stop_closures_ { 0uLL };
        std::atomic<uint32_t> rate_stop_log_reason_ { 0u };
        uint64_t last_logged_rate_stop_closures_ = 0uLL;
        platform::PiMutex aux_mx_ {};
        platform::PiCondVar aux_cv_ {};
        bool aux_stop_ = false;
        JoiningThread aux_thread_ {};
        bool initialized_ = false;
        bool shutdown_done_ = false;
    };

    static_assert( kMemoryBridgeCapacity == ipc::kMemoryRemapMaxEntries,
                   "MemoryIndexBridge capacity must match CoreIpcShm remap mailbox capacity" );
    static_assert( sizeof( BioRuntimeStage ) <= 128u * 1024u,
                   "BioRuntimeStage must stay compact to preserve Pipeline stack budget" );
}  // namespace light_ai::app
