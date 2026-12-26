// SPDX-License-Identifier: MIT
// tools/training_guard_telem.hpp
// PR-TRAIN-00 Part 4: GuardShmReader (G2/G3) wiring, TelemetrySnapshotShm 20 ms publisher (T7),
// BioRateMonitor / compute_bio_weight_stats reuse, and biocore_time_scale computation.
#pragma once

#include <time.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "core/ipc_contracts.hpp"
#include "core/non_copyable.hpp"
#include "core/perf_clock.hpp"
#include "core/status.hpp"
#include "platform/unique_fd.hpp"
#include "sys/bio_rate_monitor.hpp"
#include "sys/core_ipc_shm.hpp"
#include "sys/guard_shm_reader.hpp"
#include "sys/meminfo_preflight.hpp"
#include "training_harness_io.hpp"
#include "training_harness_lib.hpp"
#include "training_trial.hpp"

namespace training
{
    inline constexpr const char* kDefaultTelemetryShmName = "/light_ai_telemetry_v1";
    inline constexpr uint64_t kTelemetryPublishCadenceNs = 20000000uLL;  // <= 20 ms wall-clock (T7)
    inline constexpr uint64_t kWeightStatsRefreshCadenceNs = 1000000000uLL;  // 1 Hz weight stats (G10)
    inline constexpr uint32_t kDefaultArmingMaxWaitMs = 60000u;  // 60 s bounded wait (TZ B4)
    inline constexpr uint32_t kDefaultArmingPollMs = 10u;
    inline constexpr uint32_t kDefaultFinalizeGuardWaitMs = 50u;  // 5 x 10 ms guard ticks after Done/Aborted

    inline constexpr uint32_t kTrainStateNone = 0u;
    inline constexpr uint32_t kTrainStateRunning = 1u;
    inline constexpr uint32_t kTrainStateHold = 2u;
    inline constexpr uint32_t kTrainStateDone = 3u;
    inline constexpr uint32_t kTrainStateAborted = 4u;

    // RAII POSIX SHM publisher for TelemetrySnapshotShm (SeqlockBox, 4096 B, mode 0640).
    class TelemetryShmPublisher : private NonMovable<TelemetryShmPublisher>
    {
    public:
        TelemetryShmPublisher() noexcept = default;
        ~TelemetryShmPublisher() noexcept { close(); }

        Status open( const std::string& shm_name, const bool unlink_on_exit = false )
        {
            close();
            void* ptr = nullptr;
            bool created = false;
            const Status st = light_ai::sys::open_or_create_shm_rw(
                shm_name, sizeof( ipc::SeqlockBox<ipc::TelemetrySnapshotShm> ), 0640u, ptr, fd_, created );
            if ( !st.ok() )
            {
                return st;
            }
            box_ = static_cast<ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( ptr );
            mapped_bytes_ = sizeof( ipc::SeqlockBox<ipc::TelemetrySnapshotShm> );
            shm_name_ = shm_name;
            unlink_on_exit_ = unlink_on_exit;
            return {};
        }

        void close() noexcept
        {
            if ( box_ != nullptr )
            {
                void* ptr = box_;
                light_ai::sys::close_shm_mapping( ptr, mapped_bytes_, fd_, shm_name_, unlink_on_exit_ );
                box_ = nullptr;
            }
            shm_name_.clear();
            unlink_on_exit_ = false;
        }

        bool is_open() const noexcept { return box_ != nullptr; }

        void publish( const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            if ( box_ != nullptr )
            {
                ipc::seqlock_write( *box_, snap );
            }
        }

    private:
        std::string shm_name_ {};
        ipc::SeqlockBox<ipc::TelemetrySnapshotShm>* box_ = nullptr;
        std::size_t mapped_bytes_ = 0u;
        light_ai::platform::UniqueFd fd_ {};
        bool unlink_on_exit_ = false;
    };

    namespace guard_detail
    {
        inline uint64_t read_monotonic_ns() noexcept
        {
            struct timespec ts {};
            if ( ::clock_gettime( CLOCK_MONOTONIC, &ts ) != 0 )
            {
                return 0uLL;
            }
            return ( static_cast<uint64_t>( ts.tv_sec ) * 1000000000uLL ) + static_cast<uint64_t>( ts.tv_nsec );
        }

        inline void sleep_ms_interruptible( const uint32_t ms ) noexcept
        {
            if ( ms == 0u )
            {
                return;
            }
            struct timespec req {};
            req.tv_sec = static_cast<time_t>( ms / 1000u );
            req.tv_nsec = static_cast<long>( ( ms % 1000u ) * 1000000u );
            (void) ::nanosleep( &req, nullptr );
        }

        inline uint32_t clamp_u32_kib( const uint64_t bytes ) noexcept
        {
            const uint64_t kib = bytes / 1024uLL;
            constexpr uint64_t max_u32 = std::numeric_limits<uint32_t>::max();
            return static_cast<uint32_t>( std::min( kib, max_u32 ) );
        }

        inline uint32_t clamp_u32_count( const uint64_t value ) noexcept
        {
            constexpr uint64_t max_u32 = std::numeric_limits<uint32_t>::max();
            return static_cast<uint32_t>( std::min( value, max_u32 ) );
        }

        inline uint16_t clamp_u16_count( const uint32_t value ) noexcept
        {
            constexpr uint32_t max_u16 = std::numeric_limits<uint16_t>::max();
            return static_cast<uint16_t>( std::min( value, max_u16 ) );
        }

        inline float compute_time_scale( const double bio_sec, const double wall_sec, const uint32_t train_state ) noexcept
        {
            if ( ( train_state != kTrainStateRunning ) || !std::isfinite( bio_sec ) || !std::isfinite( wall_sec ) ||
                 ( bio_sec <= 0.0 ) || ( wall_sec <= 0.0 ) )
            {
                return 0.0f;
            }
            const double ratio = bio_sec / wall_sec;
            if ( !std::isfinite( ratio ) || ( ratio < 0.0 ) )
            {
                return 0.0f;
            }
            return static_cast<float>( ratio );
        }

        inline ::sys::BioRateMonitorConfig make_rate_monitor_config( const TrainingConfig& cfg ) noexcept
        {
            ::sys::BioRateMonitorConfig out {};
            const double win_ms = static_cast<double>( cfg.window_steps ) * static_cast<double>( cfg.fused_k ) * cfg.dt_ms;
            out.window_bio_ms = ( std::isfinite( win_ms ) && ( win_ms > 0.0 ) ) ? win_ms : ::sys::kBioRateWindowMs;
            out.high_hz_limit = ( std::isfinite( cfg.max_hz ) && ( cfg.max_hz > 0.0 ) ) ? cfg.max_hz : ::sys::kBioRateHighHzLimit;
            const double min_abort_ms = std::min( cfg.zero_hz_abort_sec, cfg.high_hz_abort_sec ) * 1000.0;
            const double wins = ( out.window_bio_ms > 0.0 ) ? std::ceil( min_abort_ms / out.window_bio_ms ) : 5.0;
            out.abort_windows = ( std::isfinite( wins ) && ( wins >= 1.0 ) && ( wins <= 1000.0 ) )
                                    ? static_cast<uint32_t>( wins )
                                    : ::sys::kBioRateAbortWindows;
            out.recover_windows = out.abort_windows;
            out.latch_on_trigger = true;
            return out;
        }

        inline void read_meminfo_kib( uint32_t& out_avail_kib, uint32_t& out_cma_kib ) noexcept
        {
            out_avail_kib = 0u;
            out_cma_kib = 0u;
            std::array<char, 4096> buf {};
            const std::size_t n = detail::read_small_posix_file( "/proc/meminfo", buf.data(), buf.size() );
            if ( n == 0u )
            {
                return;
            }
            light_ai::sys::MeminfoSnapshot ms {};
            if ( !light_ai::sys::parse_meminfo( std::string_view( buf.data(), n ), ms ).ok() )
            {
                return;
            }
            constexpr uint64_t max_u32 = std::numeric_limits<uint32_t>::max();
            if ( ms.has_mem_available )
            {
                out_avail_kib = static_cast<uint32_t>( std::min( ms.mem_available_kib, max_u32 ) );
            }
            if ( ms.has_cma_free )
            {
                out_cma_kib = static_cast<uint32_t>( std::min( ms.cma_free_kib, max_u32 ) );
            }
        }
    }  // namespace guard_detail

    // Session-scoped runtime state for T7 (BioRateMonitor + TelemetrySnapshotShm) and T8 (GuardShmReader).
    // All weight buffers are preallocated once in init_session_guard_context (zero post-init heap allocs).
    using TelemetryPublishHookFn = void ( * )( const ipc::TelemetrySnapshotShm& snap, void* ctx ) noexcept;

    struct SessionGuardContext
    {
        const SignalStopGuard* sig_guard = nullptr;
        ::sys::GuardShmReader* guard_reader = nullptr;
        TelemetryShmPublisher* telem_pub = nullptr;
        const biocore::CpuNeonFp64Backend* backend = nullptr;
        const TrainingConfig* cfg = nullptr;
        MemoryBytesReaderFn memory_reader = nullptr;
        const void* memory_reader_ctx = nullptr;
        TelemetryPublishHookFn on_publish = nullptr;
        void* on_publish_ctx = nullptr;

        ::sys::BioRateMonitor rate_monitor {};
        ::sys::BioWeightStats weight_stats {};
        std::vector<float> baseline_w;
        std::vector<float> weight_scratch;
        std::vector<double> current_w_buf;

        uint64_t session_id = 0uLL;
        uint64_t lesson_seq = 0uLL;
        uint64_t base_generation_id = 0uLL;
        uint64_t session_start_ns = 0uLL;
        uint64_t last_publish_ns = 0uLL;
        uint64_t last_weight_stats_ns = 0uLL;
        uint64_t publish_count = 0uLL;
        uint64_t rewards_applied = 0uLL;
        uint64_t rewards_rejected = 0uLL;
        uint64_t slow_passes_start = 0uLL;
        uint64_t last_w_hot_bytes = 0uLL;
        uint32_t train_state = kTrainStateNone;
        uint32_t last_trial_idx = 0u;
        uint32_t safe_hold_reason = 0u;
        uint32_t last_inv_flags = 0u;
        uint32_t arming_max_wait_ms = kDefaultArmingMaxWaitMs;
        uint32_t arming_poll_ms = kDefaultArmingPollMs;
        uint32_t finalize_guard_wait_ms = kDefaultFinalizeGuardWaitMs;
        uint64_t max_post_step_gap_ns = 0uLL;
        float last_da_applied = 0.0f;
        float last_ion_drift_max = 0.0f;
        double total_bio_sec = 0.0;
        double total_wall_sec = 0.0;
        bool guard_required = false;
        bool guard_latched = false;
        bool in_post_step = false;
        bool has_clock_override = false;
        uint64_t override_now_ns = 0uLL;
        ipc::TelemetrySnapshotShm last_snapshot {};
    };

    inline uint64_t session_now_ns( const SessionGuardContext& ctx ) noexcept
    {
        return ctx.has_clock_override ? ctx.override_now_ns : guard_detail::read_monotonic_ns();
    }

    inline void refresh_session_weight_stats( SessionGuardContext& ctx ) noexcept
    {
        if ( ctx.backend == nullptr )
        {
            return;
        }
        const std::size_t n_syn = static_cast<std::size_t>( ctx.backend->active_synapses() );
        if ( ( n_syn == 0u ) || ( n_syn > ctx.current_w_buf.size() ) || ( n_syn > ctx.baseline_w.size() ) ||
             ( n_syn > ctx.weight_scratch.size() ) )
        {
            return;
        }
        snapshot_active_w_curr( *ctx.backend, ctx.current_w_buf );
        ctx.weight_stats = ::sys::compute_bio_weight_stats(
            ctx.current_w_buf.data(), ctx.baseline_w.data(), n_syn, ctx.weight_scratch.data() );
    }

    inline void populate_training_snapshot( const SessionGuardContext& ctx,
                                            const uint64_t now_ns,
                                            ipc::TelemetrySnapshotShm& snap ) noexcept
    {
        snap = {};
        snap.abi_magic = ipc::kTelemetryMagic;
        snap.abi_version = ipc::kTelemetryAbiVersion;
        snap.ts_mono_ns = now_ns;
        snap.bion_generation_id = ctx.base_generation_id;
        snap.ext_flags = ipc::kTelemExtInvariants | ipc::kTelemExtTraining;

        if ( ctx.backend != nullptr )
        {
            snap.active_neurons = guard_detail::clamp_u16_count( ctx.backend->active_neurons() );
            snap.active_compartments = guard_detail::clamp_u16_count( ctx.backend->active_compartments() );
            snap.active_synapses = ctx.backend->active_synapses();
            const biocore::BioInvariantTelemetry inv = ctx.backend->last_invariant_telemetry();
            snap.inv_flags = inv.flags;
            snap.inv_fault_count = inv.fault_count;
            snap.inv_first_fault_comp = inv.first_fault_compartment;
            snap.inv_max_abs_vm = static_cast<float>( inv.max_abs_vm );
            snap.inv_max_abs_dv_dt = static_cast<float>( inv.max_abs_dv_dt );
            snap.inv_min_ion_conc = static_cast<float>( inv.min_ion_conc );
            const uint64_t passes = ctx.backend->slow_stdp_pass_count();
            const uint64_t delta_passes = ( passes >= ctx.slow_passes_start ) ? ( passes - ctx.slow_passes_start ) : 0uLL;
            snap.slow_stdp_passes = guard_detail::clamp_u32_count( delta_passes );
        }

        const double wall_sec = ( now_ns > ctx.session_start_ns )
                                    ? ( static_cast<double>( now_ns - ctx.session_start_ns ) * 1.0e-9 )
                                    : ctx.total_wall_sec;
        snap.w_hot_bytes = guard_detail::clamp_u32_count( ctx.last_w_hot_bytes );
        snap.biocore_time_scale = guard_detail::compute_time_scale( ctx.total_bio_sec, wall_sec, ctx.train_state );

        snap.train_session_id = ctx.session_id;
        snap.train_lesson_seq = ctx.lesson_seq;
        snap.w_curr_fnv1a = ctx.weight_stats.w_curr_fnv1a;
        snap.train_state = ctx.train_state;
        snap.train_trial_idx = ctx.last_trial_idx;
        snap.rewards_applied = guard_detail::clamp_u32_count( ctx.rewards_applied );
        snap.rewards_rejected = guard_detail::clamp_u32_count( ctx.rewards_rejected );
        snap.nonfinite_mask = ctx.weight_stats.nonfinite_mask;
        snap.ion_drift_max = ctx.last_ion_drift_max;
        snap.w_min = ctx.weight_stats.w_min;
        snap.w_p50 = ctx.weight_stats.w_p50;
        snap.w_max = ctx.weight_stats.w_max;
        snap.w_sat_frac = ctx.weight_stats.w_sat_frac;
        snap.dw_mean_rel = ctx.weight_stats.dw_mean_rel;
        snap.dw_max_abs = ctx.weight_stats.dw_max_abs;

        const ::sys::BioRateOutcome rate = ctx.rate_monitor.snapshot();
        snap.rate_hz_win = rate.rate_hz_win;
        snap.silence_bio_sec = rate.silence_bio_sec;
        snap.high_hz_bio_sec = rate.high_hz_bio_sec;
        snap.last_da_applied = ctx.last_da_applied;

        uint64_t rss_bytes = 0uLL;
        if ( read_process_rss_bytes( rss_bytes ) )
        {
            snap.rss_core_kib = guard_detail::clamp_u32_kib( rss_bytes );
        }
        uint64_t cgroup_bytes = 0uLL;
        const bool cg_ok = ( ctx.memory_reader != nullptr )
                               ? ctx.memory_reader( cgroup_bytes, ctx.memory_reader_ctx )
                               : read_self_cgroup_memory_bytes( cgroup_bytes );
        if ( cg_ok )
        {
            snap.cgroup_mem_kib = guard_detail::clamp_u32_kib( cgroup_bytes );
        }
        guard_detail::read_meminfo_kib( snap.mem_available_kib, snap.cma_free_kib );
        snap.safe_hold_reason = ctx.safe_hold_reason;
        snap.train_pad = 0u;
    }

    inline void publish_training_telemetry( SessionGuardContext& ctx, const bool force ) noexcept
    {
        const uint64_t now_ns = session_now_ns( ctx );
        if ( !force && ( ctx.publish_count > 0uLL ) && ( now_ns >= ctx.last_publish_ns ) &&
             ( ( now_ns - ctx.last_publish_ns ) < kTelemetryPublishCadenceNs ) )
        {
            return;
        }
        if ( force || ( now_ns < ctx.last_weight_stats_ns ) ||
             ( ( now_ns - ctx.last_weight_stats_ns ) >= kWeightStatsRefreshCadenceNs ) )
        {
            refresh_session_weight_stats( ctx );
            ctx.last_weight_stats_ns = now_ns;
        }
        if ( now_ns > ctx.session_start_ns )
        {
            ctx.total_wall_sec = static_cast<double>( now_ns - ctx.session_start_ns ) * 1.0e-9;
        }
        if ( ctx.in_post_step && ( ctx.publish_count > 0uLL ) && ( now_ns >= ctx.last_publish_ns ) )
        {
            ctx.max_post_step_gap_ns = std::max( ctx.max_post_step_gap_ns, now_ns - ctx.last_publish_ns );
        }
        populate_training_snapshot( ctx, now_ns, ctx.last_snapshot );
        if ( ctx.telem_pub != nullptr )
        {
            ctx.telem_pub->publish( ctx.last_snapshot );
        }
        if ( ctx.on_publish != nullptr )
        {
            ctx.on_publish( ctx.last_snapshot, ctx.on_publish_ctx );
        }
        ctx.last_publish_ns = now_ns;
        ++ctx.publish_count;
    }

    inline void init_session_guard_context( const SignalStopGuard* const sig_guard,
                                            ::sys::GuardShmReader* const guard_reader,
                                            TelemetryShmPublisher* const telem_pub,
                                            const biocore::CpuNeonFp64Backend& backend,
                                            const TrainingConfig& cfg,
                                            const uint64_t base_generation_id,
                                            const uint64_t lesson_seq,
                                            const bool guard_required,
                                            SessionGuardContext& out )
    {
        out = {};
        out.sig_guard = sig_guard;
        out.guard_reader = guard_reader;
        out.telem_pub = telem_pub;
        out.backend = &backend;
        out.cfg = &cfg;
        out.memory_reader = cfg.memory_reader;
        out.memory_reader_ctx = cfg.memory_reader_ctx;
        out.base_generation_id = base_generation_id;
        out.lesson_seq = lesson_seq;
        out.guard_required = guard_required;
        out.rate_monitor = ::sys::BioRateMonitor( guard_detail::make_rate_monitor_config( cfg ) );
        out.slow_passes_start = backend.slow_stdp_pass_count();

        const std::size_t n_syn = static_cast<std::size_t>( backend.active_synapses() );
        out.baseline_w.resize( n_syn );
        out.weight_scratch.resize( n_syn );
        out.current_w_buf.resize( n_syn );
        snapshot_active_w_curr( backend, out.current_w_buf );
        for ( std::size_t i = 0u; i < n_syn; ++i )
        {
            out.baseline_w[i] = static_cast<float>( out.current_w_buf[i] );
        }
        out.session_start_ns = session_now_ns( out );
        out.last_weight_stats_ns = out.session_start_ns;
        out.train_state = ( ( out.guard_reader != nullptr ) || out.guard_required ) ? kTrainStateNone : kTrainStateRunning;
        out.safe_hold_reason = 0u;
        refresh_session_weight_stats( out );
    }

    inline ::sys::GuardPollOutcome poll_session_guard( const SessionGuardContext& ctx ) noexcept
    {
        if ( ctx.guard_reader == nullptr )
        {
            ::sys::GuardPollOutcome out {};
            if ( ctx.guard_required )
            {
                out.latch_safe_hold = true;
                out.reason = static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost );
            }
            return out;
        }
        return ctx.has_clock_override ? ctx.guard_reader->poll( ctx.override_now_ns ) : ctx.guard_reader->poll();
    }

    // Bounded arming wait (TZ B4/T8): while guard reports Arming, network does NOT step.
    inline Status wait_for_guard_armed( SessionGuardContext& ctx ) noexcept
    {
        if ( !ctx.guard_required && ( ctx.guard_reader == nullptr ) )
        {
            return {};
        }
        if ( ( ctx.guard_reader == nullptr ) || !ctx.guard_reader->is_open() )
        {
            ctx.guard_latched = true;
            ctx.safe_hold_reason = static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost );
            ctx.train_state = kTrainStateHold;
            publish_training_telemetry( ctx, true );
            return make_status( Errc::BlowUpDetected, "guard SHM not open (fail-closed)" );
        }
        const uint32_t poll_ms = ( ctx.arming_poll_ms > 0u ) ? ctx.arming_poll_ms : 1u;
        const uint32_t max_polls = std::max( 1u, ( ctx.arming_max_wait_ms / poll_ms ) + 1u );
        for ( uint32_t i = 0u; i < max_polls; ++i )
        {
            if ( ( ctx.sig_guard != nullptr ) && ctx.sig_guard->stop_requested() )
            {
                ctx.train_state = kTrainStateAborted;
                publish_training_telemetry( ctx, true );
                return make_status( Errc::Lost, "signal stop while waiting for guard arming" );
            }
            const ::sys::GuardPollOutcome out = poll_session_guard( ctx );
            if ( out.latch_safe_hold )
            {
                ctx.guard_latched = true;
                ctx.safe_hold_reason = out.reason;
                ctx.train_state = kTrainStateHold;
                publish_training_telemetry( ctx, true );
                return make_status( Errc::BlowUpDetected, "guard latched safe hold during arming" );
            }
            if ( !out.arming )
            {
                ctx.session_id = out.session_id;
                ctx.train_state = kTrainStateRunning;
                publish_training_telemetry( ctx, true );
                return {};
            }
            const bool entering_arming = ( ctx.train_state != kTrainStateNone );
            ctx.session_id = out.session_id;
            ctx.train_state = kTrainStateNone;
            ctx.safe_hold_reason = 0u;
            publish_training_telemetry( ctx, entering_arming );
            guard_detail::sleep_ms_interruptible( poll_ms );
        }
        ctx.guard_latched = true;
        ctx.safe_hold_reason = static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost );
        ctx.train_state = kTrainStateHold;
        publish_training_telemetry( ctx, true );
        return make_status( Errc::Timeout, "timed out waiting for guard arming" );
    }

    inline bool session_guard_stop_cb( const void* const ctx_void ) noexcept
    {
        const auto* const ctx = static_cast<const SessionGuardContext*>( ctx_void );
        return ( ctx != nullptr ) && ( ctx->sig_guard != nullptr ) && ctx->sig_guard->stop_requested();
    }

    inline TrialGuardAction session_pre_step_guard_cb( void* const ctx_void, uint32_t& out_reason ) noexcept
    {
        out_reason = 0u;
        auto* const ctx = static_cast<SessionGuardContext*>( ctx_void );
        if ( ctx == nullptr )
        {
            return TrialGuardAction::Continue;
        }
        if ( ctx->guard_latched )
        {
            out_reason = ctx->safe_hold_reason;
            return TrialGuardAction::HoldAbort;
        }
        if ( ( ctx->sig_guard != nullptr ) && ctx->sig_guard->stop_requested() )
        {
            return TrialGuardAction::SignalStop;
        }
        if ( !ctx->guard_required && ( ctx->guard_reader == nullptr ) )
        {
            return TrialGuardAction::Continue;
        }
        const ::sys::GuardPollOutcome out = poll_session_guard( *ctx );
        if ( out.latch_safe_hold )
        {
            ctx->guard_latched = true;
            ctx->safe_hold_reason = out.reason;
            ctx->train_state = kTrainStateHold;
            out_reason = out.reason;
            publish_training_telemetry( *ctx, true );
            return TrialGuardAction::HoldAbort;
        }
        if ( out.arming )
        {
            const Status wst = wait_for_guard_armed( *ctx );
            if ( wst.code() == Errc::Lost )
            {
                return TrialGuardAction::SignalStop;
            }
            if ( !wst.ok() )
            {
                out_reason = ctx->safe_hold_reason;
                return TrialGuardAction::HoldAbort;
            }
            return TrialGuardAction::Continue;
        }
        ctx->session_id = out.session_id;
        return TrialGuardAction::Continue;
    }

    inline void session_step_observe_cb( const TrialStepTelemetry& obs, void* const ctx_void ) noexcept
    {
        auto* const ctx = static_cast<SessionGuardContext*>( ctx_void );
        if ( ctx == nullptr )
        {
            return;
        }
        ctx->last_trial_idx = obs.trial_index;
        ctx->last_inv_flags = obs.inv_flags;
        if ( obs.reward_rejected )
        {
            ++ctx->rewards_rejected;
            publish_training_telemetry( *ctx, true );
            return;
        }
        if ( obs.step_bio_ms <= 0.0 )
        {
            return;
        }
        ctx->last_w_hot_bytes = obs.w_hot_bytes;
        ctx->total_bio_sec += obs.step_bio_ms * 1.0e-3;
        if ( std::isfinite( obs.ion_drift_max ) )
        {
            ctx->last_ion_drift_max = std::max( ctx->last_ion_drift_max, static_cast<float>( obs.ion_drift_max ) );
        }
        if ( obs.reward_applied )
        {
            ++ctx->rewards_applied;
            ctx->last_da_applied = obs.da_applied;
        }
        const ::sys::BioRateSample sample {
            obs.step_bio_ms,
            obs.spike_count,
            obs.active_neurons,
            obs.step_has_stim,
        };
        (void) ctx->rate_monitor.observe( sample );
        publish_training_telemetry( *ctx, false );
    }

    inline void session_post_step_cb( void* const ctx_void ) noexcept
    {
        auto* const ctx = static_cast<SessionGuardContext*>( ctx_void );
        if ( ctx == nullptr )
        {
            return;
        }
        ctx->in_post_step = true;
        publish_training_telemetry( *ctx, true );
    }

    inline TrialStepHook make_session_step_hook( const SessionGuardContext& const_ctx,
                                                 SessionGuardContext& mut_ctx ) noexcept
    {
        return TrialStepHook {
            &session_guard_stop_cb,
            &const_ctx,
            &session_pre_step_guard_cb,
            &session_step_observe_cb,
            &mut_ctx,
            &session_post_step_cb,
        };
    }

    inline void finalize_session_telemetry( SessionGuardContext& ctx, const bool ok ) noexcept
    {
        if ( ctx.guard_latched )
        {
            ctx.train_state = kTrainStateHold;
        }
        if ( !ctx.guard_latched )
        {
            ctx.train_state = ok ? kTrainStateDone : kTrainStateAborted;
        }
        publish_training_telemetry( ctx, true );
        if ( ( ctx.guard_reader != nullptr ) && ctx.guard_reader->is_open() && ( ctx.finalize_guard_wait_ms > 0u ) )
        {
            guard_detail::sleep_ms_interruptible( ctx.finalize_guard_wait_ms );
        }
    }

    inline double compute_max_post_step_pause_ms( const SessionGuardContext& ctx ) noexcept
    {
        return static_cast<double>( ctx.max_post_step_gap_ns ) * 1.0e-6;
    }

    inline Status finalize_audit_sink_file( const std::string& audit_path,
                                            core::AuditLog& audit_log,
                                            light_ai::platform::AuditFileSink& audit_sink )
    {
        if ( audit_path.empty() )
        {
            return {};
        }
        const Status fst = audit_sink.flush_ring( audit_log );
        const Status cst = audit_sink.close();
        return fst.ok() ? cst : fst;
    }

    // Phase 0 post-session export, audit close, and terminal telemetry publish (B2/B3):
    // publishes Done/Aborted strictly AFTER candidate write and audit sink close.
    inline Status write_phase0_session_card_atomic( const std::string& candidate_dir,
                                                    const std::string& candidate_filename,
                                                    const uint64_t base_gen,
                                                    const uint64_t next_gen,
                                                    const std::string& base_sha256,
                                                    const uint32_t base_crc32c,
                                                    const std::vector<uint8_t>& out_bytes,
                                                    const uint32_t out_crc,
                                                    std::string& out_card_path )
    {
        if ( !is_valid_sha256_hex( base_sha256 ) )
        {
            return make_status( Errc::Invalid, "phase0 session card requires valid base_sha256" );
        }
        SessionCard card {};
        card.format = kSessionCardFormatVersion;
        card.kind = SessionCardKind::Session;
        card.phase = 0u;
        card.mode = "phase0";
        card.seed = 0uLL;
        card.base_generation = base_gen;
        card.result_generation = next_gen;
        card.base_sha256 = base_sha256;
        card.base_crc32c = base_crc32c;
        card.lesson_sha256 = "none";
        card.result_sha256 = core::sha256_bytes_hex( out_bytes.data(), out_bytes.size() );
        card.result_crc32c = out_crc;
        const std::string text = format_session_card( card );
        return write_candidate_atomic( candidate_dir, candidate_filename + ".card",
                                       reinterpret_cast<const uint8_t*>( text.data() ), text.size(), out_card_path );
    }

    inline Status poll_phase0_export_guard_or_abort( const TrialStepHook* const step_hook,
                                                     const std::string& audit_path,
                                                     core::AuditLog* const log_ptr,
                                                     light_ai::platform::AuditFileSink* const sink_ptr,
                                                     core::AuditLog& audit_log,
                                                     light_ai::platform::AuditFileSink& audit_sink,
                                                     SessionGuardContext& guard_ctx,
                                                     const char* const stage_msg )
    {
        if ( invoke_step_stop_hook( step_hook ) )
        {
            static_cast<void>( record_abort_audit( log_ptr, sink_ptr, 0uLL, kTrialExitSignalStop, 0u ) );
            static_cast<void>( finalize_audit_sink_file( audit_path, audit_log, audit_sink ) );
            finalize_session_telemetry( guard_ctx, false );
            return make_status( Errc::Lost, stage_msg );
        }
        uint32_t guard_reason = 0u;
        const TrialGuardAction gact = invoke_pre_step_guard_hook( step_hook, guard_reason );
        if ( gact == TrialGuardAction::SignalStop )
        {
            static_cast<void>( record_abort_audit( log_ptr, sink_ptr, 0uLL, kTrialExitSignalStop, 0u ) );
            static_cast<void>( finalize_audit_sink_file( audit_path, audit_log, audit_sink ) );
            finalize_session_telemetry( guard_ctx, false );
            return make_status( Errc::Lost, stage_msg );
        }
        if ( gact == TrialGuardAction::HoldAbort )
        {
            static_cast<void>( record_abort_audit( log_ptr, sink_ptr, 0uLL, kTrialExitGuardAbort, 0u ) );
            static_cast<void>( finalize_audit_sink_file( audit_path, audit_log, audit_sink ) );
            finalize_session_telemetry( guard_ctx, false );
            return make_status( Errc::BlowUpDetected, abort_reason_name( AbortReason::GuardSafeHold ) );
        }
        return {};
    }

    inline Status abort_phase0_export( const std::string& audit_path,
                                       core::AuditLog* const log_ptr,
                                       light_ai::platform::AuditFileSink* const sink_ptr,
                                       core::AuditLog& audit_log,
                                       light_ai::platform::AuditFileSink& audit_sink,
                                       SessionGuardContext& guard_ctx,
                                       const bool record_abort,
                                       const Status err_status )
    {
        const Status aux_st =
            record_abort ? record_abort_audit( log_ptr, sink_ptr, 0uLL, kTrialExitError, 0u ) : Status {};
        const Status close_st = finalize_audit_sink_file( audit_path, audit_log, audit_sink );
        finalize_session_telemetry( guard_ctx, false );
        const Status fallback_st = aux_st.ok() ? close_st : aux_st;
        return err_status.ok() ? fallback_st : err_status;
    }

    inline Status write_phase0_candidate_and_card( const std::string& candidate_dir,
                                                   const uint64_t base_gen,
                                                   const uint64_t next_gen,
                                                   const std::string& base_sha256,
                                                   const uint32_t base_crc32c,
                                                   const std::vector<uint8_t>& out_bytes,
                                                   const uint32_t out_crc,
                                                   std::string& out_cand_path,
                                                   std::string* const out_card_path,
                                                   const UnlinkFn unlink_fn )
    {
        const std::string cand_fname = build_phase0_candidate_filename( next_gen );
        const Status wst =
            write_candidate_atomic( candidate_dir, cand_fname, out_bytes.data(), out_bytes.size(), out_cand_path );
        if ( !wst.ok() )
        {
            return wst;
        }
        std::string card_path;
        const Status card_st = write_phase0_session_card_atomic(
            candidate_dir, cand_fname, base_gen, next_gen, base_sha256, base_crc32c, out_bytes, out_crc, card_path );
        if ( !card_st.ok() )
        {
            if ( ( out_card_path != nullptr ) && !card_path.empty() )
            {
                *out_card_path = card_path;
            }
            io_detail::cleanup_candidate_after_card_error( out_cand_path, unlink_fn );
            return card_st;
        }
        if ( out_card_path != nullptr )
        {
            *out_card_path = card_path;
        }
        return {};
    }

    inline Status export_phase0_candidate_and_finalize( const std::string& candidate_dir,
                                                        const std::string& audit_path,
                                                        const TrainingConfig& cfg,
                                                        const uint64_t base_gen,
                                                        const biocore::CpuNeonFp64Backend& backend,
                                                        core::AuditLog* const log_ptr,
                                                        light_ai::platform::AuditFileSink* const sink_ptr,
                                                        core::AuditLog& audit_log,
                                                        light_ai::platform::AuditFileSink& audit_sink,
                                                        SessionGuardContext& guard_ctx,
                                                        const TrialStepHook* const step_hook,
                                                        std::string& out_cand_path,
                                                        const std::string& base_sha256 = {},
                                                        const uint32_t base_crc32c = 0u,
                                                        std::string* const out_card_path = nullptr,
                                                        const UnlinkFn unlink_fn = nullptr )
    {
        invoke_post_step_hook( step_hook );
        const Status g_pre = poll_phase0_export_guard_or_abort(
            step_hook, audit_path, log_ptr, sink_ptr, audit_log, audit_sink, guard_ctx,
            "signal stop before candidate export" );
        if ( !g_pre.ok() )
        {
            return g_pre;
        }
        if ( base_gen == std::numeric_limits<uint64_t>::max() )
        {
            return abort_phase0_export( audit_path, log_ptr, sink_ptr, audit_log, audit_sink, guard_ctx, true,
                                        make_status( Errc::Invalid, "generation_id overflow" ) );
        }
        const uint64_t next_gen = base_gen + 1uLL;
        const uint64_t now_ns = static_cast<uint64_t>( steady_now_us() ) * 1000uLL;
        std::vector<uint8_t> out_bytes;
        const Status xst = export_bion_v15_checked( backend, cfg.ion_drift_limit, next_gen, now_ns, out_bytes );
        if ( !xst.ok() )
        {
            return abort_phase0_export( audit_path, log_ptr, sink_ptr, audit_log, audit_sink, guard_ctx, true, xst );
        }
        invoke_post_step_hook( step_hook );
        const Status g_ck = poll_phase0_export_guard_or_abort(
            step_hook, audit_path, log_ptr, sink_ptr, audit_log, audit_sink, guard_ctx,
            "signal stop before CheckpointSaved" );
        if ( !g_ck.ok() )
        {
            return g_ck;
        }
        const uint32_t out_crc = core::crc32c( out_bytes.data(), out_bytes.size() );
        const Status ck_st = record_checkpoint_saved_audit( log_ptr, sink_ptr, now_ns, next_gen, 0uLL, out_crc );
        if ( !ck_st.ok() )
        {
            return abort_phase0_export( audit_path, log_ptr, sink_ptr, audit_log, audit_sink, guard_ctx, false, ck_st );
        }
        invoke_post_step_hook( step_hook );
        const Status g_wr = poll_phase0_export_guard_or_abort(
            step_hook, audit_path, log_ptr, sink_ptr, audit_log, audit_sink, guard_ctx,
            "signal stop before write_candidate_atomic" );
        if ( !g_wr.ok() )
        {
            return g_wr;
        }
        const Status wst = write_phase0_candidate_and_card( candidate_dir, base_gen, next_gen, base_sha256, base_crc32c,
                                                            out_bytes, out_crc, out_cand_path, out_card_path, unlink_fn );
        if ( !wst.ok() )
        {
            return abort_phase0_export( audit_path, log_ptr, sink_ptr, audit_log, audit_sink, guard_ctx, true, wst );
        }
        invoke_post_step_hook( step_hook );
        const Status ast = finalize_audit_sink_file( audit_path, audit_log, audit_sink );
        finalize_session_telemetry( guard_ctx, ast.ok() );
        return ast;
    }

    inline double compute_real_sec_per_bio_sec( const SessionGuardContext& ctx ) noexcept
    {
        if ( !std::isfinite( ctx.total_bio_sec ) || ( ctx.total_bio_sec <= 0.0 ) || !std::isfinite( ctx.total_wall_sec ) ||
             ( ctx.total_wall_sec < 0.0 ) )
        {
            return 0.0;
        }
        return ctx.total_wall_sec / ctx.total_bio_sec;
    }

    inline double compute_session_biocore_time_scale( const SessionGuardContext& ctx ) noexcept
    {
        if ( !std::isfinite( ctx.total_bio_sec ) || ( ctx.total_bio_sec <= 0.0 ) || !std::isfinite( ctx.total_wall_sec ) ||
             ( ctx.total_wall_sec <= 0.0 ) )
        {
            return 0.0;
        }
        return ctx.total_bio_sec / ctx.total_wall_sec;
    }
}  // namespace training
