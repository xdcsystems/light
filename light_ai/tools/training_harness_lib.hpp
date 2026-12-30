// SPDX-License-Identifier: MIT
// tools/training_harness_lib.hpp
// Reusable Phase 0 (homeostasis) training core, shared INI parser, FiringRateGovernor,
// Hard Abort matrix, and in-memory snapshot rollback.
#pragma once

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/basal_ganglia.hpp"
#include "biocore/bio_engine.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/curator_voice.hpp"
#include "core/audit_log.hpp"
#include "core/bion_format.hpp"
#include "core/file_io.hpp"
#include "core/perf_clock.hpp"
#include "core/status.hpp"
#include "core/thermal_policy.hpp"
#include "ini.h"
#include "training_session_card.hpp"
#include "training_trial.hpp"

namespace training
{
    inline constexpr double kHardIonDriftCeiling = 1.0e-9;
    inline constexpr uint64_t kHardWHotCeilingBytes = 786432uLL;
    inline constexpr double kHardZeroHzAbortSecCeiling = 10.0;
    inline constexpr double kHardHighHzAbortSecCeiling = 5.0;
    inline constexpr double kHardSatFracCeiling = 0.10;
    inline constexpr double kHardRtJitterCeilingMs = 2.0;
    inline constexpr uint32_t kHardThermalAbortLevel = 3u;
    inline constexpr uint64_t kDefaultRssLimitBytes = 1000uLL * 1024uLL * 1024uLL;  // 1000 MiB (T12)
    inline constexpr uint64_t kHardRssCeilingBytes = 1100uLL * 1024uLL * 1024uLL;   // 1100 MiB (< 1150 MiB MemoryMax, T12)
    inline constexpr double kSynapseWeightMin = 0.0;
    inline constexpr double kSynapseWeightMax = 4.0;
    // Saturation band [0.02, 3.8] is stricter than sys::BioRateMonitor [0.011, 3.999] (bio_rate_monitor.hpp):
    // training harness aborts earlier on active synapses approaching weight bounds before guard/telemetry limits.
    inline constexpr double kSynapseSatLow = 0.02;
    inline constexpr double kSynapseSatHigh = 3.8;
    inline constexpr uint64_t kMaxBionFileBytes = 64uLL * 1024uLL * 1024uLL;
    inline constexpr std::size_t kMaxIniFileBytes = 65536u;

    enum class AbortReason : uint8_t
    {
        None = 0u,
        NanOrInvariant = 1u,
        IonDrift = 2u,
        ZeroHzTimeout = 3u,
        HighHzTimeout = 4u,
        SynapseSaturation = 5u,
        WHotBudget = 6u,
        RtJitter = 7u,
        ThermalEmergency = 8u,
        RssLimit = 9u,
        AcceptanceGate = 10u,
        GuardSafeHold = 11u,
    };

    inline const char* abort_reason_name( const AbortReason reason ) noexcept
    {
        switch ( reason )
        {
            case AbortReason::None: return "none";
            case AbortReason::NanOrInvariant: return "nan_or_invariant";
            case AbortReason::IonDrift: return "ion_drift";
            case AbortReason::ZeroHzTimeout: return "zero_hz_timeout";
            case AbortReason::HighHzTimeout: return "high_hz_timeout";
            case AbortReason::SynapseSaturation: return "synapse_saturation";
            case AbortReason::WHotBudget: return "w_hot_budget";
            case AbortReason::RtJitter: return "rt_jitter";
            case AbortReason::ThermalEmergency: return "thermal_emergency";
            case AbortReason::RssLimit: return "rss_limit";
            case AbortReason::AcceptanceGate: return "acceptance_gate";
            case AbortReason::GuardSafeHold: return "guard_safe_hold";
        }
        return "unknown";
    }

    struct TrainingConfig
    {
        uint32_t phase = 0u;
        uint32_t target_ticks = 20000u;
        double dt_ms = 0.05;
        uint32_t fused_k = 10u;
        uint8_t da_stdp_gate = 0u;
        uint8_t runtime_stochastic_enabled = 0u;
        uint32_t run_sleep_cycles = 1u;
        uint8_t allow_neurogenesis = 0u;

        double bias_current_na = 14.0;
        uint32_t pulse_active_steps = 8u;
        uint32_t pulse_period_steps = 80u;
        uint32_t pulse_subset_stride = 4u;
        double da_delta_clamp_abs = 0.25;
        float retina_bg_alpha = 0.05f;
        float retina_noise_floor_na = 0.05f;
        float retina_diff_gain = 1.0f;
        float dark_frame_max_na = 0.10f;

        double min_hz = 1.0;
        double max_hz = 80.0;
        double target_min_hz = 2.0;
        double target_max_hz = 10.0;
        uint32_t window_steps = 200u;

        double ion_drift_limit = kHardIonDriftCeiling;
        double zero_hz_abort_sec = 0.5;
        double high_hz_abort_sec = 0.5;
        double max_saturated_fraction = kHardSatFracCeiling;
        uint64_t w_hot_limit_bytes = kHardWHotCeilingBytes;
        double rt_p99_jitter_limit_ms = kHardRtJitterCeilingMs;
        uint32_t thermal_abort_level = kHardThermalAbortLevel;
        uint64_t rss_limit_bytes = kDefaultRssLimitBytes;
        bool ( *memory_reader )( uint64_t& out_bytes, const void* ctx ) noexcept = nullptr;
        const void* memory_reader_ctx = nullptr;
        StepDurationMsFn step_duration_ms_fn = nullptr;
        const void* step_duration_ms_ctx = nullptr;
    };

    using MemoryBytesReaderFn = bool ( * )( uint64_t& out_bytes, const void* ctx ) noexcept;

    struct HardAbortSample
    {
        bool nan_inf_detected = false;
        bool invariants_clean = true;
        double ion_drift_max = 0.0;
        double zero_hz_sec = 0.0;
        double high_hz_sec = 0.0;
        double saturated_fraction = 0.0;
        uint64_t w_hot_bytes = 0uLL;
        double rt_p99_jitter_ms = 0.0;
        core::ThermalLevel thermal_level = core::ThermalLevel::Normal;
        uint64_t rss_bytes = 0uLL;
    };

    struct TrainingSummary
    {
        uint64_t ticks_executed = 0uLL;
        uint64_t total_spikes = 0uLL;
        double mean_rate_hz = 0.0;
        double max_ion_drift = 0.0;
        double saturated_fraction = 0.0;
        double rt_p99_jitter_ms = 0.0;
        uint64_t max_w_hot_bytes = 0uLL;
        uint32_t governor_gate_blocks = 0u;
        uint32_t sleep_cycles_completed = 0u;
        AbortReason abort_reason = AbortReason::None;
        bool rolled_back = false;
        bool signal_stopped = false;
    };

    inline bool is_pure_ascii( const std::string_view sv ) noexcept
    {
        return std::all_of( sv.begin(), sv.end(), []( const char ch ) noexcept {
            const auto u = static_cast<unsigned char>( ch );
            return ( u >= 0x20u && u <= 0x7Eu ) || ( u == '\n' ) || ( u == '\r' ) || ( u == '\t' );
        } );
    }

    inline bool parse_u64_strict( const std::string_view sv, uint64_t& out ) noexcept
    {
        if ( sv.empty() )
        {
            return false;
        }
        uint64_t val = 0uLL;
        const char* const first = sv.data();
        const char* const last = first + sv.size();
        const auto res = std::from_chars( first, last, val, 10 );
        if ( ( res.ec != std::errc {} ) || ( res.ptr != last ) )
        {
            return false;
        }
        out = val;
        return true;
    }

    inline bool parse_u32_strict( const std::string_view sv, uint32_t& out ) noexcept
    {
        uint64_t v = 0uLL;
        if ( !parse_u64_strict( sv, v ) || ( v > std::numeric_limits<uint32_t>::max() ) )
        {
            return false;
        }
        out = static_cast<uint32_t>( v );
        return true;
    }

    inline bool parse_u8_bool( const std::string_view sv, uint8_t& out ) noexcept
    {
        uint64_t v = 0uLL;
        if ( !parse_u64_strict( sv, v ) || ( v > 1uLL ) )
        {
            return false;
        }
        out = static_cast<uint8_t>( v );
        return true;
    }

    inline bool parse_double_strict( const std::string_view sv, double& out ) noexcept
    {
        if ( sv.empty() || ( std::isspace( static_cast<unsigned char>( sv[0] ) ) != 0 ) )
        {
            return false;
        }
        if ( ( sv.size() >= 2u ) && ( sv[0] == '0' ) && ( ( sv[1] == 'x' ) || ( sv[1] == 'X' ) ) )
        {
            return false;
        }
        std::array<char, 64> buf {};
        if ( sv.size() >= buf.size() )
        {
            return false;
        }
        std::copy_n( sv.data(), sv.size(), buf.data() );
        buf[sv.size()] = '\0';
        char* end = nullptr;
        const double val = std::strtod( buf.data(), &end );
        if ( ( end != ( buf.data() + sv.size() ) ) || !std::isfinite( val ) )
        {
            return false;
        }
        out = val;
        return true;
    }

    namespace detail
    {
        enum RequiredMask : uint32_t
        {
            kReqPhase = 1u << 0u,
            kReqTargetTicks = 1u << 1u,
            kReqDtMs = 1u << 2u,
            kReqFusedK = 1u << 3u,
            kReqDaGate = 1u << 4u,
            kReqStochastic = 1u << 5u,
            kReqSleepCycles = 1u << 6u,
            kReqNeurogenesis = 1u << 7u,
            kReqIonDrift = 1u << 8u,
            kReqAll = ( 1u << 9u ) - 1u,
        };

        struct IniParseCtx
        {
            TrainingConfig* cfg = nullptr;
            uint32_t req_mask = 0u;
            uint64_t seen_keys = 0uLL;
            bool failed = false;
        };

        inline bool mark_key_unique( IniParseCtx& ctx, const uint32_t key_bit ) noexcept
        {
            const uint64_t mask = 1uLL << key_bit;
            if ( ( ctx.seen_keys & mask ) != 0uLL )
            {
                return false;
            }
            ctx.seen_keys |= mask;
            return true;
        }

        inline bool apply_training_key( IniParseCtx& ctx, const std::string_view k, const std::string_view v ) noexcept
        {
            if ( k == "phase" )
            {
                ctx.req_mask |= kReqPhase;
                return mark_key_unique( ctx, 0u ) && parse_u32_strict( v, ctx.cfg->phase );
            }
            if ( k == "target_ticks" )
            {
                ctx.req_mask |= kReqTargetTicks;
                return mark_key_unique( ctx, 1u ) && parse_u32_strict( v, ctx.cfg->target_ticks );
            }
            if ( k == "dt_ms" )
            {
                ctx.req_mask |= kReqDtMs;
                return mark_key_unique( ctx, 2u ) && parse_double_strict( v, ctx.cfg->dt_ms );
            }
            if ( k == "fused_k" )
            {
                ctx.req_mask |= kReqFusedK;
                return mark_key_unique( ctx, 3u ) && parse_u32_strict( v, ctx.cfg->fused_k );
            }
            if ( k == "da_stdp_gate" )
            {
                ctx.req_mask |= kReqDaGate;
                return mark_key_unique( ctx, 4u ) && parse_u8_bool( v, ctx.cfg->da_stdp_gate );
            }
            if ( k == "runtime_stochastic_enabled" )
            {
                ctx.req_mask |= kReqStochastic;
                return mark_key_unique( ctx, 5u ) && parse_u8_bool( v, ctx.cfg->runtime_stochastic_enabled );
            }
            if ( k == "run_sleep_cycles" )
            {
                ctx.req_mask |= kReqSleepCycles;
                return mark_key_unique( ctx, 6u ) && parse_u32_strict( v, ctx.cfg->run_sleep_cycles );
            }
            if ( k == "allow_neurogenesis" )
            {
                ctx.req_mask |= kReqNeurogenesis;
                return mark_key_unique( ctx, 7u ) && parse_u8_bool( v, ctx.cfg->allow_neurogenesis );
            }
            return false;
        }

        inline bool apply_stimulus_float_key( IniParseCtx& ctx, const std::string_view k, const std::string_view v ) noexcept
        {
            double tmp = 0.0;
            if ( k == "retina_bg_alpha" )
            {
                const bool ok = mark_key_unique( ctx, 13u ) && parse_double_strict( v, tmp );
                ctx.cfg->retina_bg_alpha = static_cast<float>( tmp );
                return ok;
            }
            if ( k == "retina_noise_floor_na" )
            {
                const bool ok = mark_key_unique( ctx, 14u ) && parse_double_strict( v, tmp );
                ctx.cfg->retina_noise_floor_na = static_cast<float>( tmp );
                return ok;
            }
            if ( k == "retina_diff_gain" )
            {
                const bool ok = mark_key_unique( ctx, 15u ) && parse_double_strict( v, tmp );
                ctx.cfg->retina_diff_gain = static_cast<float>( tmp );
                return ok;
            }
            if ( k == "dark_frame_max_na" )
            {
                const bool ok = mark_key_unique( ctx, 16u ) && parse_double_strict( v, tmp );
                ctx.cfg->dark_frame_max_na = static_cast<float>( tmp );
                return ok;
            }
            return false;
        }

        inline bool apply_stimulus_key( IniParseCtx& ctx, const std::string_view k, const std::string_view v ) noexcept
        {
            if ( k == "bias_current_na" )
            {
                return mark_key_unique( ctx, 8u ) && parse_double_strict( v, ctx.cfg->bias_current_na );
            }
            if ( k == "pulse_active_steps" )
            {
                return mark_key_unique( ctx, 9u ) && parse_u32_strict( v, ctx.cfg->pulse_active_steps );
            }
            if ( k == "pulse_period_steps" )
            {
                return mark_key_unique( ctx, 10u ) && parse_u32_strict( v, ctx.cfg->pulse_period_steps );
            }
            if ( k == "pulse_subset_stride" )
            {
                return mark_key_unique( ctx, 11u ) && parse_u32_strict( v, ctx.cfg->pulse_subset_stride );
            }
            if ( k == "da_delta_clamp_abs" )
            {
                return mark_key_unique( ctx, 12u ) && parse_double_strict( v, ctx.cfg->da_delta_clamp_abs );
            }
            return apply_stimulus_float_key( ctx, k, v );
        }

        inline bool apply_governor_key( IniParseCtx& ctx, const std::string_view k, const std::string_view v ) noexcept
        {
            if ( k == "min_hz" )
            {
                return mark_key_unique( ctx, 17u ) && parse_double_strict( v, ctx.cfg->min_hz );
            }
            if ( k == "max_hz" )
            {
                return mark_key_unique( ctx, 18u ) && parse_double_strict( v, ctx.cfg->max_hz );
            }
            if ( k == "target_min_hz" )
            {
                return mark_key_unique( ctx, 19u ) && parse_double_strict( v, ctx.cfg->target_min_hz );
            }
            if ( k == "target_max_hz" )
            {
                return mark_key_unique( ctx, 20u ) && parse_double_strict( v, ctx.cfg->target_max_hz );
            }
            if ( k == "window_steps" )
            {
                return mark_key_unique( ctx, 21u ) && parse_u32_strict( v, ctx.cfg->window_steps );
            }
            return false;
        }

        inline bool apply_hard_abort_key( IniParseCtx& ctx, const std::string_view k, const std::string_view v ) noexcept
        {
            if ( k == "ion_drift_limit" )
            {
                ctx.req_mask |= kReqIonDrift;
                return mark_key_unique( ctx, 22u ) && parse_double_strict( v, ctx.cfg->ion_drift_limit );
            }
            if ( k == "zero_hz_abort_sec" )
            {
                return mark_key_unique( ctx, 23u ) && parse_double_strict( v, ctx.cfg->zero_hz_abort_sec );
            }
            if ( k == "high_hz_abort_sec" )
            {
                return mark_key_unique( ctx, 24u ) && parse_double_strict( v, ctx.cfg->high_hz_abort_sec );
            }
            if ( k == "max_saturated_fraction" )
            {
                return mark_key_unique( ctx, 25u ) && parse_double_strict( v, ctx.cfg->max_saturated_fraction );
            }
            if ( k == "w_hot_limit_bytes" )
            {
                return mark_key_unique( ctx, 26u ) && parse_u64_strict( v, ctx.cfg->w_hot_limit_bytes );
            }
            if ( k == "rt_p99_jitter_limit_ms" )
            {
                return mark_key_unique( ctx, 27u ) && parse_double_strict( v, ctx.cfg->rt_p99_jitter_limit_ms );
            }
            if ( k == "thermal_abort_level" )
            {
                return mark_key_unique( ctx, 28u ) && parse_u32_strict( v, ctx.cfg->thermal_abort_level );
            }
            if ( k == "rss_limit_bytes" )
            {
                return mark_key_unique( ctx, 29u ) && parse_u64_strict( v, ctx.cfg->rss_limit_bytes );
            }
            return false;
        }

        inline int training_ini_handler( void* const user,
                                         const char* const section,
                                         const char* const name,
                                         const char* const value ) noexcept
        {
            auto* const ctx = static_cast<IniParseCtx*>( user );
            if ( ( ctx == nullptr ) || ( ctx->cfg == nullptr ) || ( section == nullptr ) )
            {
                return 0;
            }
            if ( name == nullptr )
            {
                const std::string_view sec( section );
                const bool known_sec = ( sec == "training" ) || ( sec == "stimulus" ) ||
                                       ( sec == "governor" ) || ( sec == "hard_abort" );
                if ( !known_sec )
                {
                    ctx->failed = true;
                    return 0;
                }
                return 1;
            }
            if ( value == nullptr )
            {
                ctx->failed = true;
                return 0;
            }
            const std::string_view sec( section );
            const std::string_view k( name );
            const std::string_view v( value );
            bool ok = false;
            if ( sec == "training" )
            {
                ok = apply_training_key( *ctx, k, v );
            }
            if ( sec == "stimulus" )
            {
                ok = apply_stimulus_key( *ctx, k, v );
            }
            if ( sec == "governor" )
            {
                ok = apply_governor_key( *ctx, k, v );
            }
            if ( sec == "hard_abort" )
            {
                ok = apply_hard_abort_key( *ctx, k, v );
            }
            if ( !ok )
            {
                ctx->failed = true;
                return 0;
            }
            return 1;
        }
    }  // namespace detail

    namespace detail
    {
        inline bool is_unit_finite( const double v ) noexcept
        {
            return std::isfinite( v ) && ( v >= 0.0 ) && ( v <= 1.0 );
        }

        inline Status validate_phase_gates( const TrainingConfig& c ) noexcept
        {
            if ( ( c.allow_neurogenesis != 0u ) || ( c.runtime_stochastic_enabled != 0u ) )
            {
                return make_status( Errc::Invalid, "training config: neurogenesis and stochasticity must be 0" );
            }
            if ( ( c.phase == 0u ) && ( ( c.da_stdp_gate != 0u ) || ( c.run_sleep_cycles == 0u ) ) )
            {
                return make_status( Errc::Invalid, "training config: Phase 0 requires da_stdp_gate == 0 and sleep >= 1" );
            }
            if ( ( c.phase == 1u ) && ( ( c.da_stdp_gate != 1u ) || ( c.run_sleep_cycles == 0u ) ) )
            {
                return make_status( Errc::Invalid, "training config: Phase 1 requires da_stdp_gate == 1 and sleep >= 1" );
            }
            if ( ( c.phase == 2u ) && ( ( c.da_stdp_gate != 1u ) || ( c.run_sleep_cycles == 0u ) ) )
            {
                return make_status( Errc::Invalid, "training config: Phase 2 requires da_stdp_gate == 1 and sleep >= 1" );
            }
            if ( ( c.phase >= 3u ) && ( c.phase <= 6u ) &&
                 ( ( c.da_stdp_gate != 1u ) || ( c.run_sleep_cycles == 0u ) ) )
            {
                return make_status( Errc::Invalid,
                                    "training config: Phases 3..6 require da_stdp_gate == 1 and sleep >= 1" );
            }
            if ( ( c.phase == kMaxTrainingPhase ) && ( c.da_stdp_gate != 0u ) )
            {
                return make_status( Errc::Invalid,
                                    "training config: Phase 7 requires da_stdp_gate == 0 (locked production)" );
            }
            return {};
        }

        inline bool validate_hard_abort_limits( const TrainingConfig& c ) noexcept
        {
            return ( c.ion_drift_limit > 0.0 ) && ( c.ion_drift_limit <= kHardIonDriftCeiling ) &&
                   ( c.zero_hz_abort_sec > 0.0 ) && ( c.zero_hz_abort_sec <= kHardZeroHzAbortSecCeiling ) &&
                   ( c.high_hz_abort_sec > 0.0 ) && ( c.high_hz_abort_sec <= kHardHighHzAbortSecCeiling ) &&
                   ( c.max_saturated_fraction > 0.0 ) && ( c.max_saturated_fraction <= kHardSatFracCeiling ) &&
                   ( c.w_hot_limit_bytes > 0uLL ) && ( c.w_hot_limit_bytes <= kHardWHotCeilingBytes ) &&
                   ( c.rt_p99_jitter_limit_ms > 0.0 ) && ( c.rt_p99_jitter_limit_ms <= kHardRtJitterCeilingMs ) &&
                   ( c.thermal_abort_level >= 1u ) && ( c.thermal_abort_level <= kHardThermalAbortLevel ) &&
                   ( c.rss_limit_bytes > 0uLL ) && ( c.rss_limit_bytes <= kHardRssCeilingBytes );
        }
    }  // namespace detail

    inline Status validate_abort_windows_vs_session( const TrainingConfig& c, const double session_bio_sec ) noexcept
    {
        if ( !std::isfinite( session_bio_sec ) || ( session_bio_sec <= 0.0 ) )
        {
            return make_status( Errc::Invalid, "training config: non-positive session_bio_sec" );
        }
        if ( !std::isfinite( c.zero_hz_abort_sec ) || ( c.zero_hz_abort_sec >= session_bio_sec ) )
        {
            return make_status( Errc::Invalid, "training config: zero_hz_abort_sec >= session_bio_sec (T11)" );
        }
        if ( !std::isfinite( c.high_hz_abort_sec ) || ( c.high_hz_abort_sec >= session_bio_sec ) )
        {
            return make_status( Errc::Invalid, "training config: high_hz_abort_sec >= session_bio_sec (T11)" );
        }
        return {};
    }

    inline Status validate_training_config( const TrainingConfig& c ) noexcept
    {
        if ( ( c.phase > kMaxTrainingPhase ) || ( c.target_ticks == 0u ) || ( c.fused_k == 0u ) || ( c.fused_k > 64u ) )
        {
            return make_status( Errc::Invalid, "training config: invalid phase/ticks/fused_k" );
        }
        if ( ( c.target_ticks % c.fused_k ) != 0u )
        {
            return make_status( Errc::Invalid, "training config: target_ticks must be a multiple of fused_k" );
        }
        if ( !std::isfinite( c.dt_ms ) || ( c.dt_ms <= 0.0 ) || ( c.dt_ms > 1.0 ) )
        {
            return make_status( Errc::Invalid, "training config: dt_ms out of range" );
        }
        const Status pst = detail::validate_phase_gates( c );
        if ( !pst.ok() )
        {
            return pst;
        }
        const bool stim_ok = std::isfinite( c.bias_current_na ) && ( c.bias_current_na >= 0.0 ) &&
                             ( c.pulse_period_steps > 0u ) && ( c.pulse_active_steps <= c.pulse_period_steps ) &&
                             ( c.pulse_subset_stride > 0u ) && ( c.window_steps > 0u ) &&
                             std::isfinite( c.da_delta_clamp_abs ) && ( c.da_delta_clamp_abs > 0.0 ) &&
                             ( c.da_delta_clamp_abs <= biocore::kDaDeltaClampAbs );
        if ( !stim_ok )
        {
            return make_status( Errc::Invalid, "training config: invalid stimulus/window cadence" );
        }
        const bool retina_ok = std::isfinite( c.retina_bg_alpha ) && ( c.retina_bg_alpha > 0.0f ) &&
                               ( c.retina_bg_alpha <= 1.0f ) && std::isfinite( c.retina_noise_floor_na ) &&
                               ( c.retina_noise_floor_na >= 0.0f ) && std::isfinite( c.retina_diff_gain ) &&
                               ( c.retina_diff_gain > 0.0f ) && std::isfinite( c.dark_frame_max_na ) &&
                               ( c.dark_frame_max_na > 0.0f ) && ( c.dark_frame_max_na <= 0.10f );
        if ( !retina_ok )
        {
            return make_status( Errc::Invalid, "training config: invalid retina filter parameters" );
        }
        const bool hz_ok = std::isfinite( c.min_hz ) && std::isfinite( c.max_hz ) && std::isfinite( c.target_min_hz ) &&
                           std::isfinite( c.target_max_hz ) && ( c.min_hz > 0.0 ) && ( c.min_hz < c.max_hz ) &&
                           ( c.target_min_hz >= c.min_hz ) && ( c.target_max_hz <= c.max_hz ) &&
                           ( c.target_min_hz < c.target_max_hz );
        if ( !hz_ok )
        {
            return make_status( Errc::Invalid, "training config: invalid firing-rate bounds" );
        }
        if ( !detail::validate_hard_abort_limits( c ) )
        {
            return make_status( Errc::Invalid, "training config: hard-abort threshold exceeds safety ceiling" );
        }
        const double session_bio_sec = static_cast<double>( c.target_ticks ) * c.dt_ms * 1.0e-3;
        return validate_abort_windows_vs_session( c, session_bio_sec );
    }

    inline Status parse_training_ini( const std::string_view ini_text, TrainingConfig& out )
    {
        if ( ini_text.empty() || !is_pure_ascii( ini_text ) )
        {
            return make_status( Errc::Invalid, "training INI must be non-empty pure ASCII" );
        }
        TrainingConfig parsed {};
        detail::IniParseCtx ctx { &parsed, 0u, 0uLL, false };
        const std::string owned( ini_text );
        const int rc = ini_parse_string( owned.c_str(), detail::training_ini_handler, &ctx );
        if ( ( rc != 0 ) || ctx.failed )
        {
            return make_status( Errc::Invalid, "training INI syntax, duplicate, or value error" );
        }
        if ( ctx.req_mask != detail::kReqAll )
        {
            return make_status( Errc::Invalid, "training INI missing required keys" );
        }
        const Status vst = validate_training_config( parsed );
        if ( !vst.ok() )
        {
            return vst;
        }
        out = parsed;
        return {};
    }

    inline Status load_training_ini_file( const std::string& path, TrainingConfig& out )
    {
        std::vector<uint8_t> bytes;
        const Status rst = core::read_file_bytes( path, bytes, 1u, kMaxIniFileBytes );
        if ( !rst.ok() )
        {
            return rst;
        }
        const std::string_view text( reinterpret_cast<const char*>( bytes.data() ), bytes.size() );
        return parse_training_ini( text, out );
    }

    class FiringRateGovernor
    {
    public:
        FiringRateGovernor( const double min_hz, const double max_hz ) noexcept : min_hz_( min_hz ), max_hz_( max_hz ) {}

        uint8_t observe_window( const double rate_hz, const double window_sec, const uint8_t requested_gate ) noexcept
        {
            if ( !std::isfinite( rate_hz ) || !std::isfinite( window_sec ) || ( window_sec <= 0.0 ) || ( rate_hz < 0.0 ) )
            {
                ++gate_blocks_;
                return 0u;
            }
            last_rate_hz_ = rate_hz;
            if ( rate_hz == 0.0 )
            {
                zero_hz_sec_ += window_sec;
            }
            if ( rate_hz > 0.0 )
            {
                zero_hz_sec_ = 0.0;
            }
            if ( rate_hz > max_hz_ )
            {
                high_hz_sec_ += window_sec;
            }
            if ( rate_hz <= max_hz_ )
            {
                high_hz_sec_ = 0.0;
            }
            const bool in_band = ( rate_hz >= min_hz_ ) && ( rate_hz <= max_hz_ );
            if ( !in_band )
            {
                ++gate_blocks_;
                return 0u;
            }
            return ( requested_gate != 0u ) ? 1u : 0u;
        }

        double zero_hz_sec() const noexcept { return zero_hz_sec_; }
        double high_hz_sec() const noexcept { return high_hz_sec_; }
        double last_rate_hz() const noexcept { return last_rate_hz_; }
        uint32_t gate_blocks() const noexcept { return gate_blocks_; }

    private:
        double min_hz_ = 1.0;
        double max_hz_ = 80.0;
        double zero_hz_sec_ = 0.0;
        double high_hz_sec_ = 0.0;
        double last_rate_hz_ = 0.0;
        uint32_t gate_blocks_ = 0u;
    };

    inline AbortReason evaluate_hard_abort( const HardAbortSample& s, const TrainingConfig& cfg ) noexcept
    {
        const bool finite_ok = std::isfinite( s.ion_drift_max ) && std::isfinite( s.zero_hz_sec ) &&
                               std::isfinite( s.high_hz_sec ) && std::isfinite( s.saturated_fraction ) &&
                               std::isfinite( s.rt_p99_jitter_ms ) && ( s.zero_hz_sec >= 0.0 ) && ( s.high_hz_sec >= 0.0 );
        if ( s.nan_inf_detected || !s.invariants_clean || !finite_ok )
        {
            return AbortReason::NanOrInvariant;
        }
        if ( s.ion_drift_max > cfg.ion_drift_limit )
        {
            return AbortReason::IonDrift;
        }
        if ( s.zero_hz_sec > cfg.zero_hz_abort_sec )
        {
            return AbortReason::ZeroHzTimeout;
        }
        if ( s.high_hz_sec > cfg.high_hz_abort_sec )
        {
            return AbortReason::HighHzTimeout;
        }
        if ( s.saturated_fraction > cfg.max_saturated_fraction )
        {
            return AbortReason::SynapseSaturation;
        }
        if ( s.w_hot_bytes > cfg.w_hot_limit_bytes )
        {
            return AbortReason::WHotBudget;
        }
        if ( s.rt_p99_jitter_ms > cfg.rt_p99_jitter_limit_ms )
        {
            return AbortReason::RtJitter;
        }
        if ( static_cast<uint32_t>( s.thermal_level ) >= cfg.thermal_abort_level )
        {
            return AbortReason::ThermalEmergency;
        }
        if ( s.rss_bytes > cfg.rss_limit_bytes )
        {
            return AbortReason::RssLimit;
        }
        return AbortReason::None;
    }

    inline bool is_deterministic_production_backend( const biocore::CpuNeonFp64Backend& backend ) noexcept
    {
        const uint32_t n_act = backend.active_neurons();
        return backend.initialized() && ( n_act >= 256u ) && ( n_act <= biocore::kBioEngineWorstNeurons ) &&
               ( backend.active_compartments() <= biocore::kBioEngineWorstComps ) &&
               ( backend.active_synapses() <= biocore::kBioEngineWorstSynapses ) &&
               ( backend.rng_state().runtime_stochastic_enabled == 0u );
    }

    inline double compute_saturated_synapse_fraction( const biocore::CpuNeonFp64Backend& backend ) noexcept
    {
        const uint32_t total = backend.active_synapses();
        if ( total == 0u )
        {
            return 0.0;
        }
        if ( !backend.initialized() )
        {
            return 1.0;
        }
        uint32_t active_cnt = 0u;
        uint32_t sat_cnt = 0u;
        for ( uint32_t i = 0u; i < total; ++i )
        {
            if ( !backend.synapse_active( i ) )
            {
                continue;
            }
            ++active_cnt;
            const double w = backend.synapse_weight( i );
            const bool is_sat = !std::isfinite( w ) || ( w >= kSynapseSatHigh ) || ( w <= kSynapseSatLow );
            if ( is_sat )
            {
                ++sat_cnt;
            }
        }
        return ( active_cnt == 0u ) ? 0.0 : ( static_cast<double>( sat_cnt ) / static_cast<double>( active_cnt ) );
    }

    inline bool verify_grn_matrix_bounds( const biocore::CpuNeonFp64Backend& backend ) noexcept
    {
        const std::vector<double>& grn = backend.grn_matrix_view();
        const std::size_t count = static_cast<std::size_t>( biocore::kGrnGeneCount ) * backend.active_neurons();
        if ( ( count == 0u ) || ( grn.size() < count ) )
        {
            return false;
        }
        return std::all_of( grn.begin(), grn.begin() + static_cast<std::ptrdiff_t>( count ), detail::is_unit_finite );
    }

    inline bool verify_curator_state_bounds( const biocore::CuratorVoice& curator ) noexcept
    {
        const biocore::CuratorVoiceState& st = curator.state();
        const biocore::CuratorVoiceConfig& cfg = curator.config();
        const bool energy_ok = detail::is_unit_finite( st.voice_energy );
        const bool timers_ok = ( st.cooldown_remaining_ns <= biocore::kCuratorBackoffStageNs.back() ) &&
                               ( st.hour_elapsed_ns < biocore::kNsPerHour ) && ( st.day_elapsed_ns < biocore::kNsPerDay );
        const bool caps_ok = ( st.backoff_stage < biocore::kCuratorBackoffStageNs.size() ) &&
                             ( st.hourly_count <= cfg.max_initiations_per_hour ) &&
                             ( st.daily_curiosity_count <= cfg.max_curiosity_initiations_per_day );
        return energy_ok && timers_ok && caps_ok;
    }

    inline bool verify_bg_state_bounds( const biocore::BgState& bg ) noexcept
    {
        const bool scalars_ok = std::isfinite( bg.rpe ) && ( bg.rpe >= -1.0 ) && ( bg.rpe <= 1.0 ) &&
                                detail::is_unit_finite( bg.theta_go ) && detail::is_unit_finite( bg.conflict_threshold );
        const auto gpi_ok = []( const double v ) noexcept { return std::isfinite( v ) && ( v >= -1.5 ) && ( v <= 1.0 ); };
        return scalars_ok && std::all_of( bg.go.begin(), bg.go.end(), detail::is_unit_finite ) &&
               std::all_of( bg.no_go.begin(), bg.no_go.end(), detail::is_unit_finite ) &&
               std::all_of( bg.gpi.begin(), bg.gpi.end(), gpi_ok ) &&
               std::all_of( bg.stn_gpe.begin(), bg.stn_gpe.end(), detail::is_unit_finite );
    }

    inline Status execute_hard_abort_rollback( biocore::CpuNeonFp64Backend& backend,
                                               const std::vector<uint8_t>& backup_bytes,
                                               const uint64_t base_generation_id,
                                               const AbortReason reason,
                                               core::AuditLog* const audit_log )
    {
        if ( audit_log != nullptr )
        {
            const uint64_t ts_ns = static_cast<uint64_t>( steady_now_us() ) * 1000uLL;
            audit_log->record( core::AuditEventKind::InvariantAbort,
                               ts_ns,
                               static_cast<uint64_t>( reason ),
                               base_generation_id,
                               0LL,
                               0u );
        }
        if ( backup_bytes.size() < bion::kHeaderBytes )
        {
            return make_status( Errc::Failed, "rollback failed: empty backup snapshot" );
        }
        return backend.import_bion_v15( backup_bytes.data(), backup_bytes.size() );
    }

    namespace detail
    {
        inline std::size_t read_small_posix_file( const char* const path, char* const buf, const std::size_t cap ) noexcept
        {
            if ( ( path == nullptr ) || ( buf == nullptr ) || ( cap < 2u ) )
            {
                return 0u;
            }
            const int fd = ::open( path, O_RDONLY | O_CLOEXEC );
            if ( fd < 0 )
            {
                return 0u;
            }
            ssize_t n = -1;
            for ( int attempt = 0; attempt < 4; ++attempt )
            {
                n = ::read( fd, buf, cap - 1u );
                if ( ( n >= 0 ) || ( errno != EINTR ) )
                {
                    break;
                }
            }
            ::close( fd );
            if ( n <= 0 )
            {
                return 0u;
            }
            buf[static_cast<std::size_t>( n )] = '\0';
            return static_cast<std::size_t>( n );
        }

        inline std::string_view trim_trailing_ws( std::string_view sv ) noexcept
        {
            while ( !sv.empty() && ( std::isspace( static_cast<unsigned char>( sv.back() ) ) != 0 ) )
            {
                sv.remove_suffix( 1u );
            }
            return sv;
        }
    }  // namespace detail

    inline bool read_process_rss_bytes( uint64_t& out_bytes ) noexcept
    {
        std::array<char, 4096> buf {};
        const std::size_t n = detail::read_small_posix_file( "/proc/self/status", buf.data(), buf.size() );
        if ( n == 0u )
        {
            return false;
        }
        const std::string_view text( buf.data(), n );
        const std::size_t tag = text.find( "VmRSS:" );
        if ( tag == std::string_view::npos )
        {
            return false;
        }
        const std::size_t pos = text.find_first_of( "0123456789", tag + 6u );
        if ( pos == std::string_view::npos )
        {
            return false;
        }
        const std::size_t end = text.find_first_not_of( "0123456789", pos );
        const std::string_view num = text.substr( pos, ( end == std::string_view::npos ) ? ( n - pos ) : ( end - pos ) );
        uint64_t kib = 0uLL;
        if ( !parse_u64_strict( num, kib ) || ( kib > ( std::numeric_limits<uint64_t>::max() / 1024uLL ) ) )
        {
            return false;
        }
        out_bytes = kib * 1024uLL;
        return true;
    }

    inline bool extract_cgroup_v2_rel_path( const std::string_view text, std::string_view& out_rel ) noexcept
    {
        out_rel = {};
        std::size_t pos = 0u;
        while ( pos < text.size() )
        {
            const std::size_t nl = text.find( '\n', pos );
            const std::size_t len = ( nl == std::string_view::npos ) ? ( text.size() - pos ) : ( nl - pos );
            const std::string_view line = detail::trim_trailing_ws( text.substr( pos, len ) );
            if ( ( line.size() >= 3u ) && ( line.substr( 0u, 3u ) == "0::" ) )
            {
                const std::string_view rel = line.substr( 3u );
                if ( rel.empty() || ( rel.front() != '/' ) || ( rel.find( ".." ) != std::string_view::npos ) ||
                     ( rel.find( '\0' ) != std::string_view::npos ) )
                {
                    return false;
                }
                out_rel = rel;
                return true;
            }
            if ( nl == std::string_view::npos )
            {
                break;
            }
            pos = nl + 1u;
        }
        return false;
    }

    inline bool read_cgroup_memory_bytes_from( const char* const proc_cgroup_path,
                                               const char* const cgroup_fs_root,
                                               uint64_t& out_bytes ) noexcept
    {
        if ( ( proc_cgroup_path == nullptr ) || ( cgroup_fs_root == nullptr ) )
        {
            return false;
        }
        std::array<char, 2048> cbuf {};
        const std::size_t cn = detail::read_small_posix_file( proc_cgroup_path, cbuf.data(), cbuf.size() );
        if ( cn == 0u )
        {
            return false;
        }
        std::string_view rel;
        if ( !extract_cgroup_v2_rel_path( std::string_view( cbuf.data(), cn ), rel ) )
        {
            return false;
        }
        std::string_view root( cgroup_fs_root );
        if ( !root.empty() && ( root.back() == '/' ) )
        {
            root.remove_suffix( 1u );
        }
        const std::string_view rel_part = ( rel == "/" ) ? std::string_view {} : rel;
        constexpr std::string_view suffix = "/memory.current";
        std::array<char, 4096> path_buf {};
        const std::size_t total_len = root.size() + rel_part.size() + suffix.size();
        if ( total_len >= path_buf.size() )
        {
            return false;
        }
        char* dst = path_buf.data();
        if ( !root.empty() )
        {
            std::memcpy( dst, root.data(), root.size() );
            dst += root.size();
        }
        if ( !rel_part.empty() )
        {
            std::memcpy( dst, rel_part.data(), rel_part.size() );
            dst += rel_part.size();
        }
        std::memcpy( dst, suffix.data(), suffix.size() );
        dst[suffix.size()] = '\0';
        std::array<char, 64> mbuf {};
        const std::size_t mn = detail::read_small_posix_file( path_buf.data(), mbuf.data(), mbuf.size() );
        if ( mn == 0u )
        {
            return false;
        }
        uint64_t bytes = 0uLL;
        if ( !parse_u64_strict( detail::trim_trailing_ws( std::string_view( mbuf.data(), mn ) ), bytes ) )
        {
            return false;
        }
        out_bytes = bytes;
        return true;
    }

    inline bool read_self_cgroup_memory_bytes( uint64_t& out_bytes ) noexcept
    {
        return read_cgroup_memory_bytes_from( "/proc/self/cgroup", "/sys/fs/cgroup", out_bytes );
    }

    // T12 fail-closed memory check: reads BOTH process VmRSS and own cgroup memory.current;
    // returns false on any read/parse error and outputs max(rss, cgroup) otherwise.
    inline bool read_effective_memory_bytes( uint64_t& out_bytes ) noexcept
    {
        uint64_t rss = 0uLL;
        uint64_t cgroup = 0uLL;
        if ( !read_process_rss_bytes( rss ) || !read_self_cgroup_memory_bytes( cgroup ) )
        {
            return false;
        }
        out_bytes = std::max( rss, cgroup );
        return true;
    }

    inline bool call_effective_memory_reader( const MemoryBytesReaderFn fn,
                                              const void* const ctx,
                                              uint64_t& out_bytes ) noexcept
    {
        return ( fn != nullptr ) ? fn( out_bytes, ctx ) : read_effective_memory_bytes( out_bytes );
    }

    inline core::ThermalSample read_soc_thermal_sample() noexcept
    {
        core::ThermalSample sample {};
        sample.ts_mono_ns = static_cast<uint64_t>( steady_now_us() ) * 1000uLL;
        constexpr uint32_t max_zones = 12u;
        constexpr std::string_view prefix = "/sys/class/thermal/thermal_zone";
        for ( uint32_t z = 0u; z < max_zones; ++z )
        {
            std::array<char, 64> tpath {};
            std::array<char, 64> vpath {};
            std::copy_n( prefix.data(), prefix.size(), tpath.data() );
            const auto conv = std::to_chars( tpath.data() + prefix.size(), tpath.data() + 48u, z );
            if ( conv.ec != std::errc {} )
            {
                continue;
            }
            const auto base_len = static_cast<std::size_t>( conv.ptr - tpath.data() );
            std::copy_n( tpath.data(), base_len, vpath.data() );
            std::copy_n( "/type", 6u, tpath.data() + base_len );
            std::copy_n( "/temp", 6u, vpath.data() + base_len );
            std::array<char, 64> tbuf {};
            std::array<char, 32> vbuf {};
            const std::size_t tn = detail::read_small_posix_file( tpath.data(), tbuf.data(), tbuf.size() );
            const std::size_t vn = detail::read_small_posix_file( vpath.data(), vbuf.data(), vbuf.size() );
            if ( ( tn == 0u ) || ( vn == 0u ) )
            {
                continue;
            }
            uint64_t mc = 0uLL;
            if ( !parse_u64_strict( detail::trim_trailing_ws( std::string_view( vbuf.data(), vn ) ), mc ) )
            {
                continue;
            }
            const std::string_view ztype( tbuf.data(), tn );
            const float c = static_cast<float>( mc ) * 0.001f;
            if ( ( ztype.find( "soc" ) != std::string_view::npos ) || ( ztype.find( "bigcore" ) != std::string_view::npos ) )
            {
                sample.soc_c = std::max( sample.soc_c, c );
            }
            if ( ztype.find( "gpu" ) != std::string_view::npos )
            {
                sample.gpu_c = std::max( sample.gpu_c, c );
            }
            if ( ztype.find( "npu" ) != std::string_view::npos )
            {
                sample.npu_c = std::max( sample.npu_c, c );
            }
        }
        return sample;
    }

    inline void build_sensory_drive( const TrainingConfig& cfg,
                                     const uint32_t active_neurons,
                                     const uint32_t step_idx,
                                     std::vector<uint16_t>& indices,
                                     std::vector<float>& currents )
    {
        indices.clear();
        currents.clear();
        const uint32_t slot = step_idx % cfg.pulse_period_steps;
        if ( slot >= cfg.pulse_active_steps )
        {
            return;
        }
        const uint32_t phase_off = ( step_idx / cfg.pulse_period_steps ) % cfg.pulse_subset_stride;
        const float bias_na = static_cast<float>( cfg.bias_current_na );
        for ( uint32_t n = phase_off; n < active_neurons; n += cfg.pulse_subset_stride )
        {
            if ( ( n >= biocore::kBgMotorSliceBegin ) && ( n < biocore::kBgMotorSliceEnd ) )
            {
                continue;
            }
            indices.push_back( static_cast<uint16_t>( n ) );
            currents.push_back( bias_na );
        }
    }

    struct SessionWindowCtx
    {
        FiringRateGovernor governor;
        core::ThermalPolicy thermal_policy = core::ThermalPolicy( core::ThermalPolicyConfig {} );
        std::vector<double> win_lat_ms;
        uint64_t win_spikes = 0uLL;
        uint32_t win_steps = 0u;
    };

    inline AbortReason evaluate_window_and_abort( const TrainingConfig& cfg,
                                                  const biocore::CpuNeonFp64Backend& backend,
                                                  const biocore::BioEngine& engine,
                                                  const biocore::FastStepMetrics& metrics,
                                                  SessionWindowCtx& wctx,
                                                  TrainingSummary& out_summary ) noexcept
    {
        const uint32_t n_act = backend.active_neurons();
        if ( ( wctx.win_steps == 0u ) || ( n_act == 0u ) )
        {
            return AbortReason::NanOrInvariant;
        }
        const double win_sec = ( static_cast<double>( wctx.win_steps ) * static_cast<double>( cfg.fused_k ) * cfg.dt_ms ) * 1.0e-3;
        const double rate_hz = static_cast<double>( wctx.win_spikes ) / ( static_cast<double>( n_act ) * win_sec );
        (void) wctx.governor.observe_window( rate_hz, win_sec, 0u );

        const double win_jitter = compute_jitter_p99_minus_p50_inplace( wctx.win_lat_ms );
        const double sat_frac = compute_saturated_synapse_fraction( backend );
        out_summary.saturated_fraction = std::max( out_summary.saturated_fraction, sat_frac );
        uint64_t rss = 0uLL;
        if ( !call_effective_memory_reader( cfg.memory_reader, cfg.memory_reader_ctx, rss ) )
        {
            return AbortReason::RssLimit;
        }
        const core::ThermalAction tact = wctx.thermal_policy.update( read_soc_thermal_sample() );
        const HardAbortSample sample { ( metrics.nan_inf_detected != 0u ) || engine.faulted(),
                                       !engine.faulted(),
                                       metrics.ion_drift_max,
                                       wctx.governor.zero_hz_sec(),
                                       wctx.governor.high_hz_sec(),
                                       sat_frac,
                                       static_cast<uint64_t>( metrics.w_hot_bytes ),
                                       win_jitter,
                                       tact.level,
                                       rss };
        wctx.win_spikes = 0uLL;
        wctx.win_steps = 0u;
        wctx.win_lat_ms.clear();
        return evaluate_hard_abort( sample, cfg );
    }

    inline void sleep_progress_post_step_cb( const void* const ctx_void ) noexcept
    {
        invoke_post_step_hook( static_cast<const TrialStepHook*>( ctx_void ) );
    }

    inline Status poll_phase0_post_loop_guard( const TrialStepHook* const step_hook,
                                               biocore::CpuNeonFp64Backend& backend,
                                               const std::vector<uint8_t>& backup_bytes,
                                               const uint64_t base_generation_id,
                                               core::AuditLog* const audit_log,
                                               TrainingSummary& out_summary,
                                               const char* const stop_msg )
    {
        if ( invoke_step_stop_hook( step_hook ) )
        {
            out_summary.signal_stopped = true;
            return make_status( Errc::Lost, stop_msg );
        }
        uint32_t guard_reason = 0u;
        const TrialGuardAction gact = invoke_pre_step_guard_hook( step_hook, guard_reason );
        if ( gact == TrialGuardAction::SignalStop )
        {
            out_summary.signal_stopped = true;
            return make_status( Errc::Lost, stop_msg );
        }
        if ( gact == TrialGuardAction::HoldAbort )
        {
            out_summary.abort_reason = AbortReason::GuardSafeHold;
            out_summary.rolled_back = execute_hard_abort_rollback(
                backend, backup_bytes, base_generation_id, AbortReason::GuardSafeHold, audit_log ).ok();
            return make_status( Errc::BlowUpDetected, abort_reason_name( AbortReason::GuardSafeHold ) );
        }
        return {};
    }

    inline Status run_post_sensory_sleep( const TrainingConfig& cfg,
                                          biocore::BioEngine& engine,
                                          biocore::CpuNeonFp64Backend& backend,
                                          const std::vector<uint8_t>& backup_bytes,
                                          const uint64_t base_generation_id,
                                          core::AuditLog* const audit_log,
                                          TrainingSummary& out_summary,
                                          const TrialStepHook* const step_hook = nullptr )
    {
        for ( uint32_t sc = 0u; sc < cfg.run_sleep_cycles; ++sc )
        {
            const Status pre_g = poll_phase0_post_loop_guard(
                step_hook, backend, backup_bytes, base_generation_id, audit_log, out_summary,
                "signal stop before Phase 0 sleep" );
            if ( !pre_g.ok() )
            {
                return pre_g;
            }
            invoke_post_step_hook( step_hook );
            const Status slst = engine.run_sleep_consolidation( nullptr, nullptr, &sleep_progress_post_step_cb, step_hook );
            if ( !slst.ok() )
            {
                out_summary.abort_reason = AbortReason::NanOrInvariant;
                out_summary.rolled_back = execute_hard_abort_rollback( backend, backup_bytes, base_generation_id,
                                                                       out_summary.abort_reason, audit_log ).ok();
                return slst;
            }
            ++out_summary.sleep_cycles_completed;
            invoke_post_step_hook( step_hook );
            const Status post_g = poll_phase0_post_loop_guard(
                step_hook, backend, backup_bytes, base_generation_id, audit_log, out_summary,
                "signal stop during Phase 0 sleep" );
            if ( !post_g.ok() )
            {
                return post_g;
            }
        }
        if ( !verify_grn_matrix_bounds( backend ) )
        {
            out_summary.abort_reason = AbortReason::NanOrInvariant;
            out_summary.rolled_back = execute_hard_abort_rollback( backend, backup_bytes, base_generation_id,
                                                                   out_summary.abort_reason, audit_log ).ok();
            return make_status( Errc::Invalid, "GRN matrix bounds check failed" );
        }
        const double post_sleep_drift = backend.compute_live_ion_drift_max();
        if ( std::isfinite( post_sleep_drift ) )
        {
            out_summary.max_ion_drift = std::max( out_summary.max_ion_drift, post_sleep_drift );
        }
        if ( !std::isfinite( post_sleep_drift ) || ( post_sleep_drift > cfg.ion_drift_limit ) )
        {
            out_summary.abort_reason = std::isfinite( post_sleep_drift ) ? AbortReason::IonDrift : AbortReason::NanOrInvariant;
            out_summary.rolled_back = execute_hard_abort_rollback( backend, backup_bytes, base_generation_id,
                                                                   out_summary.abort_reason, audit_log ).ok();
            return make_status( Errc::BlowUpDetected, abort_reason_name( out_summary.abort_reason ) );
        }
        invoke_post_step_hook( step_hook );
        return poll_phase0_post_loop_guard(
            step_hook, backend, backup_bytes, base_generation_id, audit_log, out_summary,
            "signal stop after Phase 0 sleep" );
    }

    inline Status export_bion_v15_checked( const biocore::CpuNeonFp64Backend& backend,
                                           const double ion_drift_limit,
                                           const uint64_t next_gen,
                                           const uint64_t now_ns,
                                           std::vector<uint8_t>& out_bytes )
    {
        out_bytes.clear();
        if ( !std::isfinite( ion_drift_limit ) || ( ion_drift_limit <= 0.0 ) || ( ion_drift_limit > kHardIonDriftCeiling ) )
        {
            return make_status( Errc::Invalid, "export refused: invalid ion_drift_limit" );
        }
        const double live_drift = backend.compute_live_ion_drift_max();
        if ( !std::isfinite( live_drift ) || ( live_drift > ion_drift_limit ) )
        {
            return make_status( Errc::BlowUpDetected, "export refused: post-sleep ion_drift_max exceeds limit" );
        }
        return backend.export_bion_v15( next_gen, now_ns, out_bytes );
    }

    inline bool verify_post_session_gates( const TrainingConfig& cfg,
                                           const biocore::CpuNeonFp64Backend& backend,
                                           const std::vector<double>& initial_w_late,
                                           const double mean_rate_hz ) noexcept
    {
        if ( !backend.motor_slice_locked() )
        {
            return false;
        }
        if ( !std::isfinite( mean_rate_hz ) || ( mean_rate_hz < cfg.target_min_hz ) || ( mean_rate_hz > cfg.target_max_hz ) )
        {
            return false;
        }
        if ( ( cfg.phase == 0u ) && !std::equal( initial_w_late.begin(), initial_w_late.end(), backend.w_late_view().begin() ) )
        {
            return false;
        }
        return true;
    }

    inline Status run_training_step( const TrainingConfig& cfg,
                                     const uint32_t step,
                                     const uint32_t total_steps,
                                     biocore::BioEngine& engine,
                                     const biocore::CpuNeonFp64Backend& backend,
                                     SessionWindowCtx& wctx,
                                     std::vector<uint16_t>& stim_idx,
                                     std::vector<float>& stim_cur,
                                     std::vector<double>& step_lat_ms,
                                     const TrialStepHook* const step_hook,
                                     TrainingSummary& out_summary,
                                     AbortReason& out_abort )
    {
        out_abort = AbortReason::None;
        build_sensory_drive( cfg, backend.active_neurons(), step, stim_idx, stim_cur );
        const biocore::SensorySpikeBatch batch { stim_idx.empty() ? nullptr : stim_idx.data(), stim_idx.size(),
                                                 stim_cur.empty() ? nullptr : stim_cur.data(), stim_cur.size() };
        const biocore::FastStepConfig scfg { cfg.dt_ms, cfg.fused_k, 0.0f, 0u, 0u, { 0u, 0u } };
        biocore::FastStepMetrics metrics {};
        const auto t0 = PerfClock::now();
        const Status sst = engine.step_fused( scfg, batch, metrics );
        const double wall_ms = ( cfg.step_duration_ms_fn != nullptr )
                                   ? cfg.step_duration_ms_fn( step, cfg.step_duration_ms_ctx )
                                   : ms_since( t0 );
        step_lat_ms.push_back( wall_ms );
        wctx.win_lat_ms.push_back( wall_ms );
        if ( !sst.ok() )
        {
            out_abort = AbortReason::NanOrInvariant;
            return sst;
        }
        out_summary.ticks_executed += static_cast<uint64_t>( cfg.fused_k );
        out_summary.total_spikes += static_cast<uint64_t>( metrics.spike_count );
        out_summary.max_ion_drift = std::max( out_summary.max_ion_drift, metrics.ion_drift_max );
        out_summary.max_w_hot_bytes = std::max( out_summary.max_w_hot_bytes, static_cast<uint64_t>( metrics.w_hot_bytes ) );
        wctx.win_spikes += static_cast<uint64_t>( metrics.spike_count );
        ++wctx.win_steps;
        if ( ( step_hook != nullptr ) && ( step_hook->on_step != nullptr ) )
        {
            const TrialStepTelemetry obs {
                static_cast<double>( cfg.fused_k ) * cfg.dt_ms,
                wall_ms,
                metrics.ion_drift_max,
                0.0f,
                metrics.spike_count,
                backend.active_neurons(),
                0u,
                step,
                backend.last_invariant_telemetry().flags,
                static_cast<uint64_t>( metrics.w_hot_bytes ),
                !stim_idx.empty(),
                false,
                false,
            };
            step_hook->on_step( obs, step_hook->mutable_ctx );
        }
        if ( ( metrics.nan_inf_detected != 0u ) || engine.faulted() || ( metrics.ion_drift_max > cfg.ion_drift_limit ) )
        {
            out_abort = ( metrics.ion_drift_max > cfg.ion_drift_limit ) ? AbortReason::IonDrift : AbortReason::NanOrInvariant;
            return make_status( Errc::BlowUpDetected, abort_reason_name( out_abort ) );
        }
        if ( ( wctx.win_steps >= cfg.window_steps ) || ( ( step + 1u ) == total_steps ) )
        {
            out_abort = evaluate_window_and_abort( cfg, backend, engine, metrics, wctx, out_summary );
            if ( out_abort != AbortReason::None )
            {
                return make_status( Errc::BlowUpDetected, abort_reason_name( out_abort ) );
            }
        }
        return {};
    }

    inline Status run_phase0_step_loop( const TrainingConfig& cfg,
                                        biocore::BioEngine& engine,
                                        biocore::CpuNeonFp64Backend& backend,
                                        const std::vector<uint8_t>& backup_bytes,
                                        const uint64_t base_generation_id,
                                        core::AuditLog* const audit_log,
                                        const TrialStepHook* const step_hook,
                                        TrainingSummary& out_summary )
    {
        const uint32_t n_act = backend.active_neurons();
        const uint32_t total_steps = cfg.target_ticks / cfg.fused_k;
        std::vector<double> step_lat_ms;
        step_lat_ms.reserve( total_steps );
        std::vector<uint16_t> stim_idx;
        std::vector<float> stim_cur;
        stim_idx.reserve( n_act );
        stim_cur.reserve( n_act );
        SessionWindowCtx wctx { FiringRateGovernor( cfg.min_hz, cfg.max_hz ),
                                core::ThermalPolicy( core::ThermalPolicyConfig {} ), {}, 0uLL, 0u };
        wctx.win_lat_ms.reserve( cfg.window_steps );

        for ( uint32_t step = 0u; step < total_steps; ++step )
        {
            if ( invoke_step_stop_hook( step_hook ) )
            {
                out_summary.signal_stopped = true;
                return make_status( Errc::Lost, "signal stop" );
            }
            uint32_t guard_reason = 0u;
            const TrialGuardAction gact = invoke_pre_step_guard_hook( step_hook, guard_reason );
            if ( gact == TrialGuardAction::SignalStop )
            {
                out_summary.signal_stopped = true;
                return make_status( Errc::Lost, "signal stop" );
            }
            if ( gact == TrialGuardAction::HoldAbort )
            {
                out_summary.abort_reason = AbortReason::GuardSafeHold;
                out_summary.governor_gate_blocks = wctx.governor.gate_blocks();
                out_summary.rolled_back = execute_hard_abort_rollback(
                    backend, backup_bytes, base_generation_id, AbortReason::GuardSafeHold, audit_log ).ok();
                return make_status( Errc::BlowUpDetected, abort_reason_name( AbortReason::GuardSafeHold ) );
            }
            AbortReason ar = AbortReason::None;
            const Status sst = run_training_step( cfg, step, total_steps, engine, backend, wctx,
                                                  stim_idx, stim_cur, step_lat_ms, step_hook, out_summary, ar );
            if ( !sst.ok() )
            {
                out_summary.abort_reason = ar;
                out_summary.governor_gate_blocks = wctx.governor.gate_blocks();
                out_summary.rolled_back =
                    execute_hard_abort_rollback( backend, backup_bytes, base_generation_id, ar, audit_log ).ok();
                return sst;
            }
        }
        if ( invoke_step_stop_hook( step_hook ) )
        {
            out_summary.signal_stopped = true;
            return make_status( Errc::Lost, "signal stop" );
        }
        out_summary.rt_p99_jitter_ms = compute_jitter_p99_minus_p50_inplace( step_lat_ms );
        const double total_sim_sec = ( static_cast<double>( out_summary.ticks_executed ) * cfg.dt_ms ) * 1.0e-3;
        out_summary.mean_rate_hz = static_cast<double>( out_summary.total_spikes ) / ( static_cast<double>( n_act ) * total_sim_sec );
        out_summary.governor_gate_blocks = wctx.governor.gate_blocks();
        return {};
    }

    // Runs a deterministic Phase 0 homeostasis session (Phases 1 and 2 require a Lesson via run_lesson_harness_session).
    // Never writes A/B slots; on abort/rollback, restores from an in-memory snapshot.
    inline Status run_training_session( const TrainingConfig& cfg,
                                        biocore::CpuNeonFp64Backend& backend,
                                        core::AuditLog* const audit_log,
                                        TrainingSummary& out_summary,
                                        const uint64_t base_generation_id = 0uLL,
                                        const TrialStepHook* const step_hook = nullptr )
    {
        out_summary = {};
        const Status vst = validate_training_config( cfg );
        if ( !vst.ok() )
        {
            return vst;
        }
        if ( cfg.phase != 0u )
        {
            return make_status( Errc::Invalid, "Phases 1 and 2 require a lesson and mode" );
        }
        if ( !is_deterministic_production_backend( backend ) )
        {
            return make_status( Errc::Invalid, "training requires deterministic production state" );
        }
        const uint32_t n_act = backend.active_neurons();
        std::vector<uint8_t> backup_bytes;
        const Status bst = backend.export_bion_v15( base_generation_id, 0uLL, backup_bytes );
        if ( !bst.ok() )
        {
            return bst;
        }
        const std::vector<double> initial_w_late = backend.w_late_view();

        biocore::BioEngine engine;
        const Status est = engine.init( backend, static_cast<uint16_t>( n_act ),
                                        static_cast<uint16_t>( backend.active_compartments() ),
                                        static_cast<uint16_t>( backend.active_synapses() ) );
        if ( !est.ok() )
        {
            return est;
        }
        engine.set_audit_log( audit_log );

        const Status lst =
            run_phase0_step_loop( cfg, engine, backend, backup_bytes, base_generation_id, audit_log, step_hook, out_summary );
        if ( !lst.ok() )
        {
            return lst;
        }
        invoke_post_step_hook( step_hook );
        if ( !verify_post_session_gates( cfg, backend, initial_w_late, out_summary.mean_rate_hz ) )
        {
            out_summary.abort_reason = AbortReason::AcceptanceGate;
            out_summary.rolled_back = execute_hard_abort_rollback( backend, backup_bytes, base_generation_id,
                                                                   AbortReason::AcceptanceGate, audit_log ).ok();
            return make_status( Errc::BlowUpDetected, abort_reason_name( AbortReason::AcceptanceGate ) );
        }
        invoke_post_step_hook( step_hook );
        const Status post_gate_g = poll_phase0_post_loop_guard(
            step_hook, backend, backup_bytes, base_generation_id, audit_log, out_summary, "signal stop" );
        if ( !post_gate_g.ok() )
        {
            return post_gate_g;
        }
        return run_post_sensory_sleep( cfg, engine, backend, backup_bytes, base_generation_id, audit_log, out_summary, step_hook );
    }
}  // namespace training
