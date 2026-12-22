// SPDX-License-Identifier: MIT
// tools/training_harness_lib.hpp
// Reusable Phase 0 (homeostasis), Phase 1 (retina DA-STDP), and Phase 2 (CuratorVoice + BG)
// training core, INI parser, FiringRateGovernor, Hard Abort matrix, and A/B pinned-slot rollback.
#pragma once

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/basal_ganglia.hpp"
#include "biocore/bio_engine.hpp"
#include "biocore/bion_ab_writer.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/curator_voice.hpp"
#include "biocore/retina_temporal_diff.hpp"
#include "biocore/retina_y8.hpp"
#include "core/audit_log.hpp"
#include "core/bion_format.hpp"
#include "core/file_io.hpp"
#include "core/perf_clock.hpp"
#include "core/status.hpp"
#include "core/thermal_policy.hpp"
#include "ini.h"

namespace training
{
    inline constexpr double kHardIonDriftCeiling = 1.0e-9;
    inline constexpr uint64_t kHardWHotCeilingBytes = 786432uLL;
    inline constexpr double kHardZeroHzAbortSecCeiling = 10.0;
    inline constexpr double kHardHighHzAbortSecCeiling = 5.0;
    inline constexpr double kHardSatFracCeiling = 0.10;
    inline constexpr double kHardRtJitterCeilingMs = 2.0;
    inline constexpr uint32_t kHardThermalAbortLevel = 3u;
    inline constexpr uint64_t kHardRssCeilingBytes = 2736783360uLL;  // 2610 MiB (< MemoryMax=2800M)
    inline constexpr double kSynapseWeightMin = 0.0;
    inline constexpr double kSynapseWeightMax = 4.0;
    inline constexpr double kSynapseSatLow = 0.02;
    inline constexpr double kSynapseSatHigh = 3.8;
    inline constexpr uint64_t kMaxBionFileBytes = 64uLL * 1024uLL * 1024uLL;
    inline constexpr std::size_t kMaxIniFileBytes = 65536u;
    inline constexpr uint32_t kPhase1FrameWidth = 160u;
    inline constexpr uint32_t kPhase1FrameHeight = 120u;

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
        double zero_hz_abort_sec = kHardZeroHzAbortSecCeiling;
        double high_hz_abort_sec = kHardHighHzAbortSecCeiling;
        double max_saturated_fraction = kHardSatFracCeiling;
        uint64_t w_hot_limit_bytes = kHardWHotCeilingBytes;
        double rt_p99_jitter_limit_ms = kHardRtJitterCeilingMs;
        uint32_t thermal_abort_level = kHardThermalAbortLevel;
        uint64_t rss_limit_bytes = kHardRssCeilingBytes;
    };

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
        uint32_t curator_initiations = 0u;
        uint32_t curator_ignored = 0u;
        uint32_t curator_replies = 0u;
        uint32_t curator_gate_blocks = 0u;
        uint32_t bg_updates = 0u;
        uint32_t bg_conflict_brakes = 0u;
        AbortReason abort_reason = AbortReason::None;
        bool rolled_back = false;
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

    inline Status validate_training_config( const TrainingConfig& c ) noexcept
    {
        if ( ( c.phase > 2u ) || ( c.target_ticks == 0u ) || ( c.fused_k == 0u ) || ( c.fused_k > 64u ) )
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
        return {};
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

    inline double compute_jitter_p99_minus_p50_inplace( std::vector<double>& samples ) noexcept
    {
        if ( samples.empty() )
        {
            return 0.0;
        }
        std::sort( samples.begin(), samples.end() );
        const std::size_t n = samples.size();
        const std::size_t i50 = ( ( n - 1u ) * 50u ) / 100u;
        const std::size_t i99 = ( ( n - 1u ) * 99u ) / 100u;
        return std::max( 0.0, samples[i99] - samples[i50] );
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

    inline float clamp_zero_mean_da_delta( const double raw_da, const double clamp_abs ) noexcept
    {
        if ( !std::isfinite( raw_da ) || !std::isfinite( clamp_abs ) || ( clamp_abs <= 0.0 ) )
        {
            return 0.0f;
        }
        const double lim = std::min( clamp_abs, biocore::kDaDeltaClampAbs );
        return static_cast<float>( std::clamp( raw_da, -lim, lim ) );
    }

    inline std::string slot_file_path( const std::string& state_dir, const biocore::BionSlotId slot )
    {
        const char* const fname = ( slot == biocore::BionSlotId::SlotA ) ? "slot_A.bion" : "slot_B.bion";
        if ( state_dir.empty() )
        {
            return fname;
        }
        if ( state_dir.back() == '/' )
        {
            return state_dir + fname;
        }
        return state_dir + "/" + fname;
    }

    inline Status execute_hard_abort_rollback( biocore::CpuNeonFp64Backend& backend,
                                               const biocore::BionAbWriter& writer,
                                               const std::string& state_dir,
                                               const AbortReason reason,
                                               core::AuditLog* const audit_log )
    {
        if ( audit_log != nullptr )
        {
            const uint64_t ts_ns = static_cast<uint64_t>( steady_now_us() ) * 1000uLL;
            audit_log->record( core::AuditEventKind::InvariantAbort,
                               ts_ns,
                               static_cast<uint64_t>( reason ),
                               writer.active_generation_id(),
                               0LL,
                               static_cast<uint32_t>( writer.pinned_backup_slot() ) );
        }
        const biocore::BionSlotId pinned = writer.pinned_backup_slot();
        if ( pinned == biocore::BionSlotId::None )
        {
            return make_status( Errc::Failed, "rollback failed: no pinned_backup_slot_" );
        }
        const std::string path = slot_file_path( state_dir, pinned );
        std::vector<uint8_t> backup_bytes;
        const Status rst = core::read_file_bytes( path, backup_bytes, bion::kHeaderBytes, kMaxBionFileBytes );
        if ( !rst.ok() )
        {
            return rst;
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
            const ssize_t n = ::read( fd, buf, cap - 1u );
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

    struct Phase1RetinaCtx
    {
        bool enabled = false;
        biocore::RetinaGeometry geo {};
        biocore::RetinaTemporalDiff diff {};
        std::vector<uint8_t> frame;
        std::array<float, biocore::kRetinaTemporalMaxNeurons> cur {};
    };

    inline Status init_phase1_retina_ctx( const TrainingConfig& cfg,
                                          const uint32_t active_neurons,
                                          Phase1RetinaCtx& ctx )
    {
        ctx.enabled = false;
        if ( ( cfg.phase != 1u ) && ( cfg.phase != 2u ) )
        {
            return {};
        }
        const Status gst = biocore::make_retina_geometry( kPhase1FrameWidth, kPhase1FrameHeight, kPhase1FrameWidth,
                                                          active_neurons, ctx.geo );
        if ( !gst.ok() || !ctx.geo.enabled )
        {
            return make_status( Errc::Invalid, "Phase 1 retina geometry initialization failed" );
        }
        const biocore::RetinaTemporalDiffConfig dcfg { cfg.retina_bg_alpha, cfg.retina_noise_floor_na, cfg.retina_diff_gain };
        const Status ist = ctx.diff.init( active_neurons, dcfg );
        if ( !ist.ok() )
        {
            return ist;
        }
        ctx.frame.assign( static_cast<std::size_t>( kPhase1FrameWidth ) * kPhase1FrameHeight, 16u );

        // Dark-frame + 50 Hz EU mains flicker preflight gate at 30 FPS (120 deg/frame).
        constexpr uint32_t preflight_frames = 12u;
        constexpr double two_pi_over_three = 2.0943951023931953;
        for ( uint32_t f = 0u; f < preflight_frames; ++f )
        {
            const double wave = 16.0 + ( 8.0 * std::sin( two_pi_over_three * static_cast<double>( f ) ) );
            const auto pix = static_cast<uint8_t>( std::clamp( std::lround( wave ), 0L, 255L ) );
            std::fill( ctx.frame.begin(), ctx.frame.end(), pix );
            const Status pst = ctx.diff.process_frame( ctx.frame.data(), ctx.geo, active_neurons, ctx.cur.data() );
            if ( !pst.ok() )
            {
                return pst;
            }
            for ( uint32_t n = 0u; n < active_neurons; ++n )
            {
                if ( ( n >= biocore::kBgMotorSliceBegin ) && ( n < biocore::kBgMotorSliceEnd ) && ( ctx.cur[n] != 0.0f ) )
                {
                    return make_status( Errc::Invalid, "Phase 1 preflight: motor slice non-zero" );
                }
                if ( ctx.cur[n] > cfg.dark_frame_max_na )
                {
                    return make_status( Errc::Invalid, "Phase 1 preflight: dark/50Hz current exceeded limit" );
                }
            }
        }
        ctx.diff.reset_history();
        std::fill( ctx.frame.begin(), ctx.frame.end(), 16u );
        for ( uint32_t f = 0u; f < biocore::kRetinaNotchWindowFrames; ++f )
        {
            const Status sst = ctx.diff.process_frame( ctx.frame.data(), ctx.geo, active_neurons, ctx.cur.data() );
            if ( !sst.ok() )
            {
                return sst;
            }
        }
        ctx.enabled = true;
        return {};
    }

    inline void build_sensory_drive( const TrainingConfig& cfg,
                                     const uint32_t active_neurons,
                                     const uint32_t step_idx,
                                     Phase1RetinaCtx& p1_ctx,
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
        if ( p1_ctx.enabled )
        {
            const uint8_t bright = ( ( slot & 1u ) == 0u ) ? 220u : 200u;
            std::fill( p1_ctx.frame.begin(), p1_ctx.frame.end(), bright );
            (void) p1_ctx.diff.process_frame( p1_ctx.frame.data(), p1_ctx.geo, active_neurons, p1_ctx.cur.data() );
        }
        const float bias_na = static_cast<float>( cfg.bias_current_na );
        for ( uint32_t n = phase_off; n < active_neurons; n += cfg.pulse_subset_stride )
        {
            if ( ( n >= biocore::kBgMotorSliceBegin ) && ( n < biocore::kBgMotorSliceEnd ) )
            {
                continue;
            }
            const float retina_na = p1_ctx.enabled ? p1_ctx.cur[n] : 0.0f;
            indices.push_back( static_cast<uint16_t>( n ) );
            currents.push_back( bias_na + retina_na );
        }
    }

    struct SessionWindowCtx
    {
        FiringRateGovernor governor;
        core::ThermalPolicy thermal_policy = core::ThermalPolicy( core::ThermalPolicyConfig {} );
        std::vector<double> win_lat_ms;
        uint64_t win_spikes = 0uLL;
        uint32_t win_steps = 0u;
        uint64_t da_pulse_idx = 0uLL;
        uint8_t cur_gate = 0u;
        uint64_t curator_sim_now_ns = 100uLL * biocore::kNsPerSec;
        uint32_t target_gen_id = 0u;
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
        const uint8_t req_gate = ( cfg.phase == 0u ) ? uint8_t { 0u } : cfg.da_stdp_gate;
        wctx.cur_gate = wctx.governor.observe_window( rate_hz, win_sec, req_gate );

        const double win_jitter = compute_jitter_p99_minus_p50_inplace( wctx.win_lat_ms );
        const double sat_frac = compute_saturated_synapse_fraction( backend );
        out_summary.saturated_fraction = std::max( out_summary.saturated_fraction, sat_frac );
        uint64_t rss = 0uLL;
        (void) read_process_rss_bytes( rss );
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

    inline float compute_step_da_delta( const TrainingConfig& cfg, SessionWindowCtx& wctx ) noexcept
    {
        if ( ( cfg.phase == 0u ) || ( wctx.cur_gate == 0u ) )
        {
            return 0.0f;
        }
        const double raw_da = ( ( wctx.da_pulse_idx & 1uLL ) == 0uLL ) ? cfg.da_delta_clamp_abs : -cfg.da_delta_clamp_abs;
        ++wctx.da_pulse_idx;
        return clamp_zero_mean_da_delta( raw_da, cfg.da_delta_clamp_abs );
    }

    // Single-threaded Phase 2 curator & BG step (on BlowUpDetected, run_training_session rolls back from pinned slot).
    inline Status step_phase2_curator_bg( const TrainingConfig& cfg,
                                          const uint32_t step,
                                          biocore::CpuNeonFp64Backend& backend,
                                          SessionWindowCtx& wctx,
                                          TrainingSummary& out_summary ) noexcept
    {
        if ( cfg.phase != 2u )
        {
            return {};
        }
        if ( ( cfg.pulse_period_steps == 0u ) || ( cfg.fused_k == 0u ) )
        {
            return make_status( Errc::Invalid, "Phase 2 cadence requires non-zero pulse_period_steps and fused_k" );
        }
        const uint32_t cadence = std::max<uint32_t>( 1u, cfg.pulse_period_steps / 5u );
        if ( ( step % cadence ) != 0u )
        {
            return {};
        }
        const uint32_t cycle = step / cadence;
        const uint32_t slot = cycle % 3u;
        const uint64_t advance_ns =
            ( slot == 1u ) ? ( 60uLL * biocore::kNsPerSec )
                           : ( biocore::kCuratorBackoffStageNs[1] + ( 60uLL * biocore::kNsPerSec ) );
        wctx.curator_sim_now_ns += advance_ns;

        const biocore::CuratorVoiceConfig& ccfg = backend.curator().config();
        const biocore::NeuromodulatorState& mods = backend.neuromodulators();
        biocore::CuratorInputs in {};
        in.now_ns = wctx.curator_sim_now_ns;
        in.person_present = true;
        in.wants_proactive_speak = true;
        in.is_curiosity_candidate = ( cycle == 0u );
        in.vad_silence_ns = ccfg.min_vad_silence_ns;
        in.person_absence_before_return_ns = ccfg.min_return_absence_ns;
        in.da_level = mods.da;
        in.ne_level = mods.ne;
        in.sht_level = mods.sht;
        in.gen_id = wctx.target_gen_id;

        const ipc::CuratorDirectivePayload dir = backend.curator().evaluate( in, 0.5 );
        if ( dir.directive == static_cast<uint8_t>( ipc::ActionDirective::SpeakInitiate ) )
        {
            ++out_summary.curator_initiations;
            if ( slot == 0u )
            {
                backend.curator().on_proactive_ignored();
                ++out_summary.curator_ignored;
            }
            else
            {
                backend.curator().on_human_replied();
                ++out_summary.curator_replies;
            }
        }
        else
        {
            ++out_summary.curator_gate_blocks;
        }

        // Per-channel BG credit assignment: build contention across channels 0 & 1 to exercise the STN-GPe brake,
        // then cool down while leaving channels 2..4 untouched (zero cross-channel lock-in).
        const std::size_t ch = static_cast<std::size_t>( cycle % 2u );
        const double received = ( ( cycle % 20u ) < 18u ) ? 1.0 : 0.0;
        const double expected = ( ( cycle % 20u ) < 18u ) ? 0.0 : 0.5;
        biocore::bg_update_channel( backend.bg_state(), ch, biocore::compute_rpe( expected, received ) );
        ++out_summary.bg_updates;
        const auto pre_action = biocore::select_action( backend.bg_state() );
        biocore::apply_stn_gpe_conflict_brake( backend.bg_state() );
        const auto post_action = biocore::select_action( backend.bg_state() );
        if ( ( pre_action != core::BgActionDirective::kQuietWatch ) &&
             ( post_action == core::BgActionDirective::kQuietWatch ) )
        {
            ++out_summary.bg_conflict_brakes;
        }

        if ( !verify_curator_state_bounds( backend.curator() ) || !verify_bg_state_bounds( backend.bg_state() ) )
        {
            return make_status( Errc::BlowUpDetected, "Phase 2 curator/BG state bounds violated" );
        }
        return {};
    }

    inline Status run_post_sensory_sleep( const TrainingConfig& cfg,
                                          biocore::BioEngine& engine,
                                          biocore::CpuNeonFp64Backend& backend,
                                          const biocore::BionAbWriter& writer,
                                          const std::string& state_dir,
                                          core::AuditLog* const audit_log,
                                          TrainingSummary& out_summary )
    {
        for ( uint32_t sc = 0u; sc < cfg.run_sleep_cycles; ++sc )
        {
            const Status slst = engine.run_sleep_consolidation();
            if ( !slst.ok() )
            {
                out_summary.abort_reason = AbortReason::NanOrInvariant;
                out_summary.rolled_back = execute_hard_abort_rollback( backend, writer, state_dir,
                                                                       out_summary.abort_reason, audit_log ).ok();
                return slst;
            }
            ++out_summary.sleep_cycles_completed;
        }
        if ( !verify_grn_matrix_bounds( backend ) )
        {
            out_summary.abort_reason = AbortReason::NanOrInvariant;
            out_summary.rolled_back = execute_hard_abort_rollback( backend, writer, state_dir,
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
            out_summary.rolled_back = execute_hard_abort_rollback( backend, writer, state_dir,
                                                                   out_summary.abort_reason, audit_log ).ok();
            return make_status( Errc::BlowUpDetected, abort_reason_name( out_summary.abort_reason ) );
        }
        return {};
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
        if ( ( cfg.phase == 2u ) &&
             ( !verify_curator_state_bounds( backend.curator() ) || !verify_bg_state_bounds( backend.bg_state() ) ) )
        {
            return false;
        }
        return true;
    }

    inline Status run_training_step( const TrainingConfig& cfg,
                                     const uint32_t step,
                                     const uint32_t total_steps,
                                     biocore::BioEngine& engine,
                                     biocore::CpuNeonFp64Backend& backend,
                                     Phase1RetinaCtx& p1_ctx,
                                     SessionWindowCtx& wctx,
                                     std::vector<uint16_t>& stim_idx,
                                     std::vector<float>& stim_cur,
                                     std::vector<double>& step_lat_ms,
                                     TrainingSummary& out_summary,
                                     AbortReason& out_abort )
    {
        out_abort = AbortReason::None;
        build_sensory_drive( cfg, backend.active_neurons(), step, p1_ctx, stim_idx, stim_cur );
        const biocore::SensorySpikeBatch batch { stim_idx.empty() ? nullptr : stim_idx.data(), stim_idx.size(),
                                                 stim_cur.empty() ? nullptr : stim_cur.data(), stim_cur.size() };
        const biocore::FastStepConfig scfg { cfg.dt_ms, cfg.fused_k, compute_step_da_delta( cfg, wctx ),
                                             wctx.cur_gate, 0u, { 0u, 0u } };
        biocore::FastStepMetrics metrics {};
        const auto t0 = PerfClock::now();
        const Status sst = engine.step_fused( scfg, batch, metrics );
        const double wall_ms = ms_since( t0 );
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
        if ( ( metrics.nan_inf_detected != 0u ) || engine.faulted() || ( metrics.ion_drift_max > cfg.ion_drift_limit ) )
        {
            out_abort = ( metrics.ion_drift_max > cfg.ion_drift_limit ) ? AbortReason::IonDrift : AbortReason::NanOrInvariant;
            return make_status( Errc::BlowUpDetected, abort_reason_name( out_abort ) );
        }
        const Status p2st = step_phase2_curator_bg( cfg, step, backend, wctx, out_summary );
        if ( !p2st.ok() )
        {
            out_abort = AbortReason::NanOrInvariant;
            return p2st;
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

    // Runs a deterministic Phase 0, 1, or 2 session; on abort/rollback, out_summary holds diagnostic telemetry.
    inline Status run_training_session( const TrainingConfig& cfg,
                                        biocore::CpuNeonFp64Backend& backend,
                                        biocore::BionAbWriter& writer,
                                        const std::string& state_dir,
                                        core::AuditLog* const audit_log,
                                        TrainingSummary& out_summary )
    {
        out_summary = {};
        const Status vst = validate_training_config( cfg );
        if ( !vst.ok() )
        {
            return vst;
        }
        const uint32_t n_act = backend.active_neurons();
        const bool state_ok = backend.initialized() && ( n_act >= 256u ) && ( n_act <= biocore::kBioEngineWorstNeurons ) &&
                              ( backend.active_compartments() <= biocore::kBioEngineWorstComps ) &&
                              ( backend.active_synapses() <= biocore::kBioEngineWorstSynapses ) &&
                              ( backend.rng_state().runtime_stochastic_enabled == 0u ) &&
                              ( writer.active_slot() != biocore::BionSlotId::None );
        if ( !state_ok )
        {
            return make_status( Errc::Invalid, "training requires deterministic production state and active A/B slot" );
        }
        Phase1RetinaCtx p1_ctx {};
        const Status p1st = init_phase1_retina_ctx( cfg, n_act, p1_ctx );
        if ( !p1st.ok() )
        {
            return p1st;
        }
        writer.pin_backup_slot( writer.active_slot() );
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

        const uint32_t total_steps = cfg.target_ticks / cfg.fused_k;
        std::vector<double> step_lat_ms;
        step_lat_ms.reserve( total_steps );
        std::vector<uint16_t> stim_idx;
        std::vector<float> stim_cur;
        stim_idx.reserve( n_act );
        stim_cur.reserve( n_act );
        const uint64_t next_gen = writer.active_generation_id() + 1uLL;
        const uint32_t target_gen = static_cast<uint32_t>( std::min<uint64_t>( next_gen, std::numeric_limits<uint32_t>::max() ) );
        SessionWindowCtx wctx { FiringRateGovernor( cfg.min_hz, cfg.max_hz ),
                                core::ThermalPolicy( core::ThermalPolicyConfig {} ), {}, 0uLL, 0u, 0uLL,
                                ( cfg.phase == 0u ) ? uint8_t { 0u } : cfg.da_stdp_gate,
                                100uLL * biocore::kNsPerSec, target_gen };
        wctx.win_lat_ms.reserve( cfg.window_steps );

        for ( uint32_t step = 0u; step < total_steps; ++step )
        {
            AbortReason ar = AbortReason::None;
            const Status sst = run_training_step( cfg, step, total_steps, engine, backend, p1_ctx, wctx,
                                                  stim_idx, stim_cur, step_lat_ms, out_summary, ar );
            if ( !sst.ok() )
            {
                out_summary.abort_reason = ar;
                out_summary.governor_gate_blocks = wctx.governor.gate_blocks();
                out_summary.rolled_back = execute_hard_abort_rollback( backend, writer, state_dir, ar, audit_log ).ok();
                return sst;
            }
        }
        out_summary.rt_p99_jitter_ms = compute_jitter_p99_minus_p50_inplace( step_lat_ms );
        const double total_sim_sec = ( static_cast<double>( out_summary.ticks_executed ) * cfg.dt_ms ) * 1.0e-3;
        out_summary.mean_rate_hz = static_cast<double>( out_summary.total_spikes ) / ( static_cast<double>( n_act ) * total_sim_sec );
        out_summary.governor_gate_blocks = wctx.governor.gate_blocks();
        if ( !verify_post_session_gates( cfg, backend, initial_w_late, out_summary.mean_rate_hz ) )
        {
            out_summary.abort_reason = AbortReason::AcceptanceGate;
            out_summary.rolled_back = execute_hard_abort_rollback( backend, writer, state_dir,
                                                                   AbortReason::AcceptanceGate, audit_log ).ok();
            return make_status( Errc::BlowUpDetected, abort_reason_name( AbortReason::AcceptanceGate ) );
        }
        return run_post_sensory_sleep( cfg, engine, backend, writer, state_dir, audit_log, out_summary );
    }
}  // namespace training
