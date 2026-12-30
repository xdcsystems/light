// SPDX-License-Identifier: MIT
// include/core/rpe_timescale.hpp
// K-53 Task 2: Wall-clock speech RPE eligibility decay and freshness primitives.
// Separates the 40x speech RPE wall-clock timescale (biocore_time_scale = 0.025) from
// internal SNN eligibility decay constants (kQ24EligDt05 / kQ24EligDt10 stay untouched).
#pragma once

#include <cmath>
#include <cstdint>

namespace light_ai::core
{

inline constexpr uint32_t kQ24One = 16777216u;  // 2^24
// round(exp(-20.0 / 200.0) * 2^24) = round(0.9048374180359595 * 16777216) = 15180653
inline constexpr uint32_t kQ24SpeechRpeEligDt20ms = 15180653u;
inline constexpr uint64_t kVoiceRpeDefaultMaxAgeNs = 250'000'000uLL;  // 250 ms

// Computes wall-clock eligibility decay factor in Q0.24 fixed-point: round(exp(-wall_step_ms / tau_elig_wall_ms) * 2^24).
// Fail-closed: returns 0u for non-finite or non-positive inputs.
inline uint32_t compute_wall_clock_elig_decay_q24( const double wall_step_ms, const double tau_elig_wall_ms ) noexcept
{
    if ( !std::isfinite( wall_step_ms ) || !std::isfinite( tau_elig_wall_ms ) )
        return 0u;
    if ( wall_step_ms <= 0.0 || tau_elig_wall_ms <= 0.0 )
        return 0u;

    const double decayed = std::exp( -wall_step_ms / tau_elig_wall_ms );
    if ( !std::isfinite( decayed ) || decayed <= 0.0 )
        return 0u;

    const double scaled = std::round( decayed * static_cast<double>( kQ24One ) );
    if ( !std::isfinite( scaled ) || scaled <= 0.0 )
        return 0u;
    if ( scaled >= static_cast<double>( kQ24One ) )
        return kQ24One;
    return static_cast<uint32_t>( scaled );
}

// Checks whether a speech RPE feedback timestamp is fresh within [0, max_age_ns].
// Contract: fb_ts_mono_ns MUST be anchored to segment completion / evaluation time (not segment start),
// so valid feedback arrives within max_age_ns. Rejects future timestamps (now_mono_ns < fb_ts_mono_ns)
// and stale timestamps ((now_mono_ns - fb_ts_mono_ns) > max_age_ns).
inline bool is_voice_rpe_fresh( const uint64_t now_mono_ns,
                                const uint64_t fb_ts_mono_ns,
                                const uint64_t max_age_ns = kVoiceRpeDefaultMaxAgeNs ) noexcept
{
    if ( now_mono_ns < fb_ts_mono_ns )
        return false;
    return ( now_mono_ns - fb_ts_mono_ns ) <= max_age_ns;
}

}  // namespace light_ai::core
