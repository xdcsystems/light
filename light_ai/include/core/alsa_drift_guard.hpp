// SPDX-License-Identifier: MIT
// SDK-free core/ guard for ALSA 16 kHz / 24 kHz quartz drift vs CLOCK_MONOTONIC
// and daily self-voice blanking flag 100% coverage probe (K-55 Task 1).

#pragma once

#include <cmath>
#include <cstdint>

namespace light_ai
{

enum class AlsaDriftAction : uint8_t
{
    kOk = 0u,
    kResyncBlankingWindow = 1u,
    kDegradedFreezeStdpOff = 2u,
};

enum class AlsaDriftReason : uint8_t
{
    kNone = 0u,
    kInvalidConfig = 1u,
    kInvalidInput = 2u,
    kNonFiniteTelemetry = 3u,
    kCapturePpmExceeded = 4u,
    kPlaybackPpmExceeded = 5u,
    kDiffPpmExceeded = 6u,
    kBlankingShiftExceeded = 7u,
    kSelfVoiceProbeIncomplete = 8u,
    kAlreadyFrozen = 9u,
};

struct AlsaDriftGuardConfig
{
    uint32_t capture_hz = 16000u;
    uint32_t playback_hz = 24000u;
    double max_abs_ppm = 150.0;
    double max_blanking_shift_ms = 5.0;
    uint32_t strikes_to_freeze = 2u;
};

// elapsed_mono_ns is the daily calibration probe measurement window (e.g. 100 s);
// interval_shift_ms integrates differential clock drift over this window against max_blanking_shift_ms.
struct AlsaDailyProbeInput
{
    uint64_t elapsed_mono_ns = 0uLL;
    uint64_t capture_frames = 0uLL;
    uint64_t playback_frames = 0uLL;
    uint32_t probe_total_frames = 0u;
    uint32_t probe_flagged_frames = 0u;
};

struct AlsaDriftVerdict
{
    AlsaDriftAction action = AlsaDriftAction::kOk;
    AlsaDriftReason reason = AlsaDriftReason::kNone;
    bool valid = true;
    bool da_stdp_gate_forced_off = false;
    uint32_t consecutive_strikes = 0u;
    double capture_ppm = 0.0;
    double playback_ppm = 0.0;
    double diff_ppm = 0.0;
    double interval_shift_ms = 0.0;
    double estimated_shift_ms = 0.0;
};

inline bool is_valid_alsa_drift_config( const AlsaDriftGuardConfig& cfg ) noexcept
{
    if ( cfg.capture_hz == 0u || cfg.playback_hz == 0u )
        return false;
    if ( !std::isfinite( cfg.max_abs_ppm ) || cfg.max_abs_ppm <= 0.0 )
        return false;
    if ( !std::isfinite( cfg.max_blanking_shift_ms ) || cfg.max_blanking_shift_ms <= 0.0 )
        return false;
    return cfg.strikes_to_freeze > 0u;
}

inline bool is_valid_alsa_probe_input( const AlsaDailyProbeInput& in ) noexcept
{
    if ( in.elapsed_mono_ns == 0uLL )
        return false;
    if ( in.probe_total_frames == 0u )
        return false;
    return in.probe_flagged_frames <= in.probe_total_frames;
}

inline double compute_alsa_rate_ppm( uint64_t actual_frames, uint32_t nominal_hz, uint64_t elapsed_mono_ns ) noexcept
{
    const double elapsed_s = static_cast<double>( elapsed_mono_ns ) * 1.0e-9;
    const double expected_frames = static_cast<double>( nominal_hz ) * elapsed_s;
    if ( !std::isfinite( expected_frames ) || expected_frames <= 0.0 )
        return std::nan( "" );
    const double actual_d = static_cast<double>( actual_frames );
    return ( ( actual_d - expected_frames ) / expected_frames ) * 1.0e6;
}

inline AlsaDriftReason detect_alsa_drift_breach(
    const AlsaDriftGuardConfig& cfg,
    const AlsaDailyProbeInput& in,
    double capture_ppm,
    double playback_ppm,
    double diff_ppm,
    double estimated_shift_ms ) noexcept
{
    const bool all_finite = std::isfinite( capture_ppm ) && std::isfinite( playback_ppm ) &&
                            std::isfinite( diff_ppm ) && std::isfinite( estimated_shift_ms );
    if ( !all_finite )
        return AlsaDriftReason::kNonFiniteTelemetry;
    if ( !( std::fabs( capture_ppm ) <= cfg.max_abs_ppm ) )
        return AlsaDriftReason::kCapturePpmExceeded;
    if ( !( std::fabs( playback_ppm ) <= cfg.max_abs_ppm ) )
        return AlsaDriftReason::kPlaybackPpmExceeded;
    if ( !( std::fabs( diff_ppm ) <= cfg.max_abs_ppm ) )
        return AlsaDriftReason::kDiffPpmExceeded;
    if ( !( std::fabs( estimated_shift_ms ) <= cfg.max_blanking_shift_ms ) )
        return AlsaDriftReason::kBlankingShiftExceeded;
    if ( in.probe_flagged_frames != in.probe_total_frames )
        return AlsaDriftReason::kSelfVoiceProbeIncomplete;
    return AlsaDriftReason::kNone;
}

class AlsaDriftGuard
{
public:
    explicit AlsaDriftGuard( const AlsaDriftGuardConfig& cfg = AlsaDriftGuardConfig {} ) noexcept
        : cfg_( cfg ), da_stdp_gate_forced_off_( !is_valid_alsa_drift_config( cfg ) )
    {
    }

    AlsaDriftVerdict evaluate_daily_probe( const AlsaDailyProbeInput& in ) noexcept
    {
        if ( !is_valid_alsa_drift_config( cfg_ ) )
            return latch_invalid_freeze( AlsaDriftReason::kInvalidConfig );
        if ( da_stdp_gate_forced_off_ )
            return make_frozen_verdict( AlsaDriftReason::kAlreadyFrozen, true );
        if ( !is_valid_alsa_probe_input( in ) )
            return latch_invalid_freeze( AlsaDriftReason::kInvalidInput );

        const double capture_ppm = compute_alsa_rate_ppm( in.capture_frames, cfg_.capture_hz, in.elapsed_mono_ns );
        const double playback_ppm = compute_alsa_rate_ppm( in.playback_frames, cfg_.playback_hz, in.elapsed_mono_ns );
        const double diff_ppm = playback_ppm - capture_ppm;
        const double interval_shift_ms = diff_ppm * ( static_cast<double>( in.elapsed_mono_ns ) * 1.0e-12 );
        const double next_shift_ms = accumulated_shift_ms_ + interval_shift_ms;

        const bool all_finite = std::isfinite( capture_ppm ) && std::isfinite( playback_ppm ) &&
                                std::isfinite( diff_ppm ) && std::isfinite( interval_shift_ms ) &&
                                std::isfinite( next_shift_ms );
        if ( !all_finite )
            return latch_invalid_freeze( AlsaDriftReason::kNonFiniteTelemetry );

        accumulated_shift_ms_ = next_shift_ms;
        const AlsaDriftReason breach =
            detect_alsa_drift_breach( cfg_, in, capture_ppm, playback_ppm, diff_ppm, next_shift_ms );

        AlsaDriftVerdict out {};
        out.valid = true;
        out.capture_ppm = capture_ppm;
        out.playback_ppm = playback_ppm;
        out.diff_ppm = diff_ppm;
        out.interval_shift_ms = interval_shift_ms;
        out.estimated_shift_ms = accumulated_shift_ms_;

        if ( breach == AlsaDriftReason::kNone )
        {
            consecutive_strikes_ = 0u;
            out.action = AlsaDriftAction::kOk;
            out.reason = AlsaDriftReason::kNone;
            out.consecutive_strikes = 0u;
            out.da_stdp_gate_forced_off = false;
            return out;
        }

        increment_strikes();
        out.reason = breach;
        out.consecutive_strikes = consecutive_strikes_;
        if ( consecutive_strikes_ >= cfg_.strikes_to_freeze )
        {
            da_stdp_gate_forced_off_ = true;
            out.action = AlsaDriftAction::kDegradedFreezeStdpOff;
            out.da_stdp_gate_forced_off = true;
            return out;
        }

        // Clear accumulated shift once resync is emitted (out.estimated_shift_ms retains the breached value).
        accumulated_shift_ms_ = 0.0;
        out.action = AlsaDriftAction::kResyncBlankingWindow;
        out.da_stdp_gate_forced_off = false;
        return out;
    }

    void manual_acknowledge_recalibrated() noexcept
    {
        consecutive_strikes_ = 0u;
        da_stdp_gate_forced_off_ = !is_valid_alsa_drift_config( cfg_ );
        accumulated_shift_ms_ = 0.0;
    }

    bool da_stdp_gate_forced_off() const noexcept
    {
        return da_stdp_gate_forced_off_;
    }

    uint32_t consecutive_strikes() const noexcept
    {
        return consecutive_strikes_;
    }

    double accumulated_shift_ms() const noexcept
    {
        return accumulated_shift_ms_;
    }

    const AlsaDriftGuardConfig& config() const noexcept
    {
        return cfg_;
    }

private:
    void increment_strikes() noexcept
    {
        if ( consecutive_strikes_ < UINT32_MAX )
            ++consecutive_strikes_;
    }

    AlsaDriftVerdict make_frozen_verdict( AlsaDriftReason reason, bool valid ) const noexcept
    {
        AlsaDriftVerdict out {};
        out.action = AlsaDriftAction::kDegradedFreezeStdpOff;
        out.reason = reason;
        out.valid = valid;
        out.da_stdp_gate_forced_off = true;
        out.consecutive_strikes = consecutive_strikes_;
        out.estimated_shift_ms = accumulated_shift_ms_;
        return out;
    }

    AlsaDriftVerdict latch_invalid_freeze( AlsaDriftReason reason ) noexcept
    {
        increment_strikes();
        da_stdp_gate_forced_off_ = true;
        return make_frozen_verdict( reason, false );
    }

    AlsaDriftGuardConfig cfg_ {};
    uint32_t consecutive_strikes_ = 0u;
    bool da_stdp_gate_forced_off_ = false;
    double accumulated_shift_ms_ = 0.0;
};

} // namespace light_ai
