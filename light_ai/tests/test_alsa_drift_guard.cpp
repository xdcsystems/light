// SPDX-License-Identifier: MIT
// Unit tests for AlsaDriftGuard (K-55 Task 1).

#include <cmath>
#include <cstdint>
#include <limits>

#include "check.hpp"
#include "core/alsa_drift_guard.hpp"
#include "suites.hpp"

namespace
{

using light_ai::AlsaDailyProbeInput;
using light_ai::AlsaDriftAction;
using light_ai::AlsaDriftGuard;
using light_ai::AlsaDriftGuardConfig;
using light_ai::AlsaDriftReason;
using light_ai::AlsaDriftVerdict;

AlsaDailyProbeInput make_nominal_probe( uint64_t elapsed_sec, double cap_ppm, double pb_ppm ) noexcept
{
    AlsaDailyProbeInput in {};
    const double elapsed_d = static_cast<double>( elapsed_sec );
    in.elapsed_mono_ns = elapsed_sec * 1'000'000'000uLL;
    in.capture_frames = static_cast<uint64_t>( std::llround( 16000.0 * elapsed_d * ( 1.0 + cap_ppm * 1.0e-6 ) ) );
    in.playback_frames = static_cast<uint64_t>( std::llround( 24000.0 * elapsed_d * ( 1.0 + pb_ppm * 1.0e-6 ) ) );
    in.probe_total_frames = 100u;
    in.probe_flagged_frames = 100u;
    return in;
}

void check_nominal_ok( TestRun& t )
{
    AlsaDriftGuard guard;
    const AlsaDailyProbeInput in = make_nominal_probe( 100uLL, 15.0, -5.0 );
    const AlsaDriftVerdict v = guard.evaluate_daily_probe( in );

    CHECK( t, v.valid );
    CHECK( t, v.action == AlsaDriftAction::kOk );
    CHECK( t, v.reason == AlsaDriftReason::kNone );
    CHECK( t, !v.da_stdp_gate_forced_off );
    CHECK_EQ( t, v.consecutive_strikes, 0u );
    CHECK( t, std::fabs( v.capture_ppm - 15.0 ) <= 1.0 );
    CHECK( t, std::fabs( v.playback_ppm + 5.0 ) <= 1.0 );
    CHECK( t, std::fabs( v.diff_ppm + 20.0 ) <= 1.5 );
    CHECK( t, std::fabs( v.estimated_shift_ms ) <= 5.0 );
    CHECK( t, !guard.da_stdp_gate_forced_off() );
}

void check_two_strike_drift_and_sticky_freeze( TestRun& t )
{
    AlsaDriftGuard guard;
    const AlsaDailyProbeInput bad_day = make_nominal_probe( 100uLL, 200.0, 0.0 );
    const AlsaDailyProbeInput good_day = make_nominal_probe( 100uLL, 5.0, 5.0 );

    // Day 1 breach -> kResyncBlankingWindow, strike 1, gate still allowed.
    const AlsaDriftVerdict v1 = guard.evaluate_daily_probe( bad_day );
    CHECK( t, v1.valid );
    CHECK( t, v1.action == AlsaDriftAction::kResyncBlankingWindow );
    CHECK( t, v1.reason == AlsaDriftReason::kCapturePpmExceeded );
    CHECK_EQ( t, v1.consecutive_strikes, 1u );
    CHECK( t, !v1.da_stdp_gate_forced_off );

    // Day 2 consecutive breach -> kDegradedFreezeStdpOff, gate forced off.
    const AlsaDriftVerdict v2 = guard.evaluate_daily_probe( bad_day );
    CHECK( t, v2.valid );
    CHECK( t, v2.action == AlsaDriftAction::kDegradedFreezeStdpOff );
    CHECK_EQ( t, v2.consecutive_strikes, 2u );
    CHECK( t, v2.da_stdp_gate_forced_off );
    CHECK( t, guard.da_stdp_gate_forced_off() );

    // Day 3 nominal probe -> must stay frozen until manual acknowledgement.
    const AlsaDriftVerdict v3 = guard.evaluate_daily_probe( good_day );
    CHECK( t, v3.action == AlsaDriftAction::kDegradedFreezeStdpOff );
    CHECK( t, v3.reason == AlsaDriftReason::kAlreadyFrozen );
    CHECK( t, v3.da_stdp_gate_forced_off );

    // Manual acknowledgement clears freeze and accumulated shift.
    guard.manual_acknowledge_recalibrated();
    CHECK( t, !guard.da_stdp_gate_forced_off() );
    CHECK_EQ( t, guard.consecutive_strikes(), 0u );
    CHECK( t, std::fabs( guard.accumulated_shift_ms() ) <= 1.0e-12 );

    const AlsaDriftVerdict v4 = guard.evaluate_daily_probe( good_day );
    CHECK( t, v4.action == AlsaDriftAction::kOk );
    CHECK( t, !v4.da_stdp_gate_forced_off );
}

void check_self_voice_probe_coverage_drop( TestRun& t )
{
    AlsaDriftGuard guard;
    AlsaDailyProbeInput drop = make_nominal_probe( 100uLL, 0.0, 0.0 );
    drop.probe_total_frames = 100u;
    drop.probe_flagged_frames = 99u;

    const AlsaDriftVerdict v1 = guard.evaluate_daily_probe( drop );
    CHECK( t, v1.valid );
    CHECK( t, v1.action == AlsaDriftAction::kResyncBlankingWindow );
    CHECK( t, v1.reason == AlsaDriftReason::kSelfVoiceProbeIncomplete );
    CHECK_EQ( t, v1.consecutive_strikes, 1u );
    CHECK( t, !v1.da_stdp_gate_forced_off );

    const AlsaDriftVerdict v2 = guard.evaluate_daily_probe( drop );
    CHECK( t, v2.valid );
    CHECK( t, v2.action == AlsaDriftAction::kDegradedFreezeStdpOff );
    CHECK( t, v2.reason == AlsaDriftReason::kSelfVoiceProbeIncomplete );
    CHECK_EQ( t, v2.consecutive_strikes, 2u );
    CHECK( t, v2.da_stdp_gate_forced_off );
}

void check_fail_closed_invalid_inputs( TestRun& t )
{
    {
        AlsaDriftGuard guard;
        AlsaDailyProbeInput in = make_nominal_probe( 100uLL, 0.0, 0.0 );
        in.elapsed_mono_ns = 0uLL;
        const AlsaDriftVerdict v = guard.evaluate_daily_probe( in );
        CHECK( t, !v.valid );
        CHECK( t, v.action == AlsaDriftAction::kDegradedFreezeStdpOff );
        CHECK( t, v.reason == AlsaDriftReason::kInvalidInput );
        CHECK( t, v.da_stdp_gate_forced_off );
    }
    {
        AlsaDriftGuard guard;
        AlsaDailyProbeInput in = make_nominal_probe( 100uLL, 0.0, 0.0 );
        in.probe_total_frames = 0u;
        in.probe_flagged_frames = 0u;
        const AlsaDriftVerdict v = guard.evaluate_daily_probe( in );
        CHECK( t, !v.valid );
        CHECK( t, v.action == AlsaDriftAction::kDegradedFreezeStdpOff );
        CHECK( t, v.reason == AlsaDriftReason::kInvalidInput );
        CHECK( t, v.da_stdp_gate_forced_off );
    }
    {
        AlsaDriftGuard guard;
        AlsaDailyProbeInput in = make_nominal_probe( 100uLL, 0.0, 0.0 );
        in.probe_total_frames = 50u;
        in.probe_flagged_frames = 51u;
        const AlsaDriftVerdict v = guard.evaluate_daily_probe( in );
        CHECK( t, !v.valid );
        CHECK( t, v.action == AlsaDriftAction::kDegradedFreezeStdpOff );
        CHECK( t, v.reason == AlsaDriftReason::kInvalidInput );
        CHECK( t, v.da_stdp_gate_forced_off );
    }
}

void check_fail_closed_invalid_config( TestRun& t )
{
    const AlsaDailyProbeInput good = make_nominal_probe( 100uLL, 0.0, 0.0 );
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    const double inf_val = std::numeric_limits<double>::infinity();

    {
        AlsaDriftGuardConfig cfg {};
        cfg.max_abs_ppm = nan_val;
        AlsaDriftGuard guard( cfg );
        CHECK( t, guard.da_stdp_gate_forced_off() );
        guard.manual_acknowledge_recalibrated();
        CHECK( t, guard.da_stdp_gate_forced_off() );
        const AlsaDriftVerdict v = guard.evaluate_daily_probe( good );
        CHECK( t, !v.valid );
        CHECK( t, v.action == AlsaDriftAction::kDegradedFreezeStdpOff );
        CHECK( t, v.reason == AlsaDriftReason::kInvalidConfig );
        CHECK( t, v.da_stdp_gate_forced_off );
    }
    {
        AlsaDriftGuardConfig cfg {};
        cfg.max_blanking_shift_ms = inf_val;
        AlsaDriftGuard guard( cfg );
        CHECK( t, guard.da_stdp_gate_forced_off() );
        guard.manual_acknowledge_recalibrated();
        CHECK( t, guard.da_stdp_gate_forced_off() );
        const AlsaDriftVerdict v = guard.evaluate_daily_probe( good );
        CHECK( t, !v.valid );
        CHECK( t, v.action == AlsaDriftAction::kDegradedFreezeStdpOff );
        CHECK( t, v.reason == AlsaDriftReason::kInvalidConfig );
        CHECK( t, v.da_stdp_gate_forced_off );
    }
    {
        AlsaDriftGuardConfig cfg {};
        cfg.strikes_to_freeze = 0u;
        AlsaDriftGuard guard( cfg );
        CHECK( t, guard.da_stdp_gate_forced_off() );
        guard.manual_acknowledge_recalibrated();
        CHECK( t, guard.da_stdp_gate_forced_off() );
        const AlsaDriftVerdict v = guard.evaluate_daily_probe( good );
        CHECK( t, !v.valid );
        CHECK( t, v.action == AlsaDriftAction::kDegradedFreezeStdpOff );
        CHECK( t, v.reason == AlsaDriftReason::kInvalidConfig );
        CHECK( t, v.da_stdp_gate_forced_off );
    }
}

void check_strike1_recovery_and_blanking_resync( TestRun& t )
{
    {
        AlsaDriftGuard guard;
        const AlsaDailyProbeInput bad_day = make_nominal_probe( 100uLL, 200.0, 0.0 );
        const AlsaDailyProbeInput good_day = make_nominal_probe( 100uLL, 0.0, 0.0 );

        const AlsaDriftVerdict v1 = guard.evaluate_daily_probe( bad_day );
        CHECK( t, v1.valid );
        CHECK( t, v1.action == AlsaDriftAction::kResyncBlankingWindow );
        CHECK( t, v1.reason == AlsaDriftReason::kCapturePpmExceeded );
        CHECK_EQ( t, v1.consecutive_strikes, 1u );
        CHECK( t, std::fabs( v1.estimated_shift_ms ) > 5.0 );
        CHECK_NEAR( t, guard.accumulated_shift_ms(), 0.0, 1.0e-9 );

        const AlsaDriftVerdict v2 = guard.evaluate_daily_probe( good_day );
        CHECK( t, v2.valid );
        CHECK( t, v2.action == AlsaDriftAction::kOk );
        CHECK( t, v2.reason == AlsaDriftReason::kNone );
        CHECK_EQ( t, v2.consecutive_strikes, 0u );
        CHECK( t, !v2.da_stdp_gate_forced_off );
    }

    {
        AlsaDriftGuard guard;
        const AlsaDailyProbeInput drift_day = make_nominal_probe( 100uLL, 15.0, -5.0 );
        const AlsaDailyProbeInput calm_day = make_nominal_probe( 100uLL, 0.0, 0.0 );

        const AlsaDriftVerdict d1 = guard.evaluate_daily_probe( drift_day );
        CHECK( t, d1.action == AlsaDriftAction::kOk );
        const AlsaDriftVerdict d2 = guard.evaluate_daily_probe( drift_day );
        CHECK( t, d2.action == AlsaDriftAction::kOk );
        const AlsaDriftVerdict d3 = guard.evaluate_daily_probe( drift_day );
        CHECK( t, d3.action == AlsaDriftAction::kResyncBlankingWindow );
        CHECK( t, d3.reason == AlsaDriftReason::kBlankingShiftExceeded );
        CHECK_EQ( t, d3.consecutive_strikes, 1u );
        CHECK_NEAR( t, guard.accumulated_shift_ms(), 0.0, 1.0e-9 );

        const AlsaDriftVerdict d4 = guard.evaluate_daily_probe( calm_day );
        CHECK( t, d4.action == AlsaDriftAction::kOk );
        CHECK_EQ( t, d4.consecutive_strikes, 0u );
        CHECK( t, !d4.da_stdp_gate_forced_off );
    }
}

void check_all_breach_reasons_and_nan_safety( TestRun& t )
{
    {
        AlsaDriftGuard guard;
        const AlsaDailyProbeInput in = make_nominal_probe( 100uLL, 0.0, 200.0 );
        const AlsaDriftVerdict v = guard.evaluate_daily_probe( in );
        CHECK( t, v.action == AlsaDriftAction::kResyncBlankingWindow );
        CHECK( t, v.reason == AlsaDriftReason::kPlaybackPpmExceeded );
    }
    {
        AlsaDriftGuard guard;
        const AlsaDailyProbeInput in = make_nominal_probe( 100uLL, 100.0, -100.0 );
        const AlsaDriftVerdict v = guard.evaluate_daily_probe( in );
        CHECK( t, v.action == AlsaDriftAction::kResyncBlankingWindow );
        CHECK( t, v.reason == AlsaDriftReason::kDiffPpmExceeded );
    }
    {
        const AlsaDriftGuardConfig cfg {};
        const AlsaDailyProbeInput in = make_nominal_probe( 100uLL, 0.0, 0.0 );
        const double nan_val = std::numeric_limits<double>::quiet_NaN();
        CHECK( t, detect_alsa_drift_breach( cfg, in, nan_val, 0.0, 0.0, 0.0 ) == AlsaDriftReason::kNonFiniteTelemetry );
        CHECK( t, detect_alsa_drift_breach( cfg, in, 0.0, nan_val, 0.0, 0.0 ) == AlsaDriftReason::kNonFiniteTelemetry );
        CHECK( t, detect_alsa_drift_breach( cfg, in, 0.0, 0.0, nan_val, 0.0 ) == AlsaDriftReason::kNonFiniteTelemetry );
        CHECK( t, detect_alsa_drift_breach( cfg, in, 0.0, 0.0, 0.0, nan_val ) == AlsaDriftReason::kNonFiniteTelemetry );
        CHECK( t, detect_alsa_drift_breach( cfg, in, 150.0, 150.0, 150.0, 5.0 ) == AlsaDriftReason::kNone );
    }
}

} // namespace

void test_alsa_drift_guard( TestRun& t )
{
    check_nominal_ok( t );
    check_two_strike_drift_and_sticky_freeze( t );
    check_self_voice_probe_coverage_drop( t );
    check_fail_closed_invalid_inputs( t );
    check_fail_closed_invalid_config( t );
    check_strike1_recovery_and_blanking_resync( t );
    check_all_breach_reasons_and_nan_safety( t );
}
