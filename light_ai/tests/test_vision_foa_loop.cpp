// SPDX-License-Identifier: MIT
// tests/test_vision_foa_loop.cpp
// PR-W4-10 (PR-VISION-FOA-LOOP): Unit & integration tests for AC-10-N1..N4:
//   - AC-10-N1: Critical gain K_c(tau_d, tau_p=10 ms) & gain clamp K_used <= 0.5 * K_c(tau_d_p95)
//   - AC-10-N2: Analytical relay limit-cycle threshold K*=1+h & periods + 8-15 Hz Goertzel PSD detector
//   - AC-10-N3: Corollary discharge integration with real biocore::RetinaTemporalDiff::reset_history()
//   - AC-10-N4: RGA3/RGA2 crop planning, slew/dwell/cooldown/hysteresis, automatic full-frame fallbacks,
//               and p99 saccade->embedding latency <= 90 ms budget gate.

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "biocore/retina_temporal_diff.hpp"
#include "biocore/retina_y8.hpp"
#include "check.hpp"
#include "suites.hpp"
#include "vision/vision_foa_loop.hpp"

namespace
{

using light_ai::vision::FoaConfig;
using light_ai::vision::FoaController;
using light_ai::vision::FoaFallbackReason;
using light_ai::vision::FoaOscillationDetector;
using light_ai::vision::FoaOscillationMetrics;
using light_ai::vision::FoaPose;
using light_ai::vision::FoaRelayLimitCycle;
using light_ai::vision::FoaRgaCore;
using light_ai::vision::FoaRgaCropPlan;
using light_ai::vision::FoaState;
using light_ai::vision::FoaStepInput;
using light_ai::vision::FoaStepOutput;
using light_ai::vision::foa_clamp_gain;
using light_ai::vision::foa_critical_gain;
using light_ai::vision::foa_plan_rga_crop;
using light_ai::vision::foa_relay_limit_cycle;

constexpr double kPi = 3.14159265358979323846;

void retina_cd_trampoline( void* ctx ) noexcept
{
    auto* const diff = static_cast<biocore::RetinaTemporalDiff*>( ctx );
    if ( diff != nullptr )
        diff->reset_history();
}

void test_ac10_n1_critical_gain_and_clamp( TestRun& t )
{
    // Master Plan v1.5 table at tau_p = 10 ms:
    // tau_d = 20 / 40 / 60 / 90 ms -> K_c = 1.520 / 1.189 / 1.098 / 1.048
    const double kc_20 = foa_critical_gain( 20.0, 10.0 );
    const double kc_40 = foa_critical_gain( 40.0, 10.0 );
    const double kc_60 = foa_critical_gain( 60.0, 10.0 );
    const double kc_90 = foa_critical_gain( 90.0, 10.0 );

    CHECK( t, std::abs( kc_20 - 1.520 ) < 0.001 );
    CHECK( t, std::abs( kc_40 - 1.189 ) < 0.001 );
    CHECK( t, std::abs( kc_60 - 1.098 ) < 0.001 );
    CHECK( t, std::abs( kc_90 - 1.048 ) < 0.001 );
    CHECK( t, kc_20 > kc_40 && kc_40 > kc_60 && kc_60 > kc_90 );

    // Gain clamp: K_used <= 0.5 * K_c(tau_d_p95)
    const double clamped_40 = foa_clamp_gain( 2.0, 40.0, 10.0 );
    CHECK( t, std::abs( clamped_40 - 0.5 * kc_40 ) < 1e-12 );
    const double pass_through = foa_clamp_gain( 0.25, 40.0, 10.0 );
    CHECK( t, std::abs( pass_through - 0.25 ) < 1e-12 );

    // Fail-closed invalid & subnormal/overflowing inputs
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    const double inf_val = std::numeric_limits<double>::infinity();
    CHECK( t, foa_critical_gain( 0.0, 10.0 ) == 0.0 );
    CHECK( t, foa_critical_gain( -5.0, 10.0 ) == 0.0 );
    CHECK( t, foa_critical_gain( 40.0, 0.0 ) == 0.0 );
    CHECK( t, foa_critical_gain( nan_val, 10.0 ) == 0.0 );
    CHECK( t, foa_critical_gain( 1e-320, 10.0 ) == 0.0 );
    CHECK( t, foa_clamp_gain( 1.0, 1e-320, 10.0 ) == 0.0 );
    CHECK( t, foa_clamp_gain( inf_val, 40.0, 10.0 ) == 0.0 );
    CHECK( t, foa_clamp_gain( -1.0, 40.0, 10.0 ) == 0.0 );
}

void test_ac10_n2_relay_limit_cycle( TestRun& t )
{
    FoaRelayLimitCycle res {};
    // Below threshold K <= K* = 1 + h = 1.05: no limit cycle
    CHECK( t, foa_relay_limit_cycle( 1.05, 0.05, 40.0, 10.0, res ).ok() );
    CHECK( t, !res.sustains_oscillation );
    CHECK( t, std::abs( res.threshold_k_star - 1.05 ) < 1e-12 );

    // Above threshold: K = 1.10, 1.20, 1.50 at h=0.05, tau_p=10 ms, tau_d=40 ms -> all in 8-15 Hz band
    CHECK( t, foa_relay_limit_cycle( 1.10, 0.05, 40.0, 10.0, res ).ok() );
    CHECK( t, res.sustains_oscillation );
    CHECK( t, std::abs( res.period_ms - 112.21 ) < 0.05 );
    CHECK( t, res.frequency_hz >= 8.0 && res.frequency_hz <= 15.0 );

    CHECK( t, foa_relay_limit_cycle( 1.20, 0.05, 40.0, 10.0, res ).ok() );
    CHECK( t, std::abs( res.period_ms - 102.96 ) < 0.05 );
    CHECK( t, res.frequency_hz >= 8.0 && res.frequency_hz <= 15.0 );

    CHECK( t, foa_relay_limit_cycle( 1.50, 0.05, 40.0, 10.0, res ).ok() );
    CHECK( t, std::abs( res.period_ms - 96.44 ) < 0.05 );
    CHECK( t, res.frequency_hz >= 8.0 && res.frequency_hz <= 15.0 );

    // Zero mutation on error (invalid hysteresis & overflowing tau_p)
    const FoaRelayLimitCycle sentinel { true, 42.0, 99.0, 10.0 };
    FoaRelayLimitCycle out_err = sentinel;
    CHECK( t, !foa_relay_limit_cycle( 1.20, 1.0, 40.0, 10.0, out_err ).ok() );
    CHECK( t, out_err.period_ms == sentinel.period_ms && out_err.threshold_k_star == sentinel.threshold_k_star );
    CHECK( t, !foa_relay_limit_cycle( 1.20, 0.05, 1e308, 1e308, out_err ).ok() );
    CHECK( t, out_err.period_ms == sentinel.period_ms );
}

void test_ac10_n2_oscillation_detector( TestRun& t )
{
    FoaOscillationDetector det {};
    FoaOscillationMetrics metrics {};
    const FoaOscillationMetrics sentinel { 1.0, 2.0, 3.0, 4.0, true };
    metrics = sentinel;
    CHECK( t, !det.evaluate( metrics ).ok() );
    CHECK( t, metrics.snr_db == sentinel.snr_db );

    CHECK( t, !det.push_sample( std::numeric_limits<float>::quiet_NaN() ) );
    CHECK( t, det.sample_count() == 0u );

    // Feed 10 Hz oscillation at kFoaOscSampleRateHz (100 Hz) with amplitude 0.20
    const double fs = light_ai::vision::kFoaOscSampleRateHz;
    for ( uint32_t i = 0u; i < light_ai::vision::kFoaOscWindowSamples; ++i )
    {
        const double phase = 2.0 * kPi * 10.0 * static_cast<double>( i ) / fs;
        CHECK( t, det.push_sample( static_cast<float>( 0.20 * std::sin( phase ) ) ) );
    }
    CHECK( t, det.evaluate( metrics ).ok() );
    CHECK( t, metrics.oscillation_detected && metrics.snr_db > 6.0 );

    // Slow 2 Hz tracking motion should NOT trigger 8-15 Hz detector
    det.reset();
    for ( uint32_t i = 0u; i < light_ai::vision::kFoaOscWindowSamples; ++i )
    {
        const double phase = 2.0 * kPi * 2.0 * static_cast<double>( i ) / fs;
        (void)det.push_sample( static_cast<float>( 0.20 * std::sin( phase ) ) );
    }
    CHECK( t, det.evaluate( metrics ).ok() && !metrics.oscillation_detected );

    // Sub-floor micro-jitter at 10 Hz should NOT trigger
    det.reset();
    for ( uint32_t i = 0u; i < light_ai::vision::kFoaOscWindowSamples; ++i )
    {
        const double phase = 2.0 * kPi * 10.0 * static_cast<double>( i ) / fs;
        (void)det.push_sample( static_cast<float>( 0.01 * std::sin( phase ) ) );
    }
    CHECK( t, det.evaluate( metrics ).ok() && !metrics.oscillation_detected );
}

void test_rga_crop_planning( TestRun& t )
{
    FoaRgaCropPlan plan {};

    // Standard RGA3 RGB crop (>= 68x68, <= 8x)
    const FoaPose mid_pose { 0.5f, 0.5f, 0.5f };
    CHECK( t, foa_plan_rga_crop( mid_pose, 640, 480, 224, 224, false, plan ).ok() );
    CHECK( t, plan.core == FoaRgaCore::Rga3 && !plan.requires_dma32 );
    CHECK( t, !plan.two_pass && !plan.full_frame );
    CHECK( t, plan.crop_roi.w == 320 && plan.crop_roi.h == 240 );
    CHECK( t, plan.dst_w_stride == rga_limits::align16( 224 ) );

    // Boundary clamping at corners (cx=0.0, cy=1.0)
    const FoaPose corner_pose { 0.0f, 1.0f, 0.5f };
    CHECK( t, foa_plan_rga_crop( corner_pose, 640, 480, 224, 224, false, plan ).ok() );
    CHECK( t, plan.crop_roi.left == 0 && plan.crop_roi.top == 240 );

    // Small crop < 68x68 routes to RGA2 with dma32=true
    const FoaPose tiny_pose { 0.25f, 0.75f, 0.1f };
    CHECK( t, foa_plan_rga_crop( tiny_pose, 640, 480, 128, 128, false, plan ).ok() );
    CHECK( t, plan.crop_roi.w < rga_limits::kMinPx || plan.crop_roi.h < rga_limits::kMinPx );
    CHECK( t, plan.core == FoaRgaCore::Rga2Dma32 && plan.requires_dma32 );

    // Y8 destination always routes to RGA2 dma32=true with 64-byte stride
    CHECK( t, foa_plan_rga_crop( mid_pose, 640, 480, 80, 80, true, plan ).ok() );
    CHECK( t, plan.core == FoaRgaCore::Rga2Dma32 && plan.requires_dma32 && plan.dst_w_stride == 128 );

    // Two-pass downscale (> 8x, <= 64x)
    const FoaPose full_pose { 0.5f, 0.5f, 1.0f };
    CHECK( t, foa_plan_rga_crop( full_pose, 1920, 1080, 128, 128, false, plan ).ok() );
    CHECK( t, plan.two_pass && plan.aux_w > 0 && plan.aux_h > 0 );
    CHECK( t, rga_limits::two_pass_ratio_ok( plan.crop_roi.w, plan.crop_roi.h, plan.aux_w, plan.aux_h, 128, 128 ) );

    // Fail-closed error cases (>8x upscale, >64x downscale, INT_MAX stride overflow, <2 dims)
    const FoaRgaCropPlan sentinel = plan;
    FoaRgaCropPlan err_plan = sentinel;
    CHECK( t, !foa_plan_rga_crop( FoaPose { 0.5f, 0.5f, 0.05f }, 640, 480, 320, 320, false, err_plan ).ok() );
    CHECK( t, !foa_plan_rga_crop( full_pose, 8192, 8192, 64, 64, false, err_plan ).ok() );
    CHECK( t, !foa_plan_rga_crop( full_pose, 640, 480, std::numeric_limits<int>::max(), 480, false, err_plan ).ok() );
    CHECK( t, !foa_plan_rga_crop( full_pose, 1, 480, 64, 64, false, err_plan ).ok() );
    CHECK( t, err_plan.crop_roi == sentinel.crop_roi );
}

void test_ac10_n3_corollary_discharge_with_retina( TestRun& t )
{
    biocore::RetinaTemporalDiff retina {};
    const biocore::RetinaTemporalDiffConfig rcfg {};
    CHECK( t, retina.init( 256u, rcfg ).ok() );

    biocore::RetinaGeometry geo {};
    CHECK( t, biocore::make_retina_geometry( 64u, 64u, 64u, 256u, geo ).ok() );
    const std::vector<uint8_t> y8( 64u * 64u, 128u );
    std::array<float, 256u> out_na {};
    for ( int f = 0; f < 4; ++f )
        CHECK( t, retina.process_frame( y8.data(), geo, 256u, out_na.data() ).ok() );
    CHECK( t, retina.frames_processed() == 4u && retina.settled() );

    FoaController ctrl {};
    FoaConfig cfg {};
    cfg.min_dwell_us = 100000u;
    cfg.cooldown_us = 50000u;
    CHECK( t, ctrl.init( cfg, &retina_cd_trampoline, &retina ).ok() );

    FoaStepInput in {};
    in.now_us = 1000000u;
    in.target_valid = true;
    in.target_confidence = 0.95f;
    in.frame_luma = 0.5f;
    in.target_pose = FoaPose { 0.25f, 0.25f, 0.5f };

    FoaStepOutput out {};
    CHECK( t, ctrl.step( in, out ).ok() );
    CHECK( t, out.saccade_triggered && out.corollary_discharge_fired );
    CHECK( t, retina.initialized() && retina.frames_processed() == 0u && !retina.settled() );
    CHECK( t, ctrl.corollary_discharge_count() == 1u );

    for ( int f = 0; f < 4; ++f )
        (void)retina.process_frame( y8.data(), geo, 256u, out_na.data() );
    in.now_us += 10000u;
    in.target_pose = out.active_pose;
    CHECK( t, ctrl.step( in, out ).ok() );
    CHECK( t, !out.corollary_discharge_fired && retina.frames_processed() == 4u );
}

void test_ac10_n4_damping_state_machine( TestRun& t )
{
    FoaController ctrl {};
    FoaConfig cfg {};
    cfg.min_dwell_us = 100000u;
    cfg.cooldown_us = 80000u;
    cfg.hysteresis_enter = 0.08f;
    cfg.hysteresis_exit = 0.02f;
    cfg.max_slew_per_sec = 2.0f;
    cfg.max_scale_slew_per_sec = 1.0f;
    cfg.requested_gain = 0.5;
    CHECK( t, ctrl.init( cfg ).ok() );

    FoaStepOutput out {};
    FoaStepInput in {};
    in.now_us = 1000000u;
    in.target_valid = true;
    in.target_confidence = 0.9f;
    in.frame_luma = 0.5f;

    // 1. Small jitter inside hysteresis_enter deadband stays in Fixate
    in.target_pose = FoaPose { 0.53f, 0.50f, 1.0f };
    CHECK( t, ctrl.step( in, out ).ok() );
    CHECK( t, out.state == FoaState::Fixate && !out.saccade_triggered );

    // 2. Large shift triggers Saccade; verify slew-rate clamping before arriving and entering Cooldown
    in.now_us += 150000u;
    in.target_pose = FoaPose { 0.70f, 0.50f, 0.90f };
    CHECK( t, ctrl.step( in, out ).ok() );
    CHECK( t, out.saccade_triggered );

    // Verify slew-rate clamping bound on position and scale
    const float max_pos_delta = static_cast<float>( cfg.max_slew_per_sec * 0.15 * out.effective_gain ) + 1e-5f;
    const float max_scale_delta = static_cast<float>( cfg.max_scale_slew_per_sec * 0.15 * out.effective_gain ) + 1e-5f;
    CHECK( t, std::abs( out.active_pose.cx - 0.5f ) <= max_pos_delta );
    CHECK( t, std::abs( out.active_pose.scale - 1.0f ) <= max_scale_delta );

    // Finish arriving at target -> enters Cooldown
    in.now_us += 150000u;
    CHECK( t, ctrl.step( in, out ).ok() );
    CHECK( t, out.state == FoaState::Cooldown );

    // 3. Large shift during Cooldown is blocked while elapsed < cooldown_us
    in.now_us += 40000u;
    in.target_pose = FoaPose { 0.20f, 0.20f, 0.50f };
    CHECK( t, ctrl.step( in, out ).ok() );
    CHECK( t, out.state == FoaState::Cooldown && !out.saccade_triggered );

    // 4. After cooldown_us, exits to Fixate; immediately blocked by min_dwell_us
    in.now_us += 50000u;
    CHECK( t, ctrl.step( in, out ).ok() );
    CHECK( t, out.state == FoaState::Fixate && !out.saccade_triggered );

    in.now_us += 50000u;
    CHECK( t, ctrl.step( in, out ).ok() );
    CHECK( t, out.state == FoaState::Fixate && !out.saccade_triggered );

    // 5. Once min_dwell_us elapses, saccade fires cleanly
    in.now_us += 60000u;
    CHECK( t, ctrl.step( in, out ).ok() );
    CHECK( t, out.state == FoaState::Saccade && out.saccade_triggered );
}

void test_ac10_n4_fallbacks_and_latency_gate( TestRun& t )
{
    FoaController ctrl {};
    FoaConfig cfg {};
    cfg.min_dwell_us = 100000u;
    cfg.cooldown_us = 80000u;
    cfg.target_timeout_us = 200000u;
    cfg.requested_gain = 2.0;
    CHECK( t, ctrl.init( cfg ).ok() );

    // 1. Latency budget gate (p99 <= 90 ms) & exact gain clamp at tau_d_p95 == 40 ms
    FoaStepOutput out {};
    uint64_t now_us = 1000000u;
    for ( uint32_t i = 0u; i < 100u; ++i )
    {
        FoaStepInput in {};
        in.now_us = now_us;
        in.target_valid = true;
        in.target_confidence = 0.9f;
        in.frame_luma = 0.5f;
        in.target_pose = FoaPose { 0.5f, 0.5f, 1.0f };
        in.has_cycle_latency = true;
        in.cycle_latency_ms = ( i < 94u ) ? 35.0 : 40.0;
        CHECK( t, ctrl.step( in, out ).ok() );
        now_us += 10000u;
    }
    CHECK( t, out.latency_budget_ok );
    CHECK( t, std::abs( out.tau_d_p95_ms - 40.0 ) < 1e-12 && std::abs( out.cycle_latency_p99_ms - 40.0 ) < 1e-12 );
    CHECK( t, std::abs( out.effective_gain - 0.5 * foa_critical_gain( 40.0, 10.0 ) ) < 1e-12 );

    // 2. Each fallback trigger tested from Fixate with explicit recovery to Fixate between triggers
    FoaStepInput ok_in {};
    ok_in.target_valid = true;
    ok_in.target_confidence = 0.9f;
    ok_in.frame_luma = 0.5f;
    ok_in.target_pose = FoaPose { 0.5f, 0.5f, 1.0f };

    // DarkFrame -> Recover
    FoaStepInput fb = ok_in;
    fb.now_us = now_us;
    fb.frame_luma = 0.01f;
    CHECK( t, ctrl.step( fb, out ).ok() && out.state == FoaState::FallbackFull );
    CHECK( t, out.fallback_reason == FoaFallbackReason::DarkFrame && out.crop_plan.full_frame && ctrl.fallback_count() == 1u );
    now_us += 10000u;
    ok_in.now_us = now_us;
    CHECK( t, ctrl.step( ok_in, out ).ok() && out.state == FoaState::Fixate && out.fallback_reason == FoaFallbackReason::None );

    // Occlusion -> Recover
    now_us += 10000u;
    fb = ok_in;
    fb.now_us = now_us;
    fb.target_confidence = 0.05f;
    CHECK( t, ctrl.step( fb, out ).ok() && out.state == FoaState::FallbackFull && out.crop_plan.full_frame );
    CHECK( t, out.fallback_reason == FoaFallbackReason::Occlusion && ctrl.fallback_count() == 2u );
    now_us += 10000u;
    ok_in.now_us = now_us;
    CHECK( t, ctrl.step( ok_in, out ).ok() && out.state == FoaState::Fixate && out.fallback_reason == FoaFallbackReason::None );

    // NpuOverload -> Recover
    now_us += 10000u;
    fb = ok_in;
    fb.now_us = now_us;
    fb.npu_overloaded = true;
    CHECK( t, ctrl.step( fb, out ).ok() && out.state == FoaState::FallbackFull && out.crop_plan.full_frame );
    CHECK( t, out.fallback_reason == FoaFallbackReason::NpuOverload && ctrl.fallback_count() == 3u );
    now_us += 10000u;
    ok_in.now_us = now_us;
    CHECK( t, ctrl.step( ok_in, out ).ok() && out.state == FoaState::Fixate && out.fallback_reason == FoaFallbackReason::None );

    // Timeout -> Recover
    now_us += 300000u;
    FoaStepInput to_in {};
    to_in.now_us = now_us;
    to_in.target_valid = false;
    to_in.frame_luma = 0.5f;
    CHECK( t, ctrl.step( to_in, out ).ok() && out.state == FoaState::FallbackFull && out.crop_plan.full_frame );
    CHECK( t, out.fallback_reason == FoaFallbackReason::Timeout && ctrl.fallback_count() == 4u );
    now_us += 10000u;
    ok_in.now_us = now_us;
    CHECK( t, ctrl.step( ok_in, out ).ok() && out.state == FoaState::Fixate && out.fallback_reason == FoaFallbackReason::None );

    // 3. Non-monotonic timestamp fails closed without mutating out; latency spike > 90 ms flags budget
    const FoaStepOutput saved = out;
    FoaStepInput bad_in {};
    bad_in.now_us = now_us - 50000u;
    bad_in.frame_luma = 0.5f;
    CHECK( t, !ctrl.step( bad_in, out ).ok() );
    CHECK( t, out.state == saved.state && out.fallback_reason == saved.fallback_reason );

    FoaStepInput spike_in = ok_in;
    spike_in.has_cycle_latency = true;
    spike_in.cycle_latency_ms = 95.0;
    spike_in.now_us = now_us + 10000u;
    CHECK( t, ctrl.step( spike_in, out ).ok() );
    spike_in.now_us = now_us + 20000u;
    CHECK( t, ctrl.step( spike_in, out ).ok() && !out.latency_budget_ok && out.cycle_latency_p99_ms >= 95.0 );
}

FoaPose make_osc_target_pose( uint32_t mode, float wave )
{
    FoaPose p { 0.5f, 0.5f, 0.6f };
    switch ( mode )
    {
        case 0u:
            p.cx = 0.5f + wave;
            break;
        case 1u:
            p.cy = 0.5f + wave;
            break;
        case 2u:
            p.scale = 0.65f + wave;
            break;
        default:
            p.cx = 0.5f + wave;
            p.cy = 0.5f + 0.5f * wave;
            break;
    }
    return p;
}

void run_oscillation_mode( TestRun& t, const FoaConfig& cfg, uint32_t mode )
{
    FoaController osc_ctrl {};
    CHECK( t, osc_ctrl.init( cfg ).ok() );
    const uint64_t step_us = ( mode == 3u ) ? 20000u : 10000u;
    const uint32_t iters = ( mode == 3u ) ? 65u : 120u;
    uint64_t ts = 2000000u;
    bool saw_osc = false;
    FoaStepOutput out {};
    for ( uint32_t i = 0u; i < iters; ++i )
    {
        const double t_sec = static_cast<double>( i ) * static_cast<double>( step_us ) * 1e-6;
        const float wave = static_cast<float>( 0.25 * std::sin( 2.0 * kPi * 10.0 * t_sec ) );
        FoaStepInput oin {};
        oin.now_us = ts;
        oin.target_valid = true;
        oin.target_confidence = 0.95f;
        oin.frame_luma = 0.5f;
        oin.target_pose = make_osc_target_pose( mode, wave );
        CHECK( t, osc_ctrl.step( oin, out ).ok() );
        if ( out.state == FoaState::FallbackFull && out.fallback_reason == FoaFallbackReason::Oscillation )
        {
            saw_osc = true;
            break;
        }
        ts += step_us;
    }
    CHECK( t, saw_osc && out.crop_plan.full_frame );

    // Verify clean recovery from FallbackFull(Oscillation) -> Fixate(None)
    FoaStepInput rec {};
    rec.now_us = ts + step_us;
    rec.target_valid = true;
    rec.target_confidence = 0.95f;
    rec.frame_luma = 0.5f;
    rec.target_pose = FoaPose { 0.5f, 0.5f, 1.0f };
    CHECK( t, osc_ctrl.step( rec, out ).ok() );
    CHECK( t, out.state == FoaState::Fixate && out.fallback_reason == FoaFallbackReason::None );
}

void test_ac10_n4_multiaxis_oscillation_and_recovery( TestRun& t )
{
    FoaConfig cfg {};
    cfg.min_dwell_us = 100000u;
    cfg.cooldown_us = 80000u;
    cfg.target_timeout_us = 200000u;
    cfg.requested_gain = 2.0;

    // Axis modes: 0=cx@100Hz, 1=cy@100Hz, 2=scale@100Hz, 3=cx+cy@50Hz(20ms resampling)
    for ( uint32_t mode = 0u; mode < 4u; ++mode )
        run_oscillation_mode( t, cfg, mode );
}

}  // namespace

void test_vision_foa_loop( TestRun& t )
{
    test_ac10_n1_critical_gain_and_clamp( t );
    test_ac10_n2_relay_limit_cycle( t );
    test_ac10_n2_oscillation_detector( t );
    test_rga_crop_planning( t );
    test_ac10_n3_corollary_discharge_with_retina( t );
    test_ac10_n4_damping_state_machine( t );
    test_ac10_n4_fallbacks_and_latency_gate( t );
    test_ac10_n4_multiaxis_oscillation_and_recovery( t );
}
