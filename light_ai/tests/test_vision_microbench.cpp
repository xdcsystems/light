// SPDX-License-Identifier: MIT
// tests/test_vision_microbench.cpp
// Unit tests for PR-W4-11 (PR-VISION-MICROBENCH): FOA Gain, Wilson 95% CI, MT-1..MT-5 & MT-2c.

#include <cmath>
#include <limits>

#include "check.hpp"
#include "suites.hpp"
#include "vision/vision_microbench.hpp"

namespace
{

using light_ai::vision::FoaPose;
using light_ai::vision::Mt1FlickerDarkReport;
using light_ai::vision::Mt2SeparabilityReport;
using light_ai::vision::Mt2cInterferenceReport;
using light_ai::vision::Mt3SaccadeReport;
using light_ai::vision::Mt4HoldReport;
using light_ai::vision::Mt5SocBudgetReport;
using light_ai::vision::Mt5SocSnapshot;
using light_ai::vision::WilsonInterval;
using light_ai::vision::evaluate_mt5_soc_budget;
using light_ai::vision::foa_compute_gain;
using light_ai::vision::foa_rect_iou;
using light_ai::vision::kMicrobenchFoaDefaultCropMs;
using light_ai::vision::kMicrobenchFoaDefaultFullMs;
using light_ai::vision::kMicrobenchFoaDefaultRgaMs;
using light_ai::vision::kMicrobenchMt2cMinTrials;
using light_ai::vision::kMicrobenchMt3MinTrials;
using light_ai::vision::kMt5FailBiocoreP99;
using light_ai::vision::kMt5FailIonDrift;
using light_ai::vision::kMt5FailMajorPf;
using light_ai::vision::kMt5FailMemAvail;
using light_ai::vision::kMt5FailRknpuDma;
using light_ai::vision::kMt5FailRssGrowth;
using light_ai::vision::kMt5FailSocTemp;
using light_ai::vision::kMt5FailVoiceBargeIn;
using light_ai::vision::kMt5FailWHot;
using light_ai::vision::run_mt1_flicker_and_dark;
using light_ai::vision::run_mt2_two_scene_ablation;
using light_ai::vision::run_mt2c_cross_modal_interference;
using light_ai::vision::run_mt3_foa_saccade_latency;
using light_ai::vision::is_mt4_burst_over_80hz;
using light_ai::vision::kMicrobenchMt4StepUs;
using light_ai::vision::run_mt4_foa_hold_anti_oscillation;
using light_ai::vision::wilson_ci_95;

void test_foa_gain_and_wilson_ci( TestRun& t )
{
    const double g1 = foa_compute_gain( 1u, kMicrobenchFoaDefaultFullMs, kMicrobenchFoaDefaultCropMs, kMicrobenchFoaDefaultRgaMs );
    const double g2 = foa_compute_gain( 2u, kMicrobenchFoaDefaultFullMs, kMicrobenchFoaDefaultCropMs, kMicrobenchFoaDefaultRgaMs );
    const double g5 = foa_compute_gain( 5u, kMicrobenchFoaDefaultFullMs, kMicrobenchFoaDefaultCropMs, kMicrobenchFoaDefaultRgaMs );
    CHECK( t, std::abs( g1 - 1.5225806452 ) < 1e-6 );
    CHECK( t, std::abs( g2 - 1.8437500000 ) < 1e-6 );
    CHECK( t, std::abs( g5 - 2.3366336634 ) < 1e-6 );
    CHECK( t, foa_compute_gain( 1u, 0.0, 5.9, 1.5 ) == 0.0 );
    CHECK( t, foa_compute_gain( 1u, std::numeric_limits<double>::quiet_NaN(), 5.9, 1.5 ) == 0.0 );
    CHECK( t, foa_compute_gain( 1u, 23.6, -1.0, 1.5 ) == 0.0 );

    WilsonInterval w {};
    CHECK( t, wilson_ci_95( 0u, 400u, w ).ok() && std::abs( w.upper - 0.00951229 ) < 1e-5 && w.lower == 0.0 );
    CHECK( t, wilson_ci_95( 3u, 1000u, w ).ok() && std::abs( w.upper - 0.00878301 ) < 1e-5 );
    CHECK( t, wilson_ci_95( 0u, 10000u, w ).ok() && std::abs( w.upper - 0.00038400 ) < 1e-5 );

    const WilsonInterval saved = w;
    CHECK( t, wilson_ci_95( 1u, 0u, w ).code() == Errc::Invalid && w.upper == saved.upper );
    CHECK( t, wilson_ci_95( 5u, 4u, w ).code() == Errc::Invalid && w.upper == saved.upper );

    const FoaPose p0 { 0.5f, 0.5f, 0.5f };
    CHECK( t, std::abs( foa_rect_iou( p0, p0 ) - 1.0 ) < 1e-9 );
    CHECK( t, foa_rect_iou( FoaPose { 0.1f, 0.1f, 0.1f }, FoaPose { 0.9f, 0.9f, 0.1f } ) == 0.0 );
    CHECK( t, foa_rect_iou( FoaPose { std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f }, p0 ) == 0.0 );
    CHECK( t, foa_rect_iou( FoaPose { 0.5f, 0.5f, -0.2f }, p0 ) == 0.0 );
}

void test_mt1_and_mt2_ablation( TestRun& t )
{
    Mt1FlickerDarkReport mt1 {};
    CHECK( t, run_mt1_flicker_and_dark( 18u, mt1 ).ok() );
    CHECK( t, mt1.pass && mt1.dark_settled_frames >= 10u && mt1.flicker_settled_frames >= 10u );
    CHECK( t, mt1.dark_frame_max_na <= 0.10 && mt1.flicker_rms_na <= 0.10 );
    CHECK( t, mt1.bg_slice_nonzero == 0u && mt1.non_finite_count == 0u );
    const Mt1FlickerDarkReport saved_mt1 = mt1;
    CHECK( t, run_mt1_flicker_and_dark( 2u, mt1 ).code() == Errc::Invalid
                  && mt1.dark_settled_frames == saved_mt1.dark_settled_frames );

    Mt2SeparabilityReport mt2 {};
    CHECK( t, run_mt2_two_scene_ablation( 16u, mt2 ).ok() );
    CHECK( t, mt2.pass && mt2.retina_plus_ventral.pass && mt2.ablation_improved_or_preserved );
    CHECK( t, mt2.retina_plus_ventral.intra_cos >= 0.90 && mt2.retina_plus_ventral.inter_cos <= 0.50 );
    CHECK( t, mt2.retina_plus_ventral.gap >= 0.40 && mt2.retina_plus_ventral.bg_slice_nonzero == 0u );
    CHECK( t, mt2.retina_only.bg_slice_nonzero == 0u && mt2.retina_only.non_finite_count == 0u );
    const Mt2SeparabilityReport saved_mt2 = mt2;
    CHECK( t, run_mt2_two_scene_ablation( 2u, mt2 ).code() == Errc::Invalid
                  && mt2.retina_plus_ventral.gap == saved_mt2.retina_plus_ventral.gap );
}

void test_mt2c_cross_modal_interference( TestRun& t )
{
    Mt2cInterferenceReport mt2c {};
    CHECK( t, run_mt2c_cross_modal_interference( kMicrobenchMt2cMinTrials, mt2c ).ok() );
    CHECK( t, mt2c.pass && !mt2c.no_go && mt2c.trials == kMicrobenchMt2cMinTrials );
    CHECK( t, mt2c.fa_count == 0u && mt2c.fa_ci.upper <= 0.0004 && mt2c.max_delta_jaccard <= 0.05 );
    CHECK( t, mt2c.min_voice_active_bits > 0u && mt2c.min_vision_active_bits > 0u );
    CHECK( t, mt2c.unmasked_overlap_trials > 0u && mt2c.bg_slice_nonzero == 0u );
    const Mt2cInterferenceReport saved_mt2c = mt2c;
    CHECK( t, run_mt2c_cross_modal_interference( 0u, mt2c ).code() == Errc::Invalid && mt2c.trials == saved_mt2c.trials );
}

void test_mt3_and_mt4_foa_closed_loop( TestRun& t )
{
    Mt3SaccadeReport mt3 {};
    CHECK( t, run_mt3_foa_saccade_latency( kMicrobenchMt3MinTrials, mt3 ).ok() );
    CHECK( t, mt3.pass && mt3.trials == kMicrobenchMt3MinTrials && mt3.success_rate >= 0.95 );
    CHECK( t, mt3.latency_p95_ms <= 150.0 && mt3.drop_rate <= 0.01 && mt3.corollary_discharges > 0u );
    const Mt3SaccadeReport saved_mt3 = mt3;
    CHECK( t, run_mt3_foa_saccade_latency( 0u, mt3 ).code() == Errc::Invalid && mt3.trials == saved_mt3.trials );

    Mt4HoldReport mt4 {};
    CHECK( t, is_mt4_burst_over_80hz( 1000000u, 1000000u + 2u * kMicrobenchMt4StepUs ) );
    CHECK( t, !is_mt4_burst_over_80hz( 1000000u, 1000000u + 3u * kMicrobenchMt4StepUs ) );
    CHECK( t, run_mt4_foa_hold_anti_oscillation( 240u, mt4 ).ok() );
    CHECK( t, mt4.pass && mt4.rms_jitter_px <= 8.0 && mt4.burst_over_80hz == 0u );
    CHECK( t, mt4.osc_over_2hz == 0u && mt4.quiet_watch_return_sec <= 1.0 );
    const Mt4HoldReport saved_mt4 = mt4;
    CHECK( t, run_mt4_foa_hold_anti_oscillation( 5u, mt4 ).code() == Errc::Invalid
                  && mt4.rms_jitter_px == saved_mt4.rms_jitter_px );
}

void test_mt5_soc_budget_evaluator( TestRun& t )
{
    const Mt5SocSnapshot ok_snap { 1.45, 0u, 1e-12, 745472u, 1850.0, 140.0, 0u, 0.25, 62.5 };
    Mt5SocBudgetReport rep {};
    CHECK( t, evaluate_mt5_soc_budget( ok_snap, rep ).ok() && rep.pass && rep.failed_mask == 0u );

    Mt5SocSnapshot s = ok_snap;
    s.biocore_p99_ms = 2.05;
    CHECK( t, evaluate_mt5_soc_budget( s, rep ).ok() && !rep.pass && rep.failed_mask == kMt5FailBiocoreP99 );

    s = ok_snap;
    s.major_page_faults = 1u;
    CHECK( t, evaluate_mt5_soc_budget( s, rep ).ok() && !rep.pass && rep.failed_mask == kMt5FailMajorPf );

    s = ok_snap;
    s.ion_drift_max = 2e-9;
    CHECK( t, evaluate_mt5_soc_budget( s, rep ).ok() && !rep.pass && rep.failed_mask == kMt5FailIonDrift );

    s = ok_snap;
    s.w_hot_bytes = 786433u;
    CHECK( t, evaluate_mt5_soc_budget( s, rep ).ok() && !rep.pass && rep.failed_mask == kMt5FailWHot );

    s = ok_snap;
    s.mem_available_mib = 999.5;
    CHECK( t, evaluate_mt5_soc_budget( s, rep ).ok() && !rep.pass && rep.failed_mask == kMt5FailMemAvail );

    s = ok_snap;
    s.voice_barge_in_ms = 200.0;
    CHECK( t, evaluate_mt5_soc_budget( s, rep ).ok() && !rep.pass && rep.failed_mask == kMt5FailVoiceBargeIn );

    s = ok_snap;
    s.rknpu_dma_errors = 1u;
    CHECK( t, evaluate_mt5_soc_budget( s, rep ).ok() && !rep.pass && rep.failed_mask == kMt5FailRknpuDma );

    s = ok_snap;
    s.rss_growth_pct = 1.1;
    CHECK( t, evaluate_mt5_soc_budget( s, rep ).ok() && !rep.pass && rep.failed_mask == kMt5FailRssGrowth );

    s = ok_snap;
    s.soc_temp_c = 80.0;
    CHECK( t, evaluate_mt5_soc_budget( s, rep ).ok() && !rep.pass && rep.failed_mask == kMt5FailSocTemp );

    s = ok_snap;
    s = ok_snap;
    s.rss_growth_pct = -0.5;
    CHECK( t, evaluate_mt5_soc_budget( s, rep ).ok() && rep.pass && rep.failed_mask == 0u );

    s = ok_snap;
    s.biocore_p99_ms = std::numeric_limits<double>::quiet_NaN();
    CHECK( t, evaluate_mt5_soc_budget( s, rep ).ok() && !rep.pass && rep.failed_mask == kMt5FailBiocoreP99 );
}

}  // namespace

void test_vision_microbench( TestRun& t )
{
    test_foa_gain_and_wilson_ci( t );
    test_mt1_and_mt2_ablation( t );
    test_mt2c_cross_modal_interference( t );
    test_mt3_and_mt4_foa_closed_loop( t );
    test_mt5_soc_budget_evaluator( t );
}
