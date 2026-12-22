// SPDX-License-Identifier: MIT
// tools/vision_closed_loop_bench.cpp
// PR-W4-11 (PR-VISION-MICROBENCH): 5 deterministic closed-loop vision microtasks (MT-1..MT-5 + MT-2c).

#include <iomanip>
#include <iostream>

#include "vision/vision_microbench.hpp"

namespace
{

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
using light_ai::vision::kMicrobenchFoaDefaultCropMs;
using light_ai::vision::kMicrobenchFoaDefaultFullMs;
using light_ai::vision::kMicrobenchFoaDefaultRgaMs;
using light_ai::vision::kMicrobenchMt2cMinTrials;
using light_ai::vision::kMicrobenchMt3MinTrials;
using light_ai::vision::run_mt1_flicker_and_dark;
using light_ai::vision::run_mt2_two_scene_ablation;
using light_ai::vision::run_mt2c_cross_modal_interference;
using light_ai::vision::run_mt3_foa_saccade_latency;
using light_ai::vision::run_mt4_foa_hold_anti_oscillation;
using light_ai::vision::wilson_ci_95;

const char* pass_str( bool ok ) noexcept
{
    return ok ? "PASS" : "FAIL";
}

}  // namespace

int main()
{
    const double g1 = foa_compute_gain( 1u, kMicrobenchFoaDefaultFullMs, kMicrobenchFoaDefaultCropMs, kMicrobenchFoaDefaultRgaMs );
    const double g2 = foa_compute_gain( 2u, kMicrobenchFoaDefaultFullMs, kMicrobenchFoaDefaultCropMs, kMicrobenchFoaDefaultRgaMs );
    const double g5 = foa_compute_gain( 5u, kMicrobenchFoaDefaultFullMs, kMicrobenchFoaDefaultCropMs, kMicrobenchFoaDefaultRgaMs );

    WilsonInterval w400 {};
    WilsonInterval w1000 {};
    if ( !wilson_ci_95( 0u, 400u, w400 ).ok() || !wilson_ci_95( 3u, 1000u, w1000 ).ok() )
    {
        std::cerr << "vision_closed_loop_bench: wilson_ci_95 failed\n";
        return 1;
    }

    Mt1FlickerDarkReport mt1 {};
    Mt2SeparabilityReport mt2 {};
    Mt2cInterferenceReport mt2c {};
    Mt3SaccadeReport mt3 {};
    Mt4HoldReport mt4 {};
    Mt5SocBudgetReport mt5 {};

    if ( !run_mt1_flicker_and_dark( 18u, mt1 ).ok() || !run_mt2_two_scene_ablation( 16u, mt2 ).ok()
         || !run_mt2c_cross_modal_interference( kMicrobenchMt2cMinTrials, mt2c ).ok()
         || !run_mt3_foa_saccade_latency( kMicrobenchMt3MinTrials, mt3 ).ok()
         || !run_mt4_foa_hold_anti_oscillation( 240u, mt4 ).ok() )
    {
        std::cerr << "vision_closed_loop_bench: benchmark execution error\n";
        return 1;
    }

    const Mt5SocSnapshot ref_soc { 1.45, 0u, 1.2e-12, 745472u, 1850.0, 140.0, 0u, 0.25, 62.5 };
    if ( !evaluate_mt5_soc_budget( ref_soc, mt5 ).ok() )
    {
        std::cerr << "vision_closed_loop_bench: mt5 evaluation error\n";
        return 1;
    }

    const bool all_ok = mt1.pass && mt2.pass && mt2c.pass && mt3.pass && mt4.pass && mt5.pass;

    std::cout << std::fixed << std::setprecision( 4 );
    std::cout << "FOA_GAIN: 1:1=" << g1 << "x 1:2=" << g2 << "x 1:5=" << g5 << "x\n";
    std::cout << "WILSON95: 0/400_upper=" << w400.upper << " 3/1000_upper=" << w1000.upper << "\n";
    std::cout << "MT-1 [" << pass_str( mt1.pass ) << "] dark_max_na=" << mt1.dark_frame_max_na
              << " flicker_rms_na=" << mt1.flicker_rms_na << " settled=" << mt1.dark_settled_frames << "/"
              << mt1.flicker_settled_frames << " bg_nz=" << mt1.bg_slice_nonzero << "\n";
    std::cout << "MT-2 [" << pass_str( mt2.pass ) << "] ret_gap=" << mt2.retina_only.gap
              << " ven_gap=" << mt2.retina_plus_ventral.gap << " ven_intra=" << mt2.retina_plus_ventral.intra_cos
              << " ven_inter=" << mt2.retina_plus_ventral.inter_cos << "\n";
    std::cout << "MT-2c [" << pass_str( mt2c.pass ) << "] n=" << mt2c.trials << " fa=" << mt2c.fa_count
              << " fa_upper=" << mt2c.fa_ci.upper << " max_dJ=" << mt2c.max_delta_jaccard
              << " unmasked_ov=" << mt2c.unmasked_overlap_trials << "\n";
    std::cout << "MT-3 [" << pass_str( mt3.pass ) << "] succ=" << mt3.successes << "/" << mt3.trials
              << " p95_ms=" << mt3.latency_p95_ms << " drop=" << mt3.drop_rate << " cd=" << mt3.corollary_discharges << "\n";
    std::cout << "MT-4 [" << pass_str( mt4.pass ) << "] rms_px=" << mt4.rms_jitter_px
              << " burst80=" << mt4.burst_over_80hz << " osc=" << mt4.osc_over_2hz
              << " quiet_s=" << mt4.quiet_watch_return_sec << "\n";
    std::cout << "MT-5 [SYNTHETIC_REF_SOC] [" << pass_str( mt5.pass ) << "] failed_mask=0x" << std::hex << mt5.failed_mask
              << std::dec << "\n";
    std::cout << "OVERALL: " << pass_str( all_ok ) << "\n";
    return all_ok ? 0 : 1;
}
