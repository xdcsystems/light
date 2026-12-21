// SPDX-License-Identifier: MIT
// tests/test_ec_index_calib_sprt.cpp
// Unit and calibration gate tests for PR-W4-08 (PR-EC-INDEX-CALIB-SPRT).

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "app/memory_index_bridge.hpp"
#include "audio/ec_index_calib_sprt.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{

using light_ai::app::MemoryBridgeEntry;
using light_ai::app::MemoryIndexBridge;
using light_ai::app::kMemoryModalityVision;
using light_ai::app::kMemoryModalityVoice;
using light_ai::audio::CvParityReport;
using light_ai::audio::EcCalibMetrics;
using light_ai::audio::EcIndexConfig;
using light_ai::audio::EcIndexTable;
using light_ai::audio::IntentRecallResult;
using light_ai::audio::RivalryReport;
using light_ai::audio::SdrCode;
using light_ai::audio::SprtConfig;
using light_ai::audio::SprtDecision;
using light_ai::audio::SprtEvalReport;
using light_ai::audio::ThreeTurnDialogueReport;
using light_ai::audio::WaldSprtReadout;
using light_ai::audio::WilsonCi;
using light_ai::audio::compute_gini_coefficient;
using light_ai::audio::compute_wilson_95_ci;
using light_ai::audio::evaluate_rivalry;
using light_ai::audio::evaluate_sprt_asn_and_fa;
using light_ai::audio::kEcInterfaceBudgetBytes;
using light_ai::audio::kEcInterfaceBytes;
using light_ai::audio::kEcProtocolDays;
using light_ai::audio::kSprtAlpha;
using light_ai::audio::kSprtBeta;
using light_ai::audio::kSprtExpectedSnH1;
using light_ai::audio::kSprtLnA;
using light_ai::audio::kSprtLnB;
using light_ai::audio::kSprtMinMuP50Fast;
using light_ai::audio::kSprtMinMuP50Max;
using light_ai::audio::kSprtMinNegWindows;
using light_ai::audio::run_5fold_stratified_cv;
using light_ai::audio::run_three_turn_recall_dialogue;
using light_ai::audio::synthesize_intent_sdr;
using light_ai::audio::trigger_intent_recall;

void build_test_dataset( const uint32_t num_intents, const uint32_t num_days, const uint32_t utts_per_day,
                         const uint32_t day_offset, const uint64_t seed,
                         std::vector<SdrCode>& sdrs, std::vector<uint32_t>& labels )
{
    sdrs.clear();
    labels.clear();
    uint64_t rng = seed;
    for ( uint32_t day = 0u; day < num_days; ++day )
    {
        for ( uint32_t intent = 0u; intent < num_intents; ++intent )
        {
            for ( uint32_t u = 0u; u < utts_per_day; ++u )
            {
                sdrs.push_back( synthesize_intent_sdr( intent, num_intents, day_offset + day, 0.20, rng ) );
                labels.push_back( intent );
            }
        }
    }
}

void check_wald_constants_and_wilson_gini( TestRun& t ) noexcept
{
    const double calc_ln_a = std::log( ( 1.0 - kSprtBeta ) / kSprtAlpha );
    const double calc_ln_b = std::log( kSprtBeta / ( 1.0 - kSprtAlpha ) );
    const double calc_esn = ( ( 1.0 - kSprtBeta ) * calc_ln_a ) + ( kSprtBeta * calc_ln_b );
    CHECK( t, std::fabs( kSprtLnA - calc_ln_a ) < 1.0e-9 );
    CHECK( t, std::fabs( kSprtLnB - calc_ln_b ) < 1.0e-9 );
    CHECK( t, std::fabs( kSprtExpectedSnH1 - calc_esn ) < 1.0e-9 );
    CHECK( t, std::fabs( kSprtMinMuP50Fast - ( calc_esn / 15.0 ) ) < 1.0e-9 );
    CHECK( t, std::fabs( kSprtMinMuP50Max - ( calc_esn / 30.0 ) ) < 1.0e-9 );

    const WilsonCi fa_ci = compute_wilson_95_ci( 0u, kSprtMinNegWindows );
    CHECK( t, fa_ci.rate == 0.0 );
    CHECK( t, fa_ci.upper > 0.00035 && fa_ci.upper < 0.00042 );

    const std::array<uint32_t, 4> equal_counts { 10u, 10u, 10u, 10u };
    const std::array<uint32_t, 4> skewed_counts { 0u, 0u, 0u, 40u };
    CHECK( t, compute_gini_coefficient( equal_counts.data(), equal_counts.size() ) < 1.0e-9 );
    CHECK( t, compute_gini_coefficient( skewed_counts.data(), skewed_counts.size() ) > 0.70 );
}

void check_sprt_fail_closed_and_clarify_only( TestRun& t ) noexcept
{
    WaldSprtReadout sprt;
    SprtConfig bad {};
    bad.alpha = 0.0;
    CHECK( t, !sprt.configure( bad ).ok() );
    SprtConfig bad_ln {};
    bad_ln.ln_a = 1.0;
    CHECK( t, !sprt.configure( bad_ln ).ok() );
    CHECK( t, !sprt.configured() );

    const SprtConfig cfg {};
    CHECK( t, sprt.configure( cfg ).ok() );

    SprtDecision dec = SprtDecision::Undecided;
    CHECK( t, !sprt.step_window( std::numeric_limits<double>::quiet_NaN(), 0.8, 0.2, dec ).ok() );
    CHECK( t, !sprt.step_window( 0.5, 1.5, 0.2, dec ).ok() );
    CHECK( t, !sprt.step_window( 0.5, 0.8, -0.1, dec ).ok() );
    CHECK( t, sprt.state().windows == 0u );

    // Timeout with ambiguous margin -> FallbackClarifyOnly, NEVER blind recall.
    for ( uint32_t w = 0u; w < cfg.max_windows_p95; ++w )
    {
        CHECK( t, sprt.step_window( 0.05, 0.70, 0.05, dec ).ok() );
    }
    CHECK( t, dec == SprtDecision::FallbackClarifyOnly );
    CHECK( t, !sprt.state().trigger_recall );
    CHECK( t, sprt.state().clarify_only );

    MemoryIndexBridge bridge;
    MemoryBridgeEntry rec {};
    rec.tier0_key = 0x12345ULL;
    rec.tier1_attr_id = 7u;
    rec.sqlite_rowid = 1;
    rec.source_trust = 1u;
    rec.context_modality = kMemoryModalityVoice;
    CHECK( t, bridge.insert( rec ).ok() );

    IntentRecallResult clarify_res {};
    CHECK( t, trigger_intent_recall( sprt, rec.tier0_key, kMemoryModalityVoice, bridge, clarify_res ).ok() );
    CHECK( t, !clarify_res.recalled );
    CHECK( t, clarify_res.clarify_required );

    // Now drive to AcceptH1Recall and verify modality-gated recall.
    sprt.reset();
    dec = SprtDecision::Undecided;
    for ( uint32_t w = 0u; w < 10u && dec != SprtDecision::AcceptH1Recall; ++w )
    {
        CHECK( t, sprt.step_window( 0.80, 0.92, 0.35, dec ).ok() );
    }
    CHECK( t, dec == SprtDecision::AcceptH1Recall );
    CHECK( t, sprt.state().trigger_recall );

    IntentRecallResult ok_res {};
    CHECK( t, trigger_intent_recall( sprt, rec.tier0_key, kMemoryModalityVoice, bridge, ok_res ).ok() );
    CHECK( t, ok_res.recalled );
    CHECK( t, ok_res.entry.tier0_key == rec.tier0_key );

    IntentRecallResult bad_mod {};
    CHECK( t, !trigger_intent_recall( sprt, rec.tier0_key, kMemoryModalityVision, bridge, bad_mod ).ok() );
    CHECK( t, !bad_mod.recalled );
}

void check_ec_index_cv_int8_and_budget( TestRun& t )
{
    EcIndexTable bad_tbl;
    EcIndexConfig bad_cfg {};
    bad_cfg.num_intents = 8u;
    bad_cfg.s_max = 4u;
    CHECK( t, !bad_tbl.configure( bad_cfg ).ok() );

    std::vector<SdrCode> train_x;
    std::vector<uint32_t> train_y;
    std::vector<SdrCode> test_x;
    std::vector<uint32_t> test_y;
    build_test_dataset( 8u, kEcProtocolDays, 8u, 0u, 0x5EED408ULL, train_x, train_y );
    build_test_dataset( 8u, 3u, 8u, kEcProtocolDays, 0x6F0E519ULL, test_x, test_y );

    EcIndexTable learnable;
    EcIndexConfig cfg {};
    cfg.num_intents = 8u;
    cfg.use_learnable_out_lists = true;
    CHECK( t, learnable.configure( cfg ).ok() );
    CHECK( t, !learnable.trained() );
    CHECK( t, !learnable.train_out_lists( train_x.data(), train_y.data(), 10u, 0x111ULL ).ok() );
    CHECK( t, learnable.interface_bytes() == kEcInterfaceBytes );
    CHECK( t, learnable.interface_bytes() <= kEcInterfaceBudgetBytes );
    CHECK( t, learnable.train_out_lists( train_x.data(), train_y.data(), train_x.size(), 0x111ULL ).ok() );
    CHECK( t, learnable.trained() );

    EcCalibMetrics m_learn {};
    CHECK( t, learnable.measure_metrics( test_x.data(), test_y.data(), test_x.size(), true, m_learn ).ok() );
    CHECK( t, m_learn.budget_ok );
    CHECK( t, m_learn.gini_overall <= cfg.max_gini );

    EcIndexTable random_idx;
    EcIndexConfig rcfg = cfg;
    rcfg.use_learnable_out_lists = false;
    CHECK( t, random_idx.configure( rcfg ).ok() );
    CHECK( t, random_idx.train_out_lists( train_x.data(), train_y.data(), train_x.size(), 0x222ULL ).ok() );
    EcCalibMetrics m_rand {};
    CHECK( t, random_idx.measure_metrics( test_x.data(), test_y.data(), test_x.size(), true, m_rand ).ok() );
    CHECK( t, m_learn.c_rc > m_rand.c_rc );

    CvParityReport cv {};
    CvParityReport cv_rand {};
    CHECK( t, run_5fold_stratified_cv( train_x.data(), train_y.data(), train_x.size(), 8u, true, 0x333ULL, cv ).ok() );
    CHECK( t,
           run_5fold_stratified_cv( train_x.data(), train_y.data(), train_x.size(), 8u, false, 0x334ULL, cv_rand ).ok() );
    CHECK( t, cv.cv_pass );
    CHECK( t, cv.parity_pass );
    CHECK( t, cv.int8_acc > cv_rand.int8_acc );
}

void check_sprt_eval_rivalry_and_dialogue( TestRun& t )
{
    std::vector<SdrCode> train_x;
    std::vector<uint32_t> train_y;
    build_test_dataset( 8u, kEcProtocolDays, 8u, 0u, 0x5EED408ULL, train_x, train_y );
    EcIndexTable index;
    EcIndexConfig icfg {};
    icfg.num_intents = 8u;
    CHECK( t, index.configure( icfg ).ok() );

    const SprtConfig cfg {};
    MemoryIndexBridge bridge;
    ThreeTurnDialogueReport dlg {};
    CHECK( t, !run_three_turn_recall_dialogue( index, bridge, cfg, 5u, 0x777ULL, dlg ).ok() );
    CHECK( t, index.train_out_lists( train_x.data(), train_y.data(), train_x.size(), 0x666ULL ).ok() );

    SprtEvalReport sp {};
    CHECK( t, evaluate_sprt_asn_and_fa( index, cfg, 120u, kSprtMinNegWindows, 0.18, 0x444ULL, sp ).ok() );
    CHECK( t, sp.pass );
    CHECK( t, sp.false_alarms == 0u );
    CHECK( t, sp.p95_ms <= 300.0 );

    RivalryReport riv {};
    CHECK( t, evaluate_rivalry( index, cfg, 40u, 0x555ULL, riv ).ok() );
    CHECK( t, riv.pass );
    CHECK( t, riv.ambig_blind_recalls == 0u );
    CHECK( t, riv.double_triggers == 0u );

    CHECK( t, run_three_turn_recall_dialogue( index, bridge, cfg, 30u, 0x777ULL, dlg ).ok() );
    CHECK( t, dlg.pass );
    CHECK( t, dlg.turn2_false_alarms == 0u );
    CHECK( t, dlg.turn3_recalls_ok == 30u );
    CHECK( t, dlg.turn3_p95_ms <= 300.0 );
}

}  // namespace

void test_ec_index_calib_sprt( TestRun& t )
{
    check_wald_constants_and_wilson_gini( t );
    check_sprt_fail_closed_and_clarify_only( t );
    check_ec_index_cv_int8_and_budget( t );
    check_sprt_eval_rivalry_and_dialogue( t );
}
