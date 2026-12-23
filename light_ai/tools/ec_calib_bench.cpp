// SPDX-License-Identifier: MIT
// tools/ec_calib_bench.cpp
// PR-W4-08 (PR-EC-INDEX-CALIB-SPRT) calibration stand:
// 1-week protocol (>= 50 records/intent), learnable vs random out-lists on held-out split,
// empirical C_RC/C_HBP, Gini stratification, 5-fold stratified CV >= 85% (Wilson 95% CI),
// INT8 parity <= 2 pp, Wald SPRT ASN/p95 <= 300 ms + 0 FA on >= 10^4 hard-negative windows,
// rivalry test, and 3-turn dialogue.

#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

#include "app/memory_index_bridge.hpp"
#include "audio/ec_index_calib_sprt.hpp"
#include "biocore/area_registry.hpp"
#include "biocore/ec_gini_allocator.hpp"

namespace
{

using light_ai::app::MemoryIndexBridge;
using light_ai::audio::CvParityReport;
using light_ai::audio::EcCalibMetrics;
using light_ai::audio::EcIndexConfig;
using light_ai::audio::EcIndexTable;
using light_ai::audio::RivalryReport;
using light_ai::audio::SdrCode;
using light_ai::audio::SprtConfig;
using light_ai::audio::SprtEvalReport;
using light_ai::audio::ThreeTurnDialogueReport;
using light_ai::audio::kEcBenchBudgetBytes;
using light_ai::audio::kEcProtocolDays;
using light_ai::audio::kSprtMinNegWindows;
using light_ai::audio::synthesize_intent_sdr;

constexpr uint32_t kBenchIntents = 8u;
constexpr uint32_t kBenchUttsPerIntentPerDay = 8u;  // 7 * 8 = 56 >= 50 records/intent
constexpr uint32_t kBenchTestDays = 3u;
constexpr uint32_t kBenchNegWindows = 12000u;       // >= 10,000 negative windows
constexpr uint32_t kBenchPosTrials = 200u;
constexpr uint32_t kBenchRivalryPerAlpha = 60u;
constexpr uint32_t kBenchDialogueEpisodes = 50u;

void build_split_dataset( const uint32_t num_days, const uint32_t day_offset, const uint64_t seed,
                          std::vector<SdrCode>& out_sdrs, std::vector<uint32_t>& out_labels )
{
    const std::size_t total = static_cast<std::size_t>( kBenchIntents ) *
                              static_cast<std::size_t>( num_days ) *
                              static_cast<std::size_t>( kBenchUttsPerIntentPerDay );
    out_sdrs.clear();
    out_labels.clear();
    out_sdrs.reserve( total );
    out_labels.reserve( total );
    uint64_t rng = seed;
    for ( uint32_t d = 0u; d < num_days; ++d )
    {
        for ( uint32_t intent = 0u; intent < kBenchIntents; ++intent )
        {
            for ( uint32_t u = 0u; u < kBenchUttsPerIntentPerDay; ++u )
            {
                out_sdrs.push_back( synthesize_intent_sdr( intent, kBenchIntents, day_offset + d, 0.22, rng ) );
                out_labels.push_back( intent );
            }
        }
    }
}

bool train_and_eval_index( const bool use_learnable, const uint64_t seed,
                           const std::vector<SdrCode>& train_x, const std::vector<uint32_t>& train_y,
                           const std::vector<SdrCode>& test_x, const std::vector<uint32_t>& test_y,
                           EcIndexTable& table, EcCalibMetrics& out_metrics ) noexcept
{
    EcIndexConfig cfg {};
    cfg.num_intents = kBenchIntents;
    cfg.use_learnable_out_lists = use_learnable;
    if ( !table.configure( cfg ).ok() )
    {
        return false;
    }
    if ( !table.train_out_lists( train_x.data(), train_y.data(), train_x.size(), seed ).ok() )
    {
        return false;
    }
    return table.measure_metrics( test_x.data(), test_y.data(), test_x.size(), true, out_metrics ).ok();
}

void print_bench_summary( const bool all_ok, const std::size_t est_bytes,
                          const EcCalibMetrics& m_learn, const EcCalibMetrics& m_rand,
                          const CvParityReport& cv_learn, const CvParityReport& cv_rand,
                          const SprtEvalReport& sprt_rep, const RivalryReport& riv,
                          const ThreeTurnDialogueReport& dlg )
{
    std::cout << std::fixed << std::setprecision( 4 );
    std::cout << "ec_calib_bench: " << ( all_ok ? "PASS" : "FAIL" ) << "\n";
    std::cout << "  ec_interface_bytes=" << m_learn.interface_bytes << " (<= 2401239 B / 2.29 MiB)\n";
    std::cout << "  stand_est_bytes=" << est_bytes << " (<= 16 MiB, 0 CMA)\n";
    std::cout << "  heldout learnable C_RC=" << m_learn.c_rc << " vs random C_RC=" << m_rand.c_rc
              << " C_HBP=" << m_learn.c_hbp << " gini=" << m_learn.gini_overall << "\n";
    std::cout << "  5fold_cv learnable fp32=" << cv_learn.fp32_acc << " [" << cv_learn.fp32_ci.lower << ", "
              << cv_learn.fp32_ci.upper << "] int8=" << cv_learn.int8_acc
              << " parity_drop_pp=" << cv_learn.parity_drop_pp << " vs random_cv=" << cv_rand.int8_acc << "\n";
    std::cout << "  sprt mu=" << sprt_rep.mean_mu_per_win << " p50_ms=" << sprt_rep.p50_ms
              << " p95_ms=" << sprt_rep.p95_ms << " fa=" << sprt_rep.false_alarms << "/"
              << sprt_rep.neg_windows_tested << " (wilson_hi=" << sprt_rep.fa_ci.upper << ")\n";
    std::cout << "  rivalry ambig_clarify=" << riv.ambig_clarify_count << " ambig_blind=" << riv.ambig_blind_recalls
              << " double=" << riv.double_triggers << " clean_wins=" << riv.clean_wins << "\n";
    std::cout << "  dialogue3 ep=" << dlg.episodes_tested << " t2_fa=" << dlg.turn2_false_alarms
              << " t3_ok=" << dlg.turn3_recalls_ok << " t3_p95_ms=" << dlg.turn3_p95_ms << "\n";
}

bool run_w4_index_and_cv( EcIndexTable& learnable, EcCalibMetrics& m_learn, EcCalibMetrics& m_rand,
                          CvParityReport& cv_learn, CvParityReport& cv_rand, std::size_t& out_est_bytes )
{
    std::vector<SdrCode> train_x;
    std::vector<uint32_t> train_y;
    std::vector<SdrCode> test_x;
    std::vector<uint32_t> test_y;
    build_split_dataset( kEcProtocolDays, 0u, 0xA05A04082026ULL, train_x, train_y );
    build_split_dataset( kBenchTestDays, kEcProtocolDays, 0xB16B05093137ULL, test_x, test_y );

    EcIndexTable random_idx;
    const bool idx_ok =
        train_and_eval_index( true, 0x1001ULL, train_x, train_y, test_x, test_y, learnable, m_learn ) &&
        train_and_eval_index( false, 0x2002ULL, train_x, train_y, test_x, test_y, random_idx, m_rand );
    const bool cv_ok =
        light_ai::audio::run_5fold_stratified_cv( train_x.data(), train_y.data(), train_x.size(),
                                                  kBenchIntents, true, 0x3003ULL, cv_learn )
            .ok() &&
        light_ai::audio::run_5fold_stratified_cv( train_x.data(), train_y.data(), train_x.size(),
                                                  kBenchIntents, false, 0x3004ULL, cv_rand )
            .ok();
    out_est_bytes = learnable.interface_bytes() + random_idx.interface_bytes() +
                    ( ( train_x.size() + test_x.size() ) * ( sizeof( SdrCode ) + sizeof( uint32_t ) ) );
    return idx_ok && cv_ok;
}

bool run_sprt_stages( const EcIndexTable& learnable, SprtEvalReport& sprt_rep, RivalryReport& riv,
                      ThreeTurnDialogueReport& dlg ) noexcept
{
    const SprtConfig sprt_cfg {};
    MemoryIndexBridge bridge;
    return light_ai::audio::evaluate_sprt_asn_and_fa( learnable, sprt_cfg, kBenchPosTrials, kBenchNegWindows,
                                                      0.18, 0x4004ULL, sprt_rep )
               .ok() &&
           light_ai::audio::evaluate_rivalry( learnable, sprt_cfg, kBenchRivalryPerAlpha, 0x5005ULL, riv ).ok() &&
           light_ai::audio::run_three_turn_recall_dialogue( learnable, bridge, sprt_cfg, kBenchDialogueEpisodes,
                                                            0x6006ULL, dlg )
               .ok();
}

bool run_w7_gini_calibration( biocore::EcCalibResult& out_res ) noexcept
{
    biocore::AreaRegistry reg {};
    if ( !reg.init_profile_a1().ok() )
    {
        return false;
    }
    const Status st = biocore::calibrate_ec_gini_params( reg, biocore::EcCalibSearchSpec {}, out_res );
    return st.ok() && out_res.converged && out_res.allocation.gini_in_corridor &&
           ( out_res.allocation.total_edges_assigned == biocore::kEcGiniTotalEdgesDefault ) &&
           out_res.recall.pass;
}

void print_w7_gini_summary( const biocore::EcCalibResult& w7_res )
{
    std::cout << "w7_ec_gini: lambda=" << w7_res.calibrated_lambda
              << " c_rc=" << w7_res.calibrated_c_rc
              << " gini=" << w7_res.allocation.gini
              << " rc_share=" << w7_res.allocation.rich_club_share
              << " rho_eff=" << w7_res.recall.rho_eff
              << " cascade_steps=" << w7_res.recall.cascade_steps
              << " rivalry=" << ( w7_res.recall.rivalry_resolved ? "PASS" : "FAIL" )
              << " total_edges=" << w7_res.allocation.total_edges_assigned << "\n";
}

}  // namespace

int main()
{
    EcIndexTable learnable;
    EcCalibMetrics m_learn {};
    EcCalibMetrics m_rand {};
    CvParityReport cv_learn {};
    CvParityReport cv_rand {};
    std::size_t est_bytes = 0u;
    const bool w4_idx_cv_ok = run_w4_index_and_cv( learnable, m_learn, m_rand, cv_learn, cv_rand, est_bytes );

    SprtEvalReport sprt_rep {};
    RivalryReport riv {};
    ThreeTurnDialogueReport dlg {};
    const bool sprt_ok = run_sprt_stages( learnable, sprt_rep, riv, dlg );

    biocore::EcCalibResult w7_res {};
    const bool w7_ok = run_w7_gini_calibration( w7_res );

    const bool all_ok = w4_idx_cv_ok && sprt_ok && w7_ok && m_learn.budget_ok &&
                        ( est_bytes <= kEcBenchBudgetBytes ) && ( m_learn.c_rc > m_rand.c_rc ) &&
                        ( cv_learn.int8_acc > cv_rand.int8_acc ) &&
                        ( m_learn.gini_overall <= learnable.config().max_gini ) && cv_learn.cv_pass &&
                        cv_learn.parity_pass && sprt_rep.pass &&
                        ( sprt_rep.neg_windows_tested >= kSprtMinNegWindows ) && riv.pass && dlg.pass;

    print_bench_summary( all_ok, est_bytes, m_learn, m_rand, cv_learn, cv_rand, sprt_rep, riv, dlg );
    print_w7_gini_summary( w7_res );
    return all_ok ? 0 : 1;
}
