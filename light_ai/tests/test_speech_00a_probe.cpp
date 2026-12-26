// SPDX-License-Identifier: MIT
// tests/test_speech_00a_probe.cpp
// Unit tests for PR-SPEECH-00a (Experiment A, Entry 096 mandatory fixes).

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>

#include "check.hpp"
#include "speech_00a_probe_lib.hpp"
#include "suites.hpp"

namespace
{

void test_words_non_unique_first_unit( TestRun& t )
{
    // Entry 096 fix #1: (0,1), (0,3), (2,1), (2,3) -> u1 does NOT determine u2.
    CHECK_EQ( t, speech_00a::kTargetWords[0].u1, 0u );
    CHECK_EQ( t, speech_00a::kTargetWords[0].u2, 1u );
    CHECK_EQ( t, speech_00a::kTargetWords[1].u1, 0u );
    CHECK_EQ( t, speech_00a::kTargetWords[1].u2, 3u );
    CHECK_EQ( t, speech_00a::kTargetWords[2].u1, 2u );
    CHECK_EQ( t, speech_00a::kTargetWords[2].u2, 1u );
    CHECK_EQ( t, speech_00a::kTargetWords[3].u1, 2u );
    CHECK_EQ( t, speech_00a::kTargetWords[3].u2, 3u );
}

void test_fresh_noise_per_eval_trial( TestRun& t )
{
    // Entry 096 fix #3: every eval trial gets fresh deterministic noise.
    const uint64_t base = speech_00a::make_word_template_mask( 0u, speech_00a::kSeed1 );
    uint32_t distinct = 0u;
    std::array<uint64_t, 16> masks {};
    for ( uint32_t i = 0u; i < 16u; ++i )
    {
        masks[i] = speech_00a::sample_noisy_word_mask( base, speech_00a::kSeed1, 0x9999uLL, i, 2u );
        CHECK_EQ( t, static_cast<uint32_t>( __builtin_popcountll( masks[i] ) ), speech_00a::kSdrActiveBits );
        bool seen = false;
        for ( uint32_t j = 0u; j < i; ++j )
        {
            if ( masks[j] == masks[i] )
            {
                seen = true;
            }
        }
        distinct += seen ? 0u : 1u;
    }
    CHECK( t, distinct >= 14u );
    const uint64_t replay = speech_00a::sample_noisy_word_mask( base, speech_00a::kSeed1, 0x9999uLL, 7u, 2u );
    CHECK_EQ( t, replay, masks[7] );
}

void test_int4_plastic_moves_under_da( TestRun& t )
{
    // Verify Int4Plastic is NOT frozen by quantization deadzone (accumulates fractional updates).
    speech_00a::LocalSynapsePool pool {};
    speech_00a::init_local_synapse_pool( speech_00a::ConnectionType::Int4Plastic, speech_00a::kDensityLow,
                                         speech_00a::kSeed1, pool );
    const uint64_t hash_before = speech_00a::hash_local_pool( pool );
    for ( uint32_t step = 0u; step < 40u; ++step )
    {
        for ( speech_00a::LocalEdge& e : pool.edges )
        {
            e.elig = 1.0;
        }
        speech_00a::apply_local_da_stdp( pool, speech_00a::kDaPos, true );
    }
    const uint64_t hash_after = speech_00a::hash_local_pool( pool );
    CHECK( t, hash_after != hash_before );
}

void test_verdict_baselines_and_safety_gates( TestRun& t )
{
    // Entry 096 fix #2: PASS requires exact >= 75% AND Wilson 95% CI low > 50%.
    CHECK( t, std::fabs( speech_00a::kBaselineRandom16 - 0.0625 ) < 1e-12 );
    CHECK( t, std::fabs( speech_00a::kBaselineWordSet4 - 0.25 ) < 1e-12 );
    CHECK( t, std::fabs( speech_00a::kBaselineOneStep2 - 0.50 ) < 1e-12 );

    const speech_00a::EvalMetrics mid {};
    speech_00a::EvalMetrics fin {};
    speech_00a::EvalMetrics ctrl {};
    fin.exact_pair_acc = speech_00a::compute_wilson_95( 640u, 800u );
    fin.step1_acc = speech_00a::compute_wilson_95( 700u, 800u );
    fin.step2_given_step1_acc = speech_00a::compute_wilson_95( 640u, 700u );
    fin.entropy_bits = 1.95;
    fin.unique_pairs_used = 4u;
    ctrl.exact_pair_acc = speech_00a::compute_wilson_95( 50u, 800u );
    ctrl.step1_acc = speech_00a::compute_wilson_95( 200u, 800u );
    ctrl.step2_acc = speech_00a::compute_wilson_95( 200u, 800u );
    CHECK( t, fin.exact_pair_acc.low > 0.50 );
    CHECK( t, speech_00a::classify_lesson_verdict( mid, fin, ctrl, ctrl, ctrl, 0.0, 0u ) == speech_00a::Verdict::Pass );

    // Small N where exact == 75% (3/4) but Wilson CI low <= 50% must NOT pass.
    speech_00a::EvalMetrics small_n = fin;
    small_n.exact_pair_acc = speech_00a::compute_wilson_95( 3u, 4u );
    CHECK( t, small_n.exact_pair_acc.low <= 0.50 );
    CHECK( t, speech_00a::classify_lesson_verdict( mid, small_n, ctrl, ctrl, ctrl, 0.0, 0u ) !=
                  speech_00a::Verdict::Pass );

    // NaN ion drift or training-phase seizure must trigger Kill.
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    CHECK( t, speech_00a::classify_lesson_verdict( mid, fin, ctrl, ctrl, ctrl, nan_val, 0u ) ==
                  speech_00a::Verdict::Kill );
    CHECK( t, speech_00a::classify_lesson_verdict( mid, fin, ctrl, ctrl, ctrl, 0.0, 1u ) ==
                  speech_00a::Verdict::Kill );
}

void test_sieve_selection_and_fault_rejection( TestRun& t )
{
    std::array<speech_00a::CellResult, 4> les {};
    std::array<speech_00a::CellResult, 4> shf {};
    for ( std::size_t i = 0u; i < 4u; ++i )
    {
        les[i].cfg.conn_type = speech_00a::kAllConnTypes[i];
        les[i].executed = true;
        shf[i].cfg.conn_type = speech_00a::kAllConnTypes[i];
        shf[i].executed = true;
        shf[i].ckpt_final.exact_pair_acc.mean = 0.0625;
    }
    les[0].ckpt_final.exact_pair_acc.mean = 0.25;
    les[1].ckpt_final.exact_pair_acc.mean = 0.35;
    les[2].ckpt_final.exact_pair_acc.mean = 0.55;
    les[3].ckpt_final.exact_pair_acc.mean = 0.80;
    const speech_00a::SieveSelection sel = speech_00a::select_sieve_winner( les, shf );
    CHECK( t, sel.valid );
    CHECK( t, sel.winner == speech_00a::ConnectionType::Int16Delta );
    CHECK( t, std::fabs( sel.winner_margin - 0.7375 ) < 1e-9 );

    // Shuffled seizure disqualifies candidate 3 -> candidate 2 must win.
    shf[3].seizure_count = 1u;
    const speech_00a::SieveSelection sel2 = speech_00a::select_sieve_winner( les, shf );
    CHECK( t, sel2.valid );
    CHECK( t, sel2.winner == speech_00a::ConnectionType::Int4Plastic );

    // NaN drift on all candidates -> selection must be invalid (fail-closed).
    for ( std::size_t i = 0u; i < 4u; ++i )
    {
        les[i].ion_drift_max = std::numeric_limits<double>::quiet_NaN();
    }
    const speech_00a::SieveSelection sel_none = speech_00a::select_sieve_winner( les, shf );
    CHECK( t, !sel_none.valid );
}

void test_eval_does_not_mutate_pool( TestRun& t )
{
    biocore::CpuNeonFp64Backend backend {};
    CHECK( t, speech_00a::init_biocore_256( backend ).ok() );
    speech_00a::LocalSynapsePool pool {};
    speech_00a::init_local_synapse_pool( speech_00a::ConnectionType::Int16Delta, speech_00a::kDensityLow,
                                         speech_00a::kSeed1, pool );
    std::array<uint64_t, speech_00a::kNumWords> templates {};
    for ( uint32_t w = 0u; w < speech_00a::kNumWords; ++w )
    {
        templates[w] = speech_00a::make_word_template_mask( w, speech_00a::kSeed1 );
    }
    speech_00a::CellConfig cfg {};
    cfg.eval_per_word = 1u;
    cfg.step_windows = 1u;
    const uint64_t h_before = speech_00a::hash_local_pool( pool );
    speech_00a::EvalMetrics em {};
    CHECK( t, speech_00a::evaluate_cell( backend, pool, templates, cfg, 0x7777uLL, em ).ok() );
    CHECK_EQ( t, speech_00a::hash_local_pool( pool ), h_before );
    for ( const speech_00a::LocalEdge& e : pool.edges )
    {
        CHECK( t, e.elig == 0.0 );
    }
}

void test_mini_sieve_biocore_end_to_end( TestRun& t )
{
    // Tiny deterministic end-to-end smoke on real CpuNeonFp64Backend (256N, Variant B).
    speech_00a::SieveRunConfig cfg {};
    cfg.train_trials = 4u;
    cfg.eval_per_word = 1u;
    cfg.step_windows = 1u;
    speech_00a::SieveReport rep {};
    const Status st = speech_00a::run_sieve_experiment( cfg, rep );
    CHECK( t, st.ok() );
    CHECK( t, rep.selection.valid );
    // 4 conn types x 2 densities x 3 seeds x 4 modes = 96 entries in full matrix.
    CHECK_EQ( t, rep.cells.size(), 96u );
    uint32_t exec_cnt = 0u;
    uint32_t skip_cnt = 0u;
    for ( const speech_00a::CellResult& c : rep.cells )
    {
        if ( c.executed )
        {
            ++exec_cnt;
            CHECK( t, c.verdict != speech_00a::Verdict::SkippedSieve );
            CHECK_EQ( t, c.ckpt_mid.total_trials, 4u );
            CHECK( t, c.ion_drift_max <= speech_00a::kMaxIonDrift );
            CHECK_EQ( t, c.seizure_count, 0u );
        }
        else
        {
            ++skip_cnt;
            CHECK( t, c.verdict == speech_00a::Verdict::SkippedSieve );
        }
    }
    CHECK( t, exec_cnt >= 28u );
    CHECK( t, skip_cnt > 0u );
    std::ostringstream oss;
    speech_00a::write_report_json( oss, rep );
    const std::string json = oss.str();
    CHECK( t, json.find( "\"step2_given_step1_acc\"" ) != std::string::npos );
    CHECK( t, json.find( "\"one_step_2\": 0.500000" ) != std::string::npos );
    CHECK( t, json.find( "\"SKIPPED_SIEVE\"" ) != std::string::npos );
    CHECK( t, json.find( "\"CONTROL\"" ) != std::string::npos );
}

}  // namespace

void test_speech_00a_probe( TestRun& t )
{
    test_words_non_unique_first_unit( t );
    test_fresh_noise_per_eval_trial( t );
    test_int4_plastic_moves_under_da( t );
    test_verdict_baselines_and_safety_gates( t );
    test_sieve_selection_and_fault_rejection( t );
    test_eval_does_not_mutate_pool( t );
    test_mini_sieve_biocore_end_to_end( t );
}
