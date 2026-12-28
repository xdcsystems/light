// SPDX-License-Identifier: MIT
// tests/test_speech_00a_probe.cpp
// Unit tests for PR-SPEECH-00a (Experiment A, Entries 096, 102, 104-106, 109, 110).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "check.hpp"
#include "speech_00a_probe_lib.hpp"
#include "speech_00a_exp_a_lib.hpp"
#include "suites.hpp"

namespace
{

void test_words_non_unique_first_unit( TestRun& t )
{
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
    const uint64_t base = speech_00a::make_word_template_mask( 0u, speech_00a::kDevSeed1 );
    uint32_t distinct = 0u;
    std::array<uint64_t, 16> masks {};
    for ( uint32_t i = 0u; i < 16u; ++i )
    {
        masks[i] = speech_00a::sample_noisy_word_mask( base, speech_00a::kDevSeed1, 0x9999uLL, i, 2u );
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
    const uint64_t replay = speech_00a::sample_noisy_word_mask( base, speech_00a::kDevSeed1, 0x9999uLL, 7u, 2u );
    CHECK_EQ( t, replay, masks[7] );
}

void test_v6_plastic_fraction_and_zero_sum_spike_gated_elig( TestRun& t )
{
    speech_00a::LocalSynapsePool p7 {};
    speech_00a::init_local_synapse_pool( speech_00a::ConnectionType::Int16Delta, speech_00a::kDensityLow,
                                         speech_00a::kPlasticFractionHybrid, speech_00a::kDevSeed1, p7 );
    CHECK( t, !p7.edges.empty() );
    const double frac = static_cast<double>( p7.plastic_edge_count ) / static_cast<double>( p7.edges.size() );
    CHECK( t, std::fabs( frac - speech_00a::kPlasticFractionHybrid ) < 0.01 );

    // B1 (A1): spike-gated eligibility must NOT accumulate when motor_spikes == 0.
    std::array<uint32_t, speech_00a::kPoolNeurons> spikes {};
    spikes[0] = 1u;
    spikes[speech_00a::kHiddenBegin] = 1u;
    speech_00a::update_step_eligibility( p7, spikes, 2u, 0u );
    for ( const double e : p7.readout_elig )
    {
        CHECK( t, e == 0.0 );
    }

    // B1 (A1): with motor_spikes > 0, readout eligibility is zero-sum (+0.75 chosen, -0.25 unchosen).
    speech_00a::update_step_eligibility( p7, spikes, 2u, 10u );
    const double sum_row0 = p7.readout_elig[0] + p7.readout_elig[1] + p7.readout_elig[2] + p7.readout_elig[3];
    CHECK( t, std::fabs( sum_row0 ) < 1e-12 );
    CHECK( t, std::fabs( p7.readout_elig[2] - 0.75 ) < 1e-12 );
    CHECK( t, std::fabs( p7.readout_elig[0] + 0.25 ) < 1e-12 );

    // A5: DaZero (gate_open=true, da=0.0) clears eligibility traces while leaving weights bit-identical;
    // GateZero (gate_open=false, da!=0.0) leaves weights bit-identical without clearing traces.
    const uint64_t h0 = speech_00a::hash_local_pool( p7 );
    speech_00a::apply_local_da_stdp( p7, 0.5, false );
    CHECK_EQ( t, speech_00a::hash_local_pool( p7 ), h0 );
    CHECK( t, std::fabs( p7.readout_elig[2] - 0.75 ) < 1e-12 );
    speech_00a::apply_local_da_stdp( p7, 0.0, true );
    CHECK_EQ( t, speech_00a::hash_local_pool( p7 ), h0 );
    CHECK( t, p7.readout_elig[2] == 0.0 );

    // Apply DA-STDP: readout weights move with non-zero DA while hidden reservoir stays frozen
    // (kHiddenDaLearnRate == 0.0 preserves hidden SDR separation across words).
    speech_00a::update_step_eligibility( p7, spikes, 2u, 10u );
    const std::vector<double> before_readout = p7.readout_w;
    std::vector<int16_t> before_delta( p7.edges.size(), 0 );
    for ( std::size_t i = 0u; i < p7.edges.size(); ++i )
    {
        before_delta[i] = p7.edges[i].delta_q88;
        p7.edges[i].elig = 1.0;
    }
    speech_00a::apply_local_da_stdp( p7, speech_00a::kDaPos, true );
    uint32_t readout_moved = 0u;
    for ( std::size_t i = 0u; i < p7.readout_w.size(); ++i )
    {
        CHECK( t, p7.readout_w[i] >= speech_00a::kWeightMin );
        CHECK( t, p7.readout_w[i] <= speech_00a::kWeightMax );
        if ( std::fabs( p7.readout_w[i] - before_readout[i] ) > 1e-12 )
        {
            ++readout_moved;
        }
    }
    CHECK( t, readout_moved > 0u );
    for ( std::size_t i = 0u; i < p7.edges.size(); ++i )
    {
        CHECK_EQ( t, p7.edges[i].delta_q88, before_delta[i] );
        CHECK( t, p7.edges[i].elig == 0.0 );
    }
}

void test_verdict_baselines_invalid_ties_and_control_validity( TestRun& t )
{
    CHECK( t, std::fabs( speech_00a::kBaselineRandom16 - 0.0625 ) < 1e-12 );
    CHECK( t, std::fabs( speech_00a::kBaselineWordSet4 - 0.25 ) < 1e-12 );
    CHECK( t, std::fabs( speech_00a::kBaselineOneStep2 - 0.50 ) < 1e-12 );

    const speech_00a::EvalMetrics mid {};
    speech_00a::EvalMetrics fin {};
    speech_00a::EvalMetrics ctrl {};
    fin.exact_pair_acc = speech_00a::compute_wilson_95( 680u, 800u );
    fin.step1_acc = speech_00a::compute_wilson_95( 720u, 800u );
    fin.step2_given_step1_acc = speech_00a::compute_wilson_95( 680u, 720u );
    fin.entropy_bits = 1.95;
    fin.unique_pairs_used = 4u;
    fin.hidden_spikes = 100u;
    fin.motor_spikes = 100u;
    fin.tie_rate = 0.02;

    ctrl.exact_pair_acc = speech_00a::compute_wilson_95( 360u, 800u );
    ctrl.hidden_spikes = 100u;
    ctrl.motor_spikes = 100u;
    ctrl.tie_rate = 0.05;
    CHECK( t, ctrl.exact_pair_acc.high < fin.exact_pair_acc.low );
    CHECK( t, speech_00a::classify_lesson_verdict( mid, fin, ctrl, ctrl, ctrl, 0.0, 0u ) == speech_00a::Verdict::Pass );

    // Overlapping control CI blocks PASS.
    speech_00a::EvalMetrics ctrl_overlap = ctrl;
    ctrl_overlap.exact_pair_acc = speech_00a::compute_wilson_95( 650u, 800u );
    CHECK( t, speech_00a::classify_lesson_verdict( mid, fin, ctrl_overlap, ctrl, ctrl, 0.0, 0u ) !=
                  speech_00a::Verdict::Pass );

    // The controls that must learn nothing (Shuffled, DaZero, GateZero) allow up to 50% tie_rate, a lesson only 20%.
    speech_00a::EvalMetrics bad_shuf_tie = ctrl;
    bad_shuf_tie.tie_rate = 0.55;
    CHECK( t, speech_00a::classify_lesson_verdict( mid, fin, bad_shuf_tie, ctrl, ctrl, 0.0, 0u ) ==
                  speech_00a::Verdict::Invalid );
    speech_00a::EvalMetrics untrained_tie_35 = ctrl;
    untrained_tie_35.tie_rate = 0.35;
    CHECK( t, speech_00a::classify_lesson_verdict( mid, fin, untrained_tie_35, untrained_tie_35, untrained_tie_35, 0.0, 0u ) ==
                  speech_00a::Verdict::Pass );
    speech_00a::EvalMetrics untrained_tie_55 = ctrl;
    untrained_tie_55.tie_rate = 0.55;
    CHECK( t, speech_00a::classify_lesson_verdict( mid, fin, ctrl, untrained_tie_55, ctrl, 0.0, 0u ) ==
                  speech_00a::Verdict::Invalid );
    CHECK( t, speech_00a::classify_lesson_verdict( mid, fin, ctrl, ctrl, untrained_tie_55, 0.0, 0u ) ==
                  speech_00a::Verdict::Invalid );
    speech_00a::EvalMetrics bad_ctrl_silent = ctrl;
    bad_ctrl_silent.motor_spikes = 0u;
    CHECK( t, speech_00a::classify_lesson_verdict( mid, fin, ctrl, bad_ctrl_silent, ctrl, 0.0, 0u ) ==
                  speech_00a::Verdict::Invalid );

    // Lesson tie_rate > 20% OR dead hidden/motor layer -> INVALID.
    speech_00a::EvalMetrics high_tie = fin;
    high_tie.tie_rate = 0.25;
    CHECK( t, speech_00a::classify_lesson_verdict( mid, high_tie, ctrl, ctrl, ctrl, 0.0, 0u ) ==
                  speech_00a::Verdict::Invalid );
    speech_00a::EvalMetrics dead_hidden = fin;
    dead_hidden.hidden_spikes = 0u;
    CHECK( t, speech_00a::classify_lesson_verdict( mid, dead_hidden, ctrl, ctrl, ctrl, 0.0, 0u ) ==
                  speech_00a::Verdict::Invalid );

    // NaN ion drift or seizure -> KILL.
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    CHECK( t, speech_00a::classify_lesson_verdict( mid, fin, ctrl, ctrl, ctrl, nan_val, 0u ) ==
                  speech_00a::Verdict::Kill );
    CHECK( t, speech_00a::classify_lesson_verdict( mid, fin, ctrl, ctrl, ctrl, 0.0, 1u ) ==
                  speech_00a::Verdict::Kill );
}

void test_real_biocore_spikes_and_da_vs_gate_controls( TestRun& t )
{
    biocore::CpuNeonFp64Backend backend {};
    biocore::CpuRollbackState warm_snap {};
    CHECK( t, speech_00a::init_biocore_256( backend, warm_snap ).ok() );

    // A6: verify 1-step window (kDefaultStepWindows = 24) fires >= 1 spike per driven sensory neuron,
    // AND sustained drive over 40 windows (>1 refractory cycle) fires >= 2 repeated spikes (no single-spike latch).
    std::array<uint16_t, 1> idxs { 0u };
    std::array<float, 1> curs { static_cast<float>( speech_00a::kSensoryDriveNa ) };
    const biocore::SensorySpikeBatch batch { idxs.data(), 1u, curs.data(), 1u };
    biocore::FastStepConfig fcfg {};
    fcfg.fused_k = speech_00a::kDefaultFusedK;
    fcfg.da_stdp_gate = 0u;
    uint32_t step_24_spikes = 0u;
    uint32_t sustained_40_spikes = 0u;
    for ( uint32_t w = 0u; w < 40u; ++w )
    {
        biocore::FastStepMetrics fm {};
        CHECK( t, backend.step_fused( fcfg, batch, -1, -1, fm ).ok() );
        const uint32_t sp = backend.last_step_neuron_spikes_view()[0];
        sustained_40_spikes += sp;
        if ( w < speech_00a::kDefaultStepWindows )
        {
            step_24_spikes += sp;
        }
    }
    CHECK( t, step_24_spikes >= 1u );
    CHECK( t, sustained_40_spikes >= 2u );

    // Real lesson cell: hidden & motor layers spike, tie_rate <= 20%, weights mutate under Lesson,
    // stay bit-identical under both DaZero and GateZero (A5).
    speech_00a::CellConfig cfg {};
    cfg.conn_type = speech_00a::ConnectionType::Int16Delta;
    cfg.density = speech_00a::kDensityLow;
    cfg.plastic_fraction = speech_00a::kPlasticFractionHybrid;
    cfg.seed = speech_00a::kDevSeed1;
    cfg.mode = speech_00a::RunMode::Lesson;
    cfg.train_trials = 48u;
    cfg.eval_per_word = 8u;
    cfg.step_windows = speech_00a::kDefaultStepWindows;
    speech_00a::CellResult les {};
    CHECK( t, speech_00a::run_single_cell( cfg, les ).ok() );
    CHECK( t, les.ckpt_final.sensory_spikes > 0u );
    CHECK( t, les.ckpt_final.hidden_spikes > 0u );
    CHECK( t, les.ckpt_final.motor_spikes > 0u );
    CHECK( t, les.ckpt_final.tie_rate <= speech_00a::kMaxValidTieRate );
    CHECK( t, les.weights_changed );

    cfg.mode = speech_00a::RunMode::DaZero;
    speech_00a::CellResult daz {};
    CHECK( t, speech_00a::run_single_cell( cfg, daz ).ok() );
    CHECK( t, !daz.weights_changed );
    CHECK_EQ( t, daz.weight_hash_after, daz.weight_hash_before );

    cfg.mode = speech_00a::RunMode::GateZero;
    speech_00a::CellResult gtz {};
    CHECK( t, speech_00a::run_single_cell( cfg, gtz ).ok() );
    CHECK( t, !gtz.weights_changed );
    CHECK_EQ( t, gtz.weight_hash_after, gtz.weight_hash_before );
}

// The full self-check (three learnability seeds, 100 trials per word) belongs to the probe itself; the unit test runs a
// short one, once: on the board every build pays for it (Entry 108 B5).
void test_positive_negative_and_learnability_self_check( TestRun& t, speech_00a::SelfCheckResult& out_sc )
{
    constexpr uint32_t short_eval = 12u;
    constexpr uint32_t short_seeds = 1u;
    // B2 (A2) & B3 (A3): positive control PASS (>= 95%), trained shuffled negative control KILL
    // (evaluated against independent reference control, not itself), and easy learnability check PASS (>= 70%).
    speech_00a::SelfCheckResult sc {};
    const Status st = speech_00a::run_positive_negative_self_check(
        short_eval, speech_00a::kDefaultStepWindows, speech_00a::kDefaultNoiseFlips, short_seeds, sc );
    CHECK( t, st.ok() );
    CHECK( t, sc.passed );
    CHECK( t, sc.positive.hidden_spikes > 0u );
    CHECK( t, sc.positive.motor_spikes > 0u );
    CHECK( t, sc.positive.exact_pair_acc.mean >= speech_00a::kPositiveControlExactMin );
    CHECK( t, sc.positive.tie_rate <= speech_00a::kMaxValidTieRate );
    CHECK( t, sc.positive_verdict == speech_00a::Verdict::Pass );
    CHECK( t, sc.negative_verdict == speech_00a::Verdict::Kill );
    CHECK( t, sc.learnability_weights_changed );
    CHECK_EQ( t, sc.learnability_seeds_passed, short_seeds );
    for ( uint32_t si = 0u; si < short_seeds; ++si )
    {
        CHECK( t, sc.learnability_seed_acc[si] >= speech_00a::kLearnabilitySeedAccMin );
    }
    CHECK( t, sc.learnability_word_acc_min >= speech_00a::kLearnabilityWordAccMin );
    CHECK( t, sc.learnability.exact_pair_acc.mean >= speech_00a::kLearnabilityCheckAccMin );
    CHECK( t, sc.learnability.exact_pair_acc.low > speech_00a::kBaselineOneStep2 );
    CHECK( t, sc.learnability.tie_rate <= speech_00a::kMaxValidTieRate );
    CHECK( t, sc.learnability_verdict == speech_00a::Verdict::Pass );
    out_sc = sc;

    speech_00a::SelfCheckResult bad {};
    for ( const uint32_t seeds : { 0u, speech_00a::kLearnabilityNumSeeds + 1u } )
    {
        CHECK( t, !speech_00a::run_positive_negative_self_check(
                       1u, speech_00a::kDefaultStepWindows, speech_00a::kDefaultNoiseFlips, seeds, bad ).ok() );
    }
    CHECK( t, !bad.passed );
}

// The success margin: an unsure choice is strengthened, a sure one is not, and an unrewarded one is weakened either way.
void test_reward_strengthens_only_unsure_choices( TestRun& t )
{
    speech_00a::LocalSynapsePool base {};
    speech_00a::init_local_synapse_pool( speech_00a::ConnectionType::Int4Frozen, speech_00a::kDensityLow, 0.0,
                                         speech_00a::kDevSeed1, base );
    std::array<uint32_t, speech_00a::kPoolNeurons> spikes {};
    for ( uint16_t h = 0u; h < 4u; ++h )
    {
        spikes[speech_00a::kHiddenBegin + h] = 1u;
    }
    const auto weight_after = [&spikes, &base]( const double chosen_w, const double da )
    {
        speech_00a::LocalSynapsePool p = base;
        std::fill( p.readout_w.begin(), p.readout_w.end(), 0.0 );
        for ( std::size_t h = 0u; h < 4u; ++h )
        {
            p.readout_w[( h * speech_00a::kMotorGroups ) + 1u] = chosen_w;
        }
        speech_00a::update_step_eligibility( p, spikes, 1u, 10u );
        speech_00a::apply_local_da_stdp( p, da, true );
        return p.readout_w[1];
    };
    CHECK( t, weight_after( 0.0, 0.5 ) > 0.0 );                    // no lead: full reward
    CHECK( t, weight_after( -1.0, 0.5 ) > -1.0 );                  // an explored unit that trails: full reward
    CHECK( t, std::fabs( weight_after( 1.0, 0.5 ) - 1.0 ) < 1e-12 );   // lead 5.0 >= 2.0: no change
    CHECK( t, weight_after( 1.0, -0.5 ) < 1.0 );                   // sure but wrong: weakened
    CHECK( t, std::fabs( ( weight_after( 0.0, 0.5 ) - 0.0 ) - ( 0.0 - weight_after( 0.0, -0.5 ) ) ) < 1e-12 );
    const double half_lead = 0.5 * speech_00a::kSuccessMargin / ( 2.0 * speech_00a::kMotorReadoutGainNa );
    CHECK( t, std::fabs( ( weight_after( half_lead, 0.5 ) - half_lead ) - ( 0.5 * weight_after( 0.0, 0.5 ) ) ) < 1e-12 );
}

// Hidden edges do not learn, so the plastic formats drive the network exactly as the frozen int4 one does: after the same
// lesson the full-plastic cells end bit-identical to it. (At a smaller plastic fraction the edge mask draws random numbers
// first, so the start weights differ, not the synapse.) The sieve must not report them as separate results.
void test_plastic_formats_equal_frozen_and_are_not_tested( TestRun& t )
{
    speech_00a::CellConfig cfg {};
    cfg.plastic_fraction = speech_00a::kPlasticFractionFull;
    cfg.train_trials = 16u;
    cfg.eval_per_word = 2u;
    std::array<speech_00a::CellResult, 3> res {};
    const std::array<speech_00a::ConnectionType, 3> types { {
        speech_00a::ConnectionType::Int4Frozen,
        speech_00a::ConnectionType::Int4Plastic,
        speech_00a::ConnectionType::Int16Delta,
    } };
    for ( std::size_t i = 0u; i < types.size(); ++i )
    {
        cfg.conn_type = types[i];
        CHECK( t, speech_00a::run_single_cell( cfg, res[i] ).ok() );
        CHECK( t, res[i].weights_changed );
        CHECK_EQ( t, res[i].weight_hash_after, res[0].weight_hash_after );
        CHECK_EQ( t, res[i].ckpt_final.hidden_spikes, res[0].ckpt_final.hidden_spikes );
        CHECK_EQ( t, res[i].ckpt_final.exact_hits, res[0].ckpt_final.exact_hits );
    }
    CHECK( t, speech_00a::is_testable_conn_type( speech_00a::ConnectionType::Bin1bFrozen ) );
    CHECK( t, speech_00a::is_testable_conn_type( speech_00a::ConnectionType::Int4Frozen ) );
    CHECK( t, !speech_00a::is_testable_conn_type( speech_00a::ConnectionType::Int4Plastic ) );
    CHECK( t, !speech_00a::is_testable_conn_type( speech_00a::ConnectionType::Int16Delta ) );

    speech_00a::SieveRunConfig plastic_cell {};
    plastic_cell.single_cell_mode = true;
    plastic_cell.single_conn_type = speech_00a::ConnectionType::Int16Delta;
    speech_00a::SieveReport rejected {};
    CHECK( t, !speech_00a::run_sieve_experiment( plastic_cell, rejected ).ok() );
    CHECK( t, rejected.cells.empty() );

    // A single cell never runs on an experiment seed, whatever the caller asks for.
    speech_00a::SieveRunConfig reserved_seed {};
    reserved_seed.single_cell_mode = true;
    reserved_seed.single_conn_type = speech_00a::ConnectionType::Int4Frozen;
    for ( const uint64_t seed : speech_00a::kAllSeeds )
    {
        reserved_seed.single_seed = seed;
        CHECK( t, !speech_00a::run_sieve_experiment( reserved_seed, rejected ).ok() );
        CHECK( t, rejected.cells.empty() );
    }

    // The experiment seeds are not the seeds of the self-check, the learnability check or these tests.
    for ( const uint64_t seed : speech_00a::kAllSeeds )
    {
        CHECK( t, ( seed != speech_00a::kDevSeed1 ) && ( seed != speech_00a::kDevSeed2 ) );
        for ( const uint64_t learn_seed : speech_00a::kLearnabilitySeeds )
        {
            CHECK( t, seed != learn_seed );
        }
    }
}

// The report lists the plastic formats as not tested, not as losers of the sieve. No format is selected here, so no cell
// runs and the experiment seeds stay untouched.
void test_sieve_grid_lists_untestable_formats( TestRun& t )
{
    const speech_00a::SieveRunConfig cfg {};
    const std::array<speech_00a::CellResult, 4> none {};
    speech_00a::SieveReport rep {};
    CHECK( t, speech_00a::run_stage2_sieve_grid( cfg, none, none, rep ).ok() );
    CHECK_EQ( t, rep.cells.size(), static_cast<std::size_t>( 96u ) );
    uint32_t not_tested = 0u;
    for ( const speech_00a::CellResult& c : rep.cells )
    {
        const bool testable = speech_00a::is_testable_conn_type( c.cfg.conn_type );
        CHECK( t, !c.executed );
        CHECK( t, c.verdict == ( testable ? speech_00a::Verdict::SkippedSieve
                                          : speech_00a::Verdict::NotTestedNoHiddenLearning ) );
        not_tested += testable ? 0u : 1u;
    }
    CHECK_EQ( t, not_tested, 48u );
}

void test_sieve_selection_and_fault_rejection( TestRun& t )
{
    std::array<speech_00a::CellResult, 4> les {};
    std::array<speech_00a::CellResult, 4> shf {};
    const std::array<double, 4> lesson_acc { { 0.80, 0.90, 0.99, 1.00 } };
    for ( std::size_t i = 0u; i < 4u; ++i )
    {
        les[i].cfg.conn_type = speech_00a::kAllConnTypes[i];
        les[i].cfg.mode = speech_00a::RunMode::Lesson;
        shf[i].cfg.conn_type = speech_00a::kAllConnTypes[i];
        shf[i].cfg.mode = speech_00a::RunMode::Shuffled;
        for ( speech_00a::CellResult* const r : { &les[i], &shf[i] } )
        {
            r->executed = true;
            r->ckpt_final.hidden_spikes = 100u;
            r->ckpt_final.motor_spikes = 100u;
        }
        les[i].ckpt_final.exact_pair_acc.mean = lesson_acc[i];
        shf[i].ckpt_final.exact_pair_acc.mean = 0.25;
    }
    const auto winner_is = [&t]( const std::array<speech_00a::CellResult, 4>& l,
                                 const std::array<speech_00a::CellResult, 4>& s,
                                 const speech_00a::ConnectionType want )
    {
        const speech_00a::SieveSelection sel = speech_00a::select_sieve_winner( l, s );
        CHECK( t, sel.valid );
        CHECK( t, sel.winner == want );
    };
    // The plastic formats never win, even with better numbers in their slots.
    winner_is( les, shf, speech_00a::ConnectionType::Int4Frozen );
    CHECK( t, std::fabs( speech_00a::select_sieve_winner( les, shf ).winner_margin - 0.65 ) < 1e-9 );
    // The margin over the shuffled control decides, not the accuracy.
    std::array<speech_00a::CellResult, 4> high_ctrl = shf;
    high_ctrl[1].ckpt_final.exact_pair_acc.mean = 0.60;
    winner_is( les, high_ctrl, speech_00a::ConnectionType::Bin1bFrozen );

    // Every fault of the lesson or of its control removes the best format.
    using Fault = void ( * )( speech_00a::CellResult& );
    const std::array<Fault, 7> faults { {
        []( speech_00a::CellResult& r ) { r.executed = false; },
        []( speech_00a::CellResult& r ) { r.seizure_count = 1u; },
        []( speech_00a::CellResult& r ) { r.ion_drift_max = std::numeric_limits<double>::quiet_NaN(); },
        []( speech_00a::CellResult& r ) { r.ion_drift_max = 2.0 * speech_00a::kMaxIonDrift; },
        []( speech_00a::CellResult& r ) { r.ckpt_final.tie_rate = 0.55; },
        []( speech_00a::CellResult& r ) { r.ckpt_final.hidden_spikes = 0u; },
        []( speech_00a::CellResult& r ) { r.ckpt_final.motor_spikes = 0u; },
    } };
    for ( const Fault fault : faults )
    {
        std::array<speech_00a::CellResult, 4> bad_les = les;
        fault( bad_les[1] );
        winner_is( bad_les, shf, speech_00a::ConnectionType::Bin1bFrozen );
        std::array<speech_00a::CellResult, 4> bad_shf = shf;
        fault( bad_shf[1] );
        winner_is( les, bad_shf, speech_00a::ConnectionType::Bin1bFrozen );
        // Both testable formats faulty: no winner, although the plastic slots look perfect.
        fault( bad_les[0] );
        CHECK( t, !speech_00a::select_sieve_winner( bad_les, shf ).valid );
    }
    // 35% ties: too many for a lesson, allowed for its shuffled control.
    std::array<speech_00a::CellResult, 4> tie_les = les;
    tie_les[1].ckpt_final.tie_rate = 0.35;
    winner_is( tie_les, shf, speech_00a::ConnectionType::Bin1bFrozen );
    std::array<speech_00a::CellResult, 4> tie_shf = shf;
    tie_shf[1].ckpt_final.tie_rate = 0.35;
    winner_is( les, tie_shf, speech_00a::ConnectionType::Int4Frozen );
}

void test_single_cell_and_replay( TestRun& t, const speech_00a::SelfCheckResult& self_check )
{
    // A7: single-cell mode executes 1 cell and emits elapsed_ms + learnability self-check JSON.
    speech_00a::SieveRunConfig cfg {};
    cfg.single_cell_mode = true;
    cfg.single_conn_type = speech_00a::ConnectionType::Int4Frozen;
    cfg.single_density = speech_00a::kDensityLow;
    cfg.single_seed = speech_00a::kDevSeed1;
    cfg.single_mode = speech_00a::RunMode::Lesson;
    cfg.train_trials = 4u;
    cfg.eval_per_word = 2u;
    cfg.step_windows = speech_00a::kDefaultStepWindows;
    speech_00a::SieveReport rep {};
    CHECK( t, speech_00a::run_sieve_after_self_check( cfg, speech_00a::SelfCheckResult {}, rep ).ok() );
    CHECK( t, rep.cells.empty() );  // a failed self-check runs no cell
    CHECK( t, !rep.self_check.passed );
    CHECK( t, speech_00a::run_sieve_after_self_check( cfg, self_check, rep ).ok() );
    CHECK( t, rep.self_check.passed );
    CHECK_EQ( t, rep.cells.size(), static_cast<std::size_t>( 1u ) );
    std::ostringstream oss;
    speech_00a::write_report_json( oss, rep );
    const std::string json = oss.str();
    CHECK( t, json.find( "\"learnability_verdict\": \"PASS\"" ) != std::string::npos );
    CHECK( t, json.find( "\"learnability_seeds_passed\": 1" ) != std::string::npos );
    CHECK( t, json.find( "\"reward_schedule\":\"per_step\"" ) != std::string::npos );
    CHECK( t, json.find( "\"max_valid_untrained_tie_rate\": 0.500000" ) != std::string::npos );
    CHECK( t, json.find( "\"word_acc\":[" ) != std::string::npos );
    CHECK( t, json.find( "\"per_seed_comparisons\":" ) != std::string::npos );
    CHECK( t, json.find( "\"elapsed_ms\":" ) != std::string::npos );
    CHECK( t, json.find( "\"hidden_learning\": false" ) != std::string::npos );
    CHECK( t, json.find( "\"types_not_tested\": [\"int4_plastic\", \"int16_delta\"]" ) != std::string::npos );
    CHECK( t, json.find( "\"tie_rate\":" ) != std::string::npos );

    // A1: PerPair reference schedule executes cleanly and mutates weights under Lesson.
    speech_00a::CellConfig pair_cfg {};
    pair_cfg.conn_type = speech_00a::ConnectionType::Int16Delta;
    pair_cfg.density = speech_00a::kDensityLow;
    pair_cfg.plastic_fraction = speech_00a::kPlasticFractionHybrid;
    pair_cfg.seed = speech_00a::kDevSeed1;
    pair_cfg.mode = speech_00a::RunMode::Lesson;
    pair_cfg.reward_schedule = speech_00a::RewardSchedule::PerPair;
    pair_cfg.train_trials = 8u;
    pair_cfg.eval_per_word = 2u;
    pair_cfg.step_windows = speech_00a::kDefaultStepWindows;
    speech_00a::CellResult pair_res {};
    CHECK( t, speech_00a::run_single_cell( pair_cfg, pair_res ).ok() );
    CHECK( t, pair_res.executed );
    speech_00a::CellResult replay {};
    CHECK( t, speech_00a::run_single_cell( pair_cfg, replay ).ok() );
    CHECK_EQ( t, replay.weight_hash_before, pair_res.weight_hash_before );
    CHECK_EQ( t, replay.weight_hash_after, pair_res.weight_hash_after );
    CHECK_EQ( t, replay.ckpt_final.exact_hits, pair_res.ckpt_final.exact_hits );
    CHECK_EQ( t, replay.ckpt_final.hidden_spikes, pair_res.ckpt_final.hidden_spikes );
    CHECK_EQ( t, replay.ckpt_final.motor_spikes, pair_res.ckpt_final.motor_spikes );
    CHECK_EQ( t, replay.ckpt_final.tie_steps, pair_res.ckpt_final.tie_steps );
    CHECK( t, pair_res.cfg.reward_schedule == speech_00a::RewardSchedule::PerPair );
    CHECK_EQ( t, pair_res.ckpt_final.word_trials[0], 2u );
    CHECK_EQ( t, pair_res.ckpt_final.word_trials[3], 2u );
}


void test_exp_a_bit_budget_and_seed_hygiene( TestRun& t )
{
    // Condition 1: int16_delta = 4 + 16 = 20 bits/synapse -> 93%*1 + 7%*20 = 2.33 bits/synapse.
    CHECK( t, std::fabs( speech_00a::kBitsPerSynInt16DeltaTotal - 20.0 ) < 1e-12 );
    CHECK( t, std::fabs( speech_00a::kHybridBitsInt16Delta - 2.33 ) < 1e-12 );
    CHECK( t, std::fabs( speech_00a::kHybridBitsInt4 - 1.21 ) < 1e-12 );
    // Condition 8: explicit readout-only scope boundary.
    CHECK( t, std::string( speech_00a::kPlasticityScope ) == "readout_layer_only_input_hidden_frozen" );
    // Seed disjointness across legacy, dev, learnability, Track A1, and Track A2.
    CHECK( t, speech_00a::all_exp_a_seeds_disjoint() );
    for ( const uint64_t s : speech_00a::kAllSeeds )
    {
        CHECK( t, speech_00a::is_reserved_experiment_seed( s ) );
    }
    for ( const uint64_t s : speech_00a::kTrackA1Seeds )
    {
        CHECK( t, speech_00a::is_reserved_experiment_seed( s ) );
    }
    for ( const uint64_t s : speech_00a::kTrackA2Seeds )
    {
        CHECK( t, speech_00a::is_reserved_experiment_seed( s ) );
    }
    for ( const uint64_t s : speech_00a::kDevSeeds )
    {
        CHECK( t, !speech_00a::is_reserved_experiment_seed( s ) );
    }
    // Dev-only functions must reject reserved experiment seeds.
    speech_00a::TrackA1CalibReport cal {};
    const std::vector<speech_00a::TrackA1CalibCandidate> grid { { 8u, 2u, 64u, 0.0, 0.0, 0.0, 0.0, false, false } };
    CHECK( t, !speech_00a::run_track_a1_calibrate_ref( { speech_00a::kTrackA1Seeds[0] }, 4u, 2u, 4u, grid, cal ).ok() );
    const speech_00a::TrackA2Config a2_cfg {};
    speech_00a::TrackA2DevSelectReport dev_sel {};
    CHECK( t, !speech_00a::run_track_a2_dev_select( a2_cfg, { speech_00a::kTrackA2Seeds[0] }, dev_sel ).ok() );
    speech_00a::ExpAControlsReport ctrl {};
    CHECK( t, !speech_00a::run_exp_a_controls( { speech_00a::kSeed1 }, 8u, 2u, 64u, 4u, 2u, 4u, false, ctrl ).ok() );
}

void test_exp_a_paired_bootstrap_and_verdicts( TestRun& t )
{
    const std::vector<double> pos_diffs { 0.04, 0.05, 0.06, 0.04, 0.05, 0.07, 0.03, 0.05, 0.06, 0.04, 0.05, 0.06 };
    const speech_00a::PairedBootstrapCi ci1 =
        speech_00a::compute_paired_median_bootstrap_ci95( pos_diffs, speech_00a::kBootstrapSeedA1, 2000u );
    const speech_00a::PairedBootstrapCi ci2 =
        speech_00a::compute_paired_median_bootstrap_ci95( pos_diffs, speech_00a::kBootstrapSeedA1, 2000u );
    CHECK( t, std::fabs( ci1.median_diff - ci2.median_diff ) < 1e-12 );
    CHECK( t, std::fabs( ci1.ci95_low - ci2.ci95_low ) < 1e-12 );
    CHECK( t, ci1.median_diff >= 0.049 );
    CHECK( t, ci1.ci95_low > 0.0 );
    CHECK( t, speech_00a::classify_track_a1_verdict( ci1, 0.80, true ) == speech_00a::TrackA1Verdict::Int4Wins );
    CHECK( t, speech_00a::classify_track_a1_verdict( ci1, 0.80, false ) == speech_00a::TrackA1Verdict::Invalid );

    // Entry 116 §B #1: fp_ref outside [0.65, 0.90] -> INCONCLUSIVE (ceiling > 0.90 and floor < 0.65).
    speech_00a::PairedBootstrapCi small_ci = ci1;
    small_ci.median_diff = 0.025;
    small_ci.ci95_low = 0.010;
    CHECK( t, speech_00a::classify_track_a1_verdict( small_ci, 0.80, true ) ==
                  speech_00a::TrackA1Verdict::Bin1bSufficient );
    CHECK( t, speech_00a::classify_track_a1_verdict( small_ci, 0.95, true ) ==
                  speech_00a::TrackA1Verdict::Inconclusive );
    CHECK( t, speech_00a::classify_track_a1_verdict( small_ci, 0.60, true ) ==
                  speech_00a::TrackA1Verdict::Inconclusive );
    CHECK( t, speech_00a::classify_track_a1_verdict( ci1, 0.95, true ) == speech_00a::TrackA1Verdict::Inconclusive );
    CHECK( t, speech_00a::classify_track_a1_verdict( ci1, 0.60, true ) == speech_00a::TrackA1Verdict::Inconclusive );

    // Track A2: fp64_plastic failure -> INCONCLUSIVE.
    speech_00a::PairedBootstrapCi ok_a2 {};
    ok_a2.n_pairs = 12u;
    ok_a2.ci95_low = -0.01;
    CHECK( t, speech_00a::classify_track_a2_verdict( 0.55, 0.70, ok_a2, ok_a2, true ) ==
                  speech_00a::TrackA2Verdict::Inconclusive );
    CHECK( t, speech_00a::classify_track_a2_verdict( 0.80, 0.45, ok_a2, ok_a2, true ) ==
                  speech_00a::TrackA2Verdict::Inconclusive );
    // Track A2 binary decision: both > -0.02 -> INT4; otherwise INT16_DELTA (no gray zone).
    CHECK( t, speech_00a::classify_track_a2_verdict( 0.80, 0.75, ok_a2, ok_a2, true ) == speech_00a::TrackA2Verdict::Int4 );
    speech_00a::PairedBootstrapCi fail_a2 = ok_a2;
    fail_a2.ci95_low = -0.025;
    CHECK( t, speech_00a::classify_track_a2_verdict( 0.80, 0.75, ok_a2, fail_a2, true ) ==
                  speech_00a::TrackA2Verdict::Int16Delta );
    CHECK( t, speech_00a::classify_track_a2_verdict( 0.80, 0.75, fail_a2, ok_a2, true ) ==
                  speech_00a::TrackA2Verdict::Int16Delta );
}

void test_exp_a_tie_separation_and_a2_aggregation( TestRun& t )
{
    // Entry 116 §B #2: high tie_rate ONLY on int4 does NOT invalidate Track A2; CI rule still picks INT16_DELTA.
    const speech_00a::TrackA2Config a2_cfg {};
    std::vector<speech_00a::TrackA2SeedRow> a2_rows {};
    for ( const uint64_t seed : speech_00a::kTrackA2Seeds )
    {
        speech_00a::TrackA2SeedRow row {};
        row.seed = seed;
        row.fp64.overall_acc_p2 = 0.85;
        row.fp64.old_word_acc_p2_rehearsed = 0.82;
        row.fp64.old_word_acc_p2_no_rehearsal = 0.40;
        row.fp64.mean_active_hidden_per_step = 18.0;
        row.fp64.max_tie_rate = 0.05;
        row.fp64.biophysical_ok = true;
        row.fp64.tie_ok = true;
        row.fp64.safety_ok = true;
        row.int4.overall_acc_p2 = 0.45;
        row.int4.old_word_acc_p2_rehearsed = 0.40;
        row.int4.old_word_acc_p2_no_rehearsal = 0.15;
        row.int4.max_tie_rate = 0.45;  // > 0.20 ONLY on int4 (informational!)
        row.int4.biophysical_ok = true;
        row.int4.tie_ok = false;
        row.int4.safety_ok = true;
        row.int16_delta.overall_acc_p2 = 0.83;
        row.int16_delta.old_word_acc_p2_rehearsed = 0.80;
        row.int16_delta.old_word_acc_p2_no_rehearsal = 0.35;
        row.int16_delta.max_tie_rate = 0.06;
        row.int16_delta.biophysical_ok = true;
        row.int16_delta.tie_ok = true;
        row.int16_delta.safety_ok = true;
        row.diff_overall_int4_minus_int16 = row.int4.overall_acc_p2 - row.int16_delta.overall_acc_p2;
        row.diff_retention_int4_minus_int16 =
            row.int4.old_word_acc_p2_rehearsed - row.int16_delta.old_word_acc_p2_rehearsed;
        row.biophysical_ok = true;
        row.fp64_tie_ok = true;
        row.safety_ok = true;
        a2_rows.push_back( row );
    }
    const speech_00a::TrackA2Report a2_rep = speech_00a::aggregate_track_a2_rows( a2_cfg, a2_rows );
    CHECK( t, a2_rep.protocol_ok );
    CHECK( t, a2_rep.all_safety_ok );
    CHECK( t, a2_rep.has_verdict );
    CHECK( t, a2_rep.verdict == speech_00a::TrackA2Verdict::Int16Delta );
    // Entry 116 §B #4: JSON exposes rehearsed retention and informational no-rehearsal probe.
    std::ostringstream oss_a2;
    speech_00a::write_track_a2_report_json( oss_a2, a2_rep );
    const std::string j_a2 = oss_a2.str();
    CHECK( t, j_a2.find( "\"protocol_ok\": true" ) != std::string::npos );
    CHECK( t, j_a2.find( "\"phase2_protocol\": \"rehearsed_all_words\"" ) != std::string::npos );
    CHECK( t, j_a2.find( "\"verdict\": \"INT16_DELTA\"" ) != std::string::npos );
    CHECK( t, j_a2.find( "\"fp64_old_p2_rehearsed\":" ) != std::string::npos );
    CHECK( t, j_a2.find( "\"informational_no_rehearsal\": {\"informational_only\": true" ) != std::string::npos );

    // High tie_rate on fp64_plastic DOES invalidate Track A2 -> INCONCLUSIVE.
    std::vector<speech_00a::TrackA2SeedRow> a2_bad_ref = a2_rows;
    a2_bad_ref[0].fp64_tie_ok = false;
    a2_bad_ref[0].safety_ok = false;
    const speech_00a::TrackA2Report a2_bad_rep = speech_00a::aggregate_track_a2_rows( a2_cfg, a2_bad_ref );
    CHECK( t, !a2_bad_rep.all_safety_ok );
    CHECK( t, a2_bad_rep.verdict == speech_00a::TrackA2Verdict::Inconclusive );

    // Entry 116 §B #5: protocol lock suppresses verdict ("verdict": null) on any parameter deviation.
    speech_00a::TrackA2Config modified_a2 = a2_cfg;
    modified_a2.num_words = 12u;
    const speech_00a::TrackA2Report a2_unlocked = speech_00a::aggregate_track_a2_rows( modified_a2, a2_rows );
    CHECK( t, !a2_unlocked.protocol_ok );
    CHECK( t, !a2_unlocked.has_verdict );
    std::ostringstream oss_a2_null;
    speech_00a::write_track_a2_report_json( oss_a2_null, a2_unlocked );
    CHECK( t, oss_a2_null.str().find( "\"protocol_ok\": false" ) != std::string::npos );
    CHECK( t, oss_a2_null.str().find( "\"verdict\": null" ) != std::string::npos );

    // Entry 116 §B #7: Track A2 single-seed JSON round-trip & 12-seed aggregation.
    std::vector<std::string> a2_blobs {};
    for ( const speech_00a::TrackA2SeedRow& r : a2_rows )
    {
        std::ostringstream s;
        speech_00a::write_track_a2_seed_json( s, a2_cfg, r );
        a2_blobs.push_back( s.str() );
    }
    speech_00a::TrackA2Report a2_agg {};
    CHECK( t, speech_00a::aggregate_track_a2_seed_jsons( a2_blobs, a2_agg ).ok() );
    CHECK( t, a2_agg.protocol_ok );
    CHECK( t, a2_agg.has_verdict );
    CHECK( t, a2_agg.verdict == speech_00a::TrackA2Verdict::Int16Delta );
    // Duplicate seed rejected.
    std::vector<std::string> dup_a2 = a2_blobs;
    dup_a2[11] = dup_a2[0];
    CHECK( t, !speech_00a::aggregate_track_a2_seed_jsons( dup_a2, a2_agg ).ok() );
    // Missing seed rejected.
    const std::vector<std::string> short_a2( a2_blobs.begin(), a2_blobs.begin() + 11 );
    CHECK( t, !speech_00a::aggregate_track_a2_seed_jsons( short_a2, a2_agg ).ok() );
    // Mismatched config across seed JSONs marks protocol_ok = false and suppresses verdict.
    std::vector<std::string> mismatch_a2 = a2_blobs;
    speech_00a::TrackA2Config alt_a2 = a2_cfg;
    alt_a2.readout_int4_scale_max = 0.7;
    std::ostringstream s_alt;
    speech_00a::write_track_a2_seed_json( s_alt, alt_a2, a2_rows[11] );
    mismatch_a2[11] = s_alt.str();
    CHECK( t, speech_00a::aggregate_track_a2_seed_jsons( mismatch_a2, a2_agg ).ok() );
    CHECK( t, !a2_agg.protocol_ok );
    CHECK( t, !a2_agg.has_verdict );
}

void test_exp_a_protocol_lock_and_a1_aggregation( TestRun& t )
{
    // Track A1 single-seed JSON round-trip, protocol lock & fp_ref corridor check.
    // Entry 118 §V: separated A1/A2 frozen constants, int4 scale max=1.944448, selected variant=Int4PlasticStoch.
    CHECK_EQ( t, speech_00a::kTrackA1CalibratedNumWords, 8u );
    CHECK_EQ( t, speech_00a::kTrackA1CalibratedNoiseFlips, 3u );
    CHECK_EQ( t, speech_00a::kTrackA1CalibratedActiveHidden, static_cast<uint16_t>( 64u ) );
    CHECK_EQ( t, speech_00a::kTrackA2CalibratedNumWords, 8u );
    CHECK_EQ( t, speech_00a::kTrackA2DefaultPhase1Words, 4u );
    CHECK_EQ( t, speech_00a::kTrackA2CalibratedNoiseFlips, 3u );
    CHECK_EQ( t, speech_00a::kTrackA2CalibratedActiveHidden, static_cast<uint16_t>( 64u ) );
    CHECK_EQ( t, speech_00a::kTrackA2DefaultPhase1Trials, 4000u );
    CHECK_EQ( t, speech_00a::kTrackA2DefaultPhase2Trials, 4000u );
    CHECK( t, std::fabs( speech_00a::kReadoutInt4ScaleMax - 1.944448 ) < 1e-9 );
    CHECK( t, speech_00a::kTrackA2SelectedInt4Variant == speech_00a::ReadoutPlasticity::Int4PlasticStoch );
    CHECK( t, speech_00a::is_track_a1_protocol_locked( speech_00a::TrackA1Config {} ) );
    CHECK( t, speech_00a::is_track_a2_protocol_locked( speech_00a::TrackA2Config {} ) );
    {
        speech_00a::TrackA2Config det_cfg {};
        det_cfg.selected_int4_variant = speech_00a::ReadoutPlasticity::Int4PlasticDet;
        CHECK( t, !speech_00a::is_track_a2_protocol_locked( det_cfg ) );
    }
    const speech_00a::TrackA1Config a1_cfg {};
    std::vector<std::string> a1_blobs {};
    for ( const uint64_t seed : speech_00a::kTrackA1Seeds )
    {
        speech_00a::TrackA1SeedRow r {};
        r.seed = seed;
        r.bin1b.exact_acc.mean = 0.70;
        r.int4.exact_acc.mean = 0.78;
        r.fp_ref.exact_acc.mean = 0.80;
        r.bin1b.tie_rate = 0.35;  // informational on bin1b
        r.int4.tie_rate = 0.04;
        r.fp_ref.tie_rate = 0.04;
        r.diff_int4_minus_bin1b = 0.08;
        r.biophysical_ok = true;
        r.fp_ref_tie_ok = true;
        r.safety_ok = true;
        std::ostringstream s;
        speech_00a::write_track_a1_seed_json( s, a1_cfg, r );
        a1_blobs.push_back( s.str() );
    }
    speech_00a::TrackA1Report a1_agg {};
    CHECK( t, speech_00a::aggregate_track_a1_seed_jsons( a1_blobs, a1_agg ).ok() );
    CHECK( t, a1_agg.protocol_ok );
    CHECK( t, a1_agg.has_verdict );
    CHECK( t, a1_agg.verdict == speech_00a::TrackA1Verdict::Int4Wins );
    // Protocol unlock on Track A1 -> verdict null.
    speech_00a::TrackA1Config unlocked_a1 = a1_cfg;
    unlocked_a1.train_trials = 50u;
    const speech_00a::TrackA1Report a1_null = speech_00a::aggregate_track_a1_rows( unlocked_a1, a1_agg.rows );
    CHECK( t, !a1_null.protocol_ok );
    CHECK( t, !a1_null.has_verdict );
    std::ostringstream oss_a1_null;
    speech_00a::write_track_a1_report_json( oss_a1_null, a1_null );
    CHECK( t, oss_a1_null.str().find( "\"verdict\": null" ) != std::string::npos );
}

void test_exp_a_paired_init_and_int4_det_viability( TestRun& t )
{
    // Paired Track A1 init shares exact topology and initial readout_w across all 3 formats.
    speech_00a::LocalSynapsePool p_bin {};
    speech_00a::LocalSynapsePool p_i4 {};
    speech_00a::LocalSynapsePool p_fp {};
    speech_00a::init_paired_track_a1_pool( speech_00a::TrackA1Format::Bin1bFrozen, 0.10, 64u, speech_00a::kDevSeed1, p_bin );
    speech_00a::init_paired_track_a1_pool( speech_00a::TrackA1Format::Int4Frozen, 0.10, 64u, speech_00a::kDevSeed1, p_i4 );
    speech_00a::init_paired_track_a1_pool( speech_00a::TrackA1Format::FpRefFrozen, 0.10, 64u, speech_00a::kDevSeed1, p_fp );
    CHECK_EQ( t, p_bin.edges.size(), p_i4.edges.size() );
    CHECK_EQ( t, p_i4.edges.size(), p_fp.edges.size() );
    CHECK( t, !p_bin.use_fp_weight && !p_i4.use_fp_weight && p_fp.use_fp_weight );
    for ( std::size_t i = 0u; i < p_bin.edges.size(); ++i )
    {
        CHECK_EQ( t, p_bin.edges[i].pre, p_i4.edges[i].pre );
        CHECK_EQ( t, p_bin.edges[i].post, p_fp.edges[i].post );
        CHECK( t, std::fabs( p_bin.edges[i].fp_weight - p_fp.edges[i].fp_weight ) < 1e-12 );
    }
    CHECK_EQ( t, p_bin.readout_w.size(), p_fp.readout_w.size() );
    for ( std::size_t i = 0u; i < p_bin.readout_w.size(); ++i )
    {
        CHECK( t, std::fabs( p_bin.readout_w[i] - p_fp.readout_w[i] ) < 1e-12 );
    }

    // Entry 116 §B #3 & #6: readout weight stats, grounded scale selection, and recalculated int4_det viability.
    std::vector<double> sample_w( speech_00a::kHiddenCount * speech_00a::kMotorGroups, 0.0 );
    for ( std::size_t i = 0u; i < 64u * speech_00a::kMotorGroups; ++i )
    {
        sample_w[i] = 0.01 * static_cast<double>( ( i % 70u ) + 1u );
    }
    const speech_00a::ReadoutWeightStats ws = speech_00a::compute_readout_weight_stats( sample_w, 64u );
    CHECK( t, ( ws.p50 >= 0.30 ) && ( ws.p50 <= 0.40 ) );
    CHECK( t, ( ws.p99 >= 0.68 ) && ( ws.p99 <= 0.70 ) );
    CHECK( t, std::fabs( ws.max_abs - 0.70 ) < 1e-9 );
    CHECK( t, std::fabs( speech_00a::select_int4_scale_from_p99( 0.70 ) - 0.70 ) < 1e-9 );
    CHECK( t, std::fabs( speech_00a::select_int4_scale_from_p99( 0.02 ) - speech_00a::kReadoutInitScale ) < 1e-9 );
    CHECK( t, std::fabs( speech_00a::select_int4_scale_from_p99( 9.50 ) - speech_00a::kWeightMax ) < 1e-9 );

    // Viability with scale_max = 3.0 (dead for active >= 3) vs scale_max = 0.7 (dead for active >= 13).
    const speech_00a::Int4DetStepAnalysis a64 = speech_00a::analyze_int4_det_step_viability( 64u, 3.0 );
    CHECK( t, a64.det_is_dead );
    CHECK( t, a64.max_single_step_dw < a64.half_step_int4 );
    CHECK( t, speech_00a::analyze_int4_det_step_viability( 3u, 3.0 ).det_is_dead );
    CHECK( t, !speech_00a::analyze_int4_det_step_viability( 2u, 3.0 ).det_is_dead );
    CHECK( t, !speech_00a::analyze_int4_det_step_viability( 12u, 0.7 ).det_is_dead );
    CHECK( t, speech_00a::analyze_int4_det_step_viability( 13u, 0.7 ).det_is_dead );

    // Shared int4 scale_max = 0.7 between Int4PlasticStoch and Int16DeltaPlastic base while keeping [-3, +3] clip.
    speech_00a::LocalSynapsePool p_scaled = p_i4;
    speech_00a::QuantizedReadoutState qs_scaled {};
    speech_00a::init_quantized_readout_state( speech_00a::ReadoutPlasticity::Int16DeltaPlastic, speech_00a::kDevSeed1,
                                              p_scaled, qs_scaled, 0.7 );
    CHECK( t, std::fabs( qs_scaled.scale_max - 0.7 ) < 1e-12 );
    CHECK( t, std::fabs( qs_scaled.int4_step - 0.1 ) < 1e-12 );
    // Initial weights in [-0.15, +0.15] quantize to nonzero int4 codes when step = 0.1 (vs all zero when step = 3/7).
    uint32_t nonzero_codes = 0u;
    for ( const int8_t c : qs_scaled.base_q )
    {
        nonzero_codes += ( c != 0 ) ? 1u : 0u;
    }
    CHECK( t, nonzero_codes > 0u );

    // Empirical check: small readout step stalls Int4PlasticDet (at scale=3.0), moves Int16DeltaPlastic.
    speech_00a::LocalSynapsePool det_pool = p_i4;
    speech_00a::QuantizedReadoutState det_qs {};
    speech_00a::init_quantized_readout_state( speech_00a::ReadoutPlasticity::Int4PlasticDet, speech_00a::kDevSeed1,
                                              det_pool, det_qs, 3.0 );
    const uint64_t det_before = speech_00a::hash_local_pool( det_pool );
    std::fill( det_pool.readout_elig_success.begin(), det_pool.readout_elig_success.end(), 0.05 );
    speech_00a::apply_quantized_readout_da_stdp( det_pool, det_qs, 0.5, true );
    CHECK_EQ( t, speech_00a::hash_local_pool( det_pool ), det_before );

    speech_00a::LocalSynapsePool i16_pool = p_i4;
    speech_00a::QuantizedReadoutState i16_qs {};
    speech_00a::init_quantized_readout_state( speech_00a::ReadoutPlasticity::Int16DeltaPlastic, speech_00a::kDevSeed1,
                                              i16_pool, i16_qs, 3.0 );
    const uint64_t i16_before = speech_00a::hash_local_pool( i16_pool );
    std::fill( i16_pool.readout_elig_success.begin(), i16_pool.readout_elig_success.end(), 0.05 );
    speech_00a::apply_quantized_readout_da_stdp( i16_pool, i16_qs, 0.5, true );
    CHECK( t, speech_00a::hash_local_pool( i16_pool ) != i16_before );
}

void test_exp_a_dev_smoke_calibration_and_controls( TestRun& t )
{
    const std::vector<uint64_t> one_dev { speech_00a::kDevSeed1 };
    const std::vector<speech_00a::TrackA1CalibCandidate> grid { { 8u, 2u, 64u, 0.0, 0.0, 0.0, 0.0, false, false } };
    speech_00a::TrackA1CalibReport cal {};
    CHECK( t, speech_00a::run_track_a1_calibrate_ref( one_dev, 6u, 2u, 8u, grid, cal ).ok() );
    CHECK_EQ( t, cal.candidates.size(), static_cast<std::size_t>( 1u ) );
    std::ostringstream oss_cal;
    speech_00a::write_track_a1_calib_json( oss_cal, cal );
    const std::string j_cal = oss_cal.str();
    CHECK( t, j_cal.find( "\"plasticity_scope\": \"readout_layer_only_input_hidden_frozen\"" ) != std::string::npos );
    CHECK( t, j_cal.find( "\"int16_delta_total_bits\": 20.000000" ) != std::string::npos );
    CHECK( t, j_cal.find( "\"hybrid_int16_delta_bits_per_synapse\": 2.330000" ) != std::string::npos );

    speech_00a::ExpAControlsReport ctrl {};
    CHECK( t, speech_00a::run_exp_a_controls( one_dev, 8u, 2u, 64u, 6u, 2u, 8u, false, ctrl ).ok() );
    CHECK_EQ( t, ctrl.rows.size(), static_cast<std::size_t>( 3u ) );
    // DaZero and GateZero must not mutate weights.
    CHECK( t, !ctrl.rows[0].weights_changed );
    CHECK( t, !ctrl.rows[1].weights_changed );
}

}  // namespace

void test_speech_00a_probe( TestRun& t )
{
    test_words_non_unique_first_unit( t );
    test_fresh_noise_per_eval_trial( t );
    test_v6_plastic_fraction_and_zero_sum_spike_gated_elig( t );
    test_verdict_baselines_invalid_ties_and_control_validity( t );
    test_real_biocore_spikes_and_da_vs_gate_controls( t );
    speech_00a::SelfCheckResult self_check {};
    test_positive_negative_and_learnability_self_check( t, self_check );
    test_reward_strengthens_only_unsure_choices( t );
    test_plastic_formats_equal_frozen_and_are_not_tested( t );
    test_sieve_grid_lists_untestable_formats( t );
    test_sieve_selection_and_fault_rejection( t );
    test_single_cell_and_replay( t, self_check );
    test_exp_a_bit_budget_and_seed_hygiene( t );
    test_exp_a_paired_bootstrap_and_verdicts( t );
    test_exp_a_tie_separation_and_a2_aggregation( t );
    test_exp_a_protocol_lock_and_a1_aggregation( t );
    test_exp_a_paired_init_and_int4_det_viability( t );
    test_exp_a_dev_smoke_calibration_and_controls( t );
}
