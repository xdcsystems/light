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
}
