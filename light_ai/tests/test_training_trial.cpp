// SPDX-License-Identifier: MIT
// tests/test_training_trial.cpp
// PR-TRAIN-00 Part 2 unit tests: per-neuron spike count accessor, single-trial execution,
// readout margin rule, outcome-gated DA reward (+0.01 D1/D2), eligibility decay (5/25/50/150 ms),
// control mode weight immutability (zero/gate0/eval), exit codes 11/13, T15 20-trial drift cap,
// deterministic SplitMix64 Fisher-Yates shuffle vector, T18 seed determinism, and old alternation proof.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "bion_patch.hpp"
#include "check.hpp"
#include "training/lesson_format.hpp"
#include "training/weight_norm.hpp"
#include "training_harness_lib.hpp"
#include "training_trial.hpp"

namespace
{
    biocore::CpuNeonFp64Backend make_test_backend( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu;
        biocore::BioBackendInitConfig icfg{};
        icfg.active_neurons = 16u;
        icfg.active_compartments = 48u;
        icfg.active_synapses = 64u;
        icfg.min_axonal_delay_ticks = training::kFusedK;
        CHECK( t, cpu.init( icfg ).ok() );
        return cpu;
    }

    std::vector<uint8_t> export_snapshot( TestRun& t, const biocore::CpuNeonFp64Backend& cpu )
    {
        std::vector<uint8_t> bytes;
        CHECK( t, cpu.export_bion_v15( 0uLL, 0uLL, bytes ).ok() );
        return bytes;
    }

    void import_snapshot( TestRun& t, biocore::CpuNeonFp64Backend& cpu, const std::vector<uint8_t>& bytes )
    {
        CHECK( t, cpu.import_bion_v15( bytes.data(), bytes.size() ).ok() );
    }

    bion_patch::Field field_at( const bion_patch::Field base, const std::size_t idx )
    {
        return { base.section, base.offset + ( idx * sizeof( double ) ) };
    }

    // Builds a minimal valid in-memory Lesson for synthetic 16-neuron tests.
    // Readout group 0: {4, 5}, group 1: {6, 7}; stimulus pattern 0 drives neuron 0 (not in readout).
    // When drive_readout_class0 is true, bias B on neuron 4 is 6.0 nA so readout group 0 fires reliably
    // without touching thresholds or neuron dynamics.
    training::Lesson make_synthetic_lesson( const uint32_t stim_ticks,
                                            const uint32_t resp_begin,
                                            const uint32_t resp_end,
                                            const uint32_t trial_ticks,
                                            const uint32_t da_abs_q16,
                                            const uint32_t margin_spikes,
                                            const uint32_t trial_count,
                                            const bool drive_readout_class0 )
    {
        training::Lesson lesson{};
        lesson.header.format = training::kLessonFormatVersion;
        lesson.header.lesson_seq = 1u;
        lesson.header.phase = 1u;
        lesson.header.seed = 2026uLL;
        lesson.num_classes = 2u;
        lesson.header.stim_ticks = stim_ticks;
        lesson.header.resp_begin = resp_begin;
        lesson.header.resp_end = resp_end;
        lesson.header.trial_ticks = trial_ticks;
        lesson.header.da_abs_q16 = da_abs_q16;
        lesson.header.margin_spikes = margin_spikes;

        lesson.readout_groups[0u] = { 4u, 5u };
        lesson.readout_groups[1u] = { 6u, 7u };
        if ( drive_readout_class0 )
        {
            lesson.biases.push_back( { 4u, 6.0 } );
        }
        training::LessonPattern pat0{};
        pat0.pattern_id = 0u;
        pat0.currents.push_back( { 0u, 8.0 } );
        lesson.patterns.push_back( pat0 );

        for ( uint32_t i = 0u; i < trial_count; ++i )
        {
            lesson.trials.push_back( { i, 0u, 0u } );
        }
        return lesson;
    }

    void test_backend_spike_count_accessor( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
        CHECK( t, cpu.last_step_neuron_spikes_view().size() == 16u );
        CHECK( t, cpu.last_step_neuron_spikes( 0u ) == 0u );
        CHECK( t, cpu.last_step_neuron_spikes( 999u ) == 0u );

        const std::array<uint16_t, 1u> idx = { 0u };
        const std::array<float, 1u> cur = { 12.0f };
        biocore::SensorySpikeBatch batch{};
        batch.neuron_indices = idx.data();
        batch.input_currents_na = cur.data();
        batch.neuron_count = 1u;
        batch.current_count = 1u;

        biocore::FastStepConfig scfg{};
        scfg.dt_ms = training::kDefaultFastTickDtMs;
        scfg.fused_k = training::kFusedK;
        biocore::FastStepMetrics m{};

        uint64_t n0_total = 0uLL;
        for ( uint32_t s = 0u; s < 40u; ++s )
        {
            CHECK( t, cpu.step_fused( scfg, batch, -1, -1, m ).ok() );
            uint64_t sum = 0uLL;
            for ( std::size_t n = 0u; n < cpu.active_neurons(); ++n )
            {
                sum += cpu.last_step_neuron_spikes( n );
            }
            CHECK( t, sum == static_cast<uint64_t>( m.spike_count ) );
            n0_total += cpu.last_step_neuron_spikes( 0u );
        }
        CHECK( t, n0_total > 0uLL );

        // Silent step resets per-neuron counts.
        const biocore::SensorySpikeBatch empty{};
        for ( uint32_t s = 0u; s < 30u; ++s )
        {
            CHECK( t, cpu.step_fused( scfg, empty, -1, -1, m ).ok() );
        }
        CHECK( t, cpu.last_step_neuron_spikes( 0u ) == 0u );
    }

    void test_readout_decision_and_reward_rule( TestRun& t )
    {
        const std::array<uint64_t, training::kMaxClasses> clear = { 10uLL, 6uLL, 0uLL, 0uLL, 0uLL, 0uLL, 0uLL, 0uLL };
        const training::ReadoutDecision d1 = training::evaluate_readout_response( clear, 2u, 4u );
        CHECK( t, d1.has_response && d1.predicted_class == 0u && d1.margin_observed == 4uLL );

        const training::ReadoutDecision d2 = training::evaluate_readout_response( clear, 2u, 5u );
        CHECK( t, !d2.has_response && d2.predicted_class == training::kNoResponseClass );

        const std::array<uint64_t, training::kMaxClasses> tied = { 7uLL, 7uLL, 0uLL, 0uLL, 0uLL, 0uLL, 0uLL, 0uLL };
        const training::ReadoutDecision d3 = training::evaluate_readout_response( tied, 2u, 1u );
        CHECK( t, !d3.has_response );

        CHECK( t, training::select_trial_reward_da( training::TrialMode::Lesson, training::TrialResponseKind::Correct, 0.01 ) == 0.01f );
        CHECK( t, training::select_trial_reward_da( training::TrialMode::Lesson, training::TrialResponseKind::Incorrect, 0.01 ) == -0.01f );
        CHECK( t, training::select_trial_reward_da( training::TrialMode::Lesson, training::TrialResponseKind::NoResponse, 0.01 ) == 0.0f );
        CHECK( t, training::select_trial_reward_da( training::TrialMode::Zero, training::TrialResponseKind::Correct, 0.01 ) == 0.0f );
        CHECK( t, training::select_trial_reward_da( training::TrialMode::Gate0, training::TrialResponseKind::Correct, 0.01 ) == 0.0f );
        CHECK( t, training::select_trial_reward_da( training::TrialMode::Eval, training::TrialResponseKind::Correct, 0.01 ) == 0.0f );
        CHECK( t, training::select_trial_reward_da( training::TrialMode::Lesson, training::TrialResponseKind::Correct, 0.9 ) == 0.25f );
    }

    // TZ 5.5 + Entry 054: single reward +0.01 gives 1 slow STDP pass and shift 0.02 * da * e_ij,
    // with reversed sign on D2 synapses (s % 5 == 4).
    void test_single_reward_d1_d2_exact_shift( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
        std::vector<uint8_t> snap = export_snapshot( t, cpu );
        const bion_patch::Layout lay( snap );

        // Inject e_ij = 1.0 on D1 synapse s=0 and D2 synapse s=4; keep neurons 0..3 silent by not driving them.
        // We pick synapses whose pre/post neurons are NOT neuron 4 (readout driver) so their e_ij decays purely
        // by 0.999^ticks with zero STDP interference.
        const std::size_t s_d1 = 10u;  // 10 % 5 == 0 -> D1
        const std::size_t s_d2 = 14u;  // 14 % 5 == 4 -> D2
        snap = bion_patch::with_value<double>( snap, field_at( lay.e_ij(), s_d1 ), 1.0 );
        snap = bion_patch::with_value<double>( snap, field_at( lay.e_ij(), s_d2 ), 1.0 );
        import_snapshot( t, cpu, snap );

        const double w_d1_before = cpu.synapse_weight( s_d1 );
        const double w_d2_before = cpu.synapse_weight( s_d2 );

        // da_abs_q16 = 655 -> 655 / 65536 = 0.0099945068359375 (~0.01, exact in float & double).
        training::Lesson lesson = make_synthetic_lesson( 10u, 0u, 200u, 220u, 655u, 1u, 1u, true );
        lesson.patterns[0u].currents.clear();  // avoid firing neuron 0; readout neuron 4 driven by bias B
        lesson.patterns[0u].currents.push_back( { 15u, 0.1 } );  // tiny sub-threshold stim on neuron 15

        training::TrialSessionConfig cfg{};
        cfg.mode = training::TrialMode::Lesson;
        training::TrialSessionSummary sum{};
        CHECK( t, training::run_lesson_trials( cpu, lesson, cfg, sum ).ok() );
        CHECK( t, sum.outcome == training::TrialSessionStatus::Ok && sum.exit_code == 0 );
        CHECK( t, sum.slow_stdp_passes == 1uLL && sum.nonzero_rewards == 1uLL );
        CHECK( t, sum.correct_count == 1u );

        const double da = static_cast<double>( sum.trials[0u].reward_da );
        CHECK( t, std::fabs( da - ( 655.0 / 65536.0 ) ) < 1.0e-12 );

        // e_ij decays 0.999 per tick for resp_end + fused_k = 210 ticks before apply_da_stdp_pass().
        const double expected_e = std::pow( 0.999, 210.0 );
        const double expected_dw = 0.02 * da * expected_e;
        const double actual_dw_d1 = cpu.synapse_weight( s_d1 ) - w_d1_before;
        const double actual_dw_d2 = cpu.synapse_weight( s_d2 ) - w_d2_before;

        CHECK( t, std::fabs( actual_dw_d1 - expected_dw ) < 1.0e-12 );
        CHECK( t, std::fabs( actual_dw_d2 + expected_dw ) < 1.0e-12 );
        CHECK( t, cpu.e_ij_view()[s_d1] == 0.0 && cpu.e_ij_view()[s_d2] == 0.0 );
    }

    // TZ 5.5 + Entry 054: reward delay at 5, 25, 50, 150 ms decays strictly by 0.999^ticks.
    void test_reward_delay_eligibility_decay( TestRun& t )
    {
        const std::array<uint32_t, 4u> resp_ends = { 100u, 500u, 1000u, 3000u };  // 5, 25, 50, 150 ms at dt=0.05ms
        std::array<double, 4u> shifts{};

        const biocore::CpuNeonFp64Backend base = make_test_backend( t );
        std::vector<uint8_t> snap = export_snapshot( t, base );
        const bion_patch::Layout lay( snap );
        const std::size_t s_d1 = 10u;
        snap = bion_patch::with_value<double>( snap, field_at( lay.e_ij(), s_d1 ), 1.0 );

        for ( std::size_t k = 0u; k < resp_ends.size(); ++k )
        {
            biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
            import_snapshot( t, cpu, snap );
            const double w_before = cpu.synapse_weight( s_d1 );

            const uint32_t re = resp_ends[k];
            training::Lesson lesson = make_synthetic_lesson( 10u, 0u, re, re + 20u, 655u, 1u, 1u, true );
            lesson.patterns[0u].currents.clear();
            lesson.patterns[0u].currents.push_back( { 15u, 0.1 } );

            training::TrialSessionConfig cfg{};
            cfg.mode = training::TrialMode::Lesson;
            training::TrialSessionSummary sum{};
            CHECK( t, training::run_lesson_trials( cpu, lesson, cfg, sum ).ok() );
            CHECK( t, sum.slow_stdp_passes == 1uLL );

            const double dw = cpu.synapse_weight( s_d1 ) - w_before;
            const double da = static_cast<double>( sum.trials[0u].reward_da );
            const double expected = 0.02 * da * std::pow( 0.999, static_cast<double>( re + training::kFusedK ) );
            CHECK( t, std::fabs( dw - expected ) < 1.0e-12 );
            shifts[k] = dw;
        }
        CHECK( t, shifts[0u] > shifts[1u] && shifts[1u] > shifts[2u] && shifts[2u] > shifts[3u] && shifts[3u] > 0.0 );
    }

    // TZ T5, T13, T14 + Entry 054: zero, gate0, eval leave BOTH w_curr and w_late bit-identical
    // even when w_curr != w_late initially (proving run_slow_stdp == 0 on zero reward).
    // Lesson mode with zero weight change returns exit code 11.
    void test_control_modes_and_exit_codes_11_13( TestRun& t )
    {
        const biocore::CpuNeonFp64Backend base = make_test_backend( t );
        std::vector<uint8_t> snap = export_snapshot( t, base );
        const bion_patch::Layout lay( snap );
        snap = bion_patch::with_value<double>( snap, field_at( lay.w_curr(), 0u ), 0.75 );
        snap = bion_patch::with_value<double>( snap, field_at( lay.w_late(), 0u ), 0.50 );
        snap = bion_patch::with_value<double>( snap, field_at( lay.e_ij(), 10u ), 1.0 );

        const std::array<training::TrialMode, 3u> modes = {
            training::TrialMode::Zero,
            training::TrialMode::Gate0,
            training::TrialMode::Eval,
        };
        const training::Lesson active_lesson = make_synthetic_lesson( 10u, 0u, 200u, 220u, 655u, 1u, 2u, true );

        for ( const training::TrialMode mode : modes )
        {
            biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
            import_snapshot( t, cpu, snap );

            training::TrialSessionConfig cfg{};
            cfg.mode = mode;
            training::TrialSessionSummary sum{};
            CHECK( t, training::run_lesson_trials( cpu, active_lesson, cfg, sum ).ok() );
            CHECK( t, sum.outcome == training::TrialSessionStatus::Ok && sum.exit_code == 0 );
            CHECK( t, sum.slow_stdp_passes == 0uLL && sum.nonzero_rewards == 0uLL );
            CHECK( t, sum.w_curr_hash_before == sum.w_curr_hash_after );
            CHECK( t, sum.w_late_hash_before == sum.w_late_hash_after );
            CHECK( t, cpu.w_late_view()[0u] == 0.50 );
        }

        // Lesson mode with NoResponse (silent readout) -> zero weight change -> exit code 11, w_late untouched.
        biocore::CpuNeonFp64Backend cpu_silent = make_test_backend( t );
        import_snapshot( t, cpu_silent, snap );
        training::Lesson silent_lesson = make_synthetic_lesson( 10u, 0u, 100u, 120u, 655u, 1u, 1u, false );
        silent_lesson.patterns[0u].currents.clear();
        silent_lesson.patterns[0u].currents.push_back( { 15u, 0.1 } );

        training::TrialSessionConfig cfg_lesson{};
        cfg_lesson.mode = training::TrialMode::Lesson;
        training::TrialSessionSummary sum_silent{};
        CHECK( t, training::run_lesson_trials( cpu_silent, silent_lesson, cfg_lesson, sum_silent ).ok() );
        CHECK( t, sum_silent.outcome == training::TrialSessionStatus::LessonZeroWeightChange );
        CHECK( t, sum_silent.exit_code == training::kTrialExitLessonZeroWeightChange );
        CHECK( t, sum_silent.slow_stdp_passes == 0uLL && sum_silent.nonzero_rewards == 0uLL );
        CHECK( t, cpu_silent.w_late_view()[0u] == 0.50 );

        // T14 parity check: mismatch yields exit code 13.
        CHECK( t, training::check_slow_stdp_pass_parity( 5uLL, 5uLL ) == training::kTrialExitOk );
        CHECK( t, training::check_slow_stdp_pass_parity( 4uLL, 5uLL ) == training::kTrialExitSlowStdpCountMismatch );
        CHECK( t, training::check_slow_stdp_pass_parity( 6uLL, 5uLL ) == training::kTrialExitSlowStdpCountMismatch );
    }

    // TZ T5 + Entry 054: Python-verified SplitMix64 Fisher-Yates permutation vector and pattern order preservation.
    void test_shuffled_permutation_vector_and_determinism( TestRun& t )
    {
        training::Lesson lesson = make_synthetic_lesson( 10u, 0u, 100u, 120u, 655u, 1u, 12u, true );
        lesson.num_classes = 4u;
        lesson.readout_groups[2u] = { 8u, 9u };
        lesson.readout_groups[3u] = { 10u, 11u };
        for ( uint32_t i = 0u; i < 12u; ++i )
        {
            lesson.trials[i].class_id = i % 4u;
        }

        // Exact host Python SplitMix64 + Fisher-Yates reference vectors:
        // seed=2026: [3, 3, 1, 1, 2, 0, 2, 1, 0, 0, 2, 3]
        // seed=42:   [1, 2, 3, 2, 3, 3, 0, 2, 0, 0, 1, 1]
        lesson.header.seed = 2026uLL;
        const std::vector<uint32_t> perm_2026 = training::build_shuffled_class_labels( lesson );
        const std::array<uint32_t, 12u> expected_2026 = { 3u, 3u, 1u, 1u, 2u, 0u, 2u, 1u, 0u, 0u, 2u, 3u };
        CHECK( t, perm_2026.size() == expected_2026.size() );
        CHECK( t, std::equal( expected_2026.begin(), expected_2026.end(), perm_2026.begin(), perm_2026.end() ) );

        lesson.header.seed = 42uLL;
        const std::vector<uint32_t> perm_42 = training::build_shuffled_class_labels( lesson );
        const std::array<uint32_t, 12u> expected_42 = { 1u, 2u, 3u, 2u, 3u, 3u, 0u, 2u, 0u, 0u, 1u, 1u };
        CHECK( t, std::equal( expected_42.begin(), expected_42.end(), perm_42.begin(), perm_42.end() ) );

        // T18: two runs with identical initial state and seed produce identical weight hashes.
        const biocore::CpuNeonFp64Backend base = make_test_backend( t );
        std::vector<uint8_t> snap = export_snapshot( t, base );
        const bion_patch::Layout lay( snap );
        snap = bion_patch::with_value<double>( snap, field_at( lay.e_ij(), 10u ), 1.0 );

        training::Lesson det_lesson = make_synthetic_lesson( 10u, 0u, 200u, 220u, 655u, 1u, 3u, true );
        det_lesson.header.seed = 2026uLL;
        det_lesson.trials[1u].class_id = 1u;

        biocore::CpuNeonFp64Backend cpu_a = make_test_backend( t );
        biocore::CpuNeonFp64Backend cpu_b = make_test_backend( t );
        import_snapshot( t, cpu_a, snap );
        import_snapshot( t, cpu_b, snap );

        training::TrialSessionConfig cfg{};
        cfg.mode = training::TrialMode::Shuffled;
        training::TrialSessionSummary sum_a{};
        training::TrialSessionSummary sum_b{};
        CHECK( t, training::run_lesson_trials( cpu_a, det_lesson, cfg, sum_a ).ok() );
        CHECK( t, training::run_lesson_trials( cpu_b, det_lesson, cfg, sum_b ).ok() );
        CHECK( t, sum_a.w_curr_hash_after == sum_b.w_curr_hash_after );
        CHECK( t, sum_a.w_late_hash_after == sum_b.w_late_hash_after );
        CHECK( t, cpu_a.compute_state_digest().fnv1a_64 == cpu_b.compute_state_digest().fnv1a_64 );
        CHECK( t, sum_a.trials[0u].pattern_id == det_lesson.trials[0u].pattern_id &&
                     sum_a.trials[1u].pattern_id == det_lesson.trials[1u].pattern_id );
    }

    // TZ T4 + Entry 058: compute_step_da_delta alternation is deleted; outcome-gated reward
    // keeps identical sign and magnitude on identical responses across consecutive trials.
    void test_old_alternation_vs_outcome_gated_reward( TestRun& t )
    {

        biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
        std::vector<uint8_t> snap = export_snapshot( t, cpu );
        const bion_patch::Layout lay( snap );
        snap = bion_patch::with_value<double>( snap, field_at( lay.e_ij(), 10u ), 1.0 );

        training::Lesson lesson = make_synthetic_lesson( 10u, 0u, 200u, 220u, 16384u, 1u, 1u, true );
        lesson.patterns[0u].currents.clear();
        lesson.patterns[0u].currents.push_back( { 15u, 0.1 } );
        training::TrialSessionConfig cfg{};
        cfg.mode = training::TrialMode::Lesson;
        training::TrialScratchBuffers scratch{};
        training::TrialGovernorState gov{};

        import_snapshot( t, cpu, snap );
        training::TrialResult tr0{};
        CHECK( t, training::run_single_trial( cpu, lesson, lesson.patterns[0u], 0u, 0u, cfg, scratch, gov, tr0 ).ok() );

        import_snapshot( t, cpu, snap );
        training::TrialResult tr1{};
        CHECK( t, training::run_single_trial( cpu, lesson, lesson.patterns[0u], 1u, 0u, cfg, scratch, gov, tr1 ).ok() );

        CHECK( t, ( tr0.decision.group_spikes[0u] > 0uLL ) && ( tr1.decision.group_spikes[0u] > 0uLL ) );
        CHECK( t, ( tr0.reward_da > 0.0f ) && ( tr1.reward_da > 0.0f ) );
        CHECK( t, tr0.reward_da == tr1.reward_da );
    }

    // TZ T15 + Entry 054: every 20 trials max |w_curr[s] - w_start[s]| <= 0.05, else abort.
    // Also verify FiringRateGovernor inside a trial never closes da_stdp_gate, only aborts session.
    void test_drift_cap_20_trials_and_governor_gate_invariant( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
        std::vector<uint8_t> snap = export_snapshot( t, cpu );
        const bion_patch::Layout lay( snap );
        // Inject huge e_ij = 20.0 on D1 synapse 10 so a single +0.25 reward shifts w_curr by ~0.09 > 0.05.
        snap = bion_patch::with_value<double>( snap, field_at( lay.e_ij(), 10u ), 20.0 );
        import_snapshot( t, cpu, snap );

        training::Lesson lesson = make_synthetic_lesson( 10u, 0u, 200u, 220u, 16384u, 1u, 25u, true );
        lesson.patterns[0u].currents.clear();
        lesson.patterns[0u].currents.push_back( { 15u, 0.1 } );

        training::TrialSessionConfig cfg{};
        cfg.mode = training::TrialMode::Lesson;
        training::TrialSessionSummary sum{};
        CHECK( t, training::run_lesson_trials( cpu, lesson, cfg, sum ).ok() );
        CHECK( t, sum.outcome == training::TrialSessionStatus::WeightDriftExceeded );
        CHECK( t, sum.exit_code == training::kTrialExitWeightDriftExceeded );
        CHECK( t, sum.trials_executed == 20u && sum.drift_checks_run == 1u );
        CHECK( t, sum.max_abs_weight_drift > training::kHardSessionWeightDriftCap );

        // Governor inside trial must NOT close da_stdp_gate; it only aborts the session.
        biocore::CpuNeonFp64Backend cpu_gov = make_test_backend( t );
        training::Lesson short_lesson = make_synthetic_lesson( 60u, 0u, 100u, 120u, 655u, 1u, 1u, false );
        short_lesson.patterns[0u].currents.clear();
        short_lesson.patterns[0u].currents.push_back( { 15u, 0.1 } );

        training::TrialSessionConfig gov_cfg{};
        gov_cfg.mode = training::TrialMode::Lesson;
        gov_cfg.governor.enabled = true;
        gov_cfg.governor.window_bio_sec = 0.001;  // 2 steps = 1 ms window inside stimulus
        gov_cfg.governor.zero_hz_abort_sec = 0.002;  // 2 stimulus windows = 2 ms
        training::TrialSessionSummary gov_sum{};
        CHECK( t, training::run_lesson_trials( cpu_gov, short_lesson, gov_cfg, gov_sum ).ok() );
        CHECK( t, gov_sum.outcome == training::TrialSessionStatus::GovernorZeroHzAbort );
        CHECK( t, gov_sum.trials.size() == 1u && gov_sum.trials[0u].governor_aborted );
        CHECK( t, gov_sum.trials[0u].gate_open_steps == gov_sum.trials[0u].steps_executed );
    }

    // Entry 057 #1: 0.05 drift cap must also apply to trailing partial blocks (10 trials and 25 trials).
    void test_entry057_drift_trailing_blocks( TestRun& t )
    {
        // Case A: 10-trial lesson exceeding 0.05 drift -> WeightDriftExceeded (drift_checks_run == 1).
        biocore::CpuNeonFp64Backend cpu10 = make_test_backend( t );
        std::vector<uint8_t> snap10 = export_snapshot( t, cpu10 );
        const bion_patch::Layout lay10( snap10 );
        snap10 = bion_patch::with_value<double>( snap10, field_at( lay10.e_ij(), 10u ), 20.0 );
        import_snapshot( t, cpu10, snap10 );

        training::Lesson lesson10 = make_synthetic_lesson( 10u, 0u, 200u, 220u, 16384u, 1u, 10u, true );
        lesson10.patterns[0u].currents.clear();
        lesson10.patterns[0u].currents.push_back( { 15u, 0.1 } );

        training::TrialSessionConfig cfg{};
        cfg.mode = training::TrialMode::Lesson;
        training::TrialSessionSummary sum10{};
        CHECK( t, training::run_lesson_trials( cpu10, lesson10, cfg, sum10 ).ok() );
        CHECK( t, sum10.outcome == training::TrialSessionStatus::WeightDriftExceeded );
        CHECK( t, sum10.exit_code == training::kTrialExitWeightDriftExceeded );
        CHECK( t, sum10.trials_executed == 10u && sum10.drift_checks_run == 1u );
        CHECK( t, sum10.max_abs_weight_drift > training::kHardSessionWeightDriftCap );

        // Case B: 25-trial lesson where first 20 trials stay <= 0.05 (NoResponse, 0 drift) and trial 21 pushes > 0.05.
        biocore::CpuNeonFp64Backend cpu25 = make_test_backend( t );
        std::vector<uint8_t> snap25 = export_snapshot( t, cpu25 );
        const bion_patch::Layout lay25( snap25 );
        snap25 = bion_patch::with_value<double>( snap25, field_at( lay25.e_ij(), 10u ), 120.0 );
        import_snapshot( t, cpu25, snap25 );

        training::Lesson lesson25 = make_synthetic_lesson( 40u, 0u, 60u, 80u, 16384u, 1u, 25u, false );
        lesson25.patterns[0u].currents.clear();
        lesson25.patterns[0u].currents.push_back( { 15u, 0.1 } );
        training::LessonPattern fire_pat{};
        fire_pat.pattern_id = 1u;
        fire_pat.currents.push_back( { 4u, 14.0 } );
        lesson25.patterns.push_back( fire_pat );
        for ( std::size_t i = 20u; i < 25u; ++i )
        {
            lesson25.trials[i].pattern_id = 1u;
        }
        training::TrialSessionSummary sum25{};
        CHECK( t, training::run_lesson_trials( cpu25, lesson25, cfg, sum25 ).ok() );
        CHECK( t, sum25.outcome == training::TrialSessionStatus::WeightDriftExceeded );
        CHECK( t, sum25.exit_code == training::kTrialExitWeightDriftExceeded );
        CHECK( t, sum25.trials_executed == 25u && sum25.drift_checks_run == 2u );
        CHECK( t, sum25.max_abs_weight_drift > training::kHardSessionWeightDriftCap );
    }

    // Entry 057 #2 & #3: 100 ms bio-time windowing catches intermittent high rate (62.5 Hz > 20 Hz);
    // silence only accumulates in windows with stimulus (pauses and bias B never count as stimulus).
    void test_entry057_windowed_high_hz_and_stim_only_silence( TestRun& t )
    {
        training::TrialGovernorConfig hi_cfg{};
        hi_cfg.enabled = true;
        hi_cfg.max_hz = 20.0;
        hi_cfg.high_hz_abort_sec = 0.5;
        hi_cfg.zero_hz_abort_sec = 0.5;
        hi_cfg.window_bio_sec = 0.1;

        training::TrialGovernorState hi_st{};
        bool hi_aborted = false;
        // 16 neurons, 0.5 ms/step -> 200 steps = 100 ms window. 100 spikes/window = 62.5 Hz > 20 Hz
        // even though 50% of individual steps have 0 spikes (per-step check never fired).
        for ( uint32_t s = 0u; s < 1000u; ++s )
        {
            const uint32_t sp = ( ( s % 2u ) == 0u ) ? 1u : 0u;
            if ( training::detail::observe_trial_governor( hi_cfg, sp, 16u, 0.0005, true, hi_st ) )
            {
                hi_aborted = true;
                break;
            }
        }
        CHECK( t, hi_aborted && hi_st.high_hz_aborted && !hi_st.zero_hz_aborted );

        // Silence rule: 0.6 s of pause-only (no stimulus) must NOT abort and leaves zero_hz_bio_sec == 0.
        training::TrialGovernorState sil_st{};
        bool sil_aborted = false;
        for ( uint32_t s = 0u; s < 1200u; ++s )
        {
            sil_aborted = sil_aborted || training::detail::observe_trial_governor( hi_cfg, 0u, 16u, 0.0005, false, sil_st );
        }
        CHECK( t, !sil_aborted && sil_st.zero_hz_bio_sec == 0.0 );

        // 3 stimulus windows (0.3 s) + 4 pause windows (0.4 s) -> 0.3 s accumulated, no abort.
        for ( uint32_t s = 0u; s < 600u; ++s )
        {
            sil_aborted = sil_aborted || training::detail::observe_trial_governor( hi_cfg, 0u, 16u, 0.0005, true, sil_st );
        }
        for ( uint32_t s = 0u; s < 800u; ++s )
        {
            sil_aborted = sil_aborted || training::detail::observe_trial_governor( hi_cfg, 0u, 16u, 0.0005, false, sil_st );
        }
        CHECK( t, !sil_aborted && std::fabs( sil_st.zero_hz_bio_sec - 0.3 ) < 1.0e-9 );

        // Any spike in a window resets silence counter to 0.
        for ( uint32_t s = 0u; s < 200u; ++s )
        {
            const uint32_t sp = ( s == 50u ) ? 1u : 0u;
            sil_aborted = sil_aborted || training::detail::observe_trial_governor( hi_cfg, sp, 16u, 0.0005, false, sil_st );
        }
        CHECK( t, !sil_aborted && sil_st.zero_hz_bio_sec == 0.0 );

        // 5 stimulus windows (0.5 s) with 0 spikes -> zero_hz_aborted.
        for ( uint32_t s = 0u; s < 1000u; ++s )
        {
            if ( training::detail::observe_trial_governor( hi_cfg, 0u, 16u, 0.0005, true, sil_st ) )
            {
                sil_aborted = true;
                break;
            }
        }
        CHECK( t, sil_aborted && sil_st.zero_hz_aborted );
    }

    // Entry 057 #3 (lesson-level): Bias B alone without pattern stimulus must NOT accumulate silence.
    void test_entry057_bias_b_not_stimulus( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu_bias = make_test_backend( t );
        training::Lesson bias_only = make_synthetic_lesson( 10u, 0u, 100u, 120u, 655u, 1u, 2u, false );
        bias_only.patterns[0u].currents.clear();
        bias_only.biases.push_back( { 15u, 0.1 } );
        training::TrialSessionConfig bias_cfg{};
        bias_cfg.mode = training::TrialMode::Eval;
        bias_cfg.governor.enabled = true;
        bias_cfg.governor.window_bio_sec = 0.002;
        bias_cfg.governor.zero_hz_abort_sec = 0.004;
        training::TrialSessionSummary bias_sum{};
        CHECK( t, training::run_lesson_trials( cpu_bias, bias_only, bias_cfg, bias_sum ).ok() );
        CHECK( t, bias_sum.outcome == training::TrialSessionStatus::Ok && bias_sum.governor_state.zero_hz_bio_sec == 0.0 );
    }

    // Entry 057 #4: real backend slow_stdp_pass_count() after early exit; extra pass triggers exit 13.
    void test_entry057_backend_slow_stdp_counter_and_exit_13( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
        CHECK_EQ( t, cpu.slow_stdp_pass_count(), 0uLL );

        biocore::FastStepConfig sc{};
        sc.dt_ms = 0.05;
        sc.fused_k = 10u;
        biocore::FastStepMetrics m{};
        const biocore::SensorySpikeBatch empty{};

        // run_slow_stdp = 0 -> counter stays 0.
        sc.da_stdp_gate = 1u;
        sc.run_slow_stdp = 0u;
        CHECK( t, cpu.step_fused( sc, empty, -1, -1, m ).ok() );
        CHECK_EQ( t, cpu.slow_stdp_pass_count(), 0uLL );

        // run_slow_stdp = 1 but da_stdp_gate = 0 -> early exit, counter stays 0.
        sc.da_stdp_gate = 0u;
        sc.run_slow_stdp = 1u;
        CHECK( t, cpu.step_fused( sc, empty, -1, -1, m ).ok() );
        CHECK_EQ( t, cpu.slow_stdp_pass_count(), 0uLL );

        // Non-finite da_delta -> early exit, counter stays 0.
        sc.da_stdp_gate = 1u;
        sc.run_slow_stdp = 1u;
        sc.da_delta = std::numeric_limits<float>::quiet_NaN();
        CHECK( t, !cpu.step_fused( sc, empty, -1, -1, m ).ok() );
        CHECK_EQ( t, cpu.slow_stdp_pass_count(), 0uLL );
        sc.da_delta = 0.0f;

        // run_slow_stdp = 1 and da_stdp_gate = 1 -> counter increments to 1.
        sc.da_stdp_gate = 1u;
        sc.run_slow_stdp = 1u;
        CHECK( t, cpu.step_fused( sc, empty, -1, -1, m ).ok() );
        CHECK_EQ( t, cpu.slow_stdp_pass_count(), 1uLL );

        // Run a 1-trial lesson, then inject an extra slow-STDP pass and verify finalize catches exit 13.
        std::vector<double> start_w;
        training::snapshot_active_w_curr( cpu, start_w );
        const std::vector<double> start_wl = cpu.w_late_view();
        const uint64_t passes_before = cpu.slow_stdp_pass_count();

        const training::Lesson lesson = make_synthetic_lesson( 10u, 0u, 200u, 220u, 655u, 1u, 1u, true );
        training::TrialSessionConfig cfg{};
        cfg.mode = training::TrialMode::Lesson;
        training::TrialSessionSummary sum{};
        CHECK( t, training::run_lesson_trials( cpu, lesson, cfg, sum ).ok() );
        CHECK_EQ( t, sum.slow_stdp_passes, 1uLL );
        CHECK_EQ( t, cpu.slow_stdp_pass_count() - passes_before, 1uLL );

        // Extra pass on backend -> finalize_session_weight_checks reports SlowStdpCountMismatch (exit 13).
        CHECK( t, cpu.step_fused( sc, empty, -1, -1, m ).ok() );
        sum.outcome = training::TrialSessionStatus::Ok;
        sum.exit_code = training::kTrialExitOk;
        training::detail::finalize_session_weight_checks( cpu, cfg, 20u, 0.05, passes_before, start_w, start_wl, sum );
        CHECK( t, sum.outcome == training::TrialSessionStatus::SlowStdpCountMismatch );
        CHECK_EQ( t, sum.exit_code, training::kTrialExitSlowStdpCountMismatch );
    }

    // Entry 057 #5: post-step metrics.ion_drift_max > 1e-9 and NaN/Inf faults abort immediately.
    void test_entry057_post_step_ion_drift_abort( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
        cpu.debug_perturb_ion( 0u, 0u, 1.0e-6 );

        const training::Lesson lesson = make_synthetic_lesson( 10u, 0u, 100u, 120u, 655u, 1u, 3u, false );
        training::TrialSessionConfig cfg{};
        cfg.mode = training::TrialMode::Eval;
        training::TrialSessionSummary sum{};
        CHECK( t, training::run_lesson_trials( cpu, lesson, cfg, sum ).ok() );
        CHECK( t, sum.outcome == training::TrialSessionStatus::IonDriftAbort );
        CHECK_EQ( t, sum.exit_code, training::kTrialExitInvariantAbort );
        CHECK( t, sum.trials_executed == 1u && sum.trials.size() == 1u );
        CHECK( t, sum.trials[0u].steps_executed == 1u && sum.trials[0u].ion_drift_aborted );
        CHECK( t, sum.max_ion_drift > training::kHardIonDriftCap );

        // Non-finite V_m fault -> NanOrInvariantAbort (exit 17).
        biocore::CpuNeonFp64Backend cpu_nan = make_test_backend( t );
        cpu_nan.debug_set_vm( 0u, std::numeric_limits<double>::quiet_NaN() );
        training::TrialSessionSummary nan_sum{};
        CHECK( t, training::run_lesson_trials( cpu_nan, lesson, cfg, nan_sum ).ok() );
        CHECK( t, nan_sum.outcome == training::TrialSessionStatus::NanOrInvariantAbort );
        CHECK_EQ( t, nan_sum.exit_code, training::kTrialExitInvariantAbort );
        CHECK( t, nan_sum.trials_executed == 1u && nan_sum.trials[0u].invariant_aborted );
    }

    void check_b1_rejects_without_mutation( TestRun& t, const training::Lesson& bad_lesson,
                                            const training::LessonPattern& pat0 )
    {
        biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
        const uint64_t digest_before = cpu.compute_state_digest().fnv1a_64;
        const uint64_t passes_before = cpu.slow_stdp_pass_count();
        std::vector<double> w_before;
        training::snapshot_active_w_curr( cpu, w_before );
        const uint64_t w_hash_before = training::hash_weights_fnv1a( w_before );

        training::TrialSessionConfig cfg{};
        cfg.mode = training::TrialMode::Lesson;
        training::TrialSessionSummary summary{};
        summary.trials_executed = 77u;
        const Status st = training::run_lesson_trials( cpu, bad_lesson, cfg, summary );
        CHECK( t, !st.ok() );
        CHECK_EQ( t, st.code(), Errc::Invalid );
        CHECK_EQ( t, summary.trials_executed, 77u );
        CHECK_EQ( t, cpu.compute_state_digest().fnv1a_64, digest_before );
        CHECK_EQ( t, cpu.slow_stdp_pass_count(), passes_before );
        std::vector<double> w_after;
        training::snapshot_active_w_curr( cpu, w_after );
        CHECK_EQ( t, training::hash_weights_fnv1a( w_after ), w_hash_before );

        training::TrialScratchBuffers scratch{};
        training::TrialGovernorState gov{};
        training::TrialResult tr{};
        const Status sst = training::run_single_trial( cpu, bad_lesson, pat0, 0u, 0u, cfg, scratch, gov, tr );
        CHECK( t, !sst.ok() );
        CHECK_EQ( t, sst.code(), Errc::Invalid );
        CHECK_EQ( t, cpu.compute_state_digest().fnv1a_64, digest_before );
    }

    void test_b1_preflight_pattern_and_trial_validation( TestRun& t )
    {
        // Base 2-trial lesson where trial 0 mutates weights if executed.
        const training::Lesson base = make_synthetic_lesson( 10u, 0u, 200u, 220u, 655u, 1u, 2u, true );
        CHECK( t, !base.patterns.empty() );
        CHECK( t, base.trials.size() >= 2u );

        // Case 1: Pattern referenced only by trial 1 has neuron == active_neurons (16).
        training::Lesson bad_pat_neuron = base;
        training::LessonPattern pat1 = base.patterns[0];
        pat1.pattern_id = 1u;
        pat1.currents.push_back( training::LessonCurrent{ 16u, 5.0f } );
        bad_pat_neuron.patterns.push_back( pat1 );
        bad_pat_neuron.trials[1].pattern_id = 1u;
        check_b1_rejects_without_mutation( t, bad_pat_neuron, bad_pat_neuron.patterns[0] );

        // Case 2: Trial 1 references unknown pattern_id.
        training::Lesson bad_pat_id = base;
        bad_pat_id.trials[1].pattern_id = 99u;
        check_b1_rejects_without_mutation( t, bad_pat_id, bad_pat_id.patterns[0] );

        // Case 3: Trial 1 has class_id == num_classes.
        training::Lesson bad_class = base;
        bad_class.trials[1].class_id = bad_class.num_classes;
        check_b1_rejects_without_mutation( t, bad_class, bad_class.patterns[0] );

        // 4) Late trial pattern has float-overflowing current_na.
        training::Lesson bad_curr = base;
        training::LessonPattern bad_curr_pat{};
        bad_curr_pat.pattern_id = 1u;
        bad_curr_pat.currents.push_back( { 1u, 1.0e40 } );
        bad_curr.patterns.push_back( bad_curr_pat );
        bad_curr.trials[1u].pattern_id = 1u;
        check_b1_rejects_without_mutation( t, bad_curr, bad_curr.patterns[0u] );
    }

    void check_b2_invalid_governor( TestRun& t, const training::Lesson& lesson,
                                    const training::TrialGovernorConfig& bad_gov )
    {
        biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
        const uint64_t digest_before = cpu.compute_state_digest().fnv1a_64;

        training::TrialSessionConfig cfg{};
        cfg.mode = training::TrialMode::Eval;
        cfg.governor = bad_gov;

        training::TrialSessionSummary summary{};
        const Status st = training::run_lesson_trials( cpu, lesson, cfg, summary );
        CHECK( t, !st.ok() );
        CHECK_EQ( t, st.code(), Errc::Invalid );
        CHECK_EQ( t, cpu.compute_state_digest().fnv1a_64, digest_before );

        training::TrialScratchBuffers scratch{};
        training::TrialGovernorState gov{};
        training::TrialResult tr{};
        const Status sst =
            training::run_single_trial( cpu, lesson, lesson.patterns[0], 0u, 0u, cfg, scratch, gov, tr );
        CHECK( t, !sst.ok() );
        CHECK_EQ( t, sst.code(), Errc::Invalid );
        CHECK_EQ( t, cpu.compute_state_digest().fnv1a_64, digest_before );
    }

    void test_b2_governor_config_validation( TestRun& t )
    {
        const training::Lesson lesson = make_synthetic_lesson( 10u, 0u, 200u, 220u, 655u, 1u, 2u, true );
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();

        // Disabled governor skips validation even with invalid values.
        {
            biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
            training::TrialSessionConfig cfg{};
            cfg.mode = training::TrialMode::Eval;
            cfg.governor.enabled = false;
            cfg.governor.max_hz = qnan;
            cfg.governor.window_bio_sec = -1.0;
            training::TrialSessionSummary summary{};
            CHECK( t, training::run_lesson_trials( cpu, lesson, cfg, summary ).ok() );
        }

        // Enabled governor rejects non-finite, non-positive, or out-of-ceiling values on every field.
        training::TrialGovernorConfig base{};
        base.enabled = true;

        const std::array<double, 5> bad_zero_sec{ 0.0, -0.1, 10.01, qnan, inf };
        for ( const double v : bad_zero_sec )
        {
            training::TrialGovernorConfig g = base;
            g.zero_hz_abort_sec = v;
            check_b2_invalid_governor( t, lesson, g );
        }
        const std::array<double, 5> bad_high_sec{ 0.0, -0.1, 5.01, qnan, inf };
        for ( const double v : bad_high_sec )
        {
            training::TrialGovernorConfig g = base;
            g.high_hz_abort_sec = v;
            check_b2_invalid_governor( t, lesson, g );
        }
        const std::array<double, 5> bad_max_hz{ 0.0, -1.0, 1000.01, qnan, inf };
        for ( const double v : bad_max_hz )
        {
            training::TrialGovernorConfig g = base;
            g.max_hz = v;
            check_b2_invalid_governor( t, lesson, g );
        }
        const std::array<double, 5> bad_win_sec{ 0.0, -0.01, 1.01, qnan, inf };
        for ( const double v : bad_win_sec )
        {
            training::TrialGovernorConfig g = base;
            g.window_bio_sec = v;
            check_b2_invalid_governor( t, lesson, g );
        }
        // window_bio_sec > min(zero_hz_abort_sec, high_hz_abort_sec) must be rejected.
        {
            training::TrialGovernorConfig g_zero = base;
            g_zero.zero_hz_abort_sec = 0.2;
            g_zero.high_hz_abort_sec = 0.5;
            g_zero.window_bio_sec = 0.25;
            check_b2_invalid_governor( t, lesson, g_zero );

            training::TrialGovernorConfig g_high = base;
            g_high.zero_hz_abort_sec = 0.5;
            g_high.high_hz_abort_sec = 0.2;
            g_high.window_bio_sec = 0.25;
            check_b2_invalid_governor( t, lesson, g_high );
        }

        // Exact ceiling boundaries and window == min(zero, high) are accepted.
        {
            biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
            training::TrialSessionConfig cfg{};
            cfg.mode = training::TrialMode::Eval;
            cfg.governor.enabled = true;
            cfg.governor.max_hz = 1000.0;
            cfg.governor.zero_hz_abort_sec = 10.0;
            cfg.governor.high_hz_abort_sec = 5.0;
            cfg.governor.window_bio_sec = 1.0;
            training::TrialSessionSummary summary{};
            CHECK( t, training::run_lesson_trials( cpu, lesson, cfg, summary ).ok() );

            cfg.governor.zero_hz_abort_sec = 0.2;
            cfg.governor.high_hz_abort_sec = 0.5;
            cfg.governor.window_bio_sec = 0.2;
            CHECK( t, training::run_lesson_trials( cpu, lesson, cfg, summary ).ok() );

            cfg.governor.zero_hz_abort_sec = 0.5;
            cfg.governor.high_hz_abort_sec = 0.2;
            cfg.governor.window_bio_sec = 0.2;
            CHECK( t, training::run_lesson_trials( cpu, lesson, cfg, summary ).ok() );
        }
    }

    // Entry 063 N3: drift_check_interval_trials > 20 must fail with Invalid before step 0 without mutation.
    void test_n3_drift_check_interval_validation( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
        const training::Lesson lesson = make_synthetic_lesson( 10u, 0u, 200u, 220u, 655u, 1u, 2u, true );
        const uint64_t digest_before = cpu.compute_state_digest().fnv1a_64;
        const uint64_t passes_before = cpu.slow_stdp_pass_count();
        std::vector<double> w_before;
        training::snapshot_active_w_curr( cpu, w_before );
        const uint64_t w_hash_before = training::hash_weights_fnv1a( w_before );

        training::TrialSessionConfig bad_cfg{};
        bad_cfg.mode = training::TrialMode::Lesson;
        bad_cfg.drift_check_interval_trials = 21u;

        training::TrialSessionSummary summary{};
        summary.trials_executed = 77u;
        const Status st = training::run_lesson_trials( cpu, lesson, bad_cfg, summary );
        CHECK( t, !st.ok() );
        CHECK_EQ( t, st.code(), Errc::Invalid );
        CHECK_EQ( t, summary.trials_executed, 77u );
        CHECK_EQ( t, cpu.compute_state_digest().fnv1a_64, digest_before );
        CHECK_EQ( t, cpu.slow_stdp_pass_count(), passes_before );
        std::vector<double> w_after;
        training::snapshot_active_w_curr( cpu, w_after );
        CHECK_EQ( t, training::hash_weights_fnv1a( w_after ), w_hash_before );

        // Boundary drift_check_interval_trials == 20 is accepted.
        training::TrialSessionConfig ok_cfg{};
        ok_cfg.mode = training::TrialMode::Eval;
        ok_cfg.drift_check_interval_trials = 20u;
        training::TrialSessionSummary ok_summary{};
        CHECK( t, training::run_lesson_trials( cpu, lesson, ok_cfg, ok_summary ).ok() );
        CHECK( t, ok_summary.outcome == training::TrialSessionStatus::Ok );
        CHECK_EQ( t, ok_summary.exit_code, training::kTrialExitOk );
    }

    // Entry 063 N4: abort on any invariant flag except kInvDvDtStiff and kInvIonMinFloor.
    void test_n4_invariant_flags_abort_and_indicators( TestRun& t )
    {
        // Fatal non-kInvNonFinite flag (kInvVmBound) triggers NanOrInvariantAbort on step 1.
        biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
        cpu.debug_set_vm( 4u, -300.0 );
        const training::Lesson lesson = make_synthetic_lesson( 10u, 0u, 100u, 120u, 655u, 1u, 3u, false );
        training::TrialSessionConfig cfg{};
        cfg.mode = training::TrialMode::Eval;
        training::TrialSessionSummary sum{};
        CHECK( t, training::run_lesson_trials( cpu, lesson, cfg, sum ).ok() );
        const uint32_t flags = cpu.last_invariant_telemetry().flags;
        CHECK( t, ( flags & biocore::kInvVmBound ) != 0u );
        CHECK( t, ( flags & biocore::kInvNonFinite ) == 0u );
        CHECK( t, sum.outcome == training::TrialSessionStatus::NanOrInvariantAbort );
        CHECK_EQ( t, sum.exit_code, training::kTrialExitInvariantAbort );
        CHECK( t, sum.trials_executed == 1u && sum.trials.size() == 1u );
        CHECK( t, sum.trials[0u].steps_executed == 1u && sum.trials[0u].invariant_aborted );
        CHECK( t, !sum.trials[0u].ion_drift_aborted );

        // Indicator-only flags (kInvDvDtStiff, kInvIonMinFloor) are non-fatal; all other bits are fatal.
        CHECK( t, !training::detail::has_fatal_invariant_flag( 0u ) );
        CHECK( t, !training::detail::has_fatal_invariant_flag( biocore::kInvDvDtStiff ) );
        CHECK( t, !training::detail::has_fatal_invariant_flag( biocore::kInvIonMinFloor ) );
        CHECK( t, !training::detail::has_fatal_invariant_flag( biocore::kInvDvDtStiff | biocore::kInvIonMinFloor ) );
        CHECK( t, training::detail::has_fatal_invariant_flag( biocore::kInvVmBound ) );
        CHECK( t, training::detail::has_fatal_invariant_flag( biocore::kInvGateRange ) );
        CHECK( t, training::detail::has_fatal_invariant_flag( biocore::kInvWeightBound ) );
        CHECK( t, training::detail::has_fatal_invariant_flag( biocore::kInvIonNegNa ) );
        CHECK( t, training::detail::has_fatal_invariant_flag( biocore::kInvGrnNeg ) );
    }

    // Entry 063 N6: exit code 14 (control mode weight changed), exit code 13 check, and full-lesson high-Hz abort.
    void test_n6_exit_14_and_full_lesson_high_rate_abort( TestRun& t )
    {
        // (a) Exit code 14: Eval mode with unexpected weight mutation triggers ControlModeWeightChanged.
        {
            biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
            std::vector<double> start_w;
            training::snapshot_active_w_curr( cpu, start_w );
            const std::vector<double> start_wl = cpu.w_late_view();
            const uint64_t passes_before = cpu.slow_stdp_pass_count();

            const training::Lesson lesson = make_synthetic_lesson( 10u, 0u, 200u, 220u, 655u, 1u, 1u, true );
            training::TrialSessionConfig cfg{};
            cfg.mode = training::TrialMode::Eval;
            training::TrialSessionSummary sum{};
            CHECK( t, training::run_lesson_trials( cpu, lesson, cfg, sum ).ok() );
            CHECK_EQ( t, sum.exit_code, training::kTrialExitOk );

            cpu.debug_set_synapse( 0u, start_w[0u] + 0.01, 0u );
            sum.outcome = training::TrialSessionStatus::Ok;
            sum.exit_code = training::kTrialExitOk;
            training::detail::finalize_session_weight_checks( cpu, cfg, 20u, 0.05, passes_before, start_w, start_wl, sum );
            CHECK( t, sum.outcome == training::TrialSessionStatus::ControlModeWeightChanged );
            CHECK_EQ( t, sum.exit_code, training::kTrialExitControlModeWeightChanged );
        }

        // (b) Full-lesson high-rate governor abort via run_lesson_trials (exit code 16, GovernorHighHzAbort).
        {
            biocore::CpuNeonFp64Backend cpu = make_test_backend( t );
            const training::Lesson lesson = make_synthetic_lesson( 600u, 0u, 600u, 620u, 655u, 1u, 5u, true );
            training::TrialSessionConfig cfg{};
            cfg.mode = training::TrialMode::Eval;
            cfg.governor.enabled = true;
            cfg.governor.max_hz = 1.0;
            cfg.governor.window_bio_sec = 0.015;
            cfg.governor.high_hz_abort_sec = 0.030;
            cfg.governor.zero_hz_abort_sec = 1.0;

            training::TrialSessionSummary sum{};
            CHECK( t, training::run_lesson_trials( cpu, lesson, cfg, sum ).ok() );
            CHECK( t, sum.outcome == training::TrialSessionStatus::GovernorHighHzAbort );
            CHECK_EQ( t, sum.exit_code, training::kTrialExitGovernorAbort );
            CHECK( t, sum.governor_state.high_hz_aborted && !sum.governor_state.zero_hz_aborted );
            CHECK( t, !sum.trials.empty() && sum.trials.back().governor_aborted && !sum.trials.back().governor_zero_hz );
        }
    }

    struct ResetAfterTrialCtx
    {
        biocore::CpuNeonFp64Backend* backend = nullptr;
        uint32_t reset_on_trial_index = 1u;
        uint32_t reset_calls = 0u;
    };

    Status reset_backend_after_trial_hook( const training::TrialResult& tr, void* const ctx_void )
    {
        auto* const ctx = static_cast<ResetAfterTrialCtx*>( ctx_void );
        if ( ctx != nullptr && ctx->backend != nullptr && tr.trial_index == ctx->reset_on_trial_index )
        {
            ctx->backend->reset();
            ++ctx->reset_calls;
        }
        return {};
    }

    // Entry 075 N7: backend failure mid-lesson must preserve actual trials_executed (2), not 0.
    void test_entry075_n7_backend_fail_preserves_trials_executed( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend = make_test_backend( t );
        const training::Lesson lesson = make_synthetic_lesson( 20u, 0u, 20u, 40u, 3276u, 1u, 4u, false );

        training::TrialSessionConfig cfg {};
        cfg.mode = training::TrialMode::Eval;

        ResetAfterTrialCtx hook_ctx { &backend, 1u, 0u };
        const training::TrialAuditHook hook { &reset_backend_after_trial_hook, &hook_ctx };
        training::TrialSessionSummary summary {};
        const Status st = training::run_lesson_trials( backend, lesson, cfg, summary, nullptr, &hook );
        CHECK( t, !st.ok() );
        CHECK_EQ( t, hook_ctx.reset_calls, 1u );
        CHECK_EQ( t, summary.trials_executed, 2u );
        CHECK_EQ( t, summary.trials.size(), 2u );
        CHECK( t, summary.outcome == training::TrialSessionStatus::BackendError );
    }

    void test_weight_norm_telemetry_and_fail_closed( TestRun& t )
    {
        training::WeightNormStats st {};

        // Empty array succeeds with zeros.
        CHECK( t, training::compute_weight_norm( nullptr, 0u, st ) );
        CHECK_NEAR( t, st.l2_norm, 0.0, 1e-15 );
        CHECK_NEAR( t, st.max_abs, 0.0, 1e-15 );
        CHECK_EQ( t, st.count, 0u );
        CHECK( t, st.all_finite );

        // All-zero weights.
        const std::array<double, 4> zeros { 0.0, -0.0, 0.0, 0.0 };
        CHECK( t, training::compute_weight_norm( zeros.data(), zeros.size(), st ) );
        CHECK_NEAR( t, st.l2_norm, 0.0, 1e-15 );
        CHECK_NEAR( t, st.max_abs, 0.0, 1e-15 );
        CHECK_EQ( t, st.count, 4u );
        CHECK( t, st.all_finite );

        // Known 3-4-5 vector with negative sign.
        const std::array<double, 3> known { -3.0, 4.0, 0.0 };
        CHECK( t, training::compute_weight_norm( known.data(), known.size(), st ) );
        CHECK_NEAR( t, st.l2_norm, 5.0, 1e-12 );
        CHECK_NEAR( t, st.max_abs, 4.0, 1e-12 );
        CHECK_EQ( t, st.count, 3u );
        CHECK( t, st.all_finite );

        // Overflow-safe and underflow-safe scaling.
        const std::array<double, 2> huge { 3.0e200, -4.0e200 };
        CHECK( t, training::compute_weight_norm( huge.data(), huge.size(), st ) );
        CHECK_NEAR( t, st.l2_norm / 5.0e200, 1.0, 1e-12 );
        CHECK_NEAR( t, st.max_abs / 4.0e200, 1.0, 1e-12 );
        CHECK( t, st.all_finite );

        const std::array<double, 2> tiny { 3.0e-200, 4.0e-200 };
        CHECK( t, training::compute_weight_norm( tiny.data(), tiny.size(), st ) );
        CHECK_NEAR( t, st.l2_norm / 5.0e-200, 1.0, 1e-12 );
        CHECK_NEAR( t, st.max_abs / 4.0e-200, 1.0, 1e-12 );
        CHECK( t, st.all_finite );

        // Fail-closed on nullptr with count > 0, NaN, +Inf, and -Inf (clears stale output).
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        CHECK( t, !training::compute_weight_norm( nullptr, 2u, st ) );
        CHECK( t, !st.all_finite );
        CHECK_EQ( t, st.count, 0u );

        const std::array<double, 3> bad_cases { qnan, inf, -inf };
        for ( const double bad : bad_cases )
        {
            st = training::WeightNormStats { 9.0, 9.0, 9u, true };
            const std::array<double, 2> arr { 1.0, bad };
            CHECK( t, !training::compute_weight_norm( arr.data(), arr.size(), st ) );
            CHECK( t, !st.all_finite );
            CHECK_NEAR( t, st.l2_norm, 0.0, 1e-15 );
            CHECK_NEAR( t, st.max_abs, 0.0, 1e-15 );
            CHECK_EQ( t, st.count, 0u );
        }
    }
}  // namespace

void test_training_trial( TestRun& t )
{
    test_backend_spike_count_accessor( t );
    test_readout_decision_and_reward_rule( t );
    test_single_reward_d1_d2_exact_shift( t );
    test_reward_delay_eligibility_decay( t );
    test_control_modes_and_exit_codes_11_13( t );
    test_shuffled_permutation_vector_and_determinism( t );
    test_old_alternation_vs_outcome_gated_reward( t );
    test_drift_cap_20_trials_and_governor_gate_invariant( t );
    test_entry057_drift_trailing_blocks( t );
    test_entry057_windowed_high_hz_and_stim_only_silence( t );
    test_entry057_bias_b_not_stimulus( t );
    test_entry057_backend_slow_stdp_counter_and_exit_13( t );
    test_entry057_post_step_ion_drift_abort( t );
    test_b1_preflight_pattern_and_trial_validation( t );
    test_b2_governor_config_validation( t );
    test_n3_drift_check_interval_validation( t );
    test_n4_invariant_flags_abort_and_indicators( t );
    test_n6_exit_14_and_full_lesson_high_rate_abort( t );
    test_entry075_n7_backend_fail_preserves_trials_executed( t );
    test_weight_norm_telemetry_and_fail_closed( t );
}
