// SPDX-License-Identifier: MIT
// tests/test_learnability_probe.cpp
// Unit tests for PR-PROBE-01..05 (learnability_probe_lib.hpp + p4_context_probe.hpp):
// stats math, SHA-256, A/B slot guard, warmup/noise/runaway checks, g_axial round-trip, and P4 context.

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/gen0_seed.hpp"
#include "check.hpp"
#include "learnability_probe_lib.hpp"
#include "p4_context_probe.hpp"
#include "p6a_stdp_probe.hpp"
#include "p6d_random_probe.hpp"
#include "suites.hpp"

namespace
{

void test_slot_guard_and_stats_math( TestRun& t )
{
    CHECK( t, learnability_probe::is_forbidden_ab_slot_path( "slot_A.bion" ) );
    CHECK( t, learnability_probe::is_forbidden_ab_slot_path( "/var/lib/light_ai/bion_ab/slot_B.bion" ) );
    CHECK( t, !learnability_probe::is_forbidden_ab_slot_path( "/tmp/gen0_copy.bion" ) );

    const std::vector<double> xs = { 10.0, 12.0, 14.0, 16.0 };
    const learnability_probe::SampleStats st = learnability_probe::compute_sample_stats( xs );
    CHECK_EQ( t, st.n, 4u );
    CHECK( t, std::fabs( st.mean - 13.0 ) < 1e-9 );
    CHECK( t, st.stddev > 2.5 );
    CHECK( t, st.ci95_low < st.mean );
    CHECK( t, st.ci95_high > st.mean );

    double w_lo = 0.0;
    double w_hi = 0.0;
    learnability_probe::compute_wilson_95( 95u, 100u, w_lo, w_hi );
    CHECK( t, w_lo > 0.88 && w_lo < 0.95 );
    CHECK( t, w_hi > 0.95 && w_hi < 0.99 );

    // Fail-closed guards: trials == 0 and hits > trials.
    learnability_probe::compute_wilson_95( 0u, 0u, w_lo, w_hi );
    CHECK( t, w_lo == 0.0 && w_hi == 0.0 );
    learnability_probe::compute_wilson_95( 11u, 10u, w_lo, w_hi );
    CHECK( t, w_lo == 0.0 && w_hi == 0.0 );

    // FIPS 180-4 SHA-256 test vectors: "" and "abc".
    const std::string empty_sha = learnability_probe::sha256_hex( nullptr, 0u );
    CHECK_EQ( t, empty_sha,
              std::string( "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" ) );
    const std::array<uint8_t, 3> abc = { 'a', 'b', 'c' };
    const std::string abc_sha = learnability_probe::sha256_hex( abc.data(), abc.size() );
    CHECK_EQ( t, abc_sha,
              std::string( "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" ) );
    // 56-byte NIST vector exercises the rem >= 56 two-block padding path.
    const std::string msg56 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    const std::vector<uint8_t> bytes56( msg56.begin(), msg56.end() );
    const std::string sha56 = learnability_probe::sha256_hex( bytes56.data(), bytes56.size() );
    CHECK_EQ( t, sha56,
              std::string( "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1" ) );
}

void test_warmup_window_and_delay_ring_guards( TestRun& t )
{
    const learnability_probe::ProbeConfig def_cfg {};
    CHECK_EQ( t, def_cfg.warmup_ticks, learnability_probe::kDefaultWarmupTicks );
    CHECK_EQ( t, def_cfg.ticks_per_trial, learnability_probe::kDefaultTicksPerTrial );

    biocore::Gen0SeedConfig scfg {};
    scfg.seed = 0x2026122400000001uLL;
    std::vector<uint8_t> gen0_bytes;
    biocore::Gen0SeedResult sres {};
    CHECK( t, biocore::build_gen0_seed_bion( scfg, gen0_bytes, sres ).ok() );

    biocore::CpuNeonFp64Backend be;
    CHECK( t, be.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() ).ok() );
    const learnability_probe::GroupLayout layout = learnability_probe::build_canonical_group_layout(
        be.active_neurons(), be.active_synapses() );

    // Guard against 0 or out-of-range ticks_advanced.
    CHECK_EQ( t, learnability_probe::count_group_spikes_in_window( be, layout.readout_neurons, 0u ), 0uLL );
    CHECK_EQ( t,
              learnability_probe::count_group_spikes_in_window(
                  be, layout.readout_neurons, be.delay_ring_depth() + 1u ),
              0uLL );

    // Warmup with non-multiple fused_k (17 ticks) and zero-drive silence.
    learnability_probe::ProbeConfig wcfg {};
    wcfg.warmup_ticks = 17u;
    wcfg.ticks_per_trial = 20u;
    wcfg.fused_k = 10u;
    uint64_t silent_spikes = 99uLL;
    uint64_t silent_in_spikes = 99uLL;
    CHECK( t, learnability_probe::run_single_readout_trial(
                  gen0_bytes, layout, wcfg, 0.45, 0.0, 0.0, silent_spikes, silent_in_spikes ).ok() );
    CHECK_EQ( t, silent_spikes, 0uLL );
    CHECK_EQ( t, silent_in_spikes, 0uLL );

    // Window isolation: warmup spikes must never leak into the measurement count.
    wcfg.warmup_ticks = 100u;
    wcfg.ticks_per_trial = 10u;
    uint64_t meas_spikes = 0uLL;
    uint64_t meas_in_spikes = 0uLL;
    CHECK( t, learnability_probe::run_single_readout_trial(
                  gen0_bytes, layout, wcfg, 0.45, 0.0, 20.0, meas_spikes, meas_in_spikes ).ok() );
    const uint64_t max_possible = static_cast<uint64_t>( layout.readout_neurons.size() ) *
                                  static_cast<uint64_t>( wcfg.ticks_per_trial );
    CHECK( t, meas_spikes <= max_possible );

    // Verify cached post-warmup snapshot in measure_weight_point matches per-trial warmup bit-for-bit.
    wcfg.trials = 4u;
    wcfg.warmup_ticks = 30u;
    wcfg.ticks_per_trial = 40u;
    learnability_probe::SampleStats cached_st {};
    learnability_probe::SampleStats cached_in_st {};
    CHECK( t, learnability_probe::measure_weight_point(
                  gen0_bytes, layout, wcfg, 1.0, 6.0, cached_st, cached_in_st ).ok() );
    std::vector<double> ref_counts;
    std::vector<double> ref_in_counts;
    uint64_t rng = wcfg.rng_seed;
    for ( uint32_t tr = 0u; tr < wcfg.trials; ++tr )
    {
        const double jitter = learnability_probe::splitmix64_unit_signed( rng ) * wcfg.jitter_frac;
        const double cur_na = std::max( 0.0, wcfg.input_current_na * ( 1.0 + jitter ) );
        uint64_t sp = 0uLL;
        uint64_t in_sp = 0uLL;
        CHECK( t, learnability_probe::run_single_readout_trial(
                      gen0_bytes, layout, wcfg, 1.0, cur_na, 6.0, sp, in_sp ).ok() );
        ref_counts.push_back( static_cast<double>( sp ) );
        ref_in_counts.push_back( static_cast<double>( in_sp ) );
    }
    const learnability_probe::SampleStats ref_st = learnability_probe::compute_sample_stats( ref_counts );
    const learnability_probe::SampleStats ref_in_st = learnability_probe::compute_sample_stats( ref_in_counts );
    CHECK( t, std::fabs( cached_st.mean - ref_st.mean ) < 1e-12 );
    CHECK( t, std::fabs( cached_st.stddev - ref_st.stddev ) < 1e-12 );
    CHECK( t, std::fabs( cached_in_st.mean - ref_in_st.mean ) < 1e-12 );
}

void test_probe_runs_deterministically_and_formats_json( TestRun& t )
{
    biocore::Gen0SeedConfig scfg {};
    scfg.seed = 0x2026122400000001uLL;
    std::vector<uint8_t> gen0_bytes;
    biocore::Gen0SeedResult sres {};
    CHECK( t, biocore::build_gen0_seed_bion( scfg, gen0_bytes, sres ).ok() );

    learnability_probe::ProbeConfig pcfg {};
    pcfg.trials = 4u;
    pcfg.warmup_ticks = 20u;
    pcfg.ticks_per_trial = 40u;

    learnability_probe::ProbeReport rep1 {};
    learnability_probe::ProbeReport rep2 {};
    CHECK( t, learnability_probe::run_full_learnability_probe( gen0_bytes, pcfg, rep1 ).ok() );
    CHECK( t, learnability_probe::run_full_learnability_probe( gen0_bytes, pcfg, rep2 ).ok() );

    CHECK_EQ( t, rep1.active_neurons, 256u );
    CHECK_EQ( t, rep1.active_synapses, 1024u );
    CHECK( t, rep1.target_exc_synapses > 0u );
    CHECK_EQ( t, rep1.p1.points[0].stats.n, 4u );
    CHECK( t, std::fabs( rep1.p1.points[4].stats.mean - rep2.p1.points[4].stats.mean ) < 1e-12 );
    CHECK( t, std::fabs( rep1.p2.stats_045.mean - rep2.p2.stats_045.mean ) < 1e-12 );
    CHECK_EQ( t, rep1.p3.sweep.size(), learnability_probe::kP3BiasGridNa.size() );
    CHECK( t, rep1.p3.sweep.back().informational_only );
    CHECK( t, !rep1.p3.sweep.front().informational_only );
    CHECK_EQ( t, rep1.p4.updates_performed, learnability_probe::kP4UpdateCount );
    CHECK_EQ( t, rep1.p4.sit0.trials, 4u );
    CHECK_EQ( t, rep1.p4.sit1.trials, 4u );
    CHECK( t, rep1.p4.direct_arbiter_sanity_ok );

    // Non-fragile P4 verdict invariant (remains valid after BG channel selection is fixed).
    const bool expected_p4_pass = ( rep1.p4.sit0.rate >= learnability_probe::kP4PassThreshold ) &&
                                  ( rep1.p4.sit1.rate >= learnability_probe::kP4PassThreshold );
    CHECK_EQ( t, rep1.p4.pass, expected_p4_pass );
    CHECK_EQ( t, rep1.p4.pass, rep2.p4.pass );
    CHECK( t, rep1.p4.sit0.rate >= 0.0 && rep1.p4.sit0.rate <= 1.0 );
    CHECK( t, rep1.p4.sit1.rate >= 0.0 && rep1.p4.sit1.rate <= 1.0 );

    // Verify learnability.json required fields.
    learnability_probe::ProbeJsonMeta meta {};
    meta.commit = "abc1234";
    meta.gen0_sha256 = learnability_probe::sha256_hex( gen0_bytes.data(), gen0_bytes.size() );
    meta.seed = "0x2026122400000001";
    meta.duration_ms = 123.4;
    meta.duration_sec = 0.1234;
    std::ostringstream oss;
    learnability_probe::format_learnability_json( rep1, pcfg, meta, oss );
    const std::string json = oss.str();
    CHECK( t, json.find( "\"commit\": \"abc1234\"" ) != std::string::npos );
    CHECK( t, json.find( "\"gen0_sha256\": \"" + meta.gen0_sha256 + "\"" ) != std::string::npos );
    CHECK( t, json.find( "\"seed\": \"0x2026122400000001\"" ) != std::string::npos );
    CHECK( t, json.find( "\"duration_sec\":" ) != std::string::npos );
    CHECK( t, json.find( "\"warmup_ticks\": 20" ) != std::string::npos );
    CHECK( t, json.find( "\"ticks_per_trial\": 40" ) != std::string::npos );
    CHECK( t, json.find( "\"measured\":" ) != std::string::npos );
    CHECK( t, json.find( "\"threshold\":" ) != std::string::npos );
    CHECK( t, json.find( "\"passed\":" ) != std::string::npos );
    CHECK( t, json.find( "\"wilson_note\":" ) != std::string::npos );
    CHECK( t, json.find( "\"input_stats\":" ) != std::string::npos );
    CHECK( t, json.find( "\"input_stats_045\":" ) != std::string::npos );
    CHECK( t, json.find( "\"no_stim_input_spikes\":" ) != std::string::npos );
    CHECK( t, json.find( "\"tau_syn_ms\":" ) != std::string::npos );
    CHECK( t, json.find( "\"degenerate_ci\":" ) != std::string::npos );
    CHECK( t, json.find( "\"p1_points\":" ) != std::string::npos );
    CHECK( t, json.find( "\"runaway_check\":" ) != std::string::npos );
    CHECK( t, json.find( "\"charge_scale_factor\":" ) != std::string::npos );

    // Reject invalid config fail-closed without mutating output.
    learnability_probe::ProbeConfig bad_cfg {};
    bad_cfg.trials = 0u;
    learnability_probe::ProbeReport untouched {};
    untouched.active_neurons = 77u;
    CHECK( t, !learnability_probe::run_full_learnability_probe( gen0_bytes, bad_cfg, untouched ).ok() );
    CHECK_EQ( t, untouched.active_neurons, 77u );
}

void test_p4_quiet_watch_mode_action( TestRun& t )
{
    // B1 regression test: conflicting BG channels (go0 == go1 == 1.0, gpi0 == gpi1 == 0.0)
    // trigger kQuietWatch (6), which must be recorded as mode_action == kQuietWatch, never kNone (0).
    biocore::BgState conflict_st {};
    conflict_st.go[biocore::kBgChPbwmWm] = 1.0;
    conflict_st.go[biocore::kBgChAttentionShift] = 1.0;
    conflict_st.gpi[biocore::kBgChPbwmWm] = 0.0;
    conflict_st.gpi[biocore::kBgChAttentionShift] = 0.0;
    CHECK_EQ( t,
              static_cast<int>( biocore::select_action( conflict_st ) ),
              static_cast<int>( core::BgActionDirective::kQuietWatch ) );

    learnability_probe::P4SituationStats sit {};
    const Status st = learnability_probe::eval_p4_without_updates(
        conflict_st, 10u, core::BgActionDirective::kChannel0, sit );
    CHECK( t, st.ok() );
    CHECK_EQ( t, sit.hits, 0u );
    CHECK_EQ( t, sit.trials, 10u );
    CHECK_EQ( t,
              static_cast<int>( sit.mode_action ),
              static_cast<int>( core::BgActionDirective::kQuietWatch ) );
}

void test_synaptic_decay_invariance_and_rollback( TestRun& t )
{
    biocore::Gen0SeedConfig scfg {};
    scfg.seed = 0x2026122400000017uLL;
    std::vector<uint8_t> gen0_bytes;
    biocore::Gen0SeedResult sres {};
    CHECK( t, biocore::build_gen0_seed_bion( scfg, gen0_bytes, sres ).ok() );

    // 1. Fail-closed validation on negative / NaN / Inf tau_syn_ms; -0.0 normalizes to 0.0.
    biocore::CpuNeonFp64Backend be_def;
    biocore::CpuNeonFp64Backend be_zero;
    CHECK( t, be_def.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() ).ok() );
    CHECK( t, be_zero.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() ).ok() );
    CHECK( t, !be_zero.set_synaptic_decay_tau_ms( -1.0 ).ok() );
    CHECK( t, !be_zero.set_synaptic_decay_tau_ms( std::numeric_limits<double>::quiet_NaN() ).ok() );
    CHECK( t, !be_zero.set_synaptic_decay_tau_ms( std::numeric_limits<double>::infinity() ).ok() );
    CHECK( t, be_zero.synaptic_decay_tau_ms() == 0.0 );
    CHECK( t, be_zero.set_synaptic_decay_tau_ms( -0.0 ).ok() );
    CHECK( t, be_zero.synaptic_decay_tau_ms() == 0.0 );

    // 2. tau_syn_ms == 0.0 is bit-exact with untouched default backend.
    const learnability_probe::GroupLayout layout =
        learnability_probe::build_canonical_group_layout( be_def.active_neurons(), be_def.active_synapses() );
    std::vector<uint16_t> idx;
    std::vector<float> cur;
    learnability_probe::build_stim_buffers( layout, true, 15.0, 6.0, idx, cur );
    const biocore::SensorySpikeBatch batch { idx.data(), idx.size(), cur.data(), cur.size() };
    const learnability_probe::ProbeConfig pcfg {};
    const biocore::FastStepConfig fcfg = learnability_probe::make_readonly_step_config( pcfg );
    biocore::FastStepMetrics m_def {};
    biocore::FastStepMetrics m_zero {};
    for ( int k = 0; k < 20; ++k )
    {
        CHECK( t, be_def.step_fused( fcfg, batch, -1, -1, m_def ).ok() );
        CHECK( t, be_zero.step_fused( fcfg, batch, -1, -1, m_zero ).ok() );
    }
    CHECK_EQ( t, be_def.compute_state_digest().fnv1a_64, be_zero.compute_state_digest().fnv1a_64 );

    // 3. tau_syn_ms == 5.0 changes dynamics vs 0.0 and preserves bit-exact rollback snapshot parity.
    biocore::CpuNeonFp64Backend be_tau;
    CHECK( t, be_tau.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() ).ok() );
    CHECK( t, be_tau.set_synaptic_decay_tau_ms( 5.0 ).ok() );
    for ( int k = 0; k < 20; ++k )
    {
        CHECK( t, be_tau.step_fused( fcfg, batch, -1, -1, m_zero ).ok() );
    }
    CHECK( t, be_tau.compute_state_digest().fnv1a_64 != be_def.compute_state_digest().fnv1a_64 );
    biocore::CpuRollbackState rb {};
    CHECK( t, be_tau.init_rollback_state( rb ).ok() );
    be_tau.capture_rollback_state( rb );
    const uint64_t digest_at_cap = be_tau.compute_state_digest().fnv1a_64;
    for ( int k = 0; k < 10; ++k )
    {
        CHECK( t, be_tau.step_fused( fcfg, batch, -1, -1, m_zero ).ok() );
    }
    const uint64_t digest_after_10_a = be_tau.compute_state_digest().fnv1a_64;
    CHECK( t, be_tau.restore_rollback_state( rb ).ok() );
    CHECK_EQ( t, be_tau.compute_state_digest().fnv1a_64, digest_at_cap );
    for ( int k = 0; k < 10; ++k )
    {
        CHECK( t, be_tau.step_fused( fcfg, batch, -1, -1, m_zero ).ok() );
    }
    CHECK_EQ( t, be_tau.compute_state_digest().fnv1a_64, digest_after_10_a );

    // 4. ProbeConfig rejects negative tau_syn_ms fail-closed; runaway check computes ~100.5x charge scale at 5 ms.
    learnability_probe::ProbeConfig bad_tau {};
    bad_tau.tau_syn_ms = -0.5;
    learnability_probe::ProbeReport untouched {};
    untouched.active_neurons = 99u;
    CHECK( t, !learnability_probe::run_full_learnability_probe( gen0_bytes, bad_tau, untouched ).ok() );
    CHECK_EQ( t, untouched.active_neurons, 99u );

    learnability_probe::ProbeConfig run_cfg {};
    run_cfg.warmup_ticks = 20u;
    run_cfg.ticks_per_trial = 40u;
    run_cfg.tau_syn_ms = 5.0;
    learnability_probe::RunawayCheckReport rrep {};
    CHECK( t, learnability_probe::run_runaway_check( gen0_bytes, layout, run_cfg, 256u, rrep ).ok() );
    CHECK( t, std::fabs( rrep.charge_scale_factor - 100.5008 ) < 0.01 );
    CHECK_EQ( t, rrep.default_weight.invariant_flags, 0u );
    CHECK_EQ( t, rrep.high_weight.invariant_flags, 0u );
    CHECK_EQ( t, rrep.regimes.size(), 6u );
    CHECK( t, !rrep.any_runaway );
}

void test_axial_conductance_and_rollback_n2( TestRun& t )
{
    biocore::Gen0SeedConfig scfg {};
    scfg.seed = 0x2026122400000017uLL;
    std::vector<uint8_t> gen0_bytes;
    biocore::Gen0SeedResult sres {};
    CHECK( t, biocore::build_gen0_seed_bion( scfg, gen0_bytes, sres ).ok() );

    biocore::CpuNeonFp64Backend be_uninit;
    CHECK( t, be_uninit.set_axial_conductance( 1.0 ).code() == Errc::Invalid );

    biocore::CpuNeonFp64Backend be_def;
    biocore::CpuNeonFp64Backend be_gax;
    CHECK( t, be_def.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() ).ok() );
    CHECK( t, be_gax.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() ).ok() );
    CHECK( t, !be_gax.set_axial_conductance( 0.0 ).ok() );
    CHECK( t, !be_gax.set_axial_conductance( -0.5 ).ok() );
    CHECK( t, !be_gax.set_axial_conductance( std::numeric_limits<double>::quiet_NaN() ).ok() );
    CHECK( t, !be_gax.set_axial_conductance( std::numeric_limits<double>::infinity() ).ok() );
    CHECK( t, be_gax.axial_conductance() == 0.25 );
    CHECK( t, be_gax.set_axial_conductance( 0.25 ).ok() );
    CHECK_EQ( t, be_def.compute_state_digest().fnv1a_64, be_gax.compute_state_digest().fnv1a_64 );

    // Capture at (tau=5.0, g_axial=1.0), mutate both, restore, and verify exact rollback parity.
    CHECK( t, be_gax.set_synaptic_decay_tau_ms( 5.0 ).ok() );
    CHECK( t, be_gax.set_axial_conductance( 1.0 ).ok() );
    CHECK( t, be_gax.compute_state_digest().fnv1a_64 != be_def.compute_state_digest().fnv1a_64 );
    biocore::CpuRollbackState rb {};
    CHECK( t, be_gax.init_rollback_state( rb ).ok() );
    be_gax.capture_rollback_state( rb );
    const uint64_t digest_cap = be_gax.compute_state_digest().fnv1a_64;
    CHECK( t, be_gax.set_synaptic_decay_tau_ms( 2.0 ).ok() );
    CHECK( t, be_gax.set_axial_conductance( 0.5 ).ok() );
    CHECK( t, be_gax.compute_state_digest().fnv1a_64 != digest_cap );
    CHECK( t, be_gax.restore_rollback_state( rb ).ok() );
    CHECK( t, be_gax.synaptic_decay_tau_ms() == 5.0 );
    CHECK( t, be_gax.axial_conductance() == 1.0 );
    CHECK_EQ( t, be_gax.compute_state_digest().fnv1a_64, digest_cap );

    // Export at g_axial=1.0 -> import into fresh backend must restore scalar getter and digest.
    CHECK( t, be_gax.set_synaptic_decay_tau_ms( 0.0 ).ok() );
    const uint64_t digest_gax1 = be_gax.compute_state_digest().fnv1a_64;
    std::vector<uint8_t> exported_gax1;
    CHECK( t, be_gax.export_bion_v15( 1uLL, 0uLL, exported_gax1 ).ok() );
    biocore::CpuNeonFp64Backend be_reimp;
    CHECK( t, be_reimp.import_bion_v15( exported_gax1.data(), exported_gax1.size() ).ok() );
    CHECK( t, be_reimp.axial_conductance() == 1.0 );
    CHECK_EQ( t, be_reimp.compute_state_digest().fnv1a_64, digest_gax1 );
}

void test_modes_and_seed_determinism( TestRun& t )
{
    biocore::Gen0SeedConfig scfg {};
    scfg.seed = 0x2026122400000001uLL;
    std::vector<uint8_t> gen0_bytes;
    biocore::Gen0SeedResult sres {};
    CHECK( t, biocore::build_gen0_seed_bion( scfg, gen0_bytes, sres ).ok() );

    biocore::CpuNeonFp64Backend inspect_be;
    CHECK( t, inspect_be.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() ).ok() );
    const learnability_probe::GroupLayout layout =
        learnability_probe::build_canonical_group_layout( inspect_be.active_neurons(), inspect_be.active_synapses() );

    // 1. Variant V (g_axial=1.0 + async): same seed -> identical; different seed -> different.
    learnability_probe::ProbeConfig v_cfg {};
    v_cfg.trials = 6u;
    v_cfg.warmup_ticks = 1000u;
    v_cfg.ticks_per_trial = 400u;
    v_cfg.tau_syn_ms = 5.0;
    v_cfg.axial_conductance = 1.0;
    v_cfg.async_input_enabled = true;
    v_cfg.async_seed = 0x1111111111111111uLL;

    learnability_probe::SampleStats va1 {};
    learnability_probe::SampleStats va1_in {};
    learnability_probe::SampleStats va2 {};
    learnability_probe::SampleStats va2_in {};
    CHECK( t, learnability_probe::measure_weight_point( gen0_bytes, layout, v_cfg, 0.45, 6.0, va1, va1_in ).ok() );
    CHECK( t, learnability_probe::measure_weight_point( gen0_bytes, layout, v_cfg, 0.45, 6.0, va2, va2_in ).ok() );
    CHECK( t, va1.mean > 0.0 );
    CHECK( t, std::fabs( va1.mean - va2.mean ) < 1e-12 );
    CHECK( t, std::fabs( va1.stddev - va2.stddev ) < 1e-12 );

    v_cfg.async_seed = 0x2222222222222222uLL;
    learnability_probe::SampleStats vb {};
    learnability_probe::SampleStats vb_in {};
    CHECK( t, learnability_probe::measure_weight_point( gen0_bytes, layout, v_cfg, 0.45, 6.0, vb, vb_in ).ok() );
    CHECK( t, ( std::fabs( va1.mean - vb.mean ) > 1e-9 ) || ( std::fabs( va1.stddev - vb.stddev ) > 1e-9 ) );

    // 2. Variant G (OU noise + async): same seed -> identical; different seed -> different.
    learnability_probe::ProbeConfig g_cfg {};
    g_cfg.trials = 6u;
    g_cfg.warmup_ticks = 1000u;
    g_cfg.ticks_per_trial = 400u;
    g_cfg.tau_syn_ms = 5.0;
    g_cfg.async_input_enabled = true;
    g_cfg.noise_enabled = true;
    g_cfg.noise_sigma_na = 0.5;
    g_cfg.noise_tau_corr_ms = 5.0;
    g_cfg.noise_update_ticks = 10u;
    g_cfg.noise_pre_ticks = 40u;
    g_cfg.noise_seed = 0x3333333333333333uLL;

    learnability_probe::SampleStats ga1 {};
    learnability_probe::SampleStats ga1_in {};
    learnability_probe::SampleStats ga2 {};
    learnability_probe::SampleStats ga2_in {};
    CHECK( t, learnability_probe::measure_weight_point( gen0_bytes, layout, g_cfg, 1.0, 6.0, ga1, ga1_in ).ok() );
    CHECK( t, learnability_probe::measure_weight_point( gen0_bytes, layout, g_cfg, 1.0, 6.0, ga2, ga2_in ).ok() );
    CHECK( t, ga1.mean > 0.0 );
    CHECK( t, std::fabs( ga1.mean - ga2.mean ) < 1e-12 );

    g_cfg.noise_seed = 0x4444444444444444uLL;
    learnability_probe::SampleStats gb {};
    learnability_probe::SampleStats gb_in {};
    CHECK( t, learnability_probe::measure_weight_point( gen0_bytes, layout, g_cfg, 1.0, 6.0, gb, gb_in ).ok() );
    CHECK( t, ( std::fabs( ga1.mean - gb.mean ) > 1e-9 ) || ( std::fabs( ga1.stddev - gb.stddev ) > 1e-9 ) );

}

void test_extra_seeds_async_clamp_and_nan_json( TestRun& t )
{
    biocore::Gen0SeedConfig scfg {};
    scfg.seed = 0x2026122400000001uLL;
    std::vector<uint8_t> gen0_bytes;
    biocore::Gen0SeedResult sres {};
    CHECK( t, biocore::build_gen0_seed_bion( scfg, gen0_bytes, sres ).ok() );

    biocore::CpuNeonFp64Backend inspect_be;
    CHECK( t, inspect_be.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() ).ok() );
    const learnability_probe::GroupLayout layout =
        learnability_probe::build_canonical_group_layout( inspect_be.active_neurons(), inspect_be.active_synapses() );

    // 3. Extra seeds + N3 JSON finite guard.
    learnability_probe::ProbeConfig ex_cfg {};
    ex_cfg.trials = 3u;
    ex_cfg.warmup_ticks = 20u;
    ex_cfg.ticks_per_trial = 40u;
    ex_cfg.tau_syn_ms = 5.0;
    ex_cfg.axial_conductance = 1.0;
    ex_cfg.async_input_enabled = true;
    ex_cfg.extra_seeds = { 0x1111uLL, 0x2222uLL, 0x3333uLL };
    std::vector<learnability_probe::ExtraSeedRun> ex_runs;
    CHECK( t, learnability_probe::run_extra_seed_repeats( gen0_bytes, layout, ex_cfg, ex_runs ).ok() );
    CHECK_EQ( t, ex_runs.size(), 3u );
    CHECK_EQ( t, ex_runs[0].seed, 0x1111uLL );
    CHECK_EQ( t, ex_runs[1].seed, 0x2222uLL );
    CHECK_EQ( t, ex_runs[2].seed, 0x3333uLL );
    CHECK( t, ex_runs[0].rng_seed != ex_runs[1].rng_seed );
    CHECK( t, ex_runs[0].rng_seed != ex_runs[2].rng_seed );
    CHECK( t, ex_runs[1].rng_seed != ex_runs[2].rng_seed );
    CHECK( t, ex_runs[0].rng_seed != ex_cfg.rng_seed );
    CHECK( t, ex_runs[1].rng_seed != ex_cfg.rng_seed );
    CHECK( t, ex_runs[2].rng_seed != ex_cfg.rng_seed );
    CHECK( t, ex_runs[0].async_seed != ex_runs[1].async_seed );

    // 4. Async onset delay clamping: huge finite delay must clamp to ticks_per_trial (no uint32 wraparound).
    learnability_probe::ProbeConfig huge_cfg {};
    huge_cfg.ticks_per_trial = 400u;
    huge_cfg.async_max_delay_ms = 1e18;
    uint64_t huge_rng = 0x5555555555555555uLL;
    const learnability_probe::TrialAsyncProfile huge_prof =
        learnability_probe::build_trial_async_profile( layout, huge_cfg, 8.0, huge_rng );
    CHECK( t, !huge_prof.onset_tick.empty() );
    for ( const uint32_t onset : huge_prof.onset_tick )
    {
        CHECK_EQ( t, onset, huge_cfg.ticks_per_trial );
    }

    learnability_probe::SampleStats nan_st {};
    nan_st.n = 1u;
    nan_st.mean = std::numeric_limits<double>::quiet_NaN();
    nan_st.stddev = std::numeric_limits<double>::infinity();
    std::ostringstream oss;
    learnability_probe::write_stats_json( oss, nan_st );
    CHECK( t, oss.str().find( R"("mean":null)" ) != std::string::npos );
    CHECK( t, oss.str().find( R"("stddev":null)" ) != std::string::npos );
}

void test_p4_context_probe_and_controls( TestRun& t )
{
    // 1. BgState ABI must remain 208 bytes.
    CHECK_EQ( t, sizeof( biocore::BgState ), 208u );

    // 2. Determinism: same seed gives bit-identical hits and weight digests; different seed differs.
    const uint64_t seed0 = p4_context_probe::kPredefinedSeeds[0];
    const uint64_t seed1 = p4_context_probe::kPredefinedSeeds[1];
    p4_context_probe::P4ContextSeedResult r1 {};
    p4_context_probe::P4ContextSeedResult r2 {};
    p4_context_probe::P4ContextSeedResult r3 {};
    CHECK( t, p4_context_probe::run_p4_context_seed(
                  seed0, p4_context_probe::kTrainUpdates, p4_context_probe::kEvalTrialsPerSit, r1 ).ok() );
    CHECK( t, p4_context_probe::run_p4_context_seed(
                  seed0, p4_context_probe::kTrainUpdates, p4_context_probe::kEvalTrialsPerSit, r2 ).ok() );
    CHECK( t, p4_context_probe::run_p4_context_seed(
                  seed1, p4_context_probe::kTrainUpdates, p4_context_probe::kEvalTrialsPerSit, r3 ).ok() );
    CHECK_EQ( t, r1.context.sit0.hits, r2.context.sit0.hits );
    CHECK_EQ( t, r1.context.sit1.hits, r2.context.sit1.hits );
    CHECK_EQ( t, r1.no_context.sit0.hits, r2.no_context.sit0.hits );
    CHECK_EQ( t, r1.no_context.sit1.hits, r2.no_context.sit1.hits );
    CHECK_EQ( t, r1.random_reward.sit0.hits, r2.random_reward.sit0.hits );
    CHECK_EQ( t, r1.random_reward.sit1.hits, r2.random_reward.sit1.hits );
    CHECK_EQ( t, r1.rule_reversal.sit0.hits, r2.rule_reversal.sit0.hits );
    CHECK_EQ( t, r1.rule_reversal.sit1.hits, r2.rule_reversal.sit1.hits );
    CHECK_EQ( t, r1.context.weights_digest, r2.context.weights_digest );
    CHECK_EQ( t, r1.no_context.weights_digest, r2.no_context.weights_digest );
    CHECK_EQ( t, r1.random_reward.weights_digest, r2.random_reward.weights_digest );
    CHECK_EQ( t, r1.rule_reversal.weights_digest, r2.rule_reversal.weights_digest );
    CHECK( t, r1.context.weights_digest != r3.context.weights_digest );

    // 3. Full 20-seed predefined suite: 20/20 PASS, controls < 2, P4_LEGACY == 0/100 & 0/100.
    const std::vector<uint64_t> seeds = p4_context_probe::default_predefined_seeds();
    CHECK_EQ( t, seeds.size(), 20u );
    p4_context_probe::P4ContextReport rep {};
    CHECK( t, p4_context_probe::run_p4_context_suite(
                  seeds, p4_context_probe::kTrainUpdates, p4_context_probe::kEvalTrialsPerSit, rep ).ok() );
    CHECK_EQ( t, rep.seeds.size(), 20u );
    CHECK_EQ( t, rep.context_pass_count, 20u );
    CHECK( t, rep.no_context_pass_count < p4_context_probe::kInvalidControlMinSeeds );
    CHECK( t, rep.random_reward_pass_count < p4_context_probe::kInvalidControlMinSeeds );
    CHECK( t, rep.exact_predefined_seeds );
    CHECK( t, !rep.control_invalid );
    CHECK( t, rep.overall_pass );
    CHECK_EQ( t, std::string( p4_context_probe::verdict_label( rep ) ), std::string( "PASS" ) );

    // P4_LEGACY must still report 0/100 and 0/100 with STN brake fired (kQuietWatch).
    CHECK_EQ( t, rep.p4_legacy.sit0.hits, 0u );
    CHECK_EQ( t, rep.p4_legacy.sit0.trials, 100u );
    CHECK_EQ( t, rep.p4_legacy.sit1.hits, 0u );
    CHECK_EQ( t, rep.p4_legacy.sit1.trials, 100u );
    CHECK( t, rep.p4_legacy.final_stn_brake_fired );
    CHECK_EQ( t, static_cast<int>( rep.p4_legacy.sit0.mode_action ),
              static_cast<int>( core::BgActionDirective::kQuietWatch ) );

    // 4. Invalid-control verdict & fail-closed error path (zero output mutation).
    p4_context_probe::P4ContextReport inv_rep = rep;
    inv_rep.control_invalid = true;
    inv_rep.overall_pass = false;
    CHECK_EQ( t, std::string( p4_context_probe::verdict_label( inv_rep ) ), std::string( "INVALID_CONTROL" ) );

    p4_context_probe::P4ContextReport untouched {};
    untouched.context_pass_count = 7u;
    CHECK( t, !p4_context_probe::run_p4_context_suite( {}, 500u, 100u, untouched ).ok() );
    CHECK( t, !p4_context_probe::run_p4_context_suite( seeds, 0u, 100u, untouched ).ok() );
    CHECK( t, !p4_context_probe::run_p4_context_suite( seeds, 500u, 0u, untouched ).ok() );
    CHECK_EQ( t, untouched.context_pass_count, 7u );

    // 5. Text & JSON formatting (required labels + bridge 256 KiB budget).
    p4_context_probe::P4ContextJsonMeta meta {};
    meta.commit = "testsha";
    meta.duration_ms = 12.5;
    meta.duration_sec = 0.0125;
    std::ostringstream txt_oss;
    p4_context_probe::format_p4_context_text( txt_oss, rep, meta );
    const std::string txt_out = txt_oss.str();
    CHECK( t, txt_out.find( "P4_LEGACY:" ) != std::string::npos );
    CHECK( t, txt_out.find( "unpassable by construction" ) != std::string::npos );
    CHECK( t, txt_out.find( "P4_CONTEXT_VERDICT: PASS" ) != std::string::npos );

    std::ostringstream json_oss;
    p4_context_probe::format_p4_context_json( rep, meta, json_oss );
    const std::string json_out = json_oss.str();
    CHECK( t, json_out.find( R"("probe": "PR-PROBE-04")" ) != std::string::npos );
    CHECK( t, json_out.find( R"("commit": "testsha")" ) != std::string::npos );
    CHECK( t, json_out.find( R"("seed":"0x)" ) != std::string::npos );
    CHECK( t, json_out.find( R"("")" ) == std::string::npos );
    CHECK( t, json_out.find( R"("bg_state_bytes": 208)" ) != std::string::npos );
    CHECK( t, json_out.find( R"("p4_legacy":)" ) != std::string::npos );
    CHECK( t, json_out.find( "unpassable by construction" ) != std::string::npos );
    CHECK( t, json_out.size() < 65536u );
}

void test_runaway_detection_and_p3_noise_silence( TestRun& t )
{
    biocore::Gen0SeedConfig scfg {};
    scfg.seed = 0x2026122400000001uLL;
    std::vector<uint8_t> gen0_bytes;
    biocore::Gen0SeedResult sres {};
    CHECK( t, biocore::build_gen0_seed_bion( scfg, gen0_bytes, sres ).ok() );

    biocore::CpuNeonFp64Backend inspect_be;
    CHECK( t, inspect_be.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() ).ok() );
    const learnability_probe::GroupLayout layout =
        learnability_probe::build_canonical_group_layout( inspect_be.active_neurons(), inspect_be.active_synapses() );

    // 1. Non-tautological RUNAWAY detection: long synaptic decay (100 ms) + strong stimulus sustains tail spikes.
    learnability_probe::ProbeConfig run_cfg {};
    run_cfg.warmup_ticks = 20u;
    run_cfg.ticks_per_trial = 80u;
    run_cfg.tau_syn_ms = 100.0;
    run_cfg.axial_conductance = 1.0;
    run_cfg.input_current_na = 50.0;
    learnability_probe::RunawayCheckReport rrep {};
    CHECK( t, learnability_probe::run_runaway_check(
                  gen0_bytes, layout, run_cfg, inspect_be.active_neurons(), rrep ).ok() );
    CHECK( t, rrep.any_runaway );
    bool found_tail_runaway = false;
    for ( const learnability_probe::RunawayRegimeReport& reg : rrep.regimes )
    {
        if ( reg.runaway && reg.tail_spikes > 0uLL && std::isfinite( reg.max_abs_vm_mv ) )
        {
            found_tail_runaway = true;
        }
    }
    CHECK( t, found_tail_runaway );

    // 2. P3 silence check with OU noise enabled: counts both pre-window and measurement spikes deterministically.
    learnability_probe::ProbeConfig ncfg {};
    ncfg.trials = 4u;
    ncfg.warmup_ticks = 20u;
    ncfg.ticks_per_trial = 200u;
    ncfg.noise_enabled = true;
    ncfg.noise_sigma_na = 8.0;
    ncfg.noise_tau_corr_ms = 5.0;
    ncfg.noise_update_ticks = 10u;
    ncfg.noise_pre_ticks = 200u;
    ncfg.noise_seed = 0x5555666677778888uLL;

    uint64_t sp1 = 0uLL;
    uint64_t in1 = 0uLL;
    uint64_t pre1 = 0uLL;
    uint64_t sp2 = 0uLL;
    uint64_t in2 = 0uLL;
    uint64_t pre2 = 0uLL;
    CHECK( t, learnability_probe::measure_p3_silence_check(
                  gen0_bytes, layout, ncfg, 7.5, sp1, in1, pre1 ).ok() );
    CHECK( t, learnability_probe::measure_p3_silence_check(
                  gen0_bytes, layout, ncfg, 7.5, sp2, in2, pre2 ).ok() );
    CHECK_EQ( t, sp1, sp2 );
    CHECK_EQ( t, in1, in2 );
    CHECK_EQ( t, pre1, pre2 );
    CHECK( t, pre1 > 0uLL );
    CHECK( t, sp1 > 0uLL );

    ncfg.noise_seed = 0x1111222233334444uLL;
    uint64_t sp3 = 0uLL;
    uint64_t in3 = 0uLL;
    uint64_t pre3 = 0uLL;
    CHECK( t, learnability_probe::measure_p3_silence_check(
                  gen0_bytes, layout, ncfg, 7.5, sp3, in3, pre3 ).ok() );
    CHECK( t, ( sp3 != sp1 ) || ( pre3 != pre1 ) );

    // 3. JSON hex-string seeds & RUNAWAY mode note.
    learnability_probe::ProbeReport jrep {};
    jrep.runaway = rrep;
    learnability_probe::ExtraSeedRun ex {};
    ex.seed = 0x1111111111111111uLL;
    ex.rng_seed = 0x2222222222222222uLL;
    ex.async_seed = 0x3333333333333333uLL;
    ex.noise_seed = 0x1111111111111111uLL;
    jrep.extra_seed_runs.push_back( ex );
    const learnability_probe::ProbeJsonMeta jmeta {};
    std::ostringstream joss;
    learnability_probe::format_learnability_json( jrep, ncfg, jmeta, joss );
    const std::string jstr = joss.str();
    CHECK( t, jstr.find( R"("seed":"0x1111111111111111")" ) != std::string::npos );
    CHECK( t, jstr.find( R"("rng_seed":"0x2222222222222222")" ) != std::string::npos );
    CHECK( t, jstr.find( R"("async_seed": "0x)" ) != std::string::npos );
    CHECK( t, jstr.find( R"("noise_seed": "0x)" ) != std::string::npos );
    CHECK( t, jstr.find( R"("mode_note": "synchronous input only; OU noise OFF")" ) != std::string::npos );
}

void test_p4_context_primitives( TestRun& t )
{
    // 1. Partition: 8+8 disjoint vs same_distribution.
    uint64_t rng = 0x123456789ABCDEF0uLL;
    const p4_context_probe::ContextPartition disjoint = p4_context_probe::build_context_partition( rng, false );
    uint32_t c0 = 0u;
    uint32_t c1 = 0u;
    for ( std::size_t j = 0u; j < p4_context_probe::kContextDim; ++j )
    {
        c0 += disjoint.mask_s0[j];
        c1 += disjoint.mask_s1[j];
        CHECK_EQ( t, static_cast<uint32_t>( disjoint.mask_s0[j] + disjoint.mask_s1[j] ), 1u );
    }
    CHECK_EQ( t, c0, 8u );
    CHECK_EQ( t, c1, 8u );

    const p4_context_probe::ContextPartition same = p4_context_probe::build_context_partition( rng, true );
    uint32_t cs = 0u;
    for ( std::size_t j = 0u; j < p4_context_probe::kContextDim; ++j )
    {
        cs += same.mask_s0[j];
        CHECK_EQ( t, same.mask_s0[j], same.mask_s1[j] );
    }
    CHECK_EQ( t, cs, 8u );

    // 2. Context sampling: non-negative, finite, L2 norm == 1.0.
    const std::array<double, p4_context_probe::kContextDim> x =
        p4_context_probe::sample_context_vector( disjoint.mask_s0, rng );
    double sq_sum = 0.0;
    for ( const double val : x )
    {
        CHECK( t, std::isfinite( val ) && val >= 0.0 );
        sq_sum += val * val;
    }
    CHECK( t, std::fabs( std::sqrt( sq_sum ) - 1.0 ) < 1e-12 );

    // 3. Weight update: exact RPE, V update, chosen-only W_go/W_nogo clamped to [0, 1], out-of-range no-op.
    p4_context_probe::ContextWeights w {};
    w.v[0] = 0.5;
    w.w_go[1][0] = 0.98;
    w.w_nogo[1][0] = 0.02;
    w.w_go[0][0] = 0.33;
    w.w_nogo[2][1] = 0.77;
    std::array<double, p4_context_probe::kContextDim> ux {};
    ux[0] = 0.6;
    ux[1] = 0.8;
    const double expected_rpe = biocore::compute_rpe( 0.5 * 0.6, 1.0 );
    const double d0 = p4_context_probe::kLearnRate * expected_rpe * ux[0];
    const double d1 = p4_context_probe::kLearnRate * expected_rpe * ux[1];

    p4_context_probe::update_context_weights( w, ux, 1u, 1.0 );
    CHECK( t, std::fabs( w.v[0] - ( 0.5 + d0 ) ) < 1e-12 );
    CHECK( t, std::fabs( w.v[1] - d1 ) < 1e-12 );
    CHECK( t, std::fabs( w.w_go[1][0] - 1.0 ) < 1e-12 );
    CHECK( t, std::fabs( w.w_nogo[1][0] - 0.0 ) < 1e-12 );
    CHECK( t, std::fabs( w.w_go[1][1] - d1 ) < 1e-12 );
    CHECK( t, std::fabs( w.w_nogo[1][1] - 0.0 ) < 1e-12 );
    CHECK( t, w.w_go[0][0] == 0.33 );
    CHECK( t, w.w_nogo[2][1] == 0.77 );

    const uint64_t digest_before = p4_context_probe::hash_context_weights( w );
    p4_context_probe::update_context_weights( w, ux, 5u, 1.0 );
    CHECK_EQ( t, p4_context_probe::hash_context_weights( w ), digest_before );
}

void test_p4_context_verdict_boundaries( TestRun& t )
{
    p4_context_probe::P4ContextReport rep {};
    rep.seeds.resize( p4_context_probe::kPredefinedSeedCount );
    rep.context_pass_count = p4_context_probe::kPredefinedSeedCount;

    // 1 control pass each (< 2) on exact 20 predefined seeds -> PASS.
    rep.no_context_pass_count = 1u;
    rep.random_reward_pass_count = 1u;
    p4_context_probe::finalize_p4_context_verdict( rep, true );
    CHECK( t, !rep.control_invalid );
    CHECK( t, rep.overall_pass );
    CHECK_EQ( t, std::string( p4_context_probe::verdict_label( rep ) ), std::string( "PASS" ) );

    // 2 no_context control passes -> INVALID_CONTROL.
    rep.no_context_pass_count = 2u;
    rep.random_reward_pass_count = 0u;
    p4_context_probe::finalize_p4_context_verdict( rep, true );
    CHECK( t, rep.control_invalid );
    CHECK( t, !rep.overall_pass );
    CHECK_EQ( t, std::string( p4_context_probe::verdict_label( rep ) ), std::string( "INVALID_CONTROL" ) );

    // 2 random_reward control passes -> INVALID_CONTROL.
    rep.no_context_pass_count = 0u;
    rep.random_reward_pass_count = 2u;
    p4_context_probe::finalize_p4_context_verdict( rep, true );
    CHECK( t, rep.control_invalid );
    CHECK( t, !rep.overall_pass );
    CHECK_EQ( t, std::string( p4_context_probe::verdict_label( rep ) ), std::string( "INVALID_CONTROL" ) );

    // Non-predefined seeds cannot produce overall_pass even with 20/20 context and 0/20 controls.
    rep.no_context_pass_count = 0u;
    rep.random_reward_pass_count = 0u;
    p4_context_probe::finalize_p4_context_verdict( rep, false );
    CHECK( t, !rep.control_invalid );
    CHECK( t, !rep.overall_pass );
    CHECK_EQ( t, std::string( p4_context_probe::verdict_label( rep ) ), std::string( "FAIL" ) );

    // Non-canonical updates_performed or eval_trials_per_sit cannot produce overall_pass.
    rep.updates_performed = p4_context_probe::kTrainUpdates - 1u;
    p4_context_probe::finalize_p4_context_verdict( rep, true );
    CHECK( t, !rep.overall_pass );
    rep.updates_performed = p4_context_probe::kTrainUpdates;
    rep.eval_trials_per_sit = p4_context_probe::kEvalTrialsPerSit - 1u;
    p4_context_probe::finalize_p4_context_verdict( rep, true );
    CHECK( t, !rep.overall_pass );
    rep.eval_trials_per_sit = p4_context_probe::kEvalTrialsPerSit;

    // Custom subset run via run_p4_context_suite cannot PASS.
    const std::vector<uint64_t> custom_seeds = {
        p4_context_probe::kPredefinedSeeds[0],
        p4_context_probe::kPredefinedSeeds[1]
    };
    p4_context_probe::P4ContextReport sub_rep {};
    CHECK( t, p4_context_probe::run_p4_context_suite(
                  custom_seeds, p4_context_probe::kTrainUpdates, p4_context_probe::kEvalTrialsPerSit, sub_rep ).ok() );
    CHECK( t, !sub_rep.exact_predefined_seeds );
    CHECK( t, !sub_rep.overall_pass );
}

bool build_test_gen0( const uint64_t seed, std::vector<uint8_t>& out_bytes )
{
    biocore::Gen0SeedConfig scfg {};
    scfg.seed = seed;
    biocore::Gen0SeedResult sres {};
    return biocore::build_gen0_seed_bion( scfg, out_bytes, sres ).ok();
}

void test_p6a_layout_and_weight_direction( TestRun& t )
{
    std::vector<uint8_t> gen0_bytes;
    CHECK( t, build_test_gen0( 0x2026122400000001uLL, gen0_bytes ) );

    p6a_stdp_probe::P6aLayout layout {};
    CHECK( t, p6a_stdp_probe::build_p6a_layout( 256u, 1024u, layout ).ok() );
    CHECK_EQ( t, layout.exc_readout_neurons.size(), std::size_t { 21u } );
    CHECK_EQ( t, layout.synapses_a.size(), std::size_t { 42u } );
    CHECK_EQ( t, layout.synapses_b.size(), std::size_t { 42u } );
    CHECK_EQ( t, layout.other_synapses.size(), std::size_t { 940u } );
    CHECK_EQ( t, layout.inputs_a.size(), std::size_t { 52u } );
    CHECK_EQ( t, layout.inputs_b.size(), std::size_t { 52u } );

    p6a_stdp_probe::P6aConfig cfg = p6a_stdp_probe::make_default_p6a_config();
    cfg.train_pairs = 10u;
    cfg.control_pairs = 2u;
    cfg.eval_trials_per_sit = 4u;
    cfg.base.warmup_ticks = 200u;

    const p6a_stdp_probe::P6aSeeds seeds =
        p6a_stdp_probe::derive_p6a_seeds( 0x2026122400000001uLL, cfg.base.rng_seed );
    const PerfClock::time_point t_start = PerfClock::now();
    bool timed_out = false;
    bool aborted = false;
    p6a_stdp_probe::LearningRunReport fwd {};
    CHECK( t, p6a_stdp_probe::run_learning_branch(
                  gen0_bytes, layout, cfg, seeds, "forward", 0.25, -0.25,
                  seeds.fwd_rng, seeds.fwd_async, t_start, timed_out, aborted, nullptr, fwd ).ok() );
    CHECK( t, !timed_out );
    CHECK( t, fwd.completed );
    CHECK( t, fwd.eval_end.w_a.mean > fwd.eval_0.w_a.mean );
    CHECK( t, fwd.eval_end.w_b.mean < fwd.eval_0.w_b.mean );
    CHECK( t, fwd.eval_end.weight_gap_a_minus_b > 0.0 );
    CHECK( t, fwd.mean_e_ij_per_trial > 0.0 );
    CHECK_EQ( t, fwd.nonzero_flags, 0u );

    p6a_stdp_probe::LearningRunReport rev {};
    CHECK( t, p6a_stdp_probe::run_learning_branch(
                  gen0_bytes, layout, cfg, seeds, "reverse", -0.25, 0.25,
                  seeds.rev_rng, seeds.rev_async, t_start, timed_out, aborted, nullptr, rev ).ok() );
    CHECK( t, !timed_out );
    CHECK( t, rev.completed );
    CHECK( t, rev.eval_end.w_b.mean > rev.eval_0.w_b.mean );
    CHECK( t, rev.eval_end.w_a.mean < rev.eval_0.w_a.mean );
    CHECK( t, rev.eval_end.weight_gap_a_minus_b < 0.0 );
    CHECK_EQ( t, rev.nonzero_flags, 0u );
}

void test_p6a_controls_bit_exact_unchanged( TestRun& t )
{
    std::vector<uint8_t> gen0_bytes;
    CHECK( t, build_test_gen0( 0x2026122400000001uLL, gen0_bytes ) );

    p6a_stdp_probe::P6aLayout layout {};
    CHECK( t, p6a_stdp_probe::build_p6a_layout( 256u, 1024u, layout ).ok() );

    p6a_stdp_probe::P6aConfig cfg = p6a_stdp_probe::make_default_p6a_config();
    cfg.control_pairs = 5u;
    cfg.base.warmup_ticks = 200u;

    const p6a_stdp_probe::P6aSeeds seeds =
        p6a_stdp_probe::derive_p6a_seeds( 0x2026122400000001uLL, cfg.base.rng_seed );
    const PerfClock::time_point t_start = PerfClock::now();
    bool timed_out = false;
    bool aborted = false;

    p6a_stdp_probe::ControlRunReport c_da {};
    CHECK( t, p6a_stdp_probe::run_control_branch(
                  gen0_bytes, layout, cfg, "control_da_zero", true, 0.0, 0.0,
                  seeds.ctrl_da_rng, seeds.ctrl_da_async, t_start, timed_out, aborted, c_da ).ok() );
    CHECK( t, !timed_out );
    CHECK( t, c_da.completed );
    CHECK( t, c_da.bit_exact_unchanged );
    CHECK_EQ( t, c_da.changed_synapses, 0u );
    CHECK_EQ( t, c_da.max_abs_delta_all, 0.0 );

    p6a_stdp_probe::ControlRunReport c_gate {};
    CHECK( t, p6a_stdp_probe::run_control_branch(
                  gen0_bytes, layout, cfg, "control_gate_zero", false, 0.25, -0.25,
                  seeds.ctrl_gate_rng, seeds.ctrl_gate_async, t_start, timed_out, aborted, c_gate ).ok() );
    CHECK( t, !timed_out );
    CHECK( t, c_gate.completed );
    CHECK( t, c_gate.bit_exact_unchanged );
    CHECK_EQ( t, c_gate.changed_synapses, 0u );
    CHECK_EQ( t, c_gate.max_abs_delta_all, 0.0 );
}

void test_p6a_w_curr_carryover_and_e_ij_reset( TestRun& t )
{
    std::vector<uint8_t> gen0_bytes;
    CHECK( t, build_test_gen0( 0x2026122400000001uLL, gen0_bytes ) );

    p6a_stdp_probe::P6aLayout layout {};
    CHECK( t, p6a_stdp_probe::build_p6a_layout( 256u, 1024u, layout ).ok() );

    p6a_stdp_probe::P6aConfig cfg = p6a_stdp_probe::make_default_p6a_config();
    cfg.base.warmup_ticks = 200u;

    biocore::CpuNeonFp64Backend backend;
    biocore::CpuRollbackState work_snap {};
    std::vector<double> w0;
    CHECK( t, p6a_stdp_probe::prepare_p6a_warmed_snapshot( gen0_bytes, layout, cfg, backend, work_snap, w0 ).ok() );

    uint64_t rng = 0x123456789ABCDEF0uLL;
    uint64_t async_rng = 0x0FEDCBA987654321uLL;
    p6a_stdp_probe::SingleTrialResult tr1 {};
    CHECK( t, p6a_stdp_probe::run_single_p6a_trial(
                  backend, work_snap, w0, layout, cfg.base, p6a_stdp_probe::Situation::kA,
                  true, true, 0.25, rng, async_rng, tr1 ).ok() );
    std::vector<double> w1;
    p6a_stdp_probe::read_all_w_curr( backend, w1 );
    const double m0 = p6a_stdp_probe::summarize_synapse_weights( w0, layout.synapses_a ).mean;
    const double m1 = p6a_stdp_probe::summarize_synapse_weights( w1, layout.synapses_a ).mean;
    CHECK( t, m1 > m0 );

    // Poison work_snap.e_ij and confirm restore_trial_state resets e_ij to 0 while preserving w1.
    work_snap.e_ij[layout.synapses_a[0]] = 42.0;
    CHECK( t, p6a_stdp_probe::restore_trial_state( backend, work_snap, w1 ).ok() );
    CHECK_EQ( t, backend.e_ij_view()[layout.synapses_a[0]], 0.0 );
    CHECK_EQ( t, backend.synapse_weight( layout.synapses_a[0] ), w1[layout.synapses_a[0]] );

    p6a_stdp_probe::SingleTrialResult tr2 {};
    CHECK( t, p6a_stdp_probe::run_single_p6a_trial(
                  backend, work_snap, w1, layout, cfg.base, p6a_stdp_probe::Situation::kA,
                  true, true, 0.25, rng, async_rng, tr2 ).ok() );
    std::vector<double> w2;
    p6a_stdp_probe::read_all_w_curr( backend, w2 );
    const double m2 = p6a_stdp_probe::summarize_synapse_weights( w2, layout.synapses_a ).mean;
    CHECK( t, m2 > m1 );
}

void test_p6a_seed_determinism_and_timeout( TestRun& t )
{
    std::vector<uint8_t> gen0_bytes;
    CHECK( t, build_test_gen0( 0x2026122400000001uLL, gen0_bytes ) );

    p6a_stdp_probe::P6aConfig cfg = p6a_stdp_probe::make_default_p6a_config();
    cfg.train_pairs = 3u;
    cfg.control_pairs = 2u;
    cfg.eval_trials_per_sit = 2u;
    cfg.base.warmup_ticks = 100u;

    p6a_stdp_probe::P6aReport r1 {};
    p6a_stdp_probe::P6aReport r2 {};
    CHECK( t, p6a_stdp_probe::run_p6a_stdp_probe( gen0_bytes, 0x2026122400000001uLL, cfg, r1 ).ok() );
    CHECK( t, p6a_stdp_probe::run_p6a_stdp_probe( gen0_bytes, 0x2026122400000001uLL, cfg, r2 ).ok() );
    CHECK_EQ( t, r1.forward.final_weights_hash, r2.forward.final_weights_hash );
    CHECK_EQ( t, r1.reverse.final_weights_hash, r2.reverse.final_weights_hash );
    CHECK_EQ( t, r1.forward.eval_end.weight_gap_a_minus_b, r2.forward.eval_end.weight_gap_a_minus_b );
    CHECK( t, r1.silence.passed );
    CHECK( t, !r1.runaway.any_runaway );

    p6a_stdp_probe::P6aConfig cfg_diff = cfg;
    cfg_diff.base.rng_seed = 0x5555666677778888uLL;
    p6a_stdp_probe::P6aReport r_diff {};
    CHECK( t, p6a_stdp_probe::run_p6a_stdp_probe( gen0_bytes, 0x2026122400000001uLL, cfg_diff, r_diff ).ok() );
    CHECK( t, r_diff.forward.final_weights_hash != r1.forward.final_weights_hash );

    p6a_stdp_probe::P6aConfig cfg_to = cfg;
    cfg_to.timeout_sec = 0.0;
    p6a_stdp_probe::P6aReport r_to {};
    CHECK( t, p6a_stdp_probe::run_p6a_stdp_probe( gen0_bytes, 0x2026122400000001uLL, cfg_to, r_to ).ok() );
    CHECK( t, r_to.incomplete );
    CHECK( t, r_to.stop_flags.timeout_exceeded );
    CHECK_EQ( t, r_to.verdict, std::string( "INCOMPLETE" ) );

    std::ostringstream jos;
    const p6a_stdp_probe::P6aJsonMeta meta {};
    p6a_stdp_probe::format_p6a_json( r1, cfg, meta, jos );
    CHECK( t, jos.str().find( "\"probe\": \"PR-PROBE-06a\"" ) != std::string::npos );
    CHECK( t, jos.str().find( "\"mean_e_ij_per_trial\"" ) != std::string::npos );
}

p6a_stdp_probe::P6aReport make_passing_p6b_report()
{
    p6a_stdp_probe::P6aReport rep {};
    rep.is_p6b_mode = true;
    rep.forward.completed = true;
    rep.forward.eval_0.w_a.mean = 0.86;
    rep.forward.eval_0.w_b.mean = 0.86;
    rep.forward.eval_end.w_a.mean = 0.88;
    rep.forward.eval_end.w_b.mean = 0.84;
    rep.forward.eval_end.weight_gap_a_minus_b = 0.04;
    rep.forward.eval_end.paired_diff_change = { 0.12, 0.02, 0.0808, 0.1592, true };
    rep.reverse.completed = true;
    rep.reverse.eval_0.w_a.mean = 0.86;
    rep.reverse.eval_0.w_b.mean = 0.86;
    rep.reverse.eval_end.w_a.mean = 0.84;
    rep.reverse.eval_end.w_b.mean = 0.88;
    rep.reverse.eval_end.weight_gap_a_minus_b = -0.04;
    rep.reverse.eval_end.paired_diff_change = { -0.12, 0.02, -0.1592, -0.0808, true };
    rep.control_da_zero.completed = true;
    rep.control_da_zero.bit_exact_unchanged = true;
    rep.control_gate_zero.completed = true;
    rep.control_gate_zero.bit_exact_unchanged = true;
    rep.silence.completed = true;
    rep.silence.passed = true;
    rep.runaway_completed = true;
    rep.silence_rev.completed = true;
    rep.silence_rev.passed = true;
    rep.runaway_rev_completed = true;
    return rep;
}

void test_p6b_stop_conditions_safety_and_n4( TestRun& t )
{
    // Baseline PASS.
    p6a_stdp_probe::P6aReport base = make_passing_p6b_report();
    p6a_stdp_probe::finalize_p6a_verdict( base );
    CHECK( t, base.overall_pass );
    CHECK_EQ( t, base.verdict, std::string( "PASS" ) );
    CHECK_EQ( t, base.criteria.o1_weight_direction, std::string( "PASS" ) );
    CHECK_EQ( t, base.criteria.o2_weight_gap, std::string( "PASS" ) );
    CHECK_EQ( t, base.criteria.o3_resp_diff_change, std::string( "PASS" ) );
    CHECK_EQ( t, base.criteria.o4_6d_dual_seed, std::string( "NOT_RUN" ) );
    CHECK_EQ( t, base.criteria.o5_controls, std::string( "PASS" ) );
    CHECK_EQ( t, base.criteria.o6_safety, std::string( "PASS" ) );

    // Safety stop flags (N3 + N6 reverse silence/runaway).
    p6a_stdp_probe::P6aReport r_flag = make_passing_p6b_report();
    r_flag.forward.nonzero_flags = 1u;
    p6a_stdp_probe::finalize_p6a_verdict( r_flag );
    CHECK_EQ( t, r_flag.verdict, std::string( "FAIL" ) );
    CHECK( t, r_flag.stop_flags.flags_nonzero );

    p6a_stdp_probe::P6aReport r_nan = make_passing_p6b_report();
    r_nan.reverse.any_non_finite = true;
    p6a_stdp_probe::finalize_p6a_verdict( r_nan );
    CHECK_EQ( t, r_nan.verdict, std::string( "FAIL" ) );
    CHECK( t, r_nan.stop_flags.non_finite );

    p6a_stdp_probe::P6aReport r_oob = make_passing_p6b_report();
    r_oob.forward.weight_out_of_bounds = true;
    p6a_stdp_probe::finalize_p6a_verdict( r_oob );
    CHECK_EQ( t, r_oob.verdict, std::string( "FAIL" ) );
    CHECK( t, r_oob.stop_flags.weight_out_of_bounds );

    p6a_stdp_probe::P6aReport r_sil_rev = make_passing_p6b_report();
    r_sil_rev.silence_rev.passed = false;
    p6a_stdp_probe::finalize_p6a_verdict( r_sil_rev );
    CHECK_EQ( t, r_sil_rev.verdict, std::string( "FAIL" ) );
    CHECK( t, r_sil_rev.stop_flags.silence_spikes_nonzero );

    p6a_stdp_probe::P6aReport r_rw_rev = make_passing_p6b_report();
    r_rw_rev.runaway_rev.any_runaway = true;
    p6a_stdp_probe::finalize_p6a_verdict( r_rw_rev );
    CHECK_EQ( t, r_rw_rev.verdict, std::string( "FAIL" ) );
    CHECK( t, r_rw_rev.stop_flags.runaway_not_stable );

    // N4: stop condition + timeout MUST be FAIL, not INCOMPLETE.
    p6a_stdp_probe::P6aReport r_n4 = make_passing_p6b_report();
    r_n4.forward.completed = false;
    r_n4.forward.weight_out_of_bounds = true;
    r_n4.stop_flags.timeout_exceeded = true;
    p6a_stdp_probe::finalize_p6a_verdict( r_n4 );
    CHECK( t, r_n4.incomplete );
    CHECK_EQ( t, r_n4.verdict, std::string( "FAIL" ) );
}

void test_p6b_stop_conditions_criteria_and_ref1000( TestRun& t )
{
    p6a_stdp_probe::P6aReport r_ctrl = make_passing_p6b_report();
    r_ctrl.control_gate_zero.bit_exact_unchanged = false;
    p6a_stdp_probe::finalize_p6a_verdict( r_ctrl );
    CHECK_EQ( t, r_ctrl.verdict, std::string( "FAIL" ) );
    CHECK( t, r_ctrl.stop_flags.control_weights_changed );

    p6a_stdp_probe::P6aReport r_dir = make_passing_p6b_report();
    r_dir.forward.eval_end.w_a.mean = 0.85;
    p6a_stdp_probe::finalize_p6a_verdict( r_dir );
    CHECK_EQ( t, r_dir.verdict, std::string( "FAIL" ) );
    CHECK( t, r_dir.stop_flags.weight_direction_wrong );

    p6a_stdp_probe::P6aReport r_gap = make_passing_p6b_report();
    r_gap.forward.eval_end.weight_gap_a_minus_b = 0.025;
    p6a_stdp_probe::finalize_p6a_verdict( r_gap );
    CHECK_EQ( t, r_gap.verdict, std::string( "FAIL" ) );
    CHECK( t, r_gap.stop_flags.weight_gap_out_of_range );

    p6a_stdp_probe::P6aReport r_o3_mag = make_passing_p6b_report();
    r_o3_mag.forward.eval_end.paired_diff_change = { 0.07, 0.01, 0.0504, 0.0896, true };
    p6a_stdp_probe::finalize_p6a_verdict( r_o3_mag );
    CHECK_EQ( t, r_o3_mag.verdict, std::string( "FAIL" ) );
    CHECK( t, r_o3_mag.stop_flags.resp_diff_change_below_threshold );

    p6a_stdp_probe::P6aReport r_o3_ci = make_passing_p6b_report();
    r_o3_ci.reverse.eval_end.paired_diff_change = { -0.10, 0.06, -0.2176, 0.0176, false };
    p6a_stdp_probe::finalize_p6a_verdict( r_o3_ci );
    CHECK_EQ( t, r_o3_ci.verdict, std::string( "FAIL" ) );
    CHECK( t, r_o3_ci.stop_flags.resp_diff_change_below_threshold );

    p6a_stdp_probe::P6aReport r_ref = make_passing_p6b_report();
    r_ref.forward.completed = false;
    r_ref.forward.ref_1000_checked = true;
    r_ref.forward.ref_1000_matched = false;
    p6a_stdp_probe::finalize_p6a_verdict( r_ref );
    CHECK_EQ( t, r_ref.verdict, std::string( "FAIL" ) );
    CHECK( t, r_ref.stop_flags.ref_1000_mismatch );

    p6a_stdp_probe::P6aReport r_drift = make_passing_p6b_report();
    r_drift.reverse.input_spike_drift_b_frac = 0.06;
    p6a_stdp_probe::finalize_p6a_verdict( r_drift );
    CHECK_EQ( t, r_drift.verdict, std::string( "FAIL" ) );
    CHECK( t, r_drift.stop_flags.input_spikes_drift_gt_5pct );
}

void test_p6b_paired_ci_and_n5_abort( TestRun& t )
{
    const std::vector<double> base_a = { 0.1, 0.2, 0.3, 0.4 };
    const std::vector<double> base_b = { 0.1, 0.2, 0.3, 0.4 };
    const std::vector<double> cur_a = { 0.3, 0.4, 0.5, 0.6 };
    const std::vector<double> cur_b = { 0.0, 0.1, 0.2, 0.3 };
    const p6a_stdp_probe::PairedDiffStats pd =
        p6a_stdp_probe::compute_paired_diff_stats( base_a, base_b, cur_a, cur_b );
    CHECK( t, std::fabs( pd.change - 0.3 ) < 1e-12 );
    CHECK( t, std::fabs( pd.se ) < 1e-12 );
    CHECK( t, pd.excludes_zero );

    // Non-zero variance paired CI check: dA={0.2,0.4}, dB={0.0,0.0} -> mean=0.3, var(dA)=0.02, se=sqrt(0.01)=0.1.
    const std::vector<double> b2 = { 0.0, 0.0 };
    const std::vector<double> c2a = { 0.2, 0.4 };
    const p6a_stdp_probe::PairedDiffStats pd2 =
        p6a_stdp_probe::compute_paired_diff_stats( b2, b2, c2a, b2 );
    CHECK( t, std::fabs( pd2.change - 0.3 ) < 1e-12 );
    CHECK( t, std::fabs( pd2.se - 0.1 ) < 1e-12 );
    CHECK( t, std::fabs( pd2.ci95_low - ( 0.3 - 0.196 ) ) < 1e-12 );
    CHECK( t, std::fabs( pd2.ci95_high - ( 0.3 + 0.196 ) ) < 1e-12 );
    CHECK( t, pd2.excludes_zero );

    // N5 immediate abort on weight out of bounds inside run_learning_pairs_loop.
    std::vector<uint8_t> gen0_bytes;
    CHECK( t, build_test_gen0( 0x2026122400000001uLL, gen0_bytes ) );
    p6a_stdp_probe::P6aLayout layout {};
    CHECK( t, p6a_stdp_probe::build_p6a_layout( 256u, 1024u, layout ).ok() );
    p6a_stdp_probe::P6aConfig cfg = p6a_stdp_probe::make_default_p6b_config();
    cfg.train_pairs = 10u;
    cfg.eval_trials_per_sit = 2u;
    cfg.base.warmup_ticks = 100u;
    cfg.check_ref_1000 = false;

    biocore::CpuNeonFp64Backend backend;
    biocore::CpuRollbackState snap {};
    std::vector<double> init_w;
    CHECK( t, p6a_stdp_probe::prepare_p6a_warmed_snapshot( gen0_bytes, layout, cfg, backend, snap, init_w ).ok() );
    std::vector<double> bad_w = init_w;
    bad_w[layout.other_synapses[0]] = 5.0;
    const std::vector<double> z( 2u, 0.0 );
    const p6a_stdp_probe::P6aSeeds seeds = p6a_stdp_probe::derive_p6a_seeds( 0x2026122400000001uLL, cfg.base.rng_seed );
    const p6a_stdp_probe::CheckpointEvalCtx ctx { init_w, z, z, layout, cfg, seeds, false, PerfClock::now() };
    bool timed_out = false;
    bool aborted = false;
    p6a_stdp_probe::LearningRunReport rep {};
    CHECK( t, p6a_stdp_probe::run_learning_pairs_loop(
                  backend, snap, bad_w, ctx, 0.25, -0.25, seeds.fwd_rng, seeds.fwd_async,
                  timed_out, aborted, rep ).ok() );
    CHECK( t, aborted );
    CHECK( t, rep.aborted_early );
    CHECK( t, ( rep.nonzero_flags != 0u ) || rep.weight_out_of_bounds || rep.any_non_finite );
    CHECK_EQ( t, rep.completed_pairs, 0u );

    bool audit_nf = false;
    bool audit_oob = false;
    const std::vector<double> bad_vec = { 0.5, 4.5, std::numeric_limits<double>::quiet_NaN() };
    p6a_stdp_probe::audit_all_weights( bad_vec, audit_nf, audit_oob );
    CHECK( t, audit_nf );
    CHECK( t, audit_oob );
}

void json_skip_ws( const std::string_view s, std::size_t& pos ) noexcept
{
    while ( pos < s.size() )
    {
        const char ch = s[pos];
        if ( ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r' )
        {
            break;
        }
        ++pos;
    }
}

bool json_parse_hex4( const std::string_view s, std::size_t& pos ) noexcept
{
    if ( s.size() - pos < 4u )
    {
        return false;
    }
    for ( std::size_t i = 0u; i < 4u; ++i )
    {
        const char c = s[pos + i];
        const bool is_hex = ( c >= '0' && c <= '9' ) ||
                            ( c >= 'a' && c <= 'f' ) ||
                            ( c >= 'A' && c <= 'F' );
        if ( !is_hex )
        {
            return false;
        }
    }
    pos += 4u;
    return true;
}

bool json_parse_escape( const std::string_view s, std::size_t& pos ) noexcept
{
    if ( pos >= s.size() )
    {
        return false;
    }
    const char esc = s[pos++];
    if ( esc == 'u' )
    {
        return json_parse_hex4( s, pos );
    }
    return ( esc == '"' || esc == '\\' || esc == '/' || esc == 'b' ||
             esc == 'f' || esc == 'n' || esc == 'r' || esc == 't' );
}

bool json_parse_string( const std::string_view s, std::size_t& pos ) noexcept
{
    if ( pos >= s.size() || s[pos] != '"' )
    {
        return false;
    }
    ++pos;
    while ( pos < s.size() )
    {
        const unsigned char uc = static_cast<unsigned char>( s[pos] );
        if ( uc < 0x20u )
        {
            return false;
        }
        if ( s[pos] == '"' )
        {
            ++pos;
            return true;
        }
        if ( s[pos] == '\\' )
        {
            ++pos;
            if ( !json_parse_escape( s, pos ) )
            {
                return false;
            }
            continue;
        }
        ++pos;
    }
    return false;
}

bool json_consume_digits( const std::string_view s, std::size_t& pos ) noexcept
{
    const std::size_t start = pos;
    while ( pos < s.size() && s[pos] >= '0' && s[pos] <= '9' )
    {
        ++pos;
    }
    return pos > start;
}

bool json_parse_exponent( const std::string_view s, std::size_t& pos ) noexcept
{
    if ( pos >= s.size() || ( s[pos] != 'e' && s[pos] != 'E' ) )
    {
        return true;
    }
    ++pos;
    if ( pos < s.size() && ( s[pos] == '+' || s[pos] == '-' ) )
    {
        ++pos;
    }
    return json_consume_digits( s, pos );
}

bool json_parse_number( const std::string_view s, std::size_t& pos ) noexcept
{
    if ( pos < s.size() && s[pos] == '-' )
    {
        ++pos;
    }
    if ( pos >= s.size() || s[pos] < '0' || s[pos] > '9' )
    {
        return false;
    }
    if ( s[pos] == '0' )
    {
        ++pos;
    }
    else
    {
        static_cast<void>( json_consume_digits( s, pos ) );
    }
    if ( pos < s.size() && s[pos] == '.' )
    {
        ++pos;
        if ( !json_consume_digits( s, pos ) )
        {
            return false;
        }
    }
    return json_parse_exponent( s, pos );
}

bool json_parse_literal( const std::string_view s, std::size_t& pos, const std::string_view lit ) noexcept
{
    if ( s.substr( pos, lit.size() ) != lit )
    {
        return false;
    }
    pos += lit.size();
    return true;
}

bool json_parse_value( const std::string_view s, std::size_t& pos, const int depth ) noexcept;

bool json_parse_array( const std::string_view s, std::size_t& pos, const int depth ) noexcept
{
    ++pos;
    json_skip_ws( s, pos );
    if ( pos < s.size() && s[pos] == ']' )
    {
        ++pos;
        return true;
    }
    while ( pos < s.size() )
    {
        if ( !json_parse_value( s, pos, depth + 1 ) )
        {
            return false;
        }
        json_skip_ws( s, pos );
        if ( pos < s.size() && s[pos] == ',' )
        {
            ++pos;
            json_skip_ws( s, pos );
            continue;
        }
        if ( pos < s.size() && s[pos] == ']' )
        {
            ++pos;
            return true;
        }
        return false;
    }
    return false;
}

bool json_parse_object( const std::string_view s, std::size_t& pos, const int depth ) noexcept
{
    ++pos;
    json_skip_ws( s, pos );
    if ( pos < s.size() && s[pos] == '}' )
    {
        ++pos;
        return true;
    }
    while ( pos < s.size() )
    {
        if ( !json_parse_string( s, pos ) )
        {
            return false;
        }
        json_skip_ws( s, pos );
        if ( pos >= s.size() || s[pos] != ':' )
        {
            return false;
        }
        ++pos;
        if ( !json_parse_value( s, pos, depth + 1 ) )
        {
            return false;
        }
        json_skip_ws( s, pos );
        if ( pos < s.size() && s[pos] == ',' )
        {
            ++pos;
            json_skip_ws( s, pos );
            continue;
        }
        if ( pos < s.size() && s[pos] == '}' )
        {
            ++pos;
            return true;
        }
        return false;
    }
    return false;
}

bool json_parse_value( const std::string_view s, std::size_t& pos, const int depth ) noexcept
{
    if ( depth > 32 )
    {
        return false;
    }
    json_skip_ws( s, pos );
    if ( pos >= s.size() )
    {
        return false;
    }
    switch ( s[pos] )
    {
        case '{':
            return json_parse_object( s, pos, depth );
        case '[':
            return json_parse_array( s, pos, depth );
        case '"':
            return json_parse_string( s, pos );
        case 't':
            return json_parse_literal( s, pos, "true" );
        case 'f':
            return json_parse_literal( s, pos, "false" );
        case 'n':
            return json_parse_literal( s, pos, "null" );
        default:
            return json_parse_number( s, pos );
    }
}

bool is_valid_json( const std::string_view s ) noexcept
{
    std::size_t pos = 0u;
    if ( !json_parse_value( s, pos, 0 ) )
    {
        return false;
    }
    json_skip_ws( s, pos );
    return pos == s.size();
}

void test_p6b_expired_deadline_timeout( TestRun& t )
{
    std::vector<uint8_t> gen0_bytes;
    CHECK( t, build_test_gen0( p6a_stdp_probe::kDefaultGen0Seed, gen0_bytes ) );
    p6a_stdp_probe::P6aLayout layout {};
    CHECK( t, p6a_stdp_probe::build_p6a_layout( 256u, 1024u, layout ).ok() );

    p6a_stdp_probe::P6aConfig cfg_exp = p6a_stdp_probe::make_default_p6b_config();
    cfg_exp.train_pairs = 10u;
    cfg_exp.base.warmup_ticks = 100u;
    cfg_exp.eval_checkpoints.clear();
    cfg_exp.check_ref_1000 = false;
    cfg_exp.timeout_sec = 1.0;
    biocore::CpuNeonFp64Backend backend;
    biocore::CpuRollbackState snap {};
    std::vector<double> init_w;
    CHECK( t, p6a_stdp_probe::prepare_p6a_warmed_snapshot( gen0_bytes, layout, cfg_exp, backend, snap, init_w ).ok() );
    const std::vector<double> z( 2u, 0.0 );
    const p6a_stdp_probe::P6aSeeds seeds =
        p6a_stdp_probe::derive_p6a_seeds( p6a_stdp_probe::kDefaultGen0Seed, cfg_exp.base.rng_seed );

    std::vector<double> w_exp = init_w;
    bool to_exp = false;
    bool ab_exp = false;
    p6a_stdp_probe::LearningRunReport rep_exp {};
    const PerfClock::time_point t_past = PerfClock::now() - std::chrono::seconds( 10 );
    const p6a_stdp_probe::CheckpointEvalCtx ctx_exp { init_w, z, z, layout, cfg_exp, seeds, false, t_past };
    CHECK( t, p6a_stdp_probe::run_learning_pairs_loop(
                  backend, snap, w_exp, ctx_exp, 0.25, -0.25, seeds.fwd_rng, seeds.fwd_async,
                  to_exp, ab_exp, rep_exp ).ok() );
    CHECK( t, to_exp );
    CHECK( t, !ab_exp );
    CHECK_EQ( t, rep_exp.completed_pairs, 0u );
}

void test_p6b_mid_run_timeout_and_checkpoints( TestRun& t )
{
    std::vector<uint8_t> gen0_bytes;
    CHECK( t, build_test_gen0( p6a_stdp_probe::kDefaultGen0Seed, gen0_bytes ) );
    p6a_stdp_probe::P6aLayout layout {};
    CHECK( t, p6a_stdp_probe::build_p6a_layout( 256u, 1024u, layout ).ok() );

    p6a_stdp_probe::P6aConfig cfg_mid = p6a_stdp_probe::make_default_p6b_config();
    cfg_mid.train_pairs = 10u;
    cfg_mid.base.warmup_ticks = 100u;
    cfg_mid.eval_checkpoints.clear();
    cfg_mid.check_ref_1000 = false;
    cfg_mid.timeout_sec = 3600.0;
    biocore::CpuNeonFp64Backend backend;
    biocore::CpuRollbackState snap {};
    std::vector<double> init_w;
    CHECK( t, p6a_stdp_probe::prepare_p6a_warmed_snapshot( gen0_bytes, layout, cfg_mid, backend, snap, init_w ).ok() );
    const std::vector<double> z( 2u, 0.0 );
    const p6a_stdp_probe::P6aSeeds seeds =
        p6a_stdp_probe::derive_p6a_seeds( p6a_stdp_probe::kDefaultGen0Seed, cfg_mid.base.rng_seed );

    std::vector<double> w_mid = init_w;
    bool to_mid = false;
    bool ab_mid = false;
    p6a_stdp_probe::LearningRunReport rep_mid {};
    const p6a_stdp_probe::CheckpointEvalCtx ctx_mid { init_w, z, z, layout, cfg_mid, seeds, false, PerfClock::now() };
    CHECK( t, p6a_stdp_probe::run_learning_pairs_loop(
                  backend, snap, w_mid, ctx_mid, 0.25, -0.25, seeds.fwd_rng, seeds.fwd_async,
                  to_mid, ab_mid, rep_mid, 2u ).ok() );
    CHECK( t, to_mid );
    CHECK( t, !ab_mid );
    CHECK_EQ( t, rep_mid.completed_pairs, 2u );

    p6a_stdp_probe::P6aConfig cfg_6b = p6a_stdp_probe::make_default_p6b_config();
    cfg_6b.train_pairs = 4u;
    cfg_6b.control_pairs = 2u;
    cfg_6b.eval_trials_per_sit = 2u;
    cfg_6b.base.warmup_ticks = 100u;
    cfg_6b.eval_checkpoints = { 0u, 2u, 4u };
    cfg_6b.check_ref_1000 = false;
    p6a_stdp_probe::P6aReport r6b {};
    CHECK( t, p6a_stdp_probe::run_p6a_stdp_probe( gen0_bytes, p6a_stdp_probe::kDefaultGen0Seed, cfg_6b, r6b ).ok() );
    CHECK_EQ( t, r6b.forward.checkpoints.size(), std::size_t { 3u } );
    CHECK_EQ( t, r6b.reverse.checkpoints.size(), std::size_t { 3u } );
    CHECK( t, r6b.silence.completed && r6b.silence.passed );
    CHECK( t, r6b.silence_rev.completed && r6b.silence_rev.passed );
    CHECK( t, r6b.runaway_completed && !r6b.runaway.any_runaway );
    CHECK( t, r6b.runaway_rev_completed && !r6b.runaway_rev.any_runaway );

    std::ostringstream jos;
    p6a_stdp_probe::format_p6a_json( r6b, cfg_6b, p6a_stdp_probe::P6aJsonMeta {}, jos );
    const std::string j = jos.str();
    CHECK( t, is_valid_json( j ) );
    CHECK( t, !is_valid_json( R"({"criteria":{"O6":"PASS"}","x":1})" ) );
    CHECK( t, j.find( R"("probe": "PR-PROBE-06b")" ) != std::string::npos );
    CHECK( t, j.find( R"("O4":"NOT_RUN")" ) != std::string::npos );
    CHECK( t, j.find( R"json("mean_e_ij_note":"derived_from_delta_w: delta_w / (lr * da)")json" ) != std::string::npos );
}

void test_p6c_json_and_ref1000_abort( TestRun& t )
{
    std::vector<uint8_t> gen0_bytes;
    CHECK( t, build_test_gen0( p6a_stdp_probe::kDefaultGen0Seed, gen0_bytes ) );

    // 1. Full JSON syntax validation for 6a mode (B-1).
    p6a_stdp_probe::P6aConfig cfg_6a = p6a_stdp_probe::make_default_p6a_config();
    cfg_6a.train_pairs = 2u;
    cfg_6a.control_pairs = 1u;
    cfg_6a.eval_trials_per_sit = 2u;
    cfg_6a.base.warmup_ticks = 100u;
    p6a_stdp_probe::P6aReport r6a {};
    CHECK( t, p6a_stdp_probe::run_p6a_stdp_probe( gen0_bytes, p6a_stdp_probe::kDefaultGen0Seed, cfg_6a, r6a ).ok() );
    std::ostringstream jos_6a;
    p6a_stdp_probe::format_p6a_json( r6a, cfg_6a, p6a_stdp_probe::P6aJsonMeta {}, jos_6a );
    const std::string j6a = jos_6a.str();
    CHECK( t, is_valid_json( j6a ) );
    CHECK( t, j6a.find( R"("probe": "PR-PROBE-06a")" ) != std::string::npos );

    // 2. Real ref_1000 mismatch actually aborts the run at checkpoint (NB-3).
    p6a_stdp_probe::P6aConfig cfg_mm = p6a_stdp_probe::make_default_p6b_config();
    cfg_mm.train_pairs = 4u;
    cfg_mm.control_pairs = 1u;
    cfg_mm.eval_trials_per_sit = 2u;
    cfg_mm.base.warmup_ticks = 100u;
    cfg_mm.eval_checkpoints = { 0u, 2u, 4u };
    cfg_mm.check_ref_1000 = true;
    cfg_mm.ref_check_pair = 2u;
    p6a_stdp_probe::P6aReport r_mm {};
    CHECK( t, p6a_stdp_probe::run_p6a_stdp_probe( gen0_bytes, p6a_stdp_probe::kDefaultGen0Seed, cfg_mm, r_mm ).ok() );
    CHECK( t, r_mm.forward.ref_1000_checked );
    CHECK( t, !r_mm.forward.ref_1000_matched );
    CHECK( t, r_mm.forward.aborted_early );
    CHECK_EQ( t, r_mm.forward.completed_pairs, 2u );
    CHECK_EQ( t, r_mm.reverse.completed_pairs, 0u );
    CHECK( t, r_mm.stop_flags.ref_1000_mismatch );
    CHECK_EQ( t, r_mm.verdict, std::string( "FAIL" ) );
}

void test_p6c_seed2_and_cli_mode_flags( TestRun& t )
{
    std::vector<uint8_t> gen0_bytes;
    CHECK( t, build_test_gen0( p6a_stdp_probe::kDefaultGen0Seed, gen0_bytes ) );

    CHECK( t, p6a_stdp_probe::should_check_ref_1000(
                  false, p6a_stdp_probe::kDefaultGen0Seed, p6a_stdp_probe::kDefaultMasterSeed,
                  learnability_probe::kDefaultWarmupTicks, learnability_probe::kDefaultTicksPerTrial, 8000u ) );
    CHECK( t, !p6a_stdp_probe::should_check_ref_1000(
                  false, p6a_stdp_probe::kDefaultGen0Seed, p6a_stdp_probe::kP6cSeed2MasterSeed,
                  learnability_probe::kDefaultWarmupTicks, learnability_probe::kDefaultTicksPerTrial, 8000u ) );

    p6a_stdp_probe::P6aConfig cfg_6c = p6a_stdp_probe::make_default_p6b_config();
    cfg_6c.train_pairs = 4u;
    cfg_6c.control_pairs = 1u;
    cfg_6c.eval_trials_per_sit = 2u;
    cfg_6c.base.warmup_ticks = 100u;
    cfg_6c.base.rng_seed = p6a_stdp_probe::kP6cSeed2MasterSeed;
    cfg_6c.eval_checkpoints = { 0u, 2u, 4u };
    cfg_6c.ref_check_pair = 2u;
    cfg_6c.check_ref_1000 = p6a_stdp_probe::should_check_ref_1000(
        false, p6a_stdp_probe::kDefaultGen0Seed, cfg_6c.base.rng_seed,
        learnability_probe::kDefaultWarmupTicks, learnability_probe::kDefaultTicksPerTrial, 8000u );
    CHECK( t, !cfg_6c.check_ref_1000 );
    p6a_stdp_probe::P6aReport r6c {};
    CHECK( t, p6a_stdp_probe::run_p6a_stdp_probe( gen0_bytes, p6a_stdp_probe::kDefaultGen0Seed, cfg_6c, r6c ).ok() );
    CHECK( t, !r6c.forward.ref_1000_checked );
    CHECK( t, !r6c.stop_flags.ref_1000_mismatch );
    CHECK_EQ( t, r6c.forward.completed_pairs, 4u );
    CHECK_EQ( t, r6c.reverse.completed_pairs, 4u );

    p6a_stdp_probe::P6aJsonMeta meta_6c {};
    meta_6c.probe_name = "PR-PROBE-06c-seed2";
    std::ostringstream jos_6c;
    p6a_stdp_probe::format_p6a_json( r6c, cfg_6c, meta_6c, jos_6c );
    const std::string j6c = jos_6c.str();
    CHECK( t, is_valid_json( j6c ) );
    CHECK( t, jos_6c.str().find( R"("ref_1000_matched":"NOT_RUN")" ) != std::string::npos );
    CHECK( t, j6c.find( R"("probe": "PR-PROBE-06c-seed2")" ) != std::string::npos );
    std::ostringstream tos_6c;
    p6a_stdp_probe::format_p6a_text( tos_6c, r6c, cfg_6c, meta_6c );
    CHECK( t, tos_6c.str().find( "PR-PROBE-06c-seed2" ) != std::string::npos );

    CHECK_EQ( t, p6a_stdp_probe::validate_exclusive_mode_flags_rc( false, false, false ), 0 );
    CHECK_EQ( t, p6a_stdp_probe::validate_exclusive_mode_flags_rc( true, false, false ), 0 );
    CHECK_EQ( t, p6a_stdp_probe::validate_exclusive_mode_flags_rc( false, true, false ), 0 );
    CHECK_EQ( t, p6a_stdp_probe::validate_exclusive_mode_flags_rc( false, false, true ), 0 );
    CHECK_EQ( t, p6a_stdp_probe::validate_exclusive_mode_flags_rc( true, true, false ), 2 );
    CHECK_EQ( t, p6a_stdp_probe::validate_exclusive_mode_flags_rc( true, false, true ), 2 );
    CHECK_EQ( t, p6a_stdp_probe::validate_exclusive_mode_flags_rc( false, true, true ), 2 );
    CHECK_EQ( t, p6a_stdp_probe::validate_exclusive_mode_flags_rc( true, true, true ), 2 );
}

void test_p6d_da_sign_determinism( TestRun& t )
{
    uint64_t rng_a = p6d_random_probe::derive_p6d_da_sign_seed( p6a_stdp_probe::kDefaultMasterSeed );
    uint64_t rng_b = p6d_random_probe::derive_p6d_da_sign_seed( p6a_stdp_probe::kDefaultMasterSeed );
    uint64_t rng_2 = p6d_random_probe::derive_p6d_da_sign_seed( p6a_stdp_probe::kP6cSeed2MasterSeed );
    uint32_t pos_a = 0u;
    uint32_t neg_a = 0u;
    uint32_t pos_b = 0u;
    uint32_t neg_b = 0u;
    uint32_t pos_2 = 0u;
    uint32_t neg_2 = 0u;
    uint32_t diff_seed2 = 0u;
    for ( uint32_t i = 0u; i < 64u; ++i )
    {
        const double va = p6d_random_probe::draw_random_da( rng_a, 0.25, pos_a, neg_a );
        const double vb = p6d_random_probe::draw_random_da( rng_b, 0.25, pos_b, neg_b );
        const double v2 = p6d_random_probe::draw_random_da( rng_2, 0.25, pos_2, neg_2 );
        CHECK_EQ( t, va, vb );
        CHECK( t, std::fabs( va ) == 0.25 );
        if ( va != v2 )
        {
            ++diff_seed2;
        }
    }
    CHECK_EQ( t, pos_a, pos_b );
    CHECK_EQ( t, neg_a, neg_b );
    CHECK_EQ( t, pos_a + neg_a, 64u );
    CHECK( t, pos_a > 0u && neg_a > 0u );
    CHECK( t, pos_2 > 0u && neg_2 > 0u );
    CHECK( t, diff_seed2 > 0u );
}

void test_p6d_da_situation_independence( TestRun& t )
{
    uint64_t rng_ab = p6d_random_probe::derive_p6d_da_sign_seed( p6a_stdp_probe::kDefaultMasterSeed );
    uint64_t rng_ba = p6d_random_probe::derive_p6d_da_sign_seed( p6a_stdp_probe::kDefaultMasterSeed );
    p6d_random_probe::RandomDaCounts c_ab {};
    p6d_random_probe::RandomDaCounts c_ba {};
    for ( uint32_t p = 0u; p < 200u; ++p )
    {
        const double da_ab_0 = p6d_random_probe::draw_random_da( rng_ab, 0.25, c_ab.a_pos, c_ab.a_neg );
        const double da_ab_1 = p6d_random_probe::draw_random_da( rng_ab, 0.25, c_ab.b_pos, c_ab.b_neg );
        const double da_ba_0 = p6d_random_probe::draw_random_da( rng_ba, 0.25, c_ba.b_pos, c_ba.b_neg );
        const double da_ba_1 = p6d_random_probe::draw_random_da( rng_ba, 0.25, c_ba.a_pos, c_ba.a_neg );
        CHECK_EQ( t, da_ab_0, da_ba_0 );
        CHECK_EQ( t, da_ab_1, da_ba_1 );
    }
    CHECK_EQ( t, c_ab.a_pos + c_ab.a_neg, 200u );
    CHECK_EQ( t, c_ab.b_pos + c_ab.b_neg, 200u );
    CHECK( t, c_ab.a_pos > 50u && c_ab.a_pos < 150u );
    CHECK( t, c_ab.b_pos > 50u && c_ab.b_pos < 150u );
}

void test_p6d_input_parity_vs_forward( TestRun& t )
{
    std::vector<uint8_t> gen0_bytes;
    CHECK( t, build_test_gen0( 0x2026122400000001uLL, gen0_bytes ) );
    p6a_stdp_probe::P6aLayout layout {};
    CHECK( t, p6a_stdp_probe::build_p6a_layout( 256u, 1024u, layout ).ok() );

    const uint64_t ms = p6a_stdp_probe::kDefaultMasterSeed;
    const p6a_stdp_probe::P6aSeeds seeds = p6a_stdp_probe::derive_p6a_seeds( 0x2026122400000001uLL, ms );
    const uint64_t da_seed = p6d_random_probe::derive_p6d_da_sign_seed( ms );
    CHECK( t, da_seed != seeds.fwd_rng );
    CHECK( t, da_seed != seeds.fwd_async );

    p6d_random_probe::P6dConfig cfg = p6d_random_probe::make_default_p6d_config();
    cfg.base.base.warmup_ticks = 100u;
    cfg.base.train_pairs = 2u;
    cfg.base.eval_trials_per_sit = 2u;
    cfg.base.eval_checkpoints = { 0u, 2u };

    p6d_random_probe::P6dSeedReport s_rand {};
    bool to_r = false;
    CHECK( t, p6d_random_probe::run_p6d_seed_branch(
                  gen0_bytes, 0x2026122400000001uLL, layout, cfg, "seed1", ms, PerfClock::now(), to_r, s_rand ).ok() );

    p6a_stdp_probe::LearningRunReport fwd_rep {};
    bool to_f = false;
    bool ab_f = false;
    CHECK( t, p6a_stdp_probe::run_learning_branch(
                  gen0_bytes, layout, cfg.base, seeds, "forward", p6a_stdp_probe::kDaPos, p6a_stdp_probe::kDaNeg,
                  seeds.fwd_rng, seeds.fwd_async, PerfClock::now(), to_f, ab_f, nullptr, fwd_rep ).ok() );

    CHECK_EQ( t, s_rand.seeds.fwd_rng, seeds.fwd_rng );
    CHECK_EQ( t, s_rand.seeds.fwd_async, seeds.fwd_async );
    CHECK_EQ( t, s_rand.run.eval_0.weights_hash, fwd_rep.eval_0.weights_hash );
    CHECK_EQ( t, s_rand.run.eval_0.input_spikes_a.mean, fwd_rep.eval_0.input_spikes_a.mean );
    CHECK_EQ( t, s_rand.run.eval_0.input_spikes_b.mean, fwd_rep.eval_0.input_spikes_b.mean );
    CHECK_EQ( t, s_rand.run.eval_end.input_spikes_a.mean, fwd_rep.eval_end.input_spikes_a.mean );
    CHECK_EQ( t, s_rand.run.eval_end.input_spikes_b.mean, fwd_rep.eval_end.input_spikes_b.mean );

    // Direct per-step training active_input_spikes parity between forward and random-DA streams.
    biocore::CpuNeonFp64Backend be_f;
    biocore::CpuRollbackState snap_f {};
    std::vector<double> w_f;
    CHECK( t, p6a_stdp_probe::prepare_p6a_warmed_snapshot( gen0_bytes, layout, cfg.base, be_f, snap_f, w_f ).ok() );
    biocore::CpuNeonFp64Backend be_r;
    biocore::CpuRollbackState snap_r {};
    std::vector<double> w_r;
    CHECK( t, p6a_stdp_probe::prepare_p6a_warmed_snapshot( gen0_bytes, layout, cfg.base, be_r, snap_r, w_r ).ok() );
    uint64_t rng_f = seeds.fwd_rng;
    uint64_t async_f = seeds.fwd_async;
    uint64_t rng_r = seeds.fwd_rng;
    uint64_t async_r = seeds.fwd_async;
    uint64_t da_rng = da_seed;
    uint32_t pos_c = 0u;
    uint32_t neg_c = 0u;
    for ( uint32_t p = 0u; p < 2u; ++p )
    {
        for ( const p6a_stdp_probe::Situation sit : { p6a_stdp_probe::Situation::kA, p6a_stdp_probe::Situation::kB } )
        {
            const double da_f = ( sit == p6a_stdp_probe::Situation::kA ) ? p6a_stdp_probe::kDaPos : p6a_stdp_probe::kDaNeg;
            const double da_r = p6d_random_probe::draw_random_da( da_rng, cfg.da_magnitude, pos_c, neg_c );
            p6a_stdp_probe::SingleTrialResult tr_f {};
            p6a_stdp_probe::SingleTrialResult tr_r {};
            CHECK( t, p6a_stdp_probe::run_single_p6a_trial(
                          be_f, snap_f, w_f, layout, cfg.base.base, sit, true, true, da_f, rng_f, async_f, tr_f ).ok() );
            CHECK( t, p6a_stdp_probe::run_single_p6a_trial(
                          be_r, snap_r, w_r, layout, cfg.base.base, sit, true, true, da_r, rng_r, async_r, tr_r ).ok() );
            p6a_stdp_probe::read_all_w_curr( be_f, w_f );
            p6a_stdp_probe::read_all_w_curr( be_r, w_r );
            CHECK_EQ( t, tr_r.active_input_spikes, tr_f.active_input_spikes );
            CHECK_EQ( t, rng_r, rng_f );
            CHECK_EQ( t, async_r, async_f );
        }
    }
}

p6d_random_probe::P6dSeedReport make_synthetic_p6d_seed( const double gap, const double resp, const bool completed )
{
    p6d_random_probe::P6dSeedReport s {};
    s.run.completed = completed;
    s.run.eval_end.weight_gap_a_minus_b = gap;
    s.run.eval_end.paired_diff_change.change = resp;
    s.silence.completed = completed;
    s.silence.passed = completed;
    s.runaway_completed = completed;
    s.runaway.any_runaway = false;
    s.timed_out = !completed;
    return s;
}

void test_p6d_o4_thresholds_and_conjunction( TestRun& t )
{
    p6d_random_probe::P6dReport rep {};
    rep.seed1 = make_synthetic_p6d_seed( 0.006, -0.04, true );
    rep.seed2 = make_synthetic_p6d_seed( -0.006, 0.04, true );
    p6d_random_probe::finalize_p6d_verdict( rep );
    CHECK_EQ( t, rep.criteria.o4_6d_dual_seed, std::string( "PASS" ) );
    CHECK_EQ( t, rep.criteria.o6_safety, std::string( "PASS" ) );
    CHECK_EQ( t, rep.verdict, std::string( "PASS" ) );

    rep.seed2 = make_synthetic_p6d_seed( 0.006001, 0.01, true );
    p6d_random_probe::finalize_p6d_verdict( rep );
    CHECK_EQ( t, rep.criteria.o4_6d_dual_seed, std::string( "FAIL" ) );
    CHECK_EQ( t, rep.verdict, std::string( "FAIL" ) );

    rep.seed1 = make_synthetic_p6d_seed( 0.001, 0.040001, true );
    rep.seed2 = make_synthetic_p6d_seed( 0.001, 0.01, true );
    p6d_random_probe::finalize_p6d_verdict( rep );
    CHECK_EQ( t, rep.criteria.o4_6d_dual_seed, std::string( "FAIL" ) );
    CHECK_EQ( t, rep.verdict, std::string( "FAIL" ) );

    rep.seed1 = make_synthetic_p6d_seed( 0.001, 0.01, true );
    rep.seed2 = make_synthetic_p6d_seed( 0.0, 0.0, false );
    p6d_random_probe::finalize_p6d_verdict( rep );
    CHECK_EQ( t, rep.criteria.o4_6d_dual_seed, std::string( "INCOMPLETE" ) );
    CHECK_EQ( t, rep.verdict, std::string( "INCOMPLETE" ) );

    rep.seed1 = make_synthetic_p6d_seed( 0.007, 0.0, true );
    rep.seed2 = make_synthetic_p6d_seed( 0.0, 0.0, false );
    p6d_random_probe::finalize_p6d_verdict( rep );
    CHECK_EQ( t, rep.criteria.o4_6d_dual_seed, std::string( "FAIL" ) );
    CHECK_EQ( t, rep.verdict, std::string( "FAIL" ) );
}

void test_p6d_json_and_cli_conflicts( TestRun& t )
{
    std::vector<uint8_t> gen0_bytes;
    CHECK( t, build_test_gen0( 0x2026122400000001uLL, gen0_bytes ) );
    p6d_random_probe::P6dConfig cfg = p6d_random_probe::make_default_p6d_config();
    cfg.base.base.warmup_ticks = 100u;
    cfg.base.train_pairs = 2u;
    cfg.base.eval_trials_per_sit = 2u;
    cfg.base.eval_checkpoints = { 0u, 2u };

    p6d_random_probe::P6dReport rep {};
    CHECK( t, p6d_random_probe::run_p6d_random_probe( gen0_bytes, 0x2026122400000001uLL, cfg, rep ).ok() );
    p6a_stdp_probe::P6aJsonMeta meta {};
    meta.commit = "test6d";
    meta.probe_name = "PR-PROBE-06d";
    const std::string j6d = p6d_random_probe::format_p6d_json( rep, cfg, meta );
    CHECK( t, is_valid_json( j6d ) );
    CHECK( t, j6d.find( "\"probe\":\"PR-PROBE-06d\"" ) != std::string::npos );
    CHECK( t, j6d.find( "\"O1\":\"NOT_RUN\"" ) != std::string::npos );
    CHECK( t, j6d.find( "\"O5\":\"NOT_RUN\"" ) != std::string::npos );
    CHECK( t, j6d.find( "0xa0b1c2d3e4f50617" ) != std::string::npos );
    CHECK( t, j6d.find( "0x1111111111111111" ) != std::string::npos );
    CHECK( t, j6d.find( "\"da_counts\":" ) != std::string::npos );
    CHECK_EQ( t, rep.seed1.checkpoint_weights_sha256.size(), rep.seed1.run.checkpoints.size() );
    CHECK_EQ( t, rep.seed2.checkpoint_weights_sha256.size(), rep.seed2.run.checkpoints.size() );

    std::ostringstream txt;
    p6d_random_probe::format_p6d_text( txt, rep, cfg, meta );
    CHECK( t, txt.str().find( "verdict=" ) != std::string::npos );

    CHECK( t, j6d.find( R"("warmup_ticks":100)" ) != std::string::npos );
    CHECK( t, j6d.find( R"("ticks_per_trial":400)" ) != std::string::npos );

    // 196 #5: incomplete P6dSeedReport emits null for uncomputed o4 metrics.
    p6d_random_probe::P6dReport inc_rep = rep;
    inc_rep.seed2.run.completed = false;
    p6d_random_probe::evaluate_p6d_seed_criteria( inc_rep.seed2 );
    p6d_random_probe::finalize_p6d_verdict( inc_rep );
    const std::string j6d_inc = p6d_random_probe::format_p6d_json( inc_rep, cfg, meta );
    CHECK( t, is_valid_json( j6d_inc ) );
    CHECK( t, j6d_inc.find( R"("abs_weight_gap":null)" ) != std::string::npos );
    CHECK( t, j6d_inc.find( R"("resp_diff_pass":null)" ) != std::string::npos );

}

void test_cleanup_json_and_criteria_regressions( TestRun& t )
{
    // 190 N2 + N1 + N4: both skipped and non-skipped P3/P4 emit valid JSON.
    const learnability_probe::ProbeReport sk_rep {};
    learnability_probe::ProbeConfig sk_cfg {};
    sk_cfg.skip_p3 = true;
    sk_cfg.skip_p4 = true;
    learnability_probe::ProbeJsonMeta sk_meta {};
    sk_meta.commit = "skip_test";
    sk_meta.seed = "0x1";
    std::ostringstream sk_oss;
    learnability_probe::format_learnability_json( sk_rep, sk_cfg, sk_meta, sk_oss );
    const std::string sk_json = sk_oss.str();
    CHECK( t, is_valid_json( sk_json ) );
    CHECK( t, sk_json.find( R"("rng_seed":)" ) != std::string::npos );
    CHECK( t, sk_json.find( R"("measured": null)" ) != std::string::npos );
    CHECK( t, sk_json.find( R"("passed": null)" ) != std::string::npos );

    learnability_probe::ProbeReport full_rep {};
    learnability_probe::P3BiasPoint pt {};
    pt.bias_na = 6.0;
    pt.silent_without_stim = true;
    full_rep.p3.sweep.push_back( pt );
    learnability_probe::ProbeConfig full_cfg {};
    full_cfg.skip_p3 = false;
    full_cfg.skip_p4 = false;
    std::ostringstream full_oss;
    learnability_probe::format_learnability_json( full_rep, full_cfg, sk_meta, full_oss );
    const std::string full_json = full_oss.str();
    CHECK( t, is_valid_json( full_json ) );
    CHECK( t, full_json.find( R"("silent_without_stim_note":"measurement_window_only; excludes no_stim_pre_window_spikes")" ) !=
                  std::string::npos );

    // 192 NB-6: populate_p6b_criteria reports FAIL (not NOT_RUN) when a learning stop-flag tripped before both completed.
    p6a_stdp_probe::P6aReport part_rep {};
    part_rep.forward.completed = true;
    part_rep.reverse.completed = false;
    part_rep.stop_flags.weight_direction_wrong = true;
    part_rep.stop_flags.weight_gap_out_of_range = true;
    part_rep.stop_flags.resp_diff_change_below_threshold = true;
    p6a_stdp_probe::populate_p6b_criteria( part_rep );
    CHECK_EQ( t, part_rep.criteria.o1_weight_direction, std::string( "FAIL" ) );
    CHECK_EQ( t, part_rep.criteria.o2_weight_gap, std::string( "FAIL" ) );
    CHECK_EQ( t, part_rep.criteria.o3_resp_diff_change, std::string( "FAIL" ) );

    // 194 N-3: exhaustive 16-combination truth table for validate_exclusive_mode_flags_4_rc.
    for ( uint32_t mask = 0u; mask < 16u; ++mask )
    {
        const bool f0 = ( mask & 1u ) != 0u;
        const bool f1 = ( mask & 2u ) != 0u;
        const bool f2 = ( mask & 4u ) != 0u;
        const bool f3 = ( mask & 8u ) != 0u;
        const uint32_t pop = ( f0 ? 1u : 0u ) + ( f1 ? 1u : 0u ) + ( f2 ? 1u : 0u ) + ( f3 ? 1u : 0u );
        const int expected = ( pop > 1u ) ? learnability_probe::kExitBadCli : 0;
        CHECK_EQ( t, p6d_random_probe::validate_exclusive_mode_flags_4_rc( f0, f1, f2, f3 ), expected );
    }
}

}  // namespace

void test_learnability_probe( TestRun& t )
{
    test_slot_guard_and_stats_math( t );
    test_warmup_window_and_delay_ring_guards( t );
    test_p4_quiet_watch_mode_action( t );
    test_probe_runs_deterministically_and_formats_json( t );
    test_synaptic_decay_invariance_and_rollback( t );
    test_axial_conductance_and_rollback_n2( t );
    test_modes_and_seed_determinism( t );
    test_extra_seeds_async_clamp_and_nan_json( t );
    test_runaway_detection_and_p3_noise_silence( t );
    test_p4_context_probe_and_controls( t );
    test_p4_context_primitives( t );
    test_p4_context_verdict_boundaries( t );
    test_p6a_layout_and_weight_direction( t );
    test_p6a_controls_bit_exact_unchanged( t );
    test_p6a_w_curr_carryover_and_e_ij_reset( t );
    test_p6a_seed_determinism_and_timeout( t );
    test_p6b_stop_conditions_safety_and_n4( t );
    test_p6b_stop_conditions_criteria_and_ref1000( t );
    test_p6b_paired_ci_and_n5_abort( t );
    test_p6b_expired_deadline_timeout( t );
    test_p6b_mid_run_timeout_and_checkpoints( t );
    test_p6c_json_and_ref1000_abort( t );
    test_p6c_seed2_and_cli_mode_flags( t );
    test_p6d_da_sign_determinism( t );
    test_p6d_da_situation_independence( t );
    test_p6d_input_parity_vs_forward( t );
    test_p6d_o4_thresholds_and_conjunction( t );
    test_p6d_json_and_cli_conflicts( t );
    test_cleanup_json_and_criteria_regressions( t );
}
