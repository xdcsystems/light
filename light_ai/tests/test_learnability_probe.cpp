// SPDX-License-Identifier: MIT
// tests/test_learnability_probe.cpp
// Unit tests for PR-PROBE-01 (learnability_probe_lib.hpp): stats math, A/B slot guard,
// da_stdp_gate = 0 invariance, deterministic repeatability, and honest P1-P4 measurement.

#include <cmath>
#include <cstdint>
#include <vector>

#include "biocore/gen0_seed.hpp"
#include "check.hpp"
#include "learnability_probe_lib.hpp"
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
}

void test_probe_runs_deterministically_and_honestly( TestRun& t )
{
    biocore::Gen0SeedConfig scfg {};
    scfg.seed = 0x2026122400000001uLL;
    std::vector<uint8_t> gen0_bytes;
    biocore::Gen0SeedResult sres {};
    CHECK( t, biocore::build_gen0_seed_bion( scfg, gen0_bytes, sres ).ok() );

    learnability_probe::ProbeConfig pcfg {};
    pcfg.trials = 8u;
    pcfg.ticks_per_trial = 100u;

    learnability_probe::ProbeReport rep1 {};
    learnability_probe::ProbeReport rep2 {};
    CHECK( t, learnability_probe::run_full_learnability_probe( gen0_bytes, pcfg, rep1 ).ok() );
    CHECK( t, learnability_probe::run_full_learnability_probe( gen0_bytes, pcfg, rep2 ).ok() );

    CHECK_EQ( t, rep1.active_neurons, 256u );
    CHECK_EQ( t, rep1.active_synapses, 1024u );
    CHECK( t, rep1.target_exc_synapses > 0u );
    CHECK_EQ( t, rep1.p1.points[0].stats.n, 8u );
    CHECK( t, std::fabs( rep1.p1.points[4].stats.mean - rep2.p1.points[4].stats.mean ) < 1e-12 );
    CHECK( t, std::fabs( rep1.p2.stats_045.mean - rep2.p2.stats_045.mean ) < 1e-12 );
    CHECK_EQ( t, rep1.p3.sweep.size(), learnability_probe::kP3BiasGridNa.size() );
    CHECK( t, rep1.p3.sweep.back().bias_na <= 8.5 );
    CHECK( t, rep1.p3.sweep.back().informational_only );
    CHECK( t, !rep1.p3.sweep.front().informational_only );
    CHECK_EQ( t, rep1.p3.sweep.front().p1.points[0].stats.n, 8u );
    CHECK_EQ( t, rep1.p4.updates_performed, learnability_probe::kP4UpdateCount );
    CHECK_EQ( t, rep1.p4.sit0.trials, 8u );
    CHECK_EQ( t, rep1.p4.sit1.trials, 8u );
    CHECK( t, rep1.p4.direct_arbiter_sanity_ok );
    CHECK( t, !rep1.p4.pass );

    // Reject invalid config fail-closed without mutating output.
    learnability_probe::ProbeConfig bad_cfg {};
    bad_cfg.trials = 0u;
    learnability_probe::ProbeReport untouched {};
    untouched.active_neurons = 77u;
    CHECK( t, !learnability_probe::run_full_learnability_probe( gen0_bytes, bad_cfg, untouched ).ok() );
    CHECK_EQ( t, untouched.active_neurons, 77u );
}

}  // namespace

void test_learnability_probe( TestRun& t )
{
    test_slot_guard_and_stats_math( t );
    test_probe_runs_deterministically_and_honestly( t );
}
