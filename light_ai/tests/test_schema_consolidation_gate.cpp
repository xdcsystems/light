// SPDX-License-Identifier: MIT
// tests/test_schema_consolidation_gate.cpp
// Unit and TSan concurrency tests for biocore::schema_consolidation_gate (Conditional Phase 4-7 Backlog).

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>

#include "biocore/schema_consolidation_gate.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    void check_default_disabled_and_similarity( TestRun& t )
    {
        const biocore::SchemaConsolidationConfig cfg {};
        CHECK( t, !cfg.enabled );

        biocore::SchemaEpisodeContext ctx {};
        ctx.episode_sdr = { 0x00FFuLL, 0x0000uLL, 0x0000uLL, 0x0000uLL };
        ctx.schema_sdr = { 0x00FFuLL, 0x0000uLL, 0x0000uLL, 0x0000uLL };
        ctx.base_consolidation_rate = 0.25;
        ctx.da_stdp_gate_active = 0u;
        ctx.in_sleep_phase = true;
        ctx.seizure_detected = false;

        biocore::SchemaConsolidationDecision dec {};
        CHECK( t, biocore::evaluate_schema_consolidation( cfg, ctx, dec ).ok() );
        CHECK( t, std::fabs( dec.jaccard - 1.0 ) < 1e-12 );
        CHECK( t, std::fabs( dec.cosine - 1.0 ) < 1e-12 );
        CHECK( t, std::fabs( dec.boost_factor - 1.0 ) < 1e-12 );
        CHECK( t, std::fabs( dec.effective_rate - 0.25 ) < 1e-12 );
        CHECK( t, !dec.boost_applied );
        CHECK( t, !dec.blocked_by_safety );

        // Partial overlap: episode has 4 bits (0x0F), schema has 4 bits (0x3C) -> inter=2, union=6.
        const std::array<uint64_t, 4> ep = { 0x0FuLL, 0uLL, 0uLL, 0uLL };
        const std::array<uint64_t, 4> sc = { 0x3CuLL, 0uLL, 0uLL, 0uLL };
        double jac = 0.0;
        double cos_sim = 0.0;
        CHECK( t, biocore::compute_sdr256_similarity( ep, sc, jac, cos_sim ).ok() );
        CHECK( t, std::fabs( jac - ( 2.0 / 6.0 ) ) < 1e-12 );
        CHECK( t, std::fabs( cos_sim - ( 2.0 / 4.0 ) ) < 1e-12 );
    }

    void check_bounded_boost_and_safety_gating( TestRun& t )
    {
        biocore::SchemaConsolidationConfig cfg {};
        cfg.enabled = true;
        cfg.min_consistency_threshold = 0.50;
        cfg.max_boost = 2.0;

        biocore::SchemaEpisodeContext ctx {};
        ctx.episode_sdr = { 0x00FFuLL, 0x0F0FuLL, 0uLL, 0uLL };
        ctx.schema_sdr = { 0x00FFuLL, 0x0F0FuLL, 0uLL, 0uLL };
        ctx.base_consolidation_rate = 0.50;
        ctx.da_stdp_gate_active = 0u;
        ctx.in_sleep_phase = true;
        ctx.seizure_detected = false;

        // Perfect match during sleep -> bounded 2.0x boost.
        biocore::SchemaConsolidationDecision dec {};
        CHECK( t, biocore::evaluate_schema_consolidation( cfg, ctx, dec ).ok() );
        CHECK( t, dec.boost_applied );
        CHECK( t, !dec.blocked_by_safety );
        CHECK( t, std::fabs( dec.boost_factor - 2.0 ) < 1e-12 );
        CHECK( t, std::fabs( dec.effective_rate - 1.0 ) < 1e-12 );

        // Awake with da_stdp_gate_active == 0 -> allowed.
        ctx.in_sleep_phase = false;
        ctx.da_stdp_gate_active = 0u;
        biocore::SchemaConsolidationDecision awake_ok {};
        CHECK( t, biocore::evaluate_schema_consolidation( cfg, ctx, awake_ok ).ok() );
        CHECK( t, awake_ok.boost_applied );
        CHECK( t, !awake_ok.blocked_by_safety );

        // Awake with da_stdp_gate_active != 0 -> blocked by safety (1.0x).
        ctx.da_stdp_gate_active = 1u;
        biocore::SchemaConsolidationDecision awake_blocked {};
        CHECK( t, biocore::evaluate_schema_consolidation( cfg, ctx, awake_blocked ).ok() );
        CHECK( t, !awake_blocked.boost_applied );
        CHECK( t, awake_blocked.blocked_by_safety );
        CHECK( t, std::fabs( awake_blocked.boost_factor - 1.0 ) < 1e-12 );

        // Seizure detected -> strictly blocked even during sleep.
        ctx.in_sleep_phase = true;
        ctx.da_stdp_gate_active = 0u;
        ctx.seizure_detected = true;
        biocore::SchemaConsolidationDecision seizure_blocked {};
        CHECK( t, biocore::evaluate_schema_consolidation( cfg, ctx, seizure_blocked ).ok() );
        CHECK( t, !seizure_blocked.boost_applied );
        CHECK( t, seizure_blocked.blocked_by_safety );
        CHECK( t, std::fabs( seizure_blocked.boost_factor - 1.0 ) < 1e-12 );

        // Below consistency threshold -> no boost, not safety-blocked.
        ctx.seizure_detected = false;
        ctx.episode_sdr = { 0x000FuLL, 0uLL, 0uLL, 0uLL };
        ctx.schema_sdr = { 0xFF00uLL, 0uLL, 0uLL, 0uLL };
        biocore::SchemaConsolidationDecision low_sim {};
        CHECK( t, biocore::evaluate_schema_consolidation( cfg, ctx, low_sim ).ok() );
        CHECK( t, !low_sim.boost_applied );
        CHECK( t, !low_sim.blocked_by_safety );
        CHECK( t, std::fabs( low_sim.boost_factor - 1.0 ) < 1e-12 );
    }

    void check_fail_closed_validation( TestRun& t )
    {
        biocore::SchemaConsolidationConfig bad_cfg {};
        bad_cfg.enabled = true;
        bad_cfg.max_boost = 2.5;
        CHECK( t, !biocore::validate_schema_config( bad_cfg ).ok() );

        bad_cfg.max_boost = 0.5;
        CHECK( t, !biocore::validate_schema_config( bad_cfg ).ok() );

        bad_cfg.max_boost = 1.5;
        bad_cfg.min_consistency_threshold = 0.0;
        CHECK( t, !biocore::validate_schema_config( bad_cfg ).ok() );

        bad_cfg.min_consistency_threshold = std::numeric_limits<double>::quiet_NaN();
        CHECK( t, !biocore::validate_schema_config( bad_cfg ).ok() );

        // Fail-closed without mutating out_decision on empty SDR or non-finite rate.
        biocore::SchemaConsolidationConfig good_cfg {};
        good_cfg.enabled = true;
        biocore::SchemaEpisodeContext empty_ctx {};
        empty_ctx.episode_sdr = { 0uLL, 0uLL, 0uLL, 0uLL };
        empty_ctx.schema_sdr = { 0x01uLL, 0uLL, 0uLL, 0uLL };
        empty_ctx.base_consolidation_rate = 1.0;

        biocore::SchemaConsolidationDecision sentinel {};
        sentinel.boost_factor = 1.75;
        CHECK( t, !biocore::evaluate_schema_consolidation( good_cfg, empty_ctx, sentinel ).ok() );
        CHECK( t, std::fabs( sentinel.boost_factor - 1.75 ) < 1e-12 );

        empty_ctx.episode_sdr = { 0x01uLL, 0uLL, 0uLL, 0uLL };
        empty_ctx.base_consolidation_rate = std::numeric_limits<double>::infinity();
        CHECK( t, !biocore::evaluate_schema_consolidation( good_cfg, empty_ctx, sentinel ).ok() );
        CHECK( t, std::fabs( sentinel.boost_factor - 1.75 ) < 1e-12 );
    }

    void check_concurrent_evaluations( TestRun& t )
    {
        biocore::SchemaConsolidationConfig cfg {};
        cfg.enabled = true;
        cfg.min_consistency_threshold = 0.40;
        cfg.max_boost = 1.80;

        biocore::SchemaEpisodeContext shared_ctx {};
        shared_ctx.episode_sdr = { 0x00FFuLL, 0x00FFuLL, 0uLL, 0uLL };
        shared_ctx.schema_sdr = { 0x00FFuLL, 0x000FuLL, 0uLL, 0uLL };
        shared_ctx.base_consolidation_rate = 0.5;
        shared_ctx.da_stdp_gate_active = 0u;
        shared_ctx.in_sleep_phase = true;
        shared_ctx.seizure_detected = false;

        std::atomic<uint32_t> ok_threads { 0u };
        auto worker = [&]() {
            biocore::SchemaConsolidationDecision local_dec {};
            bool all_ok = true;
            for ( uint32_t iter = 0u; iter < 200u; ++iter )
            {
                const Status st = biocore::evaluate_schema_consolidation( cfg, shared_ctx, local_dec );
                if ( !st.ok() || !local_dec.boost_applied || ( local_dec.boost_factor > 1.80 ) )
                {
                    all_ok = false;
                }
            }
            if ( all_ok )
            {
                ok_threads.fetch_add( 1u, std::memory_order_relaxed );
            }
        };

        std::thread t0( worker );
        std::thread t1( worker );
        std::thread t2( worker );
        std::thread t3( worker );
        t0.join();
        t1.join();
        t2.join();
        t3.join();

        CHECK_EQ( t, ok_threads.load( std::memory_order_relaxed ), 4u );
    }
}  // namespace

void test_schema_consolidation_gate( TestRun& t )
{
    check_default_disabled_and_similarity( t );
    check_bounded_boost_and_safety_gating( t );
    check_fail_closed_validation( t );
    check_concurrent_evaluations( t );
}
