// SPDX-License-Identifier: MIT
// tests/test_ewc_sleep_guard.cpp
// Unit and TSan concurrency tests for biocore::ewc_sleep_guard (Conditional Phase 4-7 Backlog).

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>

#include "biocore/ewc_sleep_guard.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    void check_default_disabled_noop( TestRun& t )
    {
        const biocore::EwcSleepGuardConfig cfg {};
        CHECK( t, !cfg.enabled );

        std::array<uint8_t, 4> importance = { 10u, 20u, 30u, 40u };
        const std::array<uint8_t, 4> expected_imp = importance;
        const std::array<float, 4> grad_sq = { 1.0f, 2.0f, 0.5f, 4.0f };
        uint32_t sat_count = 99u;

        const Status up_st =
            biocore::update_ewc_importance_sample( cfg, importance.data(), 4u, grad_sq.data(), sat_count );
        CHECK( t, up_st.ok() );
        CHECK_EQ( t, sat_count, 0u );
        for ( uint32_t i = 0u; i < 4u; ++i )
        {
            CHECK_EQ( t, importance[i], expected_imp[i] );
        }

        const std::array<float, 4> raw_dw = { 0.5f, -0.25f, 1.25f, -2.0f };
        std::array<float, 4> out_dw = { 0.0f, 0.0f, 0.0f, 0.0f };
        biocore::EwcDampStats stats {};
        const Status damp_st = biocore::damp_sleep_delta_w(
            cfg, true, importance.data(), 4u, raw_dw.data(), out_dw.data(), stats );
        CHECK( t, damp_st.ok() );
        CHECK( t, !stats.guard_active );
        CHECK_EQ( t, stats.processed_count, 4u );
        CHECK_EQ( t, stats.damped_count, 0u );
        CHECK_EQ( t, stats.budget_bytes, 4u );
        for ( uint32_t i = 0u; i < 4u; ++i )
        {
            CHECK_EQ( t, out_dw[i], raw_dw[i] );
        }
    }

    void check_sleep_damping_and_awake_passthrough( TestRun& t )
    {
        biocore::EwcSleepGuardConfig cfg {};
        cfg.enabled = true;
        cfg.lambda_strength = 4.0;
        cfg.importance_decay = 0.5;
        cfg.max_damping_ratio = 0.80;

        std::array<uint8_t, 4> importance = { 0u, 0u, 0u, 0u };
        const std::array<float, 4> grad_sq = { 0.0f, 0.25f, 1.0f, 10.0f };
        uint32_t sat_count = 0u;

        const Status up_st =
            biocore::update_ewc_importance_sample( cfg, importance.data(), 4u, grad_sq.data(), sat_count );
        CHECK( t, up_st.ok() );
        CHECK_EQ( t, importance[0], 0u );
        CHECK( t, importance[1] > 0u );
        CHECK( t, importance[2] > importance[1] );
        CHECK_EQ( t, importance[3], importance[2] );
        CHECK_EQ( t, sat_count, 0u );

        // Second pass with high grad_sq drives saturation cleanly to 255.
        std::array<uint8_t, 2> high_imp = { 255u, 255u };
        const std::array<float, 2> high_grad = { 2.0f, 5.0f };
        uint32_t high_sat = 0u;
        CHECK( t, biocore::update_ewc_importance_sample( cfg, high_imp.data(), 2u, high_grad.data(), high_sat ).ok() );
        CHECK_EQ( t, high_sat, 2u );
        CHECK_EQ( t, high_imp[0], 255u );

        // Awake phase (in_sleep_consolidation == false): verbatim passthrough even when enabled.
        const std::array<float, 4> raw_dw = { 1.0f, -1.0f, 2.0f, -2.0f };
        std::array<float, 4> out_awake = { 0.0f, 0.0f, 0.0f, 0.0f };
        biocore::EwcDampStats awake_stats {};
        CHECK( t, biocore::damp_sleep_delta_w(
                      cfg, false, importance.data(), 4u, raw_dw.data(), out_awake.data(), awake_stats )
                      .ok() );
        CHECK( t, !awake_stats.guard_active );
        CHECK_EQ( t, awake_stats.damped_count, 0u );
        for ( uint32_t i = 0u; i < 4u; ++i )
        {
            CHECK_EQ( t, out_awake[i], raw_dw[i] );
        }

        // Sleep consolidation: non-zero importance damps |delta_w| strictly within max_damping_ratio.
        std::array<float, 4> out_sleep = { 0.0f, 0.0f, 0.0f, 0.0f };
        biocore::EwcDampStats sleep_stats {};
        CHECK( t, biocore::damp_sleep_delta_w(
                      cfg, true, importance.data(), 4u, raw_dw.data(), out_sleep.data(), sleep_stats )
                      .ok() );
        CHECK( t, sleep_stats.guard_active );
        CHECK_EQ( t, sleep_stats.processed_count, 4u );
        CHECK_EQ( t, sleep_stats.damped_count, 3u );
        CHECK( t, sleep_stats.max_damping_applied > 0.0 );
        CHECK( t, sleep_stats.max_damping_applied <= cfg.max_damping_ratio );
        CHECK_EQ( t, out_sleep[0], raw_dw[0] );
        CHECK( t, std::fabs( out_sleep[1] ) < std::fabs( raw_dw[1] ) );
        CHECK( t, std::fabs( out_sleep[2] ) < std::fabs( raw_dw[2] ) );
        CHECK( t, ( out_sleep[1] < 0.0f ) && ( out_sleep[2] > 0.0f ) );
    }

    void check_fail_closed_and_budget_limits( TestRun& t )
    {
        biocore::EwcSleepGuardConfig cfg {};
        cfg.enabled = true;

        // 2 MiB budget boundary.
        CHECK( t, biocore::validate_ewc_sleep_config( cfg, biocore::kEwcMaxBudgetBytes ).ok() );
        CHECK( t, !biocore::validate_ewc_sleep_config( cfg, biocore::kEwcMaxBudgetBytes + 1u ).ok() );
        CHECK( t, !biocore::validate_ewc_sleep_config( cfg, 0u ).ok() );

        biocore::EwcSleepGuardConfig bad_cfg = cfg;
        bad_cfg.max_protected_synapses = biocore::kEwcMaxBudgetBytes + 1u;
        CHECK( t, !biocore::validate_ewc_sleep_config( bad_cfg, 16u ).ok() );

        bad_cfg = cfg;
        bad_cfg.lambda_strength = std::numeric_limits<double>::quiet_NaN();
        CHECK( t, !biocore::validate_ewc_sleep_config( bad_cfg, 16u ).ok() );

        bad_cfg = cfg;
        bad_cfg.importance_decay = 1.0;
        CHECK( t, !biocore::validate_ewc_sleep_config( bad_cfg, 16u ).ok() );

        bad_cfg = cfg;
        bad_cfg.max_damping_ratio = 0.99;
        CHECK( t, !biocore::validate_ewc_sleep_config( bad_cfg, 16u ).ok() );

        // Fail-closed without mutating importance on NaN/Inf/negative grad_sq.
        std::array<uint8_t, 3> imp = { 11u, 22u, 33u };
        const std::array<float, 3> bad_grad_nan = { 0.5f, std::numeric_limits<float>::quiet_NaN(), 0.2f };
        const std::array<float, 3> bad_grad_neg = { 0.5f, -0.01f, 0.2f };
        uint32_t sat = 7u;
        CHECK( t, !biocore::update_ewc_importance_sample( cfg, imp.data(), 3u, bad_grad_nan.data(), sat ).ok() );
        CHECK( t, !biocore::update_ewc_importance_sample( cfg, imp.data(), 3u, bad_grad_neg.data(), sat ).ok() );
        CHECK_EQ( t, imp[0], 11u );
        CHECK_EQ( t, imp[1], 22u );
        CHECK_EQ( t, imp[2], 33u );
        CHECK_EQ( t, sat, 7u );

        // Fail-closed without mutating output on Inf raw_delta_w or null pointers.
        const std::array<float, 3> bad_dw = { 0.1f, std::numeric_limits<float>::infinity(), 0.3f };
        std::array<float, 3> out_dw = { 9.0f, 8.0f, 7.0f };
        biocore::EwcDampStats stats {};
        stats.processed_count = 42u;
        CHECK( t, !biocore::damp_sleep_delta_w( cfg, true, imp.data(), 3u, bad_dw.data(), out_dw.data(), stats ).ok() );
        CHECK( t, !biocore::damp_sleep_delta_w( cfg, true, nullptr, 3u, bad_dw.data(), out_dw.data(), stats ).ok() );
        CHECK_EQ( t, out_dw[0], 9.0f );
        CHECK_EQ( t, stats.processed_count, 42u );
    }

    void check_concurrent_stateless_reads( TestRun& t )
    {
        biocore::EwcSleepGuardConfig cfg {};
        cfg.enabled = true;
        cfg.lambda_strength = 6.0;
        cfg.max_damping_ratio = 0.85;

        const std::array<uint8_t, 8> shared_imp = { 0u, 32u, 64u, 96u, 128u, 160u, 200u, 255u };
        const std::array<float, 8> shared_dw = { 1.0f, -1.0f, 0.5f, -0.5f, 2.0f, -2.0f, 0.25f, -0.25f };
        std::atomic<uint32_t> ok_threads { 0u };

        auto worker = [&]() {
            std::array<float, 8> local_out {};
            biocore::EwcDampStats local_stats {};
            bool all_ok = true;
            for ( uint32_t iter = 0u; iter < 200u; ++iter )
            {
                const Status st = biocore::damp_sleep_delta_w(
                    cfg, true, shared_imp.data(), 8u, shared_dw.data(), local_out.data(), local_stats );
                if ( !st.ok() || !local_stats.guard_active || ( local_stats.damped_count != 7u ) )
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

void test_ewc_sleep_guard( TestRun& t )
{
    check_default_disabled_noop( t );
    check_sleep_damping_and_awake_passthrough( t );
    check_fail_closed_and_budget_limits( t );
    check_concurrent_stateless_reads( t );
}
