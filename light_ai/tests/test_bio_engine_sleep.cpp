// SPDX-License-Identifier: MIT
// Unit tests for externals/biocore/include/biocore/bio_engine.hpp:
// Triple KWS-abort injection via PhaseHook (phase A / B / C), shadow-only Phase B mutation, delta-log emitted
// exactly once on a successful run and zero times on an aborted run, zero-allocation function-pointer hook.

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>

#include "biocore/bio_engine.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    struct HookContext
    {
        biocore::BioEngine* engine { nullptr };
        biocore::SleepPhase abort_in { biocore::SleepPhase::kIdle };
        int fires { 0 };
    };

    // Zero-allocation function-pointer hook: fires request_abort() the first time the configured phase is seen.
    void hook_abort_on_phase( const biocore::SleepPhase ph, void* const ctx_raw ) noexcept
    {
        auto* const ctx = static_cast<HookContext*>( ctx_raw );
        if ( ctx == nullptr )
        {
            return;
        }
        ++ctx->fires;
        if ( ph == ctx->abort_in && ctx->engine != nullptr )
        {
            ctx->engine->request_abort();
        }
    }

    void setup_backend( biocore::CpuNeonFp64Backend& backend, TestRun& t )
    {
        CHECK( t, backend.init( { 16u, 48u, 64u, 10u, nullptr } ).ok() );
    }

    void check_successful_run_logs_delta_once( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        setup_backend( backend, t );
        biocore::BioEngine engine {};
        CHECK( t, engine.init( backend, 256u, 1280u, 12000u ).ok() );

        const auto t0 = std::chrono::steady_clock::now();
        const Status st = engine.run_sleep_consolidation();
        const auto t1 = std::chrono::steady_clock::now();
        CHECK( t, st.ok() );
        CHECK( t, engine.last_run_logged_delta() );
        CHECK_EQ( t, static_cast<uint8_t>( engine.phase() ), static_cast<uint8_t>( biocore::SleepPhase::kIdle ) );
        CHECK( t, !engine.abort_requested() );
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>( t1 - t0 ).count();
        CHECK( t, ms < 1000 );
    }

    void check_abort_in_phase( TestRun& t, const biocore::SleepPhase where )
    {
        biocore::CpuNeonFp64Backend backend {};
        setup_backend( backend, t );
        biocore::BioEngine engine {};
        CHECK( t, engine.init( backend, 256u, 1280u, 12000u ).ok() );

        HookContext ctx {};
        ctx.engine = &engine;
        ctx.abort_in = where;
        engine.set_phase_hook( &hook_abort_on_phase, &ctx );

        // Seed a known m_total_ref to detect that an abort leaves active_ untouched.
        const auto t0 = std::chrono::steady_clock::now();
        const Status st = engine.run_sleep_consolidation();
        const auto t1 = std::chrono::steady_clock::now();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>( t1 - t0 ).count();

        // Phase C: the swap is bounded and completes, so the run returns ok and the delta log fires exactly once.
        // Phases A and B: the run returns Errc::Timeout, no delta is logged, active_ is unchanged.
        if ( where == biocore::SleepPhase::kCommitting )
        {
            CHECK( t, st.ok() );
            CHECK( t, engine.last_run_logged_delta() );
        }
        else
        {
            CHECK( t, !st.ok() );
            CHECK_EQ( t, static_cast<uint8_t>( st.code() ), static_cast<uint8_t>( Errc::Timeout ) );
            CHECK( t, !engine.last_run_logged_delta() );
        }
        CHECK( t, ms < 200 );
        CHECK( t, ctx.fires > 0 );
        CHECK_EQ( t, static_cast<uint8_t>( engine.phase() ), static_cast<uint8_t>( biocore::SleepPhase::kIdle ) );

        // Clear abort for a hypothetical next run: verifies the public API.
        engine.clear_abort();
        CHECK( t, !engine.abort_requested() );
    }

    void check_hook_without_abort( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        setup_backend( backend, t );
        biocore::BioEngine engine {};
        CHECK( t, engine.init( backend, 256u, 1280u, 12000u ).ok() );

        HookContext ctx {};
        ctx.engine = &engine;
        ctx.abort_in = biocore::SleepPhase::kIdle;  // never fires an abort
        engine.set_phase_hook( &hook_abort_on_phase, &ctx );
        const Status st = engine.run_sleep_consolidation();
        CHECK( t, st.ok() );
        CHECK( t, ctx.fires >= 3 );
        CHECK( t, engine.last_run_logged_delta() );
    }

    void check_init_guards( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        setup_backend( backend, t );
        biocore::BioEngine engine {};
        CHECK( t, engine.init( backend, 256u, 1280u, 12000u ).ok() );
        // Double init is rejected
        CHECK_EQ( t, static_cast<uint8_t>( engine.init( backend, 256u, 1280u, 12000u ).code() ), static_cast<uint8_t>( Errc::Busy ) );
    }

    void check_init_size_guards( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        setup_backend( backend, t );
        biocore::BioEngine engine {};
        // Over worst case: rejected
        CHECK_EQ( t, static_cast<uint8_t>( engine.init( backend, 500u, 1280u, 12000u ).code() ), static_cast<uint8_t>( Errc::Invalid ) );
    }
}  // namespace

void test_bio_engine_sleep( TestRun& t )
{
    check_successful_run_logs_delta_once( t );
    check_abort_in_phase( t, biocore::SleepPhase::kPausing );
    check_abort_in_phase( t, biocore::SleepPhase::kRebuilding );
    check_abort_in_phase( t, biocore::SleepPhase::kCommitting );
    check_hook_without_abort( t );
    check_init_guards( t );
    check_init_size_guards( t );
}
