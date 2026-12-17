// SPDX-License-Identifier: MIT
// BioEngine under ThreadSanitizer (light_ai_tests_tsan): N stepper threads drive the backend through
// BioEngine::step_fused() while the main thread runs sleep cycles; a concurrent sleep caller verifies the
// Errc::Busy CAS guard; a racer thread fires request_abort() on actual Phase C entry against pending synapse
// mutations. Checks: no data race (TSan), no lost step, bit-exact abort rollback, real commit mutations.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <thread>

#include "bio_engine_test_utils.hpp"
#include "biocore/bio_engine.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    constexpr int kSteppers = 3;
    constexpr int kStepsPerThread = 40;
    constexpr int kMaxOverlapCycles = 64;
    constexpr int kPhaseCRaceRounds = 8;

    struct BusyHoldContext
    {
        std::atomic<bool> in_rebuilding { false };
        std::atomic<bool> release { false };
    };

    struct PhaseCSignalContext
    {
        std::atomic<bool> entered_commit { false };
    };

    void hook_hold_in_rebuilding( const biocore::SleepPhase ph, void* const ctx_raw ) noexcept
    {
        auto* const ctx = static_cast<BusyHoldContext*>( ctx_raw );
        if ( ctx == nullptr || ph != biocore::SleepPhase::kRebuilding )
        {
            return;
        }
        ctx->in_rebuilding.store( true, std::memory_order_release );
        while ( !ctx->release.load( std::memory_order_acquire ) )
        {
            std::this_thread::yield();
        }
    }

    void hook_signal_phase_c( const biocore::SleepPhase ph, void* const ctx_raw ) noexcept
    {
        auto* const ctx = static_cast<PhaseCSignalContext*>( ctx_raw );
        if ( ctx != nullptr && ph == biocore::SleepPhase::kCommitting )
        {
            ctx->entered_commit.store( true, std::memory_order_release );
        }
    }

    void stepper( biocore::BioEngine& engine, std::atomic<int>& ready, std::atomic<int>& done,
                  std::atomic<int>& ok_steps ) noexcept
    {
        ready.fetch_add( 1, std::memory_order_release );
        const biocore::FastStepConfig cfg {};
        for ( int i = 0; i < kStepsPerThread; ++i )
        {
            biocore::FastStepMetrics out {};
            const Status st = engine.step_fused( cfg, biocore::SensorySpikeBatch {}, out );
            ok_steps.fetch_add( st.ok() ? 1 : 0, std::memory_order_relaxed );
            static_cast<void>( engine.last_m_delta( 0u ) );
            static_cast<void>( engine.active_counts() );
            static_cast<void>( engine.last_run_logged_delta() );
            static_cast<void>( engine.active_m_total_ref( 0u ) );
            static_cast<void>( engine.last_w_hot_bytes() );
        }
        done.fetch_add( 1, std::memory_order_release );
    }

    bool same_digest( const biocore::StateDigest& a, const biocore::StateDigest& b )
    {
        return a.fnv1a_64 == b.fnv1a_64 && a.crc32c == b.crc32c && a.tick_count == b.tick_count;
    }

    void check_steps_vs_sleep( TestRun& t, const biocore::CpuNeonFp64Backend& backend, biocore::BioEngine& engine )
    {
        std::atomic<int> ready { 0 };
        std::atomic<int> done { 0 };
        std::atomic<int> ok_steps { 0 };
        std::thread th[kSteppers];
        for ( std::thread& x : th )
        {
            x = std::thread( stepper, std::ref( engine ), std::ref( ready ), std::ref( done ), std::ref( ok_steps ) );
        }
        while ( ready.load( std::memory_order_acquire ) < kSteppers )
        {
            std::this_thread::yield();
        }
        int cycles_ran = 0;
        int cycles_ok = 0;
        while ( ( cycles_ran < 3 || done.load( std::memory_order_acquire ) < kSteppers ) &&
                cycles_ran < kMaxOverlapCycles )
        {
            cycles_ok += engine.run_sleep_consolidation().ok() ? 1 : 0;
            ++cycles_ran;
        }
        for ( std::thread& x : th )
        {
            x.join();
        }
        CHECK_EQ( t, ok_steps.load(), kSteppers * kStepsPerThread );
        CHECK( t, cycles_ran >= 3 );
        CHECK_EQ( t, cycles_ok, cycles_ran );
        const uint64_t want_ticks =
                static_cast<uint64_t>( kSteppers ) * kStepsPerThread * biocore::FastStepConfig {}.fused_k;
        CHECK_EQ( t, backend.tick_count(), want_ticks );
    }

    void check_concurrent_sleep_busy( TestRun& t, biocore::BioEngine& engine )
    {
        BusyHoldContext ctx {};
        std::atomic<bool> holder_done { false };
        Status holder_st {};
        engine.set_phase_hook( &hook_hold_in_rebuilding, &ctx );
        std::thread holder( [&engine, &holder_st, &holder_done]() noexcept {
            holder_st = engine.run_sleep_consolidation();
            holder_done.store( true, std::memory_order_release );
        } );
        while ( !ctx.in_rebuilding.load( std::memory_order_acquire ) && !holder_done.load( std::memory_order_acquire ) )
        {
            std::this_thread::yield();
        }
        const bool held = ctx.in_rebuilding.load( std::memory_order_acquire );
        CHECK( t, held );
        if ( held )
        {
            const Status second_st = engine.run_sleep_consolidation();
            CHECK_EQ( t, static_cast<uint8_t>( second_st.code() ), static_cast<uint8_t>( Errc::Busy ) );
        }
        ctx.release.store( true, std::memory_order_release );
        holder.join();
        engine.set_phase_hook( nullptr, nullptr );
        CHECK( t, holder_st.ok() );
        CHECK( t, engine.last_run_logged_delta() );
    }

    void check_abort_mid_phase_b( TestRun& t, biocore::CpuNeonFp64Backend& backend, biocore::BioEngine& engine )
    {
        const std::size_t syn_idx = 63u;
        CHECK( t, backend.synapse_active( syn_idx ) );
        backend.debug_set_synapse( syn_idx, 0.001, biocore::kPruneStreakThreshold );
        biocore_test::HookContext ctx { &engine, biocore::SleepPhase::kRebuilding, 0 };
        engine.set_phase_hook( &biocore_test::hook_abort_on_phase, &ctx );
        const biocore::StateDigest before = backend.compute_state_digest();
        const Status st = engine.run_sleep_consolidation();
        CHECK_EQ( t, static_cast<uint8_t>( st.code() ), static_cast<uint8_t>( Errc::Timeout ) );
        CHECK( t, same_digest( before, backend.compute_state_digest() ) );
        CHECK( t, backend.synapse_active( syn_idx ) );
        engine.set_phase_hook( nullptr, nullptr );
        engine.clear_abort();
        // Restore syn_idx so later checks start from a clean active weight.
        backend.debug_set_synapse( syn_idx, 0.5, 0u );
    }

    void check_phase_c_round_outcome( TestRun& t, const biocore::CpuNeonFp64Backend& backend,
                                      const biocore::BioEngine& engine, const Status& st,
                                      const biocore::StateDigest& before, const std::size_t syn_idx )
    {
        const biocore::StateDigest after = backend.compute_state_digest();
        if ( !st.ok() )
        {
            CHECK_EQ( t, static_cast<uint8_t>( st.code() ), static_cast<uint8_t>( Errc::Timeout ) );
            CHECK( t, same_digest( before, after ) );
            CHECK( t, backend.synapse_active( syn_idx ) );
            CHECK( t, !engine.last_run_logged_delta() );
            return;
        }
        CHECK( t, !same_digest( before, after ) );
        CHECK( t, !backend.synapse_active( syn_idx ) );
        CHECK( t, engine.last_run_logged_delta() );
    }

    void check_abort_race_phase_c( TestRun& t, biocore::CpuNeonFp64Backend& backend, biocore::BioEngine& engine )
    {
        int commit_hits = 0;
        for ( int round = 0; round < kPhaseCRaceRounds; ++round )
        {
            const std::size_t syn_idx = static_cast<std::size_t>( round );
            CHECK( t, backend.synapse_active( syn_idx ) );
            backend.debug_set_synapse( syn_idx, 0.001, biocore::kPruneStreakThreshold );
            const biocore::StateDigest before = backend.compute_state_digest();
            PhaseCSignalContext ctx {};
            std::atomic<bool> cycle_done { false };
            engine.set_phase_hook( &hook_signal_phase_c, &ctx );
            std::thread racer( [&engine, &ctx, &cycle_done]() noexcept {
                while ( !ctx.entered_commit.load( std::memory_order_acquire ) &&
                        !cycle_done.load( std::memory_order_acquire ) )
                {
                    std::this_thread::yield();
                }
                engine.request_abort();
            } );
            const Status st = engine.run_sleep_consolidation();
            cycle_done.store( true, std::memory_order_release );
            racer.join();
            commit_hits += ctx.entered_commit.load( std::memory_order_acquire ) ? 1 : 0;
            check_phase_c_round_outcome( t, backend, engine, st, before, syn_idx );
            CHECK( t, engine.abort_requested() );
            engine.clear_abort();
        }
        engine.set_phase_hook( nullptr, nullptr );
        CHECK_EQ( t, commit_hits, kPhaseCRaceRounds );
    }
}  // namespace

void test_bio_engine_threads( TestRun& t )
{
    biocore::CpuNeonFp64Backend backend {};
    CHECK( t, backend.init( { 16u, 48u, 64u, 10u, nullptr } ).ok() );
    biocore::BioEngine engine {};
    CHECK( t, engine.init( backend, 32u, 96u, 64u ).ok() );
    check_steps_vs_sleep( t, backend, engine );
    check_concurrent_sleep_busy( t, engine );
    check_abort_mid_phase_b( t, backend, engine );
    check_abort_race_phase_c( t, backend, engine );
}
