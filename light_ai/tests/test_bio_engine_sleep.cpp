// SPDX-License-Identifier: MIT
// Unit tests for externals/biocore/include/biocore/bio_engine.hpp:
// KWS-abort injection via PhaseHook in Phase A / B / C with a bit-exact backend state digest (zero backend mutation),
// fail-closed Phase A on injected drift and NaN, pruning that respects FLAG_STRUCTURAL_LOCK and reaches the backend,
// sprouting on the next cycle, 384N neurogenesis against the exact integer L2 hot-set budget, init() validation.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "bio_engine_test_utils.hpp"
#include "biocore/aosoa16_layout.hpp"
#include "biocore/basal_ganglia.hpp"
#include "biocore/bio_engine.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    using biocore_test::HookContext;

    constexpr uint16_t kNeurons = 256u;
    constexpr uint16_t kCpn = 3u;
    constexpr uint16_t kSynapses = 4096u;
    constexpr uint16_t kGrowN = 384u;

    bool init_pair( biocore::CpuNeonFp64Backend& backend, biocore::BioEngine& engine )
    {
        const bool b = backend.init( { kNeurons, static_cast<uint16_t>( kNeurons * kCpn ), kSynapses, 10u, nullptr } ).ok();
        return b && engine.init( backend, kGrowN, static_cast<uint16_t>( kGrowN * kCpn ), kSynapses ).ok();
    }

    bool same_digest( const biocore::StateDigest& a, const biocore::StateDigest& b )
    {
        return a.fnv1a_64 == b.fnv1a_64 && a.crc32c == b.crc32c && a.tick_count == b.tick_count;
    }

    void check_successful_run( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        biocore::BioEngine engine {};
        CHECK( t, init_pair( backend, engine ) );
        CHECK( t, backend.motor_slice_locked() );
        const Status st = engine.run_sleep_consolidation();
        CHECK( t, st.ok() );
        CHECK( t, engine.last_run_logged_delta() );
        CHECK( t, engine.phase() == biocore::SleepPhase::kIdle );
        const biocore::BioEngineCounts c = engine.active_counts();
        CHECK_EQ( t, c.neurons, kGrowN );
        CHECK_EQ( t, c.comps, static_cast<uint16_t>( kGrowN * kCpn ) );
        CHECK_EQ( t, c.comps % c.neurons, 0 );
        CHECK_EQ( t, c.active_synapses, static_cast<uint32_t>( kSynapses ) );
        // Canonical AoSoA-16 L2 working set of the grown 384N configuration.
        const biocore::BucketSpec bucket { kGrowN, kCpn };
        const biocore::LayoutBudgetResult want =
                biocore::compute_l2_budget( &bucket, 1u, kSynapses, backend.delay_ring_depth() );
        CHECK_EQ( t, engine.last_w_hot_bytes(), static_cast<uint64_t>( want.w_hot_bytes ) );
        CHECK( t, engine.last_w_hot_bytes() <= biocore::kL2HotBudgetBytes );
        // Neurogenesis rebases the reference by the rest mass of the 384 new compartments only.
        const double base = backend.get_m_total_ref_mol( 0u );
        CHECK_NEAR( t, engine.active_m_total_ref( 0u ), base * ( 1152.0 / 768.0 ), base * 1e-12 );
    }

    void check_abort_in_phase( TestRun& t, const biocore::SleepPhase ph )
    {
        biocore::CpuNeonFp64Backend backend {};
        biocore::BioEngine engine {};
        CHECK( t, init_pair( backend, engine ) );
        HookContext ctx { &engine, ph, 0 };
        engine.set_phase_hook( &biocore_test::hook_abort_on_phase, &ctx );
        const biocore::StateDigest before = backend.compute_state_digest();
        const Status st = engine.run_sleep_consolidation();
        CHECK_EQ( t, static_cast<uint8_t>( st.code() ), static_cast<uint8_t>( Errc::Timeout ) );
        CHECK( t, same_digest( before, backend.compute_state_digest() ) );
        CHECK( t, !engine.last_run_logged_delta() );
        CHECK_EQ( t, engine.active_counts().neurons, kNeurons );
        CHECK( t, engine.phase() == biocore::SleepPhase::kIdle );
        // The engine never clears the wake signal itself: a second run still aborts until the caller clears it.
        CHECK( t, engine.abort_requested() );
        engine.set_phase_hook( nullptr, nullptr );
        CHECK_EQ( t, static_cast<uint8_t>( engine.run_sleep_consolidation().code() ), static_cast<uint8_t>( Errc::Timeout ) );
        engine.clear_abort();
        CHECK( t, engine.run_sleep_consolidation().ok() );
    }

    void check_phase_a_fails_closed( TestRun& t, const double delta_mol )
    {
        biocore::CpuNeonFp64Backend backend {};
        biocore::BioEngine engine {};
        CHECK( t, init_pair( backend, engine ) );
        backend.debug_perturb_ion( 0u, 0u, delta_mol );
        const biocore::StateDigest before = backend.compute_state_digest();
        const Status st = engine.run_sleep_consolidation();
        CHECK_EQ( t, static_cast<uint8_t>( st.code() ), static_cast<uint8_t>( Errc::Invalid ) );
        CHECK( t, same_digest( before, backend.compute_state_digest() ) );
        CHECK( t, !engine.last_run_logged_delta() );
    }

    void check_drift_and_nan( TestRun& t )
    {
        biocore::CpuNeonFp64Backend probe {};
        CHECK( t, probe.init( { kNeurons, static_cast<uint16_t>( kNeurons * kCpn ), kSynapses, 10u, nullptr } ).ok() );
        // Relative drift 1e-6 >> 1e-9.
        check_phase_a_fails_closed( t, probe.get_m_total_ref_mol( 0u ) * 1e-6 );
        check_phase_a_fails_closed( t, std::numeric_limits<double>::quiet_NaN() );
        check_phase_a_fails_closed( t, std::numeric_limits<double>::infinity() );
        const double ref[biocore::kIonCount] = { std::numeric_limits<double>::quiet_NaN(), 1.0, 1.0, 1.0 };
        biocore::IonMolarPool pool {};
        for ( uint32_t i = 0u; i < biocore::kIonCount; ++i )
        {
            pool.intra_mol[i] = 0.5;
            pool.extra_mol[i] = 0.5;
        }
        CHECK( t, std::isinf( biocore::compute_ion_drift_max( &pool, 1u, ref ) ) );
        CHECK( t, std::isinf( biocore::compute_ion_drift_max( nullptr, 0u, nullptr ) ) );
    }

    std::size_t find_synapse( const biocore::CpuNeonFp64Backend& backend, const bool locked )
    {
        const auto& lock = backend.syn_structural_lock_view();
        for ( std::size_t s = 0u; s < backend.active_synapses(); ++s )
        {
            const bool bit = ( ( lock[s >> 6u] >> ( s & 63u ) ) & 1uLL ) != 0uLL;
            if ( bit == locked )
            {
                return s;
            }
        }
        return backend.active_synapses();
    }

    void check_prune_lock_and_sprout( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        biocore::BioEngine engine {};
        CHECK( t, init_pair( backend, engine ) );
        const std::size_t free_s = find_synapse( backend, false );
        const std::size_t lock_s = find_synapse( backend, true );
        CHECK( t, free_s < kSynapses );
        CHECK( t, lock_s < kSynapses );
        const double w_init_free = backend.w_init_view()[free_s];
        backend.debug_set_synapse( free_s, 0.001, biocore::kPruneStreakThreshold );
        backend.debug_set_synapse( lock_s, 0.001, biocore::kPruneStreakThreshold );
        CHECK( t, engine.run_sleep_consolidation().ok() );
        // Pruned in the backend itself (flag and weight), the locked BG synapse survives.
        CHECK( t, !backend.synapse_active( free_s ) );
        CHECK_EQ( t, backend.synapse_weight( free_s ), 0.0 );
        CHECK( t, backend.synapse_active( lock_s ) );
        CHECK_EQ( t, backend.synapse_weight( lock_s ), 0.001 );
        CHECK_EQ( t, engine.active_counts().active_synapses, static_cast<uint32_t>( kSynapses - 1u ) );
        CHECK( t, backend.motor_slice_locked() );
        // Next cycle: the slot pruned earlier is sprouted back at kSproutWeightFrac * w_init.
        CHECK( t, engine.run_sleep_consolidation().ok() );
        CHECK( t, backend.synapse_active( free_s ) );
        CHECK_EQ( t, backend.synapse_weight( free_s ), biocore::kSproutWeightFrac * w_init_free );
        CHECK_EQ( t, engine.active_counts().active_synapses, static_cast<uint32_t>( kSynapses ) );
    }

    void hook_abort_on_second_rebuild( const biocore::SleepPhase ph, void* const ctx_raw ) noexcept
    {
        auto* const ctx = static_cast<HookContext*>( ctx_raw );
        if ( ctx == nullptr || ph != biocore::SleepPhase::kRebuilding )
        {
            return;
        }
        ++ctx->fires;
        if ( ctx->fires >= 2 && ctx->engine != nullptr )
        {
            ctx->engine->request_abort();
        }
    }

    void check_mid_phase_b_and_night2_abort( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        biocore::BioEngine engine {};
        CHECK( t, init_pair( backend, engine ) );
        const std::size_t free_s = find_synapse( backend, false );
        CHECK( t, free_s < kSynapses );
        backend.debug_set_synapse( free_s, 0.001, biocore::kPruneStreakThreshold );
        HookContext ctx { &engine, biocore::SleepPhase::kRebuilding, 0 };
        engine.set_phase_hook( &hook_abort_on_second_rebuild, &ctx );
        const biocore::StateDigest before = backend.compute_state_digest();
        // Aborts on 2nd kRebuilding fire (entry to sprout, AFTER prune + neurogenesis mutated shadow_).
        const Status st = engine.run_sleep_consolidation();
        CHECK_EQ( t, static_cast<uint8_t>( st.code() ), static_cast<uint8_t>( Errc::Timeout ) );
        CHECK_EQ( t, ctx.fires, 2 );
        CHECK( t, same_digest( before, backend.compute_state_digest() ) );
        CHECK( t, backend.synapse_active( free_s ) );
        CHECK_EQ( t, engine.active_counts().neurons, kNeurons );
        // Clear abort, commit Night 1 (grows active_ to 384N and rebases m_total_ref).
        engine.set_phase_hook( nullptr, nullptr );
        engine.clear_abort();
        CHECK( t, engine.run_sleep_consolidation().ok() );
        const double night1_ref = engine.active_m_total_ref( 0u );
        CHECK_EQ( t, engine.active_counts().neurons, kGrowN );
        // Night 2 aborts in Phase B: active_ must retain Night-1 committed counts and m_total_ref.
        HookContext ctx2 { &engine, biocore::SleepPhase::kRebuilding, 0 };
        engine.set_phase_hook( &biocore_test::hook_abort_on_phase, &ctx2 );
        const Status st2 = engine.run_sleep_consolidation();
        CHECK_EQ( t, static_cast<uint8_t>( st2.code() ), static_cast<uint8_t>( Errc::Timeout ) );
        CHECK_EQ( t, engine.active_counts().neurons, kGrowN );
        CHECK_EQ( t, engine.active_counts().comps, static_cast<uint16_t>( kGrowN * kCpn ) );
        CHECK_NEAR( t, engine.active_m_total_ref( 0u ), night1_ref, night1_ref * 1e-12 );
    }

    void check_l2_exact( TestRun& t )
    {
        const biocore::BucketSpec b { 384u, 5u };
        // Canonical AoSoA-16 budget: 384N x 5C, 15000 synapses, 32-slot ring -> 750432 B (within 768 KiB).
        const biocore::LayoutBudgetResult ok_b = biocore::compute_l2_budget( &b, 1u, 15000u, 32u );
        CHECK_EQ( t, ok_b.w_hot_bytes, 750432u );
        CHECK( t, ok_b.within_l2_budget );
        // 384N x 5C with 16384 synapses and 256-slot ring -> 811008 B > 768 KiB and > kMaxDynamicSynapses384N.
        const biocore::LayoutBudgetResult over_b = biocore::compute_l2_budget( &b, 1u, 16384u, 256u );
        CHECK_EQ( t, over_b.w_hot_bytes, 811008u );
        CHECK( t, !over_b.within_l2_budget );
    }

    void check_init_validation( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        biocore::BioEngine engine {};
        CHECK( t, init_pair( backend, engine ) );
        CHECK_EQ( t, static_cast<uint8_t>( engine.init( backend, kGrowN, 1152u, kSynapses ).code() ),
                  static_cast<uint8_t>( Errc::Busy ) );
        const auto code_of = [&backend]( const uint16_t n, const uint16_t c, const uint16_t s )
        {
            biocore::BioEngine e {};
            return static_cast<uint8_t>( e.init( backend, n, c, s ).code() );
        };
        const auto invalid = static_cast<uint8_t>( Errc::Invalid );
        CHECK_EQ( t, code_of( 384u, 0u, kSynapses ), invalid );
        CHECK_EQ( t, code_of( 384u, 1280u, kSynapses ), invalid );  // 1280 % 384 != 0
        CHECK_EQ( t, code_of( 128u, 384u, kSynapses ), invalid );   // below the backend's 256N
        CHECK_EQ( t, code_of( 500u, 1500u, kSynapses ), invalid );
        CHECK_EQ( t, code_of( 384u, 1152u, 100u ), invalid );        // below the backend's synapse count
        biocore::CpuNeonFp64Backend cold {};
        biocore::BioEngine e2 {};
        CHECK_EQ( t, static_cast<uint8_t>( e2.init( cold, 16u, 48u, 64u ).code() ), invalid );
        CHECK_EQ( t, static_cast<uint8_t>( e2.run_sleep_consolidation().code() ), static_cast<uint8_t>( Errc::Failed ) );
        CHECK( t, e2.phase() == biocore::SleepPhase::kIdle );
    }
    void check_prune_streak_accumulation_and_recovery( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        biocore::BioEngine engine {};
        CHECK( t, init_pair( backend, engine ) );

        const std::size_t weak_s = find_synapse( backend, false );
        const std::size_t lock_s = find_synapse( backend, true );
        std::size_t recov_s = kSynapses;
        for ( std::size_t i = weak_s + 1u; i < kSynapses; ++i )
        {
            if ( backend.synapse_active( i ) && ( ( backend.syn_structural_lock_view()[i >> 6u] & ( 1uLL << ( i & 63u ) ) ) == 0uLL ) )
            {
                recov_s = i;
                break;
            }
        }
        CHECK( t, weak_s < kSynapses );
        CHECK( t, recov_s < kSynapses );
        CHECK( t, lock_s < kSynapses );
        backend.debug_set_synapse( weak_s, 0.001, 0u );
        backend.debug_set_synapse( recov_s, 0.001, 0u );
        backend.debug_set_synapse( lock_s, 0.001, 0u );

        // Cycle 1: weak_s and recov_s accumulate streak 0 -> 1; locked synapse stays 0.
        CHECK( t, engine.run_sleep_consolidation().ok() );
        CHECK( t, backend.synapse_active( weak_s ) );
        CHECK_EQ( t, static_cast<unsigned>( backend.prune_streak_view()[weak_s] ), 1u );
        CHECK_EQ( t, static_cast<unsigned>( backend.prune_streak_view()[recov_s] ), 1u );
        CHECK_EQ( t, static_cast<unsigned>( backend.prune_streak_view()[lock_s] ), 0u );

        // Cycle 2: streak 1 -> 2, still active.
        CHECK( t, engine.run_sleep_consolidation().ok() );
        CHECK( t, backend.synapse_active( weak_s ) );
        CHECK_EQ( t, static_cast<unsigned>( backend.prune_streak_view()[weak_s] ), 2u );
        CHECK_EQ( t, static_cast<unsigned>( backend.prune_streak_view()[recov_s] ), 2u );

        // Recover recov_s weight above threshold before Cycle 3.
        backend.debug_set_synapse( recov_s, backend.w_init_view()[recov_s], 2u );

        // Cycle 3: weak_s reaches 3 and is pruned; recov_s resets streak to 0 and stays active; lock_s stays active.
        CHECK( t, engine.run_sleep_consolidation().ok() );
        CHECK( t, !backend.synapse_active( weak_s ) );
        CHECK_EQ( t, static_cast<unsigned>( backend.prune_streak_view()[weak_s] ), 0u );
        CHECK( t, backend.synapse_active( recov_s ) );
        CHECK_EQ( t, static_cast<unsigned>( backend.prune_streak_view()[recov_s] ), 0u );
        CHECK( t, backend.synapse_active( lock_s ) );
        CHECK_EQ( t, static_cast<unsigned>( backend.prune_streak_view()[lock_s] ), 0u );
    }

}  // namespace

void test_bio_engine_sleep( TestRun& t )
{
    check_successful_run( t );
    check_prune_streak_accumulation_and_recovery( t );
    check_abort_in_phase( t, biocore::SleepPhase::kPausing );
    check_abort_in_phase( t, biocore::SleepPhase::kRebuilding );
    check_abort_in_phase( t, biocore::SleepPhase::kCommitting );
    check_drift_and_nan( t );
    check_prune_lock_and_sprout( t );
    check_mid_phase_b_and_night2_abort( t );
    check_l2_exact( t );
    check_init_validation( t );
}
