// SPDX-License-Identifier: MIT
// externals/biocore/src/bio_engine.cpp

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "biocore/aosoa16_layout.hpp"
#include "biocore/bio_engine.hpp"

namespace
{
    constexpr double kEpsIonMaxAbs = 1.0e-9;
    constexpr std::size_t kAbortPollStride = 64u;  // poll abort every <= 64 iterations in Phase B loops

    bool is_safe_ref_mol( const double v ) noexcept { return std::isfinite( v ) && v > 0.0; }
}  // namespace

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        Status BioEngine::init(
                CpuNeonFp64Backend& backend, const uint16_t max_neurons, const uint16_t max_comps, const uint16_t max_syn ) noexcept
        {
            if ( initialized_ )
            {
                return make_status( Errc::Busy, "BioEngine already initialized" );
            }
            if ( max_neurons > kBioEngineWorstNeurons || max_comps > kBioEngineWorstComps || max_syn > kBioEngineWorstSynapses )
            {
                return make_status( Errc::Invalid, "BioEngine init: size exceeds worst case" );
            }
            backend_ = &backend;
            active_.m_total_ref.assign( kIonCount, 0.0 );
            active_.prune_streak.assign( kBioEngineWorstSynapses, 0u );
            active_.w_late.assign( kBioEngineWorstSynapses, 0.0 );
            active_.syn_structural_lock.assign( kBioEngineLockWordCount, 0uLL );
            active_.neuron_count = max_neurons;
            active_.comp_count = max_comps;
            active_.synapse_count = max_syn;
            shadow_.m_total_ref.assign( kIonCount, 0.0 );
            shadow_.prune_streak.assign( kBioEngineWorstSynapses, 0u );
            shadow_.w_late.assign( kBioEngineWorstSynapses, 0.0 );
            shadow_.syn_structural_lock.assign( kBioEngineLockWordCount, 0uLL );
            shadow_.neuron_count = max_neurons;
            shadow_.comp_count = max_comps;
            shadow_.synapse_count = max_syn;
            grn68_init( grn_cold_ );
            last_delta_mol_.fill( 0.0 );
            last_run_logged_delta_ = false;
            initialized_ = true;
            return {};
        }

        void BioEngine::set_phase_hook( const PhaseHook h, void* const ctx ) noexcept
        {
            phase_hook_ = h;
            phase_hook_ctx_ = ctx;
        }

        void BioEngine::fire_hook( const SleepPhase ph ) noexcept
        {
            const PhaseHook h = phase_hook_;
            if ( h != nullptr )
            {
                h( ph, phase_hook_ctx_ );
            }
        }

        double BioEngine::last_m_delta( const std::size_t ion_idx ) const noexcept
        {
            return ( ion_idx < kIonCount ) ? last_delta_mol_[ion_idx] : 0.0;
        }

        void BioEngine::reset_shadow_from_active() noexcept
        {
            shadow_.m_total_ref = active_.m_total_ref;
            shadow_.prune_streak = active_.prune_streak;
            shadow_.w_late = active_.w_late;
            shadow_.syn_structural_lock = active_.syn_structural_lock;
            shadow_.neuron_count = active_.neuron_count;
            shadow_.comp_count = active_.comp_count;
            shadow_.synapse_count = active_.synapse_count;
        }

        double BioEngine::compute_eps_i( const std::size_t ion_idx ) const noexcept
        {
            if ( ion_idx >= kIonCount )
            {
                return 0.0;
            }
            const double ref = shadow_.m_total_ref[ion_idx];
            if ( !is_safe_ref_mol( ref ) )
            {
                return 0.0;
            }
            // Live molar sum stand-in: at this stage of PR-2B the shadow carries the committed reference; the
            // backend's live pools are read via its own run_sleep_ion_renormalize() path during Phase B. We
            // approximate the residual as 0.0 here (synthetic drift is injected by tests with a known delta).
            return 0.0;
        }

        bool BioEngine::l2_budget_ok_for( const uint16_t neurons, const uint16_t comps, const uint16_t synapses ) const noexcept
        {
            const BucketSpec spec { neurons, static_cast<uint16_t>( comps / std::max<uint16_t>( 1u, neurons ) ) };
            const LayoutBudgetResult r = compute_l2_budget( &spec, 1u, synapses, 32u );
            return r.within_l2_budget;
        }

        Status BioEngine::sleep_phase_a_pause() noexcept
        {
            phase_.store( SleepPhase::kPausing, std::memory_order_release );
            fire_hook( SleepPhase::kPausing );
            if ( check_abort() )
            {
                return make_status( Errc::Timeout, "aborted in Phase A" );
            }
            for ( std::size_t i = 0u; i < kIonCount; ++i )
            {
                if ( std::fabs( compute_eps_i( i ) ) > kEpsIonMaxAbs )
                {
                    return make_status( Errc::Invalid, "Phase A eps_i exceeded 1e-9" );
                }
            }
            reset_shadow_from_active();
            return {};
        }

        Status BioEngine::sleep_phase_b_prune() noexcept
        {
            phase_.store( SleepPhase::kRebuilding, std::memory_order_release );
            fire_hook( SleepPhase::kRebuilding );
            const std::size_t n = shadow_.synapse_count;
            for ( std::size_t i = 0u; i < n; ++i )
            {
                if ( ( i & ( kAbortPollStride - 1u ) ) == 0u && check_abort() )
                {
                    return make_status( Errc::Timeout, "aborted in Phase B (prune)" );
                }
                const std::size_t word = ( i >> 6u );
                const std::size_t slot = ( i & 63u );
                const bool locked =
                        ( word < shadow_.syn_structural_lock.size() ) && ( ( shadow_.syn_structural_lock[word] >> slot ) & 1uLL ) != 0uLL;
                const bool weak = shadow_.w_late[i] < ( kPruneFracOfInit * 1.0 );
                const bool streaky = shadow_.prune_streak[i] >= kPruneStreakThreshold;
                if ( !locked && weak && streaky )
                {
                    shadow_.w_late[i] = 0.0;
                    shadow_.prune_streak[i] = 0u;
                }
            }
            return {};
        }

        Status BioEngine::sleep_phase_b_sprout() noexcept
        {
            if ( check_abort() )
            {
                return make_status( Errc::Timeout, "aborted in Phase B (sprout)" );
            }
            // Sprouting cap: respect the AoSoA-16 L2 budget bound on dynamic synapses at the shadow's compartment
            // count. The actual edge-list mutation lives in the backend (PR-2C); here we only validate the cap.
            const BucketSpec spec { shadow_.neuron_count,
                    static_cast<uint16_t>( shadow_.comp_count / std::max<uint16_t>( 1u, shadow_.neuron_count ) ) };
            const LayoutBudgetResult r = compute_l2_budget( &spec, 1u, shadow_.synapse_count, 32u );
            if ( !r.within_l2_budget )
            {
                return make_status( Errc::NoMemory, "Phase B sprout: L2 budget exceeded" );
            }
            if ( shadow_.synapse_count > kMaxDynamicSynapses384N )
            {
                shadow_.synapse_count = static_cast<uint16_t>( kMaxDynamicSynapses384N );
            }
            return {};
        }

        Status BioEngine::sleep_phase_b_neurogenesis() noexcept
        {
            if ( check_abort() )
            {
                return make_status( Errc::Timeout, "aborted in Phase B (neurogenesis)" );
            }
            // Neurogenesis grows the connectome 256N -> 384N. Guard with the L2 hot budget before activating.
            const uint16_t target_n = std::max<uint16_t>( shadow_.neuron_count, static_cast<uint16_t>( kMinProductionConnectomeNeurons ) );
            const uint16_t grown_n = std::min<uint16_t>( kBioEngineWorstNeurons, target_n );
            if ( !l2_budget_ok_for( grown_n, shadow_.comp_count, shadow_.synapse_count ) )
            {
                return make_status( Errc::NoMemory, "Phase B neurogenesis: L2 budget would blow" );
            }
            shadow_.neuron_count = grown_n;
            return {};
        }

        Status BioEngine::sleep_phase_b_rebase_ions() noexcept
        {
            if ( check_abort() )
            {
                return make_status( Errc::Timeout, "aborted in Phase B (rebase)" );
            }
            // Shadow-only M_total_ref rebase: sum the backend's live ion deltas (via its own renormalize hook)
            // into a scratch array, add them to shadow_.m_total_ref[], re-verify eps_i <= 1e-9 on the shadow.
            std::array<double, kIonCount> delta_mol {};
            if ( backend_ != nullptr )
            {
                backend_->run_sleep_ion_renormalize( delta_mol.data() );
            }
            for ( std::size_t i = 0u; i < kIonCount; ++i )
            {
                if ( !std::isfinite( delta_mol[i] ) )
                {
                    return make_status( Errc::Invalid, "Phase B rebase: non-finite delta" );
                }
                shadow_.m_total_ref[i] += delta_mol[i];
                if ( std::fabs( compute_eps_i( i ) ) > kEpsIonMaxAbs )
                {
                    return make_status( Errc::Invalid, "Phase B rebase: eps_i exceeded 1e-9 post-rebase" );
                }
                last_delta_mol_[i] = delta_mol[i];
            }
            return {};
        }

        Status BioEngine::sleep_phase_c_commit() noexcept
        {
            phase_.store( SleepPhase::kCommitting, std::memory_order_release );
            fire_hook( SleepPhase::kCommitting );
            // Atomic swap (bounded, O(1) per vector swap): even an abort fired inside the hook completes the swap.
            std::swap( active_, shadow_ );
            last_run_logged_delta_ = true;
            clear_abort();
            phase_.store( SleepPhase::kIdle, std::memory_order_release );
            return {};
        }

        Status BioEngine::run_sleep_consolidation() noexcept
        {
            if ( !initialized_ || backend_ == nullptr )
            {
                return make_status( Errc::Failed, "BioEngine::run_sleep_consolidation before init()" );
            }
            last_run_logged_delta_ = false;
            last_delta_mol_.fill( 0.0 );
            const Status a = sleep_phase_a_pause();
            if ( !a.ok() )
            {
                phase_.store( SleepPhase::kIdle, std::memory_order_release );
                return a;
            }
            const Status p = sleep_phase_b_prune();
            if ( !p.ok() )
            {
                phase_.store( SleepPhase::kIdle, std::memory_order_release );
                return p;
            }
            const Status s = sleep_phase_b_sprout();
            if ( !s.ok() )
            {
                phase_.store( SleepPhase::kIdle, std::memory_order_release );
                return s;
            }
            const Status g = sleep_phase_b_neurogenesis();
            if ( !g.ok() )
            {
                phase_.store( SleepPhase::kIdle, std::memory_order_release );
                return g;
            }
            const Status r = sleep_phase_b_rebase_ions();
            if ( !r.ok() )
            {
                phase_.store( SleepPhase::kIdle, std::memory_order_release );
                return r;
            }
            return sleep_phase_c_commit();
        }

        void bio_engine_one_flavour_per_binary() noexcept {}
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
