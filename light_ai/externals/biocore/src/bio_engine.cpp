// SPDX-License-Identifier: MIT
// externals/biocore/src/bio_engine.cpp

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#include "biocore/aosoa16_layout.hpp"
#include "biocore/bio_engine.hpp"
#include "biocore/bion_ab_writer.hpp"

namespace
{
    static_assert( biocore::kSocialRewardDaClampAbs == biocore::kDaDeltaClampAbs,
                   "SocialReward clamp must match BioCore G5 kDaDeltaClampAbs" );

    bool is_safe_ref_mol( const double v ) noexcept { return std::isfinite( v ) && v > 0.0; }

    bool bit_of( const std::vector<uint64_t>& words, const std::size_t i ) noexcept
    {
        const std::size_t word = i >> 6u;
        return word < words.size() && ( ( words[word] >> ( i & 63u ) ) & 1uLL ) != 0uLL;
    }

    void put_bit( std::vector<uint64_t>& words, const std::size_t i, const bool on ) noexcept
    {
        const std::size_t word = i >> 6u;
        if ( word >= words.size() )
        {
            return;
        }
        const uint64_t mask = 1uLL << ( i & 63u );
        words[word] = on ? ( words[word] | mask ) : ( words[word] & ~mask );
    }

    void resize_arena( biocore::BioEngineShadow& s )
    {
        s.m_total_ref.assign( biocore::kIonCount, 0.0 );
        s.prune_streak.assign( biocore::kBioEngineWorstSynapses, 0u );
        s.w_late.assign( biocore::kBioEngineWorstSynapses, 0.0 );
        s.w_init.assign( biocore::kBioEngineWorstSynapses, 0.0 );
        s.syn_active.assign( biocore::kBioEngineLockWordCount, 0uLL );
        s.syn_structural_lock.assign( biocore::kBioEngineLockWordCount, 0uLL );
    }

    template <typename Src, typename Dst>
    void copy_prefix( const Src& src, Dst& dst ) noexcept
    {
        const std::size_t n = std::min( src.size(), dst.size() );
        std::copy_n( src.begin(), n, dst.begin() );
    }
}  // namespace

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        // Not noexcept: the arena allocation may throw bad_alloc, converted to Errc::NoMemory.
        Status BioEngine::init(
                CpuNeonFp64Backend& backend, const uint16_t max_neurons, const uint16_t max_comps, const uint16_t max_syn )
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return errno_status( Errc::Failed, "biocore commit mutex lock failed", lk.rc() );
            }
            if ( initialized_ )
            {
                return make_status( Errc::Busy, "BioEngine already initialized" );
            }
            if ( !backend.initialized() || backend.active_neurons() == 0u || backend.comps_per_neuron() == 0u )
            {
                return make_status( Errc::Invalid, "BioEngine init: backend not initialized" );
            }
            if ( max_neurons == 0u || max_comps == 0u || max_neurons < backend.active_neurons() ||
                 max_neurons > kBioEngineWorstNeurons )
            {
                return make_status( Errc::Invalid, "BioEngine init: max_neurons / max_comps out of range" );
            }
            const uint32_t want_comps = static_cast<uint32_t>( max_neurons ) * backend.comps_per_neuron();
            if ( max_comps % max_neurons != 0u || max_comps != want_comps || max_comps > kBioEngineWorstComps )
            {
                return make_status( Errc::Invalid, "BioEngine init: max_comps must equal max_neurons * comps_per_neuron" );
            }
            if ( max_syn < backend.active_synapses() || max_syn > kBioEngineWorstSynapses )
            {
                return make_status( Errc::Invalid, "BioEngine init: max_syn out of range" );
            }
            try
            {
                // Pre-allocate arenas to worst-case dimensions so the hot path never reallocates.
                resize_arena( active_ );
                resize_arena( shadow_ );
            }
            catch ( const std::bad_alloc& )
            {
                return make_status( Errc::NoMemory, "BioEngine init: arena allocation failed" );
            }
            const Status rb_st = backend.init_rollback_state( rollback_ );
            if ( !rb_st.ok() )
            {
                return rb_st;
            }
            backend_ = &backend;
            max_neurons_ = max_neurons;
            cpn_ = backend.comps_per_neuron();
            ring_depth_ = backend.delay_ring_depth();
            sync_arena_from_backend( active_ );
            reset_shadow_from_active();
            grn68_init( grn_cold_ );
            faulted_.store( false, std::memory_order_release );
            rollback_failed_.store( false, std::memory_order_release );
            pm_slot_state_.store( kPmSlotEmpty, std::memory_order_release );
            dropped_postmortem_count_.store( 0uLL, std::memory_order_relaxed );
            last_delta_mol_.fill( 0.0 );
            last_run_logged_delta_ = false;
            last_da_applied_.store( 0.0f, std::memory_order_release );
            initialized_ = true;
            return {};
        }

        void BioEngine::set_phase_hook( const PhaseHook h, void* const ctx ) noexcept
        {
            const light_ai::platform::PosixLockGuard lk( hook_mutex_ );
            if ( !lk.locked() )
            {
                return;
            }
            phase_hook_ = h;
            phase_hook_ctx_ = ctx;
        }

        // Snapshot the hook pointer under the mutex, then call it outside to avoid holding a lock during the callback.
        void BioEngine::fire_hook( const SleepPhase ph ) noexcept
        {
            PhaseHook h = nullptr;
            void* ctx = nullptr;
            {
                const light_ai::platform::PosixLockGuard lk( hook_mutex_ );
                if ( lk.locked() )
                {
                    h = phase_hook_;
                    ctx = phase_hook_ctx_;
                }
            }
            if ( h != nullptr )
            {
                h( ph, ctx );
            }
        }

        Status BioEngine::configure_horizon( const bion::BionHorizonContract& contract ) noexcept
        {
            const Status vst = bion::validate_horizon_contract( contract );
            if ( !vst.ok() )
            {
                return vst;
            }
            if ( contract.snapshot_reason != bion::kSnapshotNormal )
            {
                return make_status( Errc::Invalid, "BioEngine::configure_horizon requires Normal snapshot_reason" );
            }
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return errno_status( Errc::Failed, "biocore commit mutex lock failed", lk.rc() );
            }
            if ( faulted_.load( std::memory_order_acquire ) )
            {
                return make_status( Errc::BlowUpDetected, "BioEngine::configure_horizon refused while faulted" );
            }
            if ( pm_slot_state_.load( std::memory_order_acquire ) != kPmSlotEmpty )
            {
                return make_status( Errc::Busy, "BioEngine::configure_horizon refused while post-mortem is pending" );
            }
            horizon_ = contract;
            horizon_configured_ = true;
            return {};
        }

        Status BioEngine::reset_horizon( const uint64_t new_certified_step_start,
                                         const uint64_t new_valid_horizon_steps ) noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return errno_status( Errc::Failed, "biocore commit mutex lock failed", lk.rc() );
            }
            if ( faulted_.load( std::memory_order_acquire ) )
            {
                return make_status( Errc::BlowUpDetected, "BioEngine::reset_horizon refused while faulted" );
            }
            if ( pm_slot_state_.load( std::memory_order_acquire ) != kPmSlotEmpty )
            {
                return make_status( Errc::Busy, "BioEngine::reset_horizon refused while post-mortem is pending" );
            }
            if ( !horizon_configured_ )
            {
                return make_status( Errc::Invalid, "BioEngine::reset_horizon called before configure_horizon()" );
            }
            bion::BionHorizonContract next = horizon_;
            next.certified_step_start = new_certified_step_start;
            next.valid_horizon_steps = new_valid_horizon_steps;
            next.current_step_idx = new_certified_step_start;
            next.snapshot_reason = bion::kSnapshotNormal;
            const Status vst = bion::validate_horizon_contract( next );
            if ( !vst.ok() )
            {
                return vst;
            }
            horizon_ = next;
            return {};
        }

        bool BioEngine::horizon_configured() const noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return false;
            }
            return horizon_configured_;
        }

        bion::BionHorizonContract BioEngine::horizon_contract() const noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return bion::BionHorizonContract {};
            }
            return horizon_;
        }

        Status BioEngine::check_horizon_gate( const uint32_t fused_k, const double dt_ms ) const noexcept
        {
            if ( !horizon_configured_ )
            {
                return {};
            }
            if ( fused_k == 0u )
            {
                return make_status( Errc::Invalid, "BioEngine::step_fused: fused_k must be > 0" );
            }
            const double dt_tol = std::max( 1.0e-15, 1.0e-12 * horizon_.dt_sec );
            if ( !std::isfinite( dt_ms ) || ( dt_ms <= 0.0 ) ||
                 ( std::fabs( ( dt_ms * 1.0e-3 ) - horizon_.dt_sec ) > dt_tol ) )
            {
                return make_status( Errc::Invalid, "BioEngine::step_fused: cfg.dt_ms mismatches certified horizon dt_sec" );
            }
            if ( horizon_.current_step_idx < horizon_.certified_step_start )
            {
                return make_status( Errc::Invalid, "BioEngine::step_fused: horizon step counter underflow" );
            }
            const uint64_t elapsed = horizon_.current_step_idx - horizon_.certified_step_start;
            if ( elapsed >= horizon_.valid_horizon_steps )
            {
                return make_status( Errc::HorizonExpired, "BioEngine::step_fused: certified finite horizon expired" );
            }
            const uint64_t remaining = horizon_.valid_horizon_steps - elapsed;
            if ( static_cast<uint64_t>( fused_k ) > remaining )
            {
                return make_status( Errc::HorizonExpired,
                                    "BioEngine::step_fused: fused_k batch exceeds certified finite horizon" );
            }
            return {};
        }

        Status BioEngine::validate_step_preconditions( const FastStepConfig& cfg ) const noexcept
        {
            if ( faulted_.load( std::memory_order_acquire ) )
            {
                return make_status( Errc::BlowUpDetected, "BioEngine::step_fused: engine latched in faulted state" );
            }
            if ( !initialized_ || ( backend_ == nullptr ) )
            {
                return make_status( Errc::Failed, "BioEngine::step_fused before init()" );
            }
            if ( !std::isfinite( cfg.da_delta ) )
            {
                return make_status( Errc::Invalid, "BioEngine::step_fused: non-finite da_delta" );
            }
            return check_horizon_gate( cfg.fused_k, cfg.dt_ms );
        }

        Status BioEngine::handle_blowup_fault( const FastStepConfig& cfg, const BioInvariantTelemetry& tel ) noexcept
        {
            const Status rb_st = backend_->restore_rollback_state( rollback_ );
            faulted_.store( true, std::memory_order_release );
            pending_social_da_ = 0.0;
            pending_social_bg_applied_da_ = 0.0;
            has_pending_social_da_ = false;
            uint32_t audit_flags = 0u;
            if ( !rb_st.ok() )
            {
                rollback_.valid = false;
                rollback_failed_.store( true, std::memory_order_release );
                audit_flags |= core::kAuditFlagIoDegraded;
            }
            const uint64_t inv_packed =
                static_cast<uint64_t>( tel.flags ) | ( static_cast<uint64_t>( tel.fault_count ) << 32u );
            record_audit_locked( core::AuditEventKind::InvariantAbort, 0uLL, backend_->tick_count(), inv_packed, 0,
                                 tel.first_fault_compartment, audit_flags );
            uint32_t expected = kPmSlotEmpty;
            if ( pm_slot_state_.compare_exchange_strong( expected, kPmSlotWriting, std::memory_order_acq_rel,
                                                         std::memory_order_acquire ) )
            {
                pm_staging_tel_ = tel;
                bion::BionHorizonContract pm_h = horizon_;
                if ( !horizon_configured_ )
                {
                    pm_h.certified_step_start = 0uLL;
                    const uint64_t tc = backend_->tick_count();
                    pm_h.valid_horizon_steps = ( tc < std::numeric_limits<uint64_t>::max() ) ? ( tc + 1uLL ) : tc;
                    pm_h.current_step_idx = tc;
                    pm_h.dt_sec = ( std::isfinite( cfg.dt_ms ) && cfg.dt_ms > 0.0 ) ? ( cfg.dt_ms * 1.0e-3 ) : 2.5e-5;
                    pm_h.max_ion_drift_certified = 1.0e-12;
                    pm_h.backend_pair_mask = bion::kBackendPairCpuA55VsA76;
                    pm_h.reserved_zero = 0uLL;
                }
                pm_h.snapshot_reason = bion::kSnapshotBlowUpDetected;
                pm_staging_horizon_ = pm_h;
                pm_staging_step_idx_ = pm_h.current_step_idx;
                pm_slot_state_.store( kPmSlotReady, std::memory_order_release );
            }
            else
            {
                dropped_postmortem_count_.fetch_add( 1uLL, std::memory_order_relaxed );
            }
            return make_status( Errc::BlowUpDetected, "BioEngine::step_fused: pre-NaN blow-up sentinel tripped" );
        }

        Status BioEngine::step_fused( const FastStepConfig& cfg, const SensorySpikeBatch& spikes, FastStepMetrics& out ) noexcept
        {
            return step_fused( cfg, spikes, -1, -1, out );
        }

        Status BioEngine::step_fused( const FastStepConfig& cfg,
                                      const SensorySpikeBatch& spikes,
                                      const int retina_y8_dma_fd,
                                      const int retina_release_fence_fd,
                                      FastStepMetrics& out ) noexcept
        {
            if ( faulted_.load( std::memory_order_acquire ) )
            {
                return make_status( Errc::BlowUpDetected, "BioEngine::step_fused: engine latched in faulted state" );
            }
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return errno_status( Errc::Failed, "biocore commit mutex lock failed", lk.rc() );
            }
            const Status pre_st = validate_step_preconditions( cfg );
            if ( !pre_st.ok() )
            {
                return pre_st;
            }
            backend_->capture_rollback_state( rollback_ );
            if ( !rollback_.valid )
            {
                return make_status( Errc::Failed, "BioEngine::step_fused: rollback snapshot unavailable" );
            }
            bool consume_social = false;
            const FastStepConfig eff_cfg = merge_pending_social_reward( cfg, consume_social );
            FastStepMetrics local_metrics {};
            const Status st = backend_->step_fused( eff_cfg, spikes, retina_y8_dma_fd, retina_release_fence_fd, local_metrics );
            if ( ( st.code() == Errc::Invalid ) || ( st.code() == Errc::Timeout ) )
            {
                return st;
            }
            BioInvariantTelemetry tel = backend_->last_invariant_telemetry();
            const bool drift_exceeded = st.ok() && horizon_configured_ &&
                                        ( !std::isfinite( local_metrics.ion_drift_max ) ||
                                          ( local_metrics.ion_drift_max > horizon_.max_ion_drift_certified ) );
            if ( drift_exceeded )
            {
                tel.flags |= kInvIonDrift;
            }
            if ( !invariant_telemetry_clean( tel ) || drift_exceeded )
            {
                return handle_blowup_fault( eff_cfg, tel );
            }
            if ( !st.ok() )
            {
                const Status rb_st = backend_->restore_rollback_state( rollback_ );
                if ( !rb_st.ok() )
                {
                    rollback_.valid = false;
                    rollback_failed_.store( true, std::memory_order_release );
                    faulted_.store( true, std::memory_order_release );
                    return rb_st;
                }
                return st;
            }
            out = local_metrics;
            if ( std::isfinite( eff_cfg.da_delta ) && eff_cfg.da_delta != 0.0f )
            {
                last_da_applied_.store( eff_cfg.da_delta, std::memory_order_release );
            }
            if ( consume_social )
            {
                pending_social_da_ = 0.0;
                pending_social_bg_applied_da_ = 0.0;
                has_pending_social_da_ = false;
            }
            if ( horizon_configured_ )
            {
                horizon_.current_step_idx += static_cast<uint64_t>( cfg.fused_k );
            }
            return {};
        }

        Status BioEngine::reset_fault_latch() noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return errno_status( Errc::Failed, "biocore commit mutex lock failed", lk.rc() );
            }
            if ( rollback_failed_.load( std::memory_order_acquire ) )
            {
                return make_status( Errc::Failed, "BioEngine::reset_fault_latch refused after rollback failure" );
            }
            if ( pm_slot_state_.load( std::memory_order_acquire ) != kPmSlotEmpty )
            {
                return make_status( Errc::Busy, "BioEngine::reset_fault_latch refused while post-mortem is pending or draining" );
            }
            faulted_.store( false, std::memory_order_release );
            return {};
        }

        BioInvariantTelemetry BioEngine::last_postmortem_telemetry() const noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return faulted_invariant_telemetry();
            }
            return pm_staging_tel_;
        }

        Status BioEngine::drain_postmortem( const std::string& state_dir, std::string& out_path ) noexcept
        {
            uint32_t expected = kPmSlotReady;
            if ( !pm_slot_state_.compare_exchange_strong( expected, kPmSlotDraining, std::memory_order_acq_rel,
                                                          std::memory_order_acquire ) )
            {
                return make_status( Errc::Absent, "BioEngine::drain_postmortem: no quarantined snapshot ready" );
            }
            const bion::BionHorizonContract pm_h = pm_staging_horizon_;
            const uint64_t step_idx = pm_staging_step_idx_;
            std::vector<uint8_t> bion_bytes {};
            Status export_st {};
            {
                const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
                if ( !lk.locked() )
                {
                    export_st = errno_status( Errc::Failed, "biocore commit mutex lock failed", lk.rc() );
                }
                if ( export_st.ok() && ( backend_ == nullptr ) )
                {
                    export_st = make_status( Errc::Failed, "BioEngine::drain_postmortem before init()" );
                }
                if ( export_st.ok() )
                {
                    try
                    {
                        const uint64_t gen_id =
                            ( step_idx < std::numeric_limits<uint64_t>::max() ) ? ( step_idx + 1uLL ) : step_idx;
                        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                std::chrono::system_clock::now().time_since_epoch() )
                                                .count();
                        const uint64_t ts_ns = ( now_ns > 0 ) ? static_cast<uint64_t>( now_ns ) : 0uLL;
                        export_st = backend_->export_bion_v15_quarantined( gen_id, ts_ns, pm_h, bion_bytes );
                    }
                    catch ( const std::bad_alloc& )
                    {
                        export_st = make_status( Errc::NoMemory, "BioEngine::drain_postmortem export allocation failed" );
                    }
                }
            }
            Status write_st = export_st;
            if ( write_st.ok() )
            {
                write_st = write_quarantined_postmortem( state_dir, step_idx, bion_bytes.data(), bion_bytes.size(), out_path );
            }
            pm_slot_state_.store( write_st.ok() ? kPmSlotEmpty : kPmSlotReady, std::memory_order_release );
            return write_st;
        }

        double BioEngine::last_m_delta( const std::size_t ion_idx ) const noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return 0.0;
            }
            return ( ion_idx < kIonCount ) ? last_delta_mol_[ion_idx] : 0.0;
        }

        BioInvariantTelemetry BioEngine::last_invariant_telemetry() const noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() || ( backend_ == nullptr ) )
            {
                return faulted_invariant_telemetry();
            }
            return backend_->last_invariant_telemetry();
        }

        bool BioEngine::last_run_logged_delta() const noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return false;
            }
            return last_run_logged_delta_;
        }

        BioEngineCounts BioEngine::active_counts() const noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return BioEngineCounts {};
            }
            uint32_t on = 0u;
            for ( std::size_t i = 0u; i < active_.synapse_count; ++i )
            {
                on += bit_of( active_.syn_active, i ) ? 1u : 0u;
            }
            return BioEngineCounts { active_.neuron_count, active_.comp_count, active_.synapse_count, on };
        }

        double BioEngine::active_m_total_ref( const std::size_t ion_idx ) const noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return 0.0;
            }
            return ( ion_idx < active_.m_total_ref.size() ) ? active_.m_total_ref[ion_idx] : 0.0;
        }

        uint64_t BioEngine::last_w_hot_bytes() const noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return 0uLL;
            }
            return committed_w_hot_bytes_;
        }

        // Caller holds commit_mutex_ (or is init()): pulls the live backend synapse and ion state into dst.
        void BioEngine::sync_arena_from_backend( BioEngineShadow& dst ) const noexcept
        {
            for ( std::size_t i = 0u; i < kIonCount; ++i )
            {
                dst.m_total_ref[i] = backend_->get_m_total_ref_mol( i );
            }
            copy_prefix( backend_->w_late_view(), dst.w_late );
            copy_prefix( backend_->w_init_view(), dst.w_init );
            copy_prefix( backend_->prune_streak_view(), dst.prune_streak );
            copy_prefix( backend_->syn_active_view(), dst.syn_active );
            copy_prefix( backend_->syn_structural_lock_view(), dst.syn_structural_lock );
            // Dimensions too: Phase A always starts from the live backend, never from a previous cycle's growth.
            dst.neuron_count = backend_->active_neurons();
            dst.comp_count = backend_->active_compartments();
            dst.synapse_count = backend_->active_synapses();
        }

        // std::copy on pre-sized vectors: no reallocation.
        void BioEngine::reset_shadow_from_active() noexcept
        {
            copy_prefix( active_.m_total_ref, shadow_.m_total_ref );
            copy_prefix( active_.prune_streak, shadow_.prune_streak );
            copy_prefix( active_.w_late, shadow_.w_late );
            copy_prefix( active_.w_init, shadow_.w_init );
            copy_prefix( active_.syn_active, shadow_.syn_active );
            copy_prefix( active_.syn_structural_lock, shadow_.syn_structural_lock );
            shadow_.neuron_count = active_.neuron_count;
            shadow_.comp_count = active_.comp_count;
            shadow_.synapse_count = active_.synapse_count;
        }

        // Max live relative drift over all ions; +Inf (fail closed) without a backend.
        double BioEngine::compute_eps_i() const noexcept
        {
            return ( backend_ == nullptr ) ? std::numeric_limits<double>::infinity() : backend_->compute_live_ion_drift_max();
        }

        // Canonical AoSoA-16 L2 working set check (delegates directly to compute_l2_budget).
        bool BioEngine::l2_budget_ok_for( const uint16_t neurons, const uint16_t comps, const uint32_t synapses ) noexcept
        {
            if ( neurons == 0u || comps % neurons != 0u )
            {
                return false;
            }
            const BucketSpec bucket { neurons, static_cast<uint16_t>( comps / neurons ) };
            const LayoutBudgetResult budget = compute_l2_budget( &bucket, 1u, synapses, ring_depth_ );
            last_w_hot_bytes_ = budget.w_hot_bytes;
            return budget.within_l2_budget;
        }

        Status BioEngine::sleep_phase_a_pause() noexcept
        {
            phase_.store( SleepPhase::kPausing, std::memory_order_release );
            fire_hook( SleepPhase::kPausing );
            if ( check_abort() )
            {
                return make_status( Errc::Timeout, "aborted in Phase A" );
            }
            // Live steps hold commit_mutex_ too: the snapshot is consistent with the backend at one instant.
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return errno_status( Errc::Failed, "biocore commit mutex lock failed", lk.rc() );
            }
            const double eps = std::fabs( compute_eps_i() );
            // NaN compares false: written as !(eps <= max) so a non-finite drift always fails closed.
            if ( !( eps <= kEpsIonMaxAbs ) )
            {
                return make_status( Errc::Invalid, "Phase A eps_i not finite or above 1e-9" );
            }
            sync_arena_from_backend( shadow_ );
            return {};
        }

        // Prunes weak, streaky, unlocked active synapses in shadow_ (bit cleared, weight zeroed).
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
                const bool active = bit_of( shadow_.syn_active, i );
                const bool locked = bit_of( shadow_.syn_structural_lock, i );
                const bool weights_valid = std::isfinite( shadow_.w_late[i] ) && std::isfinite( shadow_.w_init[i] ) &&
                                           ( shadow_.w_init[i] > 0.0 );
                if ( !active || locked || !weights_valid )
                {
                    continue;
                }
                const bool weak = shadow_.w_late[i] < ( kPruneFracOfInit * shadow_.w_init[i] );
                if ( !weak )
                {
                    shadow_.prune_streak[i] = 0u;
                    continue;
                }
                if ( shadow_.prune_streak[i] < 255u )
                {
                    ++shadow_.prune_streak[i];
                }
                if ( shadow_.prune_streak[i] >= kPruneStreakThreshold )
                {
                    put_bit( shadow_.syn_active, i, false );
                    shadow_.w_late[i] = 0.0;
                    shadow_.prune_streak[i] = 0u;
                }
            }
            return check_abort() ? make_status( Errc::Timeout, "aborted in Phase B (prune)" ) : Status {};
        }

        // Re-activates slots that were inactive before this cycle (active_ snapshot), within the canonical L2 budget.
        Status BioEngine::sleep_phase_b_sprout() noexcept
        {
            fire_hook( SleepPhase::kRebuilding );
            if ( !l2_budget_ok_for( shadow_.neuron_count, shadow_.comp_count, shadow_.synapse_count ) )
            {
                return make_status( Errc::NoMemory, "Phase B sprout: L2 budget exceeded" );
            }
            uint32_t budget = kSproutBudgetPerCycle;
            const std::size_t n = shadow_.synapse_count;
            for ( std::size_t i = 0u; i < n && budget > 0u; ++i )
            {
                if ( ( i & ( kAbortPollStride - 1u ) ) == 0u && check_abort() )
                {
                    return make_status( Errc::Timeout, "aborted in Phase B (sprout)" );
                }
                const bool candidate = !bit_of( active_.syn_active, i ) && !bit_of( shadow_.syn_active, i ) &&
                                       !bit_of( shadow_.syn_structural_lock, i ) && shadow_.w_init[i] > 0.0;
                if ( candidate )
                {
                    put_bit( shadow_.syn_active, i, true );
                    shadow_.w_late[i] = kSproutWeightFrac * shadow_.w_init[i];
                    shadow_.prune_streak[i] = 0u;
                    --budget;
                }
            }
            return check_abort() ? make_status( Errc::Timeout, "aborted in Phase B (sprout)" ) : Status {};
        }

        // Grows shadow_ to the init() capacity; comp_count scales with neuron_count (exact multiple of cpn_).
        Status BioEngine::sleep_phase_b_neurogenesis() noexcept
        {
            new_comps_ = 0u;
            if ( check_abort() )
            {
                return make_status( Errc::Timeout, "aborted in Phase B (neurogenesis)" );
            }
            const uint16_t grown_n = max_neurons_;
            const uint32_t grown_c = static_cast<uint32_t>( grown_n ) * cpn_;
            if ( grown_n <= shadow_.neuron_count || grown_c > kBioEngineWorstComps )
            {
                return l2_budget_ok_for( shadow_.neuron_count, shadow_.comp_count, shadow_.synapse_count )
                               ? Status {}
                               : make_status( Errc::NoMemory, "Phase B neurogenesis: L2 budget exceeded" );
            }
            if ( !l2_budget_ok_for( grown_n, static_cast<uint16_t>( grown_c ), shadow_.synapse_count ) )
            {
                return make_status( Errc::NoMemory, "Phase B neurogenesis: L2 budget would blow" );
            }
            new_comps_ = static_cast<uint16_t>( grown_c - shadow_.comp_count );
            shadow_.neuron_count = grown_n;
            shadow_.comp_count = static_cast<uint16_t>( grown_c );
            return {};
        }

        // Rebases the conservation reference ONLY by the initial (rest) mass of the compartments neurogenesis added:
        // every compartment starts at rest, so its initial mass is m_total_ref / old_comps. Never by drift.
        Status BioEngine::sleep_phase_b_rebase_ions() noexcept
        {
            if ( check_abort() )
            {
                return make_status( Errc::Timeout, "aborted in Phase B (rebase)" );
            }
            const uint32_t old_comps = static_cast<uint32_t>( shadow_.comp_count ) - new_comps_;
            for ( std::size_t i = 0u; i < kIonCount; ++i )
            {
                const double ref = shadow_.m_total_ref[i];
                const double per_comp = ( old_comps > 0u ) ? ( ref / static_cast<double>( old_comps ) ) : 0.0;
                const double rebased = ref + ( per_comp * static_cast<double>( new_comps_ ) );
                if ( !is_safe_ref_mol( ref ) || !is_safe_ref_mol( rebased ) )
                {
                    return make_status( Errc::Invalid, "Phase B rebase: shadow m_total_ref is not finite and positive" );
                }
                shadow_.m_total_ref[i] = rebased;
            }
            return {};
        }

        // Lock -> re-check abort -> re-check eps_i -> flush structure -> renormalize -> swap -> record under lock.
        Status BioEngine::sleep_phase_c_commit() noexcept
        {
            phase_.store( SleepPhase::kCommitting, std::memory_order_release );
            fire_hook( SleepPhase::kCommitting );
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return errno_status( Errc::Failed, "biocore commit mutex lock failed", lk.rc() );
            }
            if ( faulted_.load( std::memory_order_acquire ) )
            {
                return make_status( Errc::BlowUpDetected, "Phase C refused while engine is faulted" );
            }
            if ( check_abort() )
            {
                return make_status( Errc::Timeout, "aborted in Phase C (pre-commit)" );
            }
            const double eps = std::fabs( compute_eps_i() );
            if ( !( eps <= kEpsIonMaxAbs ) )
            {
                return make_status( Errc::Invalid, "Phase C eps_i not finite or above 1e-9" );
            }
            // The flush is validated before the backend's first write: a refusal leaves the backend untouched.
            const Status flushed = backend_->apply_sleep_synapse_commit(
                    shadow_.syn_active.data(), shadow_.w_late.data(), shadow_.synapse_count, shadow_.prune_streak.data() );
            if ( !flushed.ok() )
            {
                return flushed;
            }
            std::array<double, kIonCount> delta_mol {};
            backend_->run_sleep_ion_renormalize( delta_mol.data() );
            std::swap( active_, shadow_ );
            std::transform( delta_mol.begin(), delta_mol.end(), last_delta_mol_.begin(),
                            []( const double d ) noexcept { return std::isfinite( d ) ? d : 0.0; } );
            committed_w_hot_bytes_ = last_w_hot_bytes_;
            last_run_logged_delta_ = true;
            return {};
        }

        Status BioEngine::run_phases( const SleepProgressFn progress_fn, const void* const progress_ctx ) noexcept
        {
            const auto notify = [progress_fn, progress_ctx]() noexcept {
                if ( progress_fn != nullptr )
                {
                    progress_fn( progress_ctx );
                }
            };
            const Status a = sleep_phase_a_pause();
            if ( !a.ok() )
            {
                return a;
            }
            notify();
            const Status p = sleep_phase_b_prune();
            if ( !p.ok() )
            {
                return p;
            }
            notify();
            const Status g = sleep_phase_b_neurogenesis();
            if ( !g.ok() )
            {
                return g;
            }
            notify();
            const Status s = sleep_phase_b_sprout();
            if ( !s.ok() )
            {
                return s;
            }
            notify();
            const Status r = sleep_phase_b_rebase_ions();
            if ( !r.ok() )
            {
                return r;
            }
            notify();
            return sleep_phase_c_commit();
        }

        Status BioEngine::step_bg_arbiter_locked( const BgArbiterConfig& cfg,
                                                  const BgArbiterInput& in,
                                                  SbfTimingState& sbf,
                                                  BgArbiterStepResult& out,
                                                  const bool use_backend_rpe ) noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return make_status( Errc::Failed, "BioEngine::step_bg_arbiter_locked: lock failed" );
            }
            if ( !initialized_ || backend_ == nullptr )
            {
                return make_status( Errc::Failed, "BioEngine::step_bg_arbiter_locked: not initialized" );
            }
            if ( faulted_.load( std::memory_order_acquire ) )
            {
                return make_status( Errc::Failed, "BioEngine::step_bg_arbiter_locked: engine faulted" );
            }
            if ( phase_.load( std::memory_order_acquire ) != SleepPhase::kIdle )
            {
                return make_status( Errc::Busy, "BioEngine::step_bg_arbiter_locked: sleep consolidation active" );
            }
            BgArbiterInput eff_in = in;
            if ( use_backend_rpe )
            {
                eff_in.rpe = has_pending_social_da_ ? ( pending_social_da_ - pending_social_bg_applied_da_ ) : 0.0;
            }
            const Status st = bg_cognitive_arbiter_step( cfg, eff_in, backend_->bg_state(), sbf, out );
            if ( st.ok() && use_backend_rpe )
            {
                backend_->bg_state().rpe = 0.0;
                if ( has_pending_social_da_ )
                {
                    pending_social_bg_applied_da_ = pending_social_da_;
                }
            }
            return st;
        }

        Status BioEngine::export_bion_v15_locked( const uint64_t generation_id,
                                                  const uint64_t timestamp_ns,
                                                  std::vector<uint8_t>& out ) noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
                return make_status( Errc::Failed, "BioEngine::export_bion_v15_locked lock failed" );
            if ( !initialized_ || backend_ == nullptr )
                return make_status( Errc::Failed, "BioEngine::export_bion_v15_locked before init()" );
            if ( horizon_configured_ )
                return backend_->export_bion_v15_with_horizon( generation_id, timestamp_ns, horizon_, out );
            return backend_->export_bion_v15( generation_id, timestamp_ns, out );
        }

        Status BioEngine::export_bion_v15_locked_noalloc( const uint64_t generation_id,
                                                          const uint64_t timestamp_ns,
                                                          std::vector<uint8_t>& out ) noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
                return make_status( Errc::Failed, "BioEngine::export_bion_v15_locked_noalloc lock failed" );
            if ( !initialized_ || backend_ == nullptr )
                return make_status( Errc::Failed, "BioEngine::export_bion_v15_locked_noalloc before init()" );
            if ( horizon_configured_ )
                return backend_->export_bion_v15_with_horizon_noalloc( generation_id, timestamp_ns, horizon_, out );
            return backend_->export_bion_v15_noalloc( generation_id, timestamp_ns, out );
        }

        Status BioEngine::run_sleep_consolidation() noexcept
        {
            return run_sleep_consolidation( nullptr, nullptr );
        }

        Status BioEngine::run_sleep_consolidation( const SleepAllowFn allow_fn, const void* const allow_ctx ) noexcept
        {
            return run_sleep_consolidation( allow_fn, allow_ctx, nullptr, nullptr );
        }

        Status BioEngine::run_sleep_consolidation( const SleepAllowFn allow_fn,
                                                   const void* const allow_ctx,
                                                   const SleepProgressFn progress_fn,
                                                   const void* const progress_ctx ) noexcept
        {
            SleepPhase expected = SleepPhase::kIdle;
            if ( !phase_.compare_exchange_strong( expected, SleepPhase::kPausing,
                                                  std::memory_order_seq_cst, std::memory_order_acquire ) )
            {
                return make_status( Errc::Busy, "BioEngine::run_sleep_consolidation already running" );
            }
            if ( allow_fn != nullptr && !allow_fn( allow_ctx ) )
            {
                phase_.store( SleepPhase::kIdle, std::memory_order_release );
                return make_status( Errc::Failed, "BioEngine::run_sleep_consolidation refused after phase capture" );
            }
            {
                const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
                if ( !lk.locked() )
                {
                    phase_.store( SleepPhase::kIdle, std::memory_order_release );
                    return errno_status( Errc::Failed, "biocore commit mutex lock failed", lk.rc() );
                }
                if ( !initialized_ || backend_ == nullptr )
                {
                    phase_.store( SleepPhase::kIdle, std::memory_order_release );
                    return make_status( Errc::Failed, "BioEngine::run_sleep_consolidation before init()" );
                }
                if ( faulted_.load( std::memory_order_acquire ) )
                {
                    phase_.store( SleepPhase::kIdle, std::memory_order_release );
                    return make_status( Errc::BlowUpDetected, "BioEngine::run_sleep_consolidation refused while faulted" );
                }
                last_run_logged_delta_ = false;
                last_delta_mol_.fill( 0.0 );
            }
            const Status st = run_phases( progress_fn, progress_ctx );
            phase_.store( SleepPhase::kIdle, std::memory_order_release );
            return st;
        }

        bool BioEngine::try_snapshot_synapse_weights( double* const out_weights,
                                                      uint8_t* const out_active,
                                                      const std::size_t capacity,
                                                      std::size_t& out_count ) const noexcept
        {
            if ( capacity > 0u && ( out_weights == nullptr || out_active == nullptr ) )
            {
                return false;
            }
            const light_ai::platform::PosixTryLockGuard lk( commit_mutex_ );
            if ( !lk.locked() || !initialized_ || backend_ == nullptr )
            {
                return false;
            }
            const std::size_t total =
                std::min<std::size_t>( static_cast<std::size_t>( backend_->active_synapses() ), capacity );
            for ( std::size_t s = 0u; s < total; ++s )
            {
                out_weights[s] = backend_->synapse_weight( s );
                out_active[s] = backend_->synapse_active( s ) ? 1u : 0u;
            }
            out_count = total;
            return true;
        }

        void BioEngine::clear_pending_social_da() noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return;
            }
            pending_social_da_ = 0.0;
            pending_social_bg_applied_da_ = 0.0;
            has_pending_social_da_ = false;
        }

        void BioEngine::set_audit_log( core::AuditLog* const log ) noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return;
            }
            audit_log_ = log;
        }

        void BioEngine::record_audit_locked( const core::AuditEventKind kind, const uint64_t ts_mono_ns,
                                             const uint64_t entity_id, const uint64_t payload_a,
                                             const int64_t payload_b, const uint32_t payload_c,
                                             const uint32_t flags ) noexcept
        {
            if ( audit_log_ != nullptr )
            {
                (void)audit_log_->record( kind, ts_mono_ns, entity_id, payload_a, payload_b, payload_c, flags );
            }
        }

        FastStepConfig BioEngine::merge_pending_social_reward( const FastStepConfig& cfg,
                                                               bool& will_consume ) const noexcept
        {
            will_consume = false;
            if ( !has_pending_social_da_ || ( cfg.da_stdp_gate == 0u ) || !std::isfinite( cfg.da_delta ) )
            {
                return cfg;
            }
            FastStepConfig eff = cfg;
            const double sum_da = std::clamp( static_cast<double>( cfg.da_delta ) + pending_social_da_,
                                              -kDaDeltaClampAbs, kDaDeltaClampAbs );
            eff.da_delta = static_cast<float>( sum_da );
            eff.run_slow_stdp = 1u;
            will_consume = true;
            return eff;
        }

        Status BioEngine::apply_social_reward_locked( const SocialRewardDecodeResult& dec,
                                                      bool& any_clamped ) noexcept
        {
            any_clamped = false;
            if ( !dec.ok )
            {
                record_audit_locked( core::AuditEventKind::SocialRewardRejected, dec.ts_mono_ns, dec.episode_id,
                                     dec.knowledge_id, dec.raw_q16, static_cast<uint32_t>( dec.reject_reason ), 0u );
                return make_status( Errc::Invalid, "BioEngine::queue_social_reward: invalid EventSocialReward payload" );
            }
            if ( faulted_.load( std::memory_order_acquire ) )
            {
                record_audit_locked( core::AuditEventKind::SocialRewardRejected, dec.ts_mono_ns, dec.episode_id,
                                     dec.knowledge_id, dec.raw_q16,
                                     static_cast<uint32_t>( SocialRewardReject::kEngineFaulted ), 0u );
                return make_status( Errc::BlowUpDetected, "BioEngine::queue_social_reward: engine faulted" );
            }
            if ( !initialized_ || ( backend_ == nullptr ) )
            {
                record_audit_locked( core::AuditEventKind::SocialRewardRejected, dec.ts_mono_ns, dec.episode_id,
                                     dec.knowledge_id, dec.raw_q16,
                                     static_cast<uint32_t>( SocialRewardReject::kEngineUninit ), 0u );
                return make_status( Errc::Failed, "BioEngine::queue_social_reward: engine not initialized" );
            }
            const double prev = has_pending_social_da_ ? pending_social_da_ : 0.0;
            const double raw_sum = prev + static_cast<double>( dec.da_delta );
            const double combined = std::clamp( raw_sum, -kDaDeltaClampAbs, kDaDeltaClampAbs );
            any_clamped = dec.clamped || ( combined != raw_sum );
            pending_social_da_ = combined;
            has_pending_social_da_ = true;
            const uint32_t flags = any_clamped ? core::kAuditFlagClamped : 0u;
            record_audit_locked( core::AuditEventKind::SocialRewardApplied, dec.ts_mono_ns, dec.episode_id,
                                 dec.knowledge_id, dec.raw_q16, 0u, flags );
            return {};
        }

        Status BioEngine::queue_social_reward( const ipc::EventSocialReward& ev ) noexcept
        {
            const SocialRewardDecodeResult dec = decode_social_reward_payload( ev );
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return errno_status( Errc::Failed, "BioEngine::queue_social_reward: commit mutex lock failed", lk.rc() );
            }
            bool any_clamped = false;
            return apply_social_reward_locked( dec, any_clamped );
        }

        uint32_t BioEngine::drain_voice_social_rewards( ipc::MpmcRing256<64>& ring, const uint32_t max_msgs,
                                                        SocialRewardDrainStats& out_stats ) noexcept
        {
            out_stats = SocialRewardDrainStats {};
            const uint32_t budget = std::min( max_msgs, kMaxVoiceRingDrainPerCall );
            std::array<SocialRewardDecodeResult, kMaxVoiceRingDrainPerCall> batch {};
            std::array<uint64_t, kMaxVoiceRingDrainPerCall> hdr_packed {};
            uint8_t buf[ipc::kRingPayloadMaxBytes] {};
            uint32_t count = 0u;
            for ( uint32_t i = 0u; i < budget; ++i )
            {
                uint16_t msg_type = 0u;
                uint16_t msg_len = 0u;
                if ( !ipc::ring_try_pop( ring, msg_type, msg_len, buf ) )
                {
                    break;
                }
                batch[count] = decode_event_social_reward( msg_type, msg_len, buf );
                hdr_packed[count] = ( static_cast<uint64_t>( msg_type ) << 16u ) | static_cast<uint64_t>( msg_len );
                ++count;
            }
            out_stats.popped = count;
            if ( count == 0u )
            {
                return 0u;
            }
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                out_stats.rejected = count;
                return count;
            }
            for ( uint32_t i = 0u; i < count; ++i )
            {
                if ( !batch[i].ok )
                {
                    ++out_stats.rejected;
                    record_audit_locked( core::AuditEventKind::SocialRewardRejected, batch[i].ts_mono_ns,
                                         batch[i].episode_id, hdr_packed[i], batch[i].raw_q16,
                                         static_cast<uint32_t>( batch[i].reject_reason ), 0u );
                    continue;
                }
                bool any_clamped = false;
                const Status q_st = apply_social_reward_locked( batch[i], any_clamped );
                if ( q_st.ok() )
                {
                    ++out_stats.accepted;
                    if ( any_clamped )
                    {
                        ++out_stats.clamped;
                    }
                }
                else
                {
                    ++out_stats.rejected;
                }
            }
            return out_stats.popped;
        }

        uint32_t BioEngine::discard_voice_social_rewards( ipc::MpmcRing256<64>& ring, const uint32_t max_msgs,
                                                          const uint64_t ts_mono_ns,
                                                          const SocialRewardReject discard_reason,
                                                          SocialRewardDrainStats& out_stats ) noexcept
        {
            out_stats = SocialRewardDrainStats {};
            const uint32_t budget = std::min( max_msgs, kMaxVoiceRingDrainPerCall );
            std::array<SocialRewardDecodeResult, kMaxVoiceRingDrainPerCall> batch {};
            std::array<uint64_t, kMaxVoiceRingDrainPerCall> hdr_packed {};
            uint8_t buf[ipc::kRingPayloadMaxBytes] {};
            uint32_t count = 0u;
            for ( uint32_t i = 0u; i < budget; ++i )
            {
                uint16_t msg_type = 0u;
                uint16_t msg_len = 0u;
                if ( !ipc::ring_try_pop( ring, msg_type, msg_len, buf ) )
                {
                    break;
                }
                batch[count] = decode_event_social_reward( msg_type, msg_len, buf );
                hdr_packed[count] = ( static_cast<uint64_t>( msg_type ) << 16u ) | static_cast<uint64_t>( msg_len );
                ++count;
            }
            out_stats.popped = count;
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                out_stats.rejected = count;
                return count;
            }
            pending_social_da_ = 0.0;
            pending_social_bg_applied_da_ = 0.0;
            has_pending_social_da_ = false;
            for ( uint32_t i = 0u; i < count; ++i )
            {
                const uint64_t ev_ts = ( batch[i].ts_mono_ns != 0uLL ) ? batch[i].ts_mono_ns : ts_mono_ns;
                const uint64_t payload_a = batch[i].ok ? batch[i].knowledge_id : hdr_packed[i];
                const SocialRewardReject reason =
                    batch[i].ok ? discard_reason : batch[i].reject_reason;
                record_audit_locked( core::AuditEventKind::SocialRewardRejected, ev_ts, batch[i].episode_id,
                                     payload_a, batch[i].raw_q16, static_cast<uint32_t>( reason ), 0u );
                ++out_stats.rejected;
            }
            return out_stats.popped;
        }

        bool BioEngine::has_pending_social_reward() const noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return false;
            }
            return has_pending_social_da_;
        }

        float BioEngine::pending_social_reward_da() const noexcept
        {
            const light_ai::platform::PosixLockGuard lk( commit_mutex_ );
            if ( !lk.locked() )
            {
                return 0.0f;
            }
            return has_pending_social_da_ ? static_cast<float>( pending_social_da_ ) : 0.0f;
        }
    }  // namespace BIOCORE_FLAVOUR_NS

    // ODR marker in outer namespace so mangling is BIOCORE_FLAVOUR_NS-independent.
    void bio_engine_one_flavour_per_binary() noexcept {}
}  // namespace biocore
