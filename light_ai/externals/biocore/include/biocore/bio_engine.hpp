// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/bio_engine.hpp
// Sleep-consolidation orchestrator wrapping CpuNeonFp64Backend (PR-2B). Allocates its two worst-case
// 384N / 1920C / 16384S arenas (active_, shadow_) ONCE in init() -- zero new/delete/unique_ptr on the hot path.
//
// Phase A: under commit_mutex_, fail closed unless live ion drift is finite and <= 1e-9, then snapshot the live
//          backend (ion references, weights, prune streaks, syn_active, structural locks) directly into shadow_
//          without mutating active_ until Phase C commits.
// Phase B: all mutations (prune / sprout / neurogenesis / ion-reference rebase) run exclusively on shadow_; never
//          touches the live backend. abort_flag_ polled every <= 64 iterations; no mutex held.
// Phase C: lock commit_mutex_ FIRST, re-check abort_flag_ (abort -> Errc::Timeout, backend untouched) and live
//          eps_i <= 1e-9, flush the shadow_ synapse structure (pruned and sprouted synapses) into the backend,
//          then run_sleep_ion_renormalize(), swap active_ <-> shadow_ and record ion deltas, all under the lock.
//          The abort flag is never cleared by the engine: the caller clears it (clear_abort()) after a wake.
//          Neurogenesis growth (neuron / comp counts, rebased m_total_ref) is committed to active_ only: the backend
//          arenas are fixed by its init(), so its own dimensions and ion reference stay put, and every Phase A
//          re-snapshots dimensions and references from the backend. Growing the backend is a later stage.
//
// Thread model: the simulation loop steps the backend ONLY through BioEngine::step_fused(), which takes
// commit_mutex_, so Phase A and Phase C are serialized with every live step. The metric accessors also lock it.
// Both mutexes are PosixMutex (no std::system_error): a failed lock returns Errc::Failed from the Status methods
// (run_sleep_consolidation() also restores kIdle), a safe default (0, false, {}) from the accessors, and skips the
// hook in fire_hook().
//
// Backend selection: PR-2B ships only the CPU backend (backend_ is a CpuNeonFp64Backend*); a GPU backend under
// BIOCORE_ENABLE_OPENCL is a later stage and will add its own init() overload.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "biocore/aosoa16_layout.hpp"
#include "biocore/basal_ganglia.hpp"
#include "biocore/bio_invariant_telemetry.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/flavour.hpp"
#include "biocore/grn68.hpp"
#include "biocore/social_reward_bridge.hpp"
#include "core/audit_log.hpp"
#include "core/bion_format.hpp"
#include "core/status.hpp"
#include "platform/posix_mutex.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        enum class SleepPhase : uint8_t
        {
            kIdle = 0,
            kPausing = 1,
            kRebuilding = 2,
            kCommitting = 3,
        };

        // Zero-allocation phase hook: a plain function pointer + opaque context, never std::function. The tests
        // inject request_abort() through this hook to drive KWS-abort coverage inside each Phase A/B/C section.
        using PhaseHook = void ( * )( SleepPhase, void* ) noexcept;
        // Optional post-phase-capture gate: returns false to refuse sleep immediately after phase_ leaves kIdle.
        using SleepAllowFn = bool ( * )( const void* ) noexcept;
        using SleepProgressFn = void ( * )( const void* ) noexcept;

        struct BioEngineShadow
        {
            std::vector<double> m_total_ref;
            std::vector<uint8_t> prune_streak;
            std::vector<double> w_late;
            std::vector<double> w_init;  // snapshot from backend at init/Phase A; used by Phase B pruning
            std::vector<uint64_t> syn_active;
            std::vector<uint64_t> syn_structural_lock;
            uint16_t neuron_count { 0u };
            uint16_t comp_count { 0u };
            uint16_t synapse_count { 0u };
        };

        // Copy of the committed (active_) dimensions, read under commit_mutex_.
        struct BioEngineCounts
        {
            uint16_t neurons { 0u };
            uint16_t comps { 0u };
            uint16_t synapses { 0u };
            uint32_t active_synapses { 0u };
        };

        inline constexpr uint16_t kBioEngineWorstNeurons = 384u;
        inline constexpr uint16_t kBioEngineWorstComps = 1920u;
        inline constexpr uint16_t kBioEngineWorstSynapses = 16384u;
        // 16384 / 64 = 256 lock words (matches cpu_neon_fp64_backend's syn_structural_lock_[256]).
        inline constexpr std::size_t kBioEngineLockWordCount = 256u;

        // Pruning policy: a synapse is pruned when w_late < kPruneFracOfInit * w_init AND prune_streak >=
        // kPruneStreakThreshold AND its structural-lock bit is 0.
        inline constexpr double kPruneFracOfInit = 0.05;
        inline constexpr uint8_t kPruneStreakThreshold = 3u;
        // Sprouting: at most kSproutBudgetPerCycle slots that were already inactive before the cycle (never the ones
        // pruned in the same cycle) are re-activated per cycle, lowest index first, at kSproutWeightFrac * w_init.
        inline constexpr uint32_t kSproutBudgetPerCycle = 64u;
        inline constexpr double kSproutWeightFrac = 0.25;
        // Maximum live relative ion drift accepted by Phase A.
        inline constexpr double kEpsIonMaxAbs = 1.0e-9;
        // Poll abort_flag_ at least every <= 64 iterations during Phase B and replay planning.
        inline constexpr std::size_t kAbortPollStride = 64u;

        // 4-state lock-free atomic FSM for quarantined post-mortem staging (zero RT disk I/O).
        inline constexpr uint32_t kPmSlotEmpty = 0u;
        inline constexpr uint32_t kPmSlotWriting = 1u;
        inline constexpr uint32_t kPmSlotReady = 2u;
        inline constexpr uint32_t kPmSlotDraining = 3u;

        class BioEngine
        {
        public:
            BioEngine() noexcept = default;

            // Reserves active_ and shadow_ to the engine-wide worst case (384N / 1920C / 16384S) and syncs the
            // initial state from backend. max_* are the growth capacity. Validates: backend.initialized(),
            // max_comps > 0, max_neurons in [backend.active_neurons(), 384], max_comps == max_neurons *
            // backend.comps_per_neuron() (comp_count stays an exact multiple of neuron_count), max_syn in
            // [backend.active_synapses(), 16384]. Returns Errc::Busy if init() already succeeded; Errc::NoMemory
            // on allocation failure; Errc::Invalid on constraint violations.
            Status init( CpuNeonFp64Backend& backend, uint16_t max_neurons, uint16_t max_comps, uint16_t max_syn );

            void set_phase_hook( PhaseHook h, void* ctx ) noexcept;
            // Non-owning pointer; caller must keep *log alive until cleared via set_audit_log(nullptr)
            // and externally synchronize concurrent flush() against engine steps/drains.
            void set_audit_log( core::AuditLog* log ) noexcept;

            // Fail-closed EventSocialReward bridge (Q16.16 -> G5 [-0.25, +0.25] DA-STDP clamp, zero heap).
            Status queue_social_reward( const ipc::EventSocialReward& ev ) noexcept;
            uint32_t drain_voice_social_rewards( ipc::MpmcRing256<64>& ring, uint32_t max_msgs,
                                                 SocialRewardDrainStats& out_stats ) noexcept;
            uint32_t discard_voice_social_rewards( ipc::MpmcRing256<64>& ring, uint32_t max_msgs,
                                                   uint64_t ts_mono_ns, SocialRewardReject discard_reason,
                                                   SocialRewardDrainStats& out_stats ) noexcept;
            bool has_pending_social_reward() const noexcept;
            float pending_social_reward_da() const noexcept;

            // Finite-horizon validation contract gate (fail-closed, zero auto-extension, zero error-path mutation).
            Status configure_horizon( const bion::BionHorizonContract& contract ) noexcept;
            Status reset_horizon( uint64_t new_certified_step_start, uint64_t new_valid_horizon_steps ) noexcept;
            bool horizon_configured() const noexcept;
            bion::BionHorizonContract horizon_contract() const noexcept;

            // Live step of the wrapped backend under commit_mutex_ (the only step path while the engine is used).
            Status step_fused( const FastStepConfig& cfg, const SensorySpikeBatch& spikes, FastStepMetrics& out ) noexcept;
            Status step_fused( const FastStepConfig& cfg,
                               const SensorySpikeBatch& spikes,
                               int retina_y8_dma_fd,
                               int retina_release_fence_fd,
                               FastStepMetrics& out ) noexcept;
            // Executes the 5-stage BG cognitive arbiter + SBF step under commit_mutex_ while SleepPhase::kIdle.
            // Returns Errc::Busy during sleep consolidation without mutating BgState or SbfTimingState.
            Status step_bg_arbiter_locked( const BgArbiterConfig& cfg,
                                           const BgArbiterInput& in,
                                           SbfTimingState& sbf,
                                           BgArbiterStepResult& out,
                                           bool use_backend_rpe = false ) noexcept;

            // Pre-NaN blow-up latch & 4-state lock-free quarantined post-mortem handoff (non-RT drain).
            bool faulted() const noexcept { return faulted_.load( std::memory_order_acquire ); }
            uint32_t postmortem_slot_state() const noexcept { return pm_slot_state_.load( std::memory_order_acquire ); }
            uint64_t dropped_postmortem_count() const noexcept
            {
                return dropped_postmortem_count_.load( std::memory_order_relaxed );
            }
            Status reset_fault_latch() noexcept;
            BioInvariantTelemetry last_postmortem_telemetry() const noexcept;
            Status drain_postmortem( const std::string& state_dir, std::string& out_path ) noexcept;

            // Orchestrates the full SLEEP_CONSOLIDATION: pause -> rebuild on shadow_ -> commit. Returns Errc::Ok
            // on normal completion, Errc::Timeout on an abort (the backend is left unmodified: Phase A/B never write
            // it, Phase C re-checks the abort under commit_mutex_ before its first write), Errc::Invalid on a
            // precondition failure (including a non-finite or > 1e-9 live ion drift), Errc::NoMemory on L2 budget
            // breach, Errc::Failed before init().
            Status run_sleep_consolidation() noexcept;
            Status run_sleep_consolidation( SleepAllowFn allow_fn, const void* allow_ctx ) noexcept;
            Status run_sleep_consolidation( SleepAllowFn allow_fn,
                                            const void* allow_ctx,
                                            SleepProgressFn progress_fn,
                                            const void* progress_ctx ) noexcept;
            // Non-blocking snapshot of live synapse weights and active flags under commit_mutex_ (zero heap).
            // Returns false without mutating outputs when commit_mutex_ is busy, uninitialized, or buffers are null.
            bool try_snapshot_synapse_weights( double* out_weights,
                                               uint8_t* out_active,
                                               std::size_t capacity,
                                               std::size_t& out_count ) const noexcept;
            // Serializes .bion v15 export (with horizon contract when configured) under commit_mutex_.
            Status export_bion_v15_locked( uint64_t generation_id,
                                           uint64_t timestamp_ns,
                                           std::vector<uint8_t>& out ) noexcept;
            // Zero-allocation RT export under commit_mutex_: fails closed with Errc::NoMemory if out
            // capacity is smaller than the serialized snapshot.
            Status export_bion_v15_locked_noalloc( uint64_t generation_id,
                                                   uint64_t timestamp_ns,
                                                   std::vector<uint8_t>& out ) noexcept;

            void request_abort() noexcept { abort_flag_.store( true, std::memory_order_release ); }
            void clear_abort() noexcept { abort_flag_.store( false, std::memory_order_release ); }
            void clear_pending_social_da() noexcept;
            float last_da_applied() const noexcept { return last_da_applied_.load( std::memory_order_acquire ); }

            SleepPhase phase() const noexcept { return phase_.load( std::memory_order_seq_cst ); }
            bool abort_requested() const noexcept { return abort_flag_.load( std::memory_order_acquire ); }
            double last_m_delta( std::size_t ion_idx ) const noexcept;
            bool last_run_logged_delta() const noexcept;
            // Copy of the backend's last step_fused invariant telemetry; kInvNonFinite if uninitialized or lock fails.
            BioInvariantTelemetry last_invariant_telemetry() const noexcept;
            BioEngineCounts active_counts() const noexcept;
            double active_m_total_ref( std::size_t ion_idx ) const noexcept;
            uint64_t last_w_hot_bytes() const noexcept;
            Grn68ColdState& grn_cold() noexcept { return grn_cold_; }
            const Grn68ColdState& grn_cold() const noexcept { return grn_cold_; }

        private:
            Status sleep_phase_a_pause() noexcept;
            Status sleep_phase_b_prune() noexcept;
            Status sleep_phase_b_sprout() noexcept;
            Status sleep_phase_b_neurogenesis() noexcept;
            Status sleep_phase_b_rebase_ions() noexcept;
            Status sleep_phase_c_commit() noexcept;
            Status run_phases( SleepProgressFn progress_fn, const void* progress_ctx ) noexcept;

            Status check_horizon_gate( uint32_t fused_k, double dt_ms ) const noexcept;
            Status validate_step_preconditions( const FastStepConfig& cfg ) const noexcept;
            Status handle_blowup_fault( const FastStepConfig& cfg, const BioInvariantTelemetry& tel ) noexcept;
            FastStepConfig merge_pending_social_reward( const FastStepConfig& cfg,
                                                        bool& will_consume ) const noexcept;
            Status apply_social_reward_locked( const SocialRewardDecodeResult& dec, bool& any_clamped ) noexcept;
            void record_audit_locked( core::AuditEventKind kind, uint64_t ts_mono_ns, uint64_t entity_id,
                                      uint64_t payload_a, int64_t payload_b, uint32_t payload_c,
                                      uint32_t flags ) noexcept;
            void fire_hook( SleepPhase ph ) noexcept;
            bool check_abort() const noexcept { return abort_flag_.load( std::memory_order_acquire ); }
            void sync_arena_from_backend( BioEngineShadow& dst ) const noexcept;
            void reset_shadow_from_active() noexcept;
            double compute_eps_i() const noexcept;
            bool l2_budget_ok_for( uint16_t neurons, uint16_t comps, uint32_t synapses ) noexcept;

        private:
            std::atomic<SleepPhase> phase_ { SleepPhase::kIdle };
            std::atomic<bool> abort_flag_ { false };
            light_ai::platform::PosixMutex commit_mutex_;  // backend steps, Phase A snapshot, Phase C commit, metrics
            light_ai::platform::PosixMutex hook_mutex_;    // set_phase_hook / fire_hook synchronization
            BioEngineShadow active_ {};
            BioEngineShadow shadow_ {};
            Grn68ColdState grn_cold_ {};
            PhaseHook phase_hook_ { nullptr };
            void* phase_hook_ctx_ { nullptr };
            CpuNeonFp64Backend* backend_ { nullptr };
            uint16_t max_neurons_ { 0u };
            uint16_t cpn_ { 0u };
            uint32_t ring_depth_ { 0u };
            uint16_t new_comps_ { 0u };  // compartments added by this cycle's neurogenesis (Phase B rebase input)
            bool initialized_ { false };
            bool last_run_logged_delta_ { false };   // guarded by commit_mutex_
            uint64_t last_w_hot_bytes_ { 0uLL };     // guarded by commit_mutex_ once committed (Phase B scratch)
            uint64_t committed_w_hot_bytes_ { 0uLL };  // guarded by commit_mutex_
            std::array<double, kIonCount> last_delta_mol_ {};  // guarded by commit_mutex_
            bion::BionHorizonContract horizon_ {};             // guarded by commit_mutex_
            bool horizon_configured_ { false };                // guarded by commit_mutex_
            CpuRollbackState rollback_ {};                     // pre-allocated in init(); guarded by commit_mutex_
            std::atomic<bool> faulted_ { false };
            std::atomic<bool> rollback_failed_ { false };
            std::atomic<uint32_t> pm_slot_state_ { kPmSlotEmpty };
            std::atomic<uint64_t> dropped_postmortem_count_ { 0uLL };
            BioInvariantTelemetry pm_staging_tel_ {};          // guarded by pm_slot_state_ 4-state FSM
            bion::BionHorizonContract pm_staging_horizon_ {};  // guarded by pm_slot_state_ 4-state FSM
            uint64_t pm_staging_step_idx_ { 0uLL };            // guarded by pm_slot_state_ 4-state FSM
            core::AuditLog* audit_log_ { nullptr };            // non-owning; guarded by commit_mutex_
            double pending_social_da_ { 0.0 };                 // guarded by commit_mutex_
            double pending_social_bg_applied_da_ { 0.0 };      // guarded by commit_mutex_
            bool has_pending_social_da_ { false };             // guarded by commit_mutex_
            std::atomic<float> last_da_applied_ { 0.0f };
        };
    }  // namespace BIOCORE_FLAVOUR_NS

    // ODR marker in outer namespace so mangling is BIOCORE_FLAVOUR_NS-independent.
    void bio_engine_one_flavour_per_binary() noexcept;
}  // namespace biocore
