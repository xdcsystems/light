// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/bio_engine.hpp
// Sleep-consolidation orchestrator wrapping CpuNeonFp64Backend. Allocates its two 384N/1920C/16384S arenas
// (active_, shadow_) ONCE in init() -- zero new/delete/unique_ptr on the hot path. Phase B mutations happen
// strictly on shadow_; Phase C performs an O(1) swap. Abort is polled every <= 64 elements in Phase B loops via
// a zero-allocation function-pointer PhaseHook (no std::function, no allocation anywhere).
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/flavour.hpp"
#include "biocore/grn68.hpp"
#include "core/bion_format.hpp"
#include "core/status.hpp"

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

        struct BioEngineShadow
        {
            std::vector<double> m_total_ref;
            std::vector<uint8_t> prune_streak;
            std::vector<double> w_late;
            std::vector<uint64_t> syn_structural_lock;
            uint16_t neuron_count { 0u };
            uint16_t comp_count { 0u };
            uint16_t synapse_count { 0u };
        };

        inline constexpr uint16_t kBioEngineWorstNeurons = 384u;
        inline constexpr uint16_t kBioEngineWorstComps = 1920u;
        inline constexpr uint16_t kBioEngineWorstSynapses = 16384u;
        // >=1 structural-lock word per synapse-block of 64; worst case 16384 / 64 = 256 words. Rounded up to the
        // same 256 words the backend itself holds (cpu_neon_fp64_backend.hpp: syn_structural_lock_[256]).
        inline constexpr std::size_t kBioEngineLockWordCount = 256u;

        // Pruning policy: a synapse is pruned when w_late < kPruneFracOfInit * w_init AND prune_streak >=
        // kPruneStreakThreshold AND its structural-lock bit is 0.
        inline constexpr double kPruneFracOfInit = 0.05;
        inline constexpr uint8_t kPruneStreakThreshold = 3u;

        class BioEngine
        {
        public:
            BioEngine() noexcept = default;

            // Reserves active_ and shadow_ to the engine-wide worst case (384N / 1920C / 16384S). After this call
            // the hot path never (re)allocates. Returns Errc::Invalid on a bad backend reference or size above
            // worst case; Errc::Busy if init() has already succeeded.
            Status init( CpuNeonFp64Backend& backend, uint16_t max_neurons, uint16_t max_comps, uint16_t max_syn ) noexcept;

            void set_phase_hook( PhaseHook h, void* ctx ) noexcept;

            // Orchestrates the full SLEEP_CONSOLIDATION: pause -> rebuild on shadow_ -> commit. Returns Errc::Ok
            // on normal completion, Errc::Timeout on an abort, Errc::Invalid on a precondition failure (Phase A
            // ion-drift sanity, L2 budget breach), and leaves active_ intact on anything but Errc::Ok. On an
            // abort between Phase A and Phase C the shadow arena is simply discarded (no partial mutation lands).
            Status run_sleep_consolidation() noexcept;

            void request_abort() noexcept { abort_flag_.store( true, std::memory_order_release ); }
            void clear_abort() noexcept { abort_flag_.store( false, std::memory_order_release ); }

            SleepPhase phase() const noexcept { return phase_.load( std::memory_order_acquire ); }
            bool abort_requested() const noexcept { return abort_flag_.load( std::memory_order_acquire ); }
            double last_m_delta( std::size_t ion_idx ) const noexcept;
            bool last_run_logged_delta() const noexcept { return last_run_logged_delta_; }
            Grn68ColdState& grn_cold() noexcept { return grn_cold_; }
            const Grn68ColdState& grn_cold() const noexcept { return grn_cold_; }
            const BioEngineShadow& active_shadow() const noexcept { return active_; }

        private:
            Status sleep_phase_a_pause() noexcept;
            Status sleep_phase_b_prune() noexcept;
            Status sleep_phase_b_sprout() noexcept;
            Status sleep_phase_b_neurogenesis() noexcept;
            Status sleep_phase_b_rebase_ions() noexcept;
            Status sleep_phase_c_commit() noexcept;

            void fire_hook( SleepPhase ph ) noexcept;
            bool check_abort() const noexcept { return abort_flag_.load( std::memory_order_acquire ); }
            void reset_shadow_from_active() noexcept;
            double compute_eps_i( std::size_t ion_idx ) const noexcept;
            bool l2_budget_ok_for( uint16_t neurons, uint16_t comps, uint16_t synapses ) const noexcept;

        private:
            std::atomic<SleepPhase> phase_ { SleepPhase::kIdle };
            std::atomic<bool> abort_flag_ { false };
            BioEngineShadow active_ {};
            BioEngineShadow shadow_ {};
            Grn68ColdState grn_cold_ {};
            PhaseHook phase_hook_ { nullptr };
            void* phase_hook_ctx_ { nullptr };
            CpuNeonFp64Backend* backend_ { nullptr };
            bool initialized_ { false };
            bool last_run_logged_delta_ { false };
            std::array<double, kIonCount> last_delta_mol_ {};
        };

        void bio_engine_one_flavour_per_binary() noexcept;
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
