// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/basal_ganglia.hpp
// Basal-ganglia action-selection primitives (D1 Go / D2 NoGo / GPi disinhibition / STN-GPe brake) over 5 motor
// channels, as a 48-neuron slice strictly inside the 256N production connectome. Deterministic FP64, noexcept,
// ties broken by lowest-channel-index first; a channel below theta_go produces BgActionDirective::kQuietWatch.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "biocore/aosoa16_layout.hpp"
#include "biocore/flavour.hpp"
#include "core/bg_action_directive.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        // The 48N BG slice lives at [kBgBaseNeuron, kBgBaseNeuron + 48). Pick 208 so [208, 256) occupies the top
        // of the 256N production connectome and stays disjoint from the neurogenesis pool [256, 384): neurogenesis
        // extends the connectome without ever touching BG indices.
        inline constexpr uint16_t kBgBaseNeuron = 208u;
        inline constexpr uint16_t kBgSliceSize = 48u;
        inline constexpr uint16_t kBgChannelCount = 5u;

        static_assert( kBgBaseNeuron + kBgSliceSize <= kMinProductionConnectomeNeurons,
                       "BG 48N slice must lie strictly inside the 256N production connectome" );

        struct BgState
        {
            double rpe{ 0.0 };
            std::array<double, kBgChannelCount> go{};
            std::array<double, kBgChannelCount> no_go{};
            std::array<double, kBgChannelCount> gpi{};
            std::array<double, 8> stn_gpe{};
            double theta_go{ 0.55 };
            double conflict_threshold{ 0.80 };
        };

        // Clamp-sanitize RPE = received - expected. NaN or +-inf becomes 0.0; otherwise clamped to [-1, 1].
        double compute_rpe( double expected, double received ) noexcept;

        // Deterministic lowest-channel-index tie-break. Returns kQuietWatch if no channel exceeds theta_go after
        // the STN-GPe brake has (or has not) run. Reads st.go, st.theta_go; does not mutate.
        core::BgActionDirective select_action( const BgState& st ) noexcept;

        // Count of go[] entries > conflict_threshold: if >= 2, zero every gpi[] slot to suppress disinhibition.
        // Deterministic ordering, noexcept, in-place on st.
        void apply_stn_gpe_conflict_brake( BgState& st ) noexcept;

        // Sets the bits of syn_structural_lock that cover the core BG circuit synapses (D1/D2/GPi/STN/GPe
        // pathways). bg_synapse_indices is a caller-owned array of synapse indices in [0, 256*64); n <= 16384.
        // Out-of-range indices are skipped silently (defense-in-depth against caller error).
        void mark_structural_lock( std::array<uint64_t, 256>& syn_structural_lock,
                                   const uint16_t* bg_synapse_indices,
                                   std::size_t n ) noexcept;

        void basal_ganglia_one_flavour_per_binary() noexcept;
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
