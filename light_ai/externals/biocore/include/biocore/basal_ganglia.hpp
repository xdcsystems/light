// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/basal_ganglia.hpp
// Basal-ganglia action-selection primitives (D1 Go / D2 NoGo / GPi disinhibition / STN-GPe brake) over 5 motor
// channels, as a 48-neuron slice strictly inside the 256N production connectome. Deterministic FP64, noexcept,
// ties broken by lowest-channel-index first; a channel below theta_go or with gpi <= 0 produces kQuietWatch.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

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
        // Motor / gating slice [kBgMotorSliceBegin, kBgMotorSliceEnd) = [208, 256): every synapse whose pre neuron or
        // post compartment lies in it carries FLAG_STRUCTURAL_LOCK (syn_structural_lock bit) in CpuNeonFp64Backend,
        // so sleep pruning can never remove the BG circuit.
        inline constexpr uint16_t kBgMotorSliceBegin = kBgBaseNeuron;
        inline constexpr uint16_t kBgMotorSliceEnd = kBgBaseNeuron + kBgSliceSize;
        inline constexpr std::size_t kBgStnGpeSlots = 8u;
        // stn_gpe[] layout: [0, kBgChannelCount) per-channel GPe activity, then global STN drive, then mean Go.
        inline constexpr std::size_t kBgStnGlobalSlot = kBgChannelCount;
        inline constexpr std::size_t kBgMeanGoSlot = kBgChannelCount + 1u;
        inline constexpr double kBgRpeLearnRate = 0.1;
        inline constexpr double kBgStnGain = 0.5;

        static_assert( kBgBaseNeuron + kBgSliceSize <= kMinProductionConnectomeNeurons,
                       "BG 48N slice must lie strictly inside the 256N production connectome" );
        static_assert( kBgStnGpeSlots >= kBgChannelCount + 2u,
                       "stn_gpe[] must hold per-channel GPe slots plus global STN and mean Go slots" );

        struct BgState
        {
            double rpe{ 0.0 };
            std::array<double, kBgChannelCount> go{};
            std::array<double, kBgChannelCount> no_go{};
            // gpi[i]: GPi disinhibition signal for channel i. Positive = disinhibited (thalamus free to fire).
            // apply_stn_gpe_conflict_brake() zeroes all gpi[] when >= 2 channels conflict: no channel is
            // disinhibited -> select_action() must return kQuietWatch.
            std::array<double, kBgChannelCount> gpi{};
            std::array<double, kBgStnGpeSlots> stn_gpe{};
            double theta_go{ 0.55 };
            double conflict_threshold{ 0.80 };
        };

        static_assert( sizeof( BgState ) == 208u, "BgState ABI must remain 208 bytes for .bion v15 serialization" );
        static_assert( sizeof( BgState ) == ( 3u + ( 3u * kBgChannelCount ) + kBgStnGpeSlots ) * sizeof( double ),
                       "BgState must contain zero implicit padding bytes" );
        static_assert( std::is_trivially_copyable_v<BgState>, "BgState must remain trivially copyable" );

        // Clamp-sanitize RPE = received - expected. NaN or +-inf becomes 0.0; otherwise clamped to [-1, 1].
        double compute_rpe( double expected, double received ) noexcept;

        // One global BG update with a sanitized RPE (compute_rpe() rules): st.rpe = rpe; D1 Go potentiates and D2
        // NoGo depresses on +RPE (go[i] += lr*rpe, no_go[i] -= lr*rpe, both clamped to [0, 1]); stn_gpe[i] = no_go[i]
        // (GPe), stn_gpe[kBgStnGlobalSlot] = kBgStnGain * mean(no_go) (hyperdirect STN), stn_gpe[kBgMeanGoSlot] =
        // mean(go); gpi[i] = go[i] - stn_gpe[i] - stn_gpe[kBgStnGlobalSlot] (> 0 = disinhibited). Non-finite go /
        // no_go entries are reset to 0 first. Deterministic, noexcept.
        void bg_update( BgState& st, double rpe ) noexcept;

        // Three-factor per-channel BG credit assignment: scales the D1/D2 update by each channel's clamped
        // eligibility[i] in [0, 1], eliminating cross-channel lock-in. Recomputes stn_gpe[] (including the global
        // hyperdirect STN drive) and gpi[] on every valid call (superseding any prior conflict brake). Fail-closed
        // with zero state mutation when rpe is non-finite, any eligibility[i] is non-finite or < 0.0, or any
        // st.go[i] / st.no_go[i] is non-finite.
        void bg_update_eligible( BgState& st,
                                 const std::array<double, kBgChannelCount>& eligibility,
                                 double rpe ) noexcept;

        // Convenience one-hot per-channel BG credit assignment for a single selected channel in [0, kBgChannelCount).
        // Fail-closed with zero state mutation when channel >= kBgChannelCount or any bg_update_eligible()
        // precondition fails.
        void bg_update_channel( BgState& st, std::size_t channel, double rpe ) noexcept;

        // Scans ALL channels and returns the one with the highest go[] among the eligible ones (go[i] finite and >
        // theta_go, gpi[i] finite and > 0); ties keep the lowest index. Returns kQuietWatch when no channel is
        // eligible, or when theta_go or rpe is non-finite (non-finite control input). Does not mutate st.
        core::BgActionDirective select_action( const BgState& st ) noexcept;

        // Count of go[] entries > conflict_threshold: if >= 2, zero every gpi[] slot to suppress disinhibition
        // (hyperdirect STN-GPe brake). Deterministic ordering, noexcept, in-place on st. After this call,
        // select_action() will return kQuietWatch because all gpi[] are 0.
        // NaN conflict_threshold is treated as a fail-safe: brake fires immediately (all gpi[] zeroed).
        void apply_stn_gpe_conflict_brake( BgState& st ) noexcept;

        // Sets the bits of syn_structural_lock that cover the core BG circuit synapses (D1/D2/GPi/STN/GPe
        // pathways). bg_synapse_indices is a caller-owned array of synapse indices in [0, 256*64); n <= 16384.
        // Out-of-range indices are skipped silently (defense-in-depth against caller error).
        void mark_structural_lock( std::array<uint64_t, 256>& syn_structural_lock,
                                   const uint16_t* bg_synapse_indices,
                                   std::size_t n ) noexcept;
    }  // namespace BIOCORE_FLAVOUR_NS

    // ODR marker in outer namespace: mangling is BIOCORE_FLAVOUR_NS-independent, so double-link fails at link time.
    void basal_ganglia_one_flavour_per_binary() noexcept;
}  // namespace biocore
