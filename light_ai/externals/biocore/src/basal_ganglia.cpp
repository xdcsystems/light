// SPDX-License-Identifier: MIT
// externals/biocore/src/basal_ganglia.cpp

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "biocore/basal_ganglia.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        double compute_rpe( const double expected, const double received ) noexcept
        {
            if ( !std::isfinite( expected ) || !std::isfinite( received ) )
            {
                return 0.0;
            }
            const double raw = received - expected;
            return std::clamp( raw, -1.0, 1.0 );
        }

        void bg_update( BgState& st, const double rpe ) noexcept
        {
            st.rpe = std::isfinite( rpe ) ? std::clamp( rpe, -1.0, 1.0 ) : 0.0;
            double sum_go = 0.0;
            double sum_no_go = 0.0;
            for ( std::size_t i = 0u; i < kBgChannelCount; ++i )
            {
                const double go = std::isfinite( st.go[i] ) ? st.go[i] : 0.0;
                const double no_go = std::isfinite( st.no_go[i] ) ? st.no_go[i] : 0.0;
                st.go[i] = std::clamp( go + ( kBgRpeLearnRate * st.rpe ), 0.0, 1.0 );
                st.no_go[i] = std::clamp( no_go - ( kBgRpeLearnRate * st.rpe ), 0.0, 1.0 );
                st.stn_gpe[i] = st.no_go[i];
                sum_go += st.go[i];
                sum_no_go += st.no_go[i];
            }
            const double n = static_cast<double>( kBgChannelCount );
            st.stn_gpe[kBgStnGlobalSlot] = kBgStnGain * ( sum_no_go / n );
            st.stn_gpe[kBgMeanGoSlot] = sum_go / n;
            for ( std::size_t i = 0u; i < kBgChannelCount; ++i )
            {
                st.gpi[i] = st.go[i] - st.stn_gpe[i] - st.stn_gpe[kBgStnGlobalSlot];
            }
        }

        core::BgActionDirective select_action( const BgState& st ) noexcept
        {
            // Non-finite control input: fail-safe to kQuietWatch (no action without a valid threshold / RPE).
            if ( !std::isfinite( st.theta_go ) || !std::isfinite( st.rpe ) )
            {
                return core::BgActionDirective::kQuietWatch;
            }
            double best = -std::numeric_limits<double>::infinity();
            std::size_t best_idx = kBgChannelCount;
            // Every channel is evaluated: an inhibited channel (gpi <= 0) is skipped, never a reason to stop.
            for ( std::size_t i = 0u; i < kBgChannelCount; ++i )
            {
                const double v = st.go[i];
                const double g = st.gpi[i];
                const bool eligible = std::isfinite( v ) && v > st.theta_go && std::isfinite( g ) && g > 0.0;
                if ( eligible && v > best )
                {
                    best = v;
                    best_idx = i;
                }
            }
            if ( best_idx == kBgChannelCount )
            {
                return core::BgActionDirective::kQuietWatch;
            }
            // Channel i -> enumerator (kChannel0 + i) by construction of the enum.
            return static_cast<core::BgActionDirective>(
                    static_cast<uint8_t>( core::BgActionDirective::kChannel0 ) + static_cast<uint8_t>( best_idx ) );
        }

        void apply_stn_gpe_conflict_brake( BgState& st ) noexcept
        {
            // NaN conflict_threshold: fail-safe -- fire the brake unconditionally.
            if ( !std::isfinite( st.conflict_threshold ) )
            {
                for ( std::size_t i = 0u; i < kBgChannelCount; ++i )
                {
                    st.gpi[i] = 0.0;
                }
                return;
            }

            std::size_t over = 0u;
            for ( std::size_t i = 0u; i < kBgChannelCount; ++i )
            {
                if ( std::isfinite( st.go[i] ) && st.go[i] > st.conflict_threshold )
                {
                    ++over;
                }
            }
            if ( over < 2u )
            {
                return;
            }
            // Deterministic in-place brake: zero every GPi disinhibition slot, in ascending order.
            for ( std::size_t i = 0u; i < kBgChannelCount; ++i )
            {
                st.gpi[i] = 0.0;
            }
        }

        void mark_structural_lock(
                std::array<uint64_t, 256>& syn_structural_lock, const uint16_t* const bg_synapse_indices,
                const std::size_t n ) noexcept
        {
            if ( bg_synapse_indices == nullptr )
            {
                return;
            }
            constexpr std::size_t k_total_bits = 256u * 64u;
            for ( std::size_t i = 0u; i < n; ++i )
            {
                const std::size_t bit = static_cast<std::size_t>( bg_synapse_indices[i] );
                if ( bit >= k_total_bits )
                {
                    continue;
                }
                const std::size_t word = bit >> 6u;
                const std::size_t slot = bit & 63u;
                syn_structural_lock[word] |= ( static_cast<uint64_t>( 1u ) << slot );
            }
        }
    }  // namespace BIOCORE_FLAVOUR_NS

    void basal_ganglia_one_flavour_per_binary() noexcept {}
}  // namespace biocore
