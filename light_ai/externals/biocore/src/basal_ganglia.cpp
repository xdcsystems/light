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

        core::BgActionDirective select_action( const BgState& st ) noexcept
        {
            double best = -std::numeric_limits<double>::infinity();
            std::size_t best_idx = kBgChannelCount;
            // Deterministic lowest-index-first scan: a tie keeps the smaller channel.
            for ( std::size_t i = 0u; i < kBgChannelCount; ++i )
            {
                const double v = st.go[i];
                if ( std::isfinite( v ) && v > best )
                {
                    best = v;
                    best_idx = i;
                }
            }
            if ( best_idx == kBgChannelCount )
            {
                return core::BgActionDirective::kQuietWatch;
            }
            if ( !( best > st.theta_go ) )
            {
                return core::BgActionDirective::kQuietWatch;
            }
            // Channel i -> enumerator (kChannel0 + i) by construction of the enum.
            return static_cast<core::BgActionDirective>(
                    static_cast<uint8_t>( core::BgActionDirective::kChannel0 ) + static_cast<uint8_t>( best_idx ) );
        }

        void apply_stn_gpe_conflict_brake( BgState& st ) noexcept
        {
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
                std::array<uint64_t, 256>& syn_structural_lock, const uint16_t* const bg_synapse_indices, const std::size_t n ) noexcept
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

        void basal_ganglia_one_flavour_per_binary() noexcept {}
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
