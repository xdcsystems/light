// SPDX-License-Identifier: MIT
// externals/biocore/src/basal_ganglia.cpp

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>

#include "biocore/basal_ganglia.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        namespace
        {
            void recompute_bg_outputs( BgState& st ) noexcept
            {
                std::copy_n( st.no_go.begin(), kBgChannelCount, st.stn_gpe.begin() );
                const double sum_go = std::accumulate( st.go.begin(), st.go.end(), 0.0 );
                const double sum_no_go = std::accumulate( st.no_go.begin(), st.no_go.end(), 0.0 );
                const double n = static_cast<double>( kBgChannelCount );
                st.stn_gpe[kBgStnGlobalSlot] = kBgStnGain * ( sum_no_go / n );
                st.stn_gpe[kBgMeanGoSlot] = sum_go / n;
                const double stn_global = st.stn_gpe[kBgStnGlobalSlot];
                std::transform( st.go.begin(), st.go.end(), st.stn_gpe.begin(), st.gpi.begin(),
                                [stn_global]( const double go, const double gpe ) noexcept {
                                    return go - gpe - stn_global;
                                } );
            }

            bool has_valid_eligibility_inputs( const BgState& st,
                                               const std::array<double, kBgChannelCount>& eligibility,
                                               const double rpe ) noexcept
            {
                if ( !std::isfinite( rpe ) )
                {
                    return false;
                }
                const auto is_finite_double = []( const double v ) noexcept { return std::isfinite( v ); };
                const auto is_valid_elig = []( const double e ) noexcept { return std::isfinite( e ) && e >= 0.0; };
                return std::all_of( eligibility.begin(), eligibility.end(), is_valid_elig ) &&
                       std::all_of( st.go.begin(), st.go.end(), is_finite_double ) &&
                       std::all_of( st.no_go.begin(), st.no_go.end(), is_finite_double );
            }
        }  // namespace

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
            for ( std::size_t i = 0u; i < kBgChannelCount; ++i )
            {
                const double go = std::isfinite( st.go[i] ) ? st.go[i] : 0.0;
                const double no_go = std::isfinite( st.no_go[i] ) ? st.no_go[i] : 0.0;
                st.go[i] = std::clamp( go + ( kBgRpeLearnRate * st.rpe ), 0.0, 1.0 );
                st.no_go[i] = std::clamp( no_go - ( kBgRpeLearnRate * st.rpe ), 0.0, 1.0 );
            }
            recompute_bg_outputs( st );
        }

        void bg_update_eligible( BgState& st,
                                 const std::array<double, kBgChannelCount>& eligibility,
                                 const double rpe ) noexcept
        {
            if ( !has_valid_eligibility_inputs( st, eligibility, rpe ) )
            {
                return;
            }
            const double sanitized_rpe = std::clamp( rpe, -1.0, 1.0 );
            st.rpe = sanitized_rpe;
            for ( std::size_t i = 0u; i < kBgChannelCount; ++i )
            {
                const double e_i = std::clamp( eligibility[i], 0.0, 1.0 );
                const double delta = kBgRpeLearnRate * sanitized_rpe * e_i;
                st.go[i] = std::clamp( st.go[i] + delta, 0.0, 1.0 );
                st.no_go[i] = std::clamp( st.no_go[i] - delta, 0.0, 1.0 );
            }
            recompute_bg_outputs( st );
        }

        void bg_update_channel( BgState& st, const std::size_t channel, const double rpe ) noexcept
        {
            if ( channel >= kBgChannelCount )
            {
                return;
            }
            std::array<double, kBgChannelCount> eligibility {};
            eligibility[channel] = 1.0;
            bg_update_eligible( st, eligibility, rpe );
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
                st.gpi.fill( 0.0 );
                return;
            }

            const double threshold = st.conflict_threshold;
            const auto over = std::count_if( st.go.begin(), st.go.end(), [threshold]( const double go ) noexcept {
                return std::isfinite( go ) && go > threshold;
            } );
            if ( over < 2 )
            {
                return;
            }
            // Deterministic in-place brake: zero every GPi disinhibition slot.
            st.gpi.fill( 0.0 );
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
