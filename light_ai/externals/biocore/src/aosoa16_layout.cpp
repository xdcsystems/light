// SPDX-License-Identifier: MIT
// externals/biocore/src/aosoa16_layout.cpp
// AoSoA-16 tile-aligned Mali-G610 L2 budget math and connectome continuity guards.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "biocore/aosoa16_layout.hpp"

namespace
{
    constexpr uint64_t kDelayRingWordsPerSlot = 6uLL;  // 6 x uint64_t = 384 neurons bitmask
    constexpr uint64_t kDelayRingBytesPerSlot = kDelayRingWordsPerSlot * sizeof( uint64_t );
    constexpr uint32_t kMaxPow2U32 = 0x80000000u;

    uint32_t next_pow2_u32( const uint32_t value ) noexcept
    {
        if ( value <= 2u )
        {
            return 2u;
        }
        if ( value > kMaxPow2U32 )
        {
            return 0u;
        }
        uint32_t power = 2u;
        while ( power < value )
        {
            power <<= 1u;
        }
        return power;
    }

    uint64_t saturating_add_u64( const uint64_t a, const uint64_t b, bool& overflow ) noexcept
    {
        const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
        if ( a > ( max_u64 - b ) )
        {
            overflow = true;
            return max_u64;
        }
        return a + b;
    }

    uint64_t saturating_mul_u64( const uint64_t a, const uint64_t b, bool& overflow ) noexcept
    {
        const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
        if ( a != 0uLL && b > ( max_u64 / a ) )
        {
            overflow = true;
            return max_u64;
        }
        return a * b;
    }

    uint64_t pad_to_warp16_u64( const uint64_t count, bool& overflow ) noexcept
    {
        if ( count == 0uLL )
        {
            return 0uLL;
        }
        const uint64_t warp = biocore::kWarpWidth;
        const uint64_t rem = count % warp;
        if ( rem == 0uLL )
        {
            return count;
        }
        return saturating_add_u64( count, warp - rem, overflow );
    }

    uint32_t saturate_u32( const uint64_t value, bool& overflow ) noexcept
    {
        const uint64_t max_u32 = std::numeric_limits<uint32_t>::max();
        if ( value > max_u32 )
        {
            overflow = true;
            return std::numeric_limits<uint32_t>::max();
        }
        return static_cast<uint32_t>( value );
    }
}  // namespace

namespace biocore
{
    uint32_t pad_to_warp16( const uint32_t count ) noexcept
    {
        if ( count == 0u )
        {
            return 0u;
        }
        if ( count > ( std::numeric_limits<uint32_t>::max() - ( kWarpWidth - 1u ) ) )
        {
            return 0u;
        }
        const uint32_t rem = count % kWarpWidth;
        if ( rem == 0u )
        {
            return count;
        }
        return count + ( kWarpWidth - rem );
    }

    uint32_t compute_delay_ring_depth( const uint32_t max_axonal_delay_ticks, const uint32_t fused_k ) noexcept
    {
        const uint64_t sum = static_cast<uint64_t>( max_axonal_delay_ticks ) + static_cast<uint64_t>( fused_k );
        if ( sum > kMaxPow2U32 )
        {
            return 0u;
        }
        return next_pow2_u32( static_cast<uint32_t>( sum ) );
    }

    LayoutBudgetResult compute_l2_budget( const BucketSpec* const buckets,
                                          const size_t bucket_count,
                                          const uint32_t active_synapses,
                                          const uint32_t delay_ring_depth ) noexcept
    {
        LayoutBudgetResult res{};
        if ( ( buckets == nullptr && bucket_count > 0u ) || delay_ring_depth == 0u )
        {
            return res;
        }

        uint64_t total_neurons = 0uLL;
        uint64_t c_padded = 0uLL;
        bool overflow = false;

        for ( size_t i = 0u; i < bucket_count; ++i )
        {
            const uint64_t nb = buckets[i].neuron_count;
            const uint64_t cb = buckets[i].comps_per_neuron;
            const uint64_t nb_padded = pad_to_warp16_u64( nb, overflow );
            const uint64_t bucket_comps = saturating_mul_u64( nb_padded, cb, overflow );
            total_neurons = saturating_add_u64( total_neurons, nb, overflow );
            c_padded = saturating_add_u64( c_padded, bucket_comps, overflow );
        }

        const uint64_t n_padded = pad_to_warp16_u64( total_neurons, overflow );
        const uint64_t ring_bytes = static_cast<uint64_t>( delay_ring_depth ) * kDelayRingBytesPerSlot;
        const uint64_t comp_bytes = saturating_mul_u64( kBytesPerPaddedComp, c_padded, overflow );
        const uint64_t neuron_bytes = saturating_mul_u64( kBytesPerPaddedNeuron, n_padded, overflow );
        const uint64_t syn_bytes = static_cast<uint64_t>( kBytesPerSynapse ) * static_cast<uint64_t>( active_synapses );
        const uint64_t fixed_bytes =
            saturating_add_u64( saturating_add_u64( comp_bytes, neuron_bytes, overflow ), ring_bytes, overflow );
        const uint64_t w_hot_bytes = saturating_add_u64( fixed_bytes, syn_bytes, overflow );

        res.n_padded = saturate_u32( n_padded, overflow );
        res.c_padded = saturate_u32( c_padded, overflow );
        res.ring_bytes = saturate_u32( ring_bytes, overflow );
        res.w_hot_bytes = saturate_u32( w_hot_bytes, overflow );

        if ( !overflow && fixed_bytes < kL2HotBudgetBytes )
        {
            const uint64_t by_budget = ( kL2HotBudgetBytes - fixed_bytes ) / kBytesPerSynapse;
            const uint64_t pool_cap =
                ( total_neurons > kMinProductionConnectomeNeurons ) ? kMaxDynamicSynapses384N : bion::kMaxSynapsesPool;
            res.max_synapses_allowed = static_cast<uint32_t>( std::min( by_budget, pool_cap ) );
        }
        res.within_l2_budget =
            !overflow && ( w_hot_bytes <= kL2HotBudgetBytes ) && ( active_synapses <= res.max_synapses_allowed );
        return res;
    }

    Status validate_connectome_continuity( const uint16_t saved_neurons, const uint16_t target_neurons ) noexcept
    {
        if ( target_neurons == 0u || target_neurons > bion::kMaxNeuronsPool )
        {
            return make_status( Errc::Invalid, "biocore target_neurons out of pool bounds" );
        }
        if ( saved_neurons >= kMinProductionConnectomeNeurons && target_neurons < saved_neurons )
        {
            return make_status( Errc::Invalid, "biocore connectome truncation forbidden; use DegradedFreeze or DegradedSlowTime" );
        }
        return {};
    }

    ipc::BioPhase select_gpu_fault_phase( const bool allow_slow_time, float& out_time_scale ) noexcept
    {
        if ( allow_slow_time )
        {
            out_time_scale = 0.25f;
            return ipc::BioPhase::DegradedSlowTime;
        }
        out_time_scale = 0.0f;
        return ipc::BioPhase::DegradedFreeze;
    }
}  // namespace biocore
