// SPDX-License-Identifier: MIT
// externals/biocore/src/aosoa16_layout.cpp
// AoSoA-16 tile-aligned Mali-G610 L2 budget math and connectome continuity guards.

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "biocore/aosoa16_layout.hpp"

namespace
{
    constexpr uint32_t kDelayRingWordsPerSlot = 6u;  // 6 x uint64_t = 384 neurons bitmask
    constexpr uint32_t kDelayRingBytesPerSlot = kDelayRingWordsPerSlot * static_cast<uint32_t>( sizeof( uint64_t ) );

    uint32_t next_pow2_u32( const uint32_t value ) noexcept
    {
        if ( value <= 2u )
        {
            return 2u;
        }
        uint32_t power = 2u;
        while ( power < value && power < ( 1u << 30u ) )
        {
            power <<= 1u;
        }
        return power;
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
        const uint32_t rem = count % kWarpWidth;
        if ( rem == 0u )
        {
            return count;
        }
        return count + ( kWarpWidth - rem );
    }

    uint32_t compute_delay_ring_depth( const uint32_t max_axonal_delay_ticks, const uint32_t fused_k ) noexcept
    {
        return next_pow2_u32( max_axonal_delay_ticks + fused_k );
    }

    LayoutBudgetResult compute_l2_budget( const BucketSpec* const buckets,
                                          const size_t bucket_count,
                                          const uint32_t active_synapses,
                                          const uint32_t delay_ring_depth ) noexcept
    {
        LayoutBudgetResult res{};
        uint32_t total_neurons = 0u;
        uint32_t c_padded = 0u;

        if ( buckets != nullptr )
        {
            for ( size_t i = 0u; i < bucket_count; ++i )
            {
                const uint32_t nb = buckets[i].neuron_count;
                const uint32_t cb = buckets[i].comps_per_neuron;
                total_neurons += nb;
                c_padded += pad_to_warp16( nb ) * cb;
            }
        }

        res.n_padded = pad_to_warp16( total_neurons );
        res.c_padded = c_padded;
        res.ring_bytes = delay_ring_depth * kDelayRingBytesPerSlot;

        const uint32_t fixed_bytes =
            ( kBytesPerPaddedComp * res.c_padded ) + ( kBytesPerPaddedNeuron * res.n_padded ) + res.ring_bytes;
        res.w_hot_bytes = fixed_bytes + ( kBytesPerSynapse * active_synapses );

        if ( fixed_bytes < kL2HotBudgetBytes )
        {
            const uint32_t by_budget = ( kL2HotBudgetBytes - fixed_bytes ) / kBytesPerSynapse;
            const uint32_t pool_cap =
                ( total_neurons > kMinProductionConnectomeNeurons ) ? kMaxDynamicSynapses384N : bion::kMaxSynapsesPool;
            res.max_synapses_allowed = std::min( by_budget, pool_cap );
        }
        res.within_l2_budget = ( res.w_hot_bytes <= kL2HotBudgetBytes ) && ( active_synapses <= res.max_synapses_allowed );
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
