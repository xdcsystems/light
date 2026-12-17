// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/aosoa16_layout.hpp
// AoSoA-16 tile-aligned L2 budget math, dynamic synapse ceiling, and degraded-mode continuity guard (Master Plan v3.0 s4.2).
#pragma once

#include <cstddef>
#include <cstdint>

#include "core/bion_format.hpp"
#include "core/ipc_contracts.hpp"
#include "core/status.hpp"

namespace biocore
{
    inline constexpr uint32_t kWarpWidth = 16u;
    inline constexpr uint32_t kL2HotBudgetBytes = 786432u;  // 768 KiB inside Mali-G610 1024 KiB L2
    inline constexpr uint32_t kBytesPerPaddedComp = 96u;
    inline constexpr uint32_t kBytesPerSynapse = 36u;
    inline constexpr uint32_t kBytesPerPaddedNeuron = 64u;
    inline constexpr uint32_t kMaxDynamicSynapses384N = 15000u;
    inline constexpr uint32_t kMinProductionConnectomeNeurons = 256u;

    struct BucketSpec
    {
        uint16_t neuron_count = 0u;
        uint16_t comps_per_neuron = 0u;
    };

    struct LayoutBudgetResult
    {
        uint32_t n_padded = 0u;
        uint32_t c_padded = 0u;
        uint32_t ring_bytes = 0u;
        uint32_t w_hot_bytes = 0u;
        uint32_t max_synapses_allowed = 0u;
        bool within_l2_budget = false;
    };

    // Rounds count up to a multiple of 16-wide Valhall warp tiles.
    uint32_t pad_to_warp16( uint32_t count ) noexcept;

    // Delay ring depth = next_pow2(max_axonal_delay_ticks + fused_k), at least 2.
    uint32_t compute_delay_ring_depth( uint32_t max_axonal_delay_ticks, uint32_t fused_k ) noexcept;

    // Computes tile-aligned W_hot and dynamic synapse ceiling for multi-bucket compartment topology.
    LayoutBudgetResult compute_l2_budget( const BucketSpec* buckets,
                                          size_t bucket_count,
                                          uint32_t active_synapses,
                                          uint32_t delay_ring_depth ) noexcept;

    // AoSoA-16 planar tile address: tile = neuron / 16, lane = neuron % 16.
    inline constexpr size_t aosoa16_offset( const uint32_t neuron_idx,
                                            const uint32_t comp_local_idx,
                                            const uint32_t comps_per_neuron ) noexcept
    {
        const size_t tile = static_cast<size_t>( neuron_idx / kWarpWidth );
        const size_t lane = static_cast<size_t>( neuron_idx % kWarpWidth );
        const size_t tile_stride = static_cast<size_t>( comps_per_neuron ) * static_cast<size_t>( kWarpWidth );
        return ( tile * tile_stride ) + ( static_cast<size_t>( comp_local_idx ) * static_cast<size_t>( kWarpWidth ) ) + lane;
    }

    // Continuity law guard: forbids truncating a production 256N..384N connectome to a smaller CPU profile.
    // validate_connectome_continuity rejects truncation with Errc::Invalid; select_gpu_fault_phase returns
    // DegradedFreeze (default) or DegradedSlowTime on GPU failure.
    Status validate_connectome_continuity( uint16_t saved_neurons, uint16_t target_neurons ) noexcept;
    ipc::BioPhase select_gpu_fault_phase( bool allow_slow_time, float& out_time_scale ) noexcept;
}  // namespace biocore
