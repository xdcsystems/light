// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/mali_ocl3_backend.hpp
// Mali-G610 OpenCL 3.0 float2 (Double-Double) BioCore backend (PR-3A.3).
// Keeps OpenCL headers strictly private to mali_ocl3_backend.cpp so CPU-only targets stay 100% OpenCL-free.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace biocore
{
    struct MaliOclDeviceHandles
    {
        void* device = nullptr;
        void* context = nullptr;
        void* queue = nullptr;
        void* program = nullptr;

        void* kernel_canary = nullptr;
        void* kernel_tick = nullptr;
        void* kernel_slow_stdp = nullptr;

        void* buf_active_mask = nullptr;
        void* buf_syn_active = nullptr;
        void* buf_syn_tile_ptr = nullptr;
        void* buf_syn_pre_neuron = nullptr;
        void* buf_syn_post_comp = nullptr;
        void* buf_syn_delay_ticks = nullptr;
        void* buf_syn_type = nullptr;
        void* buf_w_curr = nullptr;
        void* buf_w_late = nullptr;
        void* buf_pre_trace = nullptr;
        void* buf_e_ij = nullptr;
        void* buf_parent_local = nullptr;
        void* buf_cm = nullptr;
        void* buf_g_axial = nullptr;
        void* buf_v_m = nullptr;
        void* buf_gate_m = nullptr;
        void* buf_gate_h = nullptr;
        void* buf_gate_n = nullptr;
        void* buf_ion_intra = nullptr;
        void* buf_ion_extra = nullptr;
        void* buf_neuron_ext_current = nullptr;
        void* buf_neuron_prev_v = nullptr;
        void* buf_post_trace = nullptr;
        void* buf_firing_rate_ema = nullptr;
        void* buf_d_ring = nullptr;
        // Packed per-launch outputs of biocore_tick_neuron (NaN flags, DD ion partials, tile spike counts).
        void* buf_readback = nullptr;
    };

    struct MaliOclScopedHandles : private NonMovable<MaliOclScopedHandles>
    {
        MaliOclDeviceHandles handles {};
        bool committed { false };

        MaliOclScopedHandles() noexcept = default;
        ~MaliOclScopedHandles() noexcept;
    };

    struct MaliOclInitTopology
    {
        uint16_t active_neurons { 0u };
        uint16_t comps_per_neuron { 0u };
        uint16_t active_compartments { 0u };
        uint16_t active_synapses { 0u };
        uint16_t min_axonal_delay_ticks { 10u };
        uint32_t syn_slots { 0u };
        uint32_t n_padded { 0u };
        uint32_t c_padded { 0u };
        uint32_t delay_ring_depth { 32u };
        uint32_t max_fused_ticks { 20u };
        uint32_t w_hot_bytes { 0u };
    };

    struct MaliOclInitStaging
    {
        std::array<double, kIonCount> m_total_ref_mol { 0.0, 0.0, 0.0, 0.0 };
        std::vector<double> grn_matrix {};
        std::vector<float> host_ext_current {};
        std::vector<uint32_t> host_readback {};
        std::vector<float> host_vm_dd {};
        std::vector<float> host_prev_v {};
        // Tile-transposed CSR: per-tile slot ranges and the canonical synapse -> device slot permutation.
        std::vector<uint32_t> syn_tile_ptr {};
        std::vector<uint32_t> syn_canonical_to_slot {};
    };

    class MaliOpenCl3Backend : private NonMovable<MaliOpenCl3Backend>
    {
    public:
        MaliOpenCl3Backend() noexcept = default;
        ~MaliOpenCl3Backend() noexcept;

        // Loads precompiled <ocl_cache_dir>/biocore_step.cl30.bin (zero runtime JIT), allocates device-only
        // AoSoA-16 buffers within the 768 KiB L2 hot budget, uploads deterministic initial state, and runs DD canary.
        Status init( const BioBackendInitConfig& cfg );
        void reset() noexcept;

        bool initialized() const noexcept { return initialized_; }
        bool holds_production_state() const noexcept;
        Status run_canary() noexcept;

        Status step_fused( const FastStepConfig& cfg,
                           const SensorySpikeBatch& spikes,
                           int retina_y8_dma_fd,
                           int retina_release_fence_fd,
                           FastStepMetrics& out ) noexcept;

        // Not thread-safe despite `const`: it stages through the mutable host_vm_dd_ and the shared in-order queue, so the
        // caller must serialize every call on one instance with each other and with step_fused / push (one owner thread).
        Status pull_dirty_for_sleep( double* canonical_fp64_out, std::size_t count ) const noexcept;
        Status push_consolidated_topology_sync( const double* canonical_fp64_in, std::size_t count ) noexcept;

        uint16_t active_neurons() const noexcept { return active_neurons_; }
        uint16_t active_compartments() const noexcept { return active_compartments_; }
        uint16_t active_synapses() const noexcept { return active_synapses_; }
        uint32_t w_hot_bytes() const noexcept { return w_hot_bytes_; }
        uint64_t tick_count() const noexcept { return tick_count_; }
        const NeuromodulatorState& neuromodulators() const noexcept { return mods_; }
        // Blocking device readback into canonical FP64 order (DD hi + lo, AoSoA-16 -> flat); bench-only, allocates.
        Status export_parity_state( BiocoreParityState& out ) const noexcept;

    private:
        Status init_impl( const BioBackendInitConfig& cfg );
        Status upload_sensory_currents( const SensorySpikeBatch& spikes ) noexcept;
        Status readback_step_outputs( uint32_t fused_k ) noexcept;
        Status finalize_step_metrics( const FastStepConfig& cfg,
                                      uint32_t base_cursor,
                                      double elapsed_ms,
                                      FastStepMetrics& out ) noexcept;
        Status enqueue_fused_ticks( const FastStepConfig& cfg, uint32_t base_cursor, uint32_t tick_count ) const noexcept;
        Status enqueue_slow_stdp( const FastStepConfig& cfg ) const noexcept;
        void update_neuromodulators( double dt_ms, uint32_t tick_spikes ) noexcept;

        MaliOclDeviceHandles ocl_ {};
        bool initialized_ { false };
        uint16_t active_neurons_ { 0u };
        uint16_t comps_per_neuron_ { 0u };
        uint16_t active_compartments_ { 0u };
        uint16_t active_synapses_ { 0u };
        uint16_t min_axonal_delay_ticks_ { 10u };
        uint32_t syn_slots_ { 0u };
        uint32_t n_padded_ { 0u };
        uint32_t c_padded_ { 0u };
        uint32_t delay_ring_depth_ { 32u };
        uint32_t delay_ring_cursor_ { 0u };
        uint32_t max_fused_ticks_ { 20u };
        uint32_t w_hot_bytes_ { 0u };
        uint64_t tick_count_ { 0uLL };

        std::array<double, kIonCount> m_total_ref_mol_ { 0.0, 0.0, 0.0, 0.0 };
        NeuromodulatorState mods_ {};
        std::vector<double> grn_matrix_ {};

        // Pre-allocated host staging buffers (zero dynamic allocation inside step_fused).
        std::vector<float> host_ext_current_ {};
        std::vector<uint32_t> host_readback_ {};
        // mutable only so the const pull_dirty_for_sleep() can reuse it as readback staging; requires external
        // single-thread serialization of all calls on this instance (no internal lock on the hot path).
        mutable std::vector<float> host_vm_dd_ {};
        std::vector<float> host_prev_v_ {};
        std::vector<uint32_t> syn_canonical_to_slot_ {};
    };
}  // namespace biocore
