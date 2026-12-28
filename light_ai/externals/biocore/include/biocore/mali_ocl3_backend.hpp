// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/mali_ocl3_backend.hpp
// Mali-G610 OpenCL 3.0 float2 (Double-Double) BioCore backend (PR-3A.3).
// Keeps OpenCL headers strictly private to mali_ocl3_backend.cpp so CPU-only targets stay 100% OpenCL-free.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "biocore/bio_invariant_telemetry.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace biocore
{
    // Bounded zero-copy import cache of retina Y8 dma-bufs, keyed by the dma-buf identity (st_dev, st_ino, size),
    // never by the raw fd number: a closed and reused fd naming another buffer misses (no ABA). Each slot holds the
    // cl_mem from clImportMemoryARM, which pins its dma-buf until invalidate_retina_imports() or reset() releases it.
    constexpr std::size_t kMaliRetinaImportSlots = 4u;

    struct MaliRetinaImportSlot
    {
        void* mem = nullptr;
        uint64_t dev = 0uLL;
        uint64_t ino = 0uLL;
        uint64_t size = 0uLL;
        uint64_t last_use = 0uLL;
    };

    // Opt-in CL_QUEUE_PROFILING_ENABLE breakdown of the last step_fused (BioBackendInitConfig::ocl_profiling).
    // Command slots in enqueue order; a command not issued in that step keeps valid == 0.
    constexpr std::size_t kMaliProfUpload = 0u;
    constexpr std::size_t kMaliProfRetina = 1u;
    constexpr std::size_t kMaliProfTick = 2u;
    constexpr std::size_t kMaliProfSlowStdp = 3u;
    constexpr std::size_t kMaliProfReadback = 4u;
    constexpr std::size_t kMaliProfCommands = 5u;

    // CL_DEVICE_SINGLE_FP_CONFIG bits (cl_device_fp_config, OpenCL 3.0 s4.2), mirrored here so bench code needs no
    // <CL/cl.h>; static_assert-ed against CL_FP_* in mali_ocl3_backend.cpp. init fails closed without RTN + INF_NAN.
    constexpr uint64_t kClFpDenorm = 1uLL << 0u;
    constexpr uint64_t kClFpInfNan = 1uLL << 1u;
    constexpr uint64_t kClFpRoundToNearest = 1uLL << 2u;
    constexpr uint64_t kClFpFma = 1uLL << 5u;
    constexpr uint64_t kClFpCorrectlyRoundedDivideSqrt = 1uLL << 7u;

    struct MaliStepProfile
    {
        std::array<uint8_t, kMaliProfCommands> valid {};
        std::array<uint64_t, kMaliProfCommands> queued_ns {};
        std::array<uint64_t, kMaliProfCommands> submit_ns {};
        std::array<uint64_t, kMaliProfCommands> start_ns {};
        std::array<uint64_t, kMaliProfCommands> end_ns {};
    };

    // Opaque OpenCL handles exported for zero-copy Tier 0 <-> Tier 1 bridging (PR-W1-03).
    // All pointers are borrowed from MaliOpenCl3Backend; callers must retain if extending lifetime.
    struct MaliOclSharedContext
    {
        void* device = nullptr;
        void* context = nullptr;
        void* queue = nullptr;
        void* buf_d_ring = nullptr;
        uint32_t delay_ring_depth = 0u;
    };

    struct MaliOclDeviceHandles
    {
        void* device = nullptr;
        void* context = nullptr;
        void* queue = nullptr;
        void* program = nullptr;

        void* kernel_canary = nullptr;
        void* kernel_tick = nullptr;
        void* kernel_slow_stdp = nullptr;
        void* kernel_retina = nullptr;
        // clImportMemoryARM from clGetExtensionFunctionAddressForPlatform (cl_arm_import_memory_dma_buf).
        void* import_memory_fn = nullptr;
        std::array<MaliRetinaImportSlot, kMaliRetinaImportSlots> retina_imports {};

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
        void* buf_homeo_scale = nullptr;
        void* buf_comp_i_syn = nullptr;
        void* buf_d_ring = nullptr;
        // Packed per-launch outputs of biocore_tick_neuron (NaN flags, DD ion partials, tile spike counts).
        void* buf_readback = nullptr;
        // CL_DEVICE_SINGLE_FP_CONFIG of `device`, verified at init (RTN and INF_NAN present).
        uint64_t single_fp_config = 0uLL;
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
        std::vector<double> homeo_scale {};
        std::vector<float> host_homeo_scale {};
        std::vector<float> host_ext_current {};
        std::vector<double> host_ext_sum {};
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

        // retina_y8_dma_fd / retina_release_fence_fd are borrowed: never closed or retained by the backend (the
        // import cache pins the dma-buf, not the fd). fd < 0: no retina input this step (fence must then be < 0).
        // Otherwise the fence (if >= 0) is waited with poll(POLLIN) up to kRetinaFenceTimeoutMs, the Y8 plane is
        // imported zero-copy (bounded cache), biocore_retina_y8_inject adds the retina current, and the step returns
        // only after clFinish: the GPU no longer reads the plane, so no output fence is produced. Fail-closed: any
        // retina error returns before a tick is enqueued and leaves the network state untouched.
        Status step_fused( const FastStepConfig& cfg,
                           const SensorySpikeBatch& spikes,
                           int retina_y8_dma_fd,
                           int retina_release_fence_fd,
                           FastStepMetrics& out ) noexcept;
        // Releases every cached retina import (waits for the queue first). Call when the producer frees or recycles
        // its Y8 buffers; reset() and the destructor also release them.
        void invalidate_retina_imports() noexcept;

        // Not thread-safe despite `const`: it stages through the mutable host_vm_dd_ and the shared in-order queue, so the
        // caller must serialize every call on one instance with each other and with step_fused / push (one owner thread).
        Status pull_dirty_for_sleep( double* canonical_fp64_out, std::size_t count ) const noexcept;
        Status push_consolidated_topology_sync( const double* canonical_fp64_in, std::size_t count ) noexcept;

        uint16_t active_neurons() const noexcept { return active_neurons_; }
        uint16_t active_compartments() const noexcept { return active_compartments_; }
        uint16_t active_synapses() const noexcept { return active_synapses_; }
        uint32_t w_hot_bytes() const noexcept { return w_hot_bytes_; }
        uint64_t tick_count() const noexcept { return tick_count_; }
        uint32_t delay_ring_cursor() const noexcept { return delay_ring_cursor_; }
        uint64_t init_generation() const noexcept { return init_generation_; }
        // Exponential synaptic current decay time constant tau_syn (ms). 0.0 = single-tick impulse.
        Status set_synaptic_decay_tau_ms( double tau_ms ) noexcept;
        double synaptic_decay_tau_ms() const noexcept { return tau_syn_ms_; }
        // Uniform dendritic axial conductance g_axial (S) for lc >= 1; uploads to buf_g_axial.
        Status set_axial_conductance( double g_axial ) noexcept;
        double axial_conductance() const noexcept { return g_axial_scalar_; }
        // Applies Variant C synaptic profile (tau_syn=5.0 ms, g_axial=1.0, 6.0 nA scale; PR-SYN-01).
        Status apply_variant_c_synapse_profile() noexcept;
        MaliOclSharedContext shared_ocl_context() const noexcept;
        const NeuromodulatorState& neuromodulators() const noexcept { return mods_; }
        BgState& bg_state() noexcept { return bg_state_; }
        const BgState& bg_state() const noexcept { return bg_state_; }
        // Blocking device readback into canonical .bion v15 snapshot (delegates serialization to CPU backend).
        // Fail-closed with zero mutation of out_bytes or cached host staging buffers on any error.
        Status export_bion_v15( uint64_t generation_id,
                                uint64_t timestamp_utc_ns,
                                std::vector<uint8_t>& out_bytes ) const;
        // Valid only with BioBackendInitConfig::ocl_profiling; otherwise every slot stays valid == 0.
        const MaliStepProfile& last_step_profile() const noexcept { return last_profile_; }
        // Blocking device readback into canonical FP64 order (DD hi + lo, AoSoA-16 -> flat); bench-only, allocates.
        Status export_parity_state( BiocoreParityState& out ) const noexcept;
        // Window invariant telemetry of the last step_fused (device tiles reduced on the host, plus the host GRN check).
        BioInvariantTelemetry last_invariant_telemetry() const noexcept { return last_telemetry_; }
        // CL_DEVICE_SINGLE_FP_CONFIG of the selected device (kClFp* bits); 0 before init.
        uint64_t single_fp_config() const noexcept { return ocl_.single_fp_config; }
        // Bench-only silicon DD oracle: runs biocore_dd_oracle (kernels/dd_math.clh, from the production program
        // binary) on `count` items: ops[i] = dd_oracle::DdOp code, in4[4i..4i+3] = (a.hi, a.lo, b.hi, b.lo),
        // out2[2i..2i+1] = (r.hi, r.lo). Blocking; creates and releases its kernel and buffers (allocates).
        Status run_dd_oracle( const uint32_t* ops, const float* in4, std::size_t count, float* out2 ) const noexcept;
        // Test-only fault-injection seams: blocking device writes; call between steps (queue drained). gate_idx 0=m, 1=h, 2=n.
        // The const seams change device buffers only (no host member), like pull_dirty_for_sleep reads them.
        Status debug_set_gate( std::size_t neuron, uint32_t gate_idx, double value ) noexcept;
        Status debug_set_vm( std::size_t comp, double v_mv ) const noexcept;
        Status debug_set_grn( std::size_t idx, double value ) noexcept;
        // Offsets the intra DD hi and lo components independently (no renormalization), to reach lo-only states.
        Status debug_perturb_ion_dd( std::size_t comp, uint32_t ion, double delta_hi, double delta_lo ) const noexcept;
        Status debug_set_synapse_weight_raw( std::size_t syn_slot, float weight ) const noexcept;

    private:
        Status init_impl( const BioBackendInitConfig& cfg );
        void commit_init_state( MaliOclScopedHandles& scoped,
                                const MaliOclInitTopology& params,
                                const RetinaGeometry& retina_geo,
                                bool ocl_profiling,
                                MaliOclInitStaging& staging ) noexcept;
        Status upload_sensory_currents( const SensorySpikeBatch& spikes, void** prof_event ) noexcept;
        Status readback_step_outputs( uint32_t fused_k, void** prof_event ) noexcept;
        double ion_conservation_rel_err() const noexcept;
        BioInvariantTelemetry reduce_invariant_tiles() const noexcept;
        Status finalize_step_metrics( const FastStepConfig& cfg,
                                      uint32_t base_cursor,
                                      double elapsed_ms,
                                      FastStepMetrics& out ) noexcept;
        Status enqueue_fused_ticks( const FastStepConfig& cfg,
                                    uint32_t base_cursor,
                                    uint32_t tick_count,
                                    void** prof_event ) const noexcept;
        Status enqueue_slow_stdp( const FastStepConfig& cfg, void** prof_event ) const noexcept;
        Status acquire_retina_input( int retina_y8_dma_fd, int retina_release_fence_fd, void*& y8_mem ) noexcept;
        Status acquire_retina_import( int retina_y8_dma_fd, void*& y8_mem ) noexcept;
        Status enqueue_retina_inject( void* y8_mem, void** prof_event ) const noexcept;
        Status enqueue_step_commands( const FastStepConfig& cfg, uint32_t base_cursor, void* y8_mem ) noexcept;
        // nullptr unless profiling: then the slot that receives the command's cl_event.
        void** prof_slot( std::size_t cmd ) noexcept { return ocl_profiling_ ? &prof_events_[cmd] : nullptr; }
        // Reads (when store) and always releases the recorded events; call only after the queue has drained.
        void collect_step_profile( bool store ) noexcept;
        void update_neuromodulators( double dt_ms, uint32_t tick_spikes ) noexcept;
        Status sync_homeo_scale_to_device() noexcept;
        Status advance_slow_grn_and_sync( double dt_ms,
                                          uint64_t tick_before,
                                          uint32_t base_cursor,
                                          const NeuromodulatorState& mods_before,
                                          BioInvariantTelemetry& tel ) noexcept;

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
        double last_dt_ms_ { 0.05 };
        uint32_t last_fused_k_ { 10u };
        double tau_syn_ms_ { kDefaultTauSynMs };
        double g_axial_scalar_ { kDefaultAxialConductance };
        uint64_t init_generation_ { 0uLL };
        uint64_t retina_use_counter_ { 0uLL };
        RetinaGeometry retina_geo_ {};
        bool ocl_profiling_ { false };
        std::array<void*, kMaliProfCommands> prof_events_ {};
        MaliStepProfile last_profile_ {};
        BioInvariantTelemetry last_telemetry_ {};
        uint32_t grn_flags_ { 0u };  // grn_invariant_flags( grn_matrix_ ), refreshed wherever grn_matrix_ changes

        std::array<double, kIonCount> m_total_ref_mol_ { 0.0, 0.0, 0.0, 0.0 };
        NeuromodulatorState mods_ {};
        BgState bg_state_ {};
        std::vector<double> grn_matrix_ {};
        std::vector<double> homeo_scale_ {};
        std::vector<float> host_homeo_scale_ {};

        // Pre-allocated host staging buffers (zero dynamic allocation inside step_fused).
        std::vector<float> host_ext_current_ {};  // float2 (hi, lo) per padded neuron
        std::vector<double> host_ext_sum_ {};
        std::vector<uint32_t> host_readback_ {};
        // mutable only so the const pull_dirty_for_sleep() can reuse it as readback staging; requires external
        // single-thread serialization of all calls on this instance (no internal lock on the hot path).
        mutable std::vector<float> host_vm_dd_ {};
        std::vector<float> host_prev_v_ {};
        std::vector<uint32_t> syn_canonical_to_slot_ {};
    };
}  // namespace biocore
