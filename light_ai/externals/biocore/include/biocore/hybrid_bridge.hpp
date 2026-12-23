// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/hybrid_bridge.hpp
// Zero-copy Tier 0 (256N HH+Ion+GRN) <-> Tier 1 (4K..15K AdEx or 300K modular cortex) hybrid bridge
// (PR-W1-03, upgraded to 300K modular slab in PR-W7-03).
// Shares Tier 0's OpenCL context and plain in-order command queue on Mali-G610 with zero host copy of
// Tier 0 -> Tier 1 spikes and GPU-side Tier 1 -> Tier 0 spike histogram reduction strictly into cortical
// neurons [0, 208), leaving the 48N BG cognitive/gating slice [208, 256) untouched without re-partitioning.
// Keeps <CL/cl.h> strictly private to hybrid_bridge.cpp so CPU-only targets stay 100% OpenCL-free.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "biocore/adex_tier1_backend.hpp"
#include "biocore/area_registry.hpp"
#include "biocore/basal_ganglia.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/flavour.hpp"
#include "biocore/modular_cortex_scale.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"

#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
#include "biocore/mali_ocl3_backend.hpp"
#endif

namespace biocore
{
    inline constexpr uint16_t kHybridT0Neurons = 256u;
    inline constexpr uint16_t kHybridT0CorticalCount = kBgMotorSliceBegin;  // 208N; [208, 256) BG slice excluded
    inline constexpr uint32_t kHybridMinT1Neurons = 4096u;
    inline constexpr uint32_t kHybridMaxT1Neurons = 15000u;
    inline constexpr uint32_t kHybridMaxModularNeurons = 300000u;
    inline constexpr uint32_t kHybridModularDescWords = kModularMaxColumns * 4u;
    inline constexpr double kHybridT0StepMs = 0.5;
    inline constexpr double kHybridT0StepTolMs = 1.0e-9;
    inline constexpr double kHybridMaxIonDrift = 1.0e-9;

    inline constexpr float kHybridDefaultT0ToT1GainPa = 16.0f;
    inline constexpr float kHybridDefaultT1ToT0GainNa = 0.02f;
    inline constexpr float kHybridDefaultT1ToT0MaxNa = 2.0f;
    inline constexpr float kHybridMaxT1ToT0GainNa = 10.0f;
    inline constexpr float kHybridMaxT1ToT0CapNa = 20.0f;

    struct HybridBridgeConfig
    {
        float t1_dt_ms = kAdexDt05Ms;
        float t0_to_t1_gain_pa = kHybridDefaultT0ToT1GainPa;
        float t1_to_t0_gain_na = kHybridDefaultT1ToT0GainNa;
        float t1_to_t0_max_na = kHybridDefaultT1ToT0MaxNa;
        double max_ion_drift = kHybridMaxIonDrift;
    };

    struct HybridStepConfig
    {
        FastStepConfig t0_cfg {};
        bool write_gate = false;
        bool recall_gate = true;
        bool replay_gate = false;
        bool run_t1_plasticity = false;
        bool force_t1_quantize = false;
    };

    struct HybridStepMetrics
    {
        FastStepMetrics t0 {};
        AdexTier1StepMetrics t1 {};
        ModularCortexStepMetrics modular {};
        bool t1_stepped = false;
        uint32_t t0_ticks_bridged = 0u;
    };

    struct ModularSlabDescriptor
    {
        uint32_t num_columns = 0u;
        uint32_t total_neurons = 0u;
        std::array<uint32_t, kModularMaxColumns> col_offsets {};
        std::array<uint32_t, kModularMaxColumns> col_neurons {};
        std::array<uint16_t, kModularMaxColumns> t0_slice_begin {};
        std::array<uint16_t, kModularMaxColumns> t0_slice_end {};
    };

    using ModularOclStepFn =
        Status ( * )( void* user_ctx, const AdexTier1StepConfig& step_cfg, AdexTier1StepMetrics& out_metrics ) noexcept;

    struct ModularOclSlabBuffers
    {
        void* context = nullptr;
        void* queue = nullptr;
        void* program = nullptr;
        void* b_i_exc_q = nullptr;
        void* b_spike_list = nullptr;
        void* b_spike_count = nullptr;
        void* b_sat_flag = nullptr;
        ModularOclStepFn step_fn = nullptr;
        void* step_user_ctx = nullptr;
        uint32_t total_neurons = 0u;
        float dt_ms = kAdexDt05Ms;
        bool use_uq64 = false;
    };

    enum class HybridMode : uint8_t
    {
        None = 0,
        Cpu = 1,
        MaliOpenCl3 = 2,
        CpuModular = 3,
        MaliOpenCl3Modular = 4,
    };

    inline namespace BIOCORE_FLAVOUR_NS
    {
        // Derives and validates a 300K modular slab descriptor from an initialized AreaRegistry.
        // Fail-closed if any column exceeds kHybridMaxModularNeurons or maps into BG slice [208, 256).
        // Never mutates out_desc on error.
        Status make_modular_slab_descriptor( const AreaRegistry& reg, ModularSlabDescriptor& out_desc ) noexcept;

        // Validates structural invariants of a ModularSlabDescriptor (<= 300K, cortical [0, 208) only).
        Status validate_modular_slab_descriptor( const ModularSlabDescriptor& desc ) noexcept;

        class HybridBridge : private NonMovable<HybridBridge>
        {
        public:
            HybridBridge() noexcept = default;
            ~HybridBridge() noexcept;

            // Binds initialized CPU Tier 0 (256N) and CPU Tier 1 (4K..15K, matching t1_dt_ms).
            // Contract: resetting or re-initializing either backend invalidates the bridge; subsequent step()
            // calls fail closed until init_cpu() is called again.
            Status init_cpu( const HybridBridgeConfig& cfg, CpuNeonFp64Backend& t0, AdexTier1Backend& t1 ) noexcept;

            // Binds initialized CPU Tier 0 (256N) and 300K ModularCortexEngine with AreaRegistry slice map.
            // Enforces cortical [0, 208) boundary (BG [208, 256) strictly untouched) and fails closed on reset.
            Status init_cpu_modular( const HybridBridgeConfig& cfg,
                                     CpuNeonFp64Backend& t0,
                                     ModularCortexEngine& modular,
                                     const AreaRegistry& reg ) noexcept;

#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
            // Binds initialized Mali OpenCL Tier 0 (256N) and Mali OpenCL Tier 1 (4K..15K, sharing Tier 0's
            // cl_context and plain in-order cl_command_queue). Retains all borrowed OpenCL objects.
            // Contract: resetting or re-initializing either backend invalidates the bridge; subsequent step()
            // calls fail closed until init_mali() is called again.
            Status init_mali( const HybridBridgeConfig& cfg, MaliOpenCl3Backend& t0, AdexTier1Backend& t1 ) noexcept;

            // Binds initialized Mali OpenCL Tier 0 (256N) and a 300K zero-copy UMA modular slab sharing Tier 0's
            // cl_context and plain in-order cl_command_queue (CL_MEM_ALLOC_HOST_PTR; no cl_khr_command_buffer).
            Status init_mali_modular( const HybridBridgeConfig& cfg,
                                      MaliOpenCl3Backend& t0,
                                      const ModularOclSlabBuffers& slab,
                                      const AreaRegistry& reg ) noexcept;
#endif

            // Runs one Tier 0 fused step (0.5 ms) and bridges Tier 0 -> Tier 1 -> Tier 0 when the dt_T1
            // cadence completes (1 step for dt_T1=0.5 ms, 2 steps for dt_T1=1.0 ms; zero-order hold on
            // cortical feedback across substeps). Window semantics for dt_T1=1.0 ms: boolean triggers
            // (run_t1_plasticity, force_t1_quantize) and gates (write_gate, recall_gate, replay_gate) are
            // OR-accumulated across all substeps in the window; da_delta passed to Tier 1 is the arithmetic
            // mean across substeps requesting run_t1_plasticity or force_t1_quantize when at least one
            // substep triggers them (preventing a non-plasticity substep from erasing or flipping the sign),
            // or the arithmetic mean across all substeps in the window otherwise. Reduces Tier 1 feedback
            // strictly into Tier 0 cortical neurons [0, 208). Fail-closed on backend re-init/reset,
            // sat_flag != 0, ion_drift_max > max_ion_drift, nan_inf_detected != 0, or any backend/OpenCL
            // runtime error; never mutates out_metrics on error.
            Status step( const HybridStepConfig& step_cfg,
                         const SensorySpikeBatch& spikes,
                         int retina_y8_dma_fd,
                         int retina_release_fence_fd,
                         HybridStepMetrics& out_metrics ) noexcept;

            void reset() noexcept;

            bool initialized() const noexcept { return initialized_; }
            bool faulted() const noexcept { return faulted_; }
            HybridMode mode() const noexcept { return mode_; }
            float t1_dt_ms() const noexcept { return t1_dt_ms_; }
            uint32_t t0_steps_per_t1() const noexcept { return t0_steps_per_t1_; }
            uint32_t last_sat_flag() const noexcept { return last_sat_flag_; }
            double last_ion_drift_max() const noexcept { return last_ion_drift_max_; }
            const ModularSlabDescriptor& modular_descriptor() const noexcept { return modular_desc_; }
            const std::array<float, kHybridT0CorticalCount>& last_t1_to_t0_feedback_na() const noexcept
            {
                return t1_to_t0_fb_na_;
            }

        private:
            struct OclBridgeHandles
            {
                void* context = nullptr;
                void* queue = nullptr;
                void* t0_d_ring = nullptr;
                void* t1_i_exc_q = nullptr;
                void* t1_spike_list = nullptr;
                void* t1_spike_count = nullptr;
                void* t1_sat_flag = nullptr;
                void* b_t0_fb_na = nullptr;
                void* b_mod_desc = nullptr;
                void* k_t0_to_t1 = nullptr;
                void* k_t1_to_t0 = nullptr;
            };

            Status validate_bridge_cfg( const HybridBridgeConfig& cfg,
                                        uint16_t t0_neurons,
                                        uint32_t t0_ring_depth,
                                        uint32_t& out_steps_per_t1,
                                        uint32_t& out_gain_q ) const noexcept;
            Status validate_common_init( const HybridBridgeConfig& cfg,
                                         uint16_t t0_neurons,
                                         uint32_t t0_ring_depth,
                                         const AdexTier1Backend& t1,
                                         AdexBackendKind expected_kind,
                                         uint32_t& out_steps_per_t1,
                                         uint32_t& out_gain_q ) const noexcept;
            Status verify_bindings() const noexcept;
            Status verify_modular_bindings() const noexcept;
            Status validate_step_cfg( const HybridStepConfig& step_cfg, const SensorySpikeBatch& spikes ) const noexcept;
            Status merge_t0_inputs( const SensorySpikeBatch& spikes, SensorySpikeBatch& out_batch ) noexcept;
            Status run_t0_step( const FastStepConfig& t0_cfg,
                                const SensorySpikeBatch& merged,
                                int retina_y8_dma_fd,
                                int retina_release_fence_fd,
                                uint32_t& out_cursor_before,
                                FastStepMetrics& out_t0 ) noexcept;
            void latch_t1_window_inputs( const HybridStepConfig& step_cfg, uint32_t cursor_before ) noexcept;
            Status advance_t1_window( uint32_t window_cursor,
                                      uint32_t window_ticks,
                                      HybridStepMetrics& next_metrics ) noexcept;
            Status advance_modular_window( uint32_t window_cursor,
                                           uint32_t window_ticks,
                                           const AdexTier1StepConfig& t1_cfg,
                                           HybridStepMetrics& next_metrics ) noexcept;
            Status bridge_t0_to_t1( uint32_t base_cursor, uint32_t tick_count ) noexcept;
            Status bridge_t1_to_t0() noexcept;
            Status bridge_t0_to_t1_cpu( uint32_t base_cursor, uint32_t tick_count ) noexcept;
            void bridge_t1_to_t0_cpu() noexcept;
            Status bridge_t0_to_modular_cpu( uint32_t base_cursor, uint32_t tick_count ) noexcept;
            void bridge_modular_to_t0_cpu() noexcept;
            Status bridge_t0_to_t1_ocl( uint32_t base_cursor, uint32_t tick_count ) noexcept;
            Status bridge_t1_to_t0_ocl() noexcept;
            Status bridge_t0_to_modular_ocl( uint32_t base_cursor, uint32_t tick_count ) const noexcept;
            Status bridge_modular_to_t0_ocl( uint32_t& out_sat_flag ) noexcept;
            Status retain_mali_handles( void* ctx_ptr, void* q_ptr, void* t0_ring, void* t1_exc,
                                        void* t1_spk_list, void* t1_spk_cnt, void* t1_sat,
                                        bool alloc_host_ptr ) noexcept;
            Status build_mali_kernels( void* prog_ptr, uint32_t ring_depth, uint32_t gain_q,
                                       float fb_gain, float fb_max, uint32_t n_t1 ) noexcept;
            Status build_mali_modular_kernels( void* prog_ptr, uint32_t ring_depth, uint32_t gain_q,
                                               float fb_gain, float fb_max,
                                               const ModularSlabDescriptor& desc ) noexcept;
            void release_ocl() noexcept;

            HybridMode mode_ = HybridMode::None;
            bool initialized_ = false;
            bool faulted_ = false;

            CpuNeonFp64Backend* t0_cpu_ = nullptr;
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
            MaliOpenCl3Backend* t0_mali_ = nullptr;
#endif
            AdexTier1Backend* t1_ = nullptr;
            ModularCortexEngine* modular_cpu_ = nullptr;
            ModularOclStepFn mali_mod_step_fn_ = nullptr;
            void* mali_mod_step_ctx_ = nullptr;

            float t1_dt_ms_ = kAdexDt05Ms;
            uint32_t t0_steps_per_t1_ = 1u;
            uint32_t t0_ring_depth_ = 0u;
            uint32_t t0_to_t1_gain_q_ = 0u;
            float t0_to_t1_gain_pa_ = 0.0f;
            float t1_to_t0_gain_na_ = 0.0f;
            float t1_to_t0_max_na_ = 0.0f;
            double max_ion_drift_ = kHybridMaxIonDrift;

            uint64_t t0_init_gen_ = 0uLL;
            uint64_t t1_init_gen_ = 0uLL;
            uint64_t modular_init_gen_ = 0uLL;
            uint32_t t1_n_neurons_ = 0u;
            const uint64_t* t0_cpu_ring_ptr_ = nullptr;
            ModularSlabDescriptor modular_desc_ {};

            uint32_t t0_accum_steps_ = 0u;
            uint32_t t0_accum_ticks_ = 0u;
            uint32_t t0_window_cursor_ = 0u;
            bool pending_t1_plasticity_ = false;
            bool pending_t1_quantize_ = false;
            bool pending_write_gate_ = false;
            bool pending_recall_gate_ = false;
            bool pending_replay_gate_ = false;
            double pending_da_sum_ = 0.0;
            double pending_plast_da_sum_ = 0.0;
            uint32_t pending_plast_count_ = 0u;

            uint32_t last_sat_flag_ = 0u;
            double last_ion_drift_max_ = 0.0;

            std::array<float, kHybridT0CorticalCount> t1_to_t0_fb_na_ {};
            std::array<float, kHybridT0Neurons> merged_cur_ {};
            std::array<uint16_t, kHybridT0Neurons> merged_idx_ {};
            std::array<float, kHybridT0Neurons> merged_cur_packed_ {};

            uint32_t ocl_mod_sat_staging_ = 0u;
            OclBridgeHandles ocl_ {};
        };
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
