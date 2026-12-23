// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/adex_tier1_backend.hpp
// Trainable Tier 1 AdEx backend (CPU FP32 reference + Mali-G610 OpenCL 3.0).
// Keeps <CL/cl.h> strictly private to adex_tier1_backend.cpp so CPU-only targets stay 100% OpenCL-free.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "biocore/flavour.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace biocore
{
    inline constexpr uint32_t kAdexMaxNeurons = 65535u;
    inline constexpr float kAdexDt05Ms = 0.5f;
    inline constexpr float kAdexDt10Ms = 1.0f;

    // Exact IEEE-754 single-precision decay constants matching kernels/adex_tier1.cl:
    //   tau_exc = 5.0 ms, tau_inh = 2.5 ms (fast k-WTA), tau_post = 20.0 ms, tau_elig = 200.0 ms per plasticity call.
    inline constexpr float kAdexDecayExc05 = 0.90483743f;
    inline constexpr float kAdexDecayExc10 = 0.81873077f;
    inline constexpr float kAdexDecayInh05 = 0.81873077f;
    inline constexpr float kAdexDecayInh10 = 0.67032003f;
    inline constexpr float kAdexDecayPost05 = 0.97530991f;
    inline constexpr float kAdexDecayPost10 = 0.95122945f;
    inline constexpr float kAdexDecayElig05 = 0.99750310f;
    inline constexpr float kAdexDecayElig10 = 0.99501246f;

    inline constexpr float kAdexQScale = 128.0f;
    inline constexpr float kAdexInvQScale = 1.0f / 128.0f;
    inline constexpr float kAdexMaxWeightPa = 32767.0f / 128.0f;

    struct AdexDtConstants
    {
        float decay_exc = kAdexDecayExc05;
        float decay_inh = kAdexDecayInh05;
        float decay_post = kAdexDecayPost05;
        float decay_elig = kAdexDecayElig05;
        uint32_t t0_steps_per_t1 = 1u;
    };

    inline bool resolve_adex_dt_constants( const float dt_ms, AdexDtConstants& out ) noexcept
    {
        if ( dt_ms == kAdexDt05Ms )
        {
            out = AdexDtConstants { kAdexDecayExc05, kAdexDecayInh05, kAdexDecayPost05, kAdexDecayElig05, 1u };
            return true;
        }
        if ( dt_ms == kAdexDt10Ms )
        {
            out = AdexDtConstants { kAdexDecayExc10, kAdexDecayInh10, kAdexDecayPost10, kAdexDecayElig10, 2u };
            return true;
        }
        return false;
    }
    inline constexpr float kAdexDaClamp = 0.25f;

    inline constexpr uint32_t kAdexSynDstMask = 0xFFFFu;
    inline constexpr uint32_t kAdexSynWqShift = 16u;
    inline constexpr uint32_t kAdexSynWqMask = 0x7FFFu;
    inline constexpr uint32_t kAdexSynInhShift = 31u;

    inline constexpr uint32_t kAdexGateWrite = 1u;
    inline constexpr uint32_t kAdexGateRecall = 2u;
    inline constexpr uint32_t kAdexGateReplay = 4u;

    enum class AdexBackendKind : uint8_t
    {
        CpuFp32 = 0,
        MaliOpenCl3 = 1,
    };

    struct AdexTier1Config
    {
        uint32_t n_neurons = 0u;
        float dt_ms = kAdexDt05Ms;
        float lr_da = 4.0f;
        float w_max_pa = kAdexMaxWeightPa;
        bool use_uq64 = false;
        const char* kernel_path = "kernels/adex_tier1.cl";
        const char* ocl_cache_dir = "build/biocore_ocl_cache";
        // Optional borrowed OpenCL handles from Tier 0 (MaliOpenCl3Backend::shared_ocl_context()).
        // Must be all-null (standalone context/queue) or all-non-null (shared context + plain in-order queue).
        void* shared_ocl_device = nullptr;
        void* shared_ocl_context = nullptr;
        void* shared_ocl_queue = nullptr;
    };

    // Opaque OpenCL handles exposed by AdexTier1Backend for zero-copy Tier 0 <-> Tier 1 bridging (PR-W1-03).
    struct AdexOclResidentBuffers
    {
        void* context = nullptr;
        void* queue = nullptr;
        void* program = nullptr;
        void* b_i_exc_q = nullptr;
        void* b_spike_list = nullptr;
        void* b_spike_count = nullptr;
        void* b_sat_flag = nullptr;
    };

    struct AdexTier1StepConfig
    {
        float da_delta = 0.0f;
        bool write_gate = false;
        bool recall_gate = true;
        bool replay_gate = false;
        bool run_plasticity = false;
        bool force_quantize = false;
    };

    struct AdexTier1StepMetrics
    {
        uint32_t spike_count = 0u;
        uint32_t sat_flag = 0u;
        double firing_rate_pct = 0.0;
    };

    struct AdexTier1Topology
    {
        uint32_t n_neurons = 0u;
        std::vector<uint32_t> csr_row_ptr;
        std::vector<uint32_t> csr_syn_packed;
        std::vector<float> shadow_w;
        std::vector<float> i_ext;
    };

    struct AdexTier1StateSnapshot
    {
        std::vector<float> v;
        std::vector<float> w;
        std::vector<float> i_exc;
        std::vector<float> i_inh;
        std::vector<float> post_trace;
        std::vector<float> e_ij;
        std::vector<float> shadow_w;
        std::vector<uint32_t> csr_syn_packed;
        uint32_t sat_flag = 0u;
    };

    // Deterministic round-half-up quantization (zero stochastic rounding; runtime_stochastic_enabled == 0).
    uint32_t quantize_adex_weight_det( float weight_pa, float w_max_pa ) noexcept;
    uint32_t pack_adex_synapse( uint16_t dst, float weight_pa, bool is_inh, float w_max_pa ) noexcept;
    uint32_t unpack_adex_weight_q( uint32_t packed ) noexcept;
    bool build_balanced_kwta_topology( uint32_t n_neurons, uint32_t fanout, float i_ext_pa, AdexTier1Topology& out );

    inline namespace BIOCORE_FLAVOUR_NS
    {
        class AdexTier1Backend : private NonMovable<AdexTier1Backend>
        {
        public:
            explicit AdexTier1Backend( AdexBackendKind kind );
            ~AdexTier1Backend() noexcept;

            Status init( const AdexTier1Config& cfg, const AdexTier1Topology& topo );
            Status step( const AdexTier1StepConfig& step_cfg, AdexTier1StepMetrics& out_metrics ) noexcept;
            Status read_snapshot( AdexTier1StateSnapshot& out_snap ) const;
            void reset() noexcept;

            bool initialized() const noexcept { return initialized_; }
            AdexBackendKind kind() const noexcept { return kind_; }
            uint32_t n_neurons() const noexcept { return n_neurons_; }
            uint32_t n_edges() const noexcept { return n_edges_; }
            std::size_t total_device_bytes() const noexcept { return total_device_bytes_; }
            const std::string& device_name() const noexcept { return device_name_; }
            float dt_ms() const noexcept { return dt_ms_; }
            uint32_t sat_flag() const noexcept { return sat_flag_; }
            uint32_t last_spike_count() const noexcept { return last_spike_count_; }
            uint64_t init_generation() const noexcept { return init_generation_; }
            AdexOclResidentBuffers ocl_resident_buffers() const noexcept;
            Status inject_cpu_exc_current_q( uint32_t neuron_idx, uint64_t delta_q ) noexcept;
            const uint32_t* cpu_spike_list() const noexcept;

        private:
            struct OclHandles
            {
                void* platform = nullptr;
                void* device = nullptr;
                void* context = nullptr;
                void* queue = nullptr;
                void* program = nullptr;
                void* k_zero = nullptr;
                void* k_step = nullptr;
                void* k_scatter = nullptr;
                void* k_trace = nullptr;
                void* k_plast = nullptr;
                void* b_v = nullptr;
                void* b_w = nullptr;
                void* b_i_exc = nullptr;
                void* b_i_inh = nullptr;
                void* b_i_ext = nullptr;
                void* b_i_exc_q = nullptr;
                void* b_i_inh_q = nullptr;
                void* b_post_trace = nullptr;
                void* b_da_delta = nullptr;
                void* b_spike_list = nullptr;
                void* b_spike_count = nullptr;
                void* b_sat_flag = nullptr;
                void* b_csr_row_ptr = nullptr;
                void* b_csr_syn = nullptr;
                void* b_e_ij = nullptr;
                void* b_shadow_w = nullptr;
            };

            uint32_t step_cpu_neurons( float da, bool replay_gate ) noexcept;
            void step_cpu_scatter( uint32_t active_spikes ) noexcept;
            void step_cpu_trace( uint32_t active_spikes ) noexcept;
            void step_cpu_plasticity( float da, bool write_gate, bool force_quantize ) noexcept;
            Status step_cpu( const AdexTier1StepConfig& step_cfg, AdexTier1StepMetrics& out_metrics ) noexcept;

            Status init_fresh( const AdexTier1Config& cfg, const AdexTier1Topology& topo );
            void swap_state( AdexTier1Backend& other ) noexcept;
            Status init_ocl_context_and_queue( const AdexTier1Config& cfg );
            Status init_ocl( const AdexTier1Config& cfg, const AdexTier1Topology& topo );
            bool create_ocl_kernels( void* prog_ptr ) noexcept;
            void release_ocl_kernels() noexcept;
            Status init_ocl_program_and_kernels( const AdexTier1Config& cfg );
            Status init_ocl_buffers( const AdexTier1Topology& topo );
            Status bind_ocl_static_args() const noexcept;
            Status enqueue_ocl_plasticity( const AdexTier1StepConfig& step_cfg, uint32_t gates_mask ) noexcept;
            Status fail_ocl_step( const char* msg ) noexcept;
            Status step_ocl( const AdexTier1StepConfig& step_cfg, AdexTier1StepMetrics& out_metrics ) noexcept;
            Status read_snapshot_ocl( AdexTier1StateSnapshot& out_snap ) const;
            void release_ocl() noexcept;

            AdexBackendKind kind_ = AdexBackendKind::CpuFp32;
            bool initialized_ = false;
            bool use_uq64_ = false;
            uint32_t n_neurons_ = 0u;
            uint32_t n_edges_ = 0u;
            float dt_ms_ = kAdexDt05Ms;
            float decay_exc_ = kAdexDecayExc05;
            float decay_inh_ = kAdexDecayInh05;
            float decay_post_ = kAdexDecayPost05;
            float decay_elig_ = kAdexDecayElig05;
            float lr_da_ = 4.0f;
            float w_max_pa_ = kAdexMaxWeightPa;
            uint32_t sat_flag_ = 0u;
            uint32_t last_spike_count_ = 0u;
            uint64_t init_generation_ = 0uLL;
            std::size_t total_device_bytes_ = 0u;
            std::string device_name_ = "CPU-FP32-Ref";

            std::vector<float> v_;
            std::vector<float> w_;
            std::vector<float> i_exc_;
            std::vector<float> i_inh_;
            std::vector<float> i_ext_;
            std::vector<float> post_trace_;
            std::vector<uint64_t> i_exc_q_;
            std::vector<uint64_t> i_inh_q_;
            std::vector<uint32_t> spike_list_;
            std::vector<uint32_t> csr_row_ptr_;
            std::vector<uint32_t> csr_syn_packed_;
            std::vector<float> e_ij_;
            std::vector<float> shadow_w_;

            float ocl_da_delta_staging_ = 0.0f;
            OclHandles ocl_ {};
        };
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
