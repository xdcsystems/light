// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/adex_tier1_soa.hpp
// PR-W4-05 (PR-TIER1-L1-SOA-INT16): SoA int16/int32 Tier 1 AdEx core (12 B/N hot,
// 4 B/edge cold se u32 with Q1.14 eligibility), unified Q24 decay LUT (>> 24),
// deterministic Weyl phases, FP32 reference oracle (-DSNN_REF_FP32), Wasserstein-1,
// and AC-05-N1 bottleneck parity helpers.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "biocore/adex_tier1_backend.hpp"
#include "biocore/flavour.hpp"
#include "core/status.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    // Target SoA memory contract (Master Plan v1.5 PR-W4-05 / AC-05-N3):
    //   Hot per-neuron (12 B/N): vw u32 (V_m int16 Q7.8 + w int16 Q11.4), I int32 (Q23.8), ft u32.
    //   Cold per-edge  (4 B/E):  se u32 (shadow_w int16 Q8.7 + elig int16 Q1.14).
    //   With csr_syn_packed (4 B/E) -> 8 B/E total.
    //   15,000 N x 40 syn = 180,000 B (175.8 KiB) hot + 4,800,000 B (4.58 MiB) syn
    //                       + 60,004 B csr_row_ptr = 5,040,004 B (4.81 MiB total).
    //   65,535 N x 40 syn = 786,420 B (767.99 KiB <= 768.0 KiB) hot + 20.00 MiB syn.
    inline constexpr uint32_t kSoaHotBytesPerNeuron = 12u;
    inline constexpr uint32_t kSoaColdSeBytesPerEdge = 4u;
    inline constexpr uint32_t kSoaSynTotalBytesPerEdge = 8u;
    inline constexpr uint32_t kSoaMaxHotL2Bytes = 768u * 1024u;  // 786,432 B
    inline constexpr uint32_t kSoaCanonicalSynPerNeuron = 40u;

    // Fixed-point scales.
    inline constexpr int32_t kSoaVmFracBits = 8;        // Q7.8:  [-128.0, +127.996] mV, LSB = 2^-8 mV
    inline constexpr float kSoaVmScale = 256.0f;
    inline constexpr float kSoaInvVmScale = 1.0f / 256.0f;

    inline constexpr int32_t kSoaWFracBits = 4;         // Q11.4: [-2048.0, +2047.9375] pA, LSB = 2^-4 pA
    inline constexpr float kSoaWScale = 16.0f;
    inline constexpr float kSoaInvWScale = 1.0f / 16.0f;

    inline constexpr int32_t kSoaIFracBits = 8;         // Q23.8: +-8.38e6 pA, LSB = 2^-8 pA
    inline constexpr float kSoaIScale = 256.0f;
    inline constexpr float kSoaInvIScale = 1.0f / 256.0f;

    inline constexpr int32_t kSoaShadowWFracBits = 7;   // Q8.7:  [0, 255.992] pA, matches kAdexQScale=128
    inline constexpr float kSoaShadowWScale = 128.0f;

    inline constexpr int32_t kSoaEligFracBits = 14;     // Q1.14: [-2.0, +1.99993896], LSB = 2^-14
    inline constexpr int32_t kSoaEligOne = 1 << 14;     // 16384
    inline constexpr float kSoaEligScale = 16384.0f;
    inline constexpr float kSoaInvEligScale = 1.0f / 16384.0f;

    inline constexpr int32_t kSoaTraceFracBits = 6;     // uint8 Q2.6: [0, 3.984375]
    inline constexpr float kSoaTraceScale = 64.0f;

    // Unified Q24 exponential decay LUT (x_next = (int32_t)(((int64_t)x * lut) >> 24)).
    inline constexpr int32_t kSoaQ24Shift = 24;
    inline constexpr uint32_t kSoaQ24One = 1u << 24;

    // Saturation latch flags (sat_flag == 0 required in normal operation).
    inline constexpr uint32_t kSoaSatNone = 0u;
    inline constexpr uint32_t kSoaSatVm = 1u << 0;
    inline constexpr uint32_t kSoaSatW = 1u << 1;
    inline constexpr uint32_t kSoaSatI = 1u << 2;
    inline constexpr uint32_t kSoaSatElig = 1u << 3;
    inline constexpr uint32_t kSoaSatShadowW = 1u << 4;
    inline constexpr uint32_t kSoaSatNonFinite = 1u << 5;

    // Grönwall and bottleneck parity gates (Master Plan v1.5 PR-W4-05 / AC-05-N1).
    inline constexpr double kSoaGronwallMaxDvMvAtDt1Ms = 0.1025;
    inline constexpr double kSoaWassersteinMaxMs = 0.5;
    inline constexpr double kSoaBottleneckMaxDtMs = 2.0;

    struct SoaQ24DecayLut
    {
        uint32_t decay_exc_q24 = 0u;   // exp(-dt / 5.0 ms)
        uint32_t decay_inh_q24 = 0u;   // exp(-dt / 2.5 ms)
        uint32_t decay_post_q24 = 0u;  // exp(-dt / 20.0 ms)
        uint32_t decay_elig_q24 = 0u;  // exp(-dt / 200.0 ms)
        uint32_t decay_w_q24 = 0u;     // exp(-dt / 120.0 ms)
        float dt_ms = 0.5f;
    };

    struct SoaTier1MemoryBudget
    {
        uint64_t hot_bytes = 0uLL;          // 12 * N
        uint64_t csr_row_ptr_bytes = 0uLL;  // 4 * (N + 1)
        uint64_t csr_syn_bytes = 0uLL;      // 4 * E
        uint64_t cold_se_bytes = 0uLL;      // 4 * E
        uint64_t syn_total_bytes = 0uLL;    // 8 * E
        uint64_t total_bytes = 0uLL;        // hot + csr_row_ptr + syn_total
    };

    struct AdexSoaConfig
    {
        uint32_t n_neurons = 0u;
        float dt_ms = kAdexDt05Ms;  // 0.5f (default per AC-05-N1) or 1.0f
        bool enable_weyl_phase = true;
        bool enable_oracle = true;
    };

    struct AdexSoaStepMetrics
    {
        uint32_t spike_count = 0u;
        uint32_t sat_flag = 0u;
    };

    // Bottleneck parity single-point result (AC-05-N1).
    struct AdexBottleneckPoint
    {
        float i_mult = 0.0f;
        float i_ext_pa = 0.0f;
        bool oracle_spiked = false;
        double oracle_t1_ms = 0.0;
        bool test_spiked = false;
        double test_t1_ms = 0.0;
        double dt_err_ms = 0.0;
    };

    // Packing / unpacking helpers (12 B/N hot, 4 B/E cold se).
    uint32_t pack_soa_vw( int16_t v_q78, int16_t w_q114 ) noexcept;
    int16_t unpack_soa_v_q78( uint32_t vw ) noexcept;
    int16_t unpack_soa_w_q114( uint32_t vw ) noexcept;

    uint32_t pack_soa_ft( uint16_t last_fire_tick, uint8_t weyl_phi, uint8_t post_trace_q26 ) noexcept;
    uint16_t unpack_soa_last_fire_tick( uint32_t ft ) noexcept;
    uint8_t unpack_soa_weyl_phi( uint32_t ft ) noexcept;
    uint8_t unpack_soa_post_trace_q26( uint32_t ft ) noexcept;

    uint32_t pack_soa_se( int16_t shadow_w_q87, int16_t elig_q114 ) noexcept;
    int16_t unpack_soa_shadow_w_q87( uint32_t se ) noexcept;
    int16_t unpack_soa_elig_q114( uint32_t se ) noexcept;

    // Saturating fixed-point helpers (latch sat_flag on saturation).
    int16_t quantize_q114_sat( float val, uint32_t& sat_flag ) noexcept;
    int16_t add_q114_sat( int16_t a, int32_t delta, uint32_t& sat_flag ) noexcept;
    int32_t apply_q24_decay( int32_t x, uint32_t lut_q24 ) noexcept;

    // Deterministic golden-ratio Weyl phase in [0..255] for neuron index i.
    uint8_t compute_weyl_phase_u8( uint32_t neuron_idx ) noexcept;

    // Exact Q24 decay LUT lookup (fail-closed for dt outside {0.5, 1.0}).
    Status resolve_soa_q24_lut( float dt_ms, SoaQ24DecayLut& out_lut ) noexcept;

    // Exact memory budget calculation (overflow-safe).
    SoaTier1MemoryBudget compute_soa_tier1_budget( uint32_t n_neurons, uint32_t n_edges ) noexcept;

    // 1D empirical Wasserstein-1 distance (in ms) between two sorted spike-time arrays.
    double compute_wasserstein_1_ms( const std::vector<double>& a_ms, const std::vector<double>& b_ms ) noexcept;

    // Exact FP32 single-neuron AdEx first-spike timing (AC-05-N1 oracle & dt sweep).
    bool simulate_adex_single_fp32_first_spike( float i_ext_pa,
                                                float dt_ms,
                                                float t_max_ms,
                                                double& out_t1_ms ) noexcept;

    // SoA int16/int32 single-neuron first-spike timing (AC-05-N1 parity).
    bool simulate_adex_single_soa_first_spike( float i_ext_pa,
                                               float dt_ms,
                                               float t_max_ms,
                                               double& out_t1_ms,
                                               uint32_t& out_sat_flag ) noexcept;

    // Evaluates AC-05-N1 bottleneck grid I = [1.20..3.00] * 180 pA (plus 1.05, 1.10 non-spiking).
    void evaluate_adex_bottleneck_grid( float dt_ms,
                                        bool use_soa_int16,
                                        std::vector<AdexBottleneckPoint>& out_points,
                                        uint32_t& out_sat_flag ) noexcept;

    // SoA int16/int32 Tier 1 AdEx core (and optional -DSNN_REF_FP32 reference oracle).
    class AdexTier1SoaCore
    {
    public:
        Status init( const AdexSoaConfig& cfg, const AdexTier1Topology& topo ) noexcept;
        Status step( const AdexTier1StepConfig& step_cfg, AdexSoaStepMetrics& out_metrics ) noexcept;
        Status step_fp32_oracle( const AdexTier1StepConfig& step_cfg, AdexSoaStepMetrics& out_metrics ) noexcept;
        void reset() noexcept;

        Status inject_ext_current_pa( uint32_t neuron_idx, float current_pa ) noexcept;
        Status inject_syn_current_pa( uint32_t neuron_idx, float current_pa ) noexcept;
        void clear_ext_current() noexcept;

        bool initialized() const noexcept { return initialized_; }
        uint32_t n_neurons() const noexcept { return n_neurons_; }
        uint32_t n_edges() const noexcept { return n_edges_; }
        float dt_ms() const noexcept { return lut_.dt_ms; }
        uint32_t sat_flag() const noexcept { return sat_flag_; }
        uint32_t tick() const noexcept { return tick_; }
        SoaTier1MemoryBudget memory_budget() const noexcept { return compute_soa_tier1_budget( n_neurons_, n_edges_ ); }

        const std::vector<uint32_t>& hot_vw() const noexcept { return vw_; }
        const std::vector<int32_t>& hot_i() const noexcept { return i_net_; }
        const std::vector<uint32_t>& hot_ft() const noexcept { return ft_; }
        const std::vector<uint32_t>& cold_se() const noexcept { return se_; }
        const std::vector<uint32_t>& csr_row_ptr() const noexcept { return csr_row_ptr_; }
        const std::vector<uint32_t>& csr_syn_packed() const noexcept { return csr_syn_packed_; }
        const std::vector<uint32_t>& spike_list() const noexcept { return spike_list_; }
        const std::vector<int32_t>& i_ext_q8() const noexcept { return i_ext_q8_; }
        const SoaQ24DecayLut& decay_lut() const noexcept { return lut_; }
        bool elig_dirty() const noexcept { return elig_dirty_; }

        // Event-driven Tier 1 single-neuron & sparse-spike hooks (PR-W4-06, zero alloc).
        bool step_single_neuron_event( uint32_t neuron_idx, uint16_t tick_u16, bool& out_spiked ) noexcept;
        void scatter_sparse_spikes( const std::vector<uint32_t>& spikes, uint32_t spike_count,
                                    const AdexTier1StepConfig& step_cfg, std::vector<uint64_t>& next_active_bits,
                                    std::vector<uint32_t>& next_active_queue ) noexcept;
        void advance_event_tick( const AdexTier1StepConfig& step_cfg,
                                 const std::vector<uint32_t>& spikes, uint32_t spike_count ) noexcept;

        float read_v_mv( uint32_t neuron_idx ) const noexcept;
        float read_w_pa( uint32_t neuron_idx ) const noexcept;
        float read_elig( uint32_t edge_idx ) const noexcept;
        float read_shadow_w_pa( uint32_t edge_idx ) const noexcept;

        float read_oracle_v_mv( uint32_t neuron_idx ) const noexcept;
        const std::vector<uint32_t>& oracle_spike_list() const noexcept { return oracle_spike_list_; }
        uint64_t oracle_memory_bytes() const noexcept;

    private:
        void init_neuron_states() noexcept;
        void init_edge_states( const AdexTier1Topology& topo ) noexcept;
        void scatter_spikes( const AdexTier1StepConfig& step_cfg ) noexcept;
        void deliver_sparse_synapse( uint32_t packed, std::vector<uint64_t>& next_active_bits,
                                     std::vector<uint32_t>& next_active_queue ) noexcept;
        void step_fp32_state( const AdexTier1StepConfig& step_cfg, std::vector<float>& v_buf,
                              std::vector<float>& w_buf, std::vector<float>& i_net_buf,
                              std::vector<uint32_t>& spk_buf, AdexSoaStepMetrics& out_metrics ) noexcept;
        void scatter_fp32_spikes( const AdexTier1StepConfig& step_cfg, const std::vector<uint32_t>& spk_buf,
                                  std::vector<float>& i_net_buf ) noexcept;
        void decay_and_pulse_eligibility() noexcept;
        void apply_dopamine_shadow_weights( float da_clamped ) noexcept;
        void apply_plasticity( const AdexTier1StepConfig& step_cfg ) noexcept;
        void mirror_fp32_to_soa( const std::vector<float>& v_buf, const std::vector<float>& w_buf,
                                 const std::vector<float>& i_net_buf,
                                 const std::vector<uint32_t>& spk_buf ) noexcept;

        bool initialized_ = false;
        bool enable_weyl_phase_ = true;
        bool enable_oracle_ = true;
        bool elig_dirty_ = false;
        uint32_t n_neurons_ = 0u;
        uint32_t n_edges_ = 0u;
        uint32_t tick_ = 0u;
        uint32_t sat_flag_ = 0u;
        SoaQ24DecayLut lut_{};

        // Hot SoA buffers: 12 B/N total (vw u32 + i_net int32 + ft u32).
        // Single signed i_net_ Q23.8 channel (mandated by 12 B/N L2 budget: 65,535*12 <= 768 KiB)
        // uses sign-selected Q24 decay (decay_exc_q24 for I >= 0, decay_inh_q24 for I < 0).
        std::vector<uint32_t> vw_;
        std::vector<int32_t> i_net_;
        std::vector<uint32_t> ft_;

        // CSR + cold plasticity: 4 B/E csr_syn_packed + 4 B/E se = 8 B/E.
        std::vector<uint32_t> csr_row_ptr_;
        std::vector<uint32_t> csr_syn_packed_;
        std::vector<uint32_t> se_;

        // Off-hot external input / spike output staging.
        std::vector<int32_t> i_ext_q8_;
        std::vector<uint32_t> spike_list_;

        // FP32 reference oracle state (used for lock-step A/B).
        std::vector<float> oracle_v_;
        std::vector<float> oracle_w_;
        std::vector<float> oracle_i_net_;
        std::vector<uint32_t> oracle_spike_list_;

#ifdef SNN_REF_FP32
        // Independent FP32 state for -DSNN_REF_FP32 step() path so lock-step A/B
        // calling step() + step_fp32_oracle() on one instance never double-steps oracle_*.
        std::vector<float> ref_v_;
        std::vector<float> ref_w_;
        std::vector<float> ref_i_net_;
        std::vector<uint32_t> ref_spike_list_;
#endif
    };
}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
