// SPDX-License-Identifier: MIT
// PR-W4-06 (PR-TIER1-L2-EVENT-QOS): Event-driven Tier 1 SoA tick, GPU QoS cascade slicing,
// runtime Sigma W_hot_active <= 768 KiB gate, offline sparse CSR spectral radius gate,
// and optional Lyapunov checkerboard mask.

#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

#include "biocore/adex_tier1_soa.hpp"
#include "biocore/aosoa16_layout.hpp"
#include "core/audit_log.hpp"
#include "core/status.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    // GPU QoS cascade slicing constants (PR-W4-06).
    inline constexpr double kQosP1MaxFrameFrac = 0.30;

    // Offline sparse CSR spectral radius power iteration defaults (AC-06-N1).
    inline constexpr uint32_t kSpectralMaxIters = 60u;
    inline constexpr double kSpectralResidualTol = 1.0e-6;
    inline constexpr double kSpectralDefaultSigmaMax = 0.9;
    inline constexpr uint32_t kSpectralFreezeStreak = 3u;

    // Default Tier 0 hot working set and SDR hot bytes for AC-06-N2 accounting.
    inline constexpr uint64_t kDefaultTier0HotBytes = 189952uLL;
    inline constexpr uint64_t kDefaultSdrSingleBankBytes = 90112uLL;
    inline constexpr uint64_t kDefaultSdrDualBankBytes = 180224uLL;

    enum class GpuQosClass : uint8_t
    {
        P0Tier1 = 0u,
        P1Recall = 1u,
        P2SdrReadout = 2u,
        P3IdleReplay = 3u,
    };

    enum class SpectralMatrixMode : uint8_t
    {
        ExcitatoryOnly = 0u,
        EffectiveSigned = 1u,
    };

    struct EventTickConfig
    {
        float dt_ms = kAdexDt05Ms;
        float tau_max_ms = 20.0f;
        uint32_t t_full_ticks = 0u;  // 0 -> auto ceil(5 * tau_max_ms / dt_ms)
        uint64_t tier0_hot_bytes = 0uLL;
        uint64_t sdr_hot_bytes = 0uLL;
        bool enable_lyapunov_mask = false;
    };

    struct EventStepMetrics
    {
        uint32_t active_neurons = 0u;
        uint32_t updated_neurons = 0u;
        uint32_t spike_count = 0u;
        uint32_t sat_flag = 0u;
        double active_frac = 0.0;
        uint64_t w_hot_active_bytes = 0uLL;
    };

    struct HotActiveBreakdown
    {
        uint64_t tier0_hot_bytes = 0uLL;
        uint64_t tier1_active_bytes = 0uLL;
        uint64_t tier1_overhead_bytes = 0uLL;
        uint64_t sdr_hot_bytes = 0uLL;
        uint64_t total_hot_active_bytes = 0uLL;
        bool within_budget = false;
    };

    struct GpuQosBudget
    {
        double frame_budget_ms = 10.0;
        double p0_reserved_ms = 1.5;
        double p1_max_ms = 3.0;
        double p2_max_ms = 1.5;
        double p3_min_slack_ms = 1.0;
    };

    struct GpuQosDecision
    {
        bool allow_p0 = false;
        bool allow_p1 = false;
        uint32_t p1_edge_budget = 0u;
        double p1_allocated_ms = 0.0;
        bool allow_p2 = false;
        bool allow_p3 = false;
        bool overrun = false;
        bool human_floor_applied = false;
    };

    struct SpectralGateConfig
    {
        uint32_t max_iters = kSpectralMaxIters;
        double residual_tol = kSpectralResidualTol;
        double sigma_max_threshold = kSpectralDefaultSigmaMax;
        uint32_t freeze_streak_threshold = kSpectralFreezeStreak;
        SpectralMatrixMode mode = SpectralMatrixMode::ExcitatoryOnly;
        double weight_scale = 1.0;
        double homeo_scale = 1.0;
    };

    struct SpectralGateResult
    {
        double rho_est = 0.0;
        double residual = 0.0;
        uint32_t iters_run = 0u;
        bool converged = false;
        bool violated = false;
        bool plasticity_frozen = false;
        uint32_t consecutive_violations = 0u;
    };

    // Computes T_full = ceil(5 * tau_ms / dt_ms). Fail-closed (returns 0) on invalid inputs.
    uint32_t compute_t_full_ticks( float tau_ms, float dt_ms ) noexcept;

    // Deterministic O(1) Lyapunov checkerboard parity mask.
    bool lyapunov_checkerboard_allow( uint32_t neuron_idx, uint32_t tick, bool enabled ) noexcept;

    // Runtime AC-06-N2 gate: Sigma W_hot_active (Tier 0 + Tier 1 active + overhead + SDR) <= 768 KiB.
    // On budget overrun (Errc::NoMemory), out is populated with diagnostic totals; on Invalid/overflow, out is untouched.
    Status check_w_hot_active_budget( uint64_t tier0_hot_bytes, uint32_t tier1_active_neurons,
                                      uint32_t tier1_total_neurons, uint64_t sdr_hot_bytes,
                                      HotActiveBreakdown& out ) noexcept;

    // Deterministic GPU QoS cascade slicer (P0 Tier 1, P1 recall <= 30% frame, P2 SDR, P3 idle replay).
    Status compute_gpu_qos_schedule( const GpuQosBudget& budget, double p0_elapsed_ms, double p1_est_edge_ms,
                                     uint32_t p1_pending_edges, bool idle_replay_requested,
                                     GpuQosDecision& out ) noexcept;

    // Extended GPU QoS cascade slicer with guaranteed P1 edge floor when human_addressed && p1_pending_edges > 0.
    Status compute_gpu_qos_schedule_ex( const GpuQosBudget& budget, double p0_elapsed_ms, double p1_est_edge_ms,
                                        uint32_t p1_pending_edges, bool idle_replay_requested,
                                        bool human_addressed, uint32_t p1_human_floor_edges,
                                        GpuQosDecision& out ) noexcept;

    // Event-driven Tier 1 dispatcher wrapping AdexTier1SoaCore (zero post-init heap allocations).
    class AdexTier1EventState
    {
    public:
        Status init( uint32_t n_neurons, const EventTickConfig& cfg ) noexcept;
        void reset() noexcept;

        void mark_active( uint32_t neuron_idx ) noexcept;
        void mark_all_active() noexcept;
        void sync_external_inputs( const AdexTier1SoaCore& core ) noexcept;

        Status step_event( AdexTier1SoaCore& core, const AdexTier1StepConfig& step_cfg,
                           EventStepMetrics& out_metrics ) noexcept;

        bool initialized() const noexcept { return initialized_; }
        uint32_t n_neurons() const noexcept { return n_neurons_; }
        uint32_t t_full_ticks() const noexcept { return t_full_ticks_; }
        uint32_t active_count() const noexcept { return static_cast<uint32_t>( active_queue_.size() ); }
        const std::vector<uint32_t>& last_t() const noexcept { return last_t_; }
        const std::vector<uint32_t>& sparse_out_list() const noexcept { return sparse_out_list_; }
        uint32_t sparse_out_count() const noexcept;

    private:
        void enqueue_next_active( uint32_t neuron_idx ) noexcept;
        void clear_next_active() noexcept;
        void enqueue_t_full_refresh( uint32_t tick_now ) noexcept;
        uint32_t process_active_queue( AdexTier1SoaCore& core, uint16_t tick_u16, uint32_t tick_now ) noexcept;

        bool initialized_ = false;
        bool enable_lyapunov_mask_ = false;
        uint32_t n_neurons_ = 0u;
        uint32_t t_full_ticks_ = 0u;
        uint32_t last_seen_tick_ = 0u;
        uint32_t refresh_cursor_ = 0u;
        uint64_t tier0_hot_bytes_ = 0uLL;
        uint64_t sdr_hot_bytes_ = 0uLL;

        std::vector<uint32_t> last_t_;
        std::vector<uint64_t> active_bits_;
        std::vector<uint64_t> next_active_bits_;
        std::vector<uint32_t> active_queue_;
        std::vector<uint32_t> next_active_queue_;
        std::vector<uint32_t> sparse_out_list_;
        std::atomic<int32_t> sparse_out_count_ { 0 };
    };

    enum class CompactCsrFormat : uint8_t
    {
        Bin1bU16Col = 0u,
        Int4U16Col = 1u,
        Int8U16Col = 2u,
    };

    // Zero-copy view for compact intra-column CSR + optional inter-column EC routes (PR-W7-02).
    struct CompactCsrView
    {
        CompactCsrFormat format = CompactCsrFormat::Int4U16Col;
        uint32_t n_neurons = 0u;
        float scale_pa = 1.0f;
        const uint32_t* row_ptr = nullptr;
        const uint16_t* dst_local = nullptr;
        const uint8_t* weights_packed = nullptr;
        const uint32_t* ec_row_ptr = nullptr;
        const uint64_t* ec_entries = nullptr;
        uint32_t ec_row_ptr_count = 0u;
        uint32_t ec_entries_count = 0u;
        uint32_t ec_col_offset = 0u;
        uint32_t ec_col_id = 0u;
    };

    // Offline sparse CSR spectral radius power-iteration gate (AC-06-N1, zero hot-loop heap allocs).
    class SpectralRadiusGate
    {
    public:
        Status init( uint32_t n_neurons ) noexcept;
        void reset_freeze() noexcept;

        Status evaluate_csr( const uint32_t* row_ptr, const uint32_t* syn_packed, uint32_t n_neurons,
                             const SpectralGateConfig& cfg, SpectralGateResult& out,
                             core::AuditLog* audit_log = nullptr, uint64_t ts_mono_ns = 0uLL ) noexcept;

        Status evaluate_compact_csr( const CompactCsrView& view, const SpectralGateConfig& cfg,
                                     SpectralGateResult& out, core::AuditLog* audit_log = nullptr,
                                     uint64_t ts_mono_ns = 0uLL ) noexcept;

        bool initialized() const noexcept { return initialized_; }
        bool frozen() const noexcept { return frozen_; }
        uint32_t consecutive_violations() const noexcept { return consecutive_violations_; }

    private:
        void init_power_vector( SpectralMatrixMode mode ) noexcept;
        void spmv_csr( const uint32_t* row_ptr, const uint32_t* syn_packed, const SpectralGateConfig& cfg,
                       const std::vector<double>& x_in, std::vector<double>& y_out ) const noexcept;
        void spmv_compact_csr( const CompactCsrView& view, const SpectralGateConfig& cfg,
                               const std::vector<double>& x_in,
                               std::vector<double>& y_out ) const noexcept;
        bool check_complex_pair_2d( const uint32_t* row_ptr, const uint32_t* syn_packed, const SpectralGateConfig& cfg,
                                    double& rho_est, double& residual ) noexcept;
        bool run_power_iteration( const uint32_t* row_ptr, const uint32_t* syn_packed, const SpectralGateConfig& cfg,
                                  double& rho_est, double& residual, uint32_t& iters_run ) noexcept;
        void record_outcome( const SpectralGateConfig& cfg, bool violated, double rho_est, uint32_t iters_run,
                             core::AuditLog* audit_log, uint64_t ts_mono_ns ) noexcept;

        bool initialized_ = false;
        bool frozen_ = false;
        uint32_t n_neurons_ = 0u;
        uint32_t consecutive_violations_ = 0u;
        std::vector<double> v_cur_;
        std::vector<double> v_next_;
        std::vector<double> v_aux_;
    };
}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
