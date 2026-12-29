// SPDX-License-Identifier: MIT
// include/app/modular_cortex_runtime.hpp
// PR-INT-09: Optional 300K Profile A1 ModularCortexEngine + HybridBridge runtime for BioRuntimeStage.
// Enforces fail-closed preflight (cortex <= 890 MiB, cortex + int16_delta + traces <= 1000 MiB,
// MemAvailable >= 600 MiB, CmaFree >= 150 MiB), allocates deltas/traces strictly AFTER cortex init,
// supports .bion v16r3 NVMe sidecar store, deterministic int16 Q2.13 SR traces, and zero-alloc RT steps.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "biocore/area_registry.hpp"
#include "biocore/bion_sidecar_store.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/hybrid_bridge.hpp"
#include "biocore/modular_cortex_scale.hpp"
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "sys/meminfo_preflight.hpp"

namespace light_ai::app
{
    inline constexpr uint64_t kModularCortexMaxBytes = biocore::kCoolPiConservativeCortexCapBytes;
    inline constexpr uint64_t kModularTotalWithPlasticMaxBytes = 1000uLL * 1024uLL * 1024uLL;
    inline constexpr uint64_t kModularMaxTrainableSynapses = 21000000uLL;
    inline constexpr uint32_t kModularMaxTrainablePct = 7u;

    inline constexpr double kModularTraceQ114Scale = 16383.0;
    inline constexpr double kModularTraceQ213Scale = 8192.0;
    inline constexpr double kModularTraceQ213Min = -4.0;
    inline constexpr double kModularTraceQ213Max = 32767.0 / 8192.0;
    inline constexpr uint64_t kModularTraceDefaultSrSeed = 0x9E3779B97F4A7C15uLL;

    enum class ModularTraceMode : uint8_t
    {
        None = 0u,
        Int16 = 1u,        // Q1.14 fixed-point (scale=16383, range +/-2; round-to-nearest)
        Fp32 = 2u,         // IEEE-754 float32 traces
        Int16Q213Sr = 3u,  // Q2.13 fixed-point (scale=8192, range [-4, +4); deterministic SR)
    };

    inline constexpr bool is_valid_modular_trace_mode( const uint32_t raw ) noexcept { return raw <= 3u; }

    inline ModularTraceMode decode_modular_trace_mode( const uint8_t raw ) noexcept
    {
        switch ( raw )
        {
            case 0u:
                return ModularTraceMode::None;
            case 1u:
                return ModularTraceMode::Int16;
            case 2u:
                return ModularTraceMode::Fp32;
            case 3u:
                return ModularTraceMode::Int16Q213Sr;
            default:
                return ModularTraceMode::Int16;
        }
    }

    // Stateless deterministic SplitMix64 hash from (seed, step, idx); zero heap, zero static.
    uint64_t modular_trace_sr_hash( uint64_t seed, uint64_t step, uint64_t idx ) noexcept;

    // Uniform 53-bit double in [0.0, 1.0) derived deterministically from (seed, step, idx).
    double modular_trace_sr_unit_u53( uint64_t seed, uint64_t step, uint64_t idx ) noexcept;

    // Q1.14 round-to-nearest quantize/dequantize (scale=16383, range [-2, +2]).
    int16_t quantize_trace_q114_rtn( double value ) noexcept;
    double dequantize_trace_q114( int16_t raw ) noexcept;

    // Q2.13 deterministic stochastic rounding quantize/dequantize (scale=8192, range [-4, +4)).
    // Clamps strictly to [-32768, +32767] / 8192.0 ([-4.0, +3.9998779296875]); maps NaN to 0.
    int16_t quantize_trace_q213_sr( double value, uint64_t seed, uint64_t step, uint64_t idx ) noexcept;
    double dequantize_trace_q213( int16_t raw ) noexcept;

    // Unbiased in-place Q2.13 stochastic-rounding trace accumulation (0 heap, 0 static, 0 ULP).
    void update_trace_q213_sr( int16_t& slot, double delta, uint64_t seed, uint64_t step, uint64_t idx ) noexcept;

    struct ModularCortexRuntimeConfig
    {
        bool enabled = false;
        bool use_opencl = false;
        uint32_t scale_divisor = 1u;
        bool enable_int16_delta = true;
        ModularTraceMode trace_mode = ModularTraceMode::Int16;
        uint64_t trainable_synapses = 0uLL;
        std::string sidecar_dir {};
        std::string emmc_backup_dir {};
        std::string meminfo_path = "/proc/meminfo";
        bool require_cma = true;
        uint64_t max_cortex_bytes = kModularCortexMaxBytes;
        uint64_t max_total_bytes = kModularTotalWithPlasticMaxBytes;
        uint64_t trace_sr_seed = kModularTraceDefaultSrSeed;
    };

    struct ModularCortexBudgetReport
    {
        uint32_t total_neurons = 0u;
        uint64_t total_edges = 0uLL;
        uint64_t trainable_synapses = 0uLL;
        uint64_t cortex_with_ec_bytes = 0uLL;
        uint64_t delta_int16_bytes = 0uLL;
        uint64_t traces_bytes = 0uLL;
        uint64_t total_with_plastic_bytes = 0uLL;
        uint64_t mem_available_bytes = 0uLL;
        uint64_t cma_free_bytes = 0uLL;
        bool preflight_ok = false;
        bool opencl_active = false;
        bool sidecar_active = false;
    };

    // Concrete ModularOclStepFn adapter bridging ModularCortexEngine::step into HybridBridge/OCL ABI.
    // Zero heap allocations; fail-closed without mutating out_metrics on error.
    Status modular_engine_step_fn( void* user_ctx,
                                   const biocore::AdexTier1StepConfig& step_cfg,
                                   biocore::AdexTier1StepMetrics& out_metrics ) noexcept;

    // Pure in-memory fail-closed preflight from a pre-parsed MeminfoSnapshot (zero filesystem I/O).
    // Validates MemAvailable >= 600 MiB, CmaFree >= 150 MiB (when require_cma), cortex <= 890 MiB,
    // trainable <= 7% (<= 21M), and cortex + int16_delta + traces <= 1000 MiB.
    Status preflight_modular_cortex_budget_from_snapshot( const ModularCortexRuntimeConfig& cfg,
                                                          const sys::MeminfoSnapshot& mem,
                                                          ModularCortexBudgetReport& out_report ) noexcept;

    // Pure fail-closed preflight BEFORE any cortex/delta/trace allocation.
    // Reads cfg.meminfo_path and delegates to preflight_modular_cortex_budget_from_snapshot.
    Status preflight_modular_cortex_budget( const ModularCortexRuntimeConfig& cfg,
                                            const Log& log,
                                            ModularCortexBudgetReport& out_report ) noexcept;

    class ModularCortexRuntime : private NonCopyable<ModularCortexRuntime>
    {
    public:
        ModularCortexRuntime() noexcept = default;

        // Fail-closed initialization: preflight -> ModularCortexEngine -> HybridBridge ->
        // optional .bion v16r3 sidecar -> post-init int16_delta + traces (strictly AFTER cortex init).
        Status init( const ModularCortexRuntimeConfig& cfg,
                     biocore::CpuNeonFp64Backend& t0_backend,
                     const Log& log ) noexcept;

#if defined(BIOCORE_ENABLE_OPENCL) && (BIOCORE_ENABLE_OPENCL != 0)
        Status init_opencl( const ModularCortexRuntimeConfig& cfg,
                            biocore::MaliOpenCl3Backend& t0_ocl,
                            const biocore::ModularOclSlabBuffers& slab,
                            const Log& log ) noexcept;
#endif

        // Zero-alloc hot step invoked from BioRuntimeStage RT loop (SCHED_FIFO, A76 4-7).
        // Dispatches to slab.step_fn when opencl_active is true, or ModularCortexEngine on CPU.
        Status step_noalloc( const biocore::AdexTier1StepConfig& step_cfg,
                             biocore::AdexTier1StepMetrics& out_metrics ) noexcept;

        // Zero-alloc deterministic trace update supporting Q1.14 RTN, Q2.13 SR, and FP32.
        // Uses a monotonic trace_update_seq_ mixed with step_count_ so repeated intra-step updates
        // to the same idx draw independent SR uniforms while remaining 0-ULP deterministic.
        // Fail-closed on uninitialized/faulted runtime, out-of-range idx, None mode, or non-finite delta.
        Status update_trace_noalloc( std::size_t idx, double delta ) noexcept;

        // Read back decoded trace value at idx (returns 0.0 if out of range or None mode).
        double read_trace_noalloc( std::size_t idx ) const noexcept;

        void reset() noexcept;

        bool ready() const noexcept { return ready_; }
        bool faulted() const noexcept { return faulted_; }
        bool sidecar_ready() const noexcept { return sidecar_ready_; }
        ModularTraceMode trace_mode() const noexcept { return trace_mode_; }
        std::size_t trace_count() const noexcept;
        std::size_t delta_capacity() const noexcept { return delta_int16_.capacity(); }
        std::size_t traces_i16_capacity() const noexcept { return traces_i16_.capacity(); }
        std::size_t traces_f32_capacity() const noexcept { return traces_f32_.capacity(); }
        const ModularCortexBudgetReport& budget() const noexcept { return budget_; }
        biocore::ModularOclStepFn step_fn() const noexcept { return &modular_engine_step_fn; }
        uint64_t step_count() const noexcept { return step_count_; }
        uint64_t trace_update_seq() const noexcept { return trace_update_seq_; }

    private:
        void release_plastic_buffers() noexcept;
        Status init_sidecar_if_configured( const ModularCortexRuntimeConfig& cfg,
                                           ModularCortexBudgetReport& rep ) noexcept;
        Status allocate_post_init_plastic_buffers( const ModularCortexRuntimeConfig& cfg ) noexcept;

        biocore::AreaRegistry registry_ {};
        biocore::ModularCortexEngine engine_ {};
        biocore::HybridBridge bridge_ {};
        biocore::BionSidecarStore sidecar_store_ {};
        biocore::ModularOclStepFn ocl_step_fn_ = nullptr;
        void* ocl_step_ctx_ = nullptr;
        std::vector<int16_t> delta_int16_ {};
        std::vector<int16_t> traces_i16_ {};
        std::vector<float> traces_f32_ {};
        ModularCortexBudgetReport budget_ {};
        ModularTraceMode trace_mode_ = ModularTraceMode::None;
        uint64_t trace_sr_seed_ = kModularTraceDefaultSrSeed;
        uint64_t step_count_ = 0uLL;
        uint64_t trace_update_seq_ = 0uLL;
        bool ready_ = false;
        bool faulted_ = false;
        bool sidecar_ready_ = false;
    };
}  // namespace light_ai::app
