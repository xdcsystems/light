// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/bio_invariant_telemetry.hpp
// PR-VERIFY-1: <= 32 B per-step BioCore invariant telemetry (bitmask + L_inf(|V_m|) watchdog + faulted-compartment count),
// shared by CpuNeonFp64Backend and MaliOpenCl3Backend. Every comparison is ordered, so a NaN sets only kInvNonFinite.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace biocore
{
    // |V_m| watchdog bound (mV). Mirrored by BIOCORE_VM_ABS_MAX_MV in kernels/biocore_step.cl.
    inline constexpr float kVmAbsMaxMv = 250.0f;

    inline constexpr uint32_t kInvIonNegNa = 1u << 0u;   // Na intra or extra pool < 0
    inline constexpr uint32_t kInvIonNegK = 1u << 1u;    // K intra or extra pool < 0
    inline constexpr uint32_t kInvIonNegCa = 1u << 2u;   // Ca intra or extra pool < 0
    inline constexpr uint32_t kInvIonNegCl = 1u << 3u;   // Cl intra or extra pool < 0
    inline constexpr uint32_t kInvGateRange = 1u << 4u;  // HH gate m/h/n < 0 or > 1
    inline constexpr uint32_t kInvGrnNeg = 1u << 5u;     // host GRN matrix entry < 0 or > 1 (host-side on both backends)
    inline constexpr uint32_t kInvVmBound = 1u << 6u;    // |V_m| > kVmAbsMaxMv
    inline constexpr uint32_t kInvNonFinite = 1u << 7u;  // any NaN/Inf in V_m, gates, ion pools or GRN
    inline constexpr uint32_t kInvIonNegFirst = kInvIonNegNa;  // ion bit i == kInvIonNegFirst << i (i = kIonNa..kIonCl)
    inline constexpr uint32_t kInvAllBits = 0xFFu;

    // flags: OR of every bit raised in the step_fused window (tick-0 entry state + each tick's exit state).
    // max_abs_vm: max of the finite |V_m| seen in the window (reset to 0 at step start; NaN never propagates; 0 when the
    // window aborts on kInvNonFinite).
    // fault_count: distinct compartments with a non-zero local mask in the window (<= active_compartments; GRN-only
    // faults do not count). reserved stays 0.
    struct alignas( 8 ) BioInvariantTelemetry
    {
        uint32_t flags = 0u;
        float max_abs_vm = 0.0f;
        uint32_t fault_count = 0u;
        uint32_t reserved = 0u;
    };
    static_assert( sizeof( BioInvariantTelemetry ) <= 32u, "BioInvariantTelemetry must stay <= 32 B" );

    // True when the telemetry permits a checkpoint export: no flag, no faulted compartment, finite watchdog.
    inline bool invariant_telemetry_clean( const BioInvariantTelemetry& t ) noexcept
    {
        return ( t.flags == 0u ) && ( t.fault_count == 0u ) && std::isfinite( t.max_abs_vm );
    }

    // Host GRN check shared by both backends: kInvNonFinite for NaN/Inf, kInvGrnNeg for g < 0 or g > 1 (ordered).
    inline uint32_t grn_invariant_flags( const double* const grn, const std::size_t count ) noexcept
    {
        uint32_t flags = 0u;
        for ( std::size_t i = 0u; i < count; ++i )
        {
            const double g = grn[i];
            const bool finite = std::isfinite( g );
            flags |= finite ? 0u : kInvNonFinite;
            flags |= ( finite && ( ( g < 0.0 ) || ( g > 1.0 ) ) ) ? kInvGrnNeg : 0u;
        }
        return flags;
    }

    // Per-compartment FP64 checks (CPU reference; the Mali kernel mirrors them on dd values). Ordered comparisons:
    // a NaN/Inf raises only kInvNonFinite (range bits need a finite value) and never feeds the watchdog maximum.
    inline uint32_t vm_invariant_flags( const double v_mv ) noexcept
    {
        const bool finite = std::isfinite( v_mv );
        const uint32_t nonfinite = finite ? 0u : kInvNonFinite;
        return nonfinite | ( finite && ( std::fabs( v_mv ) > static_cast<double>( kVmAbsMaxMv ) ) ? kInvVmBound : 0u );
    }

    inline uint32_t ion_invariant_flags( const uint32_t ion_idx, const double amount ) noexcept
    {
        const bool finite = std::isfinite( amount );
        const uint32_t nonfinite = finite ? 0u : kInvNonFinite;
        return nonfinite | ( finite && ( amount < 0.0 ) ? ( kInvIonNegFirst << ion_idx ) : 0u );
    }

    inline uint32_t gate_invariant_flags( const double gate ) noexcept
    {
        const bool finite = std::isfinite( gate );
        const uint32_t nonfinite = finite ? 0u : kInvNonFinite;
        return nonfinite | ( finite && ( ( gate < 0.0 ) || ( gate > 1.0 ) ) ? kInvGateRange : 0u );
    }
}  // namespace biocore
