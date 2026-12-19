// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/bio_invariant_telemetry.hpp
// PR-VERIFY-1 + PR-HORIZON-1: exact 32 B per-step BioCore invariant & pre-NaN blow-up sentinel telemetry,
// shared by CpuNeonFp64Backend and MaliOpenCl3Backend. Every comparison is ordered, so a NaN sets only kInvNonFinite.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace biocore
{
    // |V_m| watchdog bound (mV). Mirrored by BIOCORE_VM_ABS_MAX_MV in kernels/biocore_step.cl.
    inline constexpr float kVmAbsMaxMv = 250.0f;
    // Pre-NaN stiffness rate bound |dV_m/dt| (mV/ms). Mirrored by BIOCORE_DV_DT_MAX_MV_PER_MS.
    inline constexpr float kMaxDvDtMvPerMs = 1000.0f;
    // Strictly positive Nernst floor in normalized mol units (identifier retains historical Mm suffix).
    // Mirrored by BIOCORE_MIN_POSITIVE_ION_MOL.
    inline constexpr float kMinPositiveIonMm = 1.0e-5f;
    // Synaptic weight ceiling for DA-STDP runaway detection. Mirrored by BIO_WEIGHT_MAX.
    inline constexpr float kMaxSynWeight = 4.0f;

    inline constexpr float kMinIonConcSentinel = std::numeric_limits<float>::max();  // 0x7F7FFFFFu
    inline constexpr uint32_t kNoFaultCompartment = 0xFFFFFFFFu;

    inline constexpr uint32_t kInvIonNegNa = 1u << 0u;     // Na intra or extra pool < 0
    inline constexpr uint32_t kInvIonNegK = 1u << 1u;      // K intra or extra pool < 0
    inline constexpr uint32_t kInvIonNegCa = 1u << 2u;     // Ca intra or extra pool < 0
    inline constexpr uint32_t kInvIonNegCl = 1u << 3u;     // Cl intra or extra pool < 0
    inline constexpr uint32_t kInvGateRange = 1u << 4u;    // HH gate m/h/n < 0 or > 1
    inline constexpr uint32_t kInvGrnNeg = 1u << 5u;       // host GRN matrix entry < 0 or > 1 (host-side on both backends)
    inline constexpr uint32_t kInvVmBound = 1u << 6u;      // |V_m| > kVmAbsMaxMv
    inline constexpr uint32_t kInvNonFinite = 1u << 7u;    // any NaN/Inf in V_m, dV_m/dt, gates, ion pools, weights or GRN
    inline constexpr uint32_t kInvDvDtStiff = 1u << 8u;    // |dV_m/dt| > kMaxDvDtMvPerMs (pre-NaN stiffness sentinel)
    inline constexpr uint32_t kInvIonMinFloor = 1u << 9u;  // 0 <= ion pool < kMinPositiveIonMm (pre-negativity Nernst floor)
    inline constexpr uint32_t kInvWeightBound = 1u << 10u; // DA-STDP synaptic weight |W| > kMaxSynWeight
    inline constexpr uint32_t kInvIonDrift = 1u << 11u;    // host-side ion_drift_max > max_ion_drift_certified
    inline constexpr uint32_t kInvIonNegFirst = kInvIonNegNa;  // ion bit i == kInvIonNegFirst << i (i = kIonNa..kIonCl)
    inline constexpr uint32_t kInvAllBits = 0xFFFu;

    // Exact 8-slot (32 B) POD layout; slots [0..3] preserve PR-VERIFY-1 ABI verbatim.
    // flags: OR of every bit raised in the step_fused window.
    // max_abs_vm: max of finite |V_m| seen in the window (0 when window aborts on kInvNonFinite).
    // fault_count: distinct compartments with a non-zero local mask in the window (<= active_compartments; GRN-only
    // and weight-only faults do not increment compartment fault_count).
    // max_abs_dv_dt: max of finite |dV_m/dt| (mV/ms) seen in the window.
    // min_ion_conc: min of finite ion pool concentrations (mol), clamped at 0.0f for <= 0.0 (sentinel FLT_MAX).
    // first_fault_compartment: lowest linear compartment index that raised any compartment fault (kNoFaultCompartment if none).
    struct alignas( 8 ) BioInvariantTelemetry
    {
        uint32_t flags = 0u;
        float max_abs_vm = 0.0f;
        uint32_t fault_count = 0u;
        uint32_t reserved = 0u;
        float max_abs_dv_dt = 0.0f;
        float min_ion_conc = kMinIonConcSentinel;
        uint32_t first_fault_compartment = kNoFaultCompartment;
        uint32_t reserved_tail = 0u;
    };
    static_assert( sizeof( BioInvariantTelemetry ) == 32u, "BioInvariantTelemetry must be exact 32 B" );
    static_assert( offsetof( BioInvariantTelemetry, flags ) == 0u, "slot 0 mismatch" );
    static_assert( offsetof( BioInvariantTelemetry, max_abs_vm ) == 4u, "slot 1 mismatch" );
    static_assert( offsetof( BioInvariantTelemetry, fault_count ) == 8u, "slot 2 mismatch" );
    static_assert( offsetof( BioInvariantTelemetry, reserved ) == 12u, "slot 3 mismatch" );
    static_assert( offsetof( BioInvariantTelemetry, max_abs_dv_dt ) == 16u, "slot 4 mismatch" );
    static_assert( offsetof( BioInvariantTelemetry, min_ion_conc ) == 20u, "slot 5 mismatch" );
    static_assert( offsetof( BioInvariantTelemetry, first_fault_compartment ) == 24u, "slot 6 mismatch" );
    static_assert( offsetof( BioInvariantTelemetry, reserved_tail ) == 28u, "slot 7 mismatch" );

    // Fail-closed telemetry returned when a backend is uninitialized, valueless, or fails a lock/enqueue.
    inline BioInvariantTelemetry faulted_invariant_telemetry() noexcept
    {
        return BioInvariantTelemetry { kInvNonFinite, 0.0f, 0u, 0u, 0.0f, kMinIonConcSentinel, kNoFaultCompartment, 0u };
    }

    // True when the telemetry permits a canonical checkpoint export: no flag, no faulted compartment, finite watchdogs.
    inline bool invariant_telemetry_clean( const BioInvariantTelemetry& t ) noexcept
    {
        return ( t.flags == 0u ) && ( t.fault_count == 0u ) && std::isfinite( t.max_abs_vm ) &&
               std::isfinite( t.max_abs_dv_dt ) && std::isfinite( t.min_ion_conc );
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
    // a NaN/Inf raises only kInvNonFinite (range bits need a finite value) and never feeds the watchdog extrema.
    inline uint32_t vm_invariant_flags( const double v_mv ) noexcept
    {
        const bool finite = std::isfinite( v_mv );
        const uint32_t nonfinite = finite ? 0u : kInvNonFinite;
        return nonfinite | ( finite && ( std::fabs( v_mv ) > static_cast<double>( kVmAbsMaxMv ) ) ? kInvVmBound : 0u );
    }

    inline uint32_t dv_dt_invariant_flags( const double dv_dt_mv_per_ms ) noexcept
    {
        const bool finite = std::isfinite( dv_dt_mv_per_ms );
        const uint32_t nonfinite = finite ? 0u : kInvNonFinite;
        const bool stiff = finite && ( std::fabs( dv_dt_mv_per_ms ) > static_cast<double>( kMaxDvDtMvPerMs ) );
        return nonfinite | ( stiff ? kInvDvDtStiff : 0u );
    }

    inline uint32_t ion_invariant_flags( const uint32_t ion_idx, const double amount ) noexcept
    {
        const bool finite = std::isfinite( amount );
        const uint32_t nonfinite = finite ? 0u : kInvNonFinite;
        return nonfinite | ( finite && ( amount < 0.0 ) ? ( kInvIonNegFirst << ion_idx ) : 0u );
    }

    inline uint32_t ion_floor_invariant_flags( const double amount ) noexcept
    {
        const bool finite = std::isfinite( amount );
        const bool low = finite && ( amount >= 0.0 ) && ( amount < static_cast<double>( kMinPositiveIonMm ) );
        return low ? kInvIonMinFloor : 0u;
    }

    inline uint32_t gate_invariant_flags( const double gate ) noexcept
    {
        const bool finite = std::isfinite( gate );
        const uint32_t nonfinite = finite ? 0u : kInvNonFinite;
        return nonfinite | ( finite && ( ( gate < 0.0 ) || ( gate > 1.0 ) ) ? kInvGateRange : 0u );
    }

    inline uint32_t weight_invariant_flags( const double weight ) noexcept
    {
        const bool finite = std::isfinite( weight );
        const uint32_t nonfinite = finite ? 0u : kInvNonFinite;
        const bool over = finite && ( std::fabs( weight ) > static_cast<double>( kMaxSynWeight ) );
        return nonfinite | ( over ? kInvWeightBound : 0u );
    }
}  // namespace biocore
