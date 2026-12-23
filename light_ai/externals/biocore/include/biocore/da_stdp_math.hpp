// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/da_stdp_math.hpp
// Closed-form 3-factor DA-STDP primitives (pre-trace, post-trace, DA/eligibility). Every function here is pure
// (no I/O, no state, no PRNG), deterministic FP64 (0 ULP A55 vs A76), and noexcept. FP contraction (FMA fusion)
// is disabled project-wide via -ffp-contract=off in LIGHT_AI_FP_FLAGS; no per-TU pragma required.
// Simultaneous pre+post spike (dt_ms == 0) is defined to return zero eligibility update: see dt_zero_policy() below.
// D1 synapses potentiate on positive DA; D2 synapses depress on positive DA (SYN_TYPE_* polarity switch in da_apply).
// When da_stdp_gate == 0 (QuietWatch / DA_curiosity decoupled), da_apply() returns w clamped to [w_min, w_max].
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "biocore/flavour.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        // D1: potentiation on +DA (normal LTP path). D2: depression on +DA (inverted LTD path).
        enum class SynType : uint8_t
        {
            kD1 = 0,
            kD2 = 1,
        };

        // CpuNeonFp64Backend::syn_type_ stores SynType values directly (0 = kD1 excitatory, 1 = kD2 inhibitory). Any
        // other byte is not a valid synapse type and maps to kD1 (the backend import rejects such a byte anyway).
        constexpr uint8_t syn_type_byte( const SynType t ) noexcept { return static_cast<uint8_t>( t ); }
        constexpr SynType syn_type_from_byte( const uint8_t b ) noexcept
        {
            return ( b == syn_type_byte( SynType::kD2 ) ) ? SynType::kD2 : SynType::kD1;
        }

        // Returns the pair-based eligibility update dE_ij for one pre-post spike pair separated by dt_ms (ms).
        // dt_ms > 0: pre fires before post (LTP window, exp(-dt / tau_pre)).
        // dt_ms < 0: post fires before pre (LTD window, -exp(dt / tau_post)).
        // dt_ms == 0 (bit-equal to +0.0 or -0.0): dt_zero_policy() wins; this function returns 0.0.
        // pre_trace and post_trace are the running exponentially-decayed spike traces at the spike boundary (both in
        // [0, 1]); dt_ms is already analytically decayed by the caller.
        double stdp_eligibility_update( double pre_trace, double post_trace, double dt_ms, double tau_pre_ms,
                                        double tau_post_ms ) noexcept;

        // Clamp-safe 3-factor DA application: w' = clamp(w + lr * da_delta * e_ij, w_min, w_max).
        // gate == 0: returns w clamped to [w_min, w_max] (QuietWatch / DA_curiosity decoupled from STDP).
        // syn_type == kD2: flips the sign of da_delta before applying (D2 depression on +DA).
        // Validates first: w_min and w_max finite and w_min <= w_max (else w is returned unchanged, never clamped
        // against invalid bounds); then lr >= 0 and all other inputs finite (else w clamped to [w_min, w_max], or
        // w_min for a non-finite w).
        inline double da_apply( const double w, const double e_ij, const double da_delta, const double lr,
                                const double w_min, const double w_max, const uint8_t da_stdp_gate,
                                const SynType syn_type ) noexcept
        {
            // Invalid bounds (NaN, +-inf or inverted): std::clamp would be UB, so w is returned unchanged.
            if ( !std::isfinite( w_min ) || !std::isfinite( w_max ) || !( w_min <= w_max ) )
            {
                return w;
            }
            if ( !std::isfinite( w ) )
            {
                return w_min;
            }
            // gate == 0: QuietWatch -- no plasticity, w only kept inside the valid range.
            const bool inputs_ok = std::isfinite( e_ij ) && std::isfinite( da_delta ) && std::isfinite( lr ) && lr >= 0.0;
            if ( da_stdp_gate == 0u || !inputs_ok )
            {
                return std::clamp( w, w_min, w_max );
            }
            // D2 synapses depress on positive DA: flip the sign of the DA signal.
            const double eff_da = ( syn_type == SynType::kD2 ) ? -da_delta : da_delta;
            const double next = w + ( lr * eff_da * e_ij );
            return std::isfinite( next ) ? std::clamp( next, w_min, w_max ) : std::clamp( w, w_min, w_max );
        }

        // Analytic eligibility decay over dt_ms: e' = e * exp(-dt_ms / tau_e_ms). dt_ms < 0 is treated as 0 (no
        // backwards decay). tau_e_ms <= 0 returns 0.0 (fully-decayed by policy). FP64, no FMA, no errno.
        double eligibility_decay_analytic( double e_ij, double dt_ms, double tau_e_ms ) noexcept;

        // The deterministic tie-break for the dt_ms == 0 case: returns 0.0 (no update). We pick "zero update" over
        // "fixed pre-then-post" because it keeps the full 3-factor product e * da identically zero on exact
        // simultaneity, which is the easiest invariant to unit-test and the one the orchestrator relies on when it
        // merges the Phase C delta log.
        double dt_zero_policy( double pre_trace, double post_trace, double tau_pre_ms, double tau_post_ms ) noexcept;

        // Single-precision 3-factor DA-STDP weight update matching da_apply() semantics (Tier 1 FP32).
        inline float da_apply_f32( const float w,
                                   const float e_ij,
                                   const float da_delta,
                                   const float lr,
                                   const float w_min,
                                   const float w_max,
                                   const uint8_t da_stdp_gate,
                                   const SynType syn_type ) noexcept
        {
            if ( !std::isfinite( w_min ) || !std::isfinite( w_max ) || !( w_min <= w_max ) )
            {
                return w;
            }
            if ( !std::isfinite( w ) )
            {
                return w_min;
            }
            const bool inputs_ok = std::isfinite( e_ij ) && std::isfinite( da_delta ) && std::isfinite( lr ) && ( lr >= 0.0f );
            if ( ( da_stdp_gate == 0u ) || !inputs_ok )
            {
                return std::clamp( w, w_min, w_max );
            }
            const float sign = ( syn_type == SynType::kD2 ) ? -1.0f : 1.0f;
            const float next_w = w + ( sign * lr * da_delta * e_ij );
            if ( !std::isfinite( next_w ) )
            {
                return std::clamp( w, w_min, w_max );
            }
            return std::clamp( next_w, w_min, w_max );
        }

        // Maps tonic 5-HT (sht in [0, 1], baseline 0.5) monotonically to eligibility decay gamma in
        // [min_gamma, max_gamma] subset (0, 1). Higher 5-HT slows decay (longer temporal horizon).
        // Exact baseline match at sht == 0.5; fail-closed on non-finite or inverted bounds.
        inline double compute_sht_eligibility_gamma( const double sht, const double base_gamma,
                                                     const double min_gamma,
                                                     const double max_gamma ) noexcept
        {
            constexpr double fallback_gamma = 0.999;
            const bool bounds_ok = std::isfinite( min_gamma ) && std::isfinite( base_gamma ) &&
                                   std::isfinite( max_gamma ) && ( min_gamma > 0.0 ) &&
                                   ( min_gamma <= base_gamma ) && ( base_gamma <= max_gamma ) &&
                                   ( max_gamma < 1.0 );
            if ( !bounds_ok )
            {
                return fallback_gamma;
            }
            if ( !std::isfinite( sht ) )
            {
                return base_gamma;
            }
            const double clamped_sht = std::clamp( sht, 0.0, 1.0 );
            if ( clamped_sht == 0.5 )
            {
                return base_gamma;
            }
            if ( clamped_sht < 0.5 )
            {
                const double t = ( 0.5 - clamped_sht ) * 2.0;
                return std::clamp( base_gamma - ( t * ( base_gamma - min_gamma ) ), min_gamma,
                                   base_gamma );
            }
            const double t = ( clamped_sht - 0.5 ) * 2.0;
            return std::clamp( base_gamma + ( t * ( max_gamma - base_gamma ) ), base_gamma,
                               max_gamma );
        }
    }  // namespace BIOCORE_FLAVOUR_NS

    // ODR marker: placed in the outer namespace so mangling is BIOCORE_FLAVOUR_NS-independent. A double-link of
    // biocore + biocore_cpu fails with "multiple definition" rather than silently ignoring the duplicate.
    void da_stdp_math_one_flavour_per_binary() noexcept;
}  // namespace biocore
