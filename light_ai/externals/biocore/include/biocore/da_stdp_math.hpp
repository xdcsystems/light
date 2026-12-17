// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/da_stdp_math.hpp
// Closed-form 3-factor DA-STDP primitives (pre-trace, post-trace, DA/eligibility). Every function here is pure
// (no I/O, no state, no PRNG), deterministic FP64 (0 ULP A55 vs A76), and noexcept. The .cpp carries
// #pragma STDC FP_CONTRACT OFF so the compiler cannot fold a multiply-add into an FMA; combined with
// -ffp-contract=off at the build level it protects the per-platform 0-ULP guarantee. Simultaneous pre+post spike
// (dt_ms == 0) is defined to return zero eligibility update: see dt_zero_policy() below.
#pragma once

#include <cstddef>

#include "biocore/flavour.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        // Returns the pair-based eligibility update dE_ij for one pre-post spike pair separated by dt_ms (ms).
        // dt_ms > 0: pre fires before post (LTP window, exp(-dt / tau_pre)).
        // dt_ms < 0: post fires before pre (LTD window, -exp(dt / tau_post)).
        // dt_ms == 0 (bit-equal to +0.0 or -0.0): dt_zero_policy() wins; this function returns 0.0.
        // pre_trace and post_trace are the running exponentially-decayed spike traces at the spike boundary (both in
        // [0, 1]); dt_ms is already analytically decayed by the caller.
        double stdp_eligibility_update( double pre_trace, double post_trace, double dt_ms, double tau_pre_ms, double tau_post_ms ) noexcept;

        // Clamp-safe 3-factor DA application: w' = clamp( w + lr * da_delta * e_ij, w_min, w_max ).
        // Returns the new weight. Does not update e_ij itself (that is a separate decay step).
        double da_apply( double w, double e_ij, double da_delta, double lr, double w_min, double w_max ) noexcept;

        // Analytic eligibility decay over dt_ms: e' = e * exp(-dt_ms / tau_e_ms). dt_ms < 0 is treated as 0 (no
        // backwards decay). tau_e_ms <= 0 returns 0.0 (fully-decayed by policy). FP64, no FMA, no errno.
        double eligibility_decay_analytic( double e_ij, double dt_ms, double tau_e_ms ) noexcept;

        // The deterministic tie-break for the dt_ms == 0 case: returns 0.0 (no update). We pick "zero update" over
        // "fixed pre-then-post" because it keeps the full 3-factor product e * da identically zero on exact
        // simultaneity, which is the easiest invariant to unit-test and the one the orchestrator relies on when it
        // merges the Phase C delta log.
        double dt_zero_policy( double pre_trace, double post_trace, double tau_pre_ms, double tau_post_ms ) noexcept;

        // ODR marker: every TU that defines something in BIOCORE_FLAVOUR_NS emits exactly one such symbol with a
        // name that is the same across flavours, so a double-link of biocore + biocore_cpu fails with "multiple
        // definition of ...one_flavour_per_binary" (externals/biocore/include/biocore/flavour.hpp).
        void da_stdp_math_one_flavour_per_binary() noexcept;
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
