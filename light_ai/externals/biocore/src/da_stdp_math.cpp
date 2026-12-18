// SPDX-License-Identifier: MIT
// externals/biocore/src/da_stdp_math.cpp
// FP contraction (FMA fusion) is disabled project-wide via LIGHT_AI_FP_FLAGS=-ffp-contract=off.
// No per-TU pragma is required: GCC and Clang both honour -ffp-contract=off globally.
// dt_ms == 0 is defined to return 0.0 eligibility update (see dt_zero_policy() in the header).

#include <cmath>

#include "biocore/da_stdp_math.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        double stdp_eligibility_update( const double pre_trace, const double post_trace, const double dt_ms,
                                        const double tau_pre_ms, const double tau_post_ms ) noexcept
        {
            if ( !std::isfinite( dt_ms ) || !std::isfinite( pre_trace ) || !std::isfinite( post_trace ) )
            {
                return 0.0;
            }
            if ( dt_ms == 0.0 )
            {
                return dt_zero_policy( pre_trace, post_trace, tau_pre_ms, tau_post_ms );
            }
            if ( dt_ms > 0.0 )
            {
                if ( !( tau_pre_ms > 0.0 ) || !std::isfinite( tau_pre_ms ) )
                {
                    return 0.0;
                }
                const double decay = std::exp( -dt_ms / tau_pre_ms );
                return pre_trace * decay;
            }
            // dt_ms < 0: LTD side
            if ( !( tau_post_ms > 0.0 ) || !std::isfinite( tau_post_ms ) )
            {
                return 0.0;
            }
            const double decay = std::exp( dt_ms / tau_post_ms );
            return -post_trace * decay;
        }

        double eligibility_decay_analytic( const double e_ij, const double dt_ms, const double tau_e_ms ) noexcept
        {
            if ( !std::isfinite( e_ij ) || !std::isfinite( dt_ms ) || !std::isfinite( tau_e_ms ) || !( tau_e_ms > 0.0 ) )
            {
                return 0.0;
            }
            if ( !( dt_ms > 0.0 ) )
            {
                return e_ij;
            }
            const double decay = std::exp( -dt_ms / tau_e_ms );
            return e_ij * decay;
        }

        double dt_zero_policy( const double /* pre_trace */, const double /* post_trace */,
                               const double /* tau_pre_ms */, const double /* tau_post_ms */ ) noexcept
        {
            // Exact simultaneity contributes zero to eligibility. Keeps the 3-factor product e * da identically
            // zero on dt == 0 and makes the unit test a single equality check.
            return 0.0;
        }
    }  // namespace BIOCORE_FLAVOUR_NS

    void da_stdp_math_one_flavour_per_binary() noexcept {}
}  // namespace biocore
