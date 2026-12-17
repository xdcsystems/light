// SPDX-License-Identifier: MIT
// externals/biocore/src/da_stdp_math.cpp
// dt_ms == 0 is defined to return 0.0 eligibility update (see dt_zero_policy() in the header).
// Disable FP contraction (FMA fusion) for 0-ULP A55/A76 parity. STDC pragma is C99-only;
// GCC disables contraction by default in -O1+ standard modes anyway, so the guard suffices.
#ifdef __clang__
#pragma STDC FP_CONTRACT OFF
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "biocore/da_stdp_math.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        double stdp_eligibility_update( const double pre_trace, const double post_trace, const double dt_ms, const double tau_pre_ms,
                const double tau_post_ms ) noexcept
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
                if ( !( tau_pre_ms > 0.0 ) )
                {
                    return 0.0;
                }
                const double decay = std::exp( -dt_ms / tau_pre_ms );
                return pre_trace * decay;
            }
            // dt_ms < 0: LTD side
            if ( !( tau_post_ms > 0.0 ) )
            {
                return 0.0;
            }
            const double decay = std::exp( dt_ms / tau_post_ms );
            return -post_trace * decay;
        }

        double da_apply(
                const double w, const double e_ij, const double da_delta, const double lr, const double w_min, const double w_max ) noexcept
        {
            if ( !std::isfinite( w ) || !std::isfinite( e_ij ) || !std::isfinite( da_delta ) || !std::isfinite( lr ) )
            {
                return std::clamp( w, w_min, w_max );
            }
            const double next = w + ( lr * da_delta * e_ij );
            if ( !std::isfinite( next ) )
            {
                return std::clamp( w, w_min, w_max );
            }
            return std::clamp( next, w_min, w_max );
        }

        double eligibility_decay_analytic( const double e_ij, const double dt_ms, const double tau_e_ms ) noexcept
        {
            if ( !std::isfinite( e_ij ) )
            {
                return 0.0;
            }
            if ( !( tau_e_ms > 0.0 ) )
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

        double dt_zero_policy( const double /* pre_trace */, const double /* post_trace */, const double /* tau_pre_ms */,
                const double /* tau_post_ms */ ) noexcept
        {
            // Exact simultaneity contributes zero to eligibility. Keeps the 3-factor product e * da identically
            // zero on dt == 0 and makes the unit test a single equality check.
            return 0.0;
        }

        void da_stdp_math_one_flavour_per_binary() noexcept {}
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
