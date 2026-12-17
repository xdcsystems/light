// SPDX-License-Identifier: MIT
// Unit tests for externals/biocore/include/biocore/da_stdp_math.hpp:
// 0-ULP determinism of the closed-form 3-factor DA-STDP primitives, the dt == 0 policy, eligibility decay
// convergence, and saturation at w_min / w_max.

#include <cmath>
#include <cstdint>

#include "biocore/da_stdp_math.hpp"
#include "check.hpp"
#include "core/bit_cast.hpp"
#include "suites.hpp"

namespace
{
    void check_eligibility_sign_and_zero( TestRun& t )
    {
        const double pre = 0.7;
        const double post = 0.6;
        const double tau_pre = 20.0;
        const double tau_post = 20.0;

        // dt > 0: pre-before-post, LTP branch returns +pre * exp(-dt / tau_pre)
        const double ltp = biocore::stdp_eligibility_update( pre, post, 5.0, tau_pre, tau_post );
        CHECK( t, ltp > 0.0 );
        CHECK_NEAR( t, ltp, pre * std::exp( -5.0 / tau_pre ), 1e-15 );

        // dt < 0: post-before-pre, LTD branch returns -post * exp(dt / tau_post)
        const double ltd = biocore::stdp_eligibility_update( pre, post, -5.0, tau_pre, tau_post );
        CHECK( t, ltd < 0.0 );
        CHECK_NEAR( t, ltd, -post * std::exp( -5.0 / tau_post ), 1e-15 );

        // dt == 0: policy is zero update
        const double zero_plus = biocore::stdp_eligibility_update( pre, post, 0.0, tau_pre, tau_post );
        CHECK_EQ( t, core::bit_cast<uint64_t>( zero_plus ), core::bit_cast<uint64_t>( 0.0 ) );
        const double zero_neg = biocore::stdp_eligibility_update( pre, post, -0.0, tau_pre, tau_post );
        CHECK_EQ( t, core::bit_cast<uint64_t>( zero_neg ), core::bit_cast<uint64_t>( 0.0 ) );

        // Non-finite inputs return 0.0
        const double nan_in = biocore::stdp_eligibility_update( std::nan( "" ), post, 5.0, tau_pre, tau_post );
        CHECK_EQ( t, nan_in, 0.0 );

        // Non-positive tau returns 0.0 deterministically
        CHECK_EQ( t, biocore::stdp_eligibility_update( pre, post, 1.0, 0.0, tau_post ), 0.0 );
        CHECK_EQ( t, biocore::stdp_eligibility_update( pre, post, -1.0, tau_pre, 0.0 ), 0.0 );
    }

    void check_dt_zero_policy( TestRun& t )
    {
        // dt == 0 contributes zero, regardless of traces or tau: the 3-factor product e * da stays identically 0.
        CHECK_EQ( t, biocore::dt_zero_policy( 0.9, 0.9, 10.0, 10.0 ), 0.0 );
        CHECK_EQ( t, biocore::dt_zero_policy( 0.0, 0.0, 10.0, 10.0 ), 0.0 );
        CHECK_EQ( t, biocore::dt_zero_policy( 1.0, 0.0, 20.0, 15.0 ), 0.0 );
    }

    void check_da_apply_saturation( TestRun& t )
    {
        const double w_min = 0.0;
        const double w_max = 1.0;

        // Clamps at w_max on strong positive DA * e_ij
        const double high = biocore::da_apply( 0.95, 0.5, 1.0, 1.0, w_min, w_max );
        CHECK_NEAR( t, high, w_max, 1e-15 );

        // Clamps at w_min on strong negative push
        const double low = biocore::da_apply( 0.05, 0.5, -1.0, 1.0, w_min, w_max );
        CHECK_NEAR( t, low, w_min, 1e-15 );

        // Non-finite inputs collapse to clamped original w
        const double bad = biocore::da_apply( 1.5, 0.5, std::nan( "" ), 1.0, w_min, w_max );
        CHECK_NEAR( t, bad, w_max, 1e-15 );
    }

    void check_eligibility_decay_convergence( TestRun& t )
    {
        const double tau = 100.0;

        // dt <= 0: pass-through
        CHECK_EQ( t, biocore::eligibility_decay_analytic( 0.5, 0.0, tau ), 0.5 );
        CHECK_EQ( t, biocore::eligibility_decay_analytic( 0.5, -10.0, tau ), 0.5 );

        // Non-finite e: 0
        CHECK_EQ( t, biocore::eligibility_decay_analytic( std::nan( "" ), 1.0, tau ), 0.0 );

        // Non-positive tau: 0
        CHECK_EQ( t, biocore::eligibility_decay_analytic( 0.5, 1.0, 0.0 ), 0.0 );

        // Bit-exact against std::exp(): the implementation does exactly this expression with FP_CONTRACT OFF, so
        // the round-trip is bit identical across A55/A76.
        const double e0 = 0.5;
        const double dt = 25.0;
        const double expected = e0 * std::exp( -dt / tau );
        const double got = biocore::eligibility_decay_analytic( e0, dt, tau );
        CHECK_EQ( t, core::bit_cast<uint64_t>( got ), core::bit_cast<uint64_t>( expected ) );

        // 10 tau decays to roughly e^-10 of the starting value
        double e = 1.0;
        for ( int i = 0; i < 10; ++i )
        {
            e = biocore::eligibility_decay_analytic( e, tau, tau );
        }
        CHECK_NEAR( t, e, std::exp( -10.0 ), 1e-12 );
    }
}  // namespace

void test_da_stdp_math( TestRun& t )
{
    check_eligibility_sign_and_zero( t );
    check_dt_zero_policy( t );
    check_da_apply_saturation( t );
    check_eligibility_decay_convergence( t );
}
