// SPDX-License-Identifier: MIT
// Unit tests for externals/biocore/include/biocore/da_stdp_math.hpp:
// 0-ULP determinism of the closed-form 3-factor DA-STDP primitives, the dt == 0 policy, eligibility decay
// convergence, saturation at w_min / w_max, da_stdp_gate=0 no-plasticity contract, and D1/D2 polarity.

#include <cmath>
#include <cstdint>
#include <limits>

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

        // Clamps at w_max on strong positive DA * e_ij (D1, gate open)
        const double high = biocore::da_apply( 0.95, 0.5, 1.0, 1.0, w_min, w_max, 1u, biocore::SynType::kD1 );
        CHECK_NEAR( t, high, w_max, 1e-15 );

        // Clamps at w_min on strong negative push (D1, gate open)
        const double low = biocore::da_apply( 0.05, 0.5, -1.0, 1.0, w_min, w_max, 1u, biocore::SynType::kD1 );
        CHECK_NEAR( t, low, w_min, 1e-15 );

        // Non-finite inputs collapse to clamped original w (D1, gate open)
        const double bad = biocore::da_apply( 1.5, 0.5, std::nan( "" ), 1.0, w_min, w_max, 1u, biocore::SynType::kD1 );
        CHECK_NEAR( t, bad, w_max, 1e-15 );

        // Invalid bounds (NaN, inf, inverted): w returned unchanged, never fed to std::clamp.
        const double nan = std::nan( "" );
        CHECK_EQ( t, biocore::da_apply( 0.3, 0.5, 1.0, 0.1, nan, w_max, 1u, biocore::SynType::kD1 ), 0.3 );
        CHECK_EQ( t, biocore::da_apply( 0.3, 0.5, 1.0, 0.1, w_min, nan, 1u, biocore::SynType::kD1 ), 0.3 );
        CHECK_EQ( t, biocore::da_apply( 0.3, 0.5, 1.0, 0.1, w_min, std::numeric_limits<double>::infinity(), 1u,
                                        biocore::SynType::kD1 ),
                  0.3 );
        CHECK_EQ( t, biocore::da_apply( 0.3, 0.5, 1.0, 0.1, w_max, w_min, 1u, biocore::SynType::kD1 ), 0.3 );
        CHECK_EQ( t, biocore::da_apply( 0.3, 0.5, 1.0, 0.1, w_max, w_min, 0u, biocore::SynType::kD2 ), 0.3 );
        // Negative learning rate: no update, w kept inside bounds.
        CHECK_EQ( t, biocore::da_apply( 0.3, 0.5, 1.0, -0.1, w_min, w_max, 1u, biocore::SynType::kD1 ), 0.3 );
        // Backend syn_type_ byte mapping.
        CHECK( t, biocore::syn_type_from_byte( 0u ) == biocore::SynType::kD1 );
        CHECK( t, biocore::syn_type_from_byte( 1u ) == biocore::SynType::kD2 );
        CHECK_EQ( t, biocore::syn_type_byte( biocore::SynType::kD2 ), 1u );
    }

    void check_da_apply_gate_and_syntype( TestRun& t )
    {
        const double w_min = 0.0;
        const double w_max = 1.0;

        // gate=0: no plasticity regardless of DA signal -- w returned unchanged (clamped to bounds).
        const double gated = biocore::da_apply( 0.5, 0.9, 1.0, 1.0, w_min, w_max, 0u, biocore::SynType::kD1 );
        CHECK_NEAR( t, gated, 0.5, 1e-15 );
        // gate=0 also with D2 and negative DA: still no change.
        const double gated2 = biocore::da_apply( 0.5, 0.9, -0.8, 0.5, w_min, w_max, 0u, biocore::SynType::kD2 );
        CHECK_NEAR( t, gated2, 0.5, 1e-15 );

        // D1 + positive DA: potentiation (w increases above 0.5).
        const double d1_pot = biocore::da_apply( 0.5, 0.5, 1.0, 0.1, w_min, w_max, 1u, biocore::SynType::kD1 );
        CHECK( t, d1_pot > 0.5 );

        // D2 + positive DA: depression (sign flip on da_delta -> w decreases below 0.5).
        const double d2_dep = biocore::da_apply( 0.5, 0.5, 1.0, 0.1, w_min, w_max, 1u, biocore::SynType::kD2 );
        CHECK( t, d2_dep < 0.5 );

        // D1/D2 polarity is exactly mirrored around 0.5 for identical parameters.
        CHECK_NEAR( t, d1_pot + d2_dep, 1.0, 1e-15 );
    }

    void check_eligibility_decay_convergence( TestRun& t )
    {
        const double tau = 100.0;

        // dt <= 0: pass-through
        CHECK_EQ( t, biocore::eligibility_decay_analytic( 0.5, 0.0, tau ), 0.5 );
        CHECK_EQ( t, biocore::eligibility_decay_analytic( 0.5, -10.0, tau ), 0.5 );

        // Non-finite e: 0
        CHECK_EQ( t, biocore::eligibility_decay_analytic( std::nan( "" ), 1.0, tau ), 0.0 );

        // Non-positive tau or non-finite dt/tau (+Inf/+Inf must not yield NaN): 0
        CHECK_EQ( t, biocore::eligibility_decay_analytic( 0.5, 1.0, 0.0 ), 0.0 );
        const double inf = std::numeric_limits<double>::infinity();
        CHECK_EQ( t, biocore::eligibility_decay_analytic( 1.0, inf, inf ), 0.0 );
        CHECK_EQ( t, biocore::eligibility_decay_analytic( 1.0, 1.0, inf ), 0.0 );
        CHECK_EQ( t, biocore::eligibility_decay_analytic( 1.0, inf, tau ), 0.0 );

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

    void check_da_apply_bit_exact( TestRun& t )
    {
        const double w_min = -1.0;
        const double w_max = 1.0;
        const double nan = std::nan( "" );
        const double inf = std::numeric_limits<double>::infinity();

        // Exact -0.0 sign bit preserved through std::clamp when gate == 0 or inputs non-finite.
        const double neg_zero = -0.0;
        const double got_neg_zero = biocore::da_apply( neg_zero, 0.5, 0.25, 0.1, w_min, w_max, 0u, biocore::SynType::kD1 );
        CHECK_EQ( t, core::bit_cast<uint64_t>( got_neg_zero ), core::bit_cast<uint64_t>( neg_zero ) );

        // Non-finite w collapses bit-exact to w_min; non-finite e_ij / da_delta / lr clamp w bit-exact.
        CHECK_EQ( t, core::bit_cast<uint64_t>( biocore::da_apply( nan, 0.1, 0.2, 0.1, w_min, w_max, 1u, biocore::SynType::kD1 ) ),
                  core::bit_cast<uint64_t>( w_min ) );
        CHECK_EQ( t, core::bit_cast<uint64_t>( biocore::da_apply( inf, 0.1, 0.2, 0.1, w_min, w_max, 1u, biocore::SynType::kD2 ) ),
                  core::bit_cast<uint64_t>( w_min ) );
        CHECK_EQ( t, core::bit_cast<uint64_t>( biocore::da_apply( 0.25, inf, 0.2, 0.1, w_min, w_max, 1u, biocore::SynType::kD1 ) ),
                  core::bit_cast<uint64_t>( 0.25 ) );
        CHECK_EQ( t, core::bit_cast<uint64_t>( biocore::da_apply( 0.25, 0.2, inf, 0.1, w_min, w_max, 1u, biocore::SynType::kD1 ) ),
                  core::bit_cast<uint64_t>( 0.25 ) );
        CHECK_EQ( t, core::bit_cast<uint64_t>( biocore::da_apply( 0.25, 0.2, 0.2, inf, w_min, w_max, 1u, biocore::SynType::kD1 ) ),
                  core::bit_cast<uint64_t>( 0.25 ) );
        CHECK_EQ( t, core::bit_cast<uint64_t>( biocore::da_apply( 0.25, nan, 0.2, 0.1, w_min, w_max, 1u, biocore::SynType::kD1 ) ),
                  core::bit_cast<uint64_t>( 0.25 ) );
        CHECK_EQ( t, core::bit_cast<uint64_t>( biocore::da_apply( 0.25, 0.2, nan, 0.1, w_min, w_max, 1u, biocore::SynType::kD1 ) ),
                  core::bit_cast<uint64_t>( 0.25 ) );
        CHECK_EQ( t, core::bit_cast<uint64_t>( biocore::da_apply( 0.25, 0.2, 0.2, nan, w_min, w_max, 1u, biocore::SynType::kD1 ) ),
                  core::bit_cast<uint64_t>( 0.25 ) );
        CHECK_EQ( t, core::bit_cast<uint64_t>( biocore::da_apply( 0.9, 1.0, 1.0, 1.0, w_min, w_max, 1u, biocore::SynType::kD1 ) ),
                  core::bit_cast<uint64_t>( w_max ) );
        CHECK_EQ( t, core::bit_cast<uint64_t>( biocore::da_apply( -0.9, 1.0, 1.0, 1.0, w_min, w_max, 1u, biocore::SynType::kD2 ) ),
                  core::bit_cast<uint64_t>( w_min ) );

        // 0-ULP bit-exact arithmetic for D1, D2, and all 256 raw syn_type bytes (byte 1 -> kD2, all others -> kD1).
        const double w0 = 0.375;
        const double e0 = 0.625;
        const double da0 = 0.3;
        const double lr0 = 0.05;
        const double exp_d1 = w0 + ( lr0 * da0 * e0 );
        const double exp_d2 = w0 + ( lr0 * ( -da0 ) * e0 );
        size_t byte_mismatches = 0u;
        for ( uint32_t b = 0u; b < 256u; ++b )
        {
            const biocore::SynType st = biocore::syn_type_from_byte( static_cast<uint8_t>( b ) );
            const double got = biocore::da_apply( w0, e0, da0, lr0, w_min, w_max, 1u, st );
            const double expected = ( b == 1u ) ? exp_d2 : exp_d1;
            if ( core::bit_cast<uint64_t>( got ) != core::bit_cast<uint64_t>( expected ) )
            {
                ++byte_mismatches;
            }
        }
        CHECK_EQ( t, byte_mismatches, 0u );
    }
}  // namespace

void test_da_stdp_math( TestRun& t )
{
    check_eligibility_sign_and_zero( t );
    check_dt_zero_policy( t );
    check_da_apply_saturation( t );
    check_da_apply_gate_and_syntype( t );
    check_eligibility_decay_convergence( t );
    check_da_apply_bit_exact( t );
}
