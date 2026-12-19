// SPDX-License-Identifier: MIT
// Unit and deterministic fuzz tests for externals/biocore/include/biocore/gronwall_horizon.hpp.

#include <cmath>
#include <cstdint>
#include <limits>

#include "biocore/gronwall_horizon.hpp"
#include "check.hpp"
#include "core/bion_format.hpp"
#include "suites.hpp"

namespace
{
    uint64_t next_splitmix64( uint64_t& state ) noexcept
    {
        state += 0x9E3779B97F4A7C15uLL;
        uint64_t z = state;
        z = ( z ^ ( z >> 30u ) ) * 0xBF58476D1CE4E5B9uLL;
        z = ( z ^ ( z >> 27u ) ) * 0x94D049BB133111EBuLL;
        return z ^ ( z >> 31u );
    }

    double unit_double( uint64_t& state ) noexcept
    {
        const uint64_t bits = next_splitmix64( state ) >> 11u;
        return static_cast<double>( bits ) * 1.1102230246251565404236316680908e-16;
    }

    void check_invalid_inputs_fail_closed( TestRun& t )
    {
        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        const double inf_v = std::numeric_limits<double>::infinity();
        const biocore::GronwallParams base { 1.0, 5.0e-5, 1.0e-7, 0.0, 1.0e-3, 1000000uLL };

        // delta_local <= 0 must fail closed (Critic 2 blocking invariant).
        biocore::GronwallParams p = base;
        p.delta_local = 0.0;
        CHECK_EQ( t, static_cast<int>( biocore::estimate_gronwall_horizon( p ).status ),
                  static_cast<int>( biocore::GronwallStatus::InvalidInput ) );
        p.delta_local = -1.0e-9;
        CHECK_EQ( t, static_cast<int>( biocore::estimate_gronwall_horizon( p ).status ),
                  static_cast<int>( biocore::GronwallStatus::InvalidInput ) );

        // Lipschitz wrapper must also reject delta_local <= 0 and L < 0.
        CHECK_EQ( t, static_cast<int>( biocore::estimate_gronwall_horizon_lipschitz( 1.0, 1e-4, 0.0, 0.0, 1e-3 ).status ),
                  static_cast<int>( biocore::GronwallStatus::InvalidInput ) );
        CHECK_EQ( t, static_cast<int>( biocore::estimate_gronwall_horizon_lipschitz( -0.1, 1e-4, 1e-7, 0.0, 1e-3 ).status ),
                  static_cast<int>( biocore::GronwallStatus::InvalidInput ) );

        // Non-finite, non-positive dt/eps_max, negative initial_error, zero max_horizon_steps.
        p = base;
        p.mu_per_sec = nan_v;
        CHECK_EQ( t, static_cast<int>( biocore::estimate_gronwall_horizon( p ).status ),
                  static_cast<int>( biocore::GronwallStatus::InvalidInput ) );
        p = base;
        p.dt_sec = 0.0;
        CHECK_EQ( t, static_cast<int>( biocore::estimate_gronwall_horizon( p ).status ),
                  static_cast<int>( biocore::GronwallStatus::InvalidInput ) );
        p = base;
        p.eps_max = inf_v;
        CHECK_EQ( t, static_cast<int>( biocore::estimate_gronwall_horizon( p ).status ),
                  static_cast<int>( biocore::GronwallStatus::InvalidInput ) );
        p = base;
        p.initial_error = -1.0e-12;
        CHECK_EQ( t, static_cast<int>( biocore::estimate_gronwall_horizon( p ).status ),
                  static_cast<int>( biocore::GronwallStatus::InvalidInput ) );
        p = base;
        p.max_horizon_steps = 0uLL;
        CHECK_EQ( t, static_cast<int>( biocore::estimate_gronwall_horizon( p ).status ),
                  static_cast<int>( biocore::GronwallStatus::InvalidInput ) );
    }

    void check_three_regimes_exact( TestRun& t )
    {
        // 1. Neutral regime (mu == 0): exact linear accumulation e_n = e_0 + n * delta.
        const biocore::GronwallParams neutral { 0.0, 5.0e-5, 1.0e-6, 2.0e-6, 1.0e-4, 1000000uLL };
        const biocore::GronwallResult r_neu = biocore::estimate_gronwall_horizon( neutral );
        CHECK_EQ( t, static_cast<int>( r_neu.status ), static_cast<int>( biocore::GronwallStatus::Ok ) );
        CHECK_EQ( t, r_neu.certified_steps, 98uLL );
        CHECK( t, r_neu.bound_at_certified_steps <= neutral.eps_max );
        CHECK( t, biocore::gronwall_eval_error_bound( neutral, r_neu.certified_steps + 1uLL ) > neutral.eps_max );

        // 2. Expansive regime (mu > 0): discrete recurrence bound tight at n_cert vs n_cert + 1.
        const biocore::GronwallParams exp_p { 25.0, 5.0e-5, 1.0e-7, 1.0e-6, 1.0e-3, 1000000uLL };
        const biocore::GronwallResult r_exp = biocore::estimate_gronwall_horizon( exp_p );
        CHECK_EQ( t, static_cast<int>( r_exp.status ), static_cast<int>( biocore::GronwallStatus::Ok ) );
        CHECK( t, r_exp.certified_steps > 0uLL );
        CHECK( t, r_exp.bound_at_certified_steps <= exp_p.eps_max );
        CHECK( t, biocore::gronwall_eval_error_bound( exp_p, r_exp.certified_steps + 1uLL ) > exp_p.eps_max );

        // 3a. Contractive regime (mu < 0) with eps_max >= e_inf -> ContractiveUnbounded capped at max_horizon_steps.
        const biocore::GronwallParams con_unb { -20.0, 5.0e-5, 1.0e-7, 1.0e-6, 1.0e-3, 500000uLL };
        const biocore::GronwallResult r_unb = biocore::estimate_gronwall_horizon( con_unb );
        CHECK_EQ( t, static_cast<int>( r_unb.status ),
                  static_cast<int>( biocore::GronwallStatus::ContractiveUnbounded ) );
        CHECK_EQ( t, r_unb.certified_steps, 500000uLL );
        CHECK( t, r_unb.equilibrium_error > 0.0 );
        CHECK( t, r_unb.equilibrium_error <= con_unb.eps_max );
        CHECK( t, r_unb.bound_at_certified_steps <= con_unb.eps_max );

        // 3b. Contractive regime (mu < 0) with e_0 <= eps_max < e_inf -> finite exact step count.
        const biocore::GronwallParams con_fin { -2.0, 5.0e-5, 1.0e-6, 0.0, 5.0e-4, 500000uLL };
        const biocore::GronwallResult r_fin = biocore::estimate_gronwall_horizon( con_fin );
        CHECK_EQ( t, static_cast<int>( r_fin.status ), static_cast<int>( biocore::GronwallStatus::Ok ) );
        CHECK( t, r_fin.certified_steps > 0uLL );
        CHECK( t, r_fin.bound_at_certified_steps <= con_fin.eps_max );
        CHECK( t, biocore::gronwall_eval_error_bound( con_fin, r_fin.certified_steps + 1uLL ) > con_fin.eps_max );
    }

    void check_mu_neg_initial_error_guards( TestRun& t )
    {
        // Critic 2 Case A: mu < 0 and e_0 > e_inf > eps_max (would produce NaN without pre-division guard).
        const biocore::GronwallParams case_a { -10.0, 5.0e-5, 1.0e-6, 1.0e-2, 5.0e-4, 100000uLL };
        const biocore::GronwallResult ra = biocore::estimate_gronwall_horizon( case_a );
        CHECK_EQ( t, static_cast<int>( ra.status ),
                  static_cast<int>( biocore::GronwallStatus::InitialErrorExceedsBudget ) );
        CHECK_EQ( t, ra.certified_steps, 0uLL );
        CHECK( t, std::isfinite( ra.bound_at_certified_steps ) );

        // Critic 2 Case B: mu < 0 and e_0 > eps_max >= e_inf (must NOT return ContractiveUnbounded).
        const biocore::GronwallParams case_b { -20.0, 5.0e-5, 1.0e-8, 2.0e-3, 1.0e-3, 100000uLL };
        const biocore::GronwallResult rb = biocore::estimate_gronwall_horizon( case_b );
        CHECK_EQ( t, static_cast<int>( rb.status ),
                  static_cast<int>( biocore::GronwallStatus::InitialErrorExceedsBudget ) );
        CHECK_EQ( t, rb.certified_steps, 0uLL );
    }

    bool short_horizon_oracle_overshoots( const biocore::GronwallParams& p, const uint64_t certified_steps ) noexcept
    {
        if ( certified_steps > 2000uLL )
        {
            return false;
        }
        const long double factor =
            std::exp( static_cast<long double>( p.mu_per_sec ) * static_cast<long double>( p.dt_sec ) );
        const long double d_loc = static_cast<long double>( p.delta_local );
        long double e_ref = static_cast<long double>( p.initial_error );
        for ( uint64_t step = 0uLL; step < certified_steps; ++step )
        {
            e_ref = ( factor * e_ref ) + d_loc;
        }
        return static_cast<double>( e_ref ) > ( p.eps_max * ( 1.0 + 1.0e-12 ) );
    }

    void verify_single_fuzz_sample( const biocore::GronwallParams& p,
                                    uint32_t& overshoot_count,
                                    uint32_t& loose_count ) noexcept
    {
        const biocore::GronwallResult r = biocore::estimate_gronwall_horizon( p );
        const bool status_ok = ( r.status == biocore::GronwallStatus::Ok ) ||
                               ( r.status == biocore::GronwallStatus::ContractiveUnbounded );
        if ( !status_ok )
        {
            ++overshoot_count;
            return;
        }
        const double exact_at_cert = biocore::gronwall_eval_error_bound( p, r.certified_steps );
        if ( !std::isfinite( exact_at_cert ) || ( exact_at_cert > p.eps_max ) )
        {
            ++overshoot_count;
        }
        if ( ( r.status == biocore::GronwallStatus::Ok ) && ( r.certified_steps < p.max_horizon_steps ) )
        {
            const double next_b = biocore::gronwall_eval_error_bound( p, r.certified_steps + 1uLL );
            if ( std::isfinite( next_b ) && ( next_b <= ( p.eps_max * ( 1.0 - 1.0e-12 ) ) ) )
            {
                ++loose_count;
            }
        }
        if ( short_horizon_oracle_overshoots( p, r.certified_steps ) )
        {
            ++overshoot_count;
        }
    }

    void check_fuzz_no_ulp_overshoot( TestRun& t )
    {
        uint64_t rng = 0x20261219B10C04E5uLL;
        uint32_t overshoot_count = 0u;
        uint32_t loose_count = 0u;
        for ( uint32_t i = 0u; i < 2000u; ++i )
        {
            const double mu = ( unit_double( rng ) * 120.0 ) - 60.0;
            const double dt = std::pow( 10.0, -6.0 + ( unit_double( rng ) * 3.0 ) );
            const double delta = std::pow( 10.0, -10.0 + ( unit_double( rng ) * 5.0 ) );
            const double eps_max = std::pow( 10.0, -5.0 + ( unit_double( rng ) * 4.0 ) );
            const double e0 = unit_double( rng ) * eps_max * 0.95;
            const biocore::GronwallParams p { mu, dt, delta, e0, eps_max, 10000000uLL };
            verify_single_fuzz_sample( p, overshoot_count, loose_count );
        }
        CHECK_EQ( t, overshoot_count, 0u );
        CHECK_EQ( t, loose_count, 0u );
    }

    void check_tiny_negative_u_cancellation_free( TestRun& t )
    {
        // Regression for Critic B1: tiny negative u = mu * dt must not cancel in contractive eval.
        const biocore::GronwallParams p17 { -1.0e-12, 1.0e-5, 1.0e-7, 0.0, 1.0e-6, 100000uLL };
        const biocore::GronwallResult r17 = biocore::estimate_gronwall_horizon( p17 );
        CHECK_EQ( t, static_cast<int>( r17.status ), static_cast<int>( biocore::GronwallStatus::Ok ) );
        CHECK_EQ( t, r17.certified_steps, 10uLL );
        CHECK_NEAR( t, biocore::gronwall_eval_error_bound( p17, 1uLL ), 1.0e-7, 1.0e-18 );
        CHECK_NEAR( t, biocore::gronwall_eval_error_bound( p17, 10uLL ), 1.0e-6, 1.0e-17 );

        const biocore::GronwallParams p13 { -1.0e-8, 1.0e-5, 1.0e-7, 0.0, 1.0e-6, 100000uLL };
        const biocore::GronwallResult r13 = biocore::estimate_gronwall_horizon( p13 );
        CHECK_EQ( t, static_cast<int>( r13.status ), static_cast<int>( biocore::GronwallStatus::Ok ) );
        CHECK_EQ( t, r13.certified_steps, 10uLL );

        const biocore::GronwallParams p10 { -1.0e-5, 1.0e-5, 1.0e-7, 0.0, 1.0e-6, 100000uLL };
        const biocore::GronwallResult r10 = biocore::estimate_gronwall_horizon( p10 );
        CHECK_EQ( t, static_cast<int>( r10.status ), static_cast<int>( biocore::GronwallStatus::Ok ) );
        CHECK_EQ( t, r10.certified_steps, 10uLL );
    }

    void check_contract_builder_unit_separation( TestRun& t )
    {
        const biocore::GronwallParams vm_params { 10.0, 5.0e-5, 1.0e-7, 0.0, 1.0e-3, 1000000uLL };
        bion::BionHorizonContract sentinel {};
        sentinel.certified_step_start = 42uLL;
        sentinel.valid_horizon_steps = 777uLL;
        sentinel.max_ion_drift_certified = 1.0e-13;

        // Zero or voltage-scale (1e-3) molar ion drift MUST fail closed without mutating out_contract.
        const Status zero_ion = biocore::build_certified_horizon_contract(
                vm_params, 0.0, 0uLL, 0uLL, bion::kBackendPairMaliDdVsCpuFp64, sentinel );
        CHECK( t, !zero_ion.ok() );
        const Status bad_ion = biocore::build_certified_horizon_contract(
                vm_params, 1.0e-3, 0uLL, 0uLL, bion::kBackendPairMaliDdVsCpuFp64, sentinel );
        CHECK( t, !bad_ion.ok() );
        CHECK_EQ( t, sentinel.certified_step_start, 42uLL );
        CHECK_EQ( t, sentinel.valid_horizon_steps, 777uLL );

        // Valid molar drift (2.85e-14) + valid voltage Gronwall horizon builds a valid .bion v15 contract.
        bion::BionHorizonContract built {};
        const Status ok_st = biocore::build_certified_horizon_contract(
                vm_params, 2.85e-14, 100uLL, 150uLL, bion::kBackendPairMaliDdVsCpuFp64, built );
        CHECK( t, ok_st.ok() );
        CHECK( t, bion::validate_horizon_contract( built ).ok() );
        CHECK( t, bion::horizon_contract_within_bounds( built ) );
        CHECK_EQ( t, built.certified_step_start, 100uLL );
        CHECK_EQ( t, built.current_step_idx, 150uLL );
        CHECK_EQ( t, built.max_ion_drift_certified, 2.85e-14 );
        CHECK( t, built.valid_horizon_steps > 100uLL );
    }
}  // namespace

void test_gronwall_horizon( TestRun& t )
{
    check_invalid_inputs_fail_closed( t );
    check_three_regimes_exact( t );
    check_mu_neg_initial_error_guards( t );
    check_fuzz_no_ulp_overshoot( t );
    check_tiny_negative_u_cancellation_free( t );
    check_contract_builder_unit_separation( t );
}
