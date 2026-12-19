// SPDX-License-Identifier: MIT
// Discrete Gronwall-Bellman finite-horizon error bound estimator for BioCore ODE trajectories.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

#include "core/bion_format.hpp"
#include "core/status.hpp"

namespace biocore
{
    inline constexpr uint64_t kDefaultMaxGronwallHorizonSteps = 1000000000uLL;
    inline constexpr uint32_t kGronwallOvershootGuardIters = 4u;

    enum class GronwallStatus : uint8_t
    {
        Ok = 0u,
        ContractiveUnbounded = 1u,
        InitialErrorExceedsBudget = 2u,
        InvalidInput = 3u,
    };

    struct GronwallParams
    {
        // Logarithmic norm / contraction rate mu (1/s): < 0 contractive, == 0 neutral, > 0 expansive.
        double mu_per_sec = 0.0;
        // Fixed integration step size dt > 0 (seconds).
        double dt_sec = 0.0;
        // Per-step local truncation + rounding error delta_local > 0 (strictly positive; fail-closed on <= 0).
        double delta_local = 0.0;
        // Initial trajectory error e_0 >= 0 (same unit as eps_max, e.g. mV).
        double initial_error = 0.0;
        // Maximum certified error budget eps_max > 0 (same unit as initial_error, e.g. mV).
        double eps_max = 0.0;
        // Hard upper cap on returned horizon steps (> 0).
        uint64_t max_horizon_steps = kDefaultMaxGronwallHorizonSteps;
    };

    struct GronwallResult
    {
        GronwallStatus status = GronwallStatus::InvalidInput;
        uint64_t certified_steps = 0uLL;
        double bound_at_certified_steps = 0.0;
        // Finite asymptotic equilibrium error delta_local / (1 - exp(mu * dt)) when mu < 0 (0.0 on early exit or mu >= 0).
        double equilibrium_error = 0.0;
    };

    namespace detail
    {
        inline bool gronwall_params_valid( const GronwallParams& p ) noexcept
        {
            const bool all_finite = std::isfinite( p.mu_per_sec ) && std::isfinite( p.dt_sec ) &&
                                    std::isfinite( p.delta_local ) && std::isfinite( p.initial_error ) &&
                                    std::isfinite( p.eps_max );
            if ( !all_finite )
            {
                return false;
            }
            return ( p.dt_sec > 0.0 ) && ( p.delta_local > 0.0 ) && ( p.initial_error >= 0.0 ) && ( p.eps_max > 0.0 ) &&
                   ( p.max_horizon_steps > 0uLL );
        }

        inline uint64_t clamp_floor_steps( const double raw_steps, const uint64_t max_steps ) noexcept
        {
            if ( !std::isfinite( raw_steps ) || ( raw_steps <= 0.0 ) )
            {
                return 0uLL;
            }
            const double cap = static_cast<double>( max_steps );
            if ( raw_steps >= cap )
            {
                return max_steps;
            }
            return static_cast<uint64_t>( std::floor( raw_steps ) );
        }
    }  // namespace detail

    // Evaluates exact discrete Gronwall recurrence e_{n+1} <= exp(mu * dt) * e_n + delta_local at step n.
    // Uses unified expm1 ratio (expm1(n*u) / expm1(u)) for both u < 0 and u > 0 to avoid catastrophic
    // cancellation at small |n*u|. Returns +Inf on overflow or invalid inputs.
    inline double gronwall_eval_error_bound( const GronwallParams& p, const uint64_t steps ) noexcept
    {
        if ( !detail::gronwall_params_valid( p ) )
        {
            return std::numeric_limits<double>::infinity();
        }
        if ( steps == 0uLL )
        {
            return p.initial_error;
        }
        const double n = static_cast<double>( steps );
        const double u = p.mu_per_sec * p.dt_sec;
        if ( !std::isfinite( u ) )
        {
            return std::numeric_limits<double>::infinity();
        }
        const double step_expm1 = std::expm1( u );
        if ( ( u == 0.0 ) || ( step_expm1 == 0.0 ) )
        {
            const double linear = p.initial_error + ( n * p.delta_local );
            return std::isfinite( linear ) ? linear : std::numeric_limits<double>::infinity();
        }
        const double nu = n * u;
        if ( !std::isfinite( nu ) )
        {
            return ( u < 0.0 ) ? ( p.delta_local / ( -step_expm1 ) ) : std::numeric_limits<double>::infinity();
        }
        const double growth_expm1 = std::expm1( nu );
        const double growth = std::exp( nu );
        if ( !std::isfinite( growth_expm1 ) || !std::isfinite( growth ) )
        {
            return ( u < 0.0 ) ? ( p.delta_local / ( -step_expm1 ) ) : std::numeric_limits<double>::infinity();
        }
        const double val = ( growth * p.initial_error ) + ( p.delta_local * ( growth_expm1 / step_expm1 ) );
        return std::isfinite( val ) ? val : std::numeric_limits<double>::infinity();
    }

    namespace detail
    {
        inline GronwallResult finalize_certified_steps( const GronwallParams& p,
                                                        const uint64_t candidate_steps,
                                                        const double eq_err ) noexcept
        {
            uint64_t n_cert = ( candidate_steps > p.max_horizon_steps ) ? p.max_horizon_steps : candidate_steps;
            double bound = gronwall_eval_error_bound( p, n_cert );
            // Guard against +1 ULP floor overshoot where e(n_cert) exceeds eps_max by floating-point rounding.
            for ( uint32_t iter = 0u; iter < kGronwallOvershootGuardIters; ++iter )
            {
                if ( ( n_cert == 0uLL ) || ( std::isfinite( bound ) && ( bound <= p.eps_max ) ) )
                {
                    break;
                }
                --n_cert;
                bound = gronwall_eval_error_bound( p, n_cert );
            }
            if ( !std::isfinite( bound ) || ( bound > p.eps_max ) )
            {
                return { GronwallStatus::InitialErrorExceedsBudget, 0uLL, p.initial_error, eq_err };
            }
            return { GronwallStatus::Ok, n_cert, bound, eq_err };
        }
    }  // namespace detail

    // Computes maximum certified step count n_cert such that gronwall_eval_error_bound(p, n_cert) <= p.eps_max.
    inline GronwallResult estimate_gronwall_horizon( const GronwallParams& p ) noexcept
    {
        if ( !detail::gronwall_params_valid( p ) )
        {
            return {};
        }
        // Pre-division initial-error guard prevents NaN/false-positive horizons when e_0 > eps_max.
        if ( p.initial_error > p.eps_max )
        {
            return { GronwallStatus::InitialErrorExceedsBudget, 0uLL, p.initial_error, 0.0 };
        }
        const double u = p.mu_per_sec * p.dt_sec;
        if ( !std::isfinite( u ) )
        {
            return {};
        }
        const double step_expm1 = std::expm1( u );
        if ( ( u == 0.0 ) || ( step_expm1 == 0.0 ) )
        {
            const double raw = ( p.eps_max - p.initial_error ) / p.delta_local;
            return detail::finalize_certified_steps( p, detail::clamp_floor_steps( raw, p.max_horizon_steps ), 0.0 );
        }
        if ( u < 0.0 )
        {
            const double e_inf = p.delta_local / ( -step_expm1 );
            if ( !std::isfinite( e_inf ) )
            {
                return {};
            }
            if ( p.eps_max >= e_inf )
            {
                const double bound = gronwall_eval_error_bound( p, p.max_horizon_steps );
                return { GronwallStatus::ContractiveUnbounded, p.max_horizon_steps, bound, e_inf };
            }
            const double denom = e_inf - p.initial_error;
            if ( denom <= 0.0 )
            {
                return { GronwallStatus::InitialErrorExceedsBudget, 0uLL, p.initial_error, e_inf };
            }
            const double ratio = ( p.eps_max - p.initial_error ) / denom;
            if ( ratio >= 1.0 )
            {
                return detail::finalize_certified_steps( p, p.max_horizon_steps, e_inf );
            }
            const double raw = std::log1p( -ratio ) / u;
            return detail::finalize_certified_steps( p, detail::clamp_floor_steps( raw, p.max_horizon_steps ), e_inf );
        }
        // Expansive regime (u > 0): e_n = (e_0 + c) * exp(n * u) - c, where c = delta_local / expm1(u).
        if ( !std::isfinite( step_expm1 ) )
        {
            const uint64_t step1 = ( p.initial_error == 0.0 ) && ( p.delta_local <= p.eps_max ) ? 1uLL : 0uLL;
            return detail::finalize_certified_steps( p, step1, 0.0 );
        }
        const double c = p.delta_local / step_expm1;
        const double scale = p.initial_error + c;
        if ( !std::isfinite( c ) || ( scale <= 0.0 ) )
        {
            return {};
        }
        const double ratio = ( p.eps_max - p.initial_error ) / scale;
        const double raw = std::log1p( ratio ) / u;
        return detail::finalize_certified_steps( p, detail::clamp_floor_steps( raw, p.max_horizon_steps ), 0.0 );
    }

    // Convenience Lipschitz wrapper (mu = lipschitz_l >= 0). Fails closed on lipschitz_l < 0 or delta_local <= 0.
    inline GronwallResult estimate_gronwall_horizon_lipschitz(
            const double lipschitz_l,
            const double dt_sec,
            const double delta_local,
            const double initial_error,
            const double eps_max,
            const uint64_t max_horizon_steps = kDefaultMaxGronwallHorizonSteps ) noexcept
    {
        if ( !std::isfinite( lipschitz_l ) || ( lipschitz_l < 0.0 ) )
        {
            return {};
        }
        const GronwallParams params { lipschitz_l, dt_sec, delta_local, initial_error, eps_max, max_horizon_steps };
        return estimate_gronwall_horizon( params );
    }

    // Builds a validated .bion v15 BionHorizonContract from a discrete Gronwall voltage/state horizon.
    // Keeps molar certified_ion_drift in (0, 1e-9] strictly separate from vm_params.eps_max (mV).
    // Never mutates out_contract on error.
    inline Status build_certified_horizon_contract( const GronwallParams& vm_params,
                                                    const double certified_ion_drift,
                                                    const uint64_t certified_step_start,
                                                    const uint64_t current_step_idx,
                                                    const uint32_t backend_pair_mask,
                                                    bion::BionHorizonContract& out_contract ) noexcept
    {
        if ( !std::isfinite( certified_ion_drift ) || ( certified_ion_drift <= 0.0 ) ||
             ( certified_ion_drift > bion::kMaxCertifiedIonDrift ) )
        {
            return make_status( Errc::Invalid, "gronwall: certified_ion_drift out of (0, 1e-9] molar range" );
        }
        const GronwallResult res = estimate_gronwall_horizon( vm_params );
        if ( ( res.status != GronwallStatus::Ok ) && ( res.status != GronwallStatus::ContractiveUnbounded ) )
        {
            return make_status( Errc::Invalid, "gronwall: invalid parameters or initial error exceeds budget" );
        }
        if ( res.certified_steps == 0uLL )
        {
            return make_status( Errc::Invalid, "gronwall: certified horizon is zero steps" );
        }
        bion::BionHorizonContract candidate {};
        candidate.certified_step_start = certified_step_start;
        candidate.valid_horizon_steps = res.certified_steps;
        candidate.current_step_idx = current_step_idx;
        candidate.dt_sec = vm_params.dt_sec;
        candidate.max_ion_drift_certified = certified_ion_drift;
        candidate.snapshot_reason = bion::kSnapshotNormal;
        candidate.backend_pair_mask = backend_pair_mask;
        candidate.reserved_zero = 0uLL;
        const Status st = bion::validate_horizon_contract( candidate );
        if ( !st.ok() )
        {
            return st;
        }
        out_contract = candidate;
        return {};
    }
}  // namespace biocore
