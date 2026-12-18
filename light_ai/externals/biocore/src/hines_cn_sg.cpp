// SPDX-License-Identifier: MIT
// externals/biocore/src/hines_cn_sg.cpp
// Deterministic IEEE-754 FP64 Hines Crank-Nicolson solver, Scharfetter-Gummel Bernoulli flux,
// Rush-Larsen gating, and conservative molar ion pools.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>

#include "biocore/hines_cn_sg.hpp"

namespace
{
    constexpr double kGNaMax = 120.0;
    constexpr double kGKMax = 36.0;
    constexpr double kGLeak = 0.3;
    constexpr double kGCaLow = 0.05;
    constexpr double kENaMv = 50.0;
    constexpr double kEKMv = -77.0;
    constexpr double kELeakMv = -54.387;
    constexpr double kECaMv = 120.0;
    constexpr double kMinPoolKeepFactor = 0.999999;

    double vtrap_fp64( const double x, const double y ) noexcept
    {
        return y * biocore::bernoulli_fp64( x / y );
    }

    bool is_valid_pivot( const double d ) noexcept
    {
        return std::isfinite( d ) && std::fabs( d ) > 0.0;
    }

    bool has_null_hines_arg( const int32_t* const parent,
                             const double* const cm,
                             const double* const g_axial,
                             const double* const g_total,
                             const double* const i_drive,
                             const double* const v_m,
                             const double* const scratch_diag,
                             const double* const scratch_rhs,
                             const double* const scratch_upper ) noexcept
    {
        return parent == nullptr || cm == nullptr || g_axial == nullptr || g_total == nullptr || i_drive == nullptr ||
               v_m == nullptr || scratch_diag == nullptr || scratch_rhs == nullptr || scratch_upper == nullptr;
    }

    void hines_assemble_tree( const size_t comp_count,
                              const int32_t* const parent,
                              const double* const cm,
                              const double* const g_axial,
                              const double* const g_total,
                              const double* const i_drive,
                              const double dt_ms,
                              const double* const v_m,
                              double* const scratch_diag,
                              double* const scratch_rhs,
                              double* const scratch_upper ) noexcept
    {
        const double inv_dt = 1.0 / dt_ms;
        for ( size_t i = 0u; i < comp_count; ++i )
        {
            const double c_over_dt = cm[i] * inv_dt;
            const double half_g = 0.5 * g_total[i];
            scratch_diag[i] = c_over_dt + half_g;
            scratch_rhs[i] = ( ( c_over_dt - half_g ) * v_m[i] ) + i_drive[i];
            scratch_upper[i] = 0.0;
        }

        // Assemble Crank-Nicolson symmetric axial coupling into diagonal & RHS (zero fill-in on trees).
        for ( size_t i = 1u; i < comp_count; ++i )
        {
            const int32_t p_idx = parent[i];
            if ( p_idx < 0 || static_cast<size_t>( p_idx ) >= i )
            {
                continue;
            }
            const auto p = static_cast<size_t>( p_idx );
            const double half_ga = 0.5 * g_axial[i];
            const double dv = v_m[p] - v_m[i];
            scratch_diag[i] += half_ga;
            scratch_diag[p] += half_ga;
            scratch_upper[i] = -half_ga;
            scratch_rhs[i] += half_ga * dv;
            scratch_rhs[p] -= half_ga * dv;
        }
    }
}  // namespace

namespace biocore
{
    double bernoulli_fp64( const double x ) noexcept
    {
        if ( !std::isfinite( x ) )
        {
            return 0.0;
        }
        if ( std::fabs( x ) < 1.0e-4 )
        {
            const double x2 = x * x;
            const double poly = 1.0 - ( 0.5 * x ) + ( x2 * ( ( 1.0 / 12.0 ) + ( x2 * ( ( -1.0 / 720.0 ) + ( x2 / 30240.0 ) ) ) ) );
            return poly;
        }
        if ( x > 700.0 )
        {
            return 0.0;
        }
        if ( x < -40.0 )
        {
            return -x;
        }
        return x / std::expm1( x );
    }

    double sg_flux_fp64( const double v_dimless,
                         const double c_intra,
                         const double c_extra,
                         const double permeability ) noexcept
    {
        const double b_pos = bernoulli_fp64( v_dimless );
        const double b_neg = bernoulli_fp64( -v_dimless );
        return permeability * ( ( c_extra * b_pos ) - ( c_intra * b_neg ) );
    }

    double rush_larsen_step( const double gate, const double alpha, const double beta, const double dt_ms ) noexcept
    {
        const double safe_gate = std::isfinite( gate ) ? std::clamp( gate, 0.0, 1.0 ) : 0.0;
        if ( !std::isfinite( gate ) || !std::isfinite( alpha ) || !std::isfinite( beta ) || !std::isfinite( dt_ms ) )
        {
            return safe_gate;
        }
        const double a = std::max( alpha, 0.0 );
        const double b = std::max( beta, 0.0 );
        const double rate = a + b;
        if ( !std::isfinite( rate ) || !( rate > 1.0e-15 ) || !( dt_ms > 0.0 ) )
        {
            return safe_gate;
        }
        const double g_inf = a / rate;
        const double decay = std::exp( -( dt_ms * rate ) );
        const double next = g_inf + ( ( safe_gate - g_inf ) * decay );
        return std::isfinite( next ) ? std::clamp( next, 0.0, 1.0 ) : safe_gate;
    }

    HhCurrentResult step_hh_gates_and_currents( HhGates& gates,
                                                const double v_mv,
                                                const double dt_ms,
                                                const double i_ext_ua_cm2 ) noexcept
    {
        const double v = std::clamp( v_mv, -150.0, 150.0 );

        const double alpha_m = 0.1 * vtrap_fp64( -( v + 40.0 ), 10.0 );
        const double beta_m = 4.0 * std::exp( -( v + 65.0 ) / 18.0 );
        const double alpha_h = 0.07 * std::exp( -( v + 65.0 ) / 20.0 );
        const double beta_h = 1.0 / ( std::exp( -( v + 35.0 ) / 10.0 ) + 1.0 );
        const double alpha_n = 0.01 * vtrap_fp64( -( v + 55.0 ), 10.0 );
        const double beta_n = 0.125 * std::exp( -( v + 65.0 ) / 80.0 );

        gates.m = rush_larsen_step( gates.m, alpha_m, beta_m, dt_ms );
        gates.h = rush_larsen_step( gates.h, alpha_h, beta_h, dt_ms );
        gates.n = rush_larsen_step( gates.n, alpha_n, beta_n, dt_ms );

        const double m3 = gates.m * gates.m * gates.m;
        const double n2 = gates.n * gates.n;
        const double n4 = n2 * n2;

        const double g_na = kGNaMax * m3 * gates.h;
        const double g_k = kGKMax * n4;
        const double g_ca = kGCaLow * m3;

        HhCurrentResult out{};
        out.g_total_ms_cm2 = g_na + g_k + g_ca + kGLeak;
        out.i_drive_ua_cm2 =
            ( g_na * kENaMv ) + ( g_k * kEKMv ) + ( g_ca * kECaMv ) + ( kGLeak * kELeakMv ) + i_ext_ua_cm2;
        out.i_na_ua_cm2 = g_na * ( v - kENaMv );
        out.i_k_ua_cm2 = g_k * ( v - kEKMv );
        out.i_ca_ua_cm2 = g_ca * ( v - kECaMv );
        out.i_cl_ua_cm2 = kGLeak * ( v - kELeakMv );
        return out;
    }

    bool solve_hines_cn_tree( const size_t comp_count,
                              const int32_t* const parent,
                              const double* const cm,
                              const double* const g_axial,
                              const double* const g_total,
                              const double* const i_drive,
                              const double dt_ms,
                              double* const v_m,
                              double* const scratch_diag,
                              double* const scratch_rhs,
                              double* const scratch_upper ) noexcept
    {
        if ( comp_count == 0u || !std::isfinite( dt_ms ) || !( dt_ms > 0.0 ) ||
             has_null_hines_arg( parent, cm, g_axial, g_total, i_drive, v_m, scratch_diag, scratch_rhs, scratch_upper ) )
        {
            return false;
        }

        hines_assemble_tree( comp_count, parent, cm, g_axial, g_total, i_drive, dt_ms, v_m, scratch_diag, scratch_rhs,
                             scratch_upper );

        // Backward Gaussian elimination from leaves to root (Hines 1984).
        for ( size_t rev = comp_count; rev > 1u; --rev )
        {
            const size_t i = rev - 1u;
            const int32_t p_idx = parent[i];
            if ( p_idx < 0 || static_cast<size_t>( p_idx ) >= i )
            {
                continue;
            }
            if ( !is_valid_pivot( scratch_diag[i] ) )
            {
                return false;
            }
            const auto p = static_cast<size_t>( p_idx );
            const double factor = scratch_upper[i] / scratch_diag[i];
            scratch_diag[p] -= factor * scratch_upper[i];
            scratch_rhs[p] -= factor * scratch_rhs[i];
        }

        // Forward substitution from root to leaves.
        if ( !is_valid_pivot( scratch_diag[0] ) )
        {
            return false;
        }
        v_m[0] = scratch_rhs[0] / scratch_diag[0];
        for ( size_t i = 1u; i < comp_count; ++i )
        {
            if ( !is_valid_pivot( scratch_diag[i] ) )
            {
                return false;
            }
            const int32_t p_idx = parent[i];
            if ( p_idx >= 0 && static_cast<size_t>( p_idx ) < i )
            {
                const auto p = static_cast<size_t>( p_idx );
                v_m[i] = ( scratch_rhs[i] - ( scratch_upper[i] * v_m[p] ) ) / scratch_diag[i];
                continue;
            }
            v_m[i] = scratch_rhs[i] / scratch_diag[i];
        }
        return true;
    }

    double apply_conservative_ion_flux( IonMolarPool& pool, const uint32_t ion_idx, const double delta_intra_mol ) noexcept
    {
        if ( ion_idx >= kIonCount || !std::isfinite( delta_intra_mol ) )
        {
            return 0.0;
        }
        const double intra = pool.intra_mol[ion_idx];
        const double extra = pool.extra_mol[ion_idx];
        if ( !std::isfinite( intra ) || !std::isfinite( extra ) || intra < 0.0 || extra < 0.0 )
        {
            return 0.0;
        }
        const double max_out = -( intra * kMinPoolKeepFactor );
        const double max_in = extra * kMinPoolKeepFactor;
        // Truncation (never rounding up) keeps the clamp above, so a pool stays positive.
        const double clamped = std::clamp( delta_intra_mol, max_out, max_in );
        const double applied = std::trunc( clamped / kIonMolQuantum ) * kIonMolQuantum;
        pool.intra_mol[ion_idx] += applied;
        pool.extra_mol[ion_idx] -= applied;
        return applied;
    }

    double compute_ion_drift_max( const IonMolarPool* const pools,
                                  const size_t comp_count,
                                  const double m_total_ref[kIonCount] ) noexcept
    {
        if ( pools == nullptr || comp_count == 0u || m_total_ref == nullptr )
        {
            return std::numeric_limits<double>::infinity();
        }

        double max_rel_err = 0.0;
        for ( uint32_t ion = 0u; ion < kIonCount; ++ion )
        {
            // Strict left-to-right FP64 order, compartment by compartment: acc + (intra + extra).
            const double total_mol = std::accumulate( pools,
                                                      pools + comp_count,
                                                      0.0,
                                                      [ion]( const double acc, const IonMolarPool& p ) noexcept
                                                      { return acc + ( p.intra_mol[ion] + p.extra_mol[ion] ); } );
            const double ref = m_total_ref[ion];
            // Fail closed: a non-finite or non-positive reference / total is +Inf drift, never 0 (NaN compares false).
            if ( !std::isfinite( ref ) || !( ref > 0.0 ) || !std::isfinite( total_mol ) )
            {
                return std::numeric_limits<double>::infinity();
            }
            const double rel_err = std::fabs( total_mol - ref ) / ref;
            max_rel_err = std::max( max_rel_err, rel_err );
        }
        return max_rel_err;
    }

    void renormalize_ion_pools_fp64( IonMolarPool* const pools,
                                     const size_t comp_count,
                                     const double m_total_ref[kIonCount],
                                     double out_delta_mol[kIonCount] ) noexcept
    {
        if ( out_delta_mol != nullptr )
        {
            std::fill_n( out_delta_mol, kIonCount, 0.0 );
        }
        if ( pools == nullptr || comp_count == 0u || m_total_ref == nullptr || out_delta_mol == nullptr )
        {
            return;
        }

        for ( uint32_t ion = 0u; ion < kIonCount; ++ion )
        {
            // Strict left-to-right FP64 order, compartment by compartment: acc + (intra + extra).
            const double total_mol = std::accumulate( pools,
                                                      pools + comp_count,
                                                      0.0,
                                                      [ion]( const double acc, const IonMolarPool& p ) noexcept
                                                      { return acc + ( p.intra_mol[ion] + p.extra_mol[ion] ); } );
            const double ref = m_total_ref[ion];
            if ( !std::isfinite( total_mol ) || !( total_mol > 0.0 ) || !std::isfinite( ref ) || !( ref > 0.0 ) )
            {
                continue;
            }
            out_delta_mol[ion] = ref - total_mol;
            const double scale = ref / total_mol;
            for ( size_t c = 0u; c < comp_count; ++c )
            {
                pools[c].intra_mol[ion] *= scale;
                pools[c].extra_mol[ion] *= scale;
            }
        }
    }
}  // namespace biocore
