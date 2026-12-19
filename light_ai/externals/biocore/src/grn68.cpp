// SPDX-License-Identifier: MIT
// externals/biocore/src/grn68.cpp

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "biocore/grn68.hpp"

namespace
{
    // Split point for the two buses: genes [0, kGrnHomeoSplit) drive homeo_scale_bus;
    // genes [kGrnHomeoSplit, kGrnGeneCount) drive plasticity_mult_bus.
    constexpr std::size_t kGrnHomeoSplit = biocore::kGrnGeneCount / 2u;  // 34
    constexpr double kGrnNeutral = 0.5;

    double finite_or( const double v, const double fallback ) noexcept { return std::isfinite( v ) ? v : fallback; }

    double unit_or( const double v, const double fallback ) noexcept
    {
        return std::isfinite( v ) ? std::clamp( v, 0.0, 1.0 ) : fallback;
    }

    // Slow time constant (seconds) derived from neuromodulator state.
    // Baseline 60 s; +DA shortens tau (faster adaptation); +adenosine/+melatonin lengthens it.
    double tau_s_from_mods( const biocore::NeuromodulatorState& mods ) noexcept
    {
        constexpr double k_tau_base_s = 60.0;
        constexpr double k_tau_min_s = 5.0;
        constexpr double k_tau_max_s = 1800.0;
        const double da = unit_or( mods.da, 0.5 );
        const double ade = unit_or( mods.adenosine, 0.0 );
        const double mel = unit_or( mods.melatonin, 0.0 );
        const double scale = 1.0 - ( 0.5 * da ) + ade + mel;
        const double raw = k_tau_base_s * std::max( 0.1, scale );
        return std::clamp( raw, k_tau_min_s, k_tau_max_s );
    }

    // Neuromodulatory drive of gene g relative to the NeuromodulatorState defaults (0 in the neutral state).
    double mod_drive( const std::size_t g, const biocore::NeuromodulatorState& mods ) noexcept
    {
        const biocore::NeuromodulatorState ref {};
        if ( g < kGrnHomeoSplit )
        {
            return ( unit_or( mods.da, ref.da ) - ref.da ) - ( unit_or( mods.adenosine, ref.adenosine ) - ref.adenosine );
        }
        return ( unit_or( mods.ne, ref.ne ) - ref.ne ) + ( unit_or( mods.ach, ref.ach ) - ref.ach ) -
               ( unit_or( mods.melatonin, ref.melatonin ) - ref.melatonin );
    }

    // One exact-exponential regulated step over a row of kGrnGeneCount genes. The regulated targets are computed from
    // the pre-step row (prev) so the update order of the genes does not matter.
    void regulate_row( double* const row, const double* const basal, const double alpha,
                       const biocore::NeuromodulatorState& mods ) noexcept
    {
        constexpr std::size_t n = biocore::kGrnGeneCount;
        std::array<double, biocore::kGrnGeneCount> prev {};
        std::transform( row, row + n, prev.begin(), []( const double x ) noexcept { return unit_or( x, kGrnNeutral ); } );
        for ( std::size_t g = 0u; g < n; ++g )
        {
            const double up = prev[( g + n - 1u ) % n];
            const double down = prev[( g + 1u ) % n];
            const double base = ( basal != nullptr ) ? unit_or( basal[g], kGrnNeutral ) : kGrnNeutral;
            const double x_inf =
                    std::clamp( base + ( biocore::kGrnModGain * mod_drive( g, mods ) ) + ( biocore::kGrnCoupling * ( up - down ) ),
                                0.0, 1.0 );
            row[g] = std::clamp( prev[g] + ( alpha * ( x_inf - prev[g] ) ), 0.0, 1.0 );
        }
    }

    bool valid_tick( const double dt_s ) noexcept { return std::isfinite( dt_s ) && dt_s > 0.0; }
}  // namespace

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        void grn68_init( Grn68ColdState& s ) noexcept
        {
            s.gene_expression.fill( kGrnNeutral );
            s.gene_target.fill( kGrnNeutral );
            s.slow_tick_s = 0.0;
            s.homeo_scale_bus = 1.0;
            s.plasticity_mult_bus = 1.0;
            s.pad.fill( 0u );
        }

        void grn68_slow_tick( Grn68ColdState& s, const double dt_s, const NeuromodulatorState& mods ) noexcept
        {
            if ( !valid_tick( dt_s ) )
            {
                return;
            }
            const double alpha = -std::expm1( -dt_s / tau_s_from_mods( mods ) );
            regulate_row( s.gene_expression.data(), s.gene_target.data(), alpha, mods );
            // Left-to-right sum per half; the former loop only added +0.0 to the other half, so the result is bit-identical.
            const double* const genes = s.gene_expression.data();
            const double* const split = genes + kGrnHomeoSplit;
            const double mean_homeo = std::accumulate( genes, split, 0.0 ) / static_cast<double>( kGrnHomeoSplit );
            const double mean_plast = std::accumulate( split, genes + kGrnGeneCount, 0.0 ) /
                                      static_cast<double>( kGrnGeneCount - kGrnHomeoSplit );
            s.slow_tick_s += dt_s;
            // Map mean expression [0,1] to bus scale [0.5, 1.5]: 1.0 at neutral (mean = 0.5).
            s.homeo_scale_bus = std::clamp( 1.0 + ( mean_homeo - kGrnNeutral ), 0.5, 1.5 );
            s.plasticity_mult_bus = std::clamp( 1.0 + ( mean_plast - 0.5 ), 0.5, 1.5 );
        }

        void grn68_slow_tick_matrix( double* const grn_matrix, const std::size_t n_active, const double dt_s,
                                     const NeuromodulatorState& mods ) noexcept
        {
            if ( grn_matrix == nullptr || !valid_tick( dt_s ) )
            {
                return;
            }
            const double alpha = -std::expm1( -dt_s / tau_s_from_mods( mods ) );
            for ( std::size_t n = 0u; n < n_active; ++n )
            {
                regulate_row( grn_matrix + ( n * kGrnGeneCount ), nullptr, alpha, mods );
            }
        }

        void grn68_compute_homeo_scale_per_neuron( const double* const grn_matrix, const std::size_t n_active,
                                                   double* const homeo_scale_out ) noexcept
        {
            if ( grn_matrix == nullptr || homeo_scale_out == nullptr || n_active == 0u ||
                 n_active > ( std::numeric_limits<std::size_t>::max() / kGrnGeneCount ) )
            {
                return;
            }
            for ( std::size_t n = 0u; n < n_active; ++n )
            {
                const double* const row = grn_matrix + ( n * kGrnGeneCount );
                double sum = 0.0;
                for ( std::size_t g = 0u; g < kGrnHomeoSplit; ++g )
                {
                    sum += unit_or( row[g], kGrnNeutral );
                }
                const double mean_homeo = sum / static_cast<double>( kGrnHomeoSplit );
                homeo_scale_out[n] = std::clamp( 1.0 + ( mean_homeo - kGrnNeutral ), 0.5, 1.5 );
            }
        }

        void grn68_publish_to_hot( const Grn68ColdState& s, std::vector<double>& homeo_scale_hot,
                                   std::vector<double>& plasticity_mult_hot ) noexcept
        {
            const double homeo = finite_or( s.homeo_scale_bus, 1.0 );
            const double plast = finite_or( s.plasticity_mult_bus, 1.0 );
            std::fill( homeo_scale_hot.begin(), homeo_scale_hot.end(), homeo );
            std::fill( plasticity_mult_hot.begin(), plasticity_mult_hot.end(), plast );
        }

        std::size_t grn68_serialize_section4( const double* const grn_matrix, const std::size_t n_active,
                                              uint8_t* const out, const std::size_t out_cap ) noexcept
        {
            constexpr std::size_t k_row_bytes = static_cast<std::size_t>( kGrnGeneCount ) * sizeof( double );
            if ( grn_matrix == nullptr || out == nullptr || n_active == 0u ||
                 n_active > ( std::numeric_limits<std::size_t>::max() / k_row_bytes ) )
            {
                return 0u;
            }
            const std::size_t bytes = grn68_section4_bytes( n_active );
            if ( out_cap < bytes )
            {
                return 0u;
            }
            const std::size_t count = static_cast<std::size_t>( kGrnGeneCount ) * n_active;
            for ( std::size_t i = 0u; i < count; ++i )
            {
                const double v = grn_matrix[i];
                if ( !std::isfinite( v ) || v < 0.0 || v > 1.0 )
                {
                    return 0u;
                }
            }
            std::memcpy( out, grn_matrix, bytes );
            return bytes;
        }

        bool grn68_deserialize_section4( double* const grn_matrix, const std::size_t n_active, const uint8_t* const bytes,
                                         const std::size_t len ) noexcept
        {
            constexpr std::size_t k_row_bytes = static_cast<std::size_t>( kGrnGeneCount ) * sizeof( double );
            if ( grn_matrix == nullptr || bytes == nullptr || n_active == 0u ||
                 n_active > ( std::numeric_limits<std::size_t>::max() / k_row_bytes ) ||
                 len != grn68_section4_bytes( n_active ) )
            {
                return false;
            }
            const std::size_t count = static_cast<std::size_t>( kGrnGeneCount ) * n_active;
            for ( std::size_t i = 0u; i < count; ++i )
            {
                double v = 0.0;
                std::memcpy( &v, bytes + ( i * sizeof( double ) ), sizeof( double ) );
                if ( !std::isfinite( v ) || v < 0.0 || v > 1.0 )
                {
                    return false;
                }
            }
            std::memcpy( grn_matrix, bytes, len );
            return true;
        }
    }  // namespace BIOCORE_FLAVOUR_NS

    void grn68_one_flavour_per_binary() noexcept {}
}  // namespace biocore
