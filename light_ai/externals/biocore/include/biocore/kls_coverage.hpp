// SPDX-License-Identifier: MIT
// KLS-certified deterministic Hit-and-Run convex polytope coverage sampler.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace biocore
{
    inline constexpr uint32_t kMaxKlsDim = 16u;
    inline constexpr double kKlsMixingConst = 4.0;
    inline constexpr uint64_t kKlsMinPostBurnInSamples = 16uLL;
    inline constexpr uint32_t kKlsMaxDirRetries = 16u;
    inline constexpr double kKlsDirAxisEps = 1.0e-15;
    inline constexpr double kKlsNormSqMin = 1.0e-30;
    inline constexpr double kKlsTwoPi = 6.283185307179586476925286766559;
    inline constexpr double kKlsInvTwoPow53 = 1.1102230246251565404236316680908e-16;

    struct KlsAxisBound
    {
        double low = 0.0;
        double high = 0.0;
    };

    struct KlsBudgetContract
    {
        uint32_t dim = 0u;
        double target_eps = 0.0;
        double min_box_width = 0.0;
        uint64_t certified_steps = 0uLL;
        uint64_t prng_seed = 0uLL;
    };

    inline uint64_t kls_required_mixing_steps( const uint32_t dim, const double target_eps ) noexcept
    {
        if ( ( dim == 0u ) || ( dim > kMaxKlsDim ) || !std::isfinite( target_eps ) || ( target_eps <= 0.0 ) ||
             ( target_eps >= 1.0 ) )
        {
            return 0uLL;
        }
        const double d = static_cast<double>( dim );
        const double raw = std::ceil( kKlsMixingConst * d * d * std::log( 1.0 / target_eps ) );
        if ( !std::isfinite( raw ) || ( raw < 1.0 ) || ( raw > 1.0e15 ) )
        {
            return 0uLL;
        }
        return static_cast<uint64_t>( raw );
    }

    inline uint64_t kls_burn_in_steps( const uint64_t certified_steps ) noexcept
    {
        return certified_steps / 5uLL;
    }

    inline bool validate_kls_contract( const KlsBudgetContract& contract, const KlsAxisBound* const bounds ) noexcept
    {
        if ( ( bounds == nullptr ) || ( contract.dim == 0u ) || ( contract.dim > kMaxKlsDim ) )
        {
            return false;
        }
        if ( !std::isfinite( contract.target_eps ) || ( contract.target_eps <= 0.0 ) || ( contract.target_eps >= 1.0 ) )
        {
            return false;
        }
        if ( !std::isfinite( contract.min_box_width ) || ( contract.min_box_width <= 0.0 ) )
        {
            return false;
        }
        for ( uint32_t i = 0u; i < contract.dim; ++i )
        {
            const double lo = bounds[i].low;
            const double hi = bounds[i].high;
            const double width = hi - lo;
            if ( !std::isfinite( lo ) || !std::isfinite( hi ) || !std::isfinite( width ) || ( width < contract.min_box_width ) )
            {
                return false;
            }
        }
        const uint64_t min_kls = kls_required_mixing_steps( contract.dim, contract.target_eps );
        const uint64_t burn_in = kls_burn_in_steps( contract.certified_steps );
        return ( min_kls > 0uLL ) && ( contract.certified_steps >= min_kls ) &&
               ( contract.certified_steps >= ( burn_in + kKlsMinPostBurnInSamples ) );
    }

    struct KlsSplitMix64
    {
        uint64_t state = 0uLL;

        uint64_t next_u64() noexcept
        {
            state += 0x9E3779B97F4A7C15uLL;
            uint64_t z = state;
            z = ( z ^ ( z >> 30u ) ) * 0xBF58476D1CE4E5B9uLL;
            z = ( z ^ ( z >> 27u ) ) * 0x94D049BB133111EBuLL;
            return z ^ ( z >> 31u );
        }

        // Strictly in (0.0, 1.0] so std::log(u1) never sees 0.0.
        double next_unit_open_closed() noexcept
        {
            const uint64_t top53 = ( next_u64() >> 11u ) + 1uLL;
            return static_cast<double>( top53 ) * kKlsInvTwoPow53;
        }

        // Uniform in [0.0, 1.0).
        double next_unit_closed_open() noexcept
        {
            const uint64_t top53 = next_u64() >> 11u;
            return static_cast<double>( top53 ) * kKlsInvTwoPow53;
        }
    };

    class KlsHitAndRunSampler
    {
    public:
        bool init( const KlsBudgetContract& contract, const KlsAxisBound* const bounds ) noexcept
        {
            initialized_ = false;
            if ( !validate_kls_contract( contract, bounds ) )
            {
                return false;
            }
            contract_ = contract;
            bounds_.fill( KlsAxisBound {} );
            mid_.fill( 0.0 );
            half_.fill( 0.0 );
            z_.fill( 0.0 );
            for ( uint32_t i = 0u; i < contract.dim; ++i )
            {
                bounds_[i] = bounds[i];
                half_[i] = 0.5 * ( bounds[i].high - bounds[i].low );
                mid_[i] = bounds[i].low + half_[i];
            }
            rng_.state = contract.prng_seed;
            initialized_ = true;
            return true;
        }

        bool initialized() const noexcept
        {
            return initialized_;
        }

        const KlsBudgetContract& contract() const noexcept
        {
            return contract_;
        }

        bool step() noexcept
        {
            if ( !initialized_ )
            {
                return false;
            }
            std::array<double, kMaxKlsDim> dir {};
            sample_unit_direction( dir );
            double t_min = -std::numeric_limits<double>::infinity();
            double t_max = std::numeric_limits<double>::infinity();
            for ( uint32_t i = 0u; i < contract_.dim; ++i )
            {
                const double di = dir[i];
                if ( std::abs( di ) <= kKlsDirAxisEps )
                {
                    continue;
                }
                const double t0 = ( -1.0 - z_[i] ) / di;
                const double t1 = ( 1.0 - z_[i] ) / di;
                const double lo = ( t0 < t1 ) ? t0 : t1;
                const double hi = ( t0 < t1 ) ? t1 : t0;
                t_min = ( lo > t_min ) ? lo : t_min;
                t_max = ( hi < t_max ) ? hi : t_max;
            }
            if ( !std::isfinite( t_min ) || !std::isfinite( t_max ) || ( t_min > t_max ) )
            {
                return false;
            }
            const double xi = rng_.next_unit_closed_open();
            const double t = t_min + ( xi * ( t_max - t_min ) );
            if ( !std::isfinite( t ) )
            {
                return false;
            }
            for ( uint32_t i = 0u; i < contract_.dim; ++i )
            {
                z_[i] = std::clamp( z_[i] + ( t * dir[i] ), -1.0, 1.0 );
            }
            return true;
        }

        void current_whitened( double* const out_z ) const noexcept
        {
            if ( !initialized_ || ( out_z == nullptr ) )
            {
                return;
            }
            for ( uint32_t i = 0u; i < contract_.dim; ++i )
            {
                out_z[i] = z_[i];
            }
        }

        void current_physical( double* const out_x ) const noexcept
        {
            if ( !initialized_ || ( out_x == nullptr ) )
            {
                return;
            }
            for ( uint32_t i = 0u; i < contract_.dim; ++i )
            {
                out_x[i] = std::clamp( mid_[i] + ( half_[i] * z_[i] ), bounds_[i].low, bounds_[i].high );
            }
        }

    private:
        void sample_unit_direction( std::array<double, kMaxKlsDim>& dir ) noexcept
        {
            for ( uint32_t attempt = 0u; attempt < kKlsMaxDirRetries; ++attempt )
            {
                double norm_sq = 0.0;
                uint32_t i = 0u;
                while ( i < contract_.dim )
                {
                    const double u1 = rng_.next_unit_open_closed();
                    const double u2 = rng_.next_unit_closed_open();
                    const double r = std::sqrt( -2.0 * std::log( u1 ) );
                    const double theta = kKlsTwoPi * u2;
                    const double g0 = r * std::cos( theta );
                    dir[i] = g0;
                    norm_sq += g0 * g0;
                    ++i;
                    if ( i < contract_.dim )
                    {
                        const double g1 = r * std::sin( theta );
                        dir[i] = g1;
                        norm_sq += g1 * g1;
                        ++i;
                    }
                }
                if ( std::isfinite( norm_sq ) && ( norm_sq >= kKlsNormSqMin ) )
                {
                    const double inv_norm = 1.0 / std::sqrt( norm_sq );
                    for ( uint32_t j = 0u; j < contract_.dim; ++j )
                    {
                        dir[j] *= inv_norm;
                    }
                    return;
                }
            }
            dir.fill( 0.0 );
            dir[0] = 1.0;
        }

        KlsBudgetContract contract_ {};
        std::array<KlsAxisBound, kMaxKlsDim> bounds_ {};
        std::array<double, kMaxKlsDim> mid_ {};
        std::array<double, kMaxKlsDim> half_ {};
        std::array<double, kMaxKlsDim> z_ {};
        KlsSplitMix64 rng_ {};
        bool initialized_ = false;
    };
}  // namespace biocore
