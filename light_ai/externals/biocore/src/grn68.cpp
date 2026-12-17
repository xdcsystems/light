// SPDX-License-Identifier: MIT
// externals/biocore/src/grn68.cpp

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "biocore/grn68.hpp"

namespace
{
    // Section 4 wire layout (see grn68.hpp block comment): header + 2*68 float32.
    constexpr std::size_t kSection4HeaderBytes = 32u;
    constexpr std::size_t kSection4PayloadBytes = 2u * biocore::kGrnGeneCount * sizeof( float );
    constexpr std::size_t kSection4TotalBytes = kSection4HeaderBytes + kSection4PayloadBytes;

    // The "slow" time constant driving gene expression toward its target: tau_s_from_mods() maps DA / adenosine /
    // melatonin to a positive FP64 tau in seconds. Monotone, deterministic, noexcept. Baseline ~ 60 s; higher DA
    // shortens tau (faster relaxation), higher adenosine / melatonin lengthens it (more inertia).
    double tau_s_from_mods( const biocore::NeuromodulatorState& mods ) noexcept
    {
        constexpr double k_tau_base_s = 60.0;
        constexpr double k_tau_min_s = 5.0;
        constexpr double k_tau_max_s = 1800.0;
        const double da = std::isfinite( mods.da ) ? std::clamp( mods.da, 0.0, 1.0 ) : 0.5;
        const double ade = std::isfinite( mods.adenosine ) ? std::clamp( mods.adenosine, 0.0, 1.0 ) : 0.0;
        const double mel = std::isfinite( mods.melatonin ) ? std::clamp( mods.melatonin, 0.0, 1.0 ) : 0.0;
        const double scale = 1.0 - ( 0.5 * da ) + ade + mel;
        const double raw = k_tau_base_s * std::max( 0.1, scale );
        return std::clamp( raw, k_tau_min_s, k_tau_max_s );
    }

    // Writes a double into the little-endian wire buffer. The host build is little-endian AArch64; a non-LE host is
    // out of scope (the project is RK3588-only).
    void put_f64_le( uint8_t* const dst, const double v ) noexcept { std::memcpy( dst, &v, sizeof( double ) ); }

    double get_f64_le( const uint8_t* const src ) noexcept
    {
        double v = 0.0;
        std::memcpy( &v, src, sizeof( double ) );
        return v;
    }

    void put_f32_le( uint8_t* const dst, const float v ) noexcept { std::memcpy( dst, &v, sizeof( float ) ); }

    float get_f32_le( const uint8_t* const src ) noexcept
    {
        float v = 0.0f;
        std::memcpy( &v, src, sizeof( float ) );
        return v;
    }

    void put_u32_le( uint8_t* const dst, const uint32_t v ) noexcept { std::memcpy( dst, &v, sizeof( uint32_t ) ); }

    uint32_t get_u32_le( const uint8_t* const src ) noexcept
    {
        uint32_t v = 0u;
        std::memcpy( &v, src, sizeof( uint32_t ) );
        return v;
    }
}  // namespace

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        void grn68_init( Grn68ColdState& s ) noexcept
        {
            for ( std::size_t i = 0u; i < kGrnGeneCount; ++i )
            {
                s.gene_expression[i] = 0.5f;
                s.gene_target[i] = 0.5f;
            }
            s.slow_tick_s = 0.0;
            s.homeo_scale_bus = 1.0;
            s.plasticity_mult_bus = 1.0;
            for ( unsigned char& byte : s.pad )
            {
                byte = 0u;
            }
        }

        void grn68_slow_tick( Grn68ColdState& s, const double dt_s, const NeuromodulatorState& mods ) noexcept
        {
            if ( !std::isfinite( dt_s ) || dt_s <= 0.0 )
            {
                return;
            }
            const double tau_s = tau_s_from_mods( mods );
            const double alpha = std::clamp( dt_s / tau_s, 0.0, 1.0 );
            double mean_exp = 0.0;
            for ( std::size_t i = 0u; i < kGrnGeneCount; ++i )
            {
                const double cur = static_cast<double>( s.gene_expression[i] );
                const double tgt = static_cast<double>( s.gene_target[i] );
                const double next = std::clamp( cur + ( alpha * ( tgt - cur ) ), 0.0, 1.0 );
                s.gene_expression[i] = static_cast<float>( next );
                mean_exp += next;
            }
            mean_exp /= static_cast<double>( kGrnGeneCount );
            s.slow_tick_s += dt_s;
            // Slow outputs track mean gene expression around the neutral baseline 0.5. Both buses are clamped to
            // the safe band [0.5, 1.5]: the hot loop can rely on them without re-sanitizing.
            const double drive = std::clamp( 1.0 + ( mean_exp - 0.5 ), 0.5, 1.5 );
            s.homeo_scale_bus = drive;
            s.plasticity_mult_bus = drive;
        }

        void grn68_publish_to_hot(
                const Grn68ColdState& s, std::vector<double>& homeo_scale_hot, std::vector<double>& plasticity_mult_hot ) noexcept
        {
            for ( double& v : homeo_scale_hot )
            {
                v = s.homeo_scale_bus;
            }
            for ( double& v : plasticity_mult_hot )
            {
                v = s.plasticity_mult_bus;
            }
        }

        std::size_t grn68_serialize_section4( const Grn68ColdState& s, uint8_t* const out, const std::size_t out_cap ) noexcept
        {
            if ( out == nullptr || out_cap < kSection4TotalBytes )
            {
                return 0u;
            }
            put_u32_le( out + 0u, static_cast<uint32_t>( kGrnGeneCount ) );
            put_u32_le( out + 4u, 0u );
            put_f64_le( out + 8u, s.slow_tick_s );
            put_f64_le( out + 16u, s.homeo_scale_bus );
            put_f64_le( out + 24u, s.plasticity_mult_bus );
            uint8_t* cursor = out + kSection4HeaderBytes;
            for ( std::size_t i = 0u; i < kGrnGeneCount; ++i )
            {
                put_f32_le( cursor, s.gene_expression[i] );
                cursor += sizeof( float );
            }
            for ( std::size_t i = 0u; i < kGrnGeneCount; ++i )
            {
                put_f32_le( cursor, s.gene_target[i] );
                cursor += sizeof( float );
            }
            return kSection4TotalBytes;
        }

        bool grn68_deserialize_section4( Grn68ColdState& s, const uint8_t* const bytes, const std::size_t len ) noexcept
        {
            if ( bytes == nullptr || len < kSection4TotalBytes )
            {
                return false;
            }
            const uint32_t count = get_u32_le( bytes + 0u );
            if ( count != kGrnGeneCount )
            {
                return false;
            }
            const double slow_tick_s = get_f64_le( bytes + 8u );
            const double homeo = get_f64_le( bytes + 16u );
            const double plast = get_f64_le( bytes + 24u );
            if ( !std::isfinite( slow_tick_s ) || slow_tick_s < 0.0 )
            {
                return false;
            }
            if ( !std::isfinite( homeo ) || !std::isfinite( plast ) )
            {
                return false;
            }
            Grn68ColdState staged {};
            grn68_init( staged );
            staged.slow_tick_s = slow_tick_s;
            staged.homeo_scale_bus = std::clamp( homeo, 0.5, 1.5 );
            staged.plasticity_mult_bus = std::clamp( plast, 0.5, 1.5 );
            const uint8_t* cursor = bytes + kSection4HeaderBytes;
            for ( std::size_t i = 0u; i < kGrnGeneCount; ++i )
            {
                const float v = get_f32_le( cursor );
                if ( !std::isfinite( v ) )
                {
                    return false;
                }
                staged.gene_expression[i] = std::clamp( v, 0.0f, 1.0f );
                cursor += sizeof( float );
            }
            for ( std::size_t i = 0u; i < kGrnGeneCount; ++i )
            {
                const float v = get_f32_le( cursor );
                if ( !std::isfinite( v ) )
                {
                    return false;
                }
                staged.gene_target[i] = std::clamp( v, 0.0f, 1.0f );
                cursor += sizeof( float );
            }
            s = staged;
            return true;
        }

        void grn68_one_flavour_per_binary() noexcept {}
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
