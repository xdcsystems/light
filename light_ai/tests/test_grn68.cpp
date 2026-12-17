// SPDX-License-Identifier: MIT
// Unit tests for externals/biocore/include/biocore/grn68.hpp:
// Slow-tick evolution bounds, publish-to-hot writes only scalar buses, Section 4 round-trip, 64-byte alignment.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "biocore/grn68.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    void check_layout_alignment( TestRun& t )
    {
        CHECK_EQ( t, sizeof( biocore::Grn68ColdState ) % 64u, 0u );
        CHECK_EQ( t, alignof( biocore::Grn68ColdState ), 64u );
    }

    void check_init_defaults( TestRun& t )
    {
        biocore::Grn68ColdState s {};
        biocore::grn68_init( s );
        CHECK_EQ( t, s.slow_tick_s, 0.0 );
        CHECK_EQ( t, s.homeo_scale_bus, 1.0 );
        CHECK_EQ( t, s.plasticity_mult_bus, 1.0 );
        for ( std::size_t i = 0u; i < biocore::kGrnGeneCount; ++i )
        {
            CHECK_NEAR( t, s.gene_expression[i], 0.5f, 1e-7f );
            CHECK_NEAR( t, s.gene_target[i], 0.5f, 1e-7f );
        }
    }

    void check_slow_tick_bounds( TestRun& t )
    {
        biocore::Grn68ColdState s {};
        biocore::grn68_init( s );
        for ( std::size_t i = 0u; i < biocore::kGrnGeneCount; ++i )
        {
            s.gene_target[i] = ( ( i & 1u ) != 0u ) ? 1.0f : 0.0f;
        }
        const biocore::NeuromodulatorState mods {};
        for ( int step = 0; step < 50; ++step )
        {
            biocore::grn68_slow_tick( s, 1.0, mods );
        }
        for ( std::size_t i = 0u; i < biocore::kGrnGeneCount; ++i )
        {
            CHECK( t, s.gene_expression[i] >= 0.0f && s.gene_expression[i] <= 1.0f );
        }
        CHECK( t, s.slow_tick_s > 0.0 );

        // dt_s <= 0 is a no-op
        const double before = s.slow_tick_s;
        biocore::grn68_slow_tick( s, 0.0, mods );
        biocore::grn68_slow_tick( s, -1.0, mods );
        CHECK_EQ( t, s.slow_tick_s, before );
    }

    void check_publish_only_buses( TestRun& t )
    {
        biocore::Grn68ColdState s {};
        biocore::grn68_init( s );
        s.homeo_scale_bus = 1.2;
        s.plasticity_mult_bus = 0.8;
        s.gene_expression[5] = 0.123456f;  // must NOT appear in the hot arrays

        std::vector<double> hot_homeo( 16u, -1.0 );
        std::vector<double> hot_plast( 16u, -1.0 );
        biocore::grn68_publish_to_hot( s, hot_homeo, hot_plast );
        for ( const double v : hot_homeo )
        {
            CHECK_EQ( t, v, 1.2 );
        }
        for ( const double v : hot_plast )
        {
            CHECK_EQ( t, v, 0.8 );
        }
        // Explicit guard: no gene_expression leaks via the published bus value.
        CHECK( t, hot_homeo[0] != static_cast<double>( s.gene_expression[5] ) );
    }

    void check_section4_round_trip( TestRun& t )
    {
        biocore::Grn68ColdState orig {};
        biocore::grn68_init( orig );
        orig.slow_tick_s = 42.5;
        orig.homeo_scale_bus = 1.1;
        orig.plasticity_mult_bus = 0.9;
        for ( std::size_t i = 0u; i < biocore::kGrnGeneCount; ++i )
        {
            orig.gene_expression[i] = 0.25f + ( static_cast<float>( i ) / 1000.0f );
            orig.gene_target[i] = 0.75f - ( static_cast<float>( i ) / 2000.0f );
        }

        uint8_t buffer[1024] = {};
        const std::size_t wrote = biocore::grn68_serialize_section4( orig, buffer, sizeof( buffer ) );
        CHECK( t, wrote > 0u );
        CHECK( t, wrote <= sizeof( buffer ) );

        biocore::Grn68ColdState restored {};
        biocore::grn68_init( restored );
        CHECK( t, biocore::grn68_deserialize_section4( restored, buffer, wrote ) );
        CHECK_EQ( t, restored.slow_tick_s, orig.slow_tick_s );
        CHECK_EQ( t, restored.homeo_scale_bus, orig.homeo_scale_bus );
        CHECK_EQ( t, restored.plasticity_mult_bus, orig.plasticity_mult_bus );
        for ( std::size_t i = 0u; i < biocore::kGrnGeneCount; ++i )
        {
            CHECK_EQ( t, restored.gene_expression[i], orig.gene_expression[i] );
            CHECK_EQ( t, restored.gene_target[i], orig.gene_target[i] );
        }

        // Insufficient capacity returns 0, no partial write
        CHECK_EQ( t, biocore::grn68_serialize_section4( orig, buffer, 10u ), 0u );

        // Short buffer deserialize fails, leaves restored untouched
        biocore::Grn68ColdState copy = restored;
        CHECK( t, !biocore::grn68_deserialize_section4( copy, buffer, 10u ) );
        CHECK_EQ( t, copy.slow_tick_s, restored.slow_tick_s );
    }

    void check_section4_rejects_bad_payload( TestRun& t )
    {
        biocore::Grn68ColdState orig {};
        biocore::grn68_init( orig );
        uint8_t buffer[1024] = {};
        const std::size_t wrote = biocore::grn68_serialize_section4( orig, buffer, sizeof( buffer ) );
        CHECK( t, wrote > 0u );

        // Flip the count field to an invalid value
        uint8_t bad[1024] = {};
        std::memcpy( bad, buffer, wrote );
        bad[0] = 0xff;
        biocore::Grn68ColdState into = orig;
        CHECK( t, !biocore::grn68_deserialize_section4( into, bad, wrote ) );
    }
}  // namespace

void test_grn68( TestRun& t )
{
    check_layout_alignment( t );
    check_init_defaults( t );
    check_slow_tick_bounds( t );
    check_publish_only_buses( t );
    check_section4_round_trip( t );
    check_section4_rejects_bad_payload( t );
}
