// SPDX-License-Identifier: MIT
// Unit tests for externals/biocore/include/biocore/grn68.hpp:
// Slow-tick bounds, neutral fixed point, dynamic regulation under non-zero neuromodulatory input, publish-to-hot
// writes only scalar buses, Section 4 FP64 round trip against a real .bion v15 export, backend low-frequency wiring.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/grn68.hpp"
#include "check.hpp"
#include "core/bion_format.hpp"
#include "suites.hpp"

namespace
{
    void check_layout_and_init( TestRun& t )
    {
        CHECK_EQ( t, sizeof( biocore::Grn68ColdState ) % 64u, 0u );
        CHECK_EQ( t, alignof( biocore::Grn68ColdState ), 64u );
        biocore::Grn68ColdState s {};
        biocore::grn68_init( s );
        CHECK_EQ( t, s.slow_tick_s, 0.0 );
        CHECK_EQ( t, s.homeo_scale_bus, 1.0 );
        CHECK_EQ( t, s.plasticity_mult_bus, 1.0 );
        for ( std::size_t i = 0u; i < biocore::kGrnGeneCount; ++i )
        {
            CHECK_EQ( t, s.gene_expression[i], 0.5 );
            CHECK_EQ( t, s.gene_target[i], 0.5 );
        }
    }

    void check_slow_tick_bounds( TestRun& t )
    {
        biocore::Grn68ColdState s {};
        biocore::grn68_init( s );
        for ( std::size_t i = 0u; i < biocore::kGrnGeneCount; ++i )
        {
            s.gene_target[i] = ( ( i & 1u ) != 0u ) ? 1.0 : 0.0;
        }
        const biocore::NeuromodulatorState mods {};
        for ( int step = 0; step < 50; ++step )
        {
            biocore::grn68_slow_tick( s, 1.0, mods );
        }
        for ( std::size_t i = 0u; i < biocore::kGrnGeneCount; ++i )
        {
            CHECK( t, s.gene_expression[i] >= 0.0 && s.gene_expression[i] <= 1.0 );
        }
        CHECK( t, s.slow_tick_s > 0.0 );
        const double before = s.slow_tick_s;
        biocore::grn68_slow_tick( s, 0.0, mods );
        biocore::grn68_slow_tick( s, -1.0, mods );
        CHECK_EQ( t, s.slow_tick_s, before );
    }

    void check_neutral_and_dynamic( TestRun& t )
    {
        biocore::Grn68ColdState neutral {};
        biocore::grn68_init( neutral );
        const biocore::NeuromodulatorState rest {};
        for ( int step = 0; step < 20; ++step )
        {
            biocore::grn68_slow_tick( neutral, 10.0, rest );
        }
        for ( std::size_t i = 0u; i < biocore::kGrnGeneCount; ++i )
        {
            CHECK_NEAR( t, neutral.gene_expression[i], 0.5, 1e-12 );
        }
        // +DA drives genes [0,34) up; +melatonin drives genes [34,68) down: the two buses move apart.
        biocore::Grn68ColdState s {};
        biocore::grn68_init( s );
        biocore::NeuromodulatorState mods {};
        mods.da = 0.9;
        mods.melatonin = 0.6;
        for ( int step = 0; step < 20; ++step )
        {
            biocore::grn68_slow_tick( s, 10.0, mods );
        }
        CHECK( t, s.gene_expression[0] > 0.55 );
        CHECK( t, s.gene_expression[50] < 0.45 );
        CHECK( t, s.homeo_scale_bus > 1.05 );
        CHECK( t, s.plasticity_mult_bus < 0.95 );
        // Matrix form: same model, every row regulated.
        std::vector<double> m( static_cast<std::size_t>( biocore::kGrnGeneCount ) * 2u, 0.5 );
        biocore::grn68_slow_tick_matrix( m.data(), 2u, 10.0, mods );
        CHECK( t, m[0] > 0.5 );
        CHECK( t, m[biocore::kGrnGeneCount + 50u] < 0.5 );
    }

    void check_publish_only_buses( TestRun& t )
    {
        biocore::Grn68ColdState s {};
        biocore::grn68_init( s );
        s.homeo_scale_bus = 1.2;
        s.plasticity_mult_bus = 0.8;
        s.gene_expression[5] = 0.123456;
        std::vector<double> hot_homeo( 16u, -1.0 );
        std::vector<double> hot_plast( 16u, -1.0 );
        biocore::grn68_publish_to_hot( s, hot_homeo, hot_plast );
        for ( std::size_t i = 0u; i < hot_homeo.size(); ++i )
        {
            CHECK_EQ( t, hot_homeo[i], 1.2 );
            CHECK_EQ( t, hot_plast[i], 0.8 );
        }
    }

    // Exports a real .bion v15 snapshot and returns the Section 4 slice bounds through off / len.
    bool export_section4( const biocore::CpuNeonFp64Backend& b, std::vector<uint8_t>& bytes, std::size_t& off, std::size_t& len )
    {
        if ( !b.export_bion_v15( 7u, 8u, bytes ).ok() || bytes.size() < sizeof( bion::HeaderV15 ) )
        {
            return false;
        }
        bion::HeaderV15 hdr {};
        std::memcpy( &hdr, bytes.data(), sizeof( hdr ) );
        off = static_cast<std::size_t>( hdr.sections[bion::kSecEpigeneticGrnPool].offset_bytes );
        len = static_cast<std::size_t>( hdr.sections[bion::kSecEpigeneticGrnPool].length_bytes );
        return off + len <= bytes.size();
    }

    void check_section4_bion_round_trip( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        CHECK( t, backend.init( { 16u, 48u, 64u, 10u, nullptr } ).ok() );
        // Step past one GRN slow tick so the matrix is no longer the uniform 0.5 init.
        const biocore::FastStepConfig cfg {};
        biocore::FastStepMetrics out {};
        const uint64_t calls = biocore::kGrnSlowTickPeriodTicks / cfg.fused_k;
        for ( uint64_t i = 0u; i < calls; ++i )
        {
            static_cast<void>( backend.step_fused( cfg, biocore::SensorySpikeBatch {}, -1, -1, out ) );
        }
        const std::vector<double>& grn = backend.grn_matrix_view();
        bool moved = false;
        for ( const double v : grn )
        {
            moved = moved || v != 0.5;
        }
        CHECK( t, moved );

        std::vector<uint8_t> bytes;
        std::size_t off = 0u;
        std::size_t len = 0u;
        CHECK( t, export_section4( backend, bytes, off, len ) );
        CHECK_EQ( t, len, biocore::grn68_section4_bytes( 16u ) );
        CHECK_EQ( t, len, static_cast<std::size_t>( 68u * 16u * 8u ) );
        std::vector<double> restored( grn.size(), 0.0 );
        CHECK( t, biocore::grn68_deserialize_section4( restored.data(), 16u, bytes.data() + off, len ) );
        CHECK( t, restored == grn );
        std::vector<uint8_t> again( len, 0u );
        CHECK_EQ( t, biocore::grn68_serialize_section4( restored.data(), 16u, again.data(), again.size() ), len );
        CHECK( t, std::memcmp( again.data(), bytes.data() + off, len ) == 0 );

        // The backend import reads Section 4 through the same codec: a full round trip keeps the matrix bit-exact.
        biocore::CpuNeonFp64Backend twin {};
        CHECK( t, twin.import_bion_v15( bytes.data(), bytes.size() ).ok() );
        CHECK( t, twin.grn_matrix_view() == grn );
    }

    void check_section4_rejects_bad_payload( TestRun& t )
    {
        std::vector<double> m( static_cast<std::size_t>( biocore::kGrnGeneCount ) * 4u, 0.25 );
        std::vector<uint8_t> buf( biocore::grn68_section4_bytes( 4u ), 0u );
        CHECK_EQ( t, biocore::grn68_serialize_section4( m.data(), 4u, buf.data(), buf.size() ), buf.size() );
        CHECK_EQ( t, biocore::grn68_serialize_section4( m.data(), 4u, buf.data(), buf.size() - 1u ), 0u );
        const double bad_ser[3] = { std::nan( "" ), -0.1, 1.5 };
        for ( const double v : bad_ser )
        {
            std::vector<double> bad_m = m;
            bad_m[3u] = v;
            std::vector<uint8_t> sentinel( buf.size(), 0xA5u );
            CHECK_EQ( t, biocore::grn68_serialize_section4( bad_m.data(), 4u, sentinel.data(), sentinel.size() ), 0u );
            CHECK_EQ( t, sentinel[0u], 0xA5u );
        }
        std::vector<double> into( m.size(), 0.75 );
        // Wrong length, out-of-range and NaN values are refused before any write.
        CHECK( t, !biocore::grn68_deserialize_section4( into.data(), 4u, buf.data(), buf.size() - 8u ) );
        const double bad[2] = { 1.5, std::nan( "" ) };
        for ( const double v : bad )
        {
            std::vector<uint8_t> corrupt = buf;
            std::memcpy( corrupt.data() + 8u, &v, sizeof( v ) );
            CHECK( t, !biocore::grn68_deserialize_section4( into.data(), 4u, corrupt.data(), corrupt.size() ) );
        }
        CHECK_EQ( t, into[0], 0.75 );
        CHECK( t, biocore::grn68_deserialize_section4( into.data(), 4u, buf.data(), buf.size() ) );
        CHECK_EQ( t, into[1], 0.25 );
    }

    void check_expm1_tiny_and_stiff_dt( TestRun& t )
    {
        // Tiny dt_s must move smoothly toward target without 1 - exp(-u) cancellation stall.
        biocore::Grn68ColdState s {};
        biocore::grn68_init( s );
        s.gene_expression.fill( 0.0 );
        s.gene_target.fill( 1.0 );
        const biocore::NeuromodulatorState rest {};
        // Default rest tau_s at baseline dopamine (0.2) is 60 * (1 - 0.5 * 0.2) = 54.0 s.
        constexpr double k_rest_tau_sec = 54.0;
        const double tiny_dt = 1.0e-9;
        biocore::grn68_slow_tick( s, tiny_dt, rest );
        const double taylor_alpha = tiny_dt / k_rest_tau_sec;
        CHECK( t, s.gene_expression[0u] > 0.0 );
        CHECK_NEAR( t, s.gene_expression[0u], taylor_alpha, 1.0e-18 );
        CHECK_NEAR( t, s.gene_expression[34u], taylor_alpha, 1.0e-18 );
        // Verify matrix path moves smoothly without cancellation stall for tiny dt_s.
        std::array<double, 2u * biocore::kGrnGeneCount> mat {};
        mat.fill( 0.0 );
        biocore::grn68_slow_tick_matrix( mat.data(), 2u, tiny_dt, rest );
        CHECK( t, mat[biocore::kGrnGeneCount + 34u] > 0.0 );
        CHECK( t, mat[biocore::kGrnGeneCount + 34u] < 1.0e-6 );
        // Huge dt_s (alpha == 1.0) must land identically on x_inf within [0, 1].
        biocore::Grn68ColdState stiff {};
        biocore::grn68_init( stiff );
        stiff.gene_expression.fill( 0.0 );
        stiff.gene_target.fill( 1.0 );
        biocore::grn68_slow_tick( stiff, 1.0e9, rest );
        CHECK_EQ( t, stiff.gene_expression[0u], 1.0 );
        CHECK_EQ( t, stiff.gene_expression[34u], 1.0 );
        stiff.gene_target.fill( 0.0 );
        biocore::grn68_slow_tick( stiff, 1.0e9, rest );
        CHECK_EQ( t, stiff.gene_expression[0u], 0.0 );
    }

    void check_homeo_scale_per_neuron_and_backend( TestRun& t )
    {
        std::array<double, 3u * biocore::kGrnGeneCount> mat {};
        mat.fill( 0.5 );
        constexpr std::size_t homeo_split = biocore::kGrnGeneCount / 2u;
        for ( std::size_t g = 0u; g < homeo_split; ++g )
        {
            mat[biocore::kGrnGeneCount + g] = 1.0;
            mat[( 2u * biocore::kGrnGeneCount ) + g] = 0.0;
        }
        std::array<double, 3u> out {};
        biocore::grn68_compute_homeo_scale_per_neuron( mat.data(), 3u, out.data() );
        CHECK_EQ( t, out[0u], 1.0 );
        CHECK_EQ( t, out[1u], 1.5 );
        CHECK_EQ( t, out[2u], 0.5 );

        biocore::CpuNeonFp64Backend lo {};
        biocore::CpuNeonFp64Backend hi {};
        const biocore::BioBackendInitConfig icfg { 16u, 80u, 64u, 20u, nullptr };
        CHECK( t, lo.init( icfg ).ok() );
        CHECK( t, hi.init( icfg ).ok() );
        for ( std::size_t n = 0u; n < 16u; ++n )
        {
            for ( std::size_t g = 0u; g < homeo_split; ++g )
            {
                lo.debug_set_grn( ( n * biocore::kGrnGeneCount ) + g, 0.0 );
                hi.debug_set_grn( ( n * biocore::kGrnGeneCount ) + g, 1.0 );
            }
        }
        CHECK_EQ( t, lo.homeo_scale_view()[0u], 0.5 );
        CHECK_EQ( t, hi.homeo_scale_view()[0u], 1.5 );

        const uint16_t drive_idx[4] = { 0u, 1u, 2u, 3u };
        const float drive_cur[4] = { 45.0f, 45.0f, 45.0f, 45.0f };
        const biocore::SensorySpikeBatch drive { drive_idx, 4u, drive_cur, 4u };
        const biocore::FastStepConfig scfg { 0.05, 10u, 0.0f, 0u, 0u, { 0u, 0u } };
        biocore::FastStepMetrics m_lo {};
        biocore::FastStepMetrics m_hi {};
        for ( int step = 0; step < 8; ++step )
        {
            CHECK( t, lo.step_fused( scfg, drive, -1, -1, m_lo ).ok() );
            CHECK( t, hi.step_fused( scfg, drive, -1, -1, m_hi ).ok() );
        }
        biocore::BiocoreParityState ps_lo {};
        biocore::BiocoreParityState ps_hi {};
        CHECK( t, lo.export_parity_state( ps_lo ).ok() );
        CHECK( t, hi.export_parity_state( ps_hi ).ok() );
        double max_gate_diff = 0.0;
        for ( std::size_t i = 0u; i < ps_lo.gate_m.size(); ++i )
        {
            max_gate_diff = std::max( max_gate_diff, std::fabs( ps_hi.gate_m[i] - ps_lo.gate_m[i] ) );
        }
        CHECK( t, max_gate_diff > 1.0e-4 );

        // Rollback must restore homeo_scale_ in lockstep with grn_matrix_.
        biocore::CpuRollbackState rb {};
        CHECK( t, lo.init_rollback_state( rb ).ok() );
        lo.capture_rollback_state( rb );
        for ( std::size_t g = 0u; g < homeo_split; ++g )
        {
            lo.debug_set_grn( g, 1.0 );
        }
        CHECK_EQ( t, lo.homeo_scale_view()[0u], 1.5 );
        CHECK( t, lo.restore_rollback_state( rb ).ok() );
        CHECK_EQ( t, lo.homeo_scale_view()[0u], 0.5 );
    }
}  // namespace

void test_grn68( TestRun& t )
{
    check_layout_and_init( t );
    check_slow_tick_bounds( t );
    check_neutral_and_dynamic( t );
    check_publish_only_buses( t );
    check_section4_bion_round_trip( t );
    check_section4_rejects_bad_payload( t );
    check_expm1_tiny_and_stiff_dt( t );
    check_homeo_scale_per_neuron_and_backend( t );
}
