// SPDX-License-Identifier: MIT
// tests/test_adex_tier1.cpp -- Host CPU unit tests for trainable Tier 1 AdEx backend (PR-W1-02).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "biocore/adex_tier1_backend.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    void check_validation_fail_closed( TestRun& t )
    {
        biocore::AdexTier1Topology topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( 64u, 8u, 500.0f, topo ) );

        biocore::AdexTier1Backend backend( biocore::AdexBackendKind::CpuFp32 );
        biocore::AdexTier1Config bad_dt {};
        bad_dt.n_neurons = 64u;
        bad_dt.dt_ms = 2.0f;
        CHECK( t, backend.init( bad_dt, topo ).code() == Errc::Invalid );
        CHECK( t, !backend.initialized() );

        biocore::AdexTier1Config bad_n {};
        bad_n.n_neurons = 0u;
        bad_n.dt_ms = biocore::kAdexDt05Ms;
        CHECK( t, backend.init( bad_n, topo ).code() == Errc::Invalid );

        biocore::AdexTier1Config ok_cfg {};
        ok_cfg.n_neurons = 64u;
        ok_cfg.dt_ms = biocore::kAdexDt05Ms;
        CHECK( t, backend.init( ok_cfg, topo ).ok() );

        biocore::AdexTier1StepConfig nan_da {};
        nan_da.da_delta = std::numeric_limits<float>::quiet_NaN();
        biocore::AdexTier1StepMetrics m {};
        CHECK( t, backend.step( nan_da, m ).code() == Errc::Invalid );

        // Mismatched shadow_w vs csr_syn_packed must be rejected fail-closed without corrupting prior state.
        biocore::AdexTier1StateSnapshot before {};
        CHECK( t, backend.read_snapshot( before ).ok() );
        biocore::AdexTier1Topology bad_topo = topo;
        bad_topo.shadow_w[0] = 100.0f;
        CHECK( t, backend.init( ok_cfg, bad_topo ).code() == Errc::Invalid );
        CHECK( t, backend.initialized() );
        CHECK( t, backend.n_neurons() == 64u );
        biocore::AdexTier1StateSnapshot after {};
        CHECK( t, backend.read_snapshot( after ).ok() );
        CHECK( t, after.v == before.v );
        CHECK( t, after.w == before.w );
        CHECK( t, after.shadow_w == before.shadow_w );
        CHECK( t, after.csr_syn_packed == before.csr_syn_packed );
        const biocore::AdexTier1StepConfig probe_sc {};
        CHECK( t, backend.step( probe_sc, m ).ok() );

        // OpenCL backend must fail closed with Errc::Unsupported in biocore_cpu builds.
        biocore::AdexTier1Backend ocl_backend( biocore::AdexBackendKind::MaliOpenCl3 );
        CHECK( t, ocl_backend.init( ok_cfg, topo ).code() == Errc::Unsupported );
    }

    void check_write_gate_and_determinism( TestRun& t )
    {
        biocore::AdexTier1Topology topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( 256u, 16u, 600.0f, topo ) );

        biocore::AdexTier1Config cfg {};
        cfg.n_neurons = 256u;
        cfg.dt_ms = biocore::kAdexDt05Ms;
        cfg.lr_da = 4.0f;

        biocore::AdexTier1Backend b_write1( biocore::AdexBackendKind::CpuFp32 );
        biocore::AdexTier1Backend b_write2( biocore::AdexBackendKind::CpuFp32 );
        biocore::AdexTier1Backend b_nowrite( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, b_write1.init( cfg, topo ).ok() );
        CHECK( t, b_write2.init( cfg, topo ).ok() );
        CHECK( t, b_nowrite.init( cfg, topo ).ok() );

        for ( int s = 0; s < 24; ++s )
        {
            biocore::AdexTier1StepConfig sc_w {};
            sc_w.da_delta = 0.25f;
            sc_w.write_gate = true;
            sc_w.run_plasticity = ( ( s % 4 ) == 3 );

            biocore::AdexTier1StepConfig sc_nw = sc_w;
            sc_nw.write_gate = false;

            biocore::AdexTier1StepMetrics m1 {};
            biocore::AdexTier1StepMetrics m2 {};
            biocore::AdexTier1StepMetrics mnw {};
            CHECK( t, b_write1.step( sc_w, m1 ).ok() );
            CHECK( t, b_write2.step( sc_w, m2 ).ok() );
            CHECK( t, b_nowrite.step( sc_nw, mnw ).ok() );
            CHECK( t, m1.spike_count == m2.spike_count );
            CHECK( t, m1.sat_flag == 0u );
            CHECK( t, mnw.sat_flag == 0u );
        }

        biocore::AdexTier1StateSnapshot s1 {};
        biocore::AdexTier1StateSnapshot s2 {};
        biocore::AdexTier1StateSnapshot snw {};
        CHECK( t, b_write1.read_snapshot( s1 ).ok() );
        CHECK( t, b_write2.read_snapshot( s2 ).ok() );
        CHECK( t, b_nowrite.read_snapshot( snw ).ok() );

        uint32_t changed_w = 0u;
        uint32_t changed_nw = 0u;
        uint32_t det_diff = 0u;
        for ( std::size_t e = 0u; e < topo.shadow_w.size(); ++e )
        {
            if ( s1.shadow_w[e] != topo.shadow_w[e] )
            {
                ++changed_w;
            }
            if ( ( snw.shadow_w[e] != topo.shadow_w[e] ) || ( snw.csr_syn_packed[e] != topo.csr_syn_packed[e] ) )
            {
                ++changed_nw;
            }
            if ( ( s1.shadow_w[e] != s2.shadow_w[e] ) || ( s1.csr_syn_packed[e] != s2.csr_syn_packed[e] ) )
            {
                ++det_diff;
            }
        }
        CHECK( t, changed_w > 0u );
        CHECK( t, changed_nw == 0u );
        CHECK( t, det_diff == 0u );
    }

    void check_da_clamp_and_dt10( TestRun& t )
    {
        biocore::AdexTier1Topology topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( 128u, 12u, 550.0f, topo ) );

        biocore::AdexTier1Config cfg {};
        cfg.n_neurons = 128u;
        cfg.dt_ms = biocore::kAdexDt10Ms;

        biocore::AdexTier1Backend b_exact( biocore::AdexBackendKind::CpuFp32 );
        biocore::AdexTier1Backend b_over( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, b_exact.init( cfg, topo ).ok() );
        CHECK( t, b_over.init( cfg, topo ).ok() );

        for ( int s = 0; s < 16; ++s )
        {
            biocore::AdexTier1StepConfig sc_a {};
            sc_a.da_delta = 0.25f;
            sc_a.write_gate = true;
            sc_a.run_plasticity = ( ( s % 4 ) == 3 );

            biocore::AdexTier1StepConfig sc_b = sc_a;
            sc_b.da_delta = 5.0f;

            biocore::AdexTier1StepMetrics ma {};
            biocore::AdexTier1StepMetrics mb {};
            CHECK( t, b_exact.step( sc_a, ma ).ok() );
            CHECK( t, b_over.step( sc_b, mb ).ok() );
            CHECK( t, ma.spike_count == mb.spike_count );
        }

        biocore::AdexTier1StateSnapshot sa {};
        biocore::AdexTier1StateSnapshot sb {};
        CHECK( t, b_exact.read_snapshot( sa ).ok() );
        CHECK( t, b_over.read_snapshot( sb ).ok() );
        CHECK( t, sa.shadow_w == sb.shadow_w );
        CHECK( t, sa.csr_syn_packed == sb.csr_syn_packed );
    }

    void check_memory_budget_and_sat_latch( TestRun& t )
    {
        biocore::AdexTier1Topology topo {};
        const uint32_t n = 256u;
        const uint32_t fanout = 600u;
        topo.n_neurons = n;
        topo.csr_row_ptr.resize( static_cast<std::size_t>( n ) + 1u );
        topo.csr_syn_packed.resize( static_cast<std::size_t>( n ) * fanout );
        topo.shadow_w.assign( topo.csr_syn_packed.size(), biocore::kAdexMaxWeightPa );
        topo.i_ext.assign( n, 20000.0f );
        for ( uint32_t src = 0u; src < n; ++src )
        {
            topo.csr_row_ptr[src] = src * fanout;
            for ( uint32_t k = 0u; k < fanout; ++k )
            {
                const std::size_t edge = ( static_cast<std::size_t>( src ) * fanout ) + k;
                topo.csr_syn_packed[edge] =
                    biocore::pack_adex_synapse( 0u, biocore::kAdexMaxWeightPa, false, biocore::kAdexMaxWeightPa );
            }
        }
        topo.csr_row_ptr[n] = static_cast<uint32_t>( topo.csr_syn_packed.size() );

        biocore::AdexTier1Config cfg {};
        cfg.n_neurons = n;
        cfg.dt_ms = biocore::kAdexDt05Ms;
        biocore::AdexTier1Backend b( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, b.init( cfg, topo ).ok() );

        const biocore::AdexTier1StepConfig sc {};
        biocore::AdexTier1StepMetrics m {};
        for ( int s = 0; s < 3; ++s )
        {
            CHECK( t, b.step( sc, m ).ok() );
        }
        CHECK( t, ( m.sat_flag & 1u ) != 0u );

        // Verify 15K N / 600K syn memory budget <= 8.0 MiB (~7.45 MiB with post_trace).
        biocore::AdexTier1Topology topo15k {};
        CHECK( t, biocore::build_balanced_kwta_topology( 15000u, 40u, 600.0f, topo15k ) );
        biocore::AdexTier1Config cfg15k {};
        cfg15k.n_neurons = 15000u;
        cfg15k.dt_ms = biocore::kAdexDt05Ms;
        CHECK( t, b.init( cfg15k, topo15k ).ok() );
        CHECK( t, b.total_device_bytes() <= ( 8u * 1024u * 1024u ) );
    }
    void check_recall_and_replay_gates( TestRun& t )
    {
        biocore::AdexTier1Topology topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( 128u, 12u, 650.0f, topo ) );

        biocore::AdexTier1Config cfg {};
        cfg.n_neurons = 128u;
        cfg.dt_ms = biocore::kAdexDt05Ms;

        biocore::AdexTier1Backend b_no_recall( biocore::AdexBackendKind::CpuFp32 );
        biocore::AdexTier1Backend b_recall( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, b_no_recall.init( cfg, topo ).ok() );
        CHECK( t, b_recall.init( cfg, topo ).ok() );

        for ( int s = 0; s < 24; ++s )
        {
            biocore::AdexTier1StepConfig sc_nr {};
            sc_nr.recall_gate = false;
            biocore::AdexTier1StepConfig sc_r {};
            sc_r.recall_gate = true;
            biocore::AdexTier1StepMetrics m1 {};
            biocore::AdexTier1StepMetrics m2 {};
            CHECK( t, b_no_recall.step( sc_nr, m1 ).ok() );
            CHECK( t, b_recall.step( sc_r, m2 ).ok() );
        }
        biocore::AdexTier1StateSnapshot snr {};
        biocore::AdexTier1StateSnapshot sr {};
        CHECK( t, b_no_recall.read_snapshot( snr ).ok() );
        CHECK( t, b_recall.read_snapshot( sr ).ok() );

        float max_nr_syn = 0.0f;
        float max_r_syn = 0.0f;
        for ( std::size_t i = 0u; i < 128u; ++i )
        {
            max_nr_syn = std::max( max_nr_syn, std::fabs( snr.i_exc[i] ) + std::fabs( snr.i_inh[i] ) );
            max_r_syn = std::max( max_r_syn, std::fabs( sr.i_exc[i] ) + std::fabs( sr.i_inh[i] ) );
        }
        CHECK( t, max_nr_syn == 0.0f );
        CHECK( t, max_r_syn > 0.0f );

        // Replay gate with write_gate=false accumulates eligibility traces without mutating weights;
        // force_quantize preserves packed weights deterministically.
        biocore::AdexTier1Backend b_rep( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, b_rep.init( cfg, topo ).ok() );
        for ( int s = 0; s < 16; ++s )
        {
            biocore::AdexTier1StepConfig sc {};
            sc.da_delta = 0.25f;
            sc.write_gate = false;
            sc.recall_gate = true;
            sc.replay_gate = true;
            sc.run_plasticity = ( s == 15 );
            sc.force_quantize = ( s == 15 );
            biocore::AdexTier1StepMetrics m {};
            CHECK( t, b_rep.step( sc, m ).ok() );
        }
        biocore::AdexTier1StateSnapshot srep {};
        CHECK( t, b_rep.read_snapshot( srep ).ok() );
        CHECK( t, srep.shadow_w == topo.shadow_w );
        CHECK( t, srep.csr_syn_packed == topo.csr_syn_packed );
    }

    void check_scatter_saturates_for_mode( TestRun& t, const bool use_uq64 )
    {
        // 131078 * 32767 = 4,295,032,826 > UINT32_MAX (4,294,967,295): saturates in u32 mode, exact in uq64 mode.
        const uint32_t n_edges = 131078u;
        const uint32_t w_q = biocore::kAdexSynWqMask;
        const uint32_t packed = 1u | ( w_q << biocore::kAdexSynWqShift );

        biocore::AdexTier1Topology topo {};
        topo.n_neurons = 2u;
        topo.csr_row_ptr = { 0u, n_edges, n_edges };
        topo.csr_syn_packed.assign( n_edges, packed );
        topo.shadow_w.assign( n_edges, static_cast<float>( w_q ) * biocore::kAdexInvQScale );
        topo.i_ext = { 2500.0f, 0.0f };

        biocore::AdexTier1Config cfg {};
        cfg.n_neurons = 2u;
        cfg.dt_ms = biocore::kAdexDt05Ms;
        cfg.use_uq64 = use_uq64;

        biocore::AdexTier1Backend backend( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, backend.init( cfg, topo ).ok() );

        bool spiked = false;
        for ( int tick = 0; tick < 64 && !spiked; ++tick )
        {
            biocore::AdexTier1StepConfig sc {};
            sc.recall_gate = true;
            biocore::AdexTier1StepMetrics m {};
            CHECK( t, backend.step( sc, m ).ok() );
            if ( m.spike_count > 0u )
            {
                spiked = true;
                if ( !use_uq64 )
                {
                    CHECK( t, ( m.sat_flag & 1u ) != 0u );
                }
                else
                {
                    CHECK_EQ( t, m.sat_flag, 0u );
                }
            }
        }
        CHECK( t, spiked );

        // Next tick consumes i_exc_q_[1]; saturated u32 accumulator must stay > 1e6 pA, never wrap near 512 pA.
        biocore::AdexTier1StepConfig sc2 {};
        sc2.recall_gate = false;
        biocore::AdexTier1StepMetrics m2 {};
        CHECK( t, backend.step( sc2, m2 ).ok() );
        biocore::AdexTier1StateSnapshot snap {};
        CHECK( t, backend.read_snapshot( snap ).ok() );
        CHECK( t, snap.i_exc.size() == 2u );
        CHECK( t, std::isfinite( snap.i_exc[1] ) );
        CHECK( t, snap.i_exc[1] > 1.0e6f );

        // Direct injection overflow must also saturate (never wrap) on a clean backend in both u32 and uq64 modes.
        biocore::AdexTier1Backend direct_backend( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, direct_backend.init( cfg, topo ).ok() );
        const uint64_t acc_max = use_uq64 ? std::numeric_limits<uint64_t>::max()
                                          : static_cast<uint64_t>( std::numeric_limits<uint32_t>::max() );
        CHECK( t, direct_backend.inject_cpu_exc_current_q( 1u, acc_max ).ok() );
        CHECK( t, direct_backend.inject_cpu_exc_current_q( 1u, 1uLL ).ok() );
        CHECK( t, ( direct_backend.sat_flag() & 1u ) != 0u );
        biocore::AdexTier1StepMetrics m3 {};
        CHECK( t, direct_backend.step( sc2, m3 ).ok() );
        biocore::AdexTier1StateSnapshot snap3 {};
        CHECK( t, direct_backend.read_snapshot( snap3 ).ok() );
        CHECK( t, snap3.i_exc.size() == 2u && std::isfinite( snap3.i_exc[1] ) && snap3.i_exc[1] > 1.0e6f );
    }

    void check_scatter_saturation( TestRun& t )
    {
        check_scatter_saturates_for_mode( t, false );
        check_scatter_saturates_for_mode( t, true );
    }
}  // namespace

void test_adex_tier1( TestRun& t )
{
    check_validation_fail_closed( t );
    check_write_gate_and_determinism( t );
    check_da_clamp_and_dt10( t );
    check_memory_budget_and_sat_latch( t );
    check_recall_and_replay_gates( t );
    check_scatter_saturation( t );
}
