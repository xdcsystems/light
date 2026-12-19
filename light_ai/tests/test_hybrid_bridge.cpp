// SPDX-License-Identifier: MIT
// tests/test_hybrid_bridge.cpp -- Unit tests for Tier 0 <-> Tier 1 HybridBridge (PR-W1-03).
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "biocore/adex_tier1_backend.hpp"
#include "biocore/basal_ganglia.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/hybrid_bridge.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    constexpr uint16_t kTestT0Neurons = 256u;
    constexpr uint16_t kTestT0Comps = 1280u;
    constexpr uint16_t kTestT0Synapses = 10240u;
    constexpr uint16_t kTestT0MinDelay = 10u;
    constexpr uint32_t kTestT1Neurons = 4096u;
    constexpr uint32_t kTestT1Fanout = 16u;

    biocore::BioBackendInitConfig make_t0_cfg() noexcept
    {
        biocore::BioBackendInitConfig cfg {};
        cfg.active_neurons = kTestT0Neurons;
        cfg.active_compartments = kTestT0Comps;
        cfg.active_synapses = kTestT0Synapses;
        cfg.min_axonal_delay_ticks = kTestT0MinDelay;
        return cfg;
    }

    biocore::AdexTier1Config make_t1_cfg( const uint32_t n_t1, const float dt_ms ) noexcept
    {
        biocore::AdexTier1Config cfg {};
        cfg.n_neurons = n_t1;
        cfg.dt_ms = dt_ms;
        return cfg;
    }

    biocore::HybridStepConfig make_step_cfg( const float da,
                                             const bool write_g,
                                             const bool recall_g,
                                             const bool replay_g,
                                             const bool plast ) noexcept
    {
        biocore::HybridStepConfig cfg {};
        cfg.t0_cfg.dt_ms = 0.05;
        cfg.t0_cfg.fused_k = 10u;
        cfg.t0_cfg.da_delta = da;
        cfg.t0_cfg.da_stdp_gate = 1u;
        cfg.t0_cfg.run_slow_stdp = 0u;
        cfg.write_gate = write_g;
        cfg.recall_gate = recall_g;
        cfg.replay_gate = replay_g;
        cfg.run_t1_plasticity = plast;
        cfg.force_t1_quantize = plast;
        return cfg;
    }

    void test_init_validation( TestRun& t )
    {
        biocore::CpuNeonFp64Backend t0;
        biocore::AdexTier1Backend t1( biocore::AdexBackendKind::CpuFp32 );
        biocore::HybridBridge bridge;
        const biocore::HybridBridgeConfig def_cfg {};

        // Uninitialized backends rejected.
        CHECK( t, !bridge.init_cpu( def_cfg, t0, t1 ).ok() );
        CHECK( t, !bridge.initialized() );

        CHECK( t, t0.init( make_t0_cfg() ).ok() );
        biocore::AdexTier1Topology topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( kTestT1Neurons, kTestT1Fanout, 320.0f, topo ) );
        CHECK( t, t1.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt05Ms ), topo ).ok() );

        // Invalid dt_T1 (2.0 ms forbidden).
        biocore::HybridBridgeConfig bad_dt = def_cfg;
        bad_dt.t1_dt_ms = 2.0f;
        CHECK( t, !bridge.init_cpu( bad_dt, t0, t1 ).ok() );

        // Mismatched dt_T1 (bridge 1.0 ms vs T1 0.5 ms).
        biocore::HybridBridgeConfig mis_dt = def_cfg;
        mis_dt.t1_dt_ms = biocore::kAdexDt10Ms;
        CHECK( t, !bridge.init_cpu( mis_dt, t0, t1 ).ok() );

        // Non-finite gain and out-of-range ion drift threshold rejected.
        biocore::HybridBridgeConfig bad_gain = def_cfg;
        bad_gain.t0_to_t1_gain_pa = std::numeric_limits<float>::quiet_NaN();
        CHECK( t, !bridge.init_cpu( bad_gain, t0, t1 ).ok() );

        biocore::HybridBridgeConfig bad_drift = def_cfg;
        bad_drift.max_ion_drift = 1.0e-8;
        CHECK( t, !bridge.init_cpu( bad_drift, t0, t1 ).ok() );

        // Tier 1 below 4K rejected.
        biocore::AdexTier1Topology small_topo {};
        biocore::AdexTier1Backend t1_small( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, biocore::build_balanced_kwta_topology( 1024u, 8u, 320.0f, small_topo ) );
        CHECK( t, t1_small.init( make_t1_cfg( 1024u, biocore::kAdexDt05Ms ), small_topo ).ok() );
        CHECK( t, !bridge.init_cpu( def_cfg, t0, t1_small ).ok() );

        // Partial shared OpenCL handles rejected by AdexTier1Backend.
        biocore::AdexTier1Config bad_shared = make_t1_cfg( kTestT1Neurons, biocore::kAdexDt05Ms );
        int dummy = 0;
        bad_shared.shared_ocl_context = &dummy;
        CHECK( t, !t1_small.init( bad_shared, topo ).ok() );

        // Valid init succeeds.
        CHECK( t, bridge.init_cpu( def_cfg, t0, t1 ).ok() );
        CHECK( t, bridge.initialized() );
        CHECK( t, !bridge.faulted() );
        CHECK_EQ( t, bridge.t0_steps_per_t1(), 1u );
    }

    void test_bidirectional_and_bg_isolation( TestRun& t )
    {
        biocore::CpuNeonFp64Backend t0;
        CHECK( t, t0.init( make_t0_cfg() ).ok() );
        biocore::AdexTier1Topology topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( kTestT1Neurons, kTestT1Fanout, 320.0f, topo ) );
        biocore::AdexTier1Backend t1( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, t1.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt05Ms ), topo ).ok() );

        biocore::HybridBridgeConfig bcfg {};
        bcfg.t1_dt_ms = biocore::kAdexDt05Ms;
        bcfg.t0_to_t1_gain_pa = 32.0f;
        bcfg.t1_to_t0_gain_na = 0.05f;
        bcfg.t1_to_t0_max_na = 2.0f;
        biocore::HybridBridge bridge;
        CHECK( t, bridge.init_cpu( bcfg, t0, t1 ).ok() );

        biocore::AdexTier1StateSnapshot snap_before {};
        CHECK( t, t1.read_snapshot( snap_before ).ok() );

        // Drive cortical Tier 0 neurons [0..63] strongly; leave BG slice [208..255] undriven.
        std::array<uint16_t, 64> idx {};
        std::array<float, 64> cur {};
        for ( uint16_t i = 0u; i < 64u; ++i )
        {
            idx[i] = i;
            cur[i] = 14.0f;
        }
        const biocore::SensorySpikeBatch batch { idx.data(), idx.size(), cur.data(), cur.size() };

        uint64_t t0_spikes = 0uLL;
        uint64_t t1_spikes = 0uLL;
        for ( uint32_t s = 0u; s < 40u; ++s )
        {
            const bool plast = ( s == 39u );
            const biocore::HybridStepConfig scfg = make_step_cfg( 0.25f, true, true, false, plast );
            biocore::HybridStepMetrics m {};
            CHECK( t, bridge.step( scfg, batch, -1, -1, m ).ok() );
            CHECK( t, m.t1_stepped );
            CHECK_EQ( t, m.t0_ticks_bridged, 10u );
            CHECK_EQ( t, m.t1.sat_flag, 0u );
            CHECK( t, m.t0.ion_drift_max <= biocore::kHybridMaxIonDrift );
            t0_spikes += m.t0.spike_count;
            t1_spikes += m.t1.spike_count;
        }
        CHECK( t, t0_spikes > 0uLL );
        CHECK( t, t1_spikes > 0uLL );

        // Verify Tier 1 feedback populated cortical [0..207] within [0, max_fb_na].
        const auto& fb = bridge.last_t1_to_t0_feedback_na();
        CHECK_EQ( t, fb.size(), static_cast<std::size_t>( biocore::kBgMotorSliceBegin ) );
        float fb_sum = 0.0f;
        for ( const float v : fb )
        {
            CHECK( t, std::isfinite( v ) && ( v >= 0.0f ) && ( v <= bcfg.t1_to_t0_max_na ) );
            fb_sum += v;
        }
        CHECK( t, fb_sum > 0.0f );

        // Verify da_delta + write_gate + plasticity mutated Tier 1 weights.
        biocore::AdexTier1StateSnapshot snap_after {};
        CHECK( t, t1.read_snapshot( snap_after ).ok() );
        std::size_t changed_w = 0u;
        for ( std::size_t e = 0u; e < snap_before.csr_syn_packed.size(); ++e )
        {
            if ( snap_before.csr_syn_packed[e] != snap_after.csr_syn_packed[e] )
            {
                ++changed_w;
            }
        }
        CHECK( t, changed_w > 0u );
    }

    void test_dt10_cadence( TestRun& t )
    {
        biocore::CpuNeonFp64Backend t0;
        CHECK( t, t0.init( make_t0_cfg() ).ok() );
        biocore::AdexTier1Topology topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( kTestT1Neurons, kTestT1Fanout, 600.0f, topo ) );
        biocore::AdexTier1Backend t1( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, t1.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt10Ms ), topo ).ok() );

        biocore::HybridBridgeConfig bcfg {};
        bcfg.t1_dt_ms = biocore::kAdexDt10Ms;
        biocore::HybridBridge bridge;
        CHECK( t, bridge.init_cpu( bcfg, t0, t1 ).ok() );
        CHECK_EQ( t, bridge.t0_steps_per_t1(), 2u );

        const biocore::SensorySpikeBatch empty {};
        biocore::AdexTier1StateSnapshot snap_before {};
        CHECK( t, t1.read_snapshot( snap_before ).ok() );
        for ( uint32_t s = 0u; s < 40u; ++s )
        {
            // Request plasticity on even substep (s == 38), verify it latches and executes on odd substep (s == 39).
            const bool req_plast = ( s == 38u );
            const biocore::HybridStepConfig scfg = make_step_cfg( 0.25f, true, true, false, req_plast );
            biocore::HybridStepMetrics m {};
            CHECK( t, bridge.step( scfg, empty, -1, -1, m ).ok() );
            const bool expect_t1 = ( ( s % 2u ) == 1u );
            CHECK_EQ( t, m.t1_stepped, expect_t1 );
            CHECK_EQ( t, m.t0_ticks_bridged, expect_t1 ? 20u : 0u );
        }
        biocore::AdexTier1StateSnapshot snap_after {};
        CHECK( t, t1.read_snapshot( snap_after ).ok() );
        std::size_t changed_w = 0u;
        for ( std::size_t e = 0u; e < snap_before.csr_syn_packed.size(); ++e )
        {
            changed_w += ( snap_before.csr_syn_packed[e] != snap_after.csr_syn_packed[e] ) ? 1u : 0u;
        }
        CHECK( t, changed_w > 0u );
    }

    void test_bg_t0_to_t1_isolation( TestRun& t )
    {
        // Driving ONLY Tier 0 BG slice [208, 256) must produce bit-identical Tier 1 state vs undriven baseline.
        biocore::AdexTier1Topology topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( kTestT1Neurons, kTestT1Fanout, 280.0f, topo ) );
        biocore::CpuNeonFp64Backend t0_base;
        biocore::CpuNeonFp64Backend t0_bg;
        CHECK( t, t0_base.init( make_t0_cfg() ).ok() );
        CHECK( t, t0_bg.init( make_t0_cfg() ).ok() );
        biocore::AdexTier1Backend t1_base( biocore::AdexBackendKind::CpuFp32 );
        biocore::AdexTier1Backend t1_bg( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, t1_base.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt05Ms ), topo ).ok() );
        CHECK( t, t1_bg.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt05Ms ), topo ).ok() );

        biocore::HybridBridgeConfig fwd_cfg {};
        fwd_cfg.t0_to_t1_gain_pa = 64.0f;
        fwd_cfg.t1_to_t0_gain_na = 0.0f;
        biocore::HybridBridge br_base;
        biocore::HybridBridge br_bg;
        CHECK( t, br_base.init_cpu( fwd_cfg, t0_base, t1_base ).ok() );
        CHECK( t, br_bg.init_cpu( fwd_cfg, t0_bg, t1_bg ).ok() );

        std::array<uint16_t, ( kTestT0Neurons - biocore::kBgMotorSliceBegin )> bg_idx {};
        std::array<float, ( kTestT0Neurons - biocore::kBgMotorSliceBegin )> bg_cur {};
        for ( uint16_t i = 0u; i < ( kTestT0Neurons - biocore::kBgMotorSliceBegin ); ++i )
        {
            bg_idx[i] = static_cast<uint16_t>( biocore::kBgMotorSliceBegin + i );
            bg_cur[i] = 16.0f;
        }
        const biocore::SensorySpikeBatch empty {};
        const biocore::SensorySpikeBatch bg_batch { bg_idx.data(), bg_idx.size(), bg_cur.data(), bg_cur.size() };
        uint64_t bg_t0_spikes = 0uLL;
        for ( uint32_t s = 0u; s < 16u; ++s )
        {
            const biocore::HybridStepConfig scfg = make_step_cfg( 0.0f, false, true, false, false );
            biocore::HybridStepMetrics mb {};
            biocore::HybridStepMetrics mg {};
            CHECK( t, br_base.step( scfg, empty, -1, -1, mb ).ok() );
            CHECK( t, br_bg.step( scfg, bg_batch, -1, -1, mg ).ok() );
            CHECK_EQ( t, mb.t1.spike_count, mg.t1.spike_count );
            bg_t0_spikes += mg.t0.spike_count;
        }
        CHECK( t, bg_t0_spikes > 0uLL );
        biocore::AdexTier1StateSnapshot s_base {};
        biocore::AdexTier1StateSnapshot s_bg {};
        CHECK( t, t1_base.read_snapshot( s_base ).ok() );
        CHECK( t, t1_bg.read_snapshot( s_bg ).ok() );
        CHECK( t, s_base.v == s_bg.v );
        CHECK( t, s_base.i_exc == s_bg.i_exc );
    }

    void test_bg_t1_to_t0_isolation( TestRun& t )
    {
        // Strong Tier 1 -> Tier 0 feedback must alter cortical [0, 208) HH gate_m while leaving BG [208, 256) identical.
        biocore::AdexTier1Topology hot_topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( kTestT1Neurons, kTestT1Fanout, 800.0f, hot_topo ) );
        biocore::CpuNeonFp64Backend t0_nofb;
        biocore::CpuNeonFp64Backend t0_fb;
        CHECK( t, t0_nofb.init( make_t0_cfg() ).ok() );
        CHECK( t, t0_fb.init( make_t0_cfg() ).ok() );
        biocore::AdexTier1Backend t1_nofb( biocore::AdexBackendKind::CpuFp32 );
        biocore::AdexTier1Backend t1_fb( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, t1_nofb.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt05Ms ), hot_topo ).ok() );
        CHECK( t, t1_fb.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt05Ms ), hot_topo ).ok() );

        biocore::HybridBridgeConfig cfg_nofb {};
        cfg_nofb.t1_to_t0_gain_na = 0.0f;
        biocore::HybridBridgeConfig cfg_fb {};
        cfg_fb.t1_to_t0_gain_na = 0.25f;
        cfg_fb.t1_to_t0_max_na = 4.0f;
        biocore::HybridBridge br_nofb;
        biocore::HybridBridge br_fb;
        CHECK( t, br_nofb.init_cpu( cfg_nofb, t0_nofb, t1_nofb ).ok() );
        CHECK( t, br_fb.init_cpu( cfg_fb, t0_fb, t1_fb ).ok() );

        // Step until Tier 1 produces spikes (typically step 3..5), then run 1 more step so feedback injects into T0
        // without waiting long enough for cortical->BG axonal propagation to confound direct bridge isolation.
        const biocore::SensorySpikeBatch empty {};
        bool fb_injected = false;
        for ( uint32_t s = 0u; !fb_injected && ( s < 60u ); ++s )
        {
            const biocore::HybridStepConfig scfg = make_step_cfg( 0.0f, false, true, false, false );
            biocore::HybridStepMetrics m0 {};
            biocore::HybridStepMetrics m1 {};
            CHECK( t, br_nofb.step( scfg, empty, -1, -1, m0 ).ok() );
            CHECK( t, br_fb.step( scfg, empty, -1, -1, m1 ).ok() );
            if ( m1.t1.spike_count > 0u )
            {
                CHECK( t, br_nofb.step( scfg, empty, -1, -1, m0 ).ok() );
                CHECK( t, br_fb.step( scfg, empty, -1, -1, m1 ).ok() );
                fb_injected = true;
            }
        }
        CHECK( t, fb_injected );
        biocore::BiocoreParityState p0 {};
        biocore::BiocoreParityState p1 {};
        CHECK( t, t0_nofb.export_parity_state( p0 ).ok() );
        CHECK( t, t0_fb.export_parity_state( p1 ).ok() );
        std::size_t cortical_diff = 0u;
        for ( std::size_t n = 0u; n < biocore::kBgMotorSliceBegin; ++n )
        {
            cortical_diff += ( p0.gate_m[n] != p1.gate_m[n] ) ? 1u : 0u;
        }
        CHECK( t, cortical_diff > 0u );
        for ( std::size_t n = biocore::kBgMotorSliceBegin; n < kTestT0Neurons; ++n )
        {
            CHECK_EQ( t, p0.gate_m[n], p1.gate_m[n] );
        }
    }

    void test_fail_closed_and_no_error_mutation( TestRun& t )
    {
        biocore::CpuNeonFp64Backend t0;
        CHECK( t, t0.init( make_t0_cfg() ).ok() );
        biocore::AdexTier1Topology topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( kTestT1Neurons, kTestT1Fanout, 320.0f, topo ) );
        biocore::AdexTier1Backend t1( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, t1.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt05Ms ), topo ).ok() );

        const biocore::HybridBridgeConfig bcfg {};
        biocore::HybridBridge bridge;
        CHECK( t, bridge.init_cpu( bcfg, t0, t1 ).ok() );

        // 1. Invalid step duration (dt_ms=0.05, fused_k=4 -> 0.2 ms != 0.5 ms) rejected without mutating out_metrics.
        biocore::HybridStepConfig bad_dur = make_step_cfg( 0.0f, false, true, false, false );
        bad_dur.t0_cfg.fused_k = 4u;
        biocore::HybridStepMetrics sentinel {};
        sentinel.t0.spike_count = 777u;
        sentinel.t1.spike_count = 888u;
        const biocore::SensorySpikeBatch empty {};
        CHECK( t, !bridge.step( bad_dur, empty, -1, -1, sentinel ).ok() );
        CHECK_EQ( t, sentinel.t0.spike_count, 777u );
        CHECK_EQ( t, sentinel.t1.spike_count, 888u );
        CHECK( t, !bridge.faulted() );

        // 2. Inject Tier 1 saturation -> step() fails closed, latches faulted_, leaves sentinel untouched.
        CHECK( t, t1.inject_cpu_exc_current_q( 0u, std::numeric_limits<uint32_t>::max() ).ok() );
        CHECK( t, t1.inject_cpu_exc_current_q( 0u, 1u ).ok() );
        CHECK( t, t1.sat_flag() != 0u );

        const biocore::HybridStepConfig ok_cfg = make_step_cfg( 0.0f, false, true, false, false );
        CHECK( t, !bridge.step( ok_cfg, empty, -1, -1, sentinel ).ok() );
        CHECK( t, bridge.faulted() );
        CHECK( t, bridge.last_sat_flag() != 0u );
        CHECK_EQ( t, sentinel.t0.spike_count, 777u );
        CHECK_EQ( t, sentinel.t1.spike_count, 888u );

        // Subsequent step stays fail-closed without advancing Tier 0 tick_count.
        const uint64_t ticks_after_fault = t0.tick_count();
        CHECK( t, !bridge.step( ok_cfg, empty, -1, -1, sentinel ).ok() );
        CHECK_EQ( t, t0.tick_count(), ticks_after_fault );
    }

    void test_ion_drift_fail_closed( TestRun& t )
    {
        biocore::CpuNeonFp64Backend t0;
        CHECK( t, t0.init( make_t0_cfg() ).ok() );
        biocore::AdexTier1Topology topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( kTestT1Neurons, kTestT1Fanout, 320.0f, topo ) );
        biocore::AdexTier1Backend t1( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, t1.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt05Ms ), topo ).ok() );

        const biocore::HybridBridgeConfig bcfg {};
        biocore::HybridBridge bridge;
        CHECK( t, bridge.init_cpu( bcfg, t0, t1 ).ok() );

        // Perturb Tier 0 ion pool so ion_drift_max > 1e-9 -> bridge must fail closed without mutating out_metrics.
        t0.debug_perturb_ion( 0u, 0u, 1.0e-3 );
        biocore::HybridStepMetrics sentinel {};
        sentinel.t0.spike_count = 333u;
        sentinel.t1.spike_count = 444u;
        const biocore::SensorySpikeBatch empty {};
        const biocore::HybridStepConfig ok_cfg = make_step_cfg( 0.0f, false, true, false, false );
        CHECK( t, !bridge.step( ok_cfg, empty, -1, -1, sentinel ).ok() );
        CHECK( t, bridge.faulted() );
        CHECK( t, bridge.last_ion_drift_max() > bcfg.max_ion_drift );
        CHECK_EQ( t, sentinel.t0.spike_count, 333u );
        CHECK_EQ( t, sentinel.t1.spike_count, 444u );
    }
    struct Dt10SubstepCase
    {
        bool plast_38 = false;
        bool quant_38 = false;
        bool write_38 = true;
        float da_38 = 0.25f;
        bool plast_39 = false;
        bool write_39 = true;
        float da_39 = 0.25f;
        bool expect_up = true;
    };

    biocore::HybridStepConfig make_dt10_substep_cfg( const Dt10SubstepCase& tc, const uint32_t step )
    {
        if ( step == 38u )
        {
            biocore::HybridStepConfig scfg = make_step_cfg( tc.da_38, tc.write_38, true, false, tc.plast_38 );
            scfg.force_t1_quantize = tc.quant_38;
            return scfg;
        }
        if ( step == 39u )
        {
            return make_step_cfg( tc.da_39, tc.write_39, true, false, tc.plast_39 );
        }
        return make_step_cfg( 0.25f, true, true, false, false );
    }

    void run_dt10_substep_case( TestRun& t, const Dt10SubstepCase& tc )
    {
        biocore::CpuNeonFp64Backend t0;
        CHECK( t, t0.init( make_t0_cfg() ).ok() );
        biocore::AdexTier1Topology topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( kTestT1Neurons, kTestT1Fanout, 600.0f, topo ) );
        biocore::AdexTier1Backend t1( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, t1.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt10Ms ), topo ).ok() );

        biocore::HybridBridgeConfig bcfg {};
        bcfg.t1_dt_ms = biocore::kAdexDt10Ms;
        biocore::HybridBridge bridge;
        CHECK( t, bridge.init_cpu( bcfg, t0, t1 ).ok() );

        biocore::AdexTier1StateSnapshot snap_before {};
        CHECK( t, t1.read_snapshot( snap_before ).ok() );
        const biocore::SensorySpikeBatch empty {};
        for ( uint32_t s = 0u; s < 40u; ++s )
        {
            const biocore::HybridStepConfig scfg = make_dt10_substep_cfg( tc, s );
            biocore::HybridStepMetrics m {};
            CHECK( t, bridge.step( scfg, empty, -1, -1, m ).ok() );
        }
        biocore::AdexTier1StateSnapshot snap_after {};
        CHECK( t, t1.read_snapshot( snap_after ).ok() );
        std::size_t w_up = 0u;
        std::size_t w_down = 0u;
        for ( std::size_t e = 0u; e < snap_before.shadow_w.size(); ++e )
        {
            w_up += ( snap_after.shadow_w[e] > snap_before.shadow_w[e] ) ? 1u : 0u;
            w_down += ( snap_after.shadow_w[e] < snap_before.shadow_w[e] ) ? 1u : 0u;
        }
        CHECK( t, tc.expect_up ? ( w_up > 0u ) : ( w_up == 0u ) );
        CHECK_EQ( t, w_down, 0u );
    }

    void test_dt10_substep_plasticity_and_replay_gate( TestRun& t )
    {
        // All 3 Opus substep-change scenarios preserve positive plasticity requested on substep 38.
        run_dt10_substep_case( t, Dt10SubstepCase{ true, false, true, 0.25f, false, true, 0.0f, true } );
        run_dt10_substep_case( t, Dt10SubstepCase{ true, false, true, 0.25f, false, false, 0.25f, true } );
        run_dt10_substep_case( t, Dt10SubstepCase{ true, false, true, 0.25f, false, true, -0.25f, true } );
        // force_t1_quantize-only on substep 38 also latches DA without tearing against substep 39.
        run_dt10_substep_case( t, Dt10SubstepCase{ false, true, true, 0.25f, false, false, -0.25f, true } );
        // Dual plasticity (+0.25 on 38, -0.25 on 39) averages symmetrically to net 0.0.
        run_dt10_substep_case( t, Dt10SubstepCase{ true, false, true, 0.25f, true, true, -0.25f, false } );
        // write_gate OR-accumulation preserves substep 38 write_gate=true when substep 39 sets false.
        run_dt10_substep_case( t, Dt10SubstepCase{ false, false, true, 0.0f, true, false, 0.25f, true } );

        // Verify replay_gate OR-accumulation across dt_T1=1.0 ms window alters Tier 1 membrane voltage.
        biocore::AdexTier1Topology topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( kTestT1Neurons, kTestT1Fanout, 320.0f, topo ) );
        biocore::CpuNeonFp64Backend t0_a;
        biocore::CpuNeonFp64Backend t0_b;
        CHECK( t, t0_a.init( make_t0_cfg() ).ok() );
        CHECK( t, t0_b.init( make_t0_cfg() ).ok() );
        biocore::AdexTier1Backend t1_a( biocore::AdexBackendKind::CpuFp32 );
        biocore::AdexTier1Backend t1_b( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, t1_a.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt10Ms ), topo ).ok() );
        CHECK( t, t1_b.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt10Ms ), topo ).ok() );

        biocore::HybridBridgeConfig bcfg {};
        bcfg.t1_dt_ms = biocore::kAdexDt10Ms;
        biocore::HybridBridge br_a;
        biocore::HybridBridge br_b;
        CHECK( t, br_a.init_cpu( bcfg, t0_a, t1_a ).ok() );
        CHECK( t, br_b.init_cpu( bcfg, t0_b, t1_b ).ok() );
        const biocore::SensorySpikeBatch empty {};
        for ( uint32_t s = 0u; s < 2u; ++s )
        {
            biocore::HybridStepMetrics ma {};
            biocore::HybridStepMetrics mb {};
            CHECK( t, br_a.step( make_step_cfg( 0.0f, false, true, false, false ), empty, -1, -1, ma ).ok() );
            CHECK( t, br_b.step( make_step_cfg( 0.0f, false, true, ( s == 0u ), false ), empty, -1, -1, mb ).ok() );
        }
        biocore::AdexTier1StateSnapshot sa {};
        biocore::AdexTier1StateSnapshot sb {};
        CHECK( t, t1_a.read_snapshot( sa ).ok() );
        CHECK( t, t1_b.read_snapshot( sb ).ok() );
        CHECK( t, sa.v != sb.v );
    }

    void test_reinit_invalidates_bridge( TestRun& t )
    {
        biocore::CpuNeonFp64Backend t0;
        CHECK( t, t0.init( make_t0_cfg() ).ok() );
        biocore::AdexTier1Topology topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( kTestT1Neurons, kTestT1Fanout, 320.0f, topo ) );
        biocore::AdexTier1Backend t1( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, t1.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt05Ms ), topo ).ok() );

        const biocore::HybridBridgeConfig bcfg {};
        biocore::HybridBridge bridge;
        CHECK( t, bridge.init_cpu( bcfg, t0, t1 ).ok() );

        // Reset + re-init Tier 0 with a shallower delay ring (min_delay=2 -> depth=32 vs 512).
        t0.reset();
        biocore::BioBackendInitConfig small_ring_cfg = make_t0_cfg();
        small_ring_cfg.min_axonal_delay_ticks = 2u;
        CHECK( t, t0.init( small_ring_cfg ).ok() );

        biocore::HybridStepMetrics sentinel {};
        sentinel.t0.spike_count = 111u;
        const biocore::SensorySpikeBatch empty {};
        CHECK( t, !bridge.step( make_step_cfg( 0.0f, false, true, false, false ), empty, -1, -1, sentinel ).ok() );
        CHECK( t, bridge.faulted() );
        CHECK_EQ( t, sentinel.t0.spike_count, 111u );

        // Re-bind cleanly, then same-config T0 re-init -> isolates t0_init_gen_ check.
        t0.reset();
        CHECK( t, t0.init( make_t0_cfg() ).ok() );
        CHECK( t, bridge.init_cpu( bcfg, t0, t1 ).ok() );
        t0.reset();
        CHECK( t, t0.init( make_t0_cfg() ).ok() );
        CHECK( t, !bridge.step( make_step_cfg( 0.0f, false, true, false, false ), empty, -1, -1, sentinel ).ok() );
        CHECK( t, bridge.faulted() );
        CHECK_EQ( t, sentinel.t0.spike_count, 111u );

        // Re-bind cleanly, then re-init Tier 1 -> must also fail closed.
        CHECK( t, bridge.init_cpu( bcfg, t0, t1 ).ok() );
        CHECK( t, t1.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt05Ms ), topo ).ok() );
        CHECK( t, !bridge.step( make_step_cfg( 0.0f, false, true, false, false ), empty, -1, -1, sentinel ).ok() );
        CHECK( t, bridge.faulted() );
        CHECK_EQ( t, sentinel.t0.spike_count, 111u );
    }

    void test_nan_da_and_t0_nan_fail_closed( TestRun& t )
    {
        biocore::CpuNeonFp64Backend t0;
        CHECK( t, t0.init( make_t0_cfg() ).ok() );
        biocore::AdexTier1Topology topo {};
        CHECK( t, biocore::build_balanced_kwta_topology( kTestT1Neurons, kTestT1Fanout, 320.0f, topo ) );
        biocore::AdexTier1Backend t1( biocore::AdexBackendKind::CpuFp32 );
        CHECK( t, t1.init( make_t1_cfg( kTestT1Neurons, biocore::kAdexDt05Ms ), topo ).ok() );

        const biocore::HybridBridgeConfig bcfg {};
        biocore::HybridBridge bridge;
        CHECK( t, bridge.init_cpu( bcfg, t0, t1 ).ok() );

        biocore::HybridStepMetrics sentinel {};
        sentinel.t0.spike_count = 555u;
        const biocore::SensorySpikeBatch empty {};
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        CHECK( t, !bridge.step( make_step_cfg( qnan, false, true, false, false ), empty, -1, -1, sentinel ).ok() );
        CHECK( t, !bridge.faulted() );
        CHECK_EQ( t, sentinel.t0.spike_count, 555u );

        t0.debug_set_vm( 0u, static_cast<double>( qnan ) );
        CHECK( t, !bridge.step( make_step_cfg( 0.0f, false, true, false, false ), empty, -1, -1, sentinel ).ok() );
        CHECK( t, bridge.faulted() );
        CHECK_EQ( t, sentinel.t0.spike_count, 555u );
    }
}  // namespace

void test_hybrid_bridge( TestRun& t )
{
    test_init_validation( t );
    test_bidirectional_and_bg_isolation( t );
    test_dt10_cadence( t );
    test_bg_t0_to_t1_isolation( t );
    test_bg_t1_to_t0_isolation( t );
    test_fail_closed_and_no_error_mutation( t );
    test_ion_drift_fail_closed( t );
    test_dt10_substep_plasticity_and_replay_gate( t );
    test_reinit_invalidates_bridge( t );
    test_nan_da_and_t0_nan_fail_closed( t );
}
