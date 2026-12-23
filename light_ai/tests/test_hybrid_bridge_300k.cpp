// SPDX-License-Identifier: MIT
// tests/test_hybrid_bridge_300k.cpp -- Unit tests for 300K modular HybridBridge (PR-W7-03).
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "biocore/area_registry.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/hybrid_bridge.hpp"
#include "biocore/modular_cortex_scale.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    constexpr uint16_t kTestT0Neurons = 256u;
    constexpr uint16_t kTestT0Comps = 1280u;
    constexpr uint16_t kTestT0Synapses = 10240u;
    constexpr uint16_t kTestT0MinDelay = 10u;
    constexpr uint32_t kTestColNeurons = 64u;
    constexpr uint32_t kTestFanout = 4u;

    biocore::BioBackendInitConfig make_t0_cfg() noexcept
    {
        biocore::BioBackendInitConfig cfg {};
        cfg.active_neurons = kTestT0Neurons;
        cfg.active_compartments = kTestT0Comps;
        cfg.active_synapses = kTestT0Synapses;
        cfg.min_axonal_delay_ticks = kTestT0MinDelay;
        return cfg;
    }

    biocore::HybridStepConfig make_step_cfg( const float da ) noexcept
    {
        biocore::HybridStepConfig cfg {};
        cfg.t0_cfg.dt_ms = 0.05;
        cfg.t0_cfg.fused_k = 10u;
        cfg.t0_cfg.da_delta = da;
        cfg.t0_cfg.da_stdp_gate = 1u;
        cfg.t0_cfg.run_slow_stdp = 0u;
        cfg.recall_gate = true;
        return cfg;
    }

    bool init_compact_16col_registry_and_engine( const float dt_ms,
                                                 biocore::AreaRegistry& out_reg,
                                                 biocore::ModularCortexEngine& out_engine )
    {
        std::array<biocore::AreaSpec, biocore::kAreaRegistryCount> specs = biocore::make_profile_a1_specs();
        for ( uint32_t c = 0u; c < biocore::kAreaRegistryCount; ++c )
        {
            specs[c].n_neurons = kTestColNeurons;
            specs[c].n_exc = 52u;
            specs[c].n_inh = 12u;
            specs[c].nvme_blocks = 1u;
            specs[c].extra_hot_bytes = 0uLL;
        }
        const Status reg_st = out_reg.init_custom( specs, kTestFanout, 16u, 4u );
        if ( !reg_st.ok() )
        {
            return false;
        }
        biocore::ModularCortexConfig mcfg = out_reg.to_modular_config( biocore::PlasticityStorageMode::Disabled );
        mcfg.dt_ms = dt_ms;
        mcfg.compact_weight_scale_pa = 4.0f;

        std::vector<biocore::AdexTier1Topology> topos( biocore::kAreaRegistryCount );
        for ( uint32_t c = 0u; c < biocore::kAreaRegistryCount; ++c )
        {
            if ( !biocore::build_balanced_kwta_topology( kTestColNeurons, kTestFanout, 0.0f, topos[c] ) )
            {
                return false;
            }
        }
        const uint32_t total_n = biocore::kAreaRegistryCount * kTestColNeurons;
        const std::vector<uint32_t> ec_row_ptr( static_cast<std::size_t>( total_n ) + 1u, 0u );
        const std::vector<uint64_t> ec_entries;
        const Status eng_st = out_engine.init( mcfg, topos, ec_row_ptr, ec_entries, nullptr );
        return eng_st.ok();
    }

    void test_descriptor_profile_a1_and_fail_closed( TestRun& t )
    {
        const biocore::AreaRegistry uninit_reg;
        biocore::ModularSlabDescriptor sentinel {};
        sentinel.num_columns = 7u;
        sentinel.total_neurons = 777u;
        CHECK( t, !biocore::make_modular_slab_descriptor( uninit_reg, sentinel ).ok() );
        CHECK_EQ( t, sentinel.num_columns, 7u );
        CHECK_EQ( t, sentinel.total_neurons, 777u );

        biocore::AreaRegistry reg_a1;
        CHECK( t, reg_a1.init_profile_a1().ok() );
        biocore::ModularSlabDescriptor desc {};
        CHECK( t, biocore::make_modular_slab_descriptor( reg_a1, desc ).ok() );
        CHECK_EQ( t, desc.num_columns, biocore::kAreaRegistryCount );
        CHECK_EQ( t, desc.total_neurons, biocore::kHybridMaxModularNeurons );
        CHECK( t, biocore::validate_modular_slab_descriptor( desc ).ok() );

        uint32_t expected_off = 0u;
        for ( uint32_t c = 0u; c < desc.num_columns; ++c )
        {
            CHECK_EQ( t, desc.col_offsets[c], expected_off );
            CHECK( t, desc.col_neurons[c] > 0u );
            CHECK( t, desc.t0_slice_begin[c] < desc.t0_slice_end[c] );
            CHECK( t, desc.t0_slice_end[c] <= biocore::kHybridT0CorticalCount );
            expected_off += desc.col_neurons[c];
        }
        CHECK_EQ( t, expected_off, biocore::kHybridMaxModularNeurons );

        // Fail-closed: BG slice [208, 256) write attempt rejected.
        biocore::ModularSlabDescriptor bad_bg = desc;
        bad_bg.t0_slice_end[0] = static_cast<uint16_t>( biocore::kHybridT0CorticalCount + 1u );
        CHECK( t, !biocore::validate_modular_slab_descriptor( bad_bg ).ok() );

        // Fail-closed: > 300K neurons rejected.
        biocore::ModularSlabDescriptor bad_300k = desc;
        bad_300k.col_neurons[15] += 1u;
        bad_300k.total_neurons += 1u;
        CHECK( t, !biocore::validate_modular_slab_descriptor( bad_300k ).ok() );

        // Fail-closed: empty slice rejected.
        biocore::ModularSlabDescriptor bad_empty = desc;
        bad_empty.t0_slice_end[3] = bad_empty.t0_slice_begin[3];
        CHECK( t, !biocore::validate_modular_slab_descriptor( bad_empty ).ok() );

        // Fail-closed: non-contiguous column offset rejected.
        biocore::ModularSlabDescriptor bad_off = desc;
        bad_off.col_offsets[1] += 1u;
        CHECK( t, !biocore::validate_modular_slab_descriptor( bad_off ).ok() );
    }

    void test_cpu_modular_closed_loop_and_bg_isolation( TestRun& t )
    {
        biocore::CpuNeonFp64Backend t0;
        CHECK( t, t0.init( make_t0_cfg() ).ok() );

        biocore::AreaRegistry reg;
        biocore::ModularCortexEngine modular;
        CHECK( t, init_compact_16col_registry_and_engine( biocore::kAdexDt05Ms, reg, modular ) );

        biocore::HybridBridge bridge;
        biocore::HybridBridgeConfig bcfg {};
        bcfg.t1_dt_ms = biocore::kAdexDt05Ms;
        bcfg.t0_to_t1_gain_pa = 64.0f;
        bcfg.t1_to_t0_gain_na = 0.05f;
        bcfg.t1_to_t0_max_na = 1.5f;

        // Mismatched dt_ms rejected.
        biocore::HybridBridgeConfig bad_dt = bcfg;
        bad_dt.t1_dt_ms = biocore::kAdexDt10Ms;
        CHECK( t, !bridge.init_cpu_modular( bad_dt, t0, modular, reg ).ok() );
        CHECK( t, !bridge.initialized() );

        CHECK( t, bridge.init_cpu_modular( bcfg, t0, modular, reg ).ok() );
        CHECK( t, bridge.initialized() );
        CHECK( t, !bridge.faulted() );
        CHECK( t, bridge.mode() == biocore::HybridMode::CpuModular );
        CHECK_EQ( t, bridge.modular_descriptor().total_neurons, biocore::kAreaRegistryCount * kTestColNeurons );

        // Drive cortical Tier 0 neurons and inject strong current into modular col 0 to guarantee spikes.
        const std::array<uint16_t, 8> stim_idx = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
        const std::array<float, 8> stim_cur = { 1.5f, 1.5f, 1.5f, 1.5f, 1.5f, 1.5f, 1.5f, 1.5f };
        biocore::SensorySpikeBatch batch {};
        batch.neuron_indices = stim_idx.data();
        batch.neuron_count = stim_idx.size();
        batch.input_currents_na = stim_cur.data();
        batch.current_count = stim_cur.size();

        uint32_t total_mod_spikes = 0u;
        bool fb_nonzero = false;
        const biocore::HybridStepConfig scfg = make_step_cfg( 0.25f );
        for ( uint32_t step = 0u; step < 12u; ++step )
        {
            for ( uint32_t n = 0u; n < 16u; ++n )
            {
                CHECK( t, modular.inject_column_current_pa( 0u, n, 1500.0f ).ok() );
            }
            biocore::HybridStepMetrics m {};
            CHECK( t, bridge.step( scfg, batch, -1, -1, m ).ok() );
            CHECK( t, m.t1_stepped );
            CHECK_EQ( t, m.t0_ticks_bridged, 10u );
            CHECK_EQ( t, m.t1.sat_flag, 0u );
            CHECK( t, m.t0.ion_drift_max <= bcfg.max_ion_drift );
            total_mod_spikes += m.modular.total_spikes;
            for ( const float fb : bridge.last_t1_to_t0_feedback_na() )
            {
                CHECK( t, std::isfinite( fb ) );
                CHECK( t, ( fb >= 0.0f ) && ( fb <= bcfg.t1_to_t0_max_na ) );
                if ( fb > 0.0f )
                {
                    fb_nonzero = true;
                }
            }
        }
        CHECK( t, total_mod_spikes > 0u );
        CHECK( t, fb_nonzero );
        CHECK_EQ( t, bridge.last_t1_to_t0_feedback_na().size(), static_cast<std::size_t>( biocore::kHybridT0CorticalCount ) );
    }

    void test_cpu_modular_forward_synaptic_no_latching( TestRun& t )
    {
        biocore::CpuNeonFp64Backend t0;
        CHECK( t, t0.init( make_t0_cfg() ).ok() );

        biocore::AreaRegistry reg;
        biocore::ModularCortexEngine modular;
        CHECK( t, init_compact_16col_registry_and_engine( biocore::kAdexDt05Ms, reg, modular ) );

        biocore::HybridBridge bridge;
        biocore::HybridBridgeConfig bcfg {};
        bcfg.t1_dt_ms = biocore::kAdexDt05Ms;
        bcfg.t0_to_t1_gain_pa = 250.0f;
        bcfg.t1_to_t0_gain_na = 0.0f;
        bcfg.t1_to_t0_max_na = 0.0f;
        CHECK( t, bridge.init_cpu_modular( bcfg, t0, modular, reg ).ok() );

        // Set a sub-threshold DC bias on col 0 so col 0 stays silent without T0 spikes,
        // yet crosses threshold when T0->modular transient synaptic pulses arrive.
        for ( uint32_t n = 0u; n < kTestColNeurons; ++n )
        {
            CHECK( t, modular.inject_column_current_pa( 0u, n, 170.0f ).ok() );
        }
        const biocore::SensorySpikeBatch empty_batch {};
        const biocore::HybridStepConfig scfg = make_step_cfg( 0.0f );
        uint32_t baseline_mod_spikes = 0u;
        for ( uint32_t step = 0u; step < 80u; ++step )
        {
            biocore::HybridStepMetrics m {};
            CHECK( t, bridge.step( scfg, empty_batch, -1, -1, m ).ok() );
            baseline_mod_spikes += m.modular.total_spikes;
        }
        CHECK_EQ( t, baseline_mod_spikes, 0u );

        // Drive cortical Tier 0 neurons (0..12) to trigger forward synaptic injection into col 0.
        const std::array<uint16_t, 13> stim_idx = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u };
        const std::array<float, 13> stim_cur = {
            14.0f, 14.0f, 14.0f, 14.0f, 14.0f, 14.0f, 14.0f, 14.0f, 14.0f, 14.0f, 14.0f, 14.0f, 14.0f
        };
        biocore::SensorySpikeBatch stim_batch {};
        stim_batch.neuron_indices = stim_idx.data();
        stim_batch.neuron_count = stim_idx.size();
        stim_batch.input_currents_na = stim_cur.data();
        stim_batch.current_count = stim_cur.size();

        uint32_t active_mod_spikes = 0u;
        for ( uint32_t step = 0u; step < 120u; ++step )
        {
            biocore::HybridStepMetrics m {};
            CHECK( t, bridge.step( scfg, stim_batch, -1, -1, m ).ok() );
            active_mod_spikes += m.modular.total_spikes;
        }
        CHECK( t, active_mod_spikes > 0u );

        // Stop T0 stimulation; modular synaptic current must decay rather than latching as DC i_ext.
        uint32_t tail_mod_spikes = 0u;
        for ( uint32_t step = 0u; step < 60u; ++step )
        {
            biocore::HybridStepMetrics m {};
            CHECK( t, bridge.step( scfg, empty_batch, -1, -1, m ).ok() );
            if ( step >= 30u )
            {
                tail_mod_spikes += m.modular.total_spikes;
            }
        }
        CHECK_EQ( t, tail_mod_spikes, 0u );
    }

    void test_cpu_modular_bg_slice_isolation( TestRun& t )
    {
        biocore::CpuNeonFp64Backend t0;
        CHECK( t, t0.init( make_t0_cfg() ).ok() );

        biocore::AreaRegistry reg;
        biocore::ModularCortexEngine modular;
        CHECK( t, init_compact_16col_registry_and_engine( biocore::kAdexDt05Ms, reg, modular ) );

        biocore::HybridBridge bridge;
        biocore::HybridBridgeConfig bcfg {};
        bcfg.t1_dt_ms = biocore::kAdexDt05Ms;
        bcfg.t0_to_t1_gain_pa = 250.0f;
        bcfg.t1_to_t0_gain_na = 0.05f;
        bcfg.t1_to_t0_max_na = 1.5f;
        CHECK( t, bridge.init_cpu_modular( bcfg, t0, modular, reg ).ok() );

        // Drive ONLY BG slice [208, 256) in Tier 0; cortical [0, 208) remains silent.
        const std::array<uint16_t, 8> bg_idx = { 208u, 209u, 210u, 211u, 212u, 213u, 214u, 215u };
        const std::array<float, 8> bg_cur = { 16.0f, 16.0f, 16.0f, 16.0f, 16.0f, 16.0f, 16.0f, 16.0f };
        biocore::SensorySpikeBatch bg_batch {};
        bg_batch.neuron_indices = bg_idx.data();
        bg_batch.neuron_count = bg_idx.size();
        bg_batch.input_currents_na = bg_cur.data();
        bg_batch.current_count = bg_cur.size();

        const biocore::HybridStepConfig scfg = make_step_cfg( 0.0f );
        uint32_t t0_spikes = 0u;
        uint32_t mod_spikes = 0u;
        for ( uint32_t step = 0u; step < 20u; ++step )
        {
            biocore::HybridStepMetrics m {};
            CHECK( t, bridge.step( scfg, bg_batch, -1, -1, m ).ok() );
            t0_spikes += m.t0.spike_count;
            mod_spikes += m.modular.total_spikes;
        }
        CHECK( t, t0_spikes > 0u );
        CHECK_EQ( t, mod_spikes, 0u );
        for ( const float fb : bridge.last_t1_to_t0_feedback_na() )
        {
            CHECK_EQ( t, fb, 0.0f );
        }
    }

    void test_cpu_modular_cadence_and_reset_invalidation( TestRun& t )
    {
        biocore::CpuNeonFp64Backend t0;
        CHECK( t, t0.init( make_t0_cfg() ).ok() );

        biocore::AreaRegistry reg;
        biocore::ModularCortexEngine modular;
        CHECK( t, init_compact_16col_registry_and_engine( biocore::kAdexDt10Ms, reg, modular ) );

        biocore::HybridBridge bridge;
        biocore::HybridBridgeConfig bcfg {};
        bcfg.t1_dt_ms = biocore::kAdexDt10Ms;
        CHECK( t, bridge.init_cpu_modular( bcfg, t0, modular, reg ).ok() );
        CHECK_EQ( t, bridge.t0_steps_per_t1(), 2u );

        const biocore::SensorySpikeBatch empty_batch {};
        const biocore::HybridStepConfig scfg = make_step_cfg( 0.0f );

        // Step 1 of 2: Tier 0 steps, modular does not step yet.
        biocore::HybridStepMetrics m1 {};
        CHECK( t, bridge.step( scfg, empty_batch, -1, -1, m1 ).ok() );
        CHECK( t, !m1.t1_stepped );

        // Step 2 of 2: modular steps and bridges 20 ticks.
        biocore::HybridStepMetrics m2 {};
        CHECK( t, bridge.step( scfg, empty_batch, -1, -1, m2 ).ok() );
        CHECK( t, m2.t1_stepped );
        CHECK_EQ( t, m2.t0_ticks_bridged, 20u );

        // Resetting modular engine invalidates bridge fail-closed without mutating out_metrics.
        const uint64_t gen_before = modular.init_generation();
        modular.reset();
        CHECK( t, modular.init_generation() > gen_before );

        biocore::HybridStepMetrics sentinel {};
        sentinel.t0_ticks_bridged = 999u;
        sentinel.t1_stepped = true;
        CHECK( t, !bridge.step( scfg, empty_batch, -1, -1, sentinel ).ok() );
        CHECK( t, bridge.faulted() );
        CHECK_EQ( t, sentinel.t0_ticks_bridged, 999u );
        CHECK( t, sentinel.t1_stepped );
    }

    void test_cpu_modular_reinit_t0_reset_and_geometry_mismatch( TestRun& t )
    {
        biocore::CpuNeonFp64Backend t0;
        CHECK( t, t0.init( make_t0_cfg() ).ok() );

        biocore::AreaRegistry reg;
        biocore::ModularCortexEngine modular;
        CHECK( t, init_compact_16col_registry_and_engine( biocore::kAdexDt05Ms, reg, modular ) );

        // Build a registry with mismatched column neuron count (col 0 = 80 instead of 64).
        std::array<biocore::AreaSpec, biocore::kAreaRegistryCount> bad_specs = biocore::make_profile_a1_specs();
        for ( uint32_t c = 0u; c < biocore::kAreaRegistryCount; ++c )
        {
            bad_specs[c].n_neurons = ( c == 0u ) ? ( kTestColNeurons + 16u ) : kTestColNeurons;
            bad_specs[c].n_exc = ( c == 0u ) ? 64u : 52u;
            bad_specs[c].n_inh = ( c == 0u ) ? 16u : 12u;
            bad_specs[c].nvme_blocks = 1u;
            bad_specs[c].extra_hot_bytes = 0uLL;
        }
        biocore::AreaRegistry bad_reg;
        CHECK( t, bad_reg.init_custom( bad_specs, kTestFanout, 16u, 4u ).ok() );

        biocore::HybridBridge bridge;
        biocore::HybridBridgeConfig bcfg {};
        bcfg.t1_dt_ms = biocore::kAdexDt05Ms;
        CHECK( t, bridge.init_cpu_modular( bcfg, t0, modular, reg ).ok() );

        // Failed re-init with mismatched column geometry must leave existing bridge intact.
        CHECK( t, !bridge.init_cpu_modular( bcfg, t0, modular, bad_reg ).ok() );
        CHECK( t, bridge.initialized() );
        CHECK( t, !bridge.faulted() );

        const biocore::SensorySpikeBatch empty_batch {};
        const biocore::HybridStepConfig scfg = make_step_cfg( 0.0f );
        biocore::HybridStepMetrics m_ok {};
        CHECK( t, bridge.step( scfg, empty_batch, -1, -1, m_ok ).ok() );
        CHECK( t, m_ok.t1_stepped );

        // Re-initializing modular engine invalidates bridge fail-closed.
        biocore::AreaRegistry reg2;
        CHECK( t, init_compact_16col_registry_and_engine( biocore::kAdexDt05Ms, reg2, modular ) );
        biocore::HybridStepMetrics sentinel {};
        sentinel.t0_ticks_bridged = 555u;
        CHECK( t, !bridge.step( scfg, empty_batch, -1, -1, sentinel ).ok() );
        CHECK( t, bridge.faulted() );
        CHECK_EQ( t, sentinel.t0_ticks_bridged, 555u );

        // Re-bind and verify t0.reset() also invalidates bridge fail-closed.
        CHECK( t, bridge.init_cpu_modular( bcfg, t0, modular, reg2 ).ok() );
        CHECK( t, !bridge.faulted() );
        t0.reset();
        CHECK( t, !bridge.step( scfg, empty_batch, -1, -1, sentinel ).ok() );
        CHECK( t, bridge.faulted() );
        CHECK_EQ( t, sentinel.t0_ticks_bridged, 555u );
    }
}  // namespace

void test_hybrid_bridge_300k( TestRun& t )
{
    test_descriptor_profile_a1_and_fail_closed( t );
    test_cpu_modular_closed_loop_and_bg_isolation( t );
    test_cpu_modular_forward_synaptic_no_latching( t );
    test_cpu_modular_bg_slice_isolation( t );
    test_cpu_modular_cadence_and_reset_invalidation( t );
    test_cpu_modular_reinit_t0_reset_and_geometry_mismatch( t );
}
