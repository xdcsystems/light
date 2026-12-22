// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "biocore/modular_cortex_scale.hpp"
#include "check.hpp"
#include "suite_runner.hpp"
#include "suites.hpp"

namespace
{
    biocore::AdexTier1Topology make_chain_topology( uint32_t n_neurons, float weight_pa,
                                                    bool is_inh )
    {
        biocore::AdexTier1Topology topo{};
        topo.n_neurons = n_neurons;
        topo.csr_row_ptr.resize( static_cast<size_t>( n_neurons ) + 1u, 0u );
        topo.i_ext.assign( n_neurons, 0.0f );
        uint32_t edge_cursor = 0u;
        for ( uint32_t i = 0u; i < n_neurons; ++i )
        {
            topo.csr_row_ptr[ i ] = edge_cursor;
            if ( ( i + 1u ) < n_neurons )
            {
                topo.csr_syn_packed.push_back( biocore::pack_adex_synapse(
                    static_cast<uint16_t>( i + 1u ), weight_pa, is_inh, biocore::kAdexMaxWeightPa ) );
                topo.shadow_w.push_back( weight_pa );
                ++edge_cursor;
            }
        }
        topo.csr_row_ptr[ n_neurons ] = edge_cursor;
        return topo;
    }

    void check_300k_budget_tables( TestRun& t )
    {
        biocore::ModularCortexConfig cfg{};
        cfg.profile = biocore::CortexScaleProfile::CoolPi4GbCompact;
        cfg.num_columns = 5u;
        cfg.neurons_per_col = 60000u;
        cfg.fanout_per_neuron = 2000u;
        cfg.ec_modules = 30000u;
        cfg.ec_fanout = 400u;

        // 1. bin_1b + u16_col (1.1919 GiB)
        cfg.syn_format = biocore::SynapseStorageFormat::Bin1bU16Col;
        cfg.plasticity_mode = biocore::PlasticityStorageMode::Disabled;
        biocore::ModularCortexMemoryBudget b_bin{};
        CHECK( t, biocore::validate_modular_cortex_config( cfg, nullptr, b_bin ).ok() );
        CHECK( t, b_bin.total_neurons == 300000uLL );
        CHECK( t, b_bin.total_edges == 600000000uLL );
        CHECK( t, b_bin.per_col_hot_bytes == 720000uLL );
        CHECK( t, b_bin.per_col_hot_bytes <= biocore::kSoaMaxHotL2Bytes );
        CHECK( t, b_bin.ec_index_bytes == 96000000uLL );
        CHECK( t, b_bin.total_cortex_bytes == 1279800020uLL );
        CHECK( t, b_bin.total_cortex_bytes <= biocore::kCoolPiConservativeCortexCapBytes );

        // 2. INT4 + u16_col (1.4015 GiB)
        cfg.syn_format = biocore::SynapseStorageFormat::Int4U16Col;
        biocore::ModularCortexMemoryBudget b_int4{};
        CHECK( t, biocore::validate_modular_cortex_config( cfg, nullptr, b_int4 ).ok() );
        CHECK( t, b_int4.total_cortex_bytes == 1504800020uLL );
        CHECK( t, b_int4.total_cortex_bytes <= biocore::kCoolPiConservativeCortexCapBytes );

        // 3. INT4 + NVMe dirty-module paging (+4.58 MiB ping-pong, still <= 1.56 GiB)
        cfg.plasticity_mode = biocore::PlasticityStorageMode::NvmeDirtyModulePaging;
        biocore::ModularCortexMemoryBudget b_paged{};
        CHECK( t, biocore::validate_modular_cortex_config( cfg, nullptr, b_paged ).ok() );
        CHECK( t, b_paged.dirty_ping_pong_bytes == biocore::kDirtyModulePingPongBytes );
        CHECK( t, b_paged.total_cortex_bytes == 1509600020uLL );
    }

    void check_fail_closed_compact( TestRun& t )
    {
        // INT8 300K (1.68 GiB) MUST fail closed on CoolPi 4 GB without mutating out_budget.
        biocore::ModularCortexConfig cfg{};
        cfg.profile = biocore::CortexScaleProfile::CoolPi4GbCompact;
        cfg.syn_format = biocore::SynapseStorageFormat::Int8U16Col;
        cfg.plasticity_mode = biocore::PlasticityStorageMode::Disabled;
        cfg.num_columns = 5u;
        cfg.neurons_per_col = 60000u;
        cfg.fanout_per_neuron = 2000u;

        biocore::ModularCortexMemoryBudget raw_i8{};
        CHECK( t, biocore::compute_modular_cortex_budget( cfg, raw_i8 ).ok() );
        CHECK( t, raw_i8.total_cortex_bytes == 1804800020uLL );

        biocore::ModularCortexMemoryBudget sentinel{};
        sentinel.total_cortex_bytes = 42uLL;
        const Status st_i8 = biocore::validate_modular_cortex_config( cfg, nullptr, sentinel );
        CHECK( t, st_i8.code() == Errc::NoMemory );
        CHECK( t, sentinel.total_cortex_bytes == 42uLL );

        // CoolPi max u16 scaling in Bin1bU16Col: 5 x 65,535 = 327,675 N (W_hot = 786,420 B <= 768 KiB).
        cfg.syn_format = biocore::SynapseStorageFormat::Bin1bU16Col;
        cfg.neurons_per_col = 65535u;
        biocore::ModularCortexMemoryBudget b_max{};
        CHECK( t, biocore::validate_modular_cortex_config( cfg, nullptr, b_max ).ok() );
        CHECK( t, b_max.total_neurons == 327675uLL );
        CHECK( t, b_max.per_col_hot_bytes == 786420uLL );
        CHECK( t, b_max.per_col_hot_bytes <= biocore::kSoaMaxHotL2Bytes );
        CHECK( t, b_max.total_cortex_bytes <= biocore::kCoolPiConservativeCortexCapBytes );
    }

    void check_runtime_memory_and_bounds( TestRun& t )
    {
        biocore::ModularCortexConfig cfg{};
        cfg.profile = biocore::CortexScaleProfile::CoolPi4GbCompact;
        cfg.syn_format = biocore::SynapseStorageFormat::Int4U16Col;
        cfg.plasticity_mode = biocore::PlasticityStorageMode::Disabled;
        cfg.num_columns = 5u;
        cfg.neurons_per_col = 60000u;
        cfg.fanout_per_neuron = 2000u;

        biocore::ModularCortexMemoryBudget out{};
        biocore::RuntimeMemorySnapshot snap_ok{};
        snap_ok.mem_available_bytes = 700uLL * 1024uLL * 1024uLL;
        snap_ok.current_rss_bytes = 1200uLL * 1024uLL * 1024uLL;
        CHECK( t, biocore::validate_modular_cortex_config( cfg, &snap_ok, out ).ok() );

        biocore::RuntimeMemorySnapshot snap_low = snap_ok;
        snap_low.mem_available_bytes = 500uLL * 1024uLL * 1024uLL;
        CHECK( t, biocore::validate_modular_cortex_config( cfg, &snap_low, out ).code() ==
                      Errc::NoMemory );

        biocore::RuntimeMemorySnapshot snap_rss = snap_ok;
        snap_rss.current_rss_bytes = 1600uLL * 1024uLL * 1024uLL;
        CHECK( t, biocore::validate_modular_cortex_config( cfg, &snap_rss, out ).code() ==
                      Errc::NoMemory );

        // Invalid dimensions & dt_ms.
        biocore::ModularCortexConfig bad = cfg;
        bad.neurons_per_col = 65536u;
        CHECK( t, !biocore::validate_modular_cortex_config( bad, nullptr, out ).ok() );

        bad = cfg;
        bad.dt_ms = 0.25f;
        CHECK( t, !biocore::validate_modular_cortex_config( bad, nullptr, out ).ok() );

        bad = cfg;
        bad.num_columns = 0u;
        CHECK( t, !biocore::validate_modular_cortex_config( bad, nullptr, out ).ok() );

        bad = cfg;
        bad.num_columns = 17u;
        CHECK( t, !biocore::validate_modular_cortex_config( bad, nullptr, out ).ok() );
    }

    void check_quantization_and_ec64( TestRun& t )
    {
        // bin_1b roundtrip & non-finite safety.
        CHECK( t, biocore::pack_bin1b_sign( 1.5f ) == 1u );
        CHECK( t, biocore::pack_bin1b_sign( 0.0f ) == 1u );
        CHECK( t, biocore::pack_bin1b_sign( -0.1f ) == 0u );
        CHECK( t, biocore::pack_bin1b_sign( std::numeric_limits<float>::quiet_NaN() ) == 0u );
        CHECK( t, std::fabs( biocore::unpack_bin1b_weight_pa( 1u, 2.5f ) - 2.5f ) < 1e-6f );
        CHECK( t, std::fabs( biocore::unpack_bin1b_weight_pa( 0u, 2.5f ) + 2.5f ) < 1e-6f );

        // INT4 symmetric [-7, +7] roundtrip, odd/even nibble, -8 clamp.
        const float scale = 0.5f;
        for ( int32_t q = -7; q <= 7; ++q )
        {
            const float w = static_cast<float>( q ) * scale;
            const int8_t q_out = biocore::quantize_int4_sym( w, scale );
            CHECK( t, q_out == static_cast<int8_t>( q ) );
            const uint8_t packed =
                biocore::pack_int4_nibble_pair( q_out, static_cast<int8_t>( -q_out ) );
            CHECK( t, biocore::unpack_int4_nibble( packed, false ) == q_out );
            CHECK( t, biocore::unpack_int4_nibble( packed, true ) ==
                          static_cast<int8_t>( -q_out ) );
        }
        // Raw nibble 0x8 (-8 in 4-bit two's complement) must clamp to -7.
        CHECK( t, biocore::unpack_int4_nibble( 0x88u, false ) == static_cast<int8_t>( -7 ) );
        CHECK( t, biocore::unpack_int4_nibble( 0x88u, true ) == static_cast<int8_t>( -7 ) );
        CHECK( t, biocore::quantize_int4_sym( std::numeric_limits<float>::quiet_NaN(), scale ) ==
                      0 );
        CHECK( t, biocore::quantize_int4_sym( 100.0f, scale ) == static_cast<int8_t>( 7 ) );
        CHECK( t, biocore::quantize_int4_sym( -100.0f, scale ) == static_cast<int8_t>( -7 ) );

        // 64-bit EC route bit-exact roundtrip.
        biocore::EcRouteFields in{};
        in.local_post = 65534u;
        in.column_id = 4u;
        in.delay_ticks = 15u;
        in.tag_flags = static_cast<uint8_t>( biocore::kEcRouteFlagActive |
                                             biocore::kEcRouteFlagLearnable );
        in.weight_q = static_cast<int16_t>( -1280 );  // -10.0 pA in Q8.7
        in.src_module = 29999u;
        const uint64_t raw = biocore::pack_ec_route64( in );
        const biocore::EcRouteFields out = biocore::unpack_ec_route64( raw );
        CHECK( t, out.local_post == in.local_post );
        CHECK( t, out.column_id == in.column_id );
        CHECK( t, out.delay_ticks == in.delay_ticks );
        CHECK( t, out.tag_flags == in.tag_flags );
        CHECK( t, out.weight_q == in.weight_q );
        CHECK( t, out.src_module == in.src_module );
    }

    void check_compact_csr_and_dirty_tracker( TestRun& t )
    {
        // Odd edge count (3 edges across 4 neurons) to test nibble & bitset tail padding.
        const biocore::AdexTier1Topology topo = make_chain_topology( 4u, 2.0f, false );
        biocore::CompactBin1bCsr csr_bin{};
        CHECK( t, csr_bin.init_from_topology( topo, 2.0f ).ok() );
        CHECK( t, csr_bin.n_edges() == 3u );

        std::vector<float> cur( 4u, 99.0f );
        const std::vector<uint32_t> spikes = { 0u, 2u };
        CHECK( t, csr_bin.accumulate_for_spikes( spikes, cur ).ok() );
        CHECK( t, std::fabs( cur[ 0 ] ) < 1e-6f && std::fabs( cur[ 1 ] - 2.0f ) < 1e-6f );
        CHECK( t, std::fabs( cur[ 2 ] ) < 1e-6f && std::fabs( cur[ 3 ] - 2.0f ) < 1e-6f );

        biocore::CompactInt4Csr csr_i4{};
        CHECK( t, csr_i4.init_from_topology( topo, 0.5f ).ok() );
        CHECK( t, csr_i4.accumulate_for_spikes( spikes, cur ).ok() );
        CHECK( t, std::fabs( cur[ 1 ] - 2.0f ) < 1e-6f && std::fabs( cur[ 3 ] - 2.0f ) < 1e-6f );

        // DirtyModuleTracker dedup & bounded batch drain.
        biocore::DirtyModuleTracker dt{};
        CHECK( t, !dt.init( 0u ).ok() );
        CHECK( t, dt.init( 200u ).ok() );
        CHECK( t, dt.ping_pong_buffer_bytes() == biocore::kDirtyModulePingPongBytes );
        CHECK( t, dt.mark_dirty( 5u ) );
        CHECK( t, !dt.mark_dirty( 5u ) );
        CHECK( t, dt.mark_dirty( 130u ) );
        CHECK( t, dt.mark_dirty( 199u ) );
        CHECK( t, !dt.mark_dirty( 200u ) );
        CHECK( t, dt.dirty_count() == 3u );

        std::vector<uint32_t> empty_batch;
        CHECK( t, dt.drain_dirty_batch( empty_batch, 4u ) == 0u );
        CHECK( t, dt.dirty_count() == 3u );

        std::vector<uint32_t> batch;
        batch.reserve( 4u );
        batch.push_back( 777u );
        CHECK( t, dt.drain_dirty_batch( batch, 2u ) == 2u );
        CHECK( t, batch.size() == 2u && batch[ 0 ] == 5u && batch[ 1 ] == 130u );
        CHECK( t, dt.dirty_count() == 1u && !dt.is_dirty( 5u ) && dt.is_dirty( 199u ) );
        CHECK( t, dt.drain_dirty_batch( batch, 4u ) == 1u && batch[ 0 ] == 199u );
        CHECK( t, dt.dirty_count() == 0u );
    }

    void check_modular_engine_end_to_end( TestRun& t )
    {
        // Scaled-down 5-column x 16-neuron CoolPi Compact INT4 + NVMe dirty-module paging + EC64.
        constexpr uint32_t cols = 5u;
        constexpr uint32_t n_col = 16u;
        biocore::ModularCortexConfig cfg{};
        cfg.profile = biocore::CortexScaleProfile::CoolPi4GbCompact;
        cfg.syn_format = biocore::SynapseStorageFormat::Int4U16Col;
        cfg.plasticity_mode = biocore::PlasticityStorageMode::NvmeDirtyModulePaging;
        cfg.num_columns = cols;
        cfg.neurons_per_col = n_col;
        cfg.fanout_per_neuron = 1u;
        cfg.ec_modules = 64u;
        cfg.ec_fanout = 2u;
        cfg.compact_weight_scale_pa = 20.0f;

        std::vector<biocore::AdexTier1Topology> topos;
        topos.reserve( cols );
        for ( uint32_t c = 0u; c < cols; ++c )
        {
            topos.push_back( make_chain_topology( n_col, 80.0f, false ) );
        }

        // Route col 0 neuron 0 -> col 4 neuron 7 with delay 2 ticks and strong weight (+250 pA).
        const size_t total_n = static_cast<size_t>( cols ) * static_cast<size_t>( n_col );
        std::vector<uint32_t> ec_row_ptr( total_n + 1u, 1u );
        ec_row_ptr[ 0 ] = 0u;
        biocore::EcRouteFields route{};
        route.local_post = 7u;
        route.column_id = 4u;
        route.delay_ticks = 2u;
        route.tag_flags = static_cast<uint8_t>( biocore::kEcRouteFlagActive |
                                                biocore::kEcRouteFlagLearnable );
        route.weight_q = static_cast<int16_t>( 250 * 128 );
        route.src_module = 11u;
        const std::vector<uint64_t> ec_entries = { biocore::pack_ec_route64( route ) };

        biocore::ModularCortexEngine engine{};
        CHECK( t, engine.init( cfg, topos, ec_row_ptr, ec_entries, nullptr ).ok() );

        // Transactional init failure must preserve initialized engine.
        biocore::ModularCortexConfig bad_cfg = cfg;
        bad_cfg.syn_format = biocore::SynapseStorageFormat::Int8U16Col;
        CHECK( t, !engine.init( bad_cfg, topos, ec_row_ptr, ec_entries, nullptr ).ok() );
        CHECK( t, engine.is_initialized() && engine.num_columns() == cols );

        const biocore::AdexTier1StepConfig scfg{};
        // NaN da_delta must fail closed with zero state mutation.
        biocore::AdexTier1StepConfig bad_scfg{};
        bad_scfg.da_delta = std::numeric_limits<float>::quiet_NaN();
        biocore::ModularCortexStepMetrics bad_m{};
        CHECK( t, !engine.step( bad_scfg, bad_m ).ok() );
        CHECK( t, engine.tick_index() == 0uLL );

        uint32_t total_dispatched = 0u;
        uint32_t total_delivered = 0u;
        uint32_t total_spikes = 0u;
        int32_t col4_n7_peak_i = 0;

        for ( uint32_t tick = 0u; tick < 20u; ++tick )
        {
            if ( tick < 4u )
            {
                CHECK( t, engine.inject_column_current_pa( 0u, 0u, 1500.0f ).ok() );
            }
            biocore::ModularCortexStepMetrics m{};
            CHECK( t, engine.step( scfg, m ).ok() );
            CHECK( t, m.max_col_hot_active_bytes <= biocore::kSoaMaxHotL2Bytes );
            total_dispatched += m.ec_routes_dispatched;
            total_delivered += m.ec_routes_delivered;
            total_spikes += m.total_spikes;
            const int32_t cur_i = engine.column_core( 4u )->hot_i()[ 7u ];
            if ( cur_i > col4_n7_peak_i )
            {
                col4_n7_peak_i = cur_i;
            }
        }
        CHECK( t, total_spikes > 0u );
        CHECK( t, total_dispatched > 0u );
        CHECK( t, total_delivered > 0u );
        CHECK( t, col4_n7_peak_i > 0 );
        CHECK( t, engine.dirty_tracker().is_dirty( 11u ) );

        // Verify synaptic current decays cleanly once input stops (no DC latching in i_ext_q8_).
        const int32_t i_before_decay = engine.column_core( 4u )->hot_i()[ 7u ];
        CHECK( t, engine.inject_column_current_pa( 0u, 0u, 0.0f ).ok() );
        for ( uint32_t tick = 0u; tick < 20u; ++tick )
        {
            biocore::ModularCortexStepMetrics m{};
            CHECK( t, engine.step( scfg, m ).ok() );
        }
        const int32_t i_after_decay = engine.column_core( 4u )->hot_i()[ 7u ];
        CHECK( t, i_after_decay < i_before_decay );
    }

    void check_bin1b_and_syn_edges( TestRun& t )
    {
        // Inhibitory + zero-weight edges in CompactInt4Csr.
        const biocore::AdexTier1Topology inh_topo = make_chain_topology( 4u, 40.0f, true );
        biocore::CompactInt4Csr int4_inh{};
        CHECK( t, int4_inh.init_from_topology( inh_topo, 10.0f ).ok() );
        std::vector<float> post( 4u, 0.0f );
        CHECK( t, int4_inh.accumulate_for_spikes( { 0u }, post ).ok() );
        CHECK( t, std::fabs( post[ 1 ] + 40.0f ) < 1e-4f );

        const biocore::AdexTier1Topology zero_topo = make_chain_topology( 4u, 0.0f, false );
        biocore::CompactInt4Csr int4_zero{};
        CHECK( t, int4_zero.init_from_topology( zero_topo, 10.0f ).ok() );
        CHECK( t, int4_zero.accumulate_for_spikes( { 0u }, post ).ok() );
        CHECK( t, std::fabs( post[ 1 ] ) < 1e-6f );

        // Bin1bU16Col end-to-end run.
        biocore::ModularCortexConfig b1{};
        b1.profile = biocore::CortexScaleProfile::CoolPi4GbCompact;
        b1.syn_format = biocore::SynapseStorageFormat::Bin1bU16Col;
        b1.plasticity_mode = biocore::PlasticityStorageMode::Disabled;
        b1.num_columns = 2u;
        b1.neurons_per_col = 16u;
        b1.fanout_per_neuron = 1u;
        b1.ec_modules = 16u;
        b1.ec_fanout = 2u;
        b1.compact_weight_scale_pa = 60.0f;
        const std::vector<biocore::AdexTier1Topology> b1_topos = {
            make_chain_topology( 16u, 60.0f, false ),
            make_chain_topology( 16u, 60.0f, false ),
        };
        biocore::ModularCortexEngine b1_eng{};
        CHECK( t, b1_eng.init( b1, b1_topos, {}, {}, nullptr ).ok() );
        const biocore::AdexTier1StepConfig scfg{};
        uint32_t b1_spikes = 0u;
        for ( uint32_t tick = 0u; tick < 16u; ++tick )
        {
            if ( tick < 4u )
            {
                CHECK( t, b1_eng.inject_column_current_pa( 0u, 0u, 1500.0f ).ok() );
            }
            biocore::ModularCortexStepMetrics m{};
            CHECK( t, b1_eng.step( scfg, m ).ok() );
            b1_spikes += m.total_spikes;
        }
        CHECK( t, b1_spikes > 0u );
    }

    void check_ec_ring_saturation_and_reset( TestRun& t )
    {
        // Route 16000 high-weight EC edges onto the same (col 1, neuron 0, delay 1) to force saturation.
        biocore::ModularCortexConfig cfg{};
        cfg.profile = biocore::CortexScaleProfile::CoolPi4GbCompact;
        cfg.syn_format = biocore::SynapseStorageFormat::Int4U16Col;
        cfg.plasticity_mode = biocore::PlasticityStorageMode::Disabled;
        cfg.num_columns = 2u;
        cfg.neurons_per_col = 4u;
        cfg.fanout_per_neuron = 1u;
        cfg.ec_modules = 8u;
        cfg.ec_fanout = 2u;
        cfg.compact_weight_scale_pa = 10.0f;

        const std::vector<biocore::AdexTier1Topology> topos = {
            make_chain_topology( 4u, 10.0f, false ),
            make_chain_topology( 4u, 10.0f, false ),
        };

        const uint32_t n_edges = 16000u;
        std::vector<uint32_t> ec_row_ptr( 9u, n_edges );
        ec_row_ptr[ 0 ] = 0u;
        biocore::EcRouteFields rf{};
        rf.local_post = 0u;
        rf.column_id = 1u;
        rf.delay_ticks = 1u;
        rf.tag_flags = biocore::kEcRouteFlagActive;
        rf.weight_q = 32767;
        rf.src_module = 0u;
        const std::vector<uint64_t> ec_entries( n_edges, biocore::pack_ec_route64( rf ) );

        biocore::ModularCortexEngine eng{};
        CHECK( t, eng.init( cfg, topos, ec_row_ptr, ec_entries, nullptr ).ok() );
        CHECK( t, !eng.is_faulted() );

        const biocore::AdexTier1StepConfig scfg{};
        bool saw_sat = false;
        for ( uint32_t tick = 0u; tick < 16u; ++tick )
        {
            CHECK( t, eng.inject_column_current_pa( 0u, 0u, 2500.0f ).ok() );
            biocore::ModularCortexStepMetrics m{};
            CHECK( t, eng.step( scfg, m ).ok() );
            if ( ( m.sat_flag_or & biocore::kSoaSatI ) != 0u )
            {
                saw_sat = true;
            }
        }
        CHECK( t, saw_sat );
        CHECK( t, !eng.is_faulted() );

        // Non-finite da_delta must fail closed without latching faulted_ or advancing tick_index_.
        const uint64_t tick_before = eng.tick_index();
        biocore::AdexTier1StepConfig bad_scfg{};
        bad_scfg.da_delta = std::numeric_limits<float>::quiet_NaN();
        biocore::ModularCortexStepMetrics sentinel{};
        sentinel.total_spikes = 777u;
        CHECK( t, eng.step( bad_scfg, sentinel ).code() == Errc::Invalid );
        CHECK( t, sentinel.total_spikes == 777u );
        CHECK( t, eng.tick_index() == tick_before );
        CHECK( t, !eng.is_faulted() );

        eng.reset();
        CHECK( t, !eng.is_faulted() && eng.tick_index() == 0uLL );

        // Failed re-init() must not mutate existing initialized state; valid re-init() resets tick_index_.
        biocore::ModularCortexStepMetrics post_reset_m{};
        CHECK( t, eng.step( scfg, post_reset_m ).ok() );
        CHECK( t, eng.tick_index() == 1uLL );
        biocore::ModularCortexConfig bad_cfg = cfg;
        bad_cfg.num_columns = 0u;
        CHECK( t, eng.init( bad_cfg, topos, ec_row_ptr, ec_entries, nullptr ).code() == Errc::Invalid );
        CHECK( t, eng.is_initialized() && !eng.is_faulted() && eng.tick_index() == 1uLL );
        CHECK( t, eng.init( cfg, topos, ec_row_ptr, ec_entries, nullptr ).ok() );
        CHECK( t, eng.is_initialized() && !eng.is_faulted() && eng.tick_index() == 0uLL );
    }

}  // namespace

void test_modular_cortex_scale( TestRun& t )
{
    check_300k_budget_tables( t );
    check_fail_closed_compact( t );
    check_runtime_memory_and_bounds( t );
    check_quantization_and_ec64( t );
    check_compact_csr_and_dirty_tracker( t );
    check_modular_engine_end_to_end( t );
    check_bin1b_and_syn_edges( t );
    check_ec_ring_saturation_and_reset( t );
}
