// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdint>
#include <cstring>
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
        // Default 16-column 300K F=1000 CoolPi 4 GB envelope (v2.1.2 <= 890 MiB).
        biocore::ModularCortexConfig cfg{};
        CHECK( t, cfg.num_columns == 16u );
        CHECK( t, cfg.neurons_per_col == 18750u );
        CHECK( t, cfg.fanout_per_neuron == 1000u );

        // 1. bin_1b + u16_col (F=1000, total_with_ec <= 890 MiB)
        cfg.syn_format = biocore::SynapseStorageFormat::Bin1bU16Col;
        cfg.plasticity_mode = biocore::PlasticityStorageMode::Disabled;
        biocore::ModularCortexMemoryBudget b_bin{};
        CHECK( t, biocore::validate_modular_cortex_config( cfg, nullptr, b_bin ).ok() );
        CHECK( t, b_bin.total_neurons == 300000uLL );
        CHECK( t, b_bin.total_edges == 300000000uLL );
        CHECK( t, b_bin.per_col_hot_bytes == 225000uLL );
        CHECK( t, b_bin.per_col_hot_bytes <= biocore::kSoaMaxHotL2Bytes );
        CHECK( t, b_bin.ec_index_bytes == 96000000uLL );
        CHECK( t, b_bin.total_with_ec_bytes <= biocore::kCoolPiConservativeCortexCapBytes );

        // 2. INT4 + u16_col + NVMe dirty-module paging (F=1000, <= 890 MiB)
        cfg.syn_format = biocore::SynapseStorageFormat::Int4U16Col;
        cfg.plasticity_mode = biocore::PlasticityStorageMode::NvmeDirtyModulePaging;
        biocore::ModularCortexMemoryBudget b_paged{};
        CHECK( t, biocore::validate_modular_cortex_config( cfg, nullptr, b_paged ).ok() );
        CHECK( t, b_paged.dirty_ping_pong_bytes == biocore::kDirtyModulePingPongBytes );
        CHECK( t, b_paged.total_with_ec_bytes <= biocore::kCoolPiConservativeCortexCapBytes );

        // 3. Synthetic heterogeneous 16-column config (300,000 N, mixed Bin1b/Int4, F=1000 <= 890 MiB).
        biocore::ModularCortexConfig a1{};
        a1.num_columns = 16u;
        a1.fanout_per_neuron = 1000u;
        a1.plasticity_mode = biocore::PlasticityStorageMode::NvmeDirtyModulePaging;
        a1.use_per_column_formats = true;
        a1.col_neurons = { 24000u, 22000u, 20000u, 18000u, 24000u, 22000u, 20000u, 18000u,
                           16000u, 16000u, 20000u, 16000u, 16000u, 16000u, 16000u, 16000u };
        for ( uint32_t c = 0u; c < 16u; ++c )
        {
            a1.col_formats[ c ] = ( c < 8u ) ? biocore::SynapseStorageFormat::Bin1bU16Col
                                             : biocore::SynapseStorageFormat::Int4U16Col;
        }
        biocore::ModularCortexMemoryBudget b_a1{};
        CHECK( t, biocore::validate_modular_cortex_config( a1, nullptr, b_a1 ).ok() );
        CHECK( t, b_a1.total_neurons == 300000uLL );
        CHECK( t, b_a1.per_col_hot_bytes == ( 24000uLL * biocore::kSoaHotBytesPerNeuron ) );
        CHECK( t, b_a1.total_with_ec_bytes < b_paged.total_with_ec_bytes );
        CHECK( t, b_a1.total_with_ec_bytes <= biocore::kCoolPiConservativeCortexCapBytes );
    }

    void check_fail_closed_compact( TestRun& t )
    {
        // Legacy 5 x 60,000 F=2000 (1,220+ MiB) MUST fail closed (> 890 MiB) without mutating out_budget.
        biocore::ModularCortexConfig over_cap{};
        over_cap.num_columns = 5u;
        over_cap.neurons_per_col = 60000u;
        over_cap.fanout_per_neuron = 2000u;
        over_cap.syn_format = biocore::SynapseStorageFormat::Bin1bU16Col;

        biocore::ModularCortexMemoryBudget raw_over{};
        CHECK( t, biocore::compute_modular_cortex_budget( over_cap, raw_over ).ok() );
        CHECK( t, raw_over.total_with_ec_bytes > biocore::kCoolPiConservativeCortexCapBytes );

        biocore::ModularCortexMemoryBudget sentinel{};
        sentinel.total_cortex_bytes = 42uLL;
        CHECK( t, biocore::validate_modular_cortex_config( over_cap, nullptr, sentinel ).code() ==
                      Errc::NoMemory );
        CHECK( t, sentinel.total_cortex_bytes == 42uLL );

        // Unknown per-column SynapseStorageFormat enum value MUST fail closed with Errc::Invalid.
        biocore::ModularCortexConfig bad_fmt{};
        bad_fmt.num_columns = 2u;
        bad_fmt.neurons_per_col = 1000u;
        bad_fmt.fanout_per_neuron = 100u;
        bad_fmt.use_per_column_formats = true;
        bad_fmt.col_formats[ 0 ] = biocore::SynapseStorageFormat::Int4U16Col;
        bad_fmt.col_formats[ 1 ] = static_cast<biocore::SynapseStorageFormat>( 99u );
        CHECK( t, biocore::validate_modular_cortex_config( bad_fmt, nullptr, sentinel ).code() ==
                      Errc::Invalid );
        CHECK( t, sentinel.total_cortex_bytes == 42uLL );

        // Non-zero col_neurons beyond num_columns MUST fail closed with Errc::Invalid.
        biocore::ModularCortexConfig trailing{};
        trailing.num_columns = 2u;
        trailing.neurons_per_col = 1000u;
        trailing.col_neurons[ 3 ] = 500u;
        CHECK( t, biocore::validate_modular_cortex_config( trailing, nullptr, sentinel ).code() ==
                      Errc::Invalid );
        CHECK( t, sentinel.total_cortex_bytes == 42uLL );
    }

    void check_runtime_memory_and_bounds( TestRun& t )
    {
        biocore::ModularCortexConfig cfg{};
        cfg.profile = biocore::CortexScaleProfile::CoolPi4GbCompact;
        cfg.syn_format = biocore::SynapseStorageFormat::Int4U16Col;
        cfg.plasticity_mode = biocore::PlasticityStorageMode::Disabled;
        cfg.num_columns = 16u;
        cfg.neurons_per_col = 18750u;
        cfg.fanout_per_neuron = 1000u;

        biocore::ModularCortexMemoryBudget out{};
        biocore::RuntimeMemorySnapshot snap_ok{};
        snap_ok.mem_available_bytes = 700uLL * 1024uLL * 1024uLL;
        snap_ok.current_rss_bytes = 1800uLL * 1024uLL * 1024uLL;
        snap_ok.cma_free_bytes = 200uLL * 1024uLL * 1024uLL;
        CHECK( t, biocore::validate_modular_cortex_config( cfg, &snap_ok, out ).ok() );

        biocore::RuntimeMemorySnapshot snap_low = snap_ok;
        snap_low.mem_available_bytes = 500uLL * 1024uLL * 1024uLL;
        CHECK( t, biocore::validate_modular_cortex_config( cfg, &snap_low, out ).code() ==
                      Errc::NoMemory );

        // CmaFree < 150 MiB MUST fail closed without mutating out_budget.
        biocore::RuntimeMemorySnapshot snap_cma = snap_ok;
        snap_cma.cma_free_bytes = 149uLL * 1024uLL * 1024uLL;
        biocore::ModularCortexMemoryBudget cma_sentinel{};
        cma_sentinel.total_cortex_bytes = 99uLL;
        CHECK( t, biocore::validate_modular_cortex_config( cfg, &snap_cma, cma_sentinel ).code() ==
                      Errc::NoMemory );
        CHECK( t, cma_sentinel.total_cortex_bytes == 99uLL );

        biocore::RuntimeMemorySnapshot snap_rss = snap_ok;
        snap_rss.current_rss_bytes = 2200uLL * 1024uLL * 1024uLL;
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
        for ( uint32_t c = 0u; c < cols; ++c )
        {
            CHECK_EQ( t, engine.column_core( c )->oracle_memory_bytes(), 0uLL );
        }

        // Transactional init failure must preserve initialized engine.
        biocore::ModularCortexConfig bad_cfg = cfg;
        bad_cfg.syn_format = static_cast<biocore::SynapseStorageFormat>( 99u );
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

    void check_heterogeneous_columns_engine( TestRun& t )
    {
        biocore::ModularCortexConfig cfg{};
        cfg.num_columns = 4u;
        cfg.neurons_per_col = 16u;
        cfg.fanout_per_neuron = 1u;
        cfg.ec_modules = 16u;
        cfg.ec_fanout = 2u;
        cfg.compact_weight_scale_pa = 20.0f;
        cfg.use_per_column_formats = true;
        cfg.col_neurons[ 0 ] = 8u;
        cfg.col_neurons[ 1 ] = 24u;
        cfg.col_neurons[ 2 ] = 12u;
        cfg.col_neurons[ 3 ] = 16u;
        cfg.col_formats[ 0 ] = biocore::SynapseStorageFormat::Bin1bU16Col;
        cfg.col_formats[ 1 ] = biocore::SynapseStorageFormat::Int4U16Col;
        cfg.col_formats[ 2 ] = biocore::SynapseStorageFormat::Bin1bU16Col;
        cfg.col_formats[ 3 ] = biocore::SynapseStorageFormat::Int4U16Col;

        const std::vector<biocore::AdexTier1Topology> topos = {
            make_chain_topology( 8u, 40.0f, false ),
            make_chain_topology( 24u, 80.0f, false ),
            make_chain_topology( 12u, 40.0f, false ),
            make_chain_topology( 16u, 80.0f, false ),
        };

        // Total neurons = 8 + 24 + 12 + 16 = 60. Route col 1 neuron 0 (global idx 8) -> col 3 neuron 14.
        std::vector<uint32_t> ec_row_ptr( 61u, 0u );
        for ( size_t i = 9u; i <= 60u; ++i )
        {
            ec_row_ptr[ i ] = 1u;
        }
        biocore::EcRouteFields rf{};
        rf.local_post = 14u;
        rf.column_id = 3u;
        rf.delay_ticks = 1u;
        rf.tag_flags = biocore::kEcRouteFlagActive;
        rf.weight_q = static_cast<int16_t>( 200 * 128 );
        rf.src_module = 1u;
        const std::vector<uint64_t> ec_entries = { biocore::pack_ec_route64( rf ) };

        biocore::ModularCortexEngine eng{};
        CHECK( t, eng.init( cfg, topos, ec_row_ptr, ec_entries, nullptr ).ok() );
        CHECK( t, eng.column_neurons( 0u ) == 8u && eng.column_neurons( 1u ) == 24u );
        CHECK( t, eng.column_neurons( 2u ) == 12u && eng.column_neurons( 3u ) == 16u );
        CHECK( t, eng.column_global_offset( 0u ) == 0u && eng.column_global_offset( 1u ) == 8u );
        CHECK( t, eng.column_global_offset( 2u ) == 32u && eng.column_global_offset( 3u ) == 44u );
        CHECK( t, eng.column_format( 0u ) == biocore::SynapseStorageFormat::Bin1bU16Col );
        CHECK( t, eng.column_format( 1u ) == biocore::SynapseStorageFormat::Int4U16Col );

        // Out-of-bounds local_neuron for smaller column 0 (size 8) MUST fail closed.
        CHECK( t, eng.inject_column_current_pa( 0u, 8u, 100.0f ).code() == Errc::Invalid );

        const biocore::AdexTier1StepConfig scfg{};
        uint32_t delivered = 0u;
        for ( uint32_t tick = 0u; tick < 16u; ++tick )
        {
            if ( tick < 4u )
            {
                CHECK( t, eng.inject_column_current_pa( 1u, 0u, 1500.0f ).ok() );
            }
            biocore::ModularCortexStepMetrics m{};
            CHECK( t, eng.step( scfg, m ).ok() );
            delivered += m.ec_routes_delivered;
        }
        CHECK( t, delivered > 0u );
    }

    void check_sparse_ec_bitset_delivery_and_reset( TestRun& t )
    {
        // 3 columns x 70 neurons (2 bitset words/slot) testing multi-word sparse EC delivery,
        // duplicate routes onto the same (col, slot, local_post), and reset() bitset cleanup.
        constexpr uint32_t cols = 3u;
        constexpr uint32_t n_col = 70u;
        biocore::ModularCortexConfig cfg{};
        cfg.num_columns = cols;
        cfg.neurons_per_col = n_col;
        cfg.fanout_per_neuron = 1u;
        cfg.ec_modules = 16u;
        cfg.ec_fanout = 4u;
        cfg.compact_weight_scale_pa = 10.0f;

        const std::vector<biocore::AdexTier1Topology> topos = {
            make_chain_topology( n_col, 0.0f, false ),
            make_chain_topology( n_col, 0.0f, false ),
            make_chain_topology( n_col, 0.0f, false ),
        };

        // Four routes from col 0 neuron 0 (global 0): two duplicate onto (col 1, delay 1, n 5),
        // one onto (col 2, delay 2, n 69), and one onto (col 1, delay 3, n 67).
        const size_t total_n = static_cast<size_t>( cols ) * static_cast<size_t>( n_col );
        std::vector<uint32_t> ec_row_ptr( total_n + 1u, 4u );
        ec_row_ptr[ 0 ] = 0u;
        const std::vector<uint64_t> ec_entries = {
            biocore::pack_ec_route64( biocore::EcRouteFields{
                5u, 1u, 1u, biocore::kEcRouteFlagActive, static_cast<int16_t>( 40 * 128 ), 0u } ),
            biocore::pack_ec_route64( biocore::EcRouteFields{
                5u, 1u, 1u, biocore::kEcRouteFlagActive, static_cast<int16_t>( 60 * 128 ), 0u } ),
            biocore::pack_ec_route64( biocore::EcRouteFields{
                69u, 2u, 2u, biocore::kEcRouteFlagActive, static_cast<int16_t>( 80 * 128 ), 0u } ),
            biocore::pack_ec_route64( biocore::EcRouteFields{
                67u, 1u, 3u, biocore::kEcRouteFlagActive, static_cast<int16_t>( 50 * 128 ), 0u } ),
        };

        biocore::ModularCortexEngine eng{};
        CHECK( t, eng.init( cfg, topos, ec_row_ptr, ec_entries, nullptr ).ok() );
        for ( uint32_t c = 0u; c < cols; ++c )
        {
            CHECK_EQ( t, eng.column_core( c )->oracle_memory_bytes(), 0uLL );
        }

        const biocore::AdexTier1StepConfig scfg{};
        bool dispatched_once = false;
        for ( uint32_t tick = 0u; tick < 16u; ++tick )
        {
            CHECK( t, eng.inject_column_current_pa( 0u, 0u, 2500.0f ).ok() );
            biocore::ModularCortexStepMetrics m{};
            CHECK( t, eng.step( scfg, m ).ok() );
            if ( m.ec_routes_dispatched > 0u )
            {
                CHECK_EQ( t, m.ec_routes_dispatched, 4u );
                dispatched_once = true;
                CHECK( t, eng.inject_column_current_pa( 0u, 0u, 0.0f ).ok() );
                break;
            }
        }
        CHECK( t, dispatched_once );

        // Delay +1: deduplicated delivery to (col 1, neuron 5) with summed +100 pA.
        biocore::ModularCortexStepMetrics m1{};
        CHECK( t, eng.step( scfg, m1 ).ok() );
        CHECK_EQ( t, m1.ec_routes_delivered, 1u );
        CHECK( t, eng.column_core( 1u )->hot_i()[ 5u ] > 20000 );

        // Delay +2: delivery to (col 2, neuron 69) in bitset word 1.
        biocore::ModularCortexStepMetrics m2{};
        CHECK( t, eng.step( scfg, m2 ).ok() );
        CHECK_EQ( t, m2.ec_routes_delivered, 1u );
        CHECK( t, eng.column_core( 2u )->hot_i()[ 69u ] > 15000 );

        // Delay +3: delivery to (col 1, neuron 67) in bitset word 1.
        biocore::ModularCortexStepMetrics m3{};
        CHECK( t, eng.step( scfg, m3 ).ok() );
        CHECK_EQ( t, m3.ec_routes_delivered, 1u );
        CHECK( t, eng.column_core( 1u )->hot_i()[ 67u ] > 10000 );

        // Delay +4: all set bits cleared, zero deliveries.
        biocore::ModularCortexStepMetrics m4{};
        CHECK( t, eng.step( scfg, m4 ).ok() );
        CHECK_EQ( t, m4.ec_routes_delivered, 0u );

        // Enqueue pending delayed routes and call reset() before delivery; verify full ring is clean.
        bool dispatched_before_reset = false;
        for ( uint32_t tick = 0u; tick < 16u; ++tick )
        {
            CHECK( t, eng.inject_column_current_pa( 0u, 0u, 2500.0f ).ok() );
            biocore::ModularCortexStepMetrics m{};
            CHECK( t, eng.step( scfg, m ).ok() );
            if ( m.ec_routes_dispatched > 0u )
            {
                dispatched_before_reset = true;
                break;
            }
        }
        CHECK( t, dispatched_before_reset );

        eng.reset();
        for ( uint32_t tick = 0u; tick < biocore::kEcDelayRingSlots; ++tick )
        {
            biocore::ModularCortexStepMetrics m{};
            CHECK( t, eng.step( scfg, m ).ok() );
            CHECK_EQ( t, m.ec_routes_delivered, 0u );
        }
        CHECK_EQ( t, eng.column_core( 1u )->hot_i()[ 5u ], 0 );
        CHECK_EQ( t, eng.column_core( 1u )->hot_i()[ 67u ], 0 );
        CHECK_EQ( t, eng.column_core( 2u )->hot_i()[ 69u ], 0 );
    }

    void check_per_column_format_override_and_fallback( TestRun& t )
    {
        // All columns overridden to Int4U16Col while cfg.syn_format = Bin1bU16Col,
        // plus mixed col_neurons[c] == 0 fallback to neurons_per_col and out-of-range col_id guard.
        biocore::ModularCortexConfig cfg{};
        cfg.num_columns = 3u;
        cfg.neurons_per_col = 16u;
        cfg.fanout_per_neuron = 1u;
        cfg.ec_modules = 8u;
        cfg.ec_fanout = 2u;
        cfg.compact_weight_scale_pa = 10.0f;
        cfg.syn_format = biocore::SynapseStorageFormat::Bin1bU16Col;
        cfg.use_per_column_formats = true;
        cfg.col_formats[ 0 ] = biocore::SynapseStorageFormat::Int4U16Col;
        cfg.col_formats[ 1 ] = biocore::SynapseStorageFormat::Int4U16Col;
        cfg.col_formats[ 2 ] = biocore::SynapseStorageFormat::Int4U16Col;
        cfg.col_formats[ 3 ] = biocore::SynapseStorageFormat::Int8U16Col;
        cfg.col_neurons[ 0 ] = 10u;
        cfg.col_neurons[ 1 ] = 0u;   // Falls back to neurons_per_col (16).
        cfg.col_neurons[ 2 ] = 20u;

        CHECK_EQ( t, biocore::resolve_column_neurons( cfg, 0u ), 10u );
        CHECK_EQ( t, biocore::resolve_column_neurons( cfg, 1u ), 16u );
        CHECK_EQ( t, biocore::resolve_column_neurons( cfg, 2u ), 20u );
        CHECK_EQ( t, biocore::resolve_column_neurons( cfg, 3u ), 0u );
        CHECK( t, biocore::resolve_column_format( cfg, 0u ) ==
                      biocore::SynapseStorageFormat::Int4U16Col );
        CHECK( t, biocore::resolve_column_format( cfg, 3u ) ==
                      biocore::SynapseStorageFormat::Bin1bU16Col );

        biocore::ModularCortexMemoryBudget b{};
        CHECK( t, biocore::validate_modular_cortex_config( cfg, nullptr, b ).ok() );
        CHECK_EQ( t, b.total_neurons, 46uLL );
        CHECK_EQ( t, b.syn_weight_bytes, 23uLL );

        const std::vector<biocore::AdexTier1Topology> topos = {
            make_chain_topology( 10u, 30.0f, false ),
            make_chain_topology( 16u, 30.0f, false ),
            make_chain_topology( 20u, 30.0f, false ),
        };
        biocore::ModularCortexEngine eng{};
        CHECK( t, eng.init( cfg, topos, {}, {}, nullptr ).ok() );
        CHECK_EQ( t, eng.column_neurons( 0u ), 10u );
        CHECK_EQ( t, eng.column_neurons( 1u ), 16u );
        CHECK_EQ( t, eng.column_neurons( 2u ), 20u );
        CHECK_EQ( t, eng.column_global_offset( 0u ), 0u );
        CHECK_EQ( t, eng.column_global_offset( 1u ), 10u );
        CHECK_EQ( t, eng.column_global_offset( 2u ), 26u );
        for ( uint32_t c = 0u; c < 3u; ++c )
        {
            CHECK( t, eng.column_format( c ) == biocore::SynapseStorageFormat::Int4U16Col );
            CHECK_EQ( t, eng.column_core( c )->oracle_memory_bytes(), 0uLL );
        }

        // Verify Int4U16Col (+30 pA = 7680 Q8) is active on the fallback-sized column 1 (not Bin1b +10 pA).
        const biocore::AdexTier1StepConfig scfg{};
        int32_t col1_n1_peak_i = 0;
        for ( uint32_t tick = 0u; tick < 12u; ++tick )
        {
            if ( tick < 4u )
            {
                CHECK( t, eng.inject_column_current_pa( 1u, 0u, 2500.0f ).ok() );
            }
            biocore::ModularCortexStepMetrics m{};
            CHECK( t, eng.step( scfg, m ).ok() );
            const int32_t cur_i = eng.column_core( 1u )->hot_i()[ 1u ];
            if ( cur_i > col1_n1_peak_i )
            {
                col1_n1_peak_i = cur_i;
            }
        }
        CHECK( t, col1_n1_peak_i > 5000 );
    }

    void check_int8_quant_and_fp64_exact( TestRun& t )
    {
        CHECK_EQ( t, static_cast<int32_t>( biocore::quantize_int8_sym( 0.0f, 1.0f ) ), 0 );
        CHECK_EQ( t, static_cast<int32_t>( biocore::quantize_int8_sym( 12.5f, 1.0f ) ), 13 );
        CHECK_EQ( t, static_cast<int32_t>( biocore::quantize_int8_sym( -12.5f, 1.0f ) ), -13 );
        CHECK_EQ( t, static_cast<int32_t>( biocore::quantize_int8_sym( 5000.0f, 1.0f ) ), 127 );
        CHECK_EQ( t, static_cast<int32_t>( biocore::quantize_int8_sym( -5000.0f, 1.0f ) ), -127 );
        CHECK_EQ( t, static_cast<int32_t>( biocore::quantize_int8_sym( std::numeric_limits<float>::quiet_NaN(), 1.0f ) ), 0 );
        CHECK_EQ( t, static_cast<int32_t>( biocore::quantize_int8_sym( 10.0f, 0.0f ) ), 0 );
        CHECK( t, biocore::dequantize_int8_weight_pa_fp64( static_cast<int8_t>( -128 ), 0.5f ) == -63.5 );
        CHECK( t, biocore::dequantize_int8_weight_pa_fp64( static_cast<int8_t>( 42 ), 0.25f ) == 10.5 );

        biocore::AdexTier1Topology topo{};
        topo.n_neurons = 4u;
        topo.csr_row_ptr = { 0u, 2u, 4u, 5u, 5u };
        // Neuron 0 -> dst 2 (+15.0 pA), dst 3 (-7.5 pA); Neuron 1 -> dst 2 (+3.5 pA), dst 3 (+10.0 pA); Neuron 2 -> dst 3 (-1.25 pA)
        const auto pack_edge = []( const uint32_t dst, const float w_pa ) -> uint32_t
        {
            const uint32_t is_inh = ( w_pa < 0.0f ) ? 1u : 0u;
            const uint32_t w_q = static_cast<uint32_t>( std::lround( std::fabs( w_pa ) * biocore::kAdexQScale ) );
            return ( dst & biocore::kAdexSynDstMask ) | ( ( w_q & biocore::kAdexSynWqMask ) << biocore::kAdexSynWqShift ) |
                   ( is_inh << biocore::kAdexSynInhShift );
        };
        topo.csr_syn_packed = {
            pack_edge( 2u, 15.0f ),
            pack_edge( 3u, -7.5f ),
            pack_edge( 2u, 3.5f ),
            pack_edge( 3u, 10.0f ),
            pack_edge( 3u, -1.25f ),
        };

        biocore::CompactInt8Csr csr{};
        const float scale_pa = 0.25f;
        CHECK( t, csr.init_from_topology( topo, scale_pa ).ok() );
        CHECK_EQ( t, csr.n_neurons(), 4u );
        CHECK_EQ( t, csr.n_edges(), 5u );
        const uint64_t expect_bytes = ( 5uLL * sizeof( uint32_t ) ) + ( 5uLL * sizeof( uint16_t ) ) + ( 5uLL * sizeof( int8_t ) );
        CHECK_EQ( t, csr.memory_bytes(), expect_bytes );

        const std::vector<uint32_t> spikes = { 0u, 1u, 2u };
        std::vector<double> out_fp64( 4u, -999.0 );
        CHECK( t, csr.accumulate_for_spikes_fp64( spikes, out_fp64 ).ok() );

        // Exact 0 ULP FP64 oracle check
        std::vector<double> ref_fp64( 4u, 0.0 );
        const int8_t* const w_ptr = csr.weights_i8_data();
        const uint16_t* const d_ptr = csr.dst_local_data();
        const uint32_t* const rp = csr.row_ptr_data();
        for ( const uint32_t pre : spikes )
        {
            for ( uint32_t e = rp[ pre ]; e < rp[ pre + 1u ]; ++e )
            {
                ref_fp64[ d_ptr[ e ] ] += static_cast<double>( w_ptr[ e ] ) * static_cast<double>( scale_pa );
            }
        }
        for ( size_t i = 0u; i < 4u; ++i )
        {
            CHECK( t, std::isfinite( out_fp64[ i ] ) );
            CHECK_EQ( t, std::memcmp( &out_fp64[ i ], &ref_fp64[ i ], sizeof( double ) ), 0 );
        }
        CHECK( t, out_fp64[ 2u ] == 18.5 );
        CHECK( t, out_fp64[ 3u ] == 1.25 );

        // SpectralRadiusGate::evaluate_compact_csr MUST accept CompactCsrFormat::Int8U16Col.
        biocore::SpectralRadiusGate gate{};
        CHECK( t, gate.init( 4u ).ok() );
        biocore::CompactCsrView view{};
        view.format = biocore::CompactCsrFormat::Int8U16Col;
        view.n_neurons = 4u;
        view.scale_pa = scale_pa;
        view.row_ptr = csr.row_ptr_data();
        view.dst_local = csr.dst_local_data();
        view.weights_packed = reinterpret_cast<const uint8_t*>( csr.weights_i8_data() );
        const biocore::SpectralGateConfig gcfg{};
        biocore::SpectralGateResult gres{};
        CHECK( t, gate.evaluate_compact_csr( view, gcfg, gres ).ok() );
        CHECK( t, std::isfinite( gres.rho_est ) && gres.rho_est >= 0.0 );
    }

    void check_int8_b1_plus_d_300k_budget_and_runtime( TestRun& t )
    {
        // Variant B1 + D (6 plastic Int8U16Col + 10 sensory Bin1bU16Col, 300K neurons, 12M EC routes) MUST fit <= 890 MiB.
        biocore::ModularCortexConfig b1d{};
        b1d.num_columns = 16u;
        b1d.neurons_per_col = 18750u;
        b1d.fanout_per_neuron = 1000u;
        b1d.ec_modules = biocore::kEcScaleDefaultModules;
        b1d.ec_fanout = biocore::kEcScaleDefaultFanout;
        b1d.use_per_column_formats = true;
        for ( uint32_t c = 0u; c < 16u; ++c )
        {
            b1d.col_formats[ c ] =
                ( c < 10u ) ? biocore::SynapseStorageFormat::Bin1bU16Col : biocore::SynapseStorageFormat::Int8U16Col;
        }
        biocore::ModularCortexMemoryBudget b1d_budget{};
        CHECK( t, biocore::validate_modular_cortex_config( b1d, nullptr, b1d_budget ).ok() );
        CHECK( t, b1d_budget.total_with_ec_bytes <= biocore::kCoolPiConservativeCortexCapBytes );

        // All-16 Int8U16Col at 300K MUST still fail closed with Errc::NoMemory (> 890 MiB cap).
        biocore::ModularCortexConfig all_int8 = b1d;
        all_int8.use_per_column_formats = false;
        all_int8.syn_format = biocore::SynapseStorageFormat::Int8U16Col;
        biocore::ModularCortexMemoryBudget fail_budget{};
        CHECK( t, biocore::validate_modular_cortex_config( all_int8, nullptr, fail_budget ).code() == Errc::NoMemory );

        // Live heterogeneous runtime with Bin1bU16Col + Int4U16Col + Int8U16Col columns
        biocore::ModularCortexConfig cfg{};
        cfg.num_columns = 3u;
        cfg.neurons_per_col = 8u;
        cfg.fanout_per_neuron = 2u;
        cfg.ec_modules = 3u;
        cfg.ec_fanout = 0u;
        cfg.compact_weight_scale_pa = 0.5f;
        cfg.use_per_column_formats = true;
        cfg.col_formats[ 0 ] = biocore::SynapseStorageFormat::Bin1bU16Col;
        cfg.col_formats[ 1 ] = biocore::SynapseStorageFormat::Int4U16Col;
        cfg.col_formats[ 2 ] = biocore::SynapseStorageFormat::Int8U16Col;

        std::vector<biocore::AdexTier1Topology> topos( 3u );
        for ( uint32_t c = 0u; c < 3u; ++c )
        {
            topos[ c ].n_neurons = 8u;
            topos[ c ].csr_row_ptr = { 0u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u };
            const uint32_t w_q = static_cast<uint32_t>( std::lround( 30.0f * biocore::kAdexQScale ) );
            topos[ c ].csr_syn_packed = { 1u | ( ( w_q & biocore::kAdexSynWqMask ) << biocore::kAdexSynWqShift ) };
        }
        const std::vector<uint32_t> ec_rp( 25u, 0u );
        const std::vector<uint64_t> ec_ent{};

        biocore::ModularCortexEngine eng{};
        CHECK( t, eng.init( cfg, topos, ec_rp, ec_ent, nullptr ).ok() );
        CHECK( t, eng.column_format( 2u ) == biocore::SynapseStorageFormat::Int8U16Col );

        const biocore::AdexTier1StepConfig scfg{};
        int32_t col2_n1_peak_i = 0;
        for ( uint32_t tick = 0u; tick < 12u; ++tick )
        {
            if ( tick < 4u )
            {
                CHECK( t, eng.inject_column_current_pa( 2u, 0u, 2500.0f ).ok() );
            }
            biocore::ModularCortexStepMetrics m{};
            CHECK( t, eng.step( scfg, m ).ok() );
            const int32_t cur_i = eng.column_core( 2u )->hot_i()[ 1u ];
            if ( cur_i > col2_n1_peak_i )
            {
                col2_n1_peak_i = cur_i;
            }
        }
        CHECK( t, col2_n1_peak_i > 5000 );
    }

    struct StreamingProviderState
    {
        uint32_t call_count = 0u;
        int32_t fail_at_col = -1;
        int32_t mismatch_n_at_col = -1;
        bool saw_dirty_out_topo = false;
        std::vector<uint32_t> seen_col_ids;
        std::vector<uint32_t> seen_col_neurons;
        std::vector<biocore::SynapseStorageFormat> seen_col_formats;
    };

    struct StreamingProviderCtx
    {
        StreamingProviderState* state = nullptr;
    };

    Status streaming_chain_provider( const uint32_t col_id, const uint32_t col_neurons,
                                     const biocore::SynapseStorageFormat col_format,
                                     biocore::AdexTier1Topology& out_topo,
                                     const void* const ctx ) noexcept
    {
        const auto* const wrap = static_cast<const StreamingProviderCtx*>( ctx );
        StreamingProviderState* const st = ( wrap != nullptr ) ? wrap->state : nullptr;
        if ( st == nullptr )
        {
            return Status( Errc::Invalid, "null provider ctx" );
        }
        if ( out_topo.n_neurons != 0u || !out_topo.csr_row_ptr.empty() ||
             !out_topo.csr_syn_packed.empty() )
        {
            st->saw_dirty_out_topo = true;
        }
        ++st->call_count;
        try
        {
            st->seen_col_ids.push_back( col_id );
            st->seen_col_neurons.push_back( col_neurons );
            st->seen_col_formats.push_back( col_format );
        }
        catch ( const std::bad_alloc& )
        {
            return Status( Errc::NoMemory, "test provider alloc failed" );
        }
        if ( st->fail_at_col >= 0 && col_id == static_cast<uint32_t>( st->fail_at_col ) )
        {
            return Status( Errc::NoMemory, "injected streaming provider failure" );
        }
        const uint32_t topo_n =
            ( st->mismatch_n_at_col >= 0 &&
              col_id == static_cast<uint32_t>( st->mismatch_n_at_col ) )
                ? ( col_neurons + 1u )
                : col_neurons;
        const float w_pa = ( col_format == biocore::SynapseStorageFormat::Bin1bU16Col ) ? 10.0f : 30.0f;
        out_topo = make_chain_topology( topo_n, w_pa, false );
        return Status{};
    }

    biocore::ModularCortexConfig make_streaming_test_cfg( const bool use_int8_plastic ) noexcept
    {
        biocore::ModularCortexConfig cfg{};
        cfg.num_columns = 16u;
        cfg.neurons_per_col = 16u;
        cfg.fanout_per_neuron = 1u;
        cfg.ec_modules = 32u;
        cfg.ec_fanout = 2u;
        cfg.compact_weight_scale_pa = 10.0f;
        cfg.syn_format = biocore::SynapseStorageFormat::Bin1bU16Col;
        cfg.use_per_column_formats = true;
        const biocore::SynapseStorageFormat plastic_fmt =
            use_int8_plastic ? biocore::SynapseStorageFormat::Int8U16Col
                             : biocore::SynapseStorageFormat::Int4U16Col;
        for ( uint32_t c = 0u; c < 16u; ++c )
        {
            cfg.col_neurons[ c ] = 16u + ( c % 4u ) * 4u;
            const bool is_plastic = ( c >= 4u && c <= 9u );
            cfg.col_formats[ c ] = is_plastic ? plastic_fmt
                                              : biocore::SynapseStorageFormat::Bin1bU16Col;
        }
        return cfg;
    }

    void check_streaming_parity_for_cfg( TestRun& t, const biocore::ModularCortexConfig& cfg )
    {
        std::vector<biocore::AdexTier1Topology> topos;
        uint32_t total_n = 0u;
        for ( uint32_t c = 0u; c < cfg.num_columns; ++c )
        {
            const uint32_t n = biocore::resolve_column_neurons( cfg, c );
            const auto fmt = biocore::resolve_column_format( cfg, c );
            const float w_pa = ( fmt == biocore::SynapseStorageFormat::Bin1bU16Col ) ? 10.0f : 30.0f;
            topos.push_back( make_chain_topology( n, w_pa, false ) );
            total_n += n;
        }

        std::vector<uint32_t> ec_row_ptr( static_cast<size_t>( total_n ) + 1u, 0u );
        std::vector<uint64_t> ec_entries;
        const uint8_t flags = biocore::make_ec_tag_flags(
            true, true, true, biocore::EcRouteDirection::Feedforward,
            biocore::EcRouteTractClass::RichClub );
        ec_entries.push_back( biocore::pack_ec_route64(
            biocore::EcRouteFields( 2u, 5u, 2u, flags, 512, 7u ) ) );
        ec_entries.push_back( biocore::pack_ec_route64(
            biocore::EcRouteFields( 3u, 11u, 1u, flags, -256, 12u ) ) );
        for ( size_t i = 1u; i < ec_row_ptr.size(); ++i )
        {
            ec_row_ptr[ i ] = static_cast<uint32_t>( ec_entries.size() );
        }

        biocore::ModularCortexEngine eng_legacy{};
        CHECK( t, eng_legacy.init( cfg, topos, ec_row_ptr, ec_entries, nullptr ).ok() );

        std::vector<uint32_t> ec_row_ptr_io = ec_row_ptr;
        std::vector<uint64_t> ec_entries_io = ec_entries;
        const uint32_t* const orig_row_ptr = ec_row_ptr_io.data();
        const uint64_t* const orig_entries_ptr = ec_entries_io.data();

        StreamingProviderState pstate{};
        const StreamingProviderCtx pstate_ctx{ &pstate };
        biocore::ModularCortexEngine eng_stream{};
        CHECK( t, eng_stream.init_streaming( cfg, &streaming_chain_provider, &pstate_ctx,
                                             ec_row_ptr_io, ec_entries_io, nullptr )
                      .ok() );

        CHECK_EQ( t, pstate.call_count, 16u );
        CHECK( t, !pstate.saw_dirty_out_topo );
        for ( uint32_t c = 0u; c < 16u; ++c )
        {
            CHECK_EQ( t, pstate.seen_col_ids[ c ], c );
            CHECK_EQ( t, pstate.seen_col_neurons[ c ], cfg.col_neurons[ c ] );
            CHECK( t, pstate.seen_col_formats[ c ] == cfg.col_formats[ c ] );
        }
        CHECK( t, eng_stream.ec_row_ptr_data() == orig_row_ptr );
        CHECK( t, eng_stream.ec_entries_data() == orig_entries_ptr );
        CHECK( t, ec_row_ptr_io.empty() );
        CHECK( t, ec_entries_io.empty() );
        CHECK( t, eng_stream.allocated_csr_bytes() > 0uLL );
        CHECK( t, eng_stream.allocated_ec_bytes() > 0uLL );
        CHECK( t, eng_stream.allocated_delay_ring_bytes() > 0uLL );

        const biocore::AdexTier1StepConfig scfg{};
        for ( uint32_t tick = 0u; tick < 20u; ++tick )
        {
            if ( tick < 6u )
            {
                CHECK( t, eng_legacy.inject_column_current_pa( 0u, 0u, 2500.0f ).ok() );
                CHECK( t, eng_stream.inject_column_current_pa( 0u, 0u, 2500.0f ).ok() );
                CHECK( t, eng_legacy.inject_column_current_pa( 6u, 0u, 2500.0f ).ok() );
                CHECK( t, eng_stream.inject_column_current_pa( 6u, 0u, 2500.0f ).ok() );
            }
            biocore::ModularCortexStepMetrics m_leg{};
            biocore::ModularCortexStepMetrics m_str{};
            CHECK( t, eng_legacy.step( scfg, m_leg ).ok() );
            CHECK( t, eng_stream.step( scfg, m_str ).ok() );
            CHECK_EQ( t, m_str.total_spikes, m_leg.total_spikes );
            CHECK_EQ( t, m_str.total_active_neurons, m_leg.total_active_neurons );
            CHECK_EQ( t, m_str.ec_routes_dispatched, m_leg.ec_routes_dispatched );
            CHECK_EQ( t, m_str.ec_routes_delivered, m_leg.ec_routes_delivered );
            CHECK_EQ( t, m_str.dirty_modules_marked, m_leg.dirty_modules_marked );
            CHECK_EQ( t, m_str.sat_flag_or, m_leg.sat_flag_or );
        }
        for ( uint32_t c = 0u; c < 16u; ++c )
        {
            const uint32_t n = eng_legacy.column_neurons( c );
            for ( uint32_t i = 0u; i < n; ++i )
            {
                CHECK_EQ( t, eng_stream.column_core( c )->hot_vw()[ i ],
                          eng_legacy.column_core( c )->hot_vw()[ i ] );
                CHECK_EQ( t, eng_stream.column_core( c )->hot_i()[ i ],
                          eng_legacy.column_core( c )->hot_i()[ i ] );
            }
        }
    }

    void check_streaming_init_bit_exact_parity_and_zero_copy_ec( TestRun& t )
    {
        check_streaming_parity_for_cfg( t, make_streaming_test_cfg( false ) );
        check_streaming_parity_for_cfg( t, make_streaming_test_cfg( true ) );
    }

    void check_streaming_init_fail_closed_and_atomic_zero_mutation( TestRun& t )
    {
        const biocore::ModularCortexConfig cfg = make_streaming_test_cfg( true );
        uint32_t total_n = 0u;
        for ( uint32_t c = 0u; c < cfg.num_columns; ++c )
        {
            total_n += biocore::resolve_column_neurons( cfg, c );
        }

        std::vector<uint32_t> empty_rp;
        std::vector<uint64_t> empty_ent;
        StreamingProviderState ok_state{};
        const StreamingProviderCtx ok_state_ctx{ &ok_state };
        biocore::ModularCortexEngine eng{};
        CHECK( t, eng.init_streaming( cfg, &streaming_chain_provider, &ok_state_ctx, empty_rp,
                                      empty_ent, nullptr )
                      .ok() );
        CHECK_EQ( t, eng.init_generation(), 1uLL );
        CHECK( t, eng.ec_row_ptr_data() != nullptr );
        CHECK( t, eng.ec_entries_data() == nullptr );

        std::vector<uint32_t> ec_rp( static_cast<size_t>( total_n ) + 1u, 0u );
        std::vector<uint64_t> ec_ent = {
            biocore::pack_ec_route64( biocore::EcRouteFields( 1u, 2u, 1u, 0u, 64, 0u ) ),
        };
        for ( size_t i = 1u; i < ec_rp.size(); ++i )
        {
            ec_rp[ i ] = 1u;
        }
        const uint32_t* const rp_ptr = ec_rp.data();
        const uint64_t* const ent_ptr = ec_ent.data();

        CHECK( t, !eng.init_streaming( cfg, nullptr, nullptr, ec_rp, ec_ent, nullptr ).ok() );
        CHECK_EQ( t, eng.init_generation(), 1uLL );
        CHECK( t, ec_rp.data() == rp_ptr && ec_ent.data() == ent_ptr );

        std::vector<uint32_t> bad_rp = { 0u, 1u };
        StreamingProviderState fast_fail_state{};
        const StreamingProviderCtx fast_fail_state_ctx{ &fast_fail_state };
        CHECK( t, !eng.init_streaming( cfg, &streaming_chain_provider, &fast_fail_state_ctx, bad_rp,
                                       ec_ent, nullptr )
                       .ok() );
        CHECK_EQ( t, fast_fail_state.call_count, 0u );
        CHECK_EQ( t, eng.init_generation(), 1uLL );
        CHECK( t, ec_ent.data() == ent_ptr );

        StreamingProviderState mid_fail_state{};
        const StreamingProviderCtx mid_fail_state_ctx{ &mid_fail_state };
        mid_fail_state.fail_at_col = 3;
        CHECK( t, !eng.init_streaming( cfg, &streaming_chain_provider, &mid_fail_state_ctx, ec_rp,
                                       ec_ent, nullptr )
                       .ok() );
        CHECK_EQ( t, mid_fail_state.call_count, 4u );
        CHECK_EQ( t, eng.init_generation(), 1uLL );
        CHECK( t, ec_rp.data() == rp_ptr && ec_ent.data() == ent_ptr );
        CHECK_EQ( t, ec_ent.size(), 1u );

        StreamingProviderState mismatch_state{};
        const StreamingProviderCtx mismatch_state_ctx{ &mismatch_state };
        mismatch_state.mismatch_n_at_col = 2;
        CHECK( t, !eng.init_streaming( cfg, &streaming_chain_provider, &mismatch_state_ctx, ec_rp,
                                       ec_ent, nullptr )
                       .ok() );
        CHECK_EQ( t, mismatch_state.call_count, 3u );
        CHECK_EQ( t, eng.init_generation(), 1uLL );
        CHECK( t, ec_rp.data() == rp_ptr && ec_ent.data() == ent_ptr );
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
    check_heterogeneous_columns_engine( t );
    check_sparse_ec_bitset_delivery_and_reset( t );
    check_per_column_format_override_and_fallback( t );
    check_int8_quant_and_fp64_exact( t );
    check_int8_b1_plus_d_300k_budget_and_runtime( t );
    check_streaming_init_bit_exact_parity_and_zero_copy_ec( t );
    check_streaming_init_fail_closed_and_atomic_zero_mutation( t );
}
