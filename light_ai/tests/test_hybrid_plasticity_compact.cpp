// SPDX-License-Identifier: MIT
// Opt-in hybrid plasticity profiles (PR-HYBRID-PLASTICITY-COMPACT): exact bytes, split budget checks, the two-shard
// eligibility table, post-init allocation, the harness flag, and no effect on the cortex or on Tier-0.
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "biocore/adex_tier1_event_qos.hpp"
#include "biocore/aosoa16_layout.hpp"
#include "biocore/area_registry.hpp"
#include "biocore/basal_ganglia.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/hybrid_bridge.hpp"
#include "biocore/hybrid_plasticity.hpp"
#include "biocore/modular_cortex_scale.hpp"
#include "biocore/ocl_kernel_abi.hpp"
#include "biocore/sparse_elig_table.hpp"
#include "check.hpp"
#include "suite_runner.hpp"
#include "training_harness_cli.hpp"
#include "training_rss_probe.hpp"

namespace
{
    using Profile = biocore::HybridPlasticityProfile;

    constexpr uint64_t kU64Max = std::numeric_limits<uint64_t>::max();
    constexpr uint64_t kCompactBytes = 48049408uLL;
    constexpr uint64_t kFullBytes = 79122688uLL;
    constexpr uint64_t kTrueStrippedRssBytes = 819577487uLL;  // 781.61 MiB (docs/state.md).
    constexpr uint64_t kCortexCapBytes = biocore::kCoolPiConservativeCortexCapBytes;
    constexpr uint64_t kCap1000Bytes = 1048576000uLL;
    constexpr uint32_t kExtraEcFirstKey = 12000000u;  // Extra EC edges follow the 12M base edges.

    static_assert( sizeof( biocore::CompactDeltaEntry ) == 6u && alignof( biocore::CompactDeltaEntry ) == 2u );
    static_assert( sizeof( biocore::EcRouteFields ) == 8u && sizeof( biocore::SparseEligEntry ) == 8u );
    static_assert( biocore::kHybridT0CorticalCount == 208u && biocore::kOclTickNeuronKernelArgs == 40u );

    bool ring_topology( const uint32_t n, biocore::AdexTier1Topology& out )
    {
        return biocore::build_balanced_kwta_topology( n, 4u, 0.0f, out );
    }

    Status ring_provider( const uint32_t /*col_id*/, const uint32_t col_neurons, const biocore::SynapseStorageFormat /*fmt*/,
                          biocore::AdexTier1Topology& out_topo, const void* /*ctx*/ ) noexcept
    {
        return ring_topology( col_neurons, out_topo ) ? Status{} : Status( Errc::NoMemory, "test topology" );
    }

    // Profile A1 columns with neuron counts divided by scale_divisor, a fanout of 4 and no base EC table: the sizes the
    // plasticity buffers depend on are real at divisor 1, the synapses are not.
    bool init_engine( const uint32_t scale_divisor, biocore::ModularCortexEngine& engine )
    {
        biocore::ModularCortexConfig cfg{};
        cfg.num_columns = biocore::kAreaRegistryCount;
        cfg.fanout_per_neuron = 4u;
        cfg.ec_modules = 0u;
        cfg.ec_fanout = 0u;
        cfg.use_per_column_formats = true;
        const auto specs = biocore::make_profile_a1_specs();
        for ( uint32_t c = 0u; c < biocore::kAreaRegistryCount; ++c )
        {
            cfg.col_neurons[ c ] = ( specs[ c ].n_neurons / scale_divisor / 16u ) * 16u;
            cfg.col_formats[ c ] = specs[ c ].syn_format;
        }
        cfg.neurons_per_col = cfg.col_neurons[ 0u ];
        std::vector<uint32_t> ec_row_ptr;
        std::vector<uint64_t> ec_entries;
        return engine.init_streaming( cfg, &ring_provider, nullptr, ec_row_ptr, ec_entries, nullptr ).ok();
    }

    void check_exact_bytes( TestRun& t )
    {
        const auto compact = biocore::hybrid_plasticity_bytes( 135168u, biocore::hybrid_plasticity_spec( Profile::kCompact ) );
        CHECK_EQ( t, compact.delta_bytes, 25952256uLL );
        CHECK_EQ( t, compact.extra_ec_bytes, 20000000uLL );
        CHECK_EQ( t, compact.elig_extension_bytes, 2097152uLL );
        CHECK_EQ( t, compact.total_bytes, kCompactBytes );
        const auto full = biocore::hybrid_plasticity_bytes( 135168u, biocore::hybrid_plasticity_spec( Profile::kFull ) );
        CHECK_EQ( t, full.delta_bytes, 38928384uLL );
        CHECK_EQ( t, full.extra_ec_bytes, 36000000uLL );
        CHECK_EQ( t, full.elig_extension_bytes, 4194304uLL );
        CHECK_EQ( t, full.total_bytes, kFullBytes );
        CHECK_EQ( t, full.total_bytes - compact.total_bytes, 31073280uLL );
        CHECK_EQ( t, biocore::hybrid_plasticity_delta_bytes( Profile::kDisabled ), 0uLL );

        for ( const Profile p : { Profile::kCompact, Profile::kFull } )
        {
            const biocore::HybridPlasticitySpec spec = biocore::hybrid_plasticity_spec( p );
            CHECK_EQ( t, spec.extra_ec_speech_edges, spec.extra_ec_vision_edges * 4u );
        }

        // The neuron count is the one of the live Profile A1 registry, and no column exceeds the hot budget.
        biocore::AreaRegistry reg;
        CHECK( t, reg.init_profile_a1().ok() );
        uint32_t neurons = 0u;
        for ( const biocore::CorticalAreaId area : biocore::kHybridDeltaColumns )
        {
            neurons += reg.areas()[ static_cast<size_t>( area ) ].n_neurons;
        }
        CHECK_EQ( t, neurons, biocore::kHybridDeltaNeurons );
        CHECK( t, reg.budgets().max_col_hot_sdr1_bytes <= biocore::kL2HotBudgetBytes );
        CHECK( t, reg.budgets().max_col_hot_sdr2_bytes <= biocore::kL2HotBudgetBytes );
    }

    void check_names_and_quantization( TestRun& t )
    {
        for ( const Profile p : { Profile::kDisabled, Profile::kCompact, Profile::kFull } )
        {
            Profile parsed = ( p == Profile::kFull ) ? Profile::kCompact : Profile::kFull;
            CHECK( t, biocore::parse_hybrid_plasticity_profile( biocore::hybrid_plasticity_profile_name( p ), parsed ) );
            CHECK( t, parsed == p );
        }
        for ( const char* const bad : { "", "Compact", "compact ", "fulll", "1", "unknown" } )
        {
            Profile parsed = Profile::kCompact;
            CHECK( t, !biocore::parse_hybrid_plasticity_profile( bad, parsed ) );
            CHECK( t, parsed == Profile::kCompact );
        }

        CHECK_EQ( t, biocore::quantize_compact_delta( 1.0f ), 8192 );
        CHECK_EQ( t, biocore::quantize_compact_delta( -0.25f ), -2048 );
        CHECK_EQ( t, biocore::quantize_compact_delta( 4.0f ), 32767 );
        CHECK_EQ( t, biocore::quantize_compact_delta( -4.0f ), -32768 );
        CHECK_EQ( t, biocore::quantize_compact_delta( std::numeric_limits<float>::infinity() ), 32767 );
        CHECK_EQ( t, biocore::quantize_compact_delta( -std::numeric_limits<float>::infinity() ), -32768 );
        CHECK_EQ( t, biocore::quantize_compact_delta( std::numeric_limits<float>::quiet_NaN() ), 0 );
        for ( int32_t q = -32768; q <= 32767; q += 257 )
        {
            const auto q16 = static_cast<int16_t>( q );
            CHECK_EQ( t, biocore::quantize_compact_delta( biocore::dequantize_compact_delta( q16 ) ), q16 );
        }
    }

    void check_cortex_budget( TestRun& t )
    {
        const uint64_t base = kTrueStrippedRssBytes;
        CHECK( t, biocore::check_cortex_ram_budget( base, Profile::kCompact, kCortexCapBytes ).ok() );
        CHECK( t, biocore::check_cortex_ram_budget( base, Profile::kCompact, kCap1000Bytes ).ok() );
        constexpr uint64_t cap850 = 891289600uLL;
        CHECK( t, biocore::check_cortex_ram_budget( base, Profile::kDisabled, cap850 ).ok() );
        CHECK( t, biocore::check_cortex_ram_budget( base, Profile::kCompact, cap850 ).ok() );
        CHECK( t, biocore::check_cortex_ram_budget( base, Profile::kFull, cap850 ).code() == Errc::NoMemory );

        // The edge is exact, and huge values do not wrap around to a small sum.
        CHECK( t, biocore::check_cortex_ram_budget( 1000uLL, Profile::kCompact, 1000uLL + kCompactBytes ).ok() );
        CHECK( t, !biocore::check_cortex_ram_budget( 1001uLL, Profile::kCompact, 1000uLL + kCompactBytes ).ok() );
        CHECK( t, !biocore::check_cortex_ram_budget( kU64Max, Profile::kCompact, kCortexCapBytes ).ok() );
        CHECK( t, !biocore::check_cortex_ram_budget( kU64Max - 1uLL, Profile::kFull, kU64Max ).ok() );
        CHECK( t, biocore::check_cortex_ram_budget( kU64Max, Profile::kDisabled, kU64Max ).ok() );
        CHECK( t, !biocore::check_cortex_ram_budget( 0uLL, Profile::kCompact, 0uLL ).ok() );
        const auto unknown = static_cast<Profile>( 3u );
        CHECK( t, biocore::check_cortex_ram_budget( 0uLL, unknown, kU64Max ).code() == Errc::Invalid );
        CHECK( t, biocore::check_process_rss_budget( 0uLL, unknown, 0uLL, kU64Max ).code() == Errc::Invalid );
    }

    void check_process_budget( TestRun& t )
    {
        const uint64_t base = kTrueStrippedRssBytes;
        constexpr uint64_t runtime176 = 184549376uLL;
        constexpr uint64_t cap1150 = 1205862400uLL;
        CHECK( t, biocore::check_process_rss_budget( base, Profile::kCompact, 0uLL, kCap1000Bytes ).ok() );
        CHECK( t, biocore::check_process_rss_budget( base, Profile::kCompact, runtime176, cap1150 ).ok() );
        for ( const Profile p : { Profile::kCompact, Profile::kFull } )
        {
            CHECK( t, biocore::check_process_rss_budget( base, p, runtime176, kCap1000Bytes ).code() == Errc::NoMemory );
        }
        // Fits the cortex cap and not the process cap: the two checks are independent.
        CHECK( t, biocore::check_cortex_ram_budget( base, Profile::kCompact, kCortexCapBytes ).ok() );

        const uint64_t sum = 1000uLL + kFullBytes + 77uLL;
        CHECK( t, biocore::check_process_rss_budget( 1000uLL, Profile::kFull, 77uLL, sum ).ok() );
        CHECK( t, !biocore::check_process_rss_budget( 1000uLL, Profile::kFull, 77uLL, sum - 1uLL ).ok() );
        CHECK( t, !biocore::check_process_rss_budget( 1000uLL, Profile::kFull, kU64Max, kCap1000Bytes ).ok() );
        CHECK( t, !biocore::check_process_rss_budget( kU64Max, Profile::kFull, 1uLL, kU64Max ).ok() );
    }

    void check_table_slot_counts( TestRun& t )
    {
        biocore::SparseEligibilityTable tbl{};
        CHECK( t, tbl.init( 262144u ).ok() );
        CHECK_EQ( t, tbl.capacity(), 262144u );
        CHECK_EQ( t, tbl.load_threshold(), 196608u );
        CHECK_EQ( t, tbl.memory_bytes(), 2097152uLL );
        CHECK( t, tbl.update( 5u, 100, 0u ) );
        // 786432 = 2^19 + 2^18 is no bit mask: a single table of that size is refused, and nothing changes.
        for ( const uint32_t bad : { 0u, 1u, 32u, 65u, 786432u, 1048576u, 0x80000000u } )
        {
            CHECK( t, tbl.init( bad ).code() == Errc::Invalid );
        }
        int16_t q = 0;
        CHECK_EQ( t, tbl.capacity(), 262144u );
        CHECK( t, tbl.lookup( 5u, q ) && q == 100 );
    }

    // Distinct keys spread like EC edge indices over the 14.5M base + compact edges.
    uint32_t edge_key( const uint32_t i )
    {
        return static_cast<uint32_t>( ( static_cast<uint64_t>( i ) * 7919uLL ) % 14500000uLL );
    }

    void check_shards_under_load( TestRun& t, const uint32_t extension_slots )
    {
        biocore::SparseEligibilityTable base{};
        biocore::SparseEligibilityTable extension{};
        CHECK( t, base.init().ok() );
        CHECK( t, extension.init( extension_slots ).ok() );
        biocore::ShardedSparseEligTable both( base, extension );
        const uint32_t slots = biocore::kSparseEligSlots + extension_slots;
        CHECK_EQ( t, both.capacity(), slots );
        const biocore::SparseEligEntry* const base_slots = base.slots_data();
        const biocore::SparseEligEntry* const extension_ptr = extension.slots_data();

        // 74% of all slots: just below the 75% limit at which each shard starts to evict.
        const uint32_t keys = static_cast<uint32_t>( ( static_cast<uint64_t>( slots ) * 74uLL ) / 100uLL );
        uint32_t refused = 0u;
        for ( uint32_t i = 0u; i < keys; ++i )
        {
            const auto value = static_cast<int16_t>( 1u + ( i % 1000u ) );
            refused += both.update( edge_key( i ), value, 0u ) ? 0u : 1u;
        }
        CHECK_EQ( t, refused, 0u );
        // The fill is balanced, so the keys fit: at most a handful of full probe chains evict.
        const uint64_t evicted = base.eviction_count() + extension.eviction_count();
        CHECK( t, evicted <= 10uLL );
        CHECK_EQ( t, both.active_count() + static_cast<uint32_t>( evicted ), keys );
        CHECK( t, std::fabs( static_cast<double>( base.active_count() ) / biocore::kSparseEligSlots - 0.74 ) < 0.005 );
        CHECK( t, std::fabs( static_cast<double>( extension.active_count() ) / extension_slots - 0.74 ) < 0.005 );

        uint32_t found = 0u;
        uint32_t wrong = 0u;
        for ( uint32_t i = 0u; i < keys; ++i )
        {
            int16_t q = 0;
            const bool hit = both.lookup( edge_key( i ), q );
            found += hit ? 1u : 0u;
            wrong += ( hit && q != static_cast<int16_t>( 1u + ( i % 1000u ) ) ) ? 1u : 0u;
        }
        CHECK_EQ( t, found + static_cast<uint32_t>( evicted ), keys );
        CHECK_EQ( t, wrong, 0u );

        const uint32_t active = both.active_count();
        CHECK_EQ( t, both.decay_all( 0.0f ), active );
        CHECK_EQ( t, both.active_count(), 0u );
        CHECK( t, base.slots_data() == base_slots && extension.slots_data() == extension_ptr );
    }

    void check_without_extension( TestRun& t )
    {
        biocore::SparseEligibilityTable plain{};
        biocore::SparseEligibilityTable base{};
        biocore::SparseEligibilityTable none{};
        CHECK( t, plain.init().ok() && base.init().ok() );
        biocore::ShardedSparseEligTable sharded( base, none );
        CHECK_EQ( t, sharded.capacity(), biocore::kSparseEligSlots );
        uint32_t routed_away = 0u;
        for ( uint32_t i = 0u; i < 450000u; ++i )  // Past the 75% limit: evictions are part of the comparison.
        {
            const auto epoch = static_cast<uint8_t>( i >> 12u );
            static_cast<void>( plain.update( edge_key( i ), 77, epoch ) );
            static_cast<void>( sharded.update( edge_key( i ), 77, epoch ) );
            routed_away += sharded.routes_to_extension( edge_key( i ) ) ? 1u : 0u;
        }
        CHECK_EQ( t, routed_away, 0u );
        CHECK( t, plain.eviction_count() > 0uLL );
        CHECK_EQ( t, base.eviction_count(), plain.eviction_count() );
        CHECK_EQ( t, plain.decay_all( 0.9f ), sharded.decay_all( 0.9f ) );
        uint32_t different = 0u;
        for ( uint32_t s = 0u; s < biocore::kSparseEligSlots; ++s )
        {
            const biocore::SparseEligEntry& a = plain.slots_data()[ s ];
            const biocore::SparseEligEntry& b = base.slots_data()[ s ];
            const bool same = a.key == b.key && a.elig_q114 == b.elig_q114 && a.state == b.state && a.age_epoch == b.age_epoch;
            different += same ? 0u : 1u;
        }
        CHECK_EQ( t, different, 0u );

        // Two tables without storage refuse, they do not index anything.
        biocore::ShardedSparseEligTable empty( none, none );
        int16_t q = 0;
        uint32_t updated = 7u;
        std::vector<uint64_t> no_entries;
        CHECK( t, !empty.update( 1u, 1, 0u ) && !empty.lookup( 1u, q ) );
        CHECK( t, empty.apply_da_modulation( 0.1f, 0.1f, no_entries, updated ).code() == Errc::Invalid );
        CHECK_EQ( t, updated, 7u );
    }

    void check_da_modulation_of_extra_edges( TestRun& t )
    {
        biocore::SparseEligibilityTable base{};
        biocore::HybridPlasticityBuffers bufs{};
        biocore::ModularCortexEngine engine{};
        CHECK( t, base.init().ok() && init_engine( 100u, engine ) );
        CHECK( t, bufs.init( engine, Profile::kCompact, 100u, kCortexCapBytes ).ok() );
        biocore::ShardedSparseEligTable elig( base, bufs.elig_extension_mut() );

        const uint8_t learnable = biocore::make_ec_tag_flags(
            true, true, true, biocore::EcRouteDirection::Feedforward, biocore::EcRouteTractClass::RichClub );
        std::vector<uint64_t>& edges = bufs.extra_ec_entries_mut();
        constexpr uint32_t used = 1000u;
        uint32_t in_extension = 0u;
        for ( uint32_t i = 0u; i < used; ++i )
        {
            const int16_t weight = ( i % 2u == 0u ) ? static_cast<int16_t>( 256 ) : static_cast<int16_t>( -256 );
            edges[ i ] = biocore::pack_ec_route64( biocore::EcRouteFields( 1u, 1u, 1u, learnable, weight, 0u ) );
            CHECK( t, elig.update( kExtraEcFirstKey + i, 16384, 0u ) );
            in_extension += elig.routes_to_extension( kExtraEcFirstKey + i ) ? 1u : 0u;
        }
        CHECK( t, in_extension > 0u && in_extension < used );
        CHECK( t, elig.update( used, 16384, 0u ) );  // A base edge: outside [first_key, ...), so never touched below.

        uint32_t updated = 0u;
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        CHECK( t, elig.apply_da_modulation( nan_f, 1.0f, edges, updated, kExtraEcFirstKey ).code() == Errc::Invalid );
        CHECK_EQ( t, updated, 0u );
        // da_delta is clamped to 0.25: 256 + 0.25 * 128 = 288. A gain of 10 gives the same step as 0.25.
        CHECK( t, elig.apply_da_modulation( 10.0f, 1.0f, edges, updated, kExtraEcFirstKey ).ok() );
        CHECK_EQ( t, updated, used );
        uint32_t wrong = 0u;
        for ( uint32_t i = 0u; i < used; ++i )
        {
            const int16_t expected = ( i % 2u == 0u ) ? static_cast<int16_t>( 288 ) : static_cast<int16_t>( -224 );
            wrong += ( biocore::unpack_ec_route64( edges[ i ] ).weight_q == expected ) ? 0u : 1u;
        }
        CHECK_EQ( t, wrong, 0u );
        CHECK_EQ( t, edges[ used ], 0uLL );
    }

    void check_disabled_is_empty( TestRun& t )
    {
        const biocore::ModularCortexEngine no_engine{};
        biocore::HybridPlasticityBuffers bufs{};
        CHECK( t, bufs.init( no_engine, Profile::kDisabled, 1u, 0uLL ).ok() );
        CHECK( t, bufs.profile() == Profile::kDisabled );
        CHECK_EQ( t, bufs.allocated_bytes().total_bytes, 0uLL );
        CHECK( t, bufs.deltas().empty() && bufs.extra_ec_entries().empty() && !bufs.elig_extension().initialized() );
        for ( uint32_t c = 0u; c <= biocore::kModularMaxColumns; ++c )
        {
            CHECK( t, bufs.delta_row( c, 0u ) == nullptr && bufs.delta_row_mut( c, 0u ) == nullptr );
        }
    }

    void check_init_refusals( TestRun& t )
    {
        biocore::HybridPlasticityBuffers bufs{};
        const biocore::ModularCortexEngine no_engine{};
        CHECK( t, bufs.init( no_engine, Profile::kCompact, 1u, kCortexCapBytes ).code() == Errc::Invalid );
        biocore::ModularCortexEngine engine{};
        CHECK( t, init_engine( 100u, engine ) );
        CHECK( t, bufs.init( engine, static_cast<Profile>( 3u ), 100u, kCortexCapBytes ).code() == Errc::Invalid );
        CHECK( t, bufs.init( engine, Profile::kCompact, 0u, kCortexCapBytes ).code() == Errc::Invalid );
        const uint64_t base = engine.budget().total_with_ec_bytes;
        CHECK( t, bufs.init( engine, Profile::kCompact, 100u, base ).code() == Errc::NoMemory );
        CHECK( t, bufs.profile() == Profile::kDisabled );
        CHECK_EQ( t, bufs.allocated_bytes().total_bytes, 0uLL );
        CHECK_EQ( t, bufs.spec().delta_slots_per_neuron, 0u );

        // The cap is exact; a second init is refused and keeps the first buffers.
        CHECK( t, bufs.init( engine, Profile::kCompact, 100u, kCortexCapBytes ).ok() );
        const uint64_t bytes = bufs.allocated_bytes().total_bytes;
        biocore::HybridPlasticityBuffers edge{};
        CHECK( t, edge.init( engine, Profile::kCompact, 100u, base + bytes - 1uLL ).code() == Errc::NoMemory );
        CHECK( t, edge.init( engine, Profile::kCompact, 100u, base + bytes ).ok() );
        const biocore::CompactDeltaEntry* const first = bufs.deltas().data();
        CHECK( t, bufs.init( engine, Profile::kFull, 100u, kCortexCapBytes ).code() == Errc::Invalid );
        CHECK( t, bufs.deltas().data() == first && bufs.allocated_bytes().total_bytes == bytes );
        CHECK( t, bufs.profile() == Profile::kCompact );

        biocore::ModularCortexConfig small{};
        small.num_columns = 4u;
        small.neurons_per_col = 32u;
        small.fanout_per_neuron = 4u;
        small.ec_modules = 0u;
        small.ec_fanout = 0u;
        std::vector<uint32_t> no_rows;
        std::vector<uint64_t> no_routes;
        biocore::ModularCortexEngine four_columns{};
        CHECK( t, four_columns.init_streaming( small, &ring_provider, nullptr, no_rows, no_routes, nullptr ).ok() );
        biocore::HybridPlasticityBuffers none{};
        CHECK( t, none.init( four_columns, Profile::kCompact, 1u, kCortexCapBytes ).code() == Errc::Invalid );
    }

    void check_full_scale_buffers( TestRun& t, const biocore::ModularCortexEngine& engine, const Profile profile )
    {
        biocore::HybridPlasticityBuffers bufs{};
        CHECK( t, bufs.init( engine, profile, 1u, kCortexCapBytes ).ok() );
        CHECK_EQ( t, bufs.allocated_bytes().total_bytes, biocore::hybrid_plasticity_delta_bytes( profile ) );
        CHECK_EQ( t, bufs.elig_extension().capacity(), biocore::hybrid_plasticity_spec( profile ).elig_extension_slots );

        // The rows of the seven columns tile the buffer without a gap or an overlap.
        const uint32_t slots = bufs.spec().delta_slots_per_neuron;
        const biocore::CompactDeltaEntry* expected = bufs.deltas().data();
        uint32_t misplaced = 0u;
        for ( const biocore::CorticalAreaId area : biocore::kHybridDeltaColumns )
        {
            const auto col = static_cast<uint32_t>( area );
            const uint32_t neurons = engine.column_neurons( col );
            for ( uint32_t n = 0u; n < neurons; ++n )
            {
                misplaced += ( bufs.delta_row( col, n ) == expected ) ? 0u : 1u;
                expected += slots;
            }
            CHECK( t, bufs.delta_row( col, neurons ) == nullptr );
        }
        CHECK_EQ( t, misplaced, 0u );
        CHECK( t, expected == bufs.deltas().data() + bufs.deltas().size() );
        for ( const uint32_t col : { 0u, 5u, 7u, 8u, 9u, 10u, 11u, 12u, 15u, 16u, 0xFFFFFFFFu } )
        {
            CHECK( t, bufs.delta_row( col, 0u ) == nullptr );
        }
    }

    void check_full_scale( TestRun& t )
    {
        biocore::ModularCortexEngine engine{};
        CHECK( t, init_engine( 1u, engine ) );
        check_full_scale_buffers( t, engine, Profile::kCompact );
        check_full_scale_buffers( t, engine, Profile::kFull );
    }

    // Steps two equal engines, one of them next to live and written buffers.
    void check_no_effect_on_cortex( TestRun& t )
    {
        biocore::ModularCortexEngine plain{};
        biocore::ModularCortexEngine with_bufs{};
        CHECK( t, init_engine( 100u, plain ) && init_engine( 100u, with_bufs ) );
        biocore::HybridPlasticityBuffers bufs{};
        CHECK( t, bufs.init( with_bufs, Profile::kCompact, 100u, kCortexCapBytes ).ok() );
        const biocore::CompactDeltaEntry* const deltas_ptr = bufs.deltas().data();
        const uint64_t* const ec_ptr = bufs.extra_ec_entries().data();
        const biocore::SparseEligEntry* const elig_ptr = bufs.elig_extension().slots_data();
        const uint64_t bytes = bufs.allocated_bytes().total_bytes;

        uint32_t spikes = 0u;
        uint32_t different = 0u;
        for ( uint32_t step = 0u; step < 200u; ++step )
        {
            for ( uint32_t n = 0u; n < 32u; ++n )
            {
                CHECK( t, plain.inject_column_current_pa( 2u, n, 900.0f ).ok() );
                CHECK( t, with_bufs.inject_column_current_pa( 2u, n, 900.0f ).ok() );
                biocore::CompactDeltaEntry* const row = bufs.delta_row_mut( 2u, n );
                CHECK( t, row != nullptr );
                if ( row == nullptr )
                {
                    return;
                }
                row[ step % 32u ].delta_q = biocore::quantize_compact_delta( 0.01f * static_cast<float>( step ) );
            }
            CHECK( t, bufs.elig_extension_mut().update( kExtraEcFirstKey + step, 50, static_cast<uint8_t>( step ) ) );
            biocore::ModularCortexStepMetrics a{};
            biocore::ModularCortexStepMetrics b{};
            CHECK( t, plain.step( biocore::AdexTier1StepConfig{}, a ).ok() );
            CHECK( t, with_bufs.step( biocore::AdexTier1StepConfig{}, b ).ok() );
            CHECK( t, b.max_col_hot_active_bytes <= biocore::kL2HotBudgetBytes );
            spikes += a.total_spikes;
            different += ( a.total_spikes == b.total_spikes && a.sat_flag_or == b.sat_flag_or ) ? 0u : 1u;
        }
        for ( uint32_t c = 0u; c < plain.num_columns(); ++c )
        {
            different += ( plain.column_core( c )->hot_vw() == with_bufs.column_core( c )->hot_vw() ) ? 0u : 1u;
            different += ( plain.column_core( c )->hot_i() == with_bufs.column_core( c )->hot_i() ) ? 0u : 1u;
        }
        CHECK( t, spikes > 0u );
        CHECK_EQ( t, different, 0u );
        CHECK( t, bufs.deltas().data() == deltas_ptr && bufs.extra_ec_entries().data() == ec_ptr );
        CHECK( t, bufs.elig_extension().slots_data() == elig_ptr );
        CHECK_EQ( t, bufs.allocated_bytes().total_bytes, bytes );
    }

    biocore::StateDigest run_tier0( TestRun& t, biocore::CpuNeonFp64Backend& backend )
    {
        biocore::BioBackendInitConfig cfg{};
        cfg.active_neurons = 256u;
        cfg.active_compartments = 1280u;
        cfg.active_synapses = 10240u;
        CHECK( t, backend.init( cfg ).ok() );
        const std::array<uint16_t, 4> neurons = { 1u, 17u, 100u, 207u };
        const std::array<float, 4> currents = { 2.0f, 2.0f, 2.0f, 2.0f };
        biocore::SensorySpikeBatch batch{};
        batch.neuron_indices = neurons.data();
        batch.neuron_count = neurons.size();
        batch.input_currents_na = currents.data();
        batch.current_count = currents.size();
        biocore::FastStepConfig step{};
        step.da_delta = 0.25f;
        for ( uint32_t i = 0u; i < 200u; ++i )
        {
            biocore::FastStepMetrics m{};
            CHECK( t, backend.step_fused( step, batch, -1, -1, m ).ok() );
            CHECK( t, m.ion_drift_max <= 1.0e-9 && m.nan_inf_detected == 0u );
            CHECK( t, m.w_hot_bytes <= biocore::kL2HotBudgetBytes );
        }
        return backend.compute_state_digest();
    }

    // The Tier-0 invariants of the profile: ion totals, no NaN/Inf, the locked slice [208, 256).
    void check_tier0_unchanged( TestRun& t )
    {
        biocore::CpuNeonFp64Backend alone{};
        const biocore::StateDigest before = run_tier0( t, alone );
        biocore::ModularCortexEngine engine{};
        biocore::HybridPlasticityBuffers bufs{};
        CHECK( t, init_engine( 100u, engine ) );
        CHECK( t, bufs.init( engine, Profile::kFull, 100u, kCortexCapBytes ).ok() );
        biocore::CpuNeonFp64Backend beside{};
        const biocore::StateDigest after = run_tier0( t, beside );
        CHECK_EQ( t, before.fnv1a_64, after.fnv1a_64 );
        CHECK_EQ( t, before.crc32c, after.crc32c );
        CHECK( t, after.ion_drift_max <= 1.0e-9 );
        CHECK_EQ( t, static_cast<uint32_t>( biocore::kBgMotorSliceBegin ), biocore::kHybridT0CorticalCount );
        CHECK_EQ( t, static_cast<uint32_t>( biocore::kBgMotorSliceEnd ), 256u );
        CHECK( t, alone.syn_structural_lock_view() == beside.syn_structural_lock_view() );
        uint32_t locked_words = 0u;
        for ( const uint64_t word : beside.syn_structural_lock_view() )
        {
            locked_words += ( word != 0uLL ) ? 1u : 0u;
        }
        CHECK( t, locked_words > 0u );
    }

    bool parse( const std::vector<const char*>& extra, training::TrainingCliArgs& out )
    {
        std::vector<const char*> argv = { "training_harness" };
        argv.insert( argv.end(), extra.begin(), extra.end() );
        return training::parse_training_cli( static_cast<int>( argv.size() ), argv.data(), out );
    }

    void check_cli( TestRun& t )
    {
        struct Case
        {
            std::vector<const char*> args;
            bool ok;
            Profile profile;
        };
        const char* const flag = "--plasticity-profile";
        const std::vector<Case> cases = {
            { { "--measure-rss-a1" }, true, Profile::kDisabled },
            { { "--measure-rss-a1", flag, "disabled" }, true, Profile::kDisabled },
            { { "--measure-rss-a1", flag, "compact" }, true, Profile::kCompact },
            { { flag, "full", "--rss-profile", "b1d" }, true, Profile::kFull },
            { { "--measure-rss-a1", "--trace-format", "none", flag, "compact" }, true, Profile::kCompact },
            { { "--measure-rss-a1", "--trace-format", "int16", flag, "disabled" }, true, Profile::kDisabled },
            { { "--config", "a.ini", "--input", "a.bion" }, true, Profile::kDisabled },
            { { "--config", "a.ini", "--input", "a.bion", flag, "disabled" }, true, Profile::kDisabled },
            { { "--measure-rss-a1", flag, "Compact" }, false, Profile::kDisabled },
            { { "--measure-rss-a1", flag, "" }, false, Profile::kDisabled },
            { { "--measure-rss-a1", flag }, false, Profile::kDisabled },
            { { "--measure-rss-a1", "--trace-format", "int16", flag, "compact" }, false, Profile::kCompact },
            { { "--measure-rss-a1", "--trainable-synapses", "10", flag, "full" }, false, Profile::kFull },
            { { "--config", "a.ini", "--input", "a.bion", flag, "compact" }, false, Profile::kCompact },
            { { "--check-lesson", "a.csv", flag, "full" }, false, Profile::kFull },
            { { flag, "compact" }, false, Profile::kCompact },
        };
        for ( const Case& c : cases )
        {
            training::TrainingCliArgs out{};
            CHECK_EQ( t, parse( c.args, out ), c.ok );
            CHECK( t, out.plasticity_profile == c.profile );
        }
    }

    void check_rss_probe( TestRun& t )
    {
        training::A1RssProbeOptions opts{};
        opts.scale_divisor = 100u;
        training::A1RssProbeReport off{};
        CHECK( t, training::run_profile_a1_rss_probe( opts, off ).ok() );
        CHECK_EQ( t, off.plasticity_allocated.total_bytes, 0uLL );
        CHECK_EQ( t, off.after_plasticity_touch.vm_rss_bytes, 0uLL );
        CHECK( t, training::format_a1_rss_probe_json( off ).find( "plasticity" ) == std::string::npos );

        opts.plasticity_profile = Profile::kCompact;
        training::A1RssProbeReport on{};
        CHECK( t, training::run_profile_a1_rss_probe( opts, on ).ok() );
        CHECK( t, on.plasticity_profile == Profile::kCompact );
        CHECK_EQ( t, on.plasticity_allocated.extra_ec_bytes, 200000uLL );
        CHECK_EQ( t, on.plasticity_allocated.elig_extension_bytes, 2048uLL * 8uLL );
        CHECK_EQ( t, on.cortex_memory_bytes, off.cortex_memory_bytes );
        CHECK( t, on.after_plasticity_touch.vm_rss_bytes > 0uLL );
        const std::string json = training::format_a1_rss_probe_json( on );
        CHECK( t, json.find( "\"plasticity_profile\":\"compact\"" ) != std::string::npos );
        CHECK( t, json.find( "\"after_plasticity_touch\":{" ) != std::string::npos );
        CHECK( t, json.back() == '}' );

        training::A1RssProbeReport kept{};
        kept.total_neurons = 42u;
        opts.trace_format = training::RssProbeTraceFormat::Int16;
        CHECK( t, training::run_profile_a1_rss_probe( opts, kept ).code() == Errc::Invalid );
        opts.trace_format = training::RssProbeTraceFormat::None;
        opts.include_ec = false;
        CHECK( t, training::run_profile_a1_rss_probe( opts, kept ).code() == Errc::Invalid );
        opts.include_ec = true;
        opts.plasticity_profile = static_cast<Profile>( 3u );
        CHECK( t, training::run_profile_a1_rss_probe( opts, kept ).code() == Errc::Invalid );
        CHECK_EQ( t, kept.total_neurons, 42u );
    }
}  // namespace

void test_hybrid_plasticity_compact( TestRun& t )
{
    check_exact_bytes( t );
    check_names_and_quantization( t );
    check_cortex_budget( t );
    check_process_budget( t );
    check_table_slot_counts( t );
    check_shards_under_load( t, 262144u );
    check_shards_under_load( t, 524288u );
    check_without_extension( t );
    check_da_modulation_of_extra_edges( t );
    check_disabled_is_empty( t );
    check_init_refusals( t );
    check_full_scale( t );
    check_no_effect_on_cortex( t );
    check_tier0_unchanged( t );
    check_cli( t );
    check_rss_probe( t );
}
