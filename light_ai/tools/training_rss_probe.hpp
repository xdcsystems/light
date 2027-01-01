// SPDX-License-Identifier: MIT
// tools/training_rss_probe.hpp
// Read-only diagnostic RSS probe for 300K Profile A1 and B1+D + Tier-0 via ModularCortexEngine::init_streaming
// under training_harness (T12: immutable 1000 MiB cap).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <ios>
#include <limits>
#include <locale>
#include <new>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "biocore/area_registry.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/hybrid_plasticity.hpp"
#include "biocore/modular_cortex_scale.hpp"
#include "core/status.hpp"
#include "training_harness_lib.hpp"

namespace training
{
    enum class RssProbeProfile : uint8_t
    {
        ProfileA1 = 0u,   // 6 x Int4U16Col + 10 x Bin1bU16Col + 12M EC
        ProfileB1d = 1u,  // 6 x Int8U16Col + 10 x Bin1bU16Col + 12M EC
    };

    inline bool parse_rss_probe_profile( const std::string_view text, RssProbeProfile& out ) noexcept
    {
        if ( text == "a1" )
        {
            out = RssProbeProfile::ProfileA1;
            return true;
        }
        if ( text == "b1d" )
        {
            out = RssProbeProfile::ProfileB1d;
            return true;
        }
        return false;
    }

    inline const char* rss_probe_profile_name( const RssProbeProfile profile ) noexcept
    {
        return ( profile == RssProbeProfile::ProfileB1d ) ? "b1d" : "a1";
    }

    enum class RssProbeTraceFormat : uint8_t
    {
        None = 0u,
        Int16 = 1u,
        Fp32 = 2u,
    };

    inline constexpr uint64_t kDefaultTrainableSynapses = 21000000uLL;
    inline constexpr uint64_t kMaxTrainableSynapses = 21000000uLL;

    inline bool parse_rss_probe_trace_format( const std::string_view text, RssProbeTraceFormat& out ) noexcept
    {
        if ( text == "none" )
        {
            out = RssProbeTraceFormat::None;
            return true;
        }
        if ( text == "int16" )
        {
            out = RssProbeTraceFormat::Int16;
            return true;
        }
        if ( text == "fp32" )
        {
            out = RssProbeTraceFormat::Fp32;
            return true;
        }
        return false;
    }

    inline const char* rss_probe_trace_format_name( const RssProbeTraceFormat fmt ) noexcept
    {
        switch ( fmt )
        {
            case RssProbeTraceFormat::Int16:
                return "int16";
            case RssProbeTraceFormat::Fp32:
                return "fp32";
            case RssProbeTraceFormat::None:
                return "none";
        }
        return "none";
    }

    struct RssProbeSample
    {
        uint64_t vm_peak_bytes = 0uLL;
        uint64_t vm_rss_bytes = 0uLL;
        uint64_t vm_hwm_bytes = 0uLL;
        uint64_t pss_bytes = 0uLL;
        uint64_t cgroup_bytes = 0uLL;
        uint64_t effective_bytes = 0uLL;
        bool has_pss = false;
        bool has_cgroup = false;
    };

    struct A1RssProbeOptions
    {
        RssProbeProfile profile = RssProbeProfile::ProfileA1;
        RssProbeTraceFormat trace_format = RssProbeTraceFormat::None;
        uint32_t scale_divisor = 1u;
        uint64_t trainable_synapses = 0uLL;
        bool include_t0 = true;
        bool include_ec = true;
        // Not kDisabled: needs trace_format None and include_ec.
        biocore::HybridPlasticityProfile plasticity_profile = biocore::HybridPlasticityProfile::kDisabled;
    };

    struct A1RssProbeReport
    {
        RssProbeProfile profile = RssProbeProfile::ProfileA1;
        uint32_t scale_divisor = 1u;
        uint32_t total_neurons = 0u;
        uint32_t fanout_per_neuron = 0u;
        uint64_t total_edges = 0uLL;
        uint32_t int4_columns = 0u;
        uint32_t int8_columns = 0u;
        uint32_t bin1b_columns = 0u;
        uint64_t rss_limit_bytes = kDefaultRssLimitBytes;
        uint64_t cortex_memory_bytes = 0uLL;
        uint64_t budget_total_cortex_bytes = 0uLL;
        uint64_t budget_total_with_ec_bytes = 0uLL;
        uint64_t csr_allocated_bytes = 0uLL;
        uint64_t ec_allocated_bytes = 0uLL;
        uint64_t delay_ring_allocated_bytes = 0uLL;
        uint64_t ping_pong_allocated_bytes = 0uLL;
        RssProbeTraceFormat trace_format = RssProbeTraceFormat::None;
        uint64_t trainable_synapses = 0uLL;
        uint64_t delta_int16_allocated_bytes = 0uLL;
        uint64_t traces_allocated_bytes = 0uLL;
        biocore::HybridPlasticityProfile plasticity_profile = biocore::HybridPlasticityProfile::kDisabled;
        biocore::HybridPlasticityBytes plasticity_allocated {};
        uint64_t touch_checksum = 0uLL;
        RssProbeSample baseline {};
        RssProbeSample after_t0 {};
        RssProbeSample after_a1_alloc {};
        RssProbeSample after_a1_touch {};
        RssProbeSample after_deltas_traces_touch {};
        RssProbeSample after_plasticity_touch {};  // All zero for the disabled plasticity profile.
        bool within_1000mib_limit = false;
        bool fits_1000_mib_limit = false;
        int64_t headroom_bytes = 0LL;
    };

    namespace rss_probe_detail
    {
        inline constexpr uint16_t kProbeT0Neurons = 256u;
        inline constexpr uint16_t kProbeT0Comps = 1280u;
        inline constexpr uint16_t kProbeT0Synapses = 10240u;
        inline constexpr uint16_t kProbeT0MinDelay = 10u;
        inline constexpr std::size_t kPageStrideBytes = 4096u;
        inline constexpr double kBytesPerMiB = 1048576.0;

        struct StreamingTopoCtx
        {
            uint32_t fanout = 0u;
        };

        struct ScaledProbeDims
        {
            uint32_t fanout = 0u;
            uint32_t ec_modules = 0u;
            uint32_t ec_fanout = 0u;
        };

        struct ProcStatusMem
        {
            uint64_t vm_rss_bytes = 0uLL;
            uint64_t vm_hwm_bytes = 0uLL;
            uint64_t vm_peak_bytes = 0uLL;
        };

        struct DeltaTraceBuffers
        {
            std::vector<int16_t> delta_i16;
            std::vector<int16_t> traces_i16;
            std::vector<float> traces_f32;
        };

        inline Status provide_probe_column_topology( const uint32_t /*col_id*/,
                                                     const uint32_t col_neurons,
                                                     const biocore::SynapseStorageFormat /*col_format*/,
                                                     biocore::AdexTier1Topology& out_topo,
                                                     const void* const ctx ) noexcept
        {
            const auto* const pctx = static_cast<const StreamingTopoCtx*>( ctx );
            if ( pctx == nullptr )
            {
                return Status( Errc::Invalid, "null streaming topology context" );
            }
            try
            {
                if ( !biocore::build_balanced_kwta_topology( col_neurons, pctx->fanout, 0.0f, out_topo ) )
                {
                    return Status( Errc::NoMemory, "failed to build temporary column topology" );
                }
            }
            catch ( const std::bad_alloc& )
            {
                return Status( Errc::NoMemory, "out of memory building temporary column topology" );
            }
            return {};
        }

        inline bool parse_proc_kib_field( const std::string_view text,
                                          const std::string_view key,
                                          uint64_t& out_bytes ) noexcept
        {
            std::size_t line_start = 0u;
            while ( line_start < text.size() )
            {
                const std::size_t nl = text.find( '\n', line_start );
                const std::size_t line_end = ( nl == std::string_view::npos ) ? text.size() : nl;
                const std::string_view line = text.substr( line_start, line_end - line_start );
                if ( ( line.size() >= key.size() ) && ( line.substr( 0u, key.size() ) == key ) )
                {
                    const std::string_view rest = line.substr( key.size() );
                    const std::size_t pos = rest.find_first_of( "0123456789" );
                    if ( pos == std::string_view::npos )
                    {
                        return false;
                    }
                    const std::size_t end = rest.find_first_not_of( "0123456789", pos );
                    const std::size_t len = ( end == std::string_view::npos ) ? ( rest.size() - pos ) : ( end - pos );
                    uint64_t kib = 0uLL;
                    if ( !parse_u64_strict( rest.substr( pos, len ), kib ) ||
                         ( kib > ( std::numeric_limits<uint64_t>::max() / 1024uLL ) ) )
                    {
                        return false;
                    }
                    out_bytes = kib * 1024uLL;
                    return true;
                }
                if ( nl == std::string_view::npos )
                {
                    return false;
                }
                line_start = nl + 1u;
            }
            return false;
        }

        inline bool read_proc_status_memory( ProcStatusMem& out ) noexcept
        {
            std::array<char, 4096> buf {};
            const std::size_t n = detail::read_small_posix_file( "/proc/self/status", buf.data(), buf.size() );
            if ( n == 0u )
            {
                return false;
            }
            const std::string_view text( buf.data(), n );
            if ( !parse_proc_kib_field( text, "VmRSS:", out.vm_rss_bytes ) )
            {
                return false;
            }
            if ( !parse_proc_kib_field( text, "VmHWM:", out.vm_hwm_bytes ) )
            {
                out.vm_hwm_bytes = out.vm_rss_bytes;
            }
            if ( !parse_proc_kib_field( text, "VmPeak:", out.vm_peak_bytes ) )
            {
                out.vm_peak_bytes = out.vm_hwm_bytes;
            }
            return true;
        }

        inline bool read_proc_smaps_pss( uint64_t& out_pss ) noexcept
        {
            std::array<char, 4096> buf {};
            const std::size_t n = detail::read_small_posix_file( "/proc/self/smaps_rollup", buf.data(), buf.size() );
            if ( n == 0u )
            {
                return false;
            }
            return parse_proc_kib_field( std::string_view( buf.data(), n ), "Pss:", out_pss );
        }

        template <typename T>
        inline uint64_t touch_typed_pages( const T* const data, const std::size_t count ) noexcept
        {
            static_assert( std::is_trivially_copyable_v<T>, "touch_typed_pages requires trivially copyable type" );
            if ( ( data == nullptr ) || ( count == 0u ) )
            {
                return 0uLL;
            }
            const auto* const bytes = reinterpret_cast<const uint8_t*>( data );
            const std::size_t total_bytes = count * sizeof( T );
            uint64_t acc = 0uLL;
            for ( std::size_t off = 0u; off < total_bytes; off += kPageStrideBytes )
            {
                acc = ( acc * 131uLL ) ^ static_cast<uint64_t>( bytes[ off ] );
            }
            acc = ( acc * 131uLL ) ^ static_cast<uint64_t>( bytes[ total_bytes - 1u ] );
            return acc;
        }

        inline uint32_t align_down_16_min16( const uint32_t val ) noexcept
        {
            const uint32_t aligned = ( val / 16u ) * 16u;
            return ( aligned >= 16u ) ? aligned : 16u;
        }

        inline std::array<biocore::AreaSpec, biocore::kAreaRegistryCount> make_profile_specs(
            const RssProbeProfile profile ) noexcept
        {
            std::array<biocore::AreaSpec, biocore::kAreaRegistryCount> specs = biocore::make_profile_a1_specs();
            if ( profile == RssProbeProfile::ProfileB1d )
            {
                for ( uint32_t c = 0u; c < biocore::kAreaRegistryCount; ++c )
                {
                    if ( specs[ c ].syn_format == biocore::SynapseStorageFormat::Int4U16Col )
                    {
                        specs[ c ].syn_format = biocore::SynapseStorageFormat::Int8U16Col;
                    }
                }
            }
            return specs;
        }

        inline Status init_scaled_registry( const RssProbeProfile profile,
                                            const uint32_t scale_divisor,
                                            biocore::AreaRegistry& out_reg,
                                            ScaledProbeDims& out_dims ) noexcept
        {
            std::array<biocore::AreaSpec, biocore::kAreaRegistryCount> specs = make_profile_specs( profile );
            if ( scale_divisor == 1u )
            {
                out_dims.fanout = biocore::kModularDefaultFanout;
                out_dims.ec_modules = biocore::kEcScaleDefaultModules;
                out_dims.ec_fanout = biocore::kEcScaleDefaultFanout;
                if ( profile == RssProbeProfile::ProfileA1 )
                {
                    return out_reg.init_profile_a1();
                }
                return out_reg.init_custom( specs, out_dims.fanout, out_dims.ec_modules, out_dims.ec_fanout );
            }
            for ( uint32_t c = 0u; c < biocore::kAreaRegistryCount; ++c )
            {
                const uint32_t scaled_n = align_down_16_min16( specs[ c ].n_neurons / scale_divisor );
                const uint32_t scaled_exc = ( scaled_n * 4u ) / 5u;
                specs[ c ].n_neurons = scaled_n;
                specs[ c ].n_exc = scaled_exc;
                specs[ c ].n_inh = scaled_n - scaled_exc;
                specs[ c ].nvme_blocks = 1u;
                specs[ c ].extra_hot_bytes = 0uLL;
            }
            out_dims.fanout = std::max( 4u, biocore::kModularDefaultFanout / scale_divisor );
            out_dims.ec_modules = std::max( 16u, biocore::kEcScaleDefaultModules / scale_divisor );
            out_dims.ec_fanout = std::max( 4u, biocore::kEcScaleDefaultFanout / scale_divisor );
            return out_reg.init_custom( specs, out_dims.fanout, out_dims.ec_modules, out_dims.ec_fanout );
        }

        inline biocore::ModularCortexConfig build_probe_engine_config( const biocore::AreaRegistry& reg,
                                                                       const ScaledProbeDims& dims,
                                                                       const bool include_ec,
                                                                       A1RssProbeReport& rep ) noexcept
        {
            biocore::ModularCortexConfig cfg {};
            cfg.num_columns = biocore::kAreaRegistryCount;
            cfg.neurons_per_col = reg.areas()[ 0u ].n_neurons;
            cfg.fanout_per_neuron = dims.fanout;
            cfg.ec_modules = include_ec ? dims.ec_modules : 0u;
            cfg.ec_fanout = include_ec ? dims.ec_fanout : 0u;
            cfg.dt_ms = biocore::kAdexDt05Ms;
            cfg.compact_weight_scale_pa = 4.0f;
            cfg.enable_weyl_phase = true;
            cfg.use_per_column_formats = true;
            for ( uint32_t c = 0u; c < biocore::kAreaRegistryCount; ++c )
            {
                const biocore::AreaSpec& spec = reg.areas()[ c ];
                cfg.col_neurons[ c ] = spec.n_neurons;
                cfg.col_formats[ c ] = spec.syn_format;
                if ( spec.syn_format == biocore::SynapseStorageFormat::Int4U16Col )
                {
                    ++rep.int4_columns;
                }
                if ( spec.syn_format == biocore::SynapseStorageFormat::Int8U16Col )
                {
                    ++rep.int8_columns;
                }
                if ( spec.syn_format == biocore::SynapseStorageFormat::Bin1bU16Col )
                {
                    ++rep.bin1b_columns;
                }
            }
            return cfg;
        }

        inline Status build_probe_ec_tables( const uint32_t total_neurons,
                                             const ScaledProbeDims& dims,
                                             const bool include_ec,
                                             std::vector<uint32_t>& out_row_ptr,
                                             std::vector<uint64_t>& out_entries ) noexcept
        {
            if ( !include_ec )
            {
                out_row_ptr.clear();
                out_entries.clear();
                return {};
            }
            const uint64_t ec_count_u64 =
                static_cast<uint64_t>( dims.ec_modules ) * static_cast<uint64_t>( dims.ec_fanout );
            if ( ec_count_u64 > static_cast<uint64_t>( std::numeric_limits<uint32_t>::max() ) )
            {
                return Status( Errc::Invalid, "probe EC route count exceeds uint32_t" );
            }
            std::vector<uint32_t> staged_row_ptr;
            std::vector<uint64_t> staged_entries;
            try
            {
                staged_row_ptr.resize( static_cast<std::size_t>( total_neurons ) + 1u, 0u );
                const uint64_t route_val =
                    biocore::pack_ec_route64( biocore::EcRouteFields( 0u, 0u, 1u, 0u, 0, 0u ) );
                staged_entries.assign( static_cast<std::size_t>( ec_count_u64 ), route_val );
                if ( total_neurons > 0u )
                {
                    const uint64_t total_n_u64 = static_cast<uint64_t>( total_neurons );
                    for ( uint64_t i = 1uLL; i <= total_n_u64; ++i )
                    {
                        staged_row_ptr[ static_cast<std::size_t>( i ) ] =
                            static_cast<uint32_t>( ( i * ec_count_u64 ) / total_n_u64 );
                    }
                    staged_row_ptr.back() = static_cast<uint32_t>( ec_count_u64 );
                }
            }
            catch ( const std::bad_alloc& )
            {
                return Status( Errc::NoMemory, "out of memory allocating probe EC tables" );
            }
            out_row_ptr = std::move( staged_row_ptr );
            out_entries = std::move( staged_entries );
            return {};
        }

        inline uint64_t touch_engine_and_buffers( const biocore::ModularCortexEngine& engine,
                                                  const std::vector<uint8_t>& ping_pong_buf ) noexcept
        {
            uint64_t checksum = 0uLL;
            for ( uint32_t c = 0u; c < engine.num_columns(); ++c )
            {
                const biocore::AdexTier1SoaCore* const core = engine.column_core( c );
                if ( core != nullptr )
                {
                    checksum ^= touch_typed_pages( core->hot_vw().data(), core->hot_vw().size() );
                    checksum ^= touch_typed_pages( core->hot_i().data(), core->hot_i().size() );
                }
            }
            checksum ^= touch_typed_pages( engine.ec_row_ptr_data(), engine.ec_row_ptr_size() );
            checksum ^= touch_typed_pages( engine.ec_entries_data(), engine.ec_entries_size() );
            checksum ^= touch_typed_pages( ping_pong_buf.data(), ping_pong_buf.size() );
            return checksum;
        }

        inline void format_sample_json( std::ostringstream& oss, const RssProbeSample& s )
        {
            oss << "{\"vm_peak_bytes\":" << s.vm_peak_bytes
                << ",\"vm_peak_mib\":" << ( static_cast<double>( s.vm_peak_bytes ) / kBytesPerMiB )
                << ",\"vm_rss_bytes\":" << s.vm_rss_bytes
                << ",\"vm_rss_mib\":" << ( static_cast<double>( s.vm_rss_bytes ) / kBytesPerMiB )
                << ",\"vm_hwm_bytes\":" << s.vm_hwm_bytes
                << ",\"vm_hwm_mib\":" << ( static_cast<double>( s.vm_hwm_bytes ) / kBytesPerMiB )
                << ",\"pss_bytes\":" << s.pss_bytes
                << ",\"has_pss\":" << ( s.has_pss ? "true" : "false" )
                << ",\"cgroup_bytes\":" << s.cgroup_bytes
                << ",\"has_cgroup\":" << ( s.has_cgroup ? "true" : "false" )
                << ",\"effective_bytes\":" << s.effective_bytes
                << ",\"effective_mib\":" << ( static_cast<double>( s.effective_bytes ) / kBytesPerMiB ) << "}";
        }
    }  // namespace rss_probe_detail

    inline bool sample_process_memory( RssProbeSample& out ) noexcept
    {
        RssProbeSample sample {};
        rss_probe_detail::ProcStatusMem proc_mem {};
        if ( !rss_probe_detail::read_proc_status_memory( proc_mem ) )
        {
            return false;
        }
        sample.vm_rss_bytes = proc_mem.vm_rss_bytes;
        sample.vm_hwm_bytes = proc_mem.vm_hwm_bytes;
        sample.vm_peak_bytes = proc_mem.vm_peak_bytes;
        if ( ( sample.vm_rss_bytes == 0uLL ) || ( sample.vm_hwm_bytes == 0uLL ) )
        {
            return false;
        }
        sample.has_pss = rss_probe_detail::read_proc_smaps_pss( sample.pss_bytes );
        sample.has_cgroup = read_self_cgroup_memory_bytes( sample.cgroup_bytes );
        sample.effective_bytes = sample.has_cgroup ? std::max( sample.vm_rss_bytes, sample.cgroup_bytes )
                                                   : sample.vm_rss_bytes;
        out = sample;
        return true;
    }

    namespace rss_probe_detail
    {
        inline Status init_probe_t0_backend( const bool include_t0,
                                             biocore::CpuNeonFp64Backend& t0_backend ) noexcept
        {
            if ( !include_t0 )
            {
                return {};
            }
            biocore::BioBackendInitConfig t0_cfg {};
            t0_cfg.active_neurons = kProbeT0Neurons;
            t0_cfg.active_compartments = kProbeT0Comps;
            t0_cfg.active_synapses = kProbeT0Synapses;
            t0_cfg.min_axonal_delay_ticks = kProbeT0MinDelay;
            return t0_backend.init( t0_cfg );
        }

        inline Status init_probe_streaming_cortex( const biocore::AreaRegistry& reg,
                                                   const A1RssProbeOptions& opts,
                                                   const ScaledProbeDims& dims,
                                                   biocore::ModularCortexEngine& engine,
                                                   std::vector<uint8_t>& ping_pong_buf,
                                                   A1RssProbeReport& rep ) noexcept
        {
            const biocore::ModularCortexConfig eng_cfg =
                build_probe_engine_config( reg, dims, opts.include_ec, rep );
            {
                std::vector<uint32_t> ec_row_ptr;
                std::vector<uint64_t> ec_entries;
                const Status ec_st =
                    build_probe_ec_tables( rep.total_neurons, dims, opts.include_ec, ec_row_ptr, ec_entries );
                if ( !ec_st.ok() )
                {
                    return ec_st;
                }
                StreamingTopoCtx topo_ctx { dims.fanout };
                const Status init_st = engine.init_streaming(
                    eng_cfg, &provide_probe_column_topology, &topo_ctx, ec_row_ptr, ec_entries, nullptr );
                ec_row_ptr.clear();
                ec_row_ptr.shrink_to_fit();
                ec_entries.clear();
                ec_entries.shrink_to_fit();
                if ( !init_st.ok() )
                {
                    return init_st;
                }
            }
            rep.csr_allocated_bytes = engine.allocated_csr_bytes();
            rep.ec_allocated_bytes = engine.allocated_ec_bytes();
            rep.delay_ring_allocated_bytes = engine.allocated_delay_ring_bytes();
            if ( !opts.include_ec && ( rep.ec_allocated_bytes != 0uLL ) )
            {
                return Status( Errc::Failed, "unexpected EC allocation when include_ec is false" );
            }
            try
            {
                const std::size_t pp_len = static_cast<std::size_t>(
                    std::max<uint64_t>( 4096uLL, biocore::kDirtyModulePingPongBytes / opts.scale_divisor ) );
                ping_pong_buf.assign( pp_len, 0u );
                rep.ping_pong_allocated_bytes = static_cast<uint64_t>( ping_pong_buf.size() );
            }
            catch ( const std::bad_alloc& )
            {
                return Status( Errc::NoMemory, "out of memory allocating probe ping-pong buffer" );
            }
            return {};
        }

        // Allocates and page-touches int16_delta + 2 training traces strictly AFTER 300K streaming init completes
        // and all temporary column-init buffers have been freed (zero overlap with init peak).
        inline Status allocate_and_touch_deltas_and_traces( const A1RssProbeOptions& opts,
                                                            A1RssProbeReport& rep,
                                                            DeltaTraceBuffers& bufs ) noexcept
        {
            rep.trace_format = opts.trace_format;
            if ( opts.trace_format == RssProbeTraceFormat::None )
            {
                rep.after_deltas_traces_touch = rep.after_a1_touch;
                return {};
            }
            if ( ( opts.trace_format != RssProbeTraceFormat::Int16 )
                 && ( opts.trace_format != RssProbeTraceFormat::Fp32 ) )
            {
                return Status( Errc::Invalid, "unknown trace_format" );
            }
            const uint64_t default_count =
                std::max<uint64_t>( 1uLL, kDefaultTrainableSynapses / static_cast<uint64_t>( opts.scale_divisor ) );
            const uint64_t count = ( opts.trainable_synapses != 0uLL ) ? opts.trainable_synapses : default_count;
            if ( count > kMaxTrainableSynapses )
            {
                return Status( Errc::Invalid, "trainable_synapses exceeds 21M (7% of 300M) cap" );
            }
            rep.trainable_synapses = count;
            try
            {
                bufs.delta_i16.assign( static_cast<std::size_t>( count ), static_cast<int16_t>( 1 ) );
                rep.delta_int16_allocated_bytes = static_cast<uint64_t>( bufs.delta_i16.size() ) * sizeof( int16_t );
                rep.touch_checksum ^= touch_typed_pages( bufs.delta_i16.data(), bufs.delta_i16.size() );
                const std::size_t trace_elems = static_cast<std::size_t>( count ) * 2u;
                if ( opts.trace_format == RssProbeTraceFormat::Int16 )
                {
                    bufs.traces_i16.assign( trace_elems, static_cast<int16_t>( 1 ) );
                    rep.traces_allocated_bytes = static_cast<uint64_t>( bufs.traces_i16.size() ) * sizeof( int16_t );
                    rep.touch_checksum ^= touch_typed_pages( bufs.traces_i16.data(), bufs.traces_i16.size() );
                }
                if ( opts.trace_format == RssProbeTraceFormat::Fp32 )
                {
                    bufs.traces_f32.assign( trace_elems, 1.0f );
                    rep.traces_allocated_bytes = static_cast<uint64_t>( bufs.traces_f32.size() ) * sizeof( float );
                    rep.touch_checksum ^= touch_typed_pages( bufs.traces_f32.data(), bufs.traces_f32.size() );
                }
            }
            catch ( const std::bad_alloc& )
            {
                return Status( Errc::NoMemory, "out of memory allocating probe deltas/traces" );
            }
            if ( !sample_process_memory( rep.after_deltas_traces_touch ) )
            {
                return Status( Errc::Failed, "failed to read post-deltas-traces RSS" );
            }
            return {};
        }

        // Before the heavy init: refuses a plasticity profile that cannot fit, or that the other options contradict.
        inline Status check_probe_plasticity( const A1RssProbeOptions& opts, const A1RssProbeReport& rep ) noexcept
        {
            if ( opts.plasticity_profile == biocore::HybridPlasticityProfile::kDisabled )
            {
                return {};
            }
            if ( ( opts.trace_format != RssProbeTraceFormat::None ) || !opts.include_ec )
            {
                return Status( Errc::Invalid, "plasticity_profile needs trace_format none and the EC tables" );
            }
            const Status cortex_st = biocore::check_cortex_ram_budget(
                rep.cortex_memory_bytes, opts.plasticity_profile, biocore::kCoolPiConservativeCortexCapBytes );
            if ( !cortex_st.ok() )
            {
                return cortex_st;
            }
            return biocore::check_process_rss_budget(
                rep.cortex_memory_bytes, opts.plasticity_profile, 0uLL, rep.rss_limit_bytes );
        }

        // Strictly after init_probe_streaming_cortex: its temporary buffers are already freed.
        inline Status allocate_and_touch_plasticity( const A1RssProbeOptions& opts,
                                                     const biocore::ModularCortexEngine& engine,
                                                     A1RssProbeReport& rep,
                                                     biocore::HybridPlasticityBuffers& bufs ) noexcept
        {
            if ( opts.plasticity_profile == biocore::HybridPlasticityProfile::kDisabled )
            {
                return {};
            }
            const Status st = bufs.init( engine, opts.plasticity_profile, opts.scale_divisor,
                                         biocore::kCoolPiConservativeCortexCapBytes );
            if ( !st.ok() )
            {
                return st;
            }
            rep.plasticity_profile = bufs.profile();
            rep.plasticity_allocated = bufs.allocated_bytes();
            rep.touch_checksum ^= touch_typed_pages( bufs.deltas().data(), bufs.deltas().size() );
            rep.touch_checksum ^= touch_typed_pages( bufs.extra_ec_entries().data(), bufs.extra_ec_entries().size() );
            rep.touch_checksum ^= touch_typed_pages( bufs.elig_extension().slots_data(), bufs.elig_extension().capacity() );
            if ( !sample_process_memory( rep.after_plasticity_touch ) )
            {
                return Status( Errc::Failed, "failed to read post-plasticity RSS" );
            }
            return {};
        }

        inline void populate_budget_fields( const biocore::DerivedAreaBudgets& budgets,
                                            const uint32_t fanout,
                                            const bool include_ec,
                                            A1RssProbeReport& rep ) noexcept
        {
            rep.total_neurons = budgets.total_neurons;
            rep.fanout_per_neuron = fanout;
            rep.total_edges = budgets.cold_budget.total_edges;
            rep.budget_total_cortex_bytes = budgets.cold_budget.total_cortex_bytes;
            rep.budget_total_with_ec_bytes = budgets.cold_budget.total_with_ec_bytes;
            rep.cortex_memory_bytes = include_ec ? rep.budget_total_with_ec_bytes : rep.budget_total_cortex_bytes;
        }

        inline Status init_t0_and_sample( const bool include_t0,
                                          biocore::CpuNeonFp64Backend& t0_backend,
                                          A1RssProbeReport& rep ) noexcept
        {
            const Status t0_st = init_probe_t0_backend( include_t0, t0_backend );
            if ( !t0_st.ok() )
            {
                return t0_st;
            }
            if ( !sample_process_memory( rep.after_t0 ) )
            {
                return Status( Errc::Failed, "failed to read post-T0 RSS" );
            }
            return {};
        }

        inline Status init_step_and_touch_cortex( const biocore::AreaRegistry& reg,
                                                  const A1RssProbeOptions& opts,
                                                  const ScaledProbeDims& dims,
                                                  biocore::ModularCortexEngine& engine,
                                                  std::vector<uint8_t>& ping_pong_buf,
                                                  A1RssProbeReport& rep ) noexcept
        {
            const Status init_st =
                init_probe_streaming_cortex( reg, opts, dims, engine, ping_pong_buf, rep );
            if ( !init_st.ok() )
            {
                return init_st;
            }
            if ( !sample_process_memory( rep.after_a1_alloc ) )
            {
                return Status( Errc::Failed, "failed to read post-alloc RSS" );
            }
            biocore::ModularCortexStepMetrics step_metrics {};
            const Status step_st = engine.step( biocore::AdexTier1StepConfig {}, step_metrics );
            if ( !step_st.ok() )
            {
                return step_st;
            }
            rep.touch_checksum = touch_engine_and_buffers( engine, ping_pong_buf ) ^
                                 static_cast<uint64_t>( step_metrics.total_spikes );
            if ( !sample_process_memory( rep.after_a1_touch ) )
            {
                return Status( Errc::Failed, "failed to read post-touch RSS" );
            }
            return {};
        }

        inline void finalize_rss_headroom( A1RssProbeReport& rep ) noexcept
        {
            uint64_t peak_rss = 0uLL;
            const std::array<const RssProbeSample*, 6> samples = {
                &rep.baseline,
                &rep.after_t0,
                &rep.after_a1_alloc,
                &rep.after_a1_touch,
                &rep.after_deltas_traces_touch,
                &rep.after_plasticity_touch,
            };
            for ( const RssProbeSample* const s : samples )
            {
                peak_rss = std::max( peak_rss, std::max( s->effective_bytes, s->vm_hwm_bytes ) );
            }
            if ( ( peak_rss == 0uLL ) || ( rep.rss_limit_bytes == 0uLL ) )
            {
                rep.within_1000mib_limit = false;
                rep.fits_1000_mib_limit = false;
                rep.headroom_bytes = 0LL;
                return;
            }
            rep.within_1000mib_limit = ( peak_rss <= rep.rss_limit_bytes );
            rep.fits_1000_mib_limit = rep.within_1000mib_limit;
            constexpr uint64_t max_i64 = static_cast<uint64_t>( std::numeric_limits<int64_t>::max() );
            if ( peak_rss <= rep.rss_limit_bytes )
            {
                const uint64_t diff = rep.rss_limit_bytes - peak_rss;
                rep.headroom_bytes = static_cast<int64_t>( std::min( diff, max_i64 ) );
                return;
            }
            const uint64_t over = peak_rss - rep.rss_limit_bytes;
            rep.headroom_bytes = ( over > max_i64 ) ? std::numeric_limits<int64_t>::min()
                                                    : -static_cast<int64_t>( over );
        }
    }  // namespace rss_probe_detail

    inline Status run_profile_a1_rss_probe( const A1RssProbeOptions& opts, A1RssProbeReport& out ) noexcept
    {
        if ( ( opts.profile != RssProbeProfile::ProfileA1 ) && ( opts.profile != RssProbeProfile::ProfileB1d ) )
        {
            return Status( Errc::Invalid, "unknown RssProbeProfile" );
        }
        if ( opts.scale_divisor == 0u )
        {
            return Status( Errc::Invalid, "scale_divisor must be >= 1" );
        }
        A1RssProbeReport rep {};
        rep.profile = opts.profile;
        rep.scale_divisor = opts.scale_divisor;
        rep.rss_limit_bytes = kDefaultRssLimitBytes;
        if ( !sample_process_memory( rep.baseline ) )
        {
            return Status( Errc::Failed, "failed to read baseline /proc/self/status RSS" );
        }
        biocore::AreaRegistry reg;
        rss_probe_detail::ScaledProbeDims dims {};
        const Status reg_st = rss_probe_detail::init_scaled_registry( opts.profile, opts.scale_divisor, reg, dims );
        if ( !reg_st.ok() )
        {
            return reg_st;
        }
        rss_probe_detail::populate_budget_fields( reg.budgets(), dims.fanout, opts.include_ec, rep );
        const Status plast_check_st = rss_probe_detail::check_probe_plasticity( opts, rep );
        if ( !plast_check_st.ok() )
        {
            return plast_check_st;
        }

        biocore::CpuNeonFp64Backend t0_backend;
        const Status t0_st = rss_probe_detail::init_t0_and_sample( opts.include_t0, t0_backend, rep );
        if ( !t0_st.ok() )
        {
            return t0_st;
        }
        biocore::ModularCortexEngine engine {};
        std::vector<uint8_t> ping_pong_buf;
        const Status cx_st =
            rss_probe_detail::init_step_and_touch_cortex( reg, opts, dims, engine, ping_pong_buf, rep );
        if ( !cx_st.ok() )
        {
            return cx_st;
        }
        rss_probe_detail::DeltaTraceBuffers dt_bufs {};
        const Status dt_st = rss_probe_detail::allocate_and_touch_deltas_and_traces( opts, rep, dt_bufs );
        if ( !dt_st.ok() )
        {
            return dt_st;
        }
        biocore::HybridPlasticityBuffers plasticity_bufs {};
        const Status plast_st =
            rss_probe_detail::allocate_and_touch_plasticity( opts, engine, rep, plasticity_bufs );
        if ( !plast_st.ok() )
        {
            return plast_st;
        }
        rss_probe_detail::finalize_rss_headroom( rep );
        out = rep;
        return {};
    }

    inline std::string format_a1_rss_probe_json( const A1RssProbeReport& rep )
    {
        const char* const prof_name = rss_probe_profile_name( rep.profile );
        const char* const probe_name =
            ( rep.profile == RssProbeProfile::ProfileB1d ) ? "profile_b1d_300k_rss" : "profile_a1_300k_rss";
        const bool has_plasticity = rep.plasticity_profile != biocore::HybridPlasticityProfile::kDisabled;
        const RssProbeSample& last = has_plasticity ? rep.after_plasticity_touch : rep.after_deltas_traces_touch;
        std::ostringstream oss;
        oss.imbue( std::locale::classic() );
        oss.setf( std::ios::fixed );
        oss.precision( 2 );
        oss << R"({"probe":")" << probe_name << '"'
            << R"(,"profile":")" << prof_name << '"'
            << R"(,"trace_format":")" << rss_probe_trace_format_name( rep.trace_format ) << '"'
            << ",\"trainable_synapses\":" << rep.trainable_synapses
            << ",\"delta_int16_allocated_bytes\":" << rep.delta_int16_allocated_bytes
            << ",\"traces_allocated_bytes\":" << rep.traces_allocated_bytes
            << ",\"VmPeak\":" << last.vm_peak_bytes
            << ",\"VmHWM\":" << last.vm_hwm_bytes
            << ",\"VmRSS\":" << last.vm_rss_bytes
            << ",\"cortex_memory_bytes\":" << rep.cortex_memory_bytes
            << ",\"within_1000mib_limit\":" << ( rep.within_1000mib_limit ? "true" : "false" )
            << ",\"scale_divisor\":" << rep.scale_divisor
            << ",\"total_neurons\":" << rep.total_neurons
            << ",\"fanout_per_neuron\":" << rep.fanout_per_neuron
            << ",\"total_edges\":" << rep.total_edges
            << ",\"int4_columns\":" << rep.int4_columns
            << ",\"int8_columns\":" << rep.int8_columns
            << ",\"bin1b_columns\":" << rep.bin1b_columns
            << ",\"rss_limit_bytes\":" << rep.rss_limit_bytes
            << ",\"rss_limit_mib\":" << ( static_cast<double>( rep.rss_limit_bytes ) / rss_probe_detail::kBytesPerMiB )
            << ",\"budget_total_cortex_bytes\":" << rep.budget_total_cortex_bytes
            << ",\"budget_total_with_ec_bytes\":" << rep.budget_total_with_ec_bytes
            << ",\"budget_total_with_ec_mib\":"
            << ( static_cast<double>( rep.budget_total_with_ec_bytes ) / rss_probe_detail::kBytesPerMiB )
            << ",\"csr_allocated_bytes\":" << rep.csr_allocated_bytes
            << ",\"ec_allocated_bytes\":" << rep.ec_allocated_bytes
            << ",\"delay_ring_allocated_bytes\":" << rep.delay_ring_allocated_bytes
            << ",\"ping_pong_allocated_bytes\":" << rep.ping_pong_allocated_bytes
            << ",\"touch_checksum\":" << rep.touch_checksum
            << ",\"fits_1000_mib_limit\":" << ( rep.fits_1000_mib_limit ? "true" : "false" )
            << ",\"headroom_bytes\":" << rep.headroom_bytes
            << ",\"headroom_mib\":" << ( static_cast<double>( rep.headroom_bytes ) / rss_probe_detail::kBytesPerMiB )
            << ",\"baseline\":";
        rss_probe_detail::format_sample_json( oss, rep.baseline );
        oss << ",\"after_t0\":";
        rss_probe_detail::format_sample_json( oss, rep.after_t0 );
        oss << ",\"after_a1_alloc\":";
        rss_probe_detail::format_sample_json( oss, rep.after_a1_alloc );
        oss << ",\"after_a1_touch\":";
        rss_probe_detail::format_sample_json( oss, rep.after_a1_touch );
        oss << ",\"after_deltas_traces_touch\":";
        rss_probe_detail::format_sample_json( oss, rep.after_deltas_traces_touch );
        if ( has_plasticity )
        {
            oss << R"(,"plasticity_profile":")" << biocore::hybrid_plasticity_profile_name( rep.plasticity_profile ) << '"'
                << ",\"plasticity_allocated_bytes\":" << rep.plasticity_allocated.total_bytes
                << ",\"plasticity_delta_bytes\":" << rep.plasticity_allocated.delta_bytes
                << ",\"plasticity_extra_ec_bytes\":" << rep.plasticity_allocated.extra_ec_bytes
                << ",\"plasticity_elig_extension_bytes\":" << rep.plasticity_allocated.elig_extension_bytes
                << ",\"after_plasticity_touch\":";
            rss_probe_detail::format_sample_json( oss, rep.after_plasticity_touch );
        }
        oss << "}";
        return oss.str();
    }
}  // namespace training
