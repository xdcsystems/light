// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <utility>

#include "biocore/modular_cortex_scale.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    namespace
    {
        bool checked_mul_u64( uint64_t a, uint64_t b, uint64_t& out ) noexcept
        {
            if ( a == 0uLL || b == 0uLL )
            {
                out = 0uLL;
                return true;
            }
            if ( a > ( std::numeric_limits<uint64_t>::max() / b ) )
            {
                return false;
            }
            out = a * b;
            return true;
        }

        bool checked_add_u64( uint64_t a, uint64_t b, uint64_t& out ) noexcept
        {
            if ( a > ( std::numeric_limits<uint64_t>::max() - b ) )
            {
                return false;
            }
            out = a + b;
            return true;
        }

        bool compute_synapse_format_bytes( SynapseStorageFormat fmt, uint64_t total_edges,
                                           uint64_t& out_index_bytes,
                                           uint64_t& out_weight_bytes ) noexcept
        {
            switch ( fmt )
            {
                case SynapseStorageFormat::Bin1bU16Col:
                {
                    if ( !checked_mul_u64( total_edges, 2uLL, out_index_bytes ) )
                    {
                        return false;
                    }
                    const uint64_t bits_padded =
                        ( total_edges > ( std::numeric_limits<uint64_t>::max() - 7uLL ) )
                            ? ( total_edges / 8uLL ) + 1uLL
                            : ( total_edges + 7uLL ) / 8uLL;
                    out_weight_bytes = bits_padded;
                    return true;
                }
                case SynapseStorageFormat::Int4U16Col:
                {
                    if ( !checked_mul_u64( total_edges, 2uLL, out_index_bytes ) )
                    {
                        return false;
                    }
                    const uint64_t nib_bytes =
                        ( total_edges > ( std::numeric_limits<uint64_t>::max() - 1uLL ) )
                            ? ( total_edges / 2uLL ) + 1uLL
                            : ( total_edges + 1uLL ) / 2uLL;
                    out_weight_bytes = nib_bytes;
                    return true;
                }
                case SynapseStorageFormat::Int8U16Col:
                {
                    if ( !checked_mul_u64( total_edges, 2uLL, out_index_bytes ) )
                    {
                        return false;
                    }
                    out_weight_bytes = total_edges;
                    return true;
                }
            }
            return false;
        }

        bool validate_dt_ms( float dt_ms ) noexcept
        {
            SoaQ24DecayLut lut{};
            return resolve_soa_q24_lut( dt_ms, lut ).ok();
        }

        float unpack_topo_signed_weight_pa( uint32_t packed_syn ) noexcept
        {
            const uint32_t w_q = ( packed_syn >> kAdexSynWqShift ) & kAdexSynWqMask;
            const bool is_inh = ( ( packed_syn >> kAdexSynInhShift ) & 1u ) != 0u;
            const float mag = static_cast<float>( w_q ) / kAdexQScale;
            return is_inh ? -mag : mag;
        }

        bool validate_topology_basic( const AdexTier1Topology& topo ) noexcept
        {
            if ( topo.n_neurons == 0u || topo.n_neurons > kAdexMaxNeurons )
            {
                return false;
            }
            if ( topo.csr_row_ptr.size() != ( static_cast<size_t>( topo.n_neurons ) + 1u ) )
            {
                return false;
            }
            if ( topo.csr_row_ptr.front() != 0u )
            {
                return false;
            }
            if ( topo.csr_row_ptr.back() != topo.csr_syn_packed.size() )
            {
                return false;
            }
            return std::is_sorted( topo.csr_row_ptr.begin(), topo.csr_row_ptr.end() );
        }

        Status make_empty_topology( uint32_t n_neurons, AdexTier1Topology& out_topo ) noexcept
        {
            try
            {
                AdexTier1Topology empty{};
                empty.n_neurons = n_neurons;
                empty.csr_row_ptr.assign( static_cast<size_t>( n_neurons ) + 1u, 0u );
                empty.i_ext.assign( static_cast<size_t>( n_neurons ), 0.0f );
                out_topo = std::move( empty );
                return Status{};
            }
            catch ( const std::bad_alloc& )
            {
                return Status( Errc::NoMemory, "out of memory building empty column topology" );
            }
        }

        bool compute_total_bytes( ModularCortexMemoryBudget& b ) noexcept
        {
            uint64_t acc = 0uLL;
            bool ok = checked_add_u64( b.total_hot_bytes, b.total_row_ptr_bytes, acc );
            ok = ok && checked_add_u64( acc, b.syn_index_bytes, acc );
            ok = ok && checked_add_u64( acc, b.syn_weight_bytes, acc );
            ok = ok && checked_add_u64( acc, b.plasticity_ram_bytes, acc );
            ok = ok && checked_add_u64( acc, b.dirty_ping_pong_bytes, b.total_cortex_bytes );
            ok = ok && checked_add_u64( b.total_cortex_bytes, b.ec_index_bytes,
                                        b.total_with_ec_bytes );
            return ok;
        }

        constexpr float kMaxEcRingCurrentPa = 4000000.0f;

        bool accum_ring_current_sat( float& slot, const float delta_pa, uint32_t& sat_flag_or ) noexcept
        {
            if ( !std::isfinite( slot ) || !std::isfinite( delta_pa ) )
            {
                return false;
            }
            const double sum = static_cast<double>( slot ) + static_cast<double>( delta_pa );
            const double max_pa = static_cast<double>( kMaxEcRingCurrentPa );
            const double clamped = std::clamp( sum, -max_pa, max_pa );
            if ( clamped != sum )
            {
                sat_flag_or |= kSoaSatI;
            }
            slot = static_cast<float>( clamped );
            return std::isfinite( slot );
        }

        bool is_compact_synapse_format( SynapseStorageFormat fmt ) noexcept
        {
            return fmt == SynapseStorageFormat::Bin1bU16Col ||
                   fmt == SynapseStorageFormat::Int4U16Col ||
                   fmt == SynapseStorageFormat::Int8U16Col;
        }

        size_t delay_ring_words_per_slot( const uint32_t col_n ) noexcept
        {
            return ( static_cast<size_t>( col_n ) + 63u ) / 64u;
        }

        bool verify_delay_slot_finite( const std::vector<float>& ring,
                                       const std::vector<uint64_t>& bits,
                                       const uint32_t col_n,
                                       const uint32_t slot ) noexcept
        {
            const size_t n_col = static_cast<size_t>( col_n );
            const size_t base = static_cast<size_t>( slot ) * n_col;
            const size_t words_per_slot = delay_ring_words_per_slot( col_n );
            const size_t bit_base = static_cast<size_t>( slot ) * words_per_slot;
            for ( size_t w = 0u; w < words_per_slot; ++w )
            {
                uint64_t word = bits[ bit_base + w ];
                while ( word != 0uLL )
                {
                    const uint32_t bit = static_cast<uint32_t>( __builtin_ctzll( word ) );
                    word &= ( word - 1uLL );
                    const uint32_t n = static_cast<uint32_t>( w << 6u ) + bit;
                    if ( n < col_n && !std::isfinite( ring[ base + static_cast<size_t>( n ) ] ) )
                    {
                        return false;
                    }
                }
            }
            return true;
        }

        bool accumulate_column_budget( uint32_t col_n, uint64_t fanout,
                                       SynapseStorageFormat col_fmt,
                                       ModularCortexMemoryBudget& b ) noexcept
        {
            const uint64_t n_u64 = static_cast<uint64_t>( col_n );
            uint64_t col_edges = 0uLL;
            uint64_t col_hot = 0uLL;
            uint64_t col_row_ptr = 0uLL;
            uint64_t col_idx_b = 0uLL;
            uint64_t col_w_b = 0uLL;

            bool ok = checked_add_u64( b.total_neurons, n_u64, b.total_neurons );
            ok = ok && checked_mul_u64( n_u64, fanout, col_edges );
            ok = ok && checked_add_u64( b.total_edges, col_edges, b.total_edges );
            ok = ok && checked_mul_u64( n_u64, kSoaHotBytesPerNeuron, col_hot );
            ok = ok && checked_add_u64( b.total_hot_bytes, col_hot, b.total_hot_bytes );
            ok = ok && checked_mul_u64( n_u64 + 1uLL, 4uLL, col_row_ptr );
            ok = ok && checked_add_u64( b.total_row_ptr_bytes, col_row_ptr, b.total_row_ptr_bytes );
            ok = ok && compute_synapse_format_bytes( col_fmt, col_edges, col_idx_b, col_w_b );
            ok = ok && checked_add_u64( b.syn_index_bytes, col_idx_b, b.syn_index_bytes );
            ok = ok && checked_add_u64( b.syn_weight_bytes, col_w_b, b.syn_weight_bytes );
            if ( ok )
            {
                b.per_col_hot_bytes = std::max( b.per_col_hot_bytes, col_hot );
            }
            return ok;
        }

        Status validate_runtime_snapshot( const RuntimeMemorySnapshot& snap,
                                          const ModularCortexMemoryBudget& budget ) noexcept
        {
            if ( snap.mem_available_bytes < kCoolPiMinMemAvailableBytes )
            {
                return Status( Errc::NoMemory,
                               "MemAvailable below 600 MiB soc_stress_gate floor" );
            }
            if ( snap.cma_free_bytes < kCoolPiMinCmaFreeBytes )
            {
                return Status( Errc::NoMemory,
                               "CmaFree below 150 MiB CoolPi RK3588 floor" );
            }
            uint64_t projected_rss = 0uLL;
            if ( !checked_add_u64( snap.current_rss_bytes, budget.total_with_ec_bytes,
                                   projected_rss ) ||
                 projected_rss > kCoolPiMaxAppRssBytes )
            {
                return Status( Errc::NoMemory,
                               "projected app RSS exceeds CoolPi 2.8 GiB hard gate" );
            }
            return Status{};
        }

        Status validate_compact_profile( const ModularCortexConfig& cfg,
                                         const RuntimeMemorySnapshot* mem_snap,
                                         const ModularCortexMemoryBudget& budget ) noexcept
        {
            if ( cfg.plasticity_mode != PlasticityStorageMode::Disabled &&
                 cfg.plasticity_mode != PlasticityStorageMode::NvmeDirtyModulePaging )
            {
                return Status( Errc::Invalid, "unsupported PlasticityStorageMode for CoolPi 4 GB" );
            }
            if ( budget.total_with_ec_bytes > kCoolPiConservativeCortexCapBytes )
            {
                return Status( Errc::NoMemory,
                               "cortex + EC footprint exceeds CoolPi 890 MiB conservative cap" );
            }
            for ( uint32_t c = 0u; c < cfg.num_columns; ++c )
            {
                if ( !is_compact_synapse_format( resolve_column_format( cfg, c ) ) )
                {
                    return Status( Errc::Invalid,
                                   "CoolPi4GbCompact allows only bin_1b, INT4, or INT8 synapse formats" );
                }
            }
            if ( mem_snap != nullptr )
            {
                return validate_runtime_snapshot( *mem_snap, budget );
            }
            return Status{};
        }

    }  // namespace

    uint32_t resolve_column_neurons( const ModularCortexConfig& cfg, uint32_t col_id ) noexcept
    {
        if ( col_id >= cfg.num_columns || col_id >= kModularMaxColumns )
        {
            return 0u;
        }
        const uint32_t per_col = cfg.col_neurons[ col_id ];
        return ( per_col > 0u ) ? per_col : cfg.neurons_per_col;
    }

    SynapseStorageFormat resolve_column_format( const ModularCortexConfig& cfg,
                                                uint32_t col_id ) noexcept
    {
        if ( cfg.use_per_column_formats && col_id < cfg.num_columns && col_id < kModularMaxColumns )
        {
            return cfg.col_formats[ col_id ];
        }
        return cfg.syn_format;
    }

    Status compute_modular_cortex_budget( const ModularCortexConfig& cfg,
                                          ModularCortexMemoryBudget& out_budget ) noexcept
    {
        if ( cfg.num_columns == 0u || cfg.num_columns > kModularMaxColumns )
        {
            return Status( Errc::Invalid, "num_columns must be in [1, 16]" );
        }
        for ( uint32_t c = cfg.num_columns; c < kModularMaxColumns; ++c )
        {
            if ( cfg.col_neurons[ c ] != 0u )
            {
                return Status( Errc::Invalid, "non-zero col_neurons entry beyond num_columns" );
            }
        }
        ModularCortexMemoryBudget b{};
        const uint64_t fanout = static_cast<uint64_t>( cfg.fanout_per_neuron );
        for ( uint32_t c = 0u; c < cfg.num_columns; ++c )
        {
            const uint32_t col_n = resolve_column_neurons( cfg, c );
            if ( col_n == 0u || col_n > kAdexMaxNeurons )
            {
                return Status( Errc::Invalid, "column neuron count must be in [1, 65535]" );
            }
            const SynapseStorageFormat col_fmt = resolve_column_format( cfg, c );
            if ( !accumulate_column_budget( col_n, fanout, col_fmt, b ) )
            {
                return Status( Errc::Invalid, "uint64 overflow computing modular cortex budget" );
            }
        }

        if ( cfg.plasticity_mode == PlasticityStorageMode::NvmeDirtyModulePaging )
        {
            b.dirty_ping_pong_bytes = kDirtyModulePingPongBytes;
        }

        uint64_t ec_entries = 0uLL;
        const bool ec_ok = checked_mul_u64( static_cast<uint64_t>( cfg.ec_modules ),
                                            static_cast<uint64_t>( cfg.ec_fanout ), ec_entries ) &&
                           checked_mul_u64( ec_entries, kEcRouteEntryBytes, b.ec_index_bytes );
        if ( !ec_ok || !compute_total_bytes( b ) )
        {
            return Status( Errc::Invalid, "uint64 overflow summing modular cortex totals" );
        }

        out_budget = b;
        return Status{};
    }

    Status validate_modular_cortex_config( const ModularCortexConfig& cfg,
                                           const RuntimeMemorySnapshot* mem_snap,
                                           ModularCortexMemoryBudget& out_budget ) noexcept
    {
        if ( !validate_dt_ms( cfg.dt_ms ) )
        {
            return Status( Errc::Invalid, "dt_ms must be 0.5 or 1.0 ms" );
        }
        if ( !std::isfinite( cfg.compact_weight_scale_pa ) || cfg.compact_weight_scale_pa <= 0.0f )
        {
            return Status( Errc::Invalid, "compact_weight_scale_pa must be finite and > 0" );
        }
        if ( cfg.profile != CortexScaleProfile::CoolPi4GbCompact )
        {
            return Status( Errc::Invalid, "unsupported CortexScaleProfile; CoolPi 4 GB only" );
        }

        ModularCortexMemoryBudget computed{};
        const Status st = compute_modular_cortex_budget( cfg, computed );
        if ( !st.ok() )
        {
            return st;
        }
        if ( computed.per_col_hot_bytes > kSoaMaxHotL2Bytes )
        {
            return Status( Errc::Invalid, "per-column W_hot exceeds 768 KiB L2 budget" );
        }

        const Status prof_st = validate_compact_profile( cfg, mem_snap, computed );
        if ( !prof_st.ok() )
        {
            return prof_st;
        }

        out_budget = computed;
        return Status{};
    }

    uint8_t pack_bin1b_sign( float weight_pa ) noexcept
    {
        if ( !std::isfinite( weight_pa ) )
        {
            return 0u;
        }
        return ( weight_pa >= 0.0f ) ? 1u : 0u;
    }

    float unpack_bin1b_weight_pa( uint8_t bit, float scale_pa ) noexcept
    {
        if ( !std::isfinite( scale_pa ) || scale_pa <= 0.0f )
        {
            return 0.0f;
        }
        return ( ( bit & 1u ) != 0u ) ? scale_pa : -scale_pa;
    }

    int8_t quantize_int4_sym( float weight_pa, float scale_pa ) noexcept
    {
        if ( !std::isfinite( weight_pa ) || !std::isfinite( scale_pa ) || scale_pa <= 0.0f )
        {
            return 0;
        }
        const float abs_w = std::fabs( weight_pa );
        const float scaled = abs_w / scale_pa;
        if ( !std::isfinite( scaled ) )
        {
            return ( weight_pa < 0.0f ) ? static_cast<int8_t>( -7 ) : static_cast<int8_t>( 7 );
        }
        const float clamped = std::min( scaled, 7.0f );
        const int32_t mag = static_cast<int32_t>( std::floor( clamped + 0.5f ) );
        const int32_t bounded = std::clamp( mag, 0, 7 );
        return static_cast<int8_t>( ( weight_pa < 0.0f ) ? -bounded : bounded );
    }

    uint8_t pack_int4_nibble_pair( int8_t even_q, int8_t odd_q ) noexcept
    {
        const int8_t c_even = std::clamp<int8_t>( even_q, -7, 7 );
        const int8_t c_odd = std::clamp<int8_t>( odd_q, -7, 7 );
        const uint8_t lo = static_cast<uint8_t>( static_cast<uint8_t>( c_even ) & 0x0Fu );
        const uint8_t hi = static_cast<uint8_t>( ( static_cast<uint8_t>( c_odd ) & 0x0Fu ) << 4u );
        return static_cast<uint8_t>( lo | hi );
    }

    int8_t unpack_int4_nibble( uint8_t packed_byte, bool is_odd ) noexcept
    {
        const uint8_t raw = static_cast<uint8_t>( ( packed_byte >> ( is_odd ? 4u : 0u ) ) & 0x0Fu );
        int32_t signed_val = static_cast<int32_t>( raw );
        if ( signed_val >= 8 )
        {
            signed_val -= 16;
        }
        return static_cast<int8_t>( std::clamp( signed_val, -7, 7 ) );
    }

    float dequantize_int4_weight_pa( int8_t q_val, float scale_pa ) noexcept
    {
        if ( !std::isfinite( scale_pa ) || scale_pa <= 0.0f )
        {
            return 0.0f;
        }
        const int8_t clamped = std::clamp<int8_t>( q_val, -7, 7 );
        return static_cast<float>( clamped ) * scale_pa;
    }

    int8_t quantize_int8_sym( float weight_pa, float scale_pa ) noexcept
    {
        if ( !std::isfinite( weight_pa ) || !std::isfinite( scale_pa ) || scale_pa <= 0.0f )
        {
            return 0;
        }
        const double abs_w = std::fabs( static_cast<double>( weight_pa ) );
        const double scaled = abs_w / static_cast<double>( scale_pa );
        if ( !std::isfinite( scaled ) )
        {
            return ( weight_pa < 0.0f ) ? static_cast<int8_t>( -127 ) : static_cast<int8_t>( 127 );
        }
        const double clamped_mag = std::min( scaled, 127.0 );
        const long rounded = std::lround( clamped_mag );
        const int32_t mag = static_cast<int32_t>( std::clamp<long>( rounded, 0L, 127L ) );
        return ( weight_pa < 0.0f ) ? static_cast<int8_t>( -mag ) : static_cast<int8_t>( mag );
    }

    double dequantize_int8_weight_pa_fp64( int8_t q_val, float scale_pa ) noexcept
    {
        if ( !std::isfinite( scale_pa ) || scale_pa <= 0.0f )
        {
            return 0.0;
        }
        const int32_t clamped = std::clamp<int32_t>( static_cast<int32_t>( q_val ), -127, 127 );
        return static_cast<double>( clamped ) * static_cast<double>( scale_pa );
    }

    float dequantize_int8_weight_pa( int8_t q_val, float scale_pa ) noexcept
    {
        return static_cast<float>( dequantize_int8_weight_pa_fp64( q_val, scale_pa ) );
    }

    uint64_t pack_ec_route64( const EcRouteFields& fields ) noexcept
    {
        const uint64_t f_post = static_cast<uint64_t>( fields.local_post ) & kEcRoutePostMask;
        const uint64_t f_col =
            ( static_cast<uint64_t>( fields.column_id ) & kEcRouteColMask ) << kEcRouteColShift;
        const uint64_t f_delay =
            ( static_cast<uint64_t>( fields.delay_ticks ) & kEcRouteDelayMask )
            << kEcRouteDelayShift;
        const uint64_t f_flags =
            ( static_cast<uint64_t>( fields.tag_flags ) & kEcRouteFlagsMask ) << kEcRouteFlagsShift;
        const uint64_t f_weight =
            ( static_cast<uint64_t>( static_cast<uint16_t>( fields.weight_q ) ) &
              kEcRouteWeightMask )
            << kEcRouteWeightShift;
        const uint64_t f_src =
            ( static_cast<uint64_t>( fields.src_module ) & kEcRouteSrcModMask )
            << kEcRouteSrcModShift;
        return f_post | f_col | f_delay | f_flags | f_weight | f_src;
    }

    EcRouteFields unpack_ec_route64( uint64_t raw ) noexcept
    {
        EcRouteFields f{};
        f.local_post = static_cast<uint16_t>( raw & kEcRoutePostMask );
        f.column_id = static_cast<uint8_t>( ( raw >> kEcRouteColShift ) & kEcRouteColMask );
        f.delay_ticks = static_cast<uint8_t>( ( raw >> kEcRouteDelayShift ) & kEcRouteDelayMask );
        f.tag_flags = static_cast<uint8_t>( ( raw >> kEcRouteFlagsShift ) & kEcRouteFlagsMask );
        const uint16_t w_u16 =
            static_cast<uint16_t>( ( raw >> kEcRouteWeightShift ) & kEcRouteWeightMask );
        f.weight_q = static_cast<int16_t>( w_u16 );
        f.src_module = static_cast<uint16_t>( ( raw >> kEcRouteSrcModShift ) & kEcRouteSrcModMask );
        return f;
    }

    Status CompactBin1bCsr::init_from_topology( const AdexTier1Topology& topo,
                                                float scale_pa ) noexcept
    {
        if ( !validate_topology_basic( topo ) )
        {
            return Status( Errc::Invalid, "invalid topology for CompactBin1bCsr" );
        }
        if ( !std::isfinite( scale_pa ) || scale_pa <= 0.0f )
        {
            return Status( Errc::Invalid, "scale_pa must be finite and > 0" );
        }

        const size_t n_edges = topo.csr_syn_packed.size();
        const size_t n_bit_bytes = ( n_edges == 0u ) ? 0u : ( ( ( n_edges - 1u ) / 8u ) + 1u );
        CompactBin1bCsr staged{};
        staged.n_neurons_ = topo.n_neurons;
        staged.scale_pa_ = scale_pa;
        try
        {
            staged.row_ptr_ = topo.csr_row_ptr;
            staged.dst_local_.resize( n_edges, 0u );
            staged.weight_bits_.assign( n_bit_bytes, 0u );
        }
        catch ( const std::bad_alloc& )
        {
            return Status( Errc::NoMemory, "out of memory allocating CompactBin1bCsr" );
        }

        for ( size_t e = 0u; e < n_edges; ++e )
        {
            const uint32_t packed = topo.csr_syn_packed[ e ];
            const uint32_t dst = packed & kAdexSynDstMask;
            if ( dst >= topo.n_neurons )
            {
                return Status( Errc::Invalid, "CompactBin1bCsr dst out of bounds" );
            }
            staged.dst_local_[ e ] = static_cast<uint16_t>( dst );
            const float w_pa = unpack_topo_signed_weight_pa( packed );
            const uint8_t bit = pack_bin1b_sign( w_pa );
            if ( bit != 0u )
            {
                staged.weight_bits_[ e >> 3u ] =
                    static_cast<uint8_t>( staged.weight_bits_[ e >> 3u ] | ( 1u << ( e & 7u ) ) );
            }
        }

        *this = std::move( staged );
        return Status{};
    }

    void CompactBin1bCsr::clear() noexcept
    {
        n_neurons_ = 0u;
        scale_pa_ = 1.0f;
        row_ptr_.clear();
        dst_local_.clear();
        weight_bits_.clear();
    }

    Status CompactBin1bCsr::accumulate_for_spikes( const std::vector<uint32_t>& spikes,
                                                   std::vector<float>& out_post_currents ) const
        noexcept
    {
        if ( n_neurons_ == 0u || out_post_currents.size() < static_cast<size_t>( n_neurons_ ) )
        {
            return Status( Errc::Invalid, "CompactBin1bCsr output buffer size mismatch" );
        }
        std::fill_n( out_post_currents.begin(), static_cast<size_t>( n_neurons_ ), 0.0f );
        for ( const uint32_t pre : spikes )
        {
            if ( pre >= n_neurons_ )
            {
                continue;
            }
            const uint32_t e_begin = row_ptr_[ pre ];
            const uint32_t e_end = row_ptr_[ pre + 1u ];
            for ( uint32_t e = e_begin; e < e_end; ++e )
            {
                const uint8_t bit = static_cast<uint8_t>(
                    ( weight_bits_[ e >> 3u ] >> ( e & 7u ) ) & 1u );
                const uint16_t dst = dst_local_[ e ];
                out_post_currents[ dst ] += unpack_bin1b_weight_pa( bit, scale_pa_ );
            }
        }
        return Status{};
    }

    uint64_t CompactBin1bCsr::memory_bytes() const noexcept
    {
        const uint64_t rp = static_cast<uint64_t>( row_ptr_.size() ) * sizeof( uint32_t );
        const uint64_t dst = static_cast<uint64_t>( dst_local_.size() ) * sizeof( uint16_t );
        const uint64_t wb = static_cast<uint64_t>( weight_bits_.size() ) * sizeof( uint8_t );
        return rp + dst + wb;
    }

    Status CompactInt4Csr::init_from_topology( const AdexTier1Topology& topo,
                                               float scale_pa ) noexcept
    {
        if ( !validate_topology_basic( topo ) )
        {
            return Status( Errc::Invalid, "invalid topology for CompactInt4Csr" );
        }
        if ( !std::isfinite( scale_pa ) || scale_pa <= 0.0f )
        {
            return Status( Errc::Invalid, "scale_pa must be finite and > 0" );
        }

        const size_t n_edges = topo.csr_syn_packed.size();
        const size_t n_nib_bytes = ( n_edges == 0u ) ? 0u : ( ( ( n_edges - 1u ) / 2u ) + 1u );
        CompactInt4Csr staged{};
        staged.n_neurons_ = topo.n_neurons;
        staged.scale_pa_ = scale_pa;
        try
        {
            staged.row_ptr_ = topo.csr_row_ptr;
            staged.dst_local_.resize( n_edges, 0u );
            staged.weight_nibbles_.assign( n_nib_bytes, 0u );
        }
        catch ( const std::bad_alloc& )
        {
            return Status( Errc::NoMemory, "out of memory allocating CompactInt4Csr" );
        }

        for ( size_t e = 0u; e < n_edges; e += 2u )
        {
            const uint32_t p0 = topo.csr_syn_packed[ e ];
            const uint32_t dst0 = p0 & kAdexSynDstMask;
            if ( dst0 >= topo.n_neurons )
            {
                return Status( Errc::Invalid, "CompactInt4Csr dst out of bounds" );
            }
            staged.dst_local_[ e ] = static_cast<uint16_t>( dst0 );
            const int8_t q0 = quantize_int4_sym( unpack_topo_signed_weight_pa( p0 ), scale_pa );

            int8_t q1 = 0;
            if ( ( e + 1u ) < n_edges )
            {
                const uint32_t p1 = topo.csr_syn_packed[ e + 1u ];
                const uint32_t dst1 = p1 & kAdexSynDstMask;
                if ( dst1 >= topo.n_neurons )
                {
                    return Status( Errc::Invalid, "CompactInt4Csr odd dst out of bounds" );
                }
                staged.dst_local_[ e + 1u ] = static_cast<uint16_t>( dst1 );
                q1 = quantize_int4_sym( unpack_topo_signed_weight_pa( p1 ), scale_pa );
            }
            staged.weight_nibbles_[ e >> 1u ] = pack_int4_nibble_pair( q0, q1 );
        }

        *this = std::move( staged );
        return Status{};
    }

    void CompactInt4Csr::clear() noexcept
    {
        n_neurons_ = 0u;
        scale_pa_ = 1.0f;
        row_ptr_.clear();
        dst_local_.clear();
        weight_nibbles_.clear();
    }

    Status CompactInt4Csr::accumulate_for_spikes( const std::vector<uint32_t>& spikes,
                                                  std::vector<float>& out_post_currents ) const
        noexcept
    {
        if ( n_neurons_ == 0u || out_post_currents.size() < static_cast<size_t>( n_neurons_ ) )
        {
            return Status( Errc::Invalid, "CompactInt4Csr output buffer size mismatch" );
        }
        std::fill_n( out_post_currents.begin(), static_cast<size_t>( n_neurons_ ), 0.0f );
        for ( const uint32_t pre : spikes )
        {
            if ( pre >= n_neurons_ )
            {
                continue;
            }
            const uint32_t e_begin = row_ptr_[ pre ];
            const uint32_t e_end = row_ptr_[ pre + 1u ];
            for ( uint32_t e = e_begin; e < e_end; ++e )
            {
                const int8_t q = unpack_int4_nibble( weight_nibbles_[ e >> 1u ], ( e & 1u ) != 0u );
                const uint16_t dst = dst_local_[ e ];
                out_post_currents[ dst ] += dequantize_int4_weight_pa( q, scale_pa_ );
            }
        }
        return Status{};
    }

    uint64_t CompactInt4Csr::memory_bytes() const noexcept
    {
        const uint64_t rp = static_cast<uint64_t>( row_ptr_.size() ) * sizeof( uint32_t );
        const uint64_t dst = static_cast<uint64_t>( dst_local_.size() ) * sizeof( uint16_t );
        const uint64_t wn = static_cast<uint64_t>( weight_nibbles_.size() ) * sizeof( uint8_t );
        return rp + dst + wn;
    }

    Status CompactInt8Csr::init_from_topology( const AdexTier1Topology& topo,
                                               float scale_pa ) noexcept
    {
        if ( !validate_topology_basic( topo ) )
        {
            return Status( Errc::Invalid, "invalid topology for CompactInt8Csr" );
        }
        if ( !std::isfinite( scale_pa ) || scale_pa <= 0.0f )
        {
            return Status( Errc::Invalid, "scale_pa must be finite and > 0" );
        }

        const size_t n_edges = topo.csr_syn_packed.size();
        CompactInt8Csr staged{};
        staged.n_neurons_ = topo.n_neurons;
        staged.scale_pa_ = scale_pa;
        try
        {
            staged.row_ptr_ = topo.csr_row_ptr;
            staged.dst_local_.resize( n_edges, 0u );
            staged.weights_i8_.resize( n_edges, 0 );
        }
        catch ( const std::bad_alloc& )
        {
            return Status( Errc::NoMemory, "out of memory allocating CompactInt8Csr" );
        }

        for ( size_t e = 0u; e < n_edges; ++e )
        {
            const uint32_t packed = topo.csr_syn_packed[ e ];
            const uint32_t dst = packed & kAdexSynDstMask;
            if ( dst >= topo.n_neurons )
            {
                return Status( Errc::Invalid, "CompactInt8Csr dst out of bounds" );
            }
            staged.dst_local_[ e ] = static_cast<uint16_t>( dst );
            staged.weights_i8_[ e ] = quantize_int8_sym( unpack_topo_signed_weight_pa( packed ), scale_pa );
        }

        *this = std::move( staged );
        return Status{};
    }

    void CompactInt8Csr::clear() noexcept
    {
        n_neurons_ = 0u;
        scale_pa_ = 1.0f;
        row_ptr_.clear();
        dst_local_.clear();
        weights_i8_.clear();
    }

    Status CompactInt8Csr::accumulate_for_spikes_fp64( const std::vector<uint32_t>& spikes,
                                                       std::vector<double>& out_post_currents ) const
        noexcept
    {
        if ( n_neurons_ == 0u || out_post_currents.size() < static_cast<size_t>( n_neurons_ ) )
        {
            return Status( Errc::Invalid, "CompactInt8Csr fp64 output buffer size mismatch" );
        }
        std::fill_n( out_post_currents.begin(), static_cast<size_t>( n_neurons_ ), 0.0 );
        for ( const uint32_t pre : spikes )
        {
            if ( pre >= n_neurons_ )
            {
                continue;
            }
            const uint32_t e_begin = row_ptr_[ pre ];
            const uint32_t e_end = row_ptr_[ pre + 1u ];
            for ( uint32_t e = e_begin; e < e_end; ++e )
            {
                const uint16_t dst = dst_local_[ e ];
                out_post_currents[ dst ] += dequantize_int8_weight_pa_fp64( weights_i8_[ e ], scale_pa_ );
            }
        }
        return Status{};
    }

    Status CompactInt8Csr::accumulate_for_spikes( const std::vector<uint32_t>& spikes,
                                                  std::vector<float>& out_post_currents ) const
        noexcept
    {
        if ( n_neurons_ == 0u || out_post_currents.size() < static_cast<size_t>( n_neurons_ ) )
        {
            return Status( Errc::Invalid, "CompactInt8Csr output buffer size mismatch" );
        }
        std::fill_n( out_post_currents.begin(), static_cast<size_t>( n_neurons_ ), 0.0f );
        for ( const uint32_t pre : spikes )
        {
            if ( pre >= n_neurons_ )
            {
                continue;
            }
            const uint32_t e_begin = row_ptr_[ pre ];
            const uint32_t e_end = row_ptr_[ pre + 1u ];
            for ( uint32_t e = e_begin; e < e_end; ++e )
            {
                const uint16_t dst = dst_local_[ e ];
                const double acc = static_cast<double>( out_post_currents[ dst ] ) +
                                   dequantize_int8_weight_pa_fp64( weights_i8_[ e ], scale_pa_ );
                out_post_currents[ dst ] = static_cast<float>( acc );
            }
        }
        return Status{};
    }

    uint64_t CompactInt8Csr::memory_bytes() const noexcept
    {
        const uint64_t rp = static_cast<uint64_t>( row_ptr_.size() ) * sizeof( uint32_t );
        const uint64_t dst = static_cast<uint64_t>( dst_local_.size() ) * sizeof( uint16_t );
        const uint64_t wi = static_cast<uint64_t>( weights_i8_.size() ) * sizeof( int8_t );
        return rp + dst + wi;
    }

    Status DirtyModuleTracker::init( uint32_t module_count ) noexcept
    {
        if ( module_count == 0u )
        {
            return Status( Errc::Invalid, "DirtyModuleTracker module_count must be > 0" );
        }
        const uint32_t n_words = ( ( module_count - 1u ) / 64u ) + 1u;
        DirtyModuleTracker staged{};
        staged.module_count_ = module_count;
        staged.dirty_count_ = 0u;
        try
        {
            staged.dirty_words_.assign( n_words, 0uLL );
        }
        catch ( const std::bad_alloc& )
        {
            return Status( Errc::NoMemory, "out of memory allocating DirtyModuleTracker" );
        }
        *this = std::move( staged );
        return Status{};
    }

    void DirtyModuleTracker::reset() noexcept
    {
        std::fill( dirty_words_.begin(), dirty_words_.end(), 0uLL );
        dirty_count_ = 0u;
    }

    bool DirtyModuleTracker::mark_dirty( uint32_t module_idx ) noexcept
    {
        if ( module_idx >= module_count_ )
        {
            return false;
        }
        const uint32_t w_idx = module_idx >> 6u;
        const uint64_t mask = 1uLL << ( module_idx & 63u );
        if ( ( dirty_words_[ w_idx ] & mask ) != 0uLL )
        {
            return false;
        }
        dirty_words_[ w_idx ] |= mask;
        ++dirty_count_;
        return true;
    }

    bool DirtyModuleTracker::is_dirty( uint32_t module_idx ) const noexcept
    {
        if ( module_idx >= module_count_ )
        {
            return false;
        }
        const uint32_t w_idx = module_idx >> 6u;
        const uint64_t mask = 1uLL << ( module_idx & 63u );
        return ( dirty_words_[ w_idx ] & mask ) != 0uLL;
    }

    uint32_t DirtyModuleTracker::drain_dirty_batch( std::vector<uint32_t>& out_modules,
                                                    uint32_t max_batch ) noexcept
    {
        out_modules.clear();
        const uint32_t cap = static_cast<uint32_t>(
            std::min<size_t>( static_cast<size_t>( max_batch ), out_modules.capacity() ) );
        if ( cap == 0u || dirty_count_ == 0u )
        {
            return 0u;
        }
        uint32_t drained = 0u;
        for ( uint32_t w_idx = 0u; w_idx < dirty_words_.size() && drained < cap; ++w_idx )
        {
            uint64_t word = dirty_words_[ w_idx ];
            while ( word != 0uLL && drained < cap )
            {
                const uint32_t bit = static_cast<uint32_t>( __builtin_ctzll( word ) );
                const uint32_t mod = ( w_idx << 6u ) + bit;
                word &= ( word - 1uLL );
                dirty_words_[ w_idx ] &= ~( 1uLL << bit );
                if ( mod >= module_count_ )
                {
                    continue;
                }
                out_modules.push_back( mod );
                ++drained;
                dirty_count_ -= ( dirty_count_ > 0u ) ? 1u : 0u;
            }
        }
        return drained;
    }

    Status ModularCortexEngine::init_single_column( uint32_t col_id,
                                                    const ModularCortexConfig& cfg,
                                                    const AdexSoaConfig& soa_cfg,
                                                    const EventTickConfig& ev_cfg,
                                                    const AdexTier1Topology& topo ) noexcept
    {
        const uint32_t col_n = col_neurons_[ col_id ];
        const SynapseStorageFormat col_fmt = col_formats_[ col_id ];
        if ( topo.n_neurons != col_n )
        {
            return Status( Errc::Invalid, "column topology n_neurons mismatch" );
        }
        AdexTier1Topology empty_topo{};
        const Status empty_st = make_empty_topology( col_n, empty_topo );
        if ( !empty_st.ok() )
        {
            return empty_st;
        }
        Status st = columns_[ col_id ].init( soa_cfg, empty_topo );
        if ( !st.ok() )
        {
            return st;
        }
        st = event_states_[ col_id ].init( col_n, ev_cfg );
        if ( !st.ok() )
        {
            return st;
        }
        if ( col_fmt == SynapseStorageFormat::Bin1bU16Col )
        {
            return bin1b_csrs_[ col_id ].init_from_topology( topo, cfg.compact_weight_scale_pa );
        }
        if ( col_fmt == SynapseStorageFormat::Int4U16Col )
        {
            return int4_csrs_[ col_id ].init_from_topology( topo, cfg.compact_weight_scale_pa );
        }
        if ( col_fmt == SynapseStorageFormat::Int8U16Col )
        {
            return int8_csrs_[ col_id ].init_from_topology( topo, cfg.compact_weight_scale_pa );
        }
        return Status( Errc::Invalid, "unsupported column synapse format" );
    }

    uint64_t ModularCortexEngine::allocated_csr_bytes() const noexcept
    {
        uint64_t total = 0uLL;
        for ( const CompactBin1bCsr& csr : bin1b_csrs_ )
        {
            total += csr.memory_bytes();
        }
        for ( const CompactInt4Csr& csr : int4_csrs_ )
        {
            total += csr.memory_bytes();
        }
        for ( const CompactInt8Csr& csr : int8_csrs_ )
        {
            total += csr.memory_bytes();
        }
        return total;
    }

    uint64_t ModularCortexEngine::allocated_ec_bytes() const noexcept
    {
        return ( static_cast<uint64_t>( ec_row_ptr_.size() ) * sizeof( uint32_t ) ) +
               ( static_cast<uint64_t>( ec_entries_.size() ) * sizeof( uint64_t ) );
    }

    uint64_t ModularCortexEngine::allocated_delay_ring_bytes() const noexcept
    {
        uint64_t total = 0uLL;
        for ( const std::vector<float>& ring : delay_rings_ )
        {
            total += static_cast<uint64_t>( ring.size() ) * sizeof( float );
        }
        for ( const std::vector<uint64_t>& bits : delay_ring_nonzero_bits_ )
        {
            total += static_cast<uint64_t>( bits.size() ) * sizeof( uint64_t );
        }
        return total;
    }

    uint32_t ModularCortexEngine::populate_column_metadata( const ModularCortexConfig& cfg ) noexcept
    {
        size_t running_offset = 0u;
        uint32_t max_col_n = 0u;
        for ( uint32_t c = 0u; c < cfg.num_columns; ++c )
        {
            const uint32_t col_n = resolve_column_neurons( cfg, c );
            col_neurons_[ c ] = col_n;
            col_formats_[ c ] = resolve_column_format( cfg, c );
            col_offsets_[ c ] = running_offset;
            running_offset += static_cast<size_t>( col_n );
            max_col_n = std::max( max_col_n, col_n );
        }
        return max_col_n;
    }

    Status ModularCortexEngine::prepare_column_containers( const ModularCortexConfig& cfg ) noexcept
    {
        bool has_bin1b = false;
        bool has_int4 = false;
        bool has_int8 = false;
        for ( uint32_t c = 0u; c < cfg.num_columns; ++c )
        {
            const SynapseStorageFormat col_fmt = col_formats_[ c ];
            if ( !is_compact_synapse_format( col_fmt ) )
            {
                return Status(
                    Errc::Invalid,
                    "runtime engine supports only Bin1bU16Col, Int4U16Col, or Int8U16Col on CoolPi 4 GB" );
            }
            has_bin1b = has_bin1b || ( col_fmt == SynapseStorageFormat::Bin1bU16Col );
            has_int4 = has_int4 || ( col_fmt == SynapseStorageFormat::Int4U16Col );
            has_int8 = has_int8 || ( col_fmt == SynapseStorageFormat::Int8U16Col );
        }

        try
        {
            columns_.resize( cfg.num_columns );
            event_states_.clear();
            for ( uint32_t c = 0u; c < cfg.num_columns; ++c )
            {
                event_states_.emplace_back();
            }
            if ( has_bin1b )
            {
                bin1b_csrs_.resize( cfg.num_columns );
            }
            if ( has_int4 )
            {
                int4_csrs_.resize( cfg.num_columns );
            }
            if ( has_int8 )
            {
                int8_csrs_.resize( cfg.num_columns );
            }
        }
        catch ( const std::bad_alloc& )
        {
            return Status( Errc::NoMemory, "out of memory allocating modular columns" );
        }
        return Status{};
    }

    Status ModularCortexEngine::init_columns(
        const ModularCortexConfig& cfg,
        const std::vector<AdexTier1Topology>& col_topologies ) noexcept
    {
        if ( col_topologies.size() != static_cast<size_t>( cfg.num_columns ) )
        {
            return Status( Errc::Invalid, "col_topologies size must match num_columns" );
        }
        Status st = prepare_column_containers( cfg );
        if ( !st.ok() )
        {
            return st;
        }

        EventTickConfig ev_cfg{};
        ev_cfg.dt_ms = cfg.dt_ms;

        for ( uint32_t c = 0u; c < cfg.num_columns; ++c )
        {
            AdexSoaConfig soa_cfg{};
            soa_cfg.n_neurons = col_neurons_[ c ];
            soa_cfg.dt_ms = cfg.dt_ms;
            soa_cfg.enable_weyl_phase = cfg.enable_weyl_phase;
            soa_cfg.enable_oracle = false;
            st = init_single_column( c, cfg, soa_cfg, ev_cfg, col_topologies[ c ] );
            if ( !st.ok() )
            {
                return st;
            }
        }
        return Status{};
    }

    Status ModularCortexEngine::init_columns_streaming( const ModularCortexConfig& cfg,
                                                        const ColumnTopologyProviderFn col_provider,
                                                        const void* const provider_ctx ) noexcept
    {
        if ( col_provider == nullptr )
        {
            return Status( Errc::Invalid, "streaming column topology provider must not be null" );
        }
        Status st = prepare_column_containers( cfg );
        if ( !st.ok() )
        {
            return st;
        }

        EventTickConfig ev_cfg{};
        ev_cfg.dt_ms = cfg.dt_ms;

        for ( uint32_t c = 0u; c < cfg.num_columns; ++c )
        {
            AdexTier1Topology col_topo{};
            st = col_provider( c, col_neurons_[ c ], col_formats_[ c ], col_topo, provider_ctx );
            if ( !st.ok() )
            {
                return st;
            }
            AdexSoaConfig soa_cfg{};
            soa_cfg.n_neurons = col_neurons_[ c ];
            soa_cfg.dt_ms = cfg.dt_ms;
            soa_cfg.enable_weyl_phase = cfg.enable_weyl_phase;
            soa_cfg.enable_oracle = false;
            st = init_single_column( c, cfg, soa_cfg, ev_cfg, col_topo );
            if ( !st.ok() )
            {
                return st;
            }
        }
        return Status{};
    }

    Status ModularCortexEngine::validate_ec_routing_tables(
        const ModularCortexConfig& cfg, const std::vector<uint32_t>& ec_row_ptr,
        const std::vector<uint64_t>& ec_entries ) const noexcept
    {
        const size_t total_n = static_cast<size_t>( budget_.total_neurons );
        if ( ec_row_ptr.empty() && ec_entries.empty() )
        {
            return Status{};
        }
        if ( ec_row_ptr.size() != ( total_n + 1u ) || ec_row_ptr.front() != 0u ||
             ec_row_ptr.back() != ec_entries.size() )
        {
            return Status( Errc::Invalid, "ec_row_ptr size or bounds invalid" );
        }
        if ( !std::is_sorted( ec_row_ptr.begin(), ec_row_ptr.end() ) )
        {
            return Status( Errc::Invalid, "ec_row_ptr must be non-decreasing" );
        }
        const uint32_t mod_count = ( cfg.ec_modules > 0u ) ? cfg.ec_modules : cfg.num_columns;
        for ( const uint64_t raw : ec_entries )
        {
            const EcRouteFields f = unpack_ec_route64( raw );
            if ( f.column_id >= cfg.num_columns || f.local_post >= col_neurons_[ f.column_id ] )
            {
                return Status( Errc::Invalid, "EC route target column or local_post out of range" );
            }
            if ( ( f.tag_flags & kEcRouteFlagLearnable ) != 0u && f.src_module >= mod_count )
            {
                return Status( Errc::Invalid, "EC route src_module out of range" );
            }
        }
        return Status{};
    }

    Status ModularCortexEngine::init_ec_routing( const ModularCortexConfig& cfg,
                                                 const std::vector<uint32_t>& ec_row_ptr,
                                                 const std::vector<uint64_t>& ec_entries ) noexcept
    {
        const Status val_st = validate_ec_routing_tables( cfg, ec_row_ptr, ec_entries );
        if ( !val_st.ok() )
        {
            return val_st;
        }
        const size_t total_n = static_cast<size_t>( budget_.total_neurons );
        if ( ec_row_ptr.empty() && ec_entries.empty() )
        {
            try
            {
                ec_row_ptr_.assign( total_n + 1u, 0u );
                ec_entries_.clear();
                return Status{};
            }
            catch ( const std::bad_alloc& )
            {
                return Status( Errc::NoMemory, "out of memory allocating empty EC routing table" );
            }
        }
        try
        {
            ec_row_ptr_ = ec_row_ptr;
            ec_entries_ = ec_entries;
        }
        catch ( const std::bad_alloc& )
        {
            return Status( Errc::NoMemory, "out of memory copying EC routing table" );
        }
        return Status{};
    }

    Status ModularCortexEngine::finalize_staged_init( const ModularCortexConfig& cfg,
                                                      const uint32_t max_col_n ) noexcept
    {
        try
        {
            delay_rings_.resize( cfg.num_columns );
            delay_ring_nonzero_bits_.resize( cfg.num_columns );
            for ( uint32_t c = 0u; c < cfg.num_columns; ++c )
            {
                const size_t ring_len = static_cast<size_t>( kEcDelayRingSlots ) *
                                        static_cast<size_t>( col_neurons_[ c ] );
                delay_rings_[ c ].assign( ring_len, 0.0f );
                const size_t bits_len = static_cast<size_t>( kEcDelayRingSlots ) *
                                        delay_ring_words_per_slot( col_neurons_[ c ] );
                delay_ring_nonzero_bits_[ c ].assign( bits_len, 0uLL );
            }
            scratch_post_currents_.assign( max_col_n, 0.0f );
            if ( !int8_csrs_.empty() )
            {
                scratch_post_currents_fp64_.assign( max_col_n, 0.0 );
            }
        }
        catch ( const std::bad_alloc& )
        {
            return Status( Errc::NoMemory, "out of memory allocating EC delay rings" );
        }

        const uint32_t mod_count = ( cfg.ec_modules > 0u ) ? cfg.ec_modules : cfg.num_columns;
        return dirty_tracker_.init( mod_count );
    }

    Status ModularCortexEngine::init( const ModularCortexConfig& cfg,
                                      const std::vector<AdexTier1Topology>& col_topologies,
                                      const std::vector<uint32_t>& ec_row_ptr,
                                      const std::vector<uint64_t>& ec_entries,
                                      const RuntimeMemorySnapshot* mem_snap ) noexcept
    {
        ModularCortexMemoryBudget validated_budget{};
        Status st = validate_modular_cortex_config( cfg, mem_snap, validated_budget );
        if ( !st.ok() )
        {
            return st;
        }

        ModularCortexEngine staged{};
        staged.cfg_ = cfg;
        staged.budget_ = validated_budget;

        const uint32_t max_col_n = staged.populate_column_metadata( cfg );

        st = staged.init_columns( cfg, col_topologies );
        if ( !st.ok() )
        {
            return st;
        }
        st = staged.init_ec_routing( cfg, ec_row_ptr, ec_entries );
        if ( !st.ok() )
        {
            return st;
        }
        st = staged.finalize_staged_init( cfg, max_col_n );
        if ( !st.ok() )
        {
            return st;
        }

        staged.initialized_ = true;
        staged.faulted_ = false;
        staged.tick_index_ = 0uLL;
        staged.init_generation_ = init_generation_ + 1uLL;
        *this = std::move( staged );
        return Status{};
    }

    Status ModularCortexEngine::init_streaming( const ModularCortexConfig& cfg,
                                                const ColumnTopologyProviderFn col_provider,
                                                const void* const provider_ctx,
                                                std::vector<uint32_t>& ec_row_ptr_io,
                                                std::vector<uint64_t>& ec_entries_io,
                                                const RuntimeMemorySnapshot* const mem_snap ) noexcept
    {
        ModularCortexMemoryBudget validated_budget{};
        Status st = validate_modular_cortex_config( cfg, mem_snap, validated_budget );
        if ( !st.ok() )
        {
            return st;
        }
        if ( col_provider == nullptr )
        {
            return Status( Errc::Invalid, "streaming column topology provider must not be null" );
        }

        ModularCortexEngine staged{};
        staged.cfg_ = cfg;
        staged.budget_ = validated_budget;

        const uint32_t max_col_n = staged.populate_column_metadata( cfg );

        st = staged.validate_ec_routing_tables( cfg, ec_row_ptr_io, ec_entries_io );
        if ( !st.ok() )
        {
            return st;
        }
        st = staged.init_columns_streaming( cfg, col_provider, provider_ctx );
        if ( !st.ok() )
        {
            return st;
        }
        const bool ec_empty = ec_row_ptr_io.empty() && ec_entries_io.empty();
        if ( ec_empty )
        {
            try
            {
                const size_t total_n = static_cast<size_t>( staged.budget_.total_neurons );
                staged.ec_row_ptr_.assign( total_n + 1u, 0u );
                staged.ec_entries_.clear();
            }
            catch ( const std::bad_alloc& )
            {
                return Status( Errc::NoMemory, "out of memory allocating empty EC routing table" );
            }
        }
        st = staged.finalize_staged_init( cfg, max_col_n );
        if ( !st.ok() )
        {
            return st;
        }

        if ( !ec_empty )
        {
            staged.ec_row_ptr_ = std::move( ec_row_ptr_io );
            staged.ec_entries_ = std::move( ec_entries_io );
        }
        staged.initialized_ = true;
        staged.faulted_ = false;
        staged.tick_index_ = 0uLL;
        staged.init_generation_ = init_generation_ + 1uLL;
        *this = std::move( staged );
        return Status{};
    }

    Status ModularCortexEngine::inject_column_current_pa( uint32_t col_id, uint32_t local_neuron,
                                                          float current_pa ) noexcept
    {
        if ( !initialized_ || faulted_ )
        {
            return Status( Errc::Invalid, "ModularCortexEngine not ready; init or reset required" );
        }
        if ( col_id >= cfg_.num_columns || local_neuron >= col_neurons_[ col_id ] )
        {
            return Status( Errc::Invalid, "column or local_neuron out of range" );
        }
        const Status st = columns_[ col_id ].inject_ext_current_pa( local_neuron, current_pa );
        if ( !st.ok() )
        {
            return st;
        }
        event_states_[ col_id ].mark_active( local_neuron );
        return Status{};
    }

    Status ModularCortexEngine::inject_column_syn_current_pa( const uint32_t col_id, const uint32_t local_neuron,
                                                              const float current_pa ) noexcept
    {
        if ( !initialized_ || faulted_ )
        {
            return Status( Errc::Invalid, "ModularCortexEngine not ready; init or reset required" );
        }
        if ( col_id >= cfg_.num_columns || local_neuron >= col_neurons_[ col_id ] )
        {
            return Status( Errc::Invalid, "column or local_neuron out of range" );
        }
        const Status st = columns_[ col_id ].inject_syn_current_pa( local_neuron, current_pa );
        if ( !st.ok() )
        {
            return st;
        }
        event_states_[ col_id ].mark_active( local_neuron );
        return Status{};
    }

    Status ModularCortexEngine::validate_step_preconditions(
        const AdexTier1StepConfig& step_cfg ) const noexcept
    {
        if ( !initialized_ )
        {
            return Status( Errc::Invalid, "ModularCortexEngine not initialized" );
        }
        if ( faulted_ )
        {
            return Status( Errc::Invalid, "ModularCortexEngine faulted; reset() required" );
        }
        if ( !std::isfinite( step_cfg.da_delta ) )
        {
            return Status( Errc::Invalid, "step_cfg.da_delta must be finite" );
        }
        if ( columns_.size() != cfg_.num_columns || delay_rings_.size() != cfg_.num_columns ||
             delay_ring_nonzero_bits_.size() != cfg_.num_columns ||
             event_states_.size() != cfg_.num_columns )
        {
            return Status( Errc::Invalid, "ModularCortexEngine container size mismatch" );
        }
        const uint32_t slot = static_cast<uint32_t>( tick_index_ & ( kEcDelayRingSlots - 1u ) );
        for ( uint32_t c = 0u; c < cfg_.num_columns; ++c )
        {
            const uint32_t col_n_u32 = col_neurons_[ c ];
            const size_t req_ring =
                static_cast<size_t>( kEcDelayRingSlots ) * static_cast<size_t>( col_n_u32 );
            const size_t req_bits = static_cast<size_t>( kEcDelayRingSlots ) *
                                    delay_ring_words_per_slot( col_n_u32 );
            if ( !columns_[ c ].initialized() || delay_rings_[ c ].size() != req_ring ||
                 delay_ring_nonzero_bits_[ c ].size() != req_bits )
            {
                return Status( Errc::Invalid, "ModularCortexEngine column state corrupted" );
            }
            if ( !verify_delay_slot_finite(
                     delay_rings_[ c ], delay_ring_nonzero_bits_[ c ], col_n_u32, slot ) )
            {
                return Status( Errc::Invalid, "non-finite current in EC delay ring" );
            }
        }
        return Status{};
    }

    Status ModularCortexEngine::deliver_delayed_ec_word( const uint32_t col_id,
                                                         const size_t ring_base,
                                                         const size_t word_idx,
                                                         uint64_t word,
                                                         uint32_t& delivered ) noexcept
    {
        const uint32_t col_n_u32 = col_neurons_[ col_id ];
        std::vector<float>& ring = delay_rings_[ col_id ];
        while ( word != 0uLL )
        {
            const uint32_t bit = static_cast<uint32_t>( __builtin_ctzll( word ) );
            word &= ( word - 1uLL );
            const uint32_t n = static_cast<uint32_t>( word_idx << 6u ) + bit;
            if ( n >= col_n_u32 )
            {
                continue;
            }
            const float cur = ring[ ring_base + static_cast<size_t>( n ) ];
            if ( cur == 0.0f )
            {
                continue;
            }
            if ( !std::isfinite( cur ) )
            {
                return Status( Errc::Invalid, "non-finite delayed EC current" );
            }
            const Status st = columns_[ col_id ].inject_syn_current_pa( n, cur );
            if ( !st.ok() )
            {
                return st;
            }
            ring[ ring_base + static_cast<size_t>( n ) ] = 0.0f;
            event_states_[ col_id ].mark_active( n );
            ++delivered;
        }
        return Status{};
    }

    Status ModularCortexEngine::deliver_delayed_ec_for_column(
        const uint32_t col_id, uint32_t& out_delivered ) noexcept
    {
        const uint32_t slot = static_cast<uint32_t>( tick_index_ & ( kEcDelayRingSlots - 1u ) );
        const uint32_t col_n_u32 = col_neurons_[ col_id ];
        const size_t base = static_cast<size_t>( slot ) * static_cast<size_t>( col_n_u32 );
        const size_t words_per_slot = delay_ring_words_per_slot( col_n_u32 );
        const size_t bit_base = static_cast<size_t>( slot ) * words_per_slot;
        std::vector<uint64_t>& bits = delay_ring_nonzero_bits_[ col_id ];
        uint32_t delivered = 0u;
        for ( size_t w = 0u; w < words_per_slot; ++w )
        {
            const uint64_t word = bits[ bit_base + w ];
            if ( word == 0uLL )
            {
                continue;
            }
            bits[ bit_base + w ] = 0uLL;
            const Status st = deliver_delayed_ec_word( col_id, base, w, word, delivered );
            if ( !st.ok() )
            {
                return st;
            }
        }
        out_delivered = delivered;
        return Status{};
    }

    Status ModularCortexEngine::propagate_compact_intra_column( uint32_t col_id ) noexcept
    {
        const std::vector<uint32_t>& spikes = columns_[ col_id ].spike_list();
        if ( spikes.empty() )
        {
            return Status{};
        }
        const uint32_t col_n_u32 = col_neurons_[ col_id ];
        const SynapseStorageFormat col_fmt = col_formats_[ col_id ];
        if ( !is_compact_synapse_format( col_fmt ) )
        {
            return Status( Errc::Invalid, "unsupported column synapse format" );
        }
        Status st = Status{};
        if ( col_fmt == SynapseStorageFormat::Bin1bU16Col )
        {
            st = bin1b_csrs_[ col_id ].accumulate_for_spikes( spikes, scratch_post_currents_ );
        }
        if ( col_fmt == SynapseStorageFormat::Int4U16Col )
        {
            st = int4_csrs_[ col_id ].accumulate_for_spikes( spikes, scratch_post_currents_ );
        }
        if ( col_fmt == SynapseStorageFormat::Int8U16Col )
        {
            st = int8_csrs_[ col_id ].accumulate_for_spikes_fp64( spikes, scratch_post_currents_fp64_ );
        }
        if ( !st.ok() )
        {
            return st;
        }
        for ( uint32_t n = 0u; n < col_n_u32; ++n )
        {
            const float cur = ( col_fmt == SynapseStorageFormat::Int8U16Col )
                                  ? static_cast<float>( scratch_post_currents_fp64_[ n ] )
                                  : scratch_post_currents_[ n ];
            if ( !std::isfinite( cur ) )
            {
                return Status( Errc::Invalid, "non-finite intra-column current" );
            }
            if ( cur != 0.0f )
            {
                const Status inj_st = columns_[ col_id ].inject_syn_current_pa( n, cur );
                if ( !inj_st.ok() )
                {
                    return inj_st;
                }
                event_states_[ col_id ].mark_active( n );
            }
        }
        return Status{};
    }

    Status ModularCortexEngine::enqueue_single_ec_route( const uint64_t raw_entry,
                                                         uint32_t& out_dirty_marked,
                                                         uint32_t& out_sat_flag,
                                                         bool& out_dispatched ) noexcept
    {
        out_dispatched = false;
        const EcRouteFields f = unpack_ec_route64( raw_entry );
        if ( ( f.tag_flags & kEcRouteFlagActive ) == 0u )
        {
            return Status{};
        }
        if ( f.column_id >= cfg_.num_columns || f.local_post >= col_neurons_[ f.column_id ] )
        {
            return Status( Errc::Invalid, "EC route target out of bounds" );
        }
        const uint32_t eff_delay = ( f.delay_ticks == 0u ) ? 1u : f.delay_ticks;
        const uint32_t target_slot =
            static_cast<uint32_t>( ( tick_index_ + eff_delay ) & ( kEcDelayRingSlots - 1u ) );
        const uint32_t dst_col_n = col_neurons_[ f.column_id ];
        const uint32_t local_post = static_cast<uint32_t>( f.local_post );
        const size_t ring_idx = ( static_cast<size_t>( target_slot ) *
                                  static_cast<size_t>( dst_col_n ) ) +
                                static_cast<size_t>( local_post );
        const float w_pa = static_cast<float>( f.weight_q ) / kAdexQScale;
        if ( !accum_ring_current_sat( delay_rings_[ f.column_id ][ ring_idx ], w_pa, out_sat_flag ) )
        {
            return Status( Errc::Invalid, "non-finite EC delay ring accumulation" );
        }
        const size_t words_per_slot = delay_ring_words_per_slot( dst_col_n );
        const size_t word_idx = ( static_cast<size_t>( target_slot ) * words_per_slot ) +
                                static_cast<size_t>( local_post >> 6u );
        delay_ring_nonzero_bits_[ f.column_id ][ word_idx ] |= ( 1uLL << ( local_post & 63u ) );

        const bool track_dirty =
            ( cfg_.plasticity_mode == PlasticityStorageMode::NvmeDirtyModulePaging ) &&
            ( ( f.tag_flags & kEcRouteFlagLearnable ) != 0u );
        if ( track_dirty && dirty_tracker_.mark_dirty( f.src_module ) )
        {
            ++out_dirty_marked;
        }
        out_dispatched = true;
        return Status{};
    }

    Status ModularCortexEngine::enqueue_ec_routes_for_column( const uint32_t col_id,
                                                              uint32_t& out_dispatched,
                                                              uint32_t& out_dirty_marked,
                                                              uint32_t& out_sat_flag ) noexcept
    {
        out_dispatched = 0u;
        const std::vector<uint32_t>& spikes = columns_[ col_id ].spike_list();
        if ( spikes.empty() || ec_entries_.empty() )
        {
            return Status{};
        }
        const uint32_t col_n_u32 = col_neurons_[ col_id ];
        const size_t col_offset = col_offsets_[ col_id ];
        uint32_t dispatched = 0u;

        for ( const uint32_t local_pre : spikes )
        {
            if ( local_pre >= col_n_u32 )
            {
                continue;
            }
            const size_t g_pre = col_offset + static_cast<size_t>( local_pre );
            const uint32_t r_begin = ec_row_ptr_[ g_pre ];
            const uint32_t r_end = ec_row_ptr_[ g_pre + 1u ];
            for ( uint32_t r = r_begin; r < r_end; ++r )
            {
                bool did_dispatch = false;
                const Status st = enqueue_single_ec_route(
                    ec_entries_[ r ], out_dirty_marked, out_sat_flag, did_dispatch );
                if ( !st.ok() )
                {
                    return st;
                }
                if ( did_dispatch )
                {
                    ++dispatched;
                }
            }
        }
        out_dispatched = dispatched;
        return Status{};
    }

    Status ModularCortexEngine::step( const AdexTier1StepConfig& step_cfg,
                                      ModularCortexStepMetrics& out_metrics ) noexcept
    {
        const Status pre_st = validate_step_preconditions( step_cfg );
        if ( !pre_st.ok() )
        {
            return pre_st;
        }

        ModularCortexStepMetrics acc{};
        for ( uint32_t c = 0u; c < cfg_.num_columns; ++c )
        {
            uint32_t delivered = 0u;
            const Status del_st = deliver_delayed_ec_for_column( c, delivered );
            if ( !del_st.ok() )
            {
                faulted_ = true;
                return del_st;
            }
            acc.ec_routes_delivered += delivered;

            EventStepMetrics col_m{};
            const Status st = event_states_[ c ].step_event( columns_[ c ], step_cfg, col_m );
            if ( !st.ok() )
            {
                faulted_ = true;
                return st;
            }
            acc.total_spikes += col_m.spike_count;
            acc.total_active_neurons += col_m.active_neurons;
            acc.sat_flag_or |= col_m.sat_flag;
            if ( col_m.w_hot_active_bytes > acc.max_col_hot_active_bytes )
            {
                acc.max_col_hot_active_bytes = col_m.w_hot_active_bytes;
            }
        }

        for ( uint32_t c = 0u; c < cfg_.num_columns; ++c )
        {
            const Status prop_st = propagate_compact_intra_column( c );
            if ( !prop_st.ok() )
            {
                faulted_ = true;
                return prop_st;
            }
            uint32_t dispatched = 0u;
            const Status enq_st = enqueue_ec_routes_for_column(
                c, dispatched, acc.dirty_modules_marked, acc.sat_flag_or );
            if ( !enq_st.ok() )
            {
                faulted_ = true;
                return enq_st;
            }
            acc.ec_routes_dispatched += dispatched;
        }

        ++tick_index_;
        out_metrics = acc;
        return Status{};
    }

    void ModularCortexEngine::reset() noexcept
    {
        for ( uint32_t c = 0u; c < columns_.size(); ++c )
        {
            columns_[ c ].reset();
            event_states_[ c ].reset();
            std::fill( delay_rings_[ c ].begin(), delay_rings_[ c ].end(), 0.0f );
            std::fill( delay_ring_nonzero_bits_[ c ].begin(),
                       delay_ring_nonzero_bits_[ c ].end(), 0uLL );
        }
        std::fill( scratch_post_currents_.begin(), scratch_post_currents_.end(), 0.0f );
        std::fill( scratch_post_currents_fp64_.begin(), scratch_post_currents_fp64_.end(), 0.0 );
        dirty_tracker_.reset();
        tick_index_ = 0uLL;
        ++init_generation_;
        faulted_ = false;
    }

    uint32_t ModularCortexEngine::column_neurons( uint32_t col_id ) const noexcept
    {
        if ( !initialized_ || col_id >= cfg_.num_columns || col_id >= kModularMaxColumns )
        {
            return 0u;
        }
        return col_neurons_[ col_id ];
    }

    SynapseStorageFormat ModularCortexEngine::column_format( uint32_t col_id ) const noexcept
    {
        if ( !initialized_ || col_id >= cfg_.num_columns || col_id >= kModularMaxColumns )
        {
            return cfg_.syn_format;
        }
        return col_formats_[ col_id ];
    }

    size_t ModularCortexEngine::column_global_offset( uint32_t col_id ) const noexcept
    {
        if ( !initialized_ || col_id >= cfg_.num_columns || col_id >= kModularMaxColumns )
        {
            return 0u;
        }
        return col_offsets_[ col_id ];
    }

    const AdexTier1SoaCore* ModularCortexEngine::column_core( uint32_t col_id ) const noexcept
    {
        if ( !initialized_ || col_id >= columns_.size() )
        {
            return nullptr;
        }
        return &columns_[ col_id ];
    }

}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
