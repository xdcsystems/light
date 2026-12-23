// SPDX-License-Identifier: MIT
// src/core/bion_format_v16.cpp
// Non-cyclic CRC32C, strict structural validation, and one-way v15->v16 migration for .bion v16.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <utility>
#include <vector>

#include "core/bion_format_v16.hpp"
#include "core/crc32c.hpp"

namespace
{
    bool is_zero_range( const uint8_t* const buf, const uint64_t begin, const uint64_t end ) noexcept
    {
        return std::all_of( buf + begin, buf + end, []( const uint8_t byte ) noexcept { return byte == 0u; } );
    }

    bool has_bionv_magic_prefix( const uint8_t* const file_bytes ) noexcept
    {
        constexpr std::array<uint8_t, 5> magic_prefix = { { 'B', 'I', 'O', 'N', 'V' } };
        return std::memcmp( file_bytes, magic_prefix.data(), magic_prefix.size() ) == 0;
    }

    bool section_flags_valid_v16( const uint32_t section_id, const uint32_t flags ) noexcept
    {
        if ( section_id == bion::kSecV16SlowBioCurator )
        {
            return ( flags & ~bion::kSecFlagHasHorizonContract ) == 0u;
        }
        if ( section_id == bion::kSecTier1AdexState )
        {
            const uint32_t allowed = bion::kSecFlagTier1SoaInt16R2 | bion::kSecFlagTier1CompactModular;
            if ( ( flags & ~allowed ) != 0u )
            {
                return false;
            }
            const bool has_r2 = ( flags & bion::kSecFlagTier1SoaInt16R2 ) != 0u;
            const bool has_r3 = ( flags & bion::kSecFlagTier1CompactModular ) != 0u;
            return !( has_r2 && has_r3 );
        }
        return flags == 0u;
    }

    void write_le16( uint8_t* const dst, const uint16_t v ) noexcept
    {
        dst[0] = static_cast<uint8_t>( v & 0xFFu );
        dst[1] = static_cast<uint8_t>( ( v >> 8u ) & 0xFFu );
    }

    void write_le32( uint8_t* const dst, const uint32_t v ) noexcept
    {
        dst[0] = static_cast<uint8_t>( v & 0xFFu );
        dst[1] = static_cast<uint8_t>( ( v >> 8u ) & 0xFFu );
        dst[2] = static_cast<uint8_t>( ( v >> 16u ) & 0xFFu );
        dst[3] = static_cast<uint8_t>( ( v >> 24u ) & 0xFFu );
    }

    void write_le64( uint8_t* const dst, const uint64_t v ) noexcept
    {
        write_le32( dst, static_cast<uint32_t>( v & 0xFFFFFFFFuLL ) );
        write_le32( dst + 4, static_cast<uint32_t>( ( v >> 32u ) & 0xFFFFFFFFuLL ) );
    }

    uint16_t read_le16( const uint8_t* const src ) noexcept
    {
        return static_cast<uint16_t>( static_cast<uint16_t>( src[0] ) |
                                      ( static_cast<uint16_t>( src[1] ) << 8u ) );
    }

    uint32_t read_le32( const uint8_t* const src ) noexcept
    {
        return static_cast<uint32_t>( src[0] ) |
               ( static_cast<uint32_t>( src[1] ) << 8u ) |
               ( static_cast<uint32_t>( src[2] ) << 16u ) |
               ( static_cast<uint32_t>( src[3] ) << 24u );
    }

    uint64_t read_le64( const uint8_t* const src ) noexcept
    {
        return static_cast<uint64_t>( read_le32( src ) ) |
               ( static_cast<uint64_t>( read_le32( src + 4 ) ) << 32u );
    }

    Status validate_v16_section_table( const bion::HeaderV16& header, const uint64_t total_file_bytes ) noexcept
    {
        uint64_t min_offset = bion::kHeaderBytesV16;
        for ( uint32_t i = 0u; i < bion::kSecCountV16; ++i )
        {
            const bion::SectionEntry& sec = header.sections[i];
            if ( sec.section_id != i )
            {
                return make_status( Errc::Invalid, "bion v16 section_id mismatch" );
            }
            if ( sec.reserved != 0u )
            {
                return make_status( Errc::Invalid, "bion v16 section reserved field must be zero" );
            }
            if ( !section_flags_valid_v16( i, sec.flags ) )
            {
                return make_status( Errc::Invalid, "bion v16 section has unknown flags" );
            }
            if ( ( sec.offset_bytes % bion::kSectionAlignBytes ) != 0u )
            {
                return make_status( Errc::Invalid, "bion v16 section offset not 64-byte aligned" );
            }
            if ( sec.offset_bytes < min_offset || sec.offset_bytes > total_file_bytes )
            {
                return make_status( Errc::Invalid, "bion v16 section offset out of order or out of bounds" );
            }
            if ( sec.length_bytes > ( total_file_bytes - sec.offset_bytes ) )
            {
                return make_status( Errc::Invalid, "bion v16 section length exceeds file size" );
            }
            const uint64_t raw_end = sec.offset_bytes + sec.length_bytes;
            const uint64_t padded_end = bion::align_up_64( raw_end );
            if ( padded_end < raw_end || padded_end > total_file_bytes )
            {
                return make_status( Errc::Invalid, "bion v16 section padded end exceeds file size" );
            }
            min_offset = padded_end;
        }
        return {};
    }

    Status validate_v16_header_metadata( const bion::HeaderV16& header, const uint64_t actual_file_bytes ) noexcept
    {
        if ( std::memcmp( header.magic, bion::kMagicV16.data(), bion::kMagicV16.size() ) != 0 )
        {
            return make_status( Errc::Invalid, "bion v16 magic mismatch" );
        }
        if ( header.format_version != bion::kFormatVersionV16 )
        {
            return make_status( Errc::Unsupported, "bion v16 format version mismatch" );
        }
        if ( header.endian_marker != bion::kEndianMarker )
        {
            return make_status( Errc::Unsupported, "bion v16 endian marker mismatch" );
        }
        if ( header.header_bytes != bion::kHeaderBytesV16 )
        {
            return make_status( Errc::Invalid, "bion v16 header_bytes must be 384" );
        }
        if ( actual_file_bytes > bion::kMaxBionFileBytes || header.total_file_bytes != actual_file_bytes ||
             actual_file_bytes < bion::kHeaderBytesV16 || ( actual_file_bytes % bion::kSectionAlignBytes ) != 0u )
        {
            return make_status( Errc::Invalid, "bion v16 total_file_bytes invalid, unaligned, or exceeds cap" );
        }
        if ( header.active_neurons == 0u || header.active_neurons > bion::kMaxNeuronsPool ||
             header.active_compartments > bion::kMaxCompsPool || header.active_synapses > bion::kMaxSynapsesPool )
        {
            return make_status( Errc::Invalid, "bion v16 active topology counts out of pool bounds" );
        }
        for ( const double v : header.m_total_ref_mol )
        {
            if ( !std::isfinite( v ) || v < 0.0 )
            {
                return make_status( Errc::Invalid, "bion v16 m_total_ref_mol must be finite and non-negative" );
            }
        }
        const bool all_reserved_zero =
            std::all_of( std::begin( header.reserved_zero ), std::end( header.reserved_zero ),
                         []( const uint64_t word ) noexcept { return word == 0uLL; } );
        if ( !all_reserved_zero )
        {
            return make_status( Errc::Invalid, "bion v16 reserved_zero header words must be zero" );
        }
        return {};
    }

    bool validate_tier1_blob_ptrs( const bion::Tier1SectionBlobs& tier1 ) noexcept
    {
        if ( tier1.csr_bytes > 0uLL && tier1.csr_data == nullptr )
        {
            return false;
        }
        if ( tier1.adex_bytes > 0uLL && tier1.adex_data == nullptr )
        {
            return false;
        }
        if ( tier1.shadow_bytes > 0uLL && tier1.shadow_data == nullptr )
        {
            return false;
        }
        return true;
    }

    bool checked_add_aligned_section( uint64_t& cursor, const uint64_t len ) noexcept
    {
        if ( len > bion::kMaxBionFileBytes )
        {
            return false;
        }
        const uint64_t padded = bion::align_up_64( len );
        if ( len > 0uLL && padded < len )
        {
            return false;
        }
        if ( padded > ( bion::kMaxBionFileBytes - cursor ) )
        {
            return false;
        }
        cursor += padded;
        return true;
    }

    Status build_v16_migration_header( const bion::HeaderV15& src_hdr,
                                       const std::array<uint64_t, bion::kSecCountV16>& sec_lens,
                                       uint64_t& out_total_bytes,
                                       bion::HeaderV16& out_hdr ) noexcept
    {
        bion::HeaderV16 dst_hdr{};
        std::copy_n( bion::kMagicV16.data(), bion::kMagicV16.size(), dst_hdr.magic );
        dst_hdr.format_version = bion::kFormatVersionV16;
        dst_hdr.endian_marker = bion::kEndianMarker;
        dst_hdr.header_bytes = bion::kHeaderBytesV16;
        dst_hdr.generation_id = src_hdr.generation_id;
        dst_hdr.timestamp_utc_ns = src_hdr.timestamp_utc_ns;
        dst_hdr.struct_schema_hash = src_hdr.struct_schema_hash;
        dst_hdr.active_neurons = src_hdr.active_neurons;
        dst_hdr.active_compartments = src_hdr.active_compartments;
        dst_hdr.active_synapses = src_hdr.active_synapses;
        dst_hdr.min_axonal_delay_ticks = src_hdr.min_axonal_delay_ticks;
        std::copy_n( src_hdr.m_total_ref_mol, 4u, dst_hdr.m_total_ref_mol );

        uint64_t cursor = bion::kHeaderBytesV16;
        for ( uint32_t i = 0u; i < bion::kSecCountV16; ++i )
        {
            dst_hdr.sections[i].section_id = i;
            dst_hdr.sections[i].flags = ( i < bion::kSecCount ) ? src_hdr.sections[i].flags : 0u;
            dst_hdr.sections[i].offset_bytes = cursor;
            dst_hdr.sections[i].length_bytes = sec_lens[i];
            dst_hdr.sections[i].reserved = 0u;
            if ( !checked_add_aligned_section( cursor, sec_lens[i] ) )
            {
                return make_status( Errc::Invalid, "bion v16 migrated file exceeds 64 MiB cap" );
            }
        }
        dst_hdr.total_file_bytes = cursor;
        out_total_bytes = cursor;
        out_hdr = dst_hdr;
        return {};
    }

    Status build_v15_tier0_header( const bion::HeaderV16& src_hdr, bion::HeaderV15& out_hdr ) noexcept
    {
        bion::HeaderV15 dst_hdr {};
        std::copy_n( bion::kMagic.data(), bion::kMagic.size(), dst_hdr.magic );
        dst_hdr.format_version = bion::kFormatVersion;
        dst_hdr.endian_marker = bion::kEndianMarker;
        dst_hdr.header_bytes = bion::kHeaderBytes;
        dst_hdr.generation_id = src_hdr.generation_id;
        dst_hdr.timestamp_utc_ns = src_hdr.timestamp_utc_ns;
        dst_hdr.struct_schema_hash = src_hdr.struct_schema_hash;
        dst_hdr.active_neurons = src_hdr.active_neurons;
        dst_hdr.active_compartments = src_hdr.active_compartments;
        dst_hdr.active_synapses = src_hdr.active_synapses;
        dst_hdr.min_axonal_delay_ticks = src_hdr.min_axonal_delay_ticks;
        std::copy_n( src_hdr.m_total_ref_mol, 4u, dst_hdr.m_total_ref_mol );

        uint64_t cursor = bion::kHeaderBytes;
        for ( uint32_t i = 0u; i < bion::kSecCount; ++i )
        {
            dst_hdr.sections[i].section_id = i;
            dst_hdr.sections[i].flags = src_hdr.sections[i].flags;
            dst_hdr.sections[i].offset_bytes = cursor;
            dst_hdr.sections[i].length_bytes = src_hdr.sections[i].length_bytes;
            dst_hdr.sections[i].reserved = 0u;
            if ( !checked_add_aligned_section( cursor, src_hdr.sections[i].length_bytes ) )
            {
                return make_status( Errc::Invalid, "bion v16 tier0 extraction exceeds 64 MiB cap" );
            }
        }
        dst_hdr.total_file_bytes = cursor;
        out_hdr = dst_hdr;
        return {};
    }

    Status stage_v15_tier0_sections( const uint8_t* const src_v16,
                                     const bion::HeaderV16& src_hdr,
                                     const bion::HeaderV15& dst_hdr,
                                     std::vector<uint8_t>& staged_v15 ) noexcept
    {
        try
        {
            staged_v15.assign( static_cast<size_t>( dst_hdr.total_file_bytes ), 0u );
            for ( uint32_t i = 0u; i < bion::kSecCount; ++i )
            {
                const uint64_t len = src_hdr.sections[i].length_bytes;
                if ( len > 0uLL )
                {
                    std::copy_n( src_v16 + src_hdr.sections[i].offset_bytes, static_cast<size_t>( len ),
                                 staged_v15.data() + dst_hdr.sections[i].offset_bytes );
                }
            }
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "bion v16 tier0 extraction out of memory" );
        }
        return {};
    }

    Status stage_v16_tier1_sections( const uint8_t* const src_v16,
                                     const bion::HeaderV16& src_hdr,
                                     std::array<std::vector<uint8_t>, 3>& staged_t1,
                                     std::array<uint32_t, 3>& staged_flags ) noexcept
    {
        try
        {
            for ( uint32_t j = 0u; j < 3u; ++j )
            {
                const bion::SectionEntry& sec = src_hdr.sections[bion::kSecTier1CsrTopology + j];
                staged_flags[j] = sec.flags;
                if ( sec.length_bytes > 0uLL )
                {
                    const uint8_t* const ptr = src_v16 + sec.offset_bytes;
                    staged_t1[j].assign( ptr, ptr + static_cast<size_t>( sec.length_bytes ) );
                }
            }
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "bion v16 tier0 extraction out of memory" );
        }
        return {};
    }
}  // namespace

namespace bion
{
    Status BionReadScratch::reserve( const size_t capacity_bytes ) noexcept
    {
        if ( capacity_bytes > kMaxBionFileBytes )
        {
            return make_status( Errc::Invalid, "bion read scratch capacity exceeds 64 MiB cap" );
        }
        try
        {
            bytes.reserve( capacity_bytes );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "bion read scratch allocation failed" );
        }
        return {};
    }

    BionFormatTag detect_bion_version( const uint8_t* const file_bytes, const uint64_t actual_file_bytes ) noexcept
    {
        if ( file_bytes == nullptr || actual_file_bytes < 12uLL )
        {
            return BionFormatTag::Unknown;
        }
        uint16_t ver = 0u;
        std::memcpy( &ver, file_bytes + 8u, sizeof( ver ) );
        if ( std::memcmp( file_bytes, kMagic.data(), kMagic.size() ) == 0 && ver == kFormatVersion )
        {
            return BionFormatTag::V15;
        }
        if ( std::memcmp( file_bytes, kMagicV16.data(), kMagicV16.size() ) == 0 && ver == kFormatVersionV16 )
        {
            return BionFormatTag::V16;
        }
        return BionFormatTag::Unknown;
    }

    uint32_t compute_header_crc32c_v16( const HeaderV16& header ) noexcept
    {
        return core::crc32c( &header, offsetof( HeaderV16, header_crc32c ) );
    }

    uint32_t compute_total_file_crc32c_v16( const uint8_t* const file_bytes, const uint64_t total_file_bytes ) noexcept
    {
        if ( file_bytes == nullptr || total_file_bytes <= kHeaderBytesV16 )
        {
            return 0u;
        }
        return core::crc32c( file_bytes + kHeaderBytesV16, static_cast<size_t>( total_file_bytes - kHeaderBytesV16 ) );
    }

    Status finalize_header_v16( HeaderV16& header, const uint8_t* const file_bytes, const uint64_t total_file_bytes ) noexcept
    {
        if ( file_bytes == nullptr )
        {
            return make_status( Errc::Invalid, "bion v16 null file buffer" );
        }
        const Status meta = validate_v16_header_metadata( header, total_file_bytes );
        if ( !meta.ok() )
        {
            return meta;
        }
        const Status table = validate_v16_section_table( header, total_file_bytes );
        if ( !table.ok() )
        {
            return table;
        }
        for ( SectionEntry& sec : header.sections )
        {
            sec.section_crc32c = compute_section_crc32c( file_bytes + sec.offset_bytes, sec.length_bytes );
        }
        header.header_crc32c = compute_header_crc32c_v16( header );
        header.total_file_crc32c = compute_total_file_crc32c_v16( file_bytes, total_file_bytes );
        return {};
    }

    Status validate_header_v16( const HeaderV16& header, const uint64_t actual_file_bytes ) noexcept
    {
        const Status meta = validate_v16_header_metadata( header, actual_file_bytes );
        if ( !meta.ok() )
        {
            return meta;
        }
        const Status table = validate_v16_section_table( header, actual_file_bytes );
        if ( !table.ok() )
        {
            return table;
        }
        if ( compute_header_crc32c_v16( header ) != header.header_crc32c )
        {
            return make_status( Errc::Invalid, "bion v16 header_crc32c mismatch" );
        }
        return {};
    }

    Status validate_file_v16( const uint8_t* const file_bytes, const uint64_t actual_file_bytes ) noexcept
    {
        if ( file_bytes == nullptr || actual_file_bytes < kHeaderBytesV16 )
        {
            return make_status( Errc::Invalid, "bion v16 buffer too small" );
        }
        if ( actual_file_bytes > kMaxBionFileBytes )
        {
            return make_status( Errc::Invalid, "bion v16 file exceeds 64 MiB cap" );
        }

        HeaderV16 header{};
        std::memcpy( &header, file_bytes, sizeof( header ) );

        const Status hdr_status = validate_header_v16( header, actual_file_bytes );
        if ( !hdr_status.ok() )
        {
            return hdr_status;
        }
        if ( compute_total_file_crc32c_v16( file_bytes, actual_file_bytes ) != header.total_file_crc32c )
        {
            return make_status( Errc::Invalid, "bion v16 total_file_crc32c mismatch" );
        }

        uint64_t cursor = kHeaderBytesV16;
        for ( const SectionEntry& sec : header.sections )
        {
            if ( !is_zero_range( file_bytes, cursor, sec.offset_bytes ) )
            {
                return make_status( Errc::Invalid, "bion v16 non-zero inter-section padding" );
            }
            const uint32_t actual_crc = compute_section_crc32c( file_bytes + sec.offset_bytes, sec.length_bytes );
            if ( actual_crc != sec.section_crc32c )
            {
                return make_status( Errc::Invalid, "bion v16 section_crc32c mismatch" );
            }
            const uint64_t raw_end = sec.offset_bytes + sec.length_bytes;
            const uint64_t padded_end = align_up_64( raw_end );
            if ( !is_zero_range( file_bytes, raw_end, padded_end ) )
            {
                return make_status( Errc::Invalid, "bion v16 non-zero section tail padding" );
            }
            cursor = padded_end;
        }

        if ( !is_zero_range( file_bytes, cursor, actual_file_bytes ) )
        {
            return make_status( Errc::Invalid, "bion v16 non-zero trailing padding" );
        }

        bool has_horizon = false;
        BionHorizonContract horizon{};
        const Status hor_st = extract_horizon_contract_v16( file_bytes, actual_file_bytes, has_horizon, horizon );
        if ( !hor_st.ok() )
        {
            return hor_st;
        }
        bool has_t1_r2 = false;
        Tier1SchemaMetaV16R2 t1_meta{};
        const Status r2_st = extract_tier1_meta_v16( file_bytes, actual_file_bytes, has_t1_r2, t1_meta );
        if ( !r2_st.ok() )
        {
            return r2_st;
        }
        bool has_t1_r3 = false;
        Tier1SchemaMetaV16R3 t1_meta_r3{};
        return extract_tier1_meta_v16_r3( file_bytes, actual_file_bytes, has_t1_r3, t1_meta_r3 );
    }

    void serialize_tier1_meta_r2_le( const Tier1SchemaMetaV16R2& meta, uint8_t* const out_32b ) noexcept
    {
        if ( out_32b == nullptr )
        {
            return;
        }
        write_le16( out_32b + 0, meta.schema_revision );
        write_le16( out_32b + 2, meta.integrator_mode );
        write_le32( out_32b + 4, meta.dt_us );
        write_le16( out_32b + 8, meta.state_bytes_per_neuron );
        write_le16( out_32b + 10, meta.syn_bytes_per_edge );
        write_le16( out_32b + 12, meta.elig_frac_bits );
        write_le16( out_32b + 14, meta.flags_zero );
        write_le32( out_32b + 16, meta.tier1_neurons );
        write_le32( out_32b + 20, meta.tier1_synapses );
        write_le64( out_32b + 24, meta.reserved_zero );
    }

    void deserialize_tier1_meta_r2_le( const uint8_t* const in_32b, Tier1SchemaMetaV16R2& out_meta ) noexcept
    {
        if ( in_32b == nullptr )
        {
            out_meta = Tier1SchemaMetaV16R2 {};
            return;
        }
        out_meta.schema_revision = read_le16( in_32b + 0 );
        out_meta.integrator_mode = read_le16( in_32b + 2 );
        out_meta.dt_us = read_le32( in_32b + 4 );
        out_meta.state_bytes_per_neuron = read_le16( in_32b + 8 );
        out_meta.syn_bytes_per_edge = read_le16( in_32b + 10 );
        out_meta.elig_frac_bits = read_le16( in_32b + 12 );
        out_meta.flags_zero = read_le16( in_32b + 14 );
        out_meta.tier1_neurons = read_le32( in_32b + 16 );
        out_meta.tier1_synapses = read_le32( in_32b + 20 );
        out_meta.reserved_zero = read_le64( in_32b + 24 );
    }

    Status validate_tier1_meta_r2( const Tier1SchemaMetaV16R2& meta ) noexcept
    {
        if ( meta.schema_revision != kSchemaRevisionV16R2 )
        {
            return make_status( Errc::Unsupported, "bion v16 unsupported tier1 schema_revision" );
        }
        if ( meta.integrator_mode != kIntegratorModeEuler )
        {
            return make_status( Errc::Unsupported, "bion v16 unsupported tier1 integrator_mode (only 0=euler)" );
        }
        if ( meta.dt_us != 500u && meta.dt_us != 1000u )
        {
            return make_status( Errc::Invalid, "bion v16 tier1 dt_us must be 500 or 1000" );
        }
        if ( meta.state_bytes_per_neuron != kTier1SoaStateBytesPerNeuron ||
             meta.syn_bytes_per_edge != kTier1SoaSynBytesPerEdge ||
             meta.elig_frac_bits != kTier1SoaEligFracBits )
        {
            return make_status( Errc::Invalid, "bion v16 tier1 SoA layout constants mismatch" );
        }
        if ( meta.flags_zero != 0u || meta.reserved_zero != 0uLL )
        {
            return make_status( Errc::Invalid, "bion v16 tier1 r2 reserved fields must be zero" );
        }
        if ( meta.tier1_neurons == 0u && meta.tier1_synapses > 0u )
        {
            return make_status( Errc::Invalid, "v16 r2 tier1 synapses non-zero with zero neurons" );
        }
        return {};
    }

    Status extract_tier1_meta_v16( const uint8_t* const file_bytes,
                                   const uint64_t actual_file_bytes,
                                   bool& out_present,
                                   Tier1SchemaMetaV16R2& out_meta ) noexcept
    {
        if ( file_bytes == nullptr || actual_file_bytes < kHeaderBytesV16 )
        {
            return make_status( Errc::Invalid, "bion v16 buffer too small for tier1 meta extraction" );
        }
        HeaderV16 header{};
        std::memcpy( &header, file_bytes, sizeof( header ) );
        const Status hdr_st = validate_header_v16( header, actual_file_bytes );
        if ( !hdr_st.ok() )
        {
            return hdr_st;
        }
        const SectionEntry& state_sec = header.sections[kSecTier1AdexState];
        if ( !section_flags_valid_v16( kSecTier1AdexState, state_sec.flags ) )
        {
            return make_status( Errc::Invalid, "bion v16 tier1 state section has unknown or conflicting flags" );
        }
        if ( ( state_sec.flags & kSecFlagTier1SoaInt16R2 ) == 0u )
        {
            out_present = false;
            out_meta = Tier1SchemaMetaV16R2{};
            return {};
        }
        if ( state_sec.length_bytes < kTier1MetaR2Bytes )
        {
            return make_status( Errc::Invalid, "bion v16 tier1 state section too short for r2 metadata" );
        }
        const uint64_t meta_off = state_sec.offset_bytes + ( state_sec.length_bytes - kTier1MetaR2Bytes );
        Tier1SchemaMetaV16R2 parsed{};
        deserialize_tier1_meta_r2_le( file_bytes + meta_off, parsed );
        const Status meta_st = validate_tier1_meta_r2( parsed );
        if ( !meta_st.ok() )
        {
            return meta_st;
        }
        const uint64_t expected_state_bytes =
            static_cast<uint64_t>( parsed.tier1_neurons ) * kTier1SoaStateBytesPerNeuron + kTier1MetaR2Bytes;
        const uint64_t expected_syn_bytes =
            static_cast<uint64_t>( parsed.tier1_synapses ) * kTier1SoaSynBytesPerEdge;
        const SectionEntry& shadow_sec = header.sections[kSecTier1ShadowWeights];
        if ( state_sec.length_bytes != expected_state_bytes || shadow_sec.length_bytes != expected_syn_bytes )
        {
            return make_status( Errc::Invalid, "bion v16 r2 tier1 payload lengths do not match metadata" );
        }
        out_present = true;
        out_meta = parsed;
        return {};
    }

    void serialize_tier1_meta_r3_le( const Tier1SchemaMetaV16R3& meta, uint8_t* const out_48b ) noexcept
    {
        if ( out_48b == nullptr )
        {
            return;
        }
        write_le16( out_48b + 0, meta.schema_revision );
        write_le16( out_48b + 2, meta.integrator_mode );
        write_le32( out_48b + 4, meta.dt_us );
        write_le16( out_48b + 8, meta.active_columns );
        write_le16( out_48b + 10, meta.shard_count );
        write_le16( out_48b + 12, meta.max_neurons_per_shard );
        write_le16( out_48b + 14, meta.flags_zero );
        write_le32( out_48b + 16, meta.total_neurons );
        write_le32( out_48b + 20, meta.total_synapses );
        write_le32( out_48b + 24, meta.sidecar_manifest_crc32c );
        write_le32( out_48b + 28, meta.reserved_zero_u32 );
        write_le64( out_48b + 32, meta.bion_generation_id );
        write_le64( out_48b + 40, meta.reserved_zero_u64 );
    }

    void deserialize_tier1_meta_r3_le( const uint8_t* const in_48b, Tier1SchemaMetaV16R3& out_meta ) noexcept
    {
        if ( in_48b == nullptr )
        {
            out_meta = Tier1SchemaMetaV16R3 {};
            return;
        }
        out_meta.schema_revision = read_le16( in_48b + 0 );
        out_meta.integrator_mode = read_le16( in_48b + 2 );
        out_meta.dt_us = read_le32( in_48b + 4 );
        out_meta.active_columns = read_le16( in_48b + 8 );
        out_meta.shard_count = read_le16( in_48b + 10 );
        out_meta.max_neurons_per_shard = read_le16( in_48b + 12 );
        out_meta.flags_zero = read_le16( in_48b + 14 );
        out_meta.total_neurons = read_le32( in_48b + 16 );
        out_meta.total_synapses = read_le32( in_48b + 20 );
        out_meta.sidecar_manifest_crc32c = read_le32( in_48b + 24 );
        out_meta.reserved_zero_u32 = read_le32( in_48b + 28 );
        out_meta.bion_generation_id = read_le64( in_48b + 32 );
        out_meta.reserved_zero_u64 = read_le64( in_48b + 40 );
    }

    Status validate_tier1_meta_r3( const Tier1SchemaMetaV16R3& meta ) noexcept
    {
        if ( meta.schema_revision != kSchemaRevisionV16R3 )
        {
            return make_status( Errc::Unsupported, "bion v16 r3 unsupported schema_revision" );
        }
        if ( meta.integrator_mode != kIntegratorModeEuler )
        {
            return make_status( Errc::Unsupported, "bion v16 r3 unsupported integrator_mode" );
        }
        if ( meta.dt_us != kTier1R3RequiredDtUs )
        {
            return make_status( Errc::Invalid, "bion v16 r3 requires dt_us == 500 (AC-05-N1)" );
        }
        if ( meta.active_columns == 0u || meta.active_columns > kTier1R3MaxColumns )
        {
            return make_status( Errc::Invalid, "bion v16 r3 active_columns out of [1, 16]" );
        }
        if ( meta.shard_count > kTier1R3MaxShards )
        {
            return make_status( Errc::Invalid, "bion v16 r3 shard_count exceeds 510" );
        }
        if ( meta.max_neurons_per_shard == 0u || meta.max_neurons_per_shard > kTier1R3MaxNeuronsPerShard )
        {
            return make_status( Errc::Invalid, "bion v16 r3 max_neurons_per_shard exceeds 600N" );
        }
        if ( meta.total_neurons > kTier1R3MaxTotalNeurons )
        {
            return make_status( Errc::Invalid, "bion v16 r3 total_neurons exceeds 300K" );
        }
        if ( meta.total_neurons == 0u && ( meta.total_synapses > 0u || meta.shard_count > 0u ) )
        {
            return make_status( Errc::Invalid, "bion v16 r3 non-zero synapses or shards with zero neurons" );
        }
        if ( meta.total_neurons > 0u && meta.shard_count == 0u )
        {
            return make_status( Errc::Invalid, "bion v16 r3 non-zero neurons requires at least one sidecar shard" );
        }
        const uint64_t shard_cap =
            static_cast<uint64_t>( meta.shard_count ) * static_cast<uint64_t>( meta.max_neurons_per_shard );
        if ( meta.total_neurons > shard_cap )
        {
            return make_status( Errc::Invalid, "bion v16 r3 total_neurons exceeds shard capacity" );
        }
        if ( meta.bion_generation_id == 0uLL )
        {
            return make_status( Errc::Invalid, "bion v16 r3 bion_generation_id pin must be non-zero" );
        }
        if ( meta.flags_zero != 0u || meta.reserved_zero_u32 != 0u || meta.reserved_zero_u64 != 0uLL )
        {
            return make_status( Errc::Invalid, "bion v16 r3 reserved fields must be zero" );
        }
        return {};
    }

    Status extract_tier1_meta_v16_r3( const uint8_t* const file_bytes,
                                      const uint64_t actual_file_bytes,
                                      bool& out_present,
                                      Tier1SchemaMetaV16R3& out_meta ) noexcept
    {
        if ( file_bytes == nullptr || actual_file_bytes < kHeaderBytesV16 )
        {
            return make_status( Errc::Invalid, "bion v16 buffer too small for r3 meta extraction" );
        }
        HeaderV16 header {};
        std::memcpy( &header, file_bytes, sizeof( header ) );
        const Status hdr_st = validate_header_v16( header, actual_file_bytes );
        if ( !hdr_st.ok() )
        {
            return hdr_st;
        }
        const SectionEntry& state_sec = header.sections[kSecTier1AdexState];
        if ( !section_flags_valid_v16( kSecTier1AdexState, state_sec.flags ) )
        {
            return make_status( Errc::Invalid, "bion v16 tier1 state section has unknown or conflicting flags" );
        }
        if ( ( state_sec.flags & kSecFlagTier1CompactModular ) == 0u )
        {
            out_present = false;
            out_meta = Tier1SchemaMetaV16R3 {};
            return {};
        }
        if ( state_sec.length_bytes < kTier1MetaR3Bytes )
        {
            return make_status( Errc::Invalid, "bion v16 tier1 state section too short for r3 metadata" );
        }
        const uint64_t meta_off = state_sec.offset_bytes + ( state_sec.length_bytes - kTier1MetaR3Bytes );
        Tier1SchemaMetaV16R3 parsed {};
        deserialize_tier1_meta_r3_le( file_bytes + meta_off, parsed );
        const Status meta_st = validate_tier1_meta_r3( parsed );
        if ( !meta_st.ok() )
        {
            return meta_st;
        }
        if ( parsed.bion_generation_id != header.generation_id )
        {
            return make_status( Errc::Invalid, "bion v16 r3 bion_generation_id pin does not match header" );
        }
        out_present = true;
        out_meta = parsed;
        return {};
    }

    Status detect_tier1_schema_kind_v16( const uint8_t* const file_bytes,
                                         const uint64_t actual_file_bytes,
                                         Tier1SchemaKind& out_kind ) noexcept
    {
        const Status val_st = validate_file_v16( file_bytes, actual_file_bytes );
        if ( !val_st.ok() )
        {
            return val_st;
        }
        HeaderV16 header {};
        std::memcpy( &header, file_bytes, sizeof( header ) );
        const uint32_t flags = header.sections[kSecTier1AdexState].flags;
        if ( ( flags & kSecFlagTier1CompactModular ) != 0u )
        {
            out_kind = Tier1SchemaKind::V16R3;
            return {};
        }
        if ( ( flags & kSecFlagTier1SoaInt16R2 ) != 0u )
        {
            out_kind = Tier1SchemaKind::V16R2;
            return {};
        }
        out_kind = Tier1SchemaKind::V16R1;
        return {};
    }

    Status validate_schema_compatibility_v16( const HeaderV16& header, const uint64_t expected_schema_hash ) noexcept
    {
        if ( header.format_version != kFormatVersionV16 )
        {
            return make_status( Errc::Unsupported, "bion v16 format version mismatch" );
        }
        if ( header.struct_schema_hash != expected_schema_hash )
        {
            return make_status( Errc::Unsupported, "bion v16 struct_schema_hash mismatch" );
        }
        return {};
    }

    Status validate_schema_compatibility_v16( const uint8_t* const file_bytes,
                                              const uint64_t actual_file_bytes,
                                              const uint64_t expected_schema_hash ) noexcept
    {
        const Status file_st = validate_file_v16( file_bytes, actual_file_bytes );
        if ( !file_st.ok() )
        {
            return file_st;
        }
        HeaderV16 header{};
        std::memcpy( &header, file_bytes, sizeof( header ) );
        return validate_schema_compatibility_v16( header, expected_schema_hash );
    }

    Status extract_horizon_contract_v16( const uint8_t* const file_bytes,
                                         const uint64_t actual_file_bytes,
                                         bool& out_present,
                                         BionHorizonContract& out_contract ) noexcept
    {
        if ( file_bytes == nullptr || actual_file_bytes < kHeaderBytesV16 )
        {
            return make_status( Errc::Invalid, "bion v16 buffer too small for horizon extraction" );
        }
        HeaderV16 header{};
        std::memcpy( &header, file_bytes, sizeof( header ) );
        const Status hdr_st = validate_header_v16( header, actual_file_bytes );
        if ( !hdr_st.ok() )
        {
            return hdr_st;
        }

        const SectionEntry& slow_sec = header.sections[kSecV16SlowBioCurator];
        if ( ( slow_sec.flags & ~kSecFlagHasHorizonContract ) != 0u )
        {
            return make_status( Errc::Invalid, "bion v16 slow section has unknown flags" );
        }
        if ( ( slow_sec.flags & kSecFlagHasHorizonContract ) == 0u )
        {
            out_present = false;
            out_contract = BionHorizonContract{};
            return {};
        }
        if ( slow_sec.length_bytes < kHorizonContractBytes )
        {
            return make_status( Errc::Invalid, "bion v16 slow section shorter than horizon contract" );
        }
        const uint64_t tail_off = slow_sec.offset_bytes + ( slow_sec.length_bytes - kHorizonContractBytes );
        BionHorizonContract parsed{};
        deserialize_horizon_contract_le( file_bytes + tail_off, parsed );
        const Status vst = validate_horizon_contract( parsed );
        if ( !vst.ok() )
        {
            return vst;
        }
        out_present = true;
        out_contract = parsed;
        return {};
    }

    Status validate_file_any( const uint8_t* const file_bytes,
                              const uint64_t actual_file_bytes,
                              BionFormatTag& out_tag ) noexcept
    {
        if ( file_bytes == nullptr || actual_file_bytes < 12uLL )
        {
            return make_status( Errc::Invalid, "bion file buffer too small" );
        }
        if ( actual_file_bytes > kMaxBionFileBytes )
        {
            return make_status( Errc::Invalid, "bion file exceeds 64 MiB cap" );
        }
        const BionFormatTag tag = detect_bion_version( file_bytes, actual_file_bytes );
        switch ( tag )
        {
            case BionFormatTag::V15:
            {
                const Status st = validate_file_v15( file_bytes, actual_file_bytes );
                if ( st.ok() )
                {
                    out_tag = BionFormatTag::V15;
                }
                return st;
            }
            case BionFormatTag::V16:
            {
                const Status st = validate_file_v16( file_bytes, actual_file_bytes );
                if ( st.ok() )
                {
                    out_tag = BionFormatTag::V16;
                }
                return st;
            }
            default:
                return has_bionv_magic_prefix( file_bytes )
                           ? make_status( Errc::Unsupported, "unsupported bion format version" )
                           : make_status( Errc::Invalid, "unrecognized bion magic" );
        }
    }

    Status reject_v16_to_v15_downgrade( const uint8_t* const src, const uint64_t src_len ) noexcept
    {
        if ( detect_bion_version( src, src_len ) == BionFormatTag::V16 )
        {
            return make_status( Errc::Unsupported, "bion v16 cannot be downgraded to v15" );
        }
        return {};
    }

    Status migrate_v15_to_v16( const uint8_t* const src_v15,
                               const uint64_t src_len,
                               const Tier1SectionBlobs& tier1,
                               std::vector<uint8_t>& out_v16 ) noexcept
    {
        const Status down_st = reject_v16_to_v15_downgrade( src_v15, src_len );
        if ( !down_st.ok() )
        {
            return down_st;
        }
        const Status src_st = validate_file_v15( src_v15, src_len );
        if ( !src_st.ok() )
        {
            return src_st;
        }
        if ( !validate_tier1_blob_ptrs( tier1 ) )
        {
            return make_status( Errc::Invalid, "bion v16 migration tier1 payload pointer is null for non-zero length" );
        }

        HeaderV15 src_hdr{};
        std::memcpy( &src_hdr, src_v15, sizeof( src_hdr ) );

        const std::array<const uint8_t*, kSecCountV16> src_ptrs = { {
            src_v15 + src_hdr.sections[0].offset_bytes,
            src_v15 + src_hdr.sections[1].offset_bytes,
            src_v15 + src_hdr.sections[2].offset_bytes,
            src_v15 + src_hdr.sections[3].offset_bytes,
            src_v15 + src_hdr.sections[4].offset_bytes,
            tier1.csr_data,
            tier1.adex_data,
            tier1.shadow_data,
        } };
        const std::array<uint64_t, kSecCountV16> sec_lens = { {
            src_hdr.sections[0].length_bytes,
            src_hdr.sections[1].length_bytes,
            src_hdr.sections[2].length_bytes,
            src_hdr.sections[3].length_bytes,
            src_hdr.sections[4].length_bytes,
            tier1.csr_bytes,
            tier1.adex_bytes,
            tier1.shadow_bytes,
        } };

        HeaderV16 dst_hdr{};
        uint64_t cursor = 0uLL;
        const Status hdr_st = build_v16_migration_header( src_hdr, sec_lens, cursor, dst_hdr );
        if ( !hdr_st.ok() )
        {
            return hdr_st;
        }

        std::vector<uint8_t> staged;
        try
        {
            staged.assign( static_cast<size_t>( cursor ), 0u );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "bion v16 migration out of memory" );
        }

        for ( uint32_t i = 0u; i < kSecCountV16; ++i )
        {
            if ( sec_lens[i] > 0uLL )
            {
                std::copy_n( src_ptrs[i], static_cast<size_t>( sec_lens[i] ), staged.data() + dst_hdr.sections[i].offset_bytes );
            }
        }

        const Status fin_st = finalize_header_v16( dst_hdr, staged.data(), cursor );
        if ( !fin_st.ok() )
        {
            return fin_st;
        }
        std::memcpy( staged.data(), &dst_hdr, sizeof( dst_hdr ) );
        out_v16.swap( staged );
        return {};
    }

    Status extract_v16_tier0_as_v15( const uint8_t* const src_v16,
                                     const uint64_t src_len,
                                     std::vector<uint8_t>& out_v15,
                                     std::array<std::vector<uint8_t>, 3>& out_tier1_sections,
                                     std::array<uint32_t, 3>& out_tier1_flags ) noexcept
    {
        const Status val_st = validate_file_v16( src_v16, src_len );
        if ( !val_st.ok() )
        {
            return val_st;
        }

        HeaderV16 src_hdr {};
        std::memcpy( &src_hdr, src_v16, sizeof( src_hdr ) );

        HeaderV15 dst_hdr {};
        const Status hdr_st = build_v15_tier0_header( src_hdr, dst_hdr );
        if ( !hdr_st.ok() )
        {
            return hdr_st;
        }

        std::vector<uint8_t> staged_v15;
        const Status t0_st = stage_v15_tier0_sections( src_v16, src_hdr, dst_hdr, staged_v15 );
        if ( !t0_st.ok() )
        {
            return t0_st;
        }

        std::array<std::vector<uint8_t>, 3> staged_t1 {};
        std::array<uint32_t, 3> staged_flags {};
        const Status t1_st = stage_v16_tier1_sections( src_v16, src_hdr, staged_t1, staged_flags );
        if ( !t1_st.ok() )
        {
            return t1_st;
        }

        const Status fin_st = finalize_header_v15( dst_hdr, staged_v15.data(), dst_hdr.total_file_bytes );
        if ( !fin_st.ok() )
        {
            return fin_st;
        }
        std::memcpy( staged_v15.data(), &dst_hdr, sizeof( dst_hdr ) );
        const Status check_st = validate_file_v15( staged_v15.data(), staged_v15.size() );
        if ( !check_st.ok() )
        {
            return check_st;
        }

        out_v15.swap( staged_v15 );
        for ( uint32_t j = 0u; j < 3u; ++j )
        {
            out_tier1_sections[j].swap( staged_t1[j] );
        }
        out_tier1_flags = staged_flags;
        return {};
    }

    namespace
    {
        bool buffers_alias( const uint8_t* const src, const uint64_t src_len, const std::vector<uint8_t>& buf ) noexcept
        {
            if ( buf.capacity() == 0u || buf.data() == nullptr )
                return false;
            const auto out_begin = reinterpret_cast<std::uintptr_t>( buf.data() );
            const auto out_end = out_begin + buf.capacity();
            const auto src_begin = reinterpret_cast<std::uintptr_t>( src );
            const auto src_end = src_begin + static_cast<std::uintptr_t>( src_len );
            return ( src_begin < out_end && out_begin < src_end );
        }

        Status prepare_v16_rewrap_plan( const uint8_t* const src_v15,
                                        const uint64_t src_len,
                                        const Tier1SectionBlobs& tier1,
                                        const std::array<uint32_t, 3>& tier1_flags,
                                        HeaderV16& out_dst_hdr,
                                        std::array<const uint8_t*, kSecCountV16>& out_src_ptrs,
                                        uint64_t& out_total_bytes ) noexcept
        {
            const Status down_st = reject_v16_to_v15_downgrade( src_v15, src_len );
            if ( !down_st.ok() )
                return down_st;
            const Status src_st = validate_file_v15( src_v15, src_len );
            if ( !src_st.ok() )
                return src_st;
            if ( !validate_tier1_blob_ptrs( tier1 ) )
                return make_status( Errc::Invalid, "bion v16 rewrap tier1 payload pointer is null for non-zero length" );

            HeaderV15 src_hdr {};
            std::memcpy( &src_hdr, src_v15, sizeof( src_hdr ) );
            out_src_ptrs = { {
                src_v15 + src_hdr.sections[0].offset_bytes,
                src_v15 + src_hdr.sections[1].offset_bytes,
                src_v15 + src_hdr.sections[2].offset_bytes,
                src_v15 + src_hdr.sections[3].offset_bytes,
                src_v15 + src_hdr.sections[4].offset_bytes,
                tier1.csr_data,
                tier1.adex_data,
                tier1.shadow_data,
            } };
            const std::array<uint64_t, kSecCountV16> sec_lens = { {
                src_hdr.sections[0].length_bytes,
                src_hdr.sections[1].length_bytes,
                src_hdr.sections[2].length_bytes,
                src_hdr.sections[3].length_bytes,
                src_hdr.sections[4].length_bytes,
                tier1.csr_bytes,
                tier1.adex_bytes,
                tier1.shadow_bytes,
            } };
            const Status hdr_st = build_v16_migration_header( src_hdr, sec_lens, out_total_bytes, out_dst_hdr );
            if ( !hdr_st.ok() )
                return hdr_st;
            for ( uint32_t j = 0u; j < 3u; ++j )
                out_dst_hdr.sections[kSecTier1CsrTopology + j].flags = tier1_flags[j];
            return {};
        }

        Status populate_and_validate_v16( HeaderV16& dst_hdr,
                                          const std::array<const uint8_t*, kSecCountV16>& src_ptrs,
                                          const uint64_t total_bytes,
                                          std::vector<uint8_t>& buf ) noexcept
        {
            std::fill( buf.begin(), buf.end(), uint8_t { 0u } );
            for ( uint32_t i = 0u; i < kSecCountV16; ++i )
            {
                const uint64_t len = dst_hdr.sections[i].length_bytes;
                if ( len > 0uLL )
                {
                    std::copy_n( src_ptrs[i], static_cast<size_t>( len ), buf.data() + dst_hdr.sections[i].offset_bytes );
                }
            }
            const Status fin_st = finalize_header_v16( dst_hdr, buf.data(), total_bytes );
            if ( !fin_st.ok() )
                return fin_st;
            std::memcpy( buf.data(), &dst_hdr, sizeof( dst_hdr ) );
            return validate_file_v16( buf.data(), buf.size() );
        }
    }  // namespace

    Status rewrap_v15_to_v16_preserving_flags( const uint8_t* const src_v15,
                                               const uint64_t src_len,
                                               const Tier1SectionBlobs& tier1,
                                               const std::array<uint32_t, 3>& tier1_flags,
                                               std::vector<uint8_t>& out_v16 ) noexcept
    {
        HeaderV16 dst_hdr {};
        std::array<const uint8_t*, kSecCountV16> src_ptrs {};
        uint64_t total_bytes = 0uLL;
        const Status prep_st = prepare_v16_rewrap_plan( src_v15, src_len, tier1, tier1_flags, dst_hdr, src_ptrs, total_bytes );
        if ( !prep_st.ok() )
            return prep_st;
        if ( buffers_alias( src_v15, src_len, out_v16 ) )
            return make_status( Errc::Invalid, "bion v16 rewrap: aliased input and output buffers" );

        std::vector<uint8_t> staged;
        try
        {
            staged.resize( static_cast<size_t>( total_bytes ) );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "bion v16 rewrap out of memory" );
        }
        const Status val_st = populate_and_validate_v16( dst_hdr, src_ptrs, total_bytes, staged );
        if ( !val_st.ok() )
            return val_st;
        out_v16.swap( staged );
        return {};
    }

    Status rewrap_v15_to_v16_preserving_flags_noalloc( const uint8_t* const src_v15,
                                                       const uint64_t src_len,
                                                       const Tier1SectionBlobs& tier1,
                                                       const std::array<uint32_t, 3>& tier1_flags,
                                                       std::vector<uint8_t>& scratch_v16,
                                                       std::vector<uint8_t>& out_v16 ) noexcept
    {
        if ( &scratch_v16 == &out_v16 )
            return make_status( Errc::Invalid, "bion v16 rewrap: scratch and output buffers must be distinct" );
        HeaderV16 dst_hdr {};
        std::array<const uint8_t*, kSecCountV16> src_ptrs {};
        uint64_t total_bytes = 0uLL;
        const Status prep_st = prepare_v16_rewrap_plan( src_v15, src_len, tier1, tier1_flags, dst_hdr, src_ptrs, total_bytes );
        if ( !prep_st.ok() )
            return prep_st;
        if ( buffers_alias( src_v15, src_len, out_v16 ) || buffers_alias( src_v15, src_len, scratch_v16 ) )
            return make_status( Errc::Invalid, "bion v16 rewrap: aliased input and output buffers" );
        if ( scratch_v16.capacity() < static_cast<size_t>( total_bytes ) )
            return make_status( Errc::NoMemory, "bion v16 rewrap: pre-allocated scratch capacity insufficient" );

        scratch_v16.resize( static_cast<size_t>( total_bytes ) );
        const Status val_st = populate_and_validate_v16( dst_hdr, src_ptrs, total_bytes, scratch_v16 );
        if ( !val_st.ok() )
            return val_st;
        out_v16.swap( scratch_v16 );
        return {};
    }
}  // namespace bion
