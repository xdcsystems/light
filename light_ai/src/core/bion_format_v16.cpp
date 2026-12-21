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
        const uint32_t allowed = ( section_id == bion::kSecV16SlowBioCurator ) ? bion::kSecFlagHasHorizonContract : 0u;
        return ( flags & ~allowed ) == 0u;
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
        return extract_horizon_contract_v16( file_bytes, actual_file_bytes, has_horizon, horizon );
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
}  // namespace bion
