// SPDX-License-Identifier: MIT
// src/core/bion_format.cpp
// Non-cyclic CRC32C calculation and strict structural validation for .bion v15 snapshots.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "core/bion_format.hpp"
#include "core/crc32c.hpp"

namespace
{
    bool is_zero_range( const uint8_t* const buf, const uint64_t begin, const uint64_t end ) noexcept
    {
        return std::all_of( buf + begin, buf + end, []( const uint8_t byte ) noexcept { return byte == 0u; } );
    }

    Status validate_section_table( const bion::HeaderV15& header, const uint64_t total_file_bytes ) noexcept
    {
        uint64_t min_offset = bion::kHeaderBytes;
        for ( uint32_t i = 0u; i < bion::kSecCount; ++i )
        {
            const bion::SectionEntry& sec = header.sections[i];
            if ( sec.section_id != i )
            {
                return make_status( Errc::Invalid, "bion v15 section_id mismatch" );
            }
            if ( ( sec.offset_bytes % bion::kSectionAlignBytes ) != 0u )
            {
                return make_status( Errc::Invalid, "bion v15 section offset not 64-byte aligned" );
            }
            if ( sec.offset_bytes < min_offset || sec.offset_bytes > total_file_bytes )
            {
                return make_status( Errc::Invalid, "bion v15 section offset out of order or out of bounds" );
            }
            if ( sec.length_bytes > ( total_file_bytes - sec.offset_bytes ) )
            {
                return make_status( Errc::Invalid, "bion v15 section length exceeds file size" );
            }
            const uint64_t raw_end = sec.offset_bytes + sec.length_bytes;
            const uint64_t padded_end = bion::align_up_64( raw_end );
            if ( padded_end < raw_end || padded_end > total_file_bytes )
            {
                return make_status( Errc::Invalid, "bion v15 section padded end exceeds file size" );
            }
            min_offset = padded_end;
        }
        return {};
    }

    Status validate_header_metadata( const bion::HeaderV15& header, const uint64_t actual_file_bytes ) noexcept
    {
        if ( std::memcmp( header.magic, bion::kMagic.data(), bion::kMagic.size() ) != 0 )
        {
            return make_status( Errc::Invalid, "bion v15 magic mismatch" );
        }
        if ( header.format_version != bion::kFormatVersion )
        {
            return make_status( Errc::Unsupported, "bion format version mismatch" );
        }
        if ( header.endian_marker != bion::kEndianMarker )
        {
            return make_status( Errc::Unsupported, "bion v15 endian marker mismatch" );
        }
        if ( header.header_bytes != bion::kHeaderBytes )
        {
            return make_status( Errc::Invalid, "bion v15 header_bytes must be 256" );
        }
        if ( header.total_file_bytes != actual_file_bytes || actual_file_bytes < bion::kHeaderBytes ||
             ( actual_file_bytes % bion::kSectionAlignBytes ) != 0u )
        {
            return make_status( Errc::Invalid, "bion v15 total_file_bytes invalid or unaligned" );
        }
        if ( header.active_neurons == 0u || header.active_neurons > bion::kMaxNeuronsPool ||
             header.active_compartments > bion::kMaxCompsPool || header.active_synapses > bion::kMaxSynapsesPool )
        {
            return make_status( Errc::Invalid, "bion v15 active topology counts out of pool bounds" );
        }
        for ( const double v : header.m_total_ref_mol )
        {
            if ( !std::isfinite( v ) || v < 0.0 )
            {
                return make_status( Errc::Invalid, "bion v15 m_total_ref_mol must be finite and non-negative" );
            }
        }
        return {};
    }
}  // namespace

namespace bion
{
    uint64_t align_up_64( const uint64_t value ) noexcept
    {
        constexpr uint64_t mask = static_cast<uint64_t>( kSectionAlignBytes ) - 1u;
        if ( value > ( std::numeric_limits<uint64_t>::max() - mask ) )
        {
            return 0u;
        }
        return ( value + mask ) & ~mask;
    }

    uint32_t compute_header_crc32c( const HeaderV15& header ) noexcept
    {
        return core::crc32c( &header, offsetof( HeaderV15, header_crc32c ) );
    }

    uint32_t compute_section_crc32c( const uint8_t* const payload, const uint64_t length_bytes ) noexcept
    {
        return core::crc32c( payload, static_cast<size_t>( length_bytes ) );
    }

    uint32_t compute_total_file_crc32c( const uint8_t* const file_bytes, const uint64_t total_file_bytes ) noexcept
    {
        if ( file_bytes == nullptr || total_file_bytes <= kHeaderBytes )
        {
            return 0u;
        }
        return core::crc32c( file_bytes + kHeaderBytes, static_cast<size_t>( total_file_bytes - kHeaderBytes ) );
    }

    Status finalize_header_v15( HeaderV15& header, const uint8_t* const file_bytes, const uint64_t total_file_bytes ) noexcept
    {
        if ( file_bytes == nullptr )
        {
            return make_status( Errc::Invalid, "bion v15 null file buffer" );
        }

        const Status meta = validate_header_metadata( header, total_file_bytes );
        if ( !meta.ok() )
        {
            return meta;
        }

        const Status table = validate_section_table( header, total_file_bytes );
        if ( !table.ok() )
        {
            return table;
        }

        // Deterministic non-cyclic CRC32C order (Master Plan v3.0 s2.2):
        // 1) section_crc32c[0..4] over unpadded payloads, 2) header_crc32c over [0, 248), 3) total_file_crc32c over [256, EOF).
        for ( SectionEntry& sec : header.sections )
        {
            sec.section_crc32c = compute_section_crc32c( file_bytes + sec.offset_bytes, sec.length_bytes );
        }
        header.header_crc32c = compute_header_crc32c( header );
        header.total_file_crc32c = compute_total_file_crc32c( file_bytes, total_file_bytes );
        return {};
    }

    Status validate_header_v15( const HeaderV15& header, const uint64_t actual_file_bytes ) noexcept
    {
        const Status meta = validate_header_metadata( header, actual_file_bytes );
        if ( !meta.ok() )
        {
            return meta;
        }
        const Status table = validate_section_table( header, actual_file_bytes );
        if ( !table.ok() )
        {
            return table;
        }
        if ( compute_header_crc32c( header ) != header.header_crc32c )
        {
            return make_status( Errc::Invalid, "bion v15 header_crc32c mismatch" );
        }
        return {};
    }

    Status validate_file_v15( const uint8_t* const file_bytes, const uint64_t actual_file_bytes ) noexcept
    {
        if ( file_bytes == nullptr || actual_file_bytes < kHeaderBytes )
        {
            return make_status( Errc::Invalid, "bion v15 buffer too small" );
        }

        HeaderV15 header{};
        std::memcpy( &header, file_bytes, sizeof( header ) );

        const Status hdr_status = validate_header_v15( header, actual_file_bytes );
        if ( !hdr_status.ok() )
        {
            return hdr_status;
        }

        if ( compute_total_file_crc32c( file_bytes, actual_file_bytes ) != header.total_file_crc32c )
        {
            return make_status( Errc::Invalid, "bion v15 total_file_crc32c mismatch" );
        }

        uint64_t cursor = kHeaderBytes;
        for ( const SectionEntry& sec : header.sections )
        {
            if ( !is_zero_range( file_bytes, cursor, sec.offset_bytes ) )
            {
                return make_status( Errc::Invalid, "bion v15 non-zero inter-section padding" );
            }
            const uint32_t actual_crc = compute_section_crc32c( file_bytes + sec.offset_bytes, sec.length_bytes );
            if ( actual_crc != sec.section_crc32c )
            {
                return make_status( Errc::Invalid, "bion v15 section_crc32c mismatch" );
            }
            const uint64_t raw_end = sec.offset_bytes + sec.length_bytes;
            const uint64_t padded_end = align_up_64( raw_end );
            if ( !is_zero_range( file_bytes, raw_end, padded_end ) )
            {
                return make_status( Errc::Invalid, "bion v15 non-zero section tail padding" );
            }
            cursor = padded_end;
        }

        if ( !is_zero_range( file_bytes, cursor, actual_file_bytes ) )
        {
            return make_status( Errc::Invalid, "bion v15 non-zero trailing padding" );
        }
        return {};
    }

    Status validate_schema_compatibility( const HeaderV15& header, const uint64_t expected_schema_hash ) noexcept
    {
        if ( header.format_version != kFormatVersion )
        {
            return make_status( Errc::Unsupported, "bion format version incompatible" );
        }
        if ( header.struct_schema_hash != expected_schema_hash )
        {
            return make_status( Errc::Unsupported, "bion v15 struct_schema_hash mismatch" );
        }
        return {};
    }
}  // namespace bion
