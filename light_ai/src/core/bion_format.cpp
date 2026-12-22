// SPDX-License-Identifier: MIT
// src/core/bion_format.cpp
// Non-cyclic CRC32C calculation and strict structural validation for .bion v15 snapshots.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "core/bion_format.hpp"
#include "core/bion_format_v16.hpp"
#include "core/bit_cast.hpp"
#include "core/crc32c.hpp"

namespace
{
    void write_u32_le( uint8_t* const dst, const uint32_t value ) noexcept
    {
        dst[0] = static_cast<uint8_t>( value & 0xFFu );
        dst[1] = static_cast<uint8_t>( ( value >> 8u ) & 0xFFu );
        dst[2] = static_cast<uint8_t>( ( value >> 16u ) & 0xFFu );
        dst[3] = static_cast<uint8_t>( ( value >> 24u ) & 0xFFu );
    }

    void write_u64_le( uint8_t* const dst, const uint64_t value ) noexcept
    {
        for ( size_t i = 0u; i < 8u; ++i )
        {
            dst[i] = static_cast<uint8_t>( ( value >> ( i * 8u ) ) & 0xFFuLL );
        }
    }

    uint32_t read_u32_le( const uint8_t* const src ) noexcept
    {
        return static_cast<uint32_t>( src[0] ) | ( static_cast<uint32_t>( src[1] ) << 8u ) |
               ( static_cast<uint32_t>( src[2] ) << 16u ) | ( static_cast<uint32_t>( src[3] ) << 24u );
    }

    uint64_t read_u64_le( const uint8_t* const src ) noexcept
    {
        uint64_t out = 0uLL;
        for ( size_t i = 0u; i < 8u; ++i )
        {
            out |= static_cast<uint64_t>( src[i] ) << ( i * 8u );
        }
        return out;
    }

    bool is_zero_range( const uint8_t* const buf, const uint64_t begin, const uint64_t end ) noexcept
    {
        return std::all_of( buf + begin, buf + end, []( const uint8_t byte ) noexcept { return byte == 0u; } );
    }

    bool section_flags_valid_v15( const uint32_t section_id, const uint32_t flags ) noexcept
    {
        const uint32_t allowed = ( section_id == bion::kSecSlowBioCurator ) ? bion::kSecFlagHasHorizonContract : 0u;
        return ( flags & ~allowed ) == 0u;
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
            if ( sec.reserved != 0u )
            {
                return make_status( Errc::Invalid, "bion v15 section reserved field must be zero" );
            }
            if ( !section_flags_valid_v15( i, sec.flags ) )
            {
                return make_status( Errc::Invalid, "bion v15 section has unknown flags" );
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
        if ( std::memcmp( header.magic, bion::kMagicV16.data(), bion::kMagicV16.size() ) == 0 &&
             header.format_version == bion::kFormatVersionV16 )
        {
            return make_status( Errc::Unsupported, "bion v16 cannot be downgraded to v15" );
        }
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
        if ( actual_file_bytes > bion::kMaxBionFileBytes || header.total_file_bytes != actual_file_bytes ||
             actual_file_bytes < bion::kHeaderBytes || ( actual_file_bytes % bion::kSectionAlignBytes ) != 0u )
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
        if ( actual_file_bytes > kMaxBionFileBytes )
        {
            return make_status( Errc::Invalid, "bion v15 file exceeds 64 MiB cap" );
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

        bool has_horizon = false;
        BionHorizonContract horizon{};
        const Status hst = extract_horizon_contract_v15( file_bytes, actual_file_bytes, has_horizon, horizon );
        if ( !hst.ok() )
        {
            return hst;
        }
        return {};
    }

    void serialize_horizon_contract_le( const BionHorizonContract& contract, uint8_t* const dst ) noexcept
    {
        if ( dst == nullptr )
        {
            return;
        }
        const uint64_t dt_bits = core::bit_cast<uint64_t>( contract.dt_sec );
        const uint64_t drift_bits = core::bit_cast<uint64_t>( contract.max_ion_drift_certified );
        write_u64_le( dst + 0u, contract.certified_step_start );
        write_u64_le( dst + 8u, contract.valid_horizon_steps );
        write_u64_le( dst + 16u, contract.current_step_idx );
        write_u64_le( dst + 24u, dt_bits );
        write_u64_le( dst + 32u, drift_bits );
        write_u32_le( dst + 40u, contract.snapshot_reason );
        write_u32_le( dst + 44u, contract.backend_pair_mask );
        write_u64_le( dst + 48u, contract.reserved_zero );
    }

    void deserialize_horizon_contract_le( const uint8_t* const src, BionHorizonContract& out_contract ) noexcept
    {
        out_contract = BionHorizonContract{};
        if ( src == nullptr )
        {
            return;
        }
        out_contract.certified_step_start = read_u64_le( src + 0u );
        out_contract.valid_horizon_steps = read_u64_le( src + 8u );
        out_contract.current_step_idx = read_u64_le( src + 16u );
        const uint64_t dt_bits = read_u64_le( src + 24u );
        const uint64_t drift_bits = read_u64_le( src + 32u );
        out_contract.dt_sec = core::bit_cast<double>( dt_bits );
        out_contract.max_ion_drift_certified = core::bit_cast<double>( drift_bits );
        out_contract.snapshot_reason = read_u32_le( src + 40u );
        out_contract.backend_pair_mask = read_u32_le( src + 44u );
        out_contract.reserved_zero = read_u64_le( src + 48u );
    }

    Status validate_horizon_contract( const BionHorizonContract& contract ) noexcept
    {
        if ( contract.valid_horizon_steps == 0uLL )
        {
            return make_status( Errc::Invalid, "bion horizon valid_horizon_steps must be > 0" );
        }
        if ( contract.certified_step_start > ( std::numeric_limits<uint64_t>::max() - contract.valid_horizon_steps ) )
        {
            return make_status( Errc::Invalid, "bion horizon certified_step_start + valid_horizon_steps overflow" );
        }
        if ( contract.current_step_idx < contract.certified_step_start )
        {
            return make_status( Errc::Invalid, "bion horizon current_step_idx precedes certified_step_start" );
        }
        if ( !std::isfinite( contract.dt_sec ) || contract.dt_sec <= 0.0 )
        {
            return make_status( Errc::Invalid, "bion horizon dt_sec must be finite and > 0" );
        }
        if ( !std::isfinite( contract.max_ion_drift_certified ) || contract.max_ion_drift_certified <= 0.0 ||
             contract.max_ion_drift_certified > kMaxCertifiedIonDrift )
        {
            return make_status( Errc::Invalid, "bion horizon max_ion_drift_certified out of (0, 1e-9]" );
        }
        if ( contract.snapshot_reason > kSnapshotReasonMax )
        {
            return make_status( Errc::Invalid, "bion horizon snapshot_reason out of range" );
        }
        if ( contract.backend_pair_mask == 0u || ( contract.backend_pair_mask & ~kValidBackendPairMask ) != 0u )
        {
            return make_status( Errc::Invalid, "bion horizon backend_pair_mask invalid" );
        }
        if ( contract.reserved_zero != 0uLL )
        {
            return make_status( Errc::Invalid, "bion horizon reserved_zero must be 0" );
        }
        return {};
    }

    bool horizon_contract_within_bounds( const BionHorizonContract& contract ) noexcept
    {
        if ( !validate_horizon_contract( contract ).ok() )
        {
            return false;
        }
        return ( contract.current_step_idx - contract.certified_step_start ) <= contract.valid_horizon_steps;
    }

    Status extract_horizon_contract_v15( const uint8_t* const file_bytes,
                                         const uint64_t actual_file_bytes,
                                         bool& out_present,
                                         BionHorizonContract& out_contract ) noexcept
    {
        out_present = false;
        out_contract = BionHorizonContract{};
        if ( file_bytes == nullptr || actual_file_bytes < kHeaderBytes )
        {
            return make_status( Errc::Invalid, "bion horizon buffer too small" );
        }
        HeaderV15 hdr{};
        std::memcpy( &hdr, file_bytes, sizeof( hdr ) );
        const SectionEntry& slow = hdr.sections[kSecSlowBioCurator];
        if ( ( slow.flags & ~kSecFlagHasHorizonContract ) != 0u )
        {
            return make_status( Errc::Invalid, "bion slow section has unknown flags" );
        }
        if ( ( slow.flags & kSecFlagHasHorizonContract ) == 0u )
        {
            return {};
        }
        if ( slow.length_bytes < kHorizonContractBytes || slow.offset_bytes > actual_file_bytes ||
             slow.length_bytes > ( actual_file_bytes - slow.offset_bytes ) )
        {
            return make_status( Errc::Invalid, "bion horizon payload truncated or out of bounds" );
        }
        const uint64_t tail_off = slow.offset_bytes + ( slow.length_bytes - kHorizonContractBytes );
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
