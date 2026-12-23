// SPDX-License-Identifier: MIT
// src/core/bion_sidecar.cpp
// Pure C++17 LE binary codec, CRC32C + bion_generation_id pin validation, and 4.58 MiB ping-pong staging buffer.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <new>
#include <utility>
#include <vector>

#include "core/bion_sidecar.hpp"
#include "core/crc32c.hpp"

namespace
{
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

    void encode_shard_entry_le( const bion::SidecarShardEntry& e, uint8_t* const dst ) noexcept
    {
        write_le32( dst + 0, e.shard_id );
        write_le16( dst + 4, e.area_id );
        write_le16( dst + 6, e.neuron_count );
        write_le32( dst + 8, e.byte_length );
        write_le32( dst + 12, e.payload_crc32c );
        write_le64( dst + 16, e.shard_generation_id );
    }

    void decode_shard_entry_le( const uint8_t* const src, bion::SidecarShardEntry& out ) noexcept
    {
        out.shard_id = read_le32( src + 0 );
        out.area_id = read_le16( src + 4 );
        out.neuron_count = read_le16( src + 6 );
        out.byte_length = read_le32( src + 8 );
        out.payload_crc32c = read_le32( src + 12 );
        out.shard_generation_id = read_le64( src + 16 );
    }

    void encode_manifest_header_le( const bion::SidecarManifestHeader& h, uint8_t* const dst ) noexcept
    {
        std::copy_n( h.magic, bion::kSidecarManifestMagic.size(), dst );
        write_le32( dst + 8, h.manifest_version );
        write_le32( dst + 12, h.shard_count );
        write_le64( dst + 16, h.bion_generation_id );
        write_le64( dst + 24, h.struct_schema_hash );
        write_le32( dst + 32, h.total_neurons );
        write_le32( dst + 36, h.max_neurons_per_shard );
        write_le32( dst + 40, h.entries_crc32c );
        write_le32( dst + 44, h.manifest_crc32c );
    }

    void decode_manifest_header_le( const uint8_t* const src, bion::SidecarManifestHeader& out ) noexcept
    {
        std::copy_n( src, bion::kSidecarManifestMagic.size(), out.magic );
        out.manifest_version = read_le32( src + 8 );
        out.shard_count = read_le32( src + 12 );
        out.bion_generation_id = read_le64( src + 16 );
        out.struct_schema_hash = read_le64( src + 24 );
        out.total_neurons = read_le32( src + 32 );
        out.max_neurons_per_shard = read_le32( src + 36 );
        out.entries_crc32c = read_le32( src + 40 );
        out.manifest_crc32c = read_le32( src + 44 );
    }

    uint32_t compute_manifest_crc32c_from_wire( const uint8_t* const buf, const size_t total_len ) noexcept
    {
        // Non-cyclic CRC32C over header prefix [0, 44) chained with entries [48, total_len).
        const uint32_t head_crc = core::crc32c( buf, 44u );
        if ( total_len <= bion::kSidecarManifestHeaderBytes )
        {
            return head_crc;
        }
        return core::crc32c_update( head_crc,
                                    buf + bion::kSidecarManifestHeaderBytes,
                                    total_len - bion::kSidecarManifestHeaderBytes );
    }
}  // namespace

namespace bion
{
    Status SidecarPingPongBuffer::init( const uint32_t half_capacity_bytes ) noexcept
    {
        if ( half_capacity_bytes == 0u || half_capacity_bytes > kSidecarPingPongHalfBytes )
        {
            return make_status( Errc::Invalid, "sidecar ping-pong half capacity out of bounds" );
        }
        std::array<std::vector<uint8_t>, 2> staged;
        try
        {
            staged[0].assign( half_capacity_bytes, uint8_t { 0u } );
            staged[1].assign( half_capacity_bytes, uint8_t { 0u } );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "sidecar ping-pong allocation failed" );
        }
        halves_[0].swap( staged[0] );
        halves_[1].swap( staged[1] );
        used_bytes_ = { { 0u, 0u } };
        half_capacity_ = half_capacity_bytes;
        active_index_ = 0u;
        initialized_ = true;
        return {};
    }

    void SidecarPingPongBuffer::reset() noexcept
    {
        used_bytes_ = { { 0u, 0u } };
        active_index_ = 0u;
    }

    Status SidecarPingPongBuffer::stage_dirty_payload( const uint8_t* const data,
                                                       const uint32_t len,
                                                       uint32_t& out_slot_index ) noexcept
    {
        if ( !initialized_ )
        {
            return make_status( Errc::Invalid, "sidecar ping-pong buffer not initialized" );
        }
        if ( ( len > 0u && data == nullptr ) || len > half_capacity_ )
        {
            return make_status( Errc::Invalid, "sidecar ping-pong payload invalid or exceeds half capacity" );
        }
        const uint32_t staging_idx = active_index_ ^ 1u;
        if ( len > 0u )
        {
            std::copy_n( data, len, halves_[staging_idx].data() );
        }
        used_bytes_[staging_idx] = len;
        out_slot_index = staging_idx;
        return {};
    }

    void SidecarPingPongBuffer::flip_active() noexcept
    {
        if ( initialized_ )
        {
            active_index_ ^= 1u;
        }
    }

    const uint8_t* SidecarPingPongBuffer::active_data() const noexcept
    {
        return initialized_ ? halves_[active_index_].data() : nullptr;
    }

    uint32_t SidecarPingPongBuffer::active_size() const noexcept
    {
        return initialized_ ? used_bytes_[active_index_] : 0u;
    }

    const uint8_t* SidecarPingPongBuffer::staging_data() const noexcept
    {
        return initialized_ ? halves_[active_index_ ^ 1u].data() : nullptr;
    }

    uint32_t SidecarPingPongBuffer::staging_size() const noexcept
    {
        return initialized_ ? used_bytes_[active_index_ ^ 1u] : 0u;
    }

    Status validate_sidecar_shard_entry( const SidecarShardEntry& entry,
                                         const uint64_t manifest_generation_id,
                                         const uint32_t max_neurons_per_shard ) noexcept
    {
        if ( entry.shard_id >= kSidecarMaxShards )
        {
            return make_status( Errc::Invalid, "sidecar shard_id exceeds 510-shard cap" );
        }
        if ( entry.area_id >= kSidecarMaxColumns )
        {
            return make_status( Errc::Invalid, "sidecar area_id exceeds 16-column cap" );
        }
        if ( entry.neuron_count == 0u || entry.neuron_count > max_neurons_per_shard ||
             entry.neuron_count > kSidecarMaxNeuronsPerShard )
        {
            return make_status( Errc::Invalid, "sidecar shard neuron_count invalid or exceeds 600N cap" );
        }
        if ( entry.byte_length == 0u || entry.byte_length > kSidecarMaxShardPayloadBytes )
        {
            return make_status( Errc::Invalid, "sidecar shard byte_length invalid or exceeds ping-pong half" );
        }
        if ( entry.shard_generation_id == 0uLL || entry.shard_generation_id > manifest_generation_id )
        {
            return make_status( Errc::Invalid, "sidecar shard_generation_id out of bounds" );
        }
        return {};
    }

    Status validate_sidecar_manifest( const SidecarManifest& manifest ) noexcept
    {
        const SidecarManifestHeader& h = manifest.header;
        if ( std::memcmp( h.magic, kSidecarManifestMagic.data(), kSidecarManifestMagic.size() ) != 0 )
        {
            return make_status( Errc::Invalid, "sidecar manifest magic mismatch" );
        }
        if ( h.manifest_version != kSidecarManifestVersion )
        {
            return make_status( Errc::Unsupported, "sidecar manifest version unsupported" );
        }
        if ( h.shard_count > kSidecarMaxShards || h.shard_count != manifest.entries.size() )
        {
            return make_status( Errc::Invalid, "sidecar manifest shard_count mismatch or exceeds 510" );
        }
        if ( h.bion_generation_id == 0uLL )
        {
            return make_status( Errc::Invalid, "sidecar manifest bion_generation_id must be non-zero" );
        }
        if ( h.max_neurons_per_shard == 0u || h.max_neurons_per_shard > kSidecarMaxNeuronsPerShard )
        {
            return make_status( Errc::Invalid, "sidecar manifest max_neurons_per_shard exceeds 600N" );
        }
        if ( h.total_neurons > kSidecarMaxTotalNeurons )
        {
            return make_status( Errc::Invalid, "sidecar manifest total_neurons exceeds 300K" );
        }
        uint64_t sum_neurons = 0uLL;
        for ( uint32_t i = 0u; i < h.shard_count; ++i )
        {
            const SidecarShardEntry& e = manifest.entries[i];
            if ( e.shard_id != i )
            {
                return make_status( Errc::Invalid, "sidecar manifest shard_id must be dense and ordered" );
            }
            const Status est = validate_sidecar_shard_entry( e, h.bion_generation_id, h.max_neurons_per_shard );
            if ( !est.ok() )
            {
                return est;
            }
            sum_neurons += e.neuron_count;
        }
        if ( sum_neurons != h.total_neurons )
        {
            return make_status( Errc::Invalid, "sidecar manifest total_neurons sum mismatch" );
        }
        return {};
    }

    Status serialize_sidecar_manifest_into( const SidecarManifest& manifest,
                                            uint8_t* const out_buf,
                                            const size_t out_cap,
                                            size_t& out_size,
                                            uint32_t& out_manifest_crc32c ) noexcept
    {
        if ( out_buf == nullptr )
        {
            return make_status( Errc::Invalid, "sidecar manifest output buffer is null" );
        }
        const Status vst = validate_sidecar_manifest( manifest );
        if ( !vst.ok() )
        {
            return vst;
        }
        const size_t total_len =
            kSidecarManifestHeaderBytes + ( manifest.entries.size() * kSidecarShardEntryBytes );
        if ( total_len > out_cap )
        {
            return make_status( Errc::Invalid, "sidecar manifest output buffer too small" );
        }
        for ( size_t i = 0u; i < manifest.entries.size(); ++i )
        {
            const size_t off = kSidecarManifestHeaderBytes + ( i * kSidecarShardEntryBytes );
            encode_shard_entry_le( manifest.entries[i], out_buf + off );
        }
        SidecarManifestHeader hdr = manifest.header;
        const size_t entries_bytes = manifest.entries.size() * kSidecarShardEntryBytes;
        hdr.entries_crc32c =
            ( entries_bytes > 0u ) ? core::crc32c( out_buf + kSidecarManifestHeaderBytes, entries_bytes ) : 0u;
        hdr.manifest_crc32c = 0u;
        encode_manifest_header_le( hdr, out_buf );
        hdr.manifest_crc32c = compute_manifest_crc32c_from_wire( out_buf, total_len );
        write_le32( out_buf + 44, hdr.manifest_crc32c );

        out_size = total_len;
        out_manifest_crc32c = hdr.manifest_crc32c;
        return {};
    }

    Status serialize_sidecar_manifest( const SidecarManifest& manifest,
                                       std::vector<uint8_t>& out_bytes,
                                       uint32_t& out_manifest_crc32c ) noexcept
    {
        if ( manifest.entries.size() > kSidecarMaxShards ||
             manifest.header.shard_count != manifest.entries.size() )
        {
            return validate_sidecar_manifest( manifest );
        }
        const size_t total_len =
            kSidecarManifestHeaderBytes + ( manifest.entries.size() * kSidecarShardEntryBytes );
        std::vector<uint8_t> staged;
        try
        {
            staged.resize( total_len );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "sidecar manifest serialization out of memory" );
        }
        size_t written = 0u;
        uint32_t manifest_crc = 0u;
        const Status st = serialize_sidecar_manifest_into(
            manifest, staged.data(), staged.size(), written, manifest_crc );
        if ( !st.ok() )
        {
            return st;
        }
        staged.resize( written );
        out_bytes.swap( staged );
        out_manifest_crc32c = manifest_crc;
        return {};
    }

    Status deserialize_sidecar_manifest( const uint8_t* const bytes,
                                         const uint64_t byte_len,
                                         SidecarManifest& out_manifest ) noexcept
    {
        if ( bytes == nullptr || byte_len < kSidecarManifestHeaderBytes || byte_len > kSidecarMaxManifestBytes )
        {
            return make_status( Errc::Invalid, "sidecar manifest buffer length invalid" );
        }
        SidecarManifestHeader hdr {};
        decode_manifest_header_le( bytes, hdr );
        if ( std::memcmp( hdr.magic, kSidecarManifestMagic.data(), kSidecarManifestMagic.size() ) != 0 )
        {
            return make_status( Errc::Invalid, "sidecar manifest magic mismatch" );
        }
        if ( hdr.manifest_version != kSidecarManifestVersion )
        {
            return make_status( Errc::Unsupported, "sidecar manifest version unsupported" );
        }
        if ( hdr.shard_count > kSidecarMaxShards )
        {
            return make_status( Errc::Invalid, "sidecar manifest shard_count exceeds 510" );
        }
        const uint64_t expected_len =
            static_cast<uint64_t>( kSidecarManifestHeaderBytes ) +
            ( static_cast<uint64_t>( hdr.shard_count ) * kSidecarShardEntryBytes );
        if ( byte_len != expected_len )
        {
            return make_status( Errc::Invalid, "sidecar manifest byte_len mismatch" );
        }
        const uint32_t expected_entries_crc =
            ( hdr.shard_count > 0u )
                ? core::crc32c( bytes + kSidecarManifestHeaderBytes,
                                static_cast<size_t>( hdr.shard_count ) * kSidecarShardEntryBytes )
                : 0u;
        if ( expected_entries_crc != hdr.entries_crc32c )
        {
            return make_status( Errc::Invalid, "sidecar manifest entries_crc32c mismatch" );
        }
        const uint32_t expected_manifest_crc =
            compute_manifest_crc32c_from_wire( bytes, static_cast<size_t>( byte_len ) );
        if ( expected_manifest_crc != hdr.manifest_crc32c )
        {
            return make_status( Errc::Invalid, "sidecar manifest_crc32c mismatch" );
        }
        SidecarManifest parsed {};
        parsed.header = hdr;
        try
        {
            parsed.entries.resize( hdr.shard_count );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "sidecar manifest deserialization out of memory" );
        }
        for ( uint32_t i = 0u; i < hdr.shard_count; ++i )
        {
            const uint64_t off =
                static_cast<uint64_t>( kSidecarManifestHeaderBytes ) +
                ( static_cast<uint64_t>( i ) * kSidecarShardEntryBytes );
            decode_shard_entry_le( bytes + off, parsed.entries[i] );
        }
        const Status vst = validate_sidecar_manifest( parsed );
        if ( !vst.ok() )
        {
            return vst;
        }
        out_manifest = std::move( parsed );
        return {};
    }

    Status verify_sidecar_manifest_pin( const SidecarManifest& manifest,
                                        const uint64_t expected_bion_generation_id,
                                        const uint32_t expected_manifest_crc32c,
                                        const uint64_t expected_schema_hash ) noexcept
    {
        const Status vst = validate_sidecar_manifest( manifest );
        if ( !vst.ok() )
        {
            return vst;
        }
        if ( manifest.header.bion_generation_id != expected_bion_generation_id )
        {
            return make_status( Errc::Invalid, "sidecar bion_generation_id pin mismatch" );
        }
        if ( manifest.header.manifest_crc32c != expected_manifest_crc32c )
        {
            return make_status( Errc::Invalid, "sidecar manifest_crc32c pin mismatch" );
        }
        if ( manifest.header.struct_schema_hash != expected_schema_hash )
        {
            return make_status( Errc::Unsupported, "sidecar struct_schema_hash mismatch" );
        }
        return {};
    }
}  // namespace bion
