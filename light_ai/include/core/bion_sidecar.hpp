// SPDX-License-Identifier: MIT
// include/core/bion_sidecar.hpp
// NVMe sidecar shard manifest codec (CRC32C + bion_generation_id pin) and 4.58 MiB ping-pong staging buffer
// for .bion v16 r3 modular 300K cortex (510 blocks <= 600N per shard).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "core/status.hpp"

namespace bion
{
    inline constexpr std::array<uint8_t, 8> kSidecarManifestMagic = {
        { 'B', 'I', 'O', 'N', 'S', 'C', '3', '\0' }
    };
    inline constexpr uint32_t kSidecarManifestVersion = 1u;
    inline constexpr uint32_t kSidecarManifestHeaderBytes = 48u;
    inline constexpr uint32_t kSidecarShardEntryBytes = 24u;
    inline constexpr uint32_t kSidecarMaxShards = 510u;
    inline constexpr uint32_t kSidecarMaxNeuronsPerShard = 600u;
    inline constexpr uint32_t kSidecarMaxTotalNeurons = 300000u;
    inline constexpr uint32_t kSidecarMaxColumns = 16u;

    // 4.58 MiB total ping-pong staging budget = 2 * 2,401,280 bytes (strictly <= 4,802,560 B).
    inline constexpr uint32_t kSidecarPingPongHalfBytes = 2401280u;
    inline constexpr uint32_t kSidecarPingPongTotalBytes = kSidecarPingPongHalfBytes * 2u;
    inline constexpr uint32_t kSidecarMaxShardPayloadBytes = kSidecarPingPongHalfBytes;
    inline constexpr uint32_t kSidecarMaxManifestBytes =
        kSidecarManifestHeaderBytes + ( kSidecarMaxShards * kSidecarShardEntryBytes );

    struct alignas( 8 ) SidecarShardEntry
    {
        uint32_t shard_id = 0u;
        uint16_t area_id = 0u;
        uint16_t neuron_count = 0u;
        uint32_t byte_length = 0u;
        uint32_t payload_crc32c = 0u;
        uint64_t shard_generation_id = 0uLL;
    };
    static_assert( sizeof( SidecarShardEntry ) == kSidecarShardEntryBytes,
                   "SidecarShardEntry must be 24 bytes" );
    static_assert( std::is_trivially_copyable_v<SidecarShardEntry>,
                   "SidecarShardEntry must be trivially copyable" );

    struct alignas( 8 ) SidecarManifestHeader
    {
        uint8_t magic[8] = { 'B', 'I', 'O', 'N', 'S', 'C', '3', '\0' };
        uint32_t manifest_version = kSidecarManifestVersion;
        uint32_t shard_count = 0u;
        uint64_t bion_generation_id = 0uLL;
        uint64_t struct_schema_hash = 0uLL;
        uint32_t total_neurons = 0u;
        uint32_t max_neurons_per_shard = kSidecarMaxNeuronsPerShard;
        uint32_t entries_crc32c = 0u;
        uint32_t manifest_crc32c = 0u;
    };
    static_assert( sizeof( SidecarManifestHeader ) == kSidecarManifestHeaderBytes,
                   "SidecarManifestHeader must be 48 bytes" );
    static_assert( std::is_trivially_copyable_v<SidecarManifestHeader>,
                   "SidecarManifestHeader must be trivially copyable" );

    struct SidecarManifest
    {
        SidecarManifestHeader header {};
        std::vector<SidecarShardEntry> entries;
    };

    // Pre-allocated 4.58 MiB ping-pong staging buffer (2 x 2.29 MiB halves, zero post-init heap allocs).
    class SidecarPingPongBuffer
    {
    public:
        Status init( uint32_t half_capacity_bytes = kSidecarPingPongHalfBytes ) noexcept;
        void reset() noexcept;

        Status stage_dirty_payload( const uint8_t* data, uint32_t len, uint32_t& out_slot_index ) noexcept;
        void flip_active() noexcept;

        const uint8_t* active_data() const noexcept;
        uint32_t active_size() const noexcept;
        const uint8_t* staging_data() const noexcept;
        uint32_t staging_size() const noexcept;
        uint32_t half_capacity() const noexcept { return half_capacity_; }
        uint32_t total_capacity() const noexcept { return half_capacity_ * 2u; }
        uint32_t active_index() const noexcept { return active_index_; }
        bool initialized() const noexcept { return initialized_; }

    private:
        std::array<std::vector<uint8_t>, 2> halves_;
        std::array<uint32_t, 2> used_bytes_ = { { 0u, 0u } };
        uint32_t half_capacity_ = 0u;
        uint32_t active_index_ = 0u;
        bool initialized_ = false;
    };

    // Explicit LE wire serialization & fail-closed validation for SidecarManifest.
    Status validate_sidecar_shard_entry( const SidecarShardEntry& entry,
                                         uint64_t manifest_generation_id,
                                         uint32_t max_neurons_per_shard ) noexcept;
    Status validate_sidecar_manifest( const SidecarManifest& manifest ) noexcept;
    Status serialize_sidecar_manifest_into( const SidecarManifest& manifest,
                                            uint8_t* out_buf,
                                            size_t out_cap,
                                            size_t& out_size,
                                            uint32_t& out_manifest_crc32c ) noexcept;
    Status serialize_sidecar_manifest( const SidecarManifest& manifest,
                                       std::vector<uint8_t>& out_bytes,
                                       uint32_t& out_manifest_crc32c ) noexcept;
    Status deserialize_sidecar_manifest( const uint8_t* bytes,
                                         uint64_t byte_len,
                                         SidecarManifest& out_manifest ) noexcept;
    Status verify_sidecar_manifest_pin( const SidecarManifest& manifest,
                                        uint64_t expected_bion_generation_id,
                                        uint32_t expected_manifest_crc32c,
                                        uint64_t expected_schema_hash ) noexcept;
}  // namespace bion
