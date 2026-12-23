// SPDX-License-Identifier: MIT
// include/core/bion_format_v16.hpp
// Binary schema (.bion v16) extending v15 with 64B-aligned Tier 1 AdEx sections,
// one-way v15->v16 migration, unified v15/v16 validation, and reusable off-RT read scratch.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "core/bion_format.hpp"
#include "core/status.hpp"

namespace bion
{
    inline constexpr std::array<uint8_t, 8> kMagicV16 = { { 'B', 'I', 'O', 'N', 'V', '1', '6', '\0' } };
    inline constexpr uint16_t kFormatVersionV16 = 16u;
    inline constexpr uint32_t kHeaderBytesV16 = 384u;  // 6 * 64B, strictly 64-byte aligned

    // PR-W4-05 (.bion v16 r2): Tier 1 SoA int16/int32 + Q1.14 eligibility trailing metadata
    // in kSecTier1AdexState (section 6). HeaderV16 stays 384 B with reserved_zero[4] == 0.
    inline constexpr uint32_t kSecFlagTier1SoaInt16R2 = 1u << 0;
    inline constexpr uint16_t kSchemaRevisionV16R1 = 1u;
    inline constexpr uint16_t kSchemaRevisionV16R2 = 2u;
    inline constexpr uint16_t kIntegratorModeEuler = 0u;
    inline constexpr uint16_t kTier1SoaStateBytesPerNeuron = 12u;
    inline constexpr uint16_t kTier1SoaSynBytesPerEdge = 4u;
    inline constexpr uint16_t kTier1SoaEligFracBits = 14u;
    inline constexpr uint32_t kTier1MetaR2Bytes = 32u;

    // PR-W7-05a (.bion v16 r3): Compact modular 300K cortex metadata with NVMe sidecar manifest pin.
    inline constexpr uint32_t kSecFlagTier1CompactModular = 1u << 1;
    inline constexpr uint16_t kSchemaRevisionV16R3 = 3u;
    inline constexpr uint32_t kTier1MetaR3Bytes = 48u;
    inline constexpr uint32_t kTier1R3RequiredDtUs = 500u;  // strictly dt = 0.5 ms (AC-05-N1)
    inline constexpr uint32_t kTier1R3MaxColumns = 16u;
    inline constexpr uint32_t kTier1R3MaxShards = 510u;
    inline constexpr uint32_t kTier1R3MaxNeuronsPerShard = 600u;
    inline constexpr uint32_t kTier1R3MaxTotalNeurons = 300000u;

    enum class Tier1SchemaKind : uint8_t
    {
        Unknown = 0,
        V16R1 = 1,
        V16R2 = 2,
        V16R3 = 3,
    };

    struct alignas( 8 ) Tier1SchemaMetaV16R2
    {
        uint16_t schema_revision = kSchemaRevisionV16R2;
        uint16_t integrator_mode = kIntegratorModeEuler;  // 0 = euler only (no dead branches)
        uint32_t dt_us = 500u;                            // 500 us (dt=0.5 ms default per AC-05-N1)
        uint16_t state_bytes_per_neuron = kTier1SoaStateBytesPerNeuron;
        uint16_t syn_bytes_per_edge = kTier1SoaSynBytesPerEdge;
        uint16_t elig_frac_bits = kTier1SoaEligFracBits;
        uint16_t flags_zero = 0u;
        uint32_t tier1_neurons = 0u;
        uint32_t tier1_synapses = 0u;
        uint64_t reserved_zero = 0uLL;
    };
    static_assert( sizeof( Tier1SchemaMetaV16R2 ) == kTier1MetaR2Bytes, "Tier1SchemaMetaV16R2 must be 32 bytes" );
    static_assert( std::is_trivially_copyable_v<Tier1SchemaMetaV16R2>, "Tier1SchemaMetaV16R2 must be trivially copyable" );

    struct alignas( 8 ) Tier1SchemaMetaV16R3
    {
        uint16_t schema_revision = kSchemaRevisionV16R3;
        uint16_t integrator_mode = kIntegratorModeEuler;
        uint32_t dt_us = kTier1R3RequiredDtUs;
        uint16_t active_columns = 0u;
        uint16_t shard_count = 0u;
        uint16_t max_neurons_per_shard = kTier1R3MaxNeuronsPerShard;
        uint16_t flags_zero = 0u;
        uint32_t total_neurons = 0u;
        uint32_t total_synapses = 0u;
        uint32_t sidecar_manifest_crc32c = 0u;
        uint32_t reserved_zero_u32 = 0u;
        uint64_t bion_generation_id = 0uLL;
        uint64_t reserved_zero_u64 = 0uLL;
    };
    static_assert( sizeof( Tier1SchemaMetaV16R3 ) == kTier1MetaR3Bytes, "Tier1SchemaMetaV16R3 must be 48 bytes" );
    static_assert( std::is_trivially_copyable_v<Tier1SchemaMetaV16R3>, "Tier1SchemaMetaV16R3 must be trivially copyable" );

    enum SectionIdV16 : uint32_t
    {
        kSecV16TopologyHines = 0,
        kSecV16FastState = 1,
        kSecV16Modifiers256Nt = 2,
        kSecV16SlowBioCurator = 3,
        kSecV16EpigeneticGrnPool = 4,
        kSecTier1CsrTopology = 5,
        kSecTier1AdexState = 6,
        kSecTier1ShadowWeights = 7,
        kSecCountV16 = 8,
    };

    enum class BionFormatTag : uint8_t
    {
        Unknown = 0,
        V15 = 15,
        V16 = 16,
    };

    struct alignas( 64 ) HeaderV16
    {
        uint8_t magic[8];                       // [0..8)    "BIONV16\0"
        uint16_t format_version;                // [8..10)   16
        uint16_t endian_marker;                 // [10..12)  0x1234
        uint32_t header_bytes;                  // [12..16)  384
        uint64_t generation_id;                 // [16..24)  monotonic A/B commit counter
        uint64_t timestamp_utc_ns;              // [24..32)
        uint64_t struct_schema_hash;            // [32..40)  FNV-1a base schema
        uint64_t total_file_bytes;              // [40..48)  exact size on disk, 64B-aligned, <= kMaxBionFileBytes
        uint16_t active_neurons;                // [48..50)  1..384 (Tier 0)
        uint16_t active_compartments;           // [50..52)  <= 1920
        uint16_t active_synapses;               // [52..54)  <= 16384
        uint16_t min_axonal_delay_ticks;        // [54..56)
        double m_total_ref_mol[4];              // [56..88)  [Na+, K+, Ca2+, Cl-]
        SectionEntry sections[kSecCountV16];    // [88..344) 8 * 32 = 256 bytes
        uint64_t reserved_zero[4];              // [344..376) MUST be 0; eliminates implicit tail padding
        uint32_t header_crc32c;                 // [376..380) CRC32C over HeaderV16 bytes [0, 376)
        uint32_t total_file_crc32c;             // [380..384) CRC32C over file bytes [384, total_file_bytes)
    };
    static_assert( sizeof( HeaderV16 ) == 384 );
    static_assert( offsetof( HeaderV16, sections ) == 88 );
    static_assert( offsetof( HeaderV16, reserved_zero ) == 344 );
    static_assert( offsetof( HeaderV16, header_crc32c ) == 376 );
    static_assert( offsetof( HeaderV16, total_file_crc32c ) == 380 );
    static_assert( std::is_trivially_copyable_v<HeaderV16> );

    struct Tier1SectionBlobs
    {
        const uint8_t* csr_data = nullptr;
        uint64_t csr_bytes = 0uLL;
        const uint8_t* adex_data = nullptr;
        uint64_t adex_bytes = 0uLL;
        const uint8_t* shadow_data = nullptr;
        uint64_t shadow_bytes = 0uLL;
    };

    // Reusable off-RT scratch read buffer (never shrinks capacity; avoids repeated heap churn).
    struct BionReadScratch
    {
        std::vector<uint8_t> bytes;

        Status reserve( size_t capacity_bytes ) noexcept;
        void clear() noexcept { bytes.clear(); }
        size_t capacity() const noexcept { return bytes.capacity(); }
    };

    // Version detection and non-cyclic CRC32C helpers for .bion v16.
    BionFormatTag detect_bion_version( const uint8_t* file_bytes, uint64_t actual_file_bytes ) noexcept;
    uint32_t compute_header_crc32c_v16( const HeaderV16& header ) noexcept;
    uint32_t compute_total_file_crc32c_v16( const uint8_t* file_bytes, uint64_t total_file_bytes ) noexcept;

    // Populates section_crc32c[0..7], header_crc32c ([0, 376)), and total_file_crc32c ([384, EOF)).
    Status finalize_header_v16( HeaderV16& header, const uint8_t* file_bytes, uint64_t total_file_bytes ) noexcept;

    // Strict validation helpers for .bion v16 and unified v15/v16 inspection.
    Status validate_header_v16( const HeaderV16& header, uint64_t actual_file_bytes ) noexcept;
    Status validate_file_v16( const uint8_t* file_bytes, uint64_t actual_file_bytes ) noexcept;
    Status validate_schema_compatibility_v16( const HeaderV16& header, uint64_t expected_schema_hash ) noexcept;
    Status validate_schema_compatibility_v16( const uint8_t* file_bytes,
                                              uint64_t actual_file_bytes,
                                              uint64_t expected_schema_hash ) noexcept;
    void serialize_tier1_meta_r2_le( const Tier1SchemaMetaV16R2& meta, uint8_t* out_32b ) noexcept;
    void deserialize_tier1_meta_r2_le( const uint8_t* in_32b, Tier1SchemaMetaV16R2& out_meta ) noexcept;
    Status validate_tier1_meta_r2( const Tier1SchemaMetaV16R2& meta ) noexcept;
    Status extract_tier1_meta_v16( const uint8_t* file_bytes,
                                   uint64_t actual_file_bytes,
                                   bool& out_present,
                                   Tier1SchemaMetaV16R2& out_meta ) noexcept;
    void serialize_tier1_meta_r3_le( const Tier1SchemaMetaV16R3& meta, uint8_t* out_48b ) noexcept;
    void deserialize_tier1_meta_r3_le( const uint8_t* in_48b, Tier1SchemaMetaV16R3& out_meta ) noexcept;
    Status validate_tier1_meta_r3( const Tier1SchemaMetaV16R3& meta ) noexcept;
    Status extract_tier1_meta_v16_r3( const uint8_t* file_bytes,
                                      uint64_t actual_file_bytes,
                                      bool& out_present,
                                      Tier1SchemaMetaV16R3& out_meta ) noexcept;
    Status detect_tier1_schema_kind_v16( const uint8_t* file_bytes,
                                         uint64_t actual_file_bytes,
                                         Tier1SchemaKind& out_kind ) noexcept;
    Status extract_horizon_contract_v16( const uint8_t* file_bytes,
                                         uint64_t actual_file_bytes,
                                         bool& out_present,
                                         BionHorizonContract& out_contract ) noexcept;
    Status validate_file_any( const uint8_t* file_bytes,
                              uint64_t actual_file_bytes,
                              BionFormatTag& out_tag ) noexcept;

    // One-way migration v15 -> v16:
    // - Fails closed with Errc::Unsupported on v16 input (zero mutation of out_v16).
    // - Preserves src_hdr.generation_id; callers must increment HeaderV16::generation_id and
    //   re-run finalize_header_v16 before writing the result via BionAbWriter::write_next_slot.
    Status migrate_v15_to_v16( const uint8_t* src_v15,
                               uint64_t src_len,
                               const Tier1SectionBlobs& tier1,
                               std::vector<uint8_t>& out_v16 ) noexcept;

    // Explicit fail-closed helper for any v16 -> v15 downgrade attempt.
    Status reject_v16_to_v15_downgrade( const uint8_t* src, uint64_t src_len ) noexcept;

    // Startup recovery helper (off-RT): validates a .bion v16 file, extracts its 5 Tier-0
    // sections into a valid .bion v15 byte image for CpuNeonFp64Backend::import_bion_v15(),
    // and preserves raw Tier-1 sections [5..7] plus their section flags (incl. kSecFlagTier1SoaInt16R2).
    // Zero error-path mutation on failure.
    Status extract_v16_tier0_as_v15( const uint8_t* src_v16,
                                     uint64_t src_len,
                                     std::vector<uint8_t>& out_v15,
                                     std::array<std::vector<uint8_t>, 3>& out_tier1_sections,
                                     std::array<uint32_t, 3>& out_tier1_flags ) noexcept;

    // Re-wraps a freshly exported .bion v15 Tier-0 image with preserved Tier-1 sections [5..7]
    // and their exact section flags into a valid .bion v16 image (zero v16->v15 downgrade).
    // Stages into a local buffer and swaps into out_v16 ONLY after validate_file_v16() succeeds
    // (guarantees zero error-path mutation and rejects aliased src_v15/out_v16).
    Status rewrap_v15_to_v16_preserving_flags( const uint8_t* src_v15,
                                               uint64_t src_len,
                                               const Tier1SectionBlobs& tier1,
                                               const std::array<uint32_t, 3>& tier1_flags,
                                               std::vector<uint8_t>& out_v16 ) noexcept;

    // Zero-allocation RT-safe variant: writes into caller's pre-reserved scratch_v16
    // (returns Errc::NoMemory if scratch_v16.capacity() is insufficient, never allocates)
    // and O(1)-swaps into out_v16 ONLY after validate_file_v16() succeeds.
    Status rewrap_v15_to_v16_preserving_flags_noalloc( const uint8_t* src_v15,
                                                       uint64_t src_len,
                                                       const Tier1SectionBlobs& tier1,
                                                       const std::array<uint32_t, 3>& tier1_flags,
                                                       std::vector<uint8_t>& scratch_v16,
                                                       std::vector<uint8_t>& out_v16 ) noexcept;
}  // namespace bion
