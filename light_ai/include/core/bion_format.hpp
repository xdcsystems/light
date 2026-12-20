// SPDX-License-Identifier: MIT
// include/core/bion_format.hpp
// Binary schema (.bion v15) and non-cyclic CRC32C / layout validation helpers (Master Plan v3.0 s2.2).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "core/status.hpp"

namespace bion
{
    inline constexpr std::array<uint8_t, 8> kMagic = { { 'B', 'I', 'O', 'N', 'V', '1', '5', '\0' } };
    inline constexpr uint16_t kFormatVersion = 15u;
    inline constexpr uint16_t kEndianMarker = 0x1234u;
    inline constexpr uint32_t kHeaderBytes = 256u;
    inline constexpr uint32_t kSectionAlignBytes = 64u;
    inline constexpr uint64_t kMaxBionFileBytes = 64uLL * 1024uLL * 1024uLL;  // 64 MiB canonical cap
    inline constexpr uint32_t kMaxNeuronsPool = 384u;
    inline constexpr uint32_t kMaxCompsPool = 1920u;
    inline constexpr uint32_t kMaxSynapsesPool = 16384u;
    inline constexpr double kGpuFloat2RoundTripRelTol = 5.6843418860808015e-14;  // 2^-44

    enum SectionId : uint32_t
    {
        kSecTopologyHines = 0,
        kSecFastState = 1,
        kSecModifiers256Nt = 2,
        kSecSlowBioCurator = 3,
        kSecEpigeneticGrnPool = 4,
        kSecCount = 5,
    };

    struct alignas( 8 ) SectionEntry
    {
        uint32_t section_id;
        uint32_t flags;
        uint64_t offset_bytes;    // strictly 64-byte aligned, >= kHeaderBytes (256)
        uint64_t length_bytes;    // exact unpadded payload length
        uint32_t section_crc32c;  // CRC32C over [offset_bytes, offset_bytes + length_bytes), no padding
        uint32_t reserved;
    };
    static_assert( sizeof( SectionEntry ) == 32 );
    static_assert( std::is_trivially_copyable_v<SectionEntry> );

    struct alignas( 64 ) HeaderV15
    {
        uint8_t magic[8];                 // "BIONV15\0"
        uint16_t format_version;          // 15
        uint16_t endian_marker;           // 0x1234
        uint32_t header_bytes;            // 256
        uint64_t generation_id;           // monotonic A/B commit counter
        uint64_t timestamp_utc_ns;
        uint64_t struct_schema_hash;      // FNV-1a base schema (stable across pruning/sprouting)
        uint64_t total_file_bytes;        // exact byte size of file on disk (64-byte aligned)
        uint16_t active_neurons;          // <= 384 (256..384 production)
        uint16_t active_compartments;     // <= 1920
        uint16_t active_synapses;         // <= 16384
        uint16_t min_axonal_delay_ticks;  // invariant K <= min_axonal_delay_ticks
        double m_total_ref_mol[4];        // molar reference [Na+, K+, Ca2+, Cl-]
        SectionEntry sections[kSecCount];
        uint32_t header_crc32c;           // CRC32C over HeaderV15 bytes [0, 248)
        uint32_t total_file_crc32c;       // CRC32C over file bytes [256, total_file_bytes)
    };
    static_assert( sizeof( HeaderV15 ) == 256 );
    static_assert( offsetof( HeaderV15, header_crc32c ) == 248 );
    static_assert( offsetof( HeaderV15, total_file_crc32c ) == 252 );
    static_assert( std::is_trivially_copyable_v<HeaderV15> );

    // Prefix of kSecFastState (IEEE-754 FP64 little-endian).
    struct alignas( 8 ) FastStateHeader
    {
        uint64_t tick_count;
        double dt_ms;
        uint32_t fused_k;
        uint32_t delay_ring_depth;   // next_pow2(max_axonal_delay_ticks + fused_k)
        uint32_t delay_ring_cursor;  // current write slot mod delay_ring_depth
        uint32_t reserved;
    };
    static_assert( sizeof( FastStateHeader ) == 32 );
    static_assert( std::is_trivially_copyable_v<FastStateHeader> );

    // Embedded in kSecSlowBioCurator: deterministic PRNG state (xoshiro256**).
    // Invariant: runtime fast tick executes 0 PRNG calls (runtime_stochastic_enabled == 0);
    // BioRngState is persisted for deterministic offline/consolidation tie-breaking and replay tests.
    struct alignas( 8 ) BioRngState
    {
        uint64_t s[4];
        uint32_t runtime_stochastic_enabled;  // 0 in production RT
        uint32_t reserved;
    };
    static_assert( sizeof( BioRngState ) == 40 );
    static_assert( std::is_trivially_copyable_v<BioRngState> );

    // Alignment and non-cyclic CRC32C helpers (Master Plan v3.0 s2.2).
    uint64_t align_up_64( uint64_t value ) noexcept;
    uint32_t compute_header_crc32c( const HeaderV15& header ) noexcept;
    uint32_t compute_section_crc32c( const uint8_t* payload, uint64_t length_bytes ) noexcept;
    uint32_t compute_total_file_crc32c( const uint8_t* file_bytes, uint64_t total_file_bytes ) noexcept;

    // Populates section_crc32c[0..4], header_crc32c ([0, 248)), and total_file_crc32c ([256, total_file_bytes)).
    // Expects file_bytes[256..total_file_bytes) to already hold aligned 5 sections with 0x00 padding tails.
    Status finalize_header_v15( HeaderV15& header, const uint8_t* file_bytes, uint64_t total_file_bytes ) noexcept;

    // Optional trailing horizon validation contract in kSecSlowBioCurator (CRC32C-covered, exact 56 bytes).
    inline constexpr uint32_t kSecFlagHasHorizonContract = 1u << 0;
    inline constexpr uint32_t kSnapshotNormal = 0u;
    inline constexpr uint32_t kSnapshotHorizonReached = 1u;
    inline constexpr uint32_t kSnapshotBlowUpDetected = 2u;
    inline constexpr uint32_t kSnapshotCanaryMismatch = 3u;
    inline constexpr uint32_t kSnapshotReasonMax = kSnapshotCanaryMismatch;
    inline constexpr uint32_t kBackendPairCpuA55VsA76 = 1u << 0;
    inline constexpr uint32_t kBackendPairMaliDdVsCpuFp64 = 1u << 1;
    inline constexpr uint32_t kValidBackendPairMask = kBackendPairCpuA55VsA76 | kBackendPairMaliDdVsCpuFp64;
    inline constexpr double kMaxCertifiedIonDrift = 1.0e-9;
    inline constexpr uint64_t kHorizonContractBytes = 56uLL;

    struct alignas( 8 ) BionHorizonContract
    {
        uint64_t certified_step_start = 0uLL;
        uint64_t valid_horizon_steps = 0uLL;
        uint64_t current_step_idx = 0uLL;
        double dt_sec = 0.0;
        double max_ion_drift_certified = 1.0e-12;
        uint32_t snapshot_reason = kSnapshotNormal;
        uint32_t backend_pair_mask = 0u;
        uint64_t reserved_zero = 0uLL;
    };
    static_assert( sizeof( BionHorizonContract ) == 56 );
    static_assert( std::is_trivially_copyable_v<BionHorizonContract> );

    // Explicit little-endian 56-byte wire codec for BionHorizonContract.
    void serialize_horizon_contract_le( const BionHorizonContract& contract, uint8_t* dst ) noexcept;
    void deserialize_horizon_contract_le( const uint8_t* src, BionHorizonContract& out_contract ) noexcept;

    // Overflow-safe validation and extraction of BionHorizonContract.
    Status validate_horizon_contract( const BionHorizonContract& contract ) noexcept;
    bool horizon_contract_within_bounds( const BionHorizonContract& contract ) noexcept;
    Status extract_horizon_contract_v15( const uint8_t* file_bytes,
                                         uint64_t actual_file_bytes,
                                         bool& out_present,
                                         BionHorizonContract& out_contract ) noexcept;

    // Strict validation helpers for Recovery Ladder & bion_inspect.
    Status validate_header_v15( const HeaderV15& header, uint64_t actual_file_bytes ) noexcept;
    Status validate_file_v15( const uint8_t* file_bytes, uint64_t actual_file_bytes ) noexcept;
    Status validate_schema_compatibility( const HeaderV15& header, uint64_t expected_schema_hash ) noexcept;
}  // namespace bion
