// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "core/non_copyable.hpp"
#include "core/pod_ring.hpp"
#include "core/status.hpp"

namespace core
{
    inline constexpr uint32_t kAuditMagic = 0x41554431u;  // "AUD1"
    inline constexpr uint16_t kAuditVersion = 1u;
    inline constexpr int kAuditDefaultCap = 256;          // 256 * 64 B = 16 KiB
    inline constexpr uint32_t kAuditFlagClamped = 1u << 0u;
    inline constexpr uint32_t kAuditFlagIoDegraded = 1u << 1u;

    enum class AuditEventKind : uint16_t
    {
        None = 0u,
        Gen0SeedWrite = 1u,
        SocialRewardApplied = 2u,
        SocialRewardRejected = 3u,
        CheckpointSaved = 4u,
        CheckpointFailed = 5u,
        InvariantAbort = 6u,
        HorizonReset = 7u,
        AuditGap = 8u,
        SpectralGateViolation = 9u,
        PlasticityFrozen = 10u,
        SafeHold = 11u,
        TrainingReward = 12u,
        TrainingAbort = 13u,
        LessonAccepted = 14u,
        LessonRejected = 15u,
    };

    // Fixed 64-byte (1 cache line) chained-CRC32C audit record.
    struct alignas( 8 ) AuditRecord
    {
        uint32_t magic = kAuditMagic;      // offset 0
        uint16_t version = kAuditVersion;  // offset 4
        uint16_t kind = 0u;                // offset 6  (AuditEventKind)
        uint64_t seq = 0uLL;               // offset 8  (strictly monotonic, 1-based)
        uint64_t ts_mono_ns = 0uLL;        // offset 16 (CLOCK_MONOTONIC ns)
        uint64_t entity_id = 0uLL;         // offset 24 (episode_id, step_idx, or seed)
        uint64_t payload_a = 0uLL;         // offset 32 (knowledge_id / file_bytes / inv_flags|faults)
        int64_t payload_b = 0;             // offset 40 (da_social_q16 / bion_crc32c / errno)
        uint32_t payload_c = 0u;           // offset 48 (reject_reason / fault_comp / neurons)
        uint32_t flags = 0u;               // offset 52 (kAuditFlag*)
        uint32_t prev_crc32c = 0u;         // offset 56 (previous record crc32c; 0 for seq == 1)
        uint32_t crc32c = 0u;              // offset 60 (CRC32C over bytes [0, 60))
    };

    static_assert( sizeof( AuditRecord ) == 64u, "AuditRecord must be exact 64 bytes" );
    static_assert( alignof( AuditRecord ) == 8u, "AuditRecord must be 8-byte aligned" );
    static_assert( std::is_trivially_copyable_v<AuditRecord>, "AuditRecord must be trivially copyable" );
    static_assert( offsetof( AuditRecord, crc32c ) == 60u, "AuditRecord crc32c must sit at offset 60" );

    struct AuditStats
    {
        uint64_t accepted = 0uLL;
        uint64_t dropped_full = 0uLL;
        uint64_t flushed = 0uLL;
        uint64_t io_errors = 0uLL;
        uint64_t last_seq = 0uLL;
        uint32_t last_crc32c = 0u;
    };

    using AuditWriteFn = Status ( * )( void* ctx, const AuditRecord& rec ) noexcept;

    uint32_t compute_audit_record_crc32c( const AuditRecord& rec ) noexcept;
    bool verify_audit_record( const AuditRecord& rec ) noexcept;
    bool verify_audit_chain( const AuditRecord* recs, std::size_t count, uint64_t expected_first_seq = 1uLL,
                             uint32_t expected_prev_crc = 0u ) noexcept;

    // Bounded, zero-heap, fail-closed in-memory audit ring with chained CRC32C integrity.
    // Thread-safety: single-owner or externally synchronized by caller.
    class AuditLog : private NonMovable<AuditLog>
    {
    public:
        AuditLog() noexcept = default;

        // Seeds the chain state (e.g. from the trailing record of an existing append-only audit file).
        // Fails closed (returns false without mutating state) if pending records exist in the ring.
        bool seed_chain( uint64_t last_seq, uint32_t last_crc32c ) noexcept;

        // Appends a structured audit record to the bounded ring (zero heap, zero syscalls).
        // Returns false and increments dropped_full when full or when kind == None.
        bool record( AuditEventKind kind, uint64_t ts_mono_ns, uint64_t entity_id, uint64_t payload_a,
                     int64_t payload_b, uint32_t payload_c, uint32_t flags = 0u ) noexcept;

        // Drains up to max_records from the ring via write_fn.
        // Fail-closed: if write_fn fails, the failed record stays at front(), io_errors increments, and flush stops.
        Status flush( AuditWriteFn write_fn, void* ctx, uint32_t max_records = 256u ) noexcept;

        int pending() const noexcept { return ring_.size(); }
        bool empty() const noexcept { return ring_.empty(); }
        bool full() const noexcept { return ring_.full(); }
        AuditStats stats() const noexcept { return stats_; }

    private:
        PodRing<AuditRecord, kAuditDefaultCap> ring_ {};
        AuditStats stats_ {};
    };
}  // namespace core
