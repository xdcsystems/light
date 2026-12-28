// SPDX-License-Identifier: MIT
// include/app/memory_index_bridge.hpp
// Zero-heap, zero-sqlite3 CLS index bridge mapping Tier 0 64-bit keys <-> Tier 1 AdEx attractors <-> Tier 2 SQLite rowids + MPP clips.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace light_ai::app
{

inline constexpr size_t kMemoryBridgeCapacity = 1024u;
inline constexpr size_t kMemoryBridgeHashSlots = 2048u;
inline constexpr uint32_t kMemoryBridgeInvalidSlot = 0xFFFFFFFFu;
inline constexpr uint32_t kMemoryBridgeMaxTier1AttrId = 65535u;
inline constexpr size_t kMemoryClipIdBytes = 97u;
inline constexpr size_t kMemoryClipPathBytes = 512u;
inline constexpr uint8_t kMemoryTrustUntrustedWeb = 3u;
inline constexpr uint8_t kMemoryModalityVoice = 0u;
inline constexpr uint8_t kMemoryModalityVision = 1u;
inline constexpr uint8_t kMemoryModalityFused = 2u;
inline constexpr double kMemoryBridgeMinJaccard = 0.95;

struct Tier1RemapPair
{
    uint32_t old_attr_id = 0u;
    uint32_t new_attr_id = 0u;
};

struct Tier1RemapStage
{
    std::array<Tier1RemapPair, kMemoryBridgeCapacity> pairs {};
    size_t count = 0u;
    uint64_t target_bion_gen_id = 0uLL;
    double jaccard_score = 0.0;
    bool active = false;
};

struct MemoryClipRef
{
    std::array<char, kMemoryClipIdBytes> clip_id {};
    std::array<char, kMemoryClipPathBytes> file_path {};
    uint16_t clip_id_len = 0u;
    uint16_t file_path_len = 0u;
    uint8_t codec = 0u;
    int64_t start_pts_us = 0;
    int64_t end_pts_us = 0;
    uint32_t frames_encoded = 0u;
    uint64_t bytes_written = 0u;
};

struct MemoryBridgeEntry
{
    uint64_t tier0_key = 0u;
    uint32_t tier1_attr_id = 0u;
    int64_t sqlite_rowid = 0;
    uint32_t payload_crc32c = 0u;
    uint8_t source_trust = 1u;
    uint8_t context_modality = kMemoryModalityVoice;
    bool quarantined = false;
    bool occupied = false;
    MemoryClipRef clip {};
};

Status set_clip_ref_strings( MemoryClipRef& ref, std::string_view clip_id, std::string_view file_path ) noexcept;

struct MemoryIndexBridgeTestPeer;

class MemoryIndexBridge : private NonMovable<MemoryIndexBridge>
{
    friend struct MemoryIndexBridgeTestPeer;

public:
    MemoryIndexBridge() noexcept;

    void clear() noexcept;

    Status insert( const MemoryBridgeEntry& entry ) noexcept;
    bool touch_tier0_key( uint64_t tier0_key ) noexcept;
    bool evict_oldest( MemoryBridgeEntry& out_evicted ) noexcept;
    Status insert_or_evict( const MemoryBridgeEntry& entry,
                            MemoryBridgeEntry& out_evicted,
                            bool& out_did_evict ) noexcept;
    Status find_by_tier0_key( uint64_t tier0_key, MemoryBridgeEntry& out_entry ) const noexcept;
    Status find_trusted_by_tier0_key( uint64_t tier0_key, MemoryBridgeEntry& out_entry ) const noexcept;
    Status find_trusted_by_tier0_key_for_modality( uint64_t tier0_key,
                                                   uint8_t required_modality,
                                                   MemoryBridgeEntry& out_entry ) const noexcept;
    Status find_by_tier1_attr( uint32_t tier1_attr_id, MemoryBridgeEntry& out_entry ) const noexcept;
    Status find_by_rowid( int64_t sqlite_rowid, MemoryBridgeEntry& out_entry ) const noexcept;
    Status erase_by_tier0_key( uint64_t tier0_key ) noexcept;

    Status stage_tier1_remap( const Tier1RemapPair* pairs,
                              size_t count,
                              uint64_t target_bion_gen_id,
                              double jaccard_score,
                              bool sleep_gate_passed ) noexcept;
    Status commit_tier1_remap( uint64_t committed_bion_gen_id,
                               bool bion_ab_flipped,
                               bool& out_notify_voice ) noexcept;
    void discard_tier1_remap() noexcept;
    size_t collect_live_tier1_attrs( Tier1RemapPair* out_pairs, size_t max_pairs ) const noexcept;

    size_t size() const noexcept { return count_; }
    constexpr size_t capacity() const noexcept { return kMemoryBridgeCapacity; }
    uint64_t evict_count() const noexcept { return evict_count_; }
    uint64_t last_committed_bion_gen_id() const noexcept { return last_committed_bion_gen_id_; }

private:
    uint32_t find_slot_by_t0( uint64_t tier0_key ) const noexcept;
    uint32_t find_slot_by_t1( uint32_t tier1_attr_id ) const noexcept;
    uint32_t find_slot_by_rowid( int64_t sqlite_rowid ) const noexcept;
    uint32_t find_free_entry_slot() const noexcept;
    bool has_unremapped_live_collision( const Tier1RemapPair* pairs, size_t count ) const noexcept;
    void remap_tier1_attr( const Tier1RemapPair* pairs, size_t count ) noexcept;

    void insert_t0_index( uint64_t tier0_key, uint32_t entry_slot ) noexcept;
    void insert_t1_index( uint32_t tier1_attr_id, uint32_t entry_slot ) noexcept;
    void insert_rowid_index( int64_t sqlite_rowid, uint32_t entry_slot ) noexcept;

    void erase_t0_index( uint64_t tier0_key ) noexcept;
    void erase_t1_index( uint32_t tier1_attr_id ) noexcept;
    void erase_rowid_index( int64_t sqlite_rowid ) noexcept;

private:
    std::array<MemoryBridgeEntry, kMemoryBridgeCapacity> entries_ {};
    std::array<uint32_t, kMemoryBridgeHashSlots> idx_by_t0_ {};
    std::array<uint32_t, kMemoryBridgeHashSlots> idx_by_t1_ {};
    std::array<uint32_t, kMemoryBridgeHashSlots> idx_by_rowid_ {};
    std::array<uint64_t, kMemoryBridgeCapacity> access_seq_ {};
    size_t count_ = 0u;
    uint64_t next_seq_ = 0uLL;
    uint64_t evict_count_ = 0uLL;
    Tier1RemapStage stage_ {};
    uint64_t last_committed_bion_gen_id_ = 0uLL;
};

} // namespace light_ai::app
