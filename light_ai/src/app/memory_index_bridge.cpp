// SPDX-License-Identifier: MIT
// src/app/memory_index_bridge.cpp
// Zero-heap, zero-sqlite3 open-addressed CLS index bridge (Tier 0 key <-> Tier 1 AdEx attractor <-> Tier 2 rowid + MPP clip).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "app/memory_index_bridge.hpp"
#include "core/bit_cast.hpp"

namespace light_ai::app
{
namespace
{

constexpr size_t kHashMask = kMemoryBridgeHashSlots - 1u;

size_t hash_u64( uint64_t x ) noexcept
{
    x ^= x >> 33u;
    x *= 0xFF51AFD7ED558CCDuLL;
    x ^= x >> 33u;
    x *= 0xC4CEB9FE1A85EC53uLL;
    x ^= x >> 33u;
    return static_cast<size_t>( x ) & kHashMask;
}

bool validate_entry( const MemoryBridgeEntry& entry ) noexcept
{
    if ( entry.tier0_key == 0u || entry.tier1_attr_id > kMemoryBridgeMaxTier1AttrId || entry.sqlite_rowid <= 0 )
    {
        return false;
    }
    if ( entry.source_trust > kMemoryTrustUntrustedWeb || entry.context_modality > kMemoryModalityFused )
    {
        return false;
    }
    if ( entry.clip.clip_id_len >= kMemoryClipIdBytes || entry.clip.file_path_len >= kMemoryClipPathBytes )
    {
        return false;
    }
    return entry.clip.codec <= 1u && entry.clip.end_pts_us >= entry.clip.start_pts_us;
}

bool dist_needs_shift( const size_t hole, const size_t cand, const size_t home ) noexcept
{
    const size_t dist_cand = ( cand - home ) & kHashMask;
    const size_t dist_hole = ( hole - home ) & kHashMask;
    return dist_hole < dist_cand;
}

template <typename HomeFn>
void backward_shift_delete( std::array<uint32_t, kMemoryBridgeHashSlots>& table,
                            size_t hole,
                            HomeFn&& home_of_slot ) noexcept
{
    size_t cand = ( hole + 1u ) & kHashMask;
    for ( size_t shift = 0u; shift < kMemoryBridgeHashSlots; ++shift )
    {
        const uint32_t cslot = table[cand];
        if ( cslot == kMemoryBridgeInvalidSlot )
        {
            table[hole] = kMemoryBridgeInvalidSlot;
            return;
        }
        const size_t home = home_of_slot( cslot );
        if ( dist_needs_shift( hole, cand, home ) )
        {
            table[hole] = cslot;
            hole = cand;
        }
        cand = ( cand + 1u ) & kHashMask;
    }
    table[hole] = kMemoryBridgeInvalidSlot;
}

bool validate_remap_pairs( const Tier1RemapPair* const pairs, const size_t count ) noexcept
{
    for ( size_t i = 0u; i < count; ++i )
    {
        const uint32_t old_id = pairs[i].old_attr_id;
        const uint32_t new_id = pairs[i].new_attr_id;
        if ( old_id > kMemoryBridgeMaxTier1AttrId || new_id > kMemoryBridgeMaxTier1AttrId )
        {
            return false;
        }
        for ( size_t j = 0u; j < i; ++j )
        {
            if ( pairs[j].old_attr_id == old_id || pairs[j].new_attr_id == new_id )
            {
                return false;
            }
        }
    }
    return true;
}

bool is_remapped_old_attr( const Tier1RemapPair* const pairs,
                           const size_t count,
                           const uint32_t attr_id ) noexcept
{
    for ( size_t i = 0u; i < count; ++i )
    {
        if ( pairs[i].old_attr_id == attr_id )
        {
            return true;
        }
    }
    return false;
}

} // namespace

Status set_clip_ref_strings( MemoryClipRef& ref, const std::string_view clip_id, const std::string_view file_path ) noexcept
{
    if ( clip_id.size() >= kMemoryClipIdBytes || file_path.size() >= kMemoryClipPathBytes )
    {
        return make_status( Errc::Invalid, "memory_clip_ref_too_long" );
    }
    ref.clip_id.fill( '\0' );
    ref.file_path.fill( '\0' );
    if ( !clip_id.empty() )
    {
        std::copy_n( clip_id.data(), clip_id.size(), ref.clip_id.data() );
    }
    if ( !file_path.empty() )
    {
        std::copy_n( file_path.data(), file_path.size(), ref.file_path.data() );
    }
    ref.clip_id_len = static_cast<uint16_t>( clip_id.size() );
    ref.file_path_len = static_cast<uint16_t>( file_path.size() );
    return Status {};
}

MemoryIndexBridge::MemoryIndexBridge() noexcept
{
    clear();
}

void MemoryIndexBridge::clear() noexcept
{
    entries_.fill( MemoryBridgeEntry {} );
    idx_by_t0_.fill( kMemoryBridgeInvalidSlot );
    idx_by_t1_.fill( kMemoryBridgeInvalidSlot );
    idx_by_rowid_.fill( kMemoryBridgeInvalidSlot );
    access_seq_.fill( 0uLL );
    count_ = 0u;
    next_seq_ = 0uLL;
    evict_count_ = 0uLL;
    stage_ = Tier1RemapStage {};
    last_committed_bion_gen_id_ = 0uLL;
}

uint32_t MemoryIndexBridge::find_slot_by_t0( const uint64_t tier0_key ) const noexcept
{
    size_t pos = hash_u64( tier0_key );
    for ( size_t probe = 0u; probe < kMemoryBridgeHashSlots; ++probe )
    {
        const uint32_t slot = idx_by_t0_[pos];
        if ( slot == kMemoryBridgeInvalidSlot )
        {
            return kMemoryBridgeInvalidSlot;
        }
        if ( entries_[slot].occupied && entries_[slot].tier0_key == tier0_key )
        {
            return slot;
        }
        pos = ( pos + 1u ) & kHashMask;
    }
    return kMemoryBridgeInvalidSlot;
}

uint32_t MemoryIndexBridge::find_slot_by_t1( const uint32_t tier1_attr_id ) const noexcept
{
    size_t pos = hash_u64( static_cast<uint64_t>( tier1_attr_id ) + 1u );
    for ( size_t probe = 0u; probe < kMemoryBridgeHashSlots; ++probe )
    {
        const uint32_t slot = idx_by_t1_[pos];
        if ( slot == kMemoryBridgeInvalidSlot )
        {
            return kMemoryBridgeInvalidSlot;
        }
        if ( entries_[slot].occupied && entries_[slot].tier1_attr_id == tier1_attr_id )
        {
            return slot;
        }
        pos = ( pos + 1u ) & kHashMask;
    }
    return kMemoryBridgeInvalidSlot;
}

uint32_t MemoryIndexBridge::find_slot_by_rowid( const int64_t sqlite_rowid ) const noexcept
{
    size_t pos = hash_u64( core::bit_cast<uint64_t>( sqlite_rowid ) );
    for ( size_t probe = 0u; probe < kMemoryBridgeHashSlots; ++probe )
    {
        const uint32_t slot = idx_by_rowid_[pos];
        if ( slot == kMemoryBridgeInvalidSlot )
        {
            return kMemoryBridgeInvalidSlot;
        }
        if ( entries_[slot].occupied && entries_[slot].sqlite_rowid == sqlite_rowid )
        {
            return slot;
        }
        pos = ( pos + 1u ) & kHashMask;
    }
    return kMemoryBridgeInvalidSlot;
}

uint32_t MemoryIndexBridge::find_free_entry_slot() const noexcept
{
    for ( size_t i = 0u; i < kMemoryBridgeCapacity; ++i )
    {
        if ( !entries_[i].occupied )
        {
            return static_cast<uint32_t>( i );
        }
    }
    return kMemoryBridgeInvalidSlot;
}

void MemoryIndexBridge::insert_t0_index( const uint64_t tier0_key, const uint32_t entry_slot ) noexcept
{
    size_t pos = hash_u64( tier0_key );
    for ( size_t probe = 0u; probe < kMemoryBridgeHashSlots; ++probe )
    {
        if ( idx_by_t0_[pos] == kMemoryBridgeInvalidSlot )
        {
            idx_by_t0_[pos] = entry_slot;
            return;
        }
        pos = ( pos + 1u ) & kHashMask;
    }
}

void MemoryIndexBridge::insert_t1_index( const uint32_t tier1_attr_id, const uint32_t entry_slot ) noexcept
{
    size_t pos = hash_u64( static_cast<uint64_t>( tier1_attr_id ) + 1u );
    for ( size_t probe = 0u; probe < kMemoryBridgeHashSlots; ++probe )
    {
        if ( idx_by_t1_[pos] == kMemoryBridgeInvalidSlot )
        {
            idx_by_t1_[pos] = entry_slot;
            return;
        }
        pos = ( pos + 1u ) & kHashMask;
    }
}

void MemoryIndexBridge::insert_rowid_index( const int64_t sqlite_rowid, const uint32_t entry_slot ) noexcept
{
    size_t pos = hash_u64( core::bit_cast<uint64_t>( sqlite_rowid ) );
    for ( size_t probe = 0u; probe < kMemoryBridgeHashSlots; ++probe )
    {
        if ( idx_by_rowid_[pos] == kMemoryBridgeInvalidSlot )
        {
            idx_by_rowid_[pos] = entry_slot;
            return;
        }
        pos = ( pos + 1u ) & kHashMask;
    }
}

void MemoryIndexBridge::erase_t0_index( const uint64_t tier0_key ) noexcept
{
    size_t pos = hash_u64( tier0_key );
    for ( size_t probe = 0u; probe < kMemoryBridgeHashSlots; ++probe )
    {
        const uint32_t slot = idx_by_t0_[pos];
        if ( slot == kMemoryBridgeInvalidSlot )
        {
            return;
        }
        if ( entries_[slot].occupied && entries_[slot].tier0_key == tier0_key )
        {
            backward_shift_delete( idx_by_t0_, pos, [this]( const uint32_t cslot ) noexcept {
                return hash_u64( entries_[cslot].tier0_key );
            } );
            return;
        }
        pos = ( pos + 1u ) & kHashMask;
    }
}

void MemoryIndexBridge::erase_t1_index( const uint32_t tier1_attr_id ) noexcept
{
    size_t pos = hash_u64( static_cast<uint64_t>( tier1_attr_id ) + 1u );
    for ( size_t probe = 0u; probe < kMemoryBridgeHashSlots; ++probe )
    {
        const uint32_t slot = idx_by_t1_[pos];
        if ( slot == kMemoryBridgeInvalidSlot )
        {
            return;
        }
        if ( entries_[slot].occupied && entries_[slot].tier1_attr_id == tier1_attr_id )
        {
            backward_shift_delete( idx_by_t1_, pos, [this]( const uint32_t cslot ) noexcept {
                return hash_u64( static_cast<uint64_t>( entries_[cslot].tier1_attr_id ) + 1u );
            } );
            return;
        }
        pos = ( pos + 1u ) & kHashMask;
    }
}

void MemoryIndexBridge::erase_rowid_index( const int64_t sqlite_rowid ) noexcept
{
    size_t pos = hash_u64( core::bit_cast<uint64_t>( sqlite_rowid ) );
    for ( size_t probe = 0u; probe < kMemoryBridgeHashSlots; ++probe )
    {
        const uint32_t slot = idx_by_rowid_[pos];
        if ( slot == kMemoryBridgeInvalidSlot )
        {
            return;
        }
        if ( entries_[slot].occupied && entries_[slot].sqlite_rowid == sqlite_rowid )
        {
            backward_shift_delete( idx_by_rowid_, pos, [this]( const uint32_t cslot ) noexcept {
                return hash_u64( core::bit_cast<uint64_t>( entries_[cslot].sqlite_rowid ) );
            } );
            return;
        }
        pos = ( pos + 1u ) & kHashMask;
    }
}

Status MemoryIndexBridge::insert( const MemoryBridgeEntry& entry ) noexcept
{
    if ( !validate_entry( entry ) )
    {
        return make_status( Errc::Invalid, "memory_bridge_insert_invalid" );
    }
    if ( count_ >= kMemoryBridgeCapacity )
    {
        return make_status( Errc::NoMemory, "memory_bridge_full" );
    }
    const bool dup = find_slot_by_t0( entry.tier0_key ) != kMemoryBridgeInvalidSlot ||
                     find_slot_by_t1( entry.tier1_attr_id ) != kMemoryBridgeInvalidSlot ||
                     find_slot_by_rowid( entry.sqlite_rowid ) != kMemoryBridgeInvalidSlot;
    if ( dup )
    {
        return make_status( Errc::Invalid, "memory_bridge_duplicate_key" );
    }
    const uint32_t slot = find_free_entry_slot();
    if ( slot == kMemoryBridgeInvalidSlot )
    {
        return make_status( Errc::NoMemory, "memory_bridge_no_free_slot" );
    }
    MemoryBridgeEntry stored = entry;
    stored.occupied = true;
    stored.quarantined = stored.quarantined || ( stored.source_trust == kMemoryTrustUntrustedWeb );
    entries_[slot] = stored;
    access_seq_[slot] = ++next_seq_;
    insert_t0_index( stored.tier0_key, slot );
    insert_t1_index( stored.tier1_attr_id, slot );
    insert_rowid_index( stored.sqlite_rowid, slot );
    ++count_;
    return Status {};
}

bool MemoryIndexBridge::touch_tier0_key( const uint64_t tier0_key ) noexcept
{
    if ( tier0_key == 0u )
    {
        return false;
    }
    const uint32_t slot = find_slot_by_t0( tier0_key );
    if ( slot == kMemoryBridgeInvalidSlot )
    {
        return false;
    }
    access_seq_[slot] = ++next_seq_;
    return true;
}

bool MemoryIndexBridge::evict_oldest( MemoryBridgeEntry& out_evicted ) noexcept
{
    if ( count_ == 0u )
    {
        return false;
    }
    uint32_t victim_slot = kMemoryBridgeInvalidSlot;
    uint64_t min_seq = 0uLL;
    for ( size_t i = 0u; i < kMemoryBridgeCapacity; ++i )
    {
        if ( !entries_[i].occupied )
        {
            continue;
        }
        if ( victim_slot == kMemoryBridgeInvalidSlot || access_seq_[i] < min_seq )
        {
            victim_slot = static_cast<uint32_t>( i );
            min_seq = access_seq_[i];
        }
    }
    if ( victim_slot == kMemoryBridgeInvalidSlot )
    {
        return false;
    }
    const MemoryBridgeEntry victim = entries_[victim_slot];
    erase_t0_index( victim.tier0_key );
    erase_t1_index( victim.tier1_attr_id );
    erase_rowid_index( victim.sqlite_rowid );
    entries_[victim_slot] = MemoryBridgeEntry {};
    access_seq_[victim_slot] = 0uLL;
    --count_;
    ++evict_count_;
    out_evicted = victim;
    return true;
}

Status MemoryIndexBridge::insert_or_evict( const MemoryBridgeEntry& entry,
                                           MemoryBridgeEntry& out_evicted,
                                           bool& out_did_evict ) noexcept
{
    out_did_evict = false;
    if ( !validate_entry( entry ) )
    {
        return make_status( Errc::Invalid, "memory_bridge_insert_invalid" );
    }
    const bool dup = find_slot_by_t0( entry.tier0_key ) != kMemoryBridgeInvalidSlot ||
                     find_slot_by_t1( entry.tier1_attr_id ) != kMemoryBridgeInvalidSlot ||
                     find_slot_by_rowid( entry.sqlite_rowid ) != kMemoryBridgeInvalidSlot;
    if ( dup )
    {
        return make_status( Errc::Invalid, "memory_bridge_duplicate_key" );
    }
    if ( count_ >= kMemoryBridgeCapacity )
    {
        MemoryBridgeEntry evicted {};
        if ( !evict_oldest( evicted ) )
        {
            return make_status( Errc::NoMemory, "memory_bridge_evict_failed" );
        }
        out_evicted = evicted;
        out_did_evict = true;
    }
    return insert( entry );
}

Status MemoryIndexBridge::find_by_tier0_key( const uint64_t tier0_key, MemoryBridgeEntry& out_entry ) const noexcept
{
    if ( tier0_key == 0u )
    {
        return make_status( Errc::Invalid, "memory_bridge_zero_t0_key" );
    }
    const uint32_t slot = find_slot_by_t0( tier0_key );
    if ( slot == kMemoryBridgeInvalidSlot )
    {
        return make_status( Errc::Absent, "memory_bridge_t0_absent" );
    }
    out_entry = entries_[slot];
    return Status {};
}

Status MemoryIndexBridge::find_trusted_by_tier0_key( const uint64_t tier0_key, MemoryBridgeEntry& out_entry ) const noexcept
{
    if ( tier0_key == 0u )
    {
        return make_status( Errc::Invalid, "memory_bridge_zero_t0_key" );
    }
    const uint32_t slot = find_slot_by_t0( tier0_key );
    if ( slot == kMemoryBridgeInvalidSlot )
    {
        return make_status( Errc::Absent, "memory_bridge_t0_absent" );
    }
    const MemoryBridgeEntry& rec = entries_[slot];
    if ( rec.quarantined || rec.source_trust == kMemoryTrustUntrustedWeb )
    {
        return make_status( Errc::Absent, "memory_bridge_quarantined" );
    }
    out_entry = rec;
    return Status {};
}

Status MemoryIndexBridge::find_trusted_by_tier0_key_for_modality( const uint64_t tier0_key,
                                                                   const uint8_t required_modality,
                                                                   MemoryBridgeEntry& out_entry ) const noexcept
{
    if ( required_modality > kMemoryModalityFused )
    {
        return make_status( Errc::Invalid, "memory_bridge_invalid_modality" );
    }
    MemoryBridgeEntry rec {};
    if ( const Status st = find_trusted_by_tier0_key( tier0_key, rec ); !st.ok() )
    {
        return st;
    }
    if ( rec.context_modality != required_modality )
    {
        return make_status( Errc::Absent, "memory_bridge_modality_mismatch" );
    }
    out_entry = rec;
    return Status {};
}

Status MemoryIndexBridge::find_by_tier1_attr( const uint32_t tier1_attr_id, MemoryBridgeEntry& out_entry ) const noexcept
{
    if ( tier1_attr_id > kMemoryBridgeMaxTier1AttrId )
    {
        return make_status( Errc::Invalid, "memory_bridge_invalid_t1_attr" );
    }
    const uint32_t slot = find_slot_by_t1( tier1_attr_id );
    if ( slot == kMemoryBridgeInvalidSlot )
    {
        return make_status( Errc::Absent, "memory_bridge_t1_absent" );
    }
    out_entry = entries_[slot];
    return Status {};
}

Status MemoryIndexBridge::find_by_rowid( const int64_t sqlite_rowid, MemoryBridgeEntry& out_entry ) const noexcept
{
    if ( sqlite_rowid <= 0 )
    {
        return make_status( Errc::Invalid, "memory_bridge_invalid_rowid" );
    }
    const uint32_t slot = find_slot_by_rowid( sqlite_rowid );
    if ( slot == kMemoryBridgeInvalidSlot )
    {
        return make_status( Errc::Absent, "memory_bridge_rowid_absent" );
    }
    out_entry = entries_[slot];
    return Status {};
}

Status MemoryIndexBridge::erase_by_tier0_key( const uint64_t tier0_key ) noexcept
{
    if ( tier0_key == 0u )
    {
        return make_status( Errc::Invalid, "memory_bridge_zero_t0_key" );
    }
    const uint32_t slot = find_slot_by_t0( tier0_key );
    if ( slot == kMemoryBridgeInvalidSlot )
    {
        return make_status( Errc::Absent, "memory_bridge_t0_absent" );
    }
    const uint32_t attr_id = entries_[slot].tier1_attr_id;
    const int64_t rowid = entries_[slot].sqlite_rowid;
    erase_t0_index( tier0_key );
    erase_t1_index( attr_id );
    erase_rowid_index( rowid );
    entries_[slot] = MemoryBridgeEntry {};
    access_seq_[slot] = 0uLL;
    --count_;
    return Status {};
}

bool MemoryIndexBridge::has_unremapped_live_collision( const Tier1RemapPair* const pairs,
                                                       const size_t count ) const noexcept
{
    for ( size_t i = 0u; i < count; ++i )
    {
        const uint32_t new_id = pairs[i].new_attr_id;
        if ( find_slot_by_t1( new_id ) != kMemoryBridgeInvalidSlot &&
             !is_remapped_old_attr( pairs, count, new_id ) )
        {
            return true;
        }
    }
    return false;
}

void MemoryIndexBridge::remap_tier1_attr( const Tier1RemapPair* const pairs, const size_t count ) noexcept
{
    std::array<uint16_t, kMemoryBridgeCapacity> matched_slots {};
    std::array<uint32_t, kMemoryBridgeCapacity> matched_new_ids {};
    size_t matched_count = 0u;

    for ( size_t i = 0u; i < count; ++i )
    {
        const uint32_t slot = find_slot_by_t1( pairs[i].old_attr_id );
        if ( slot != kMemoryBridgeInvalidSlot )
        {
            matched_slots[matched_count] = static_cast<uint16_t>( slot );
            matched_new_ids[matched_count] = pairs[i].new_attr_id;
            ++matched_count;
            erase_t1_index( pairs[i].old_attr_id );
        }
    }
    for ( size_t i = 0u; i < matched_count; ++i )
    {
        entries_[matched_slots[i]].tier1_attr_id = matched_new_ids[i];
    }
    for ( size_t i = 0u; i < matched_count; ++i )
    {
        insert_t1_index( matched_new_ids[i], matched_slots[i] );
    }
}

Status MemoryIndexBridge::stage_tier1_remap( const Tier1RemapPair* const pairs,
                                             const size_t count,
                                             const uint64_t target_bion_gen_id,
                                             const double jaccard_score,
                                             const bool sleep_gate_passed ) noexcept
{
    discard_tier1_remap();
    if ( !sleep_gate_passed || target_bion_gen_id == 0uLL )
    {
        return make_status( Errc::Invalid, "memory_bridge_remap_gate_or_gen_invalid" );
    }
    if ( !std::isfinite( jaccard_score ) || jaccard_score < kMemoryBridgeMinJaccard || jaccard_score > 1.0 )
    {
        return make_status( Errc::Invalid, "memory_bridge_remap_jaccard_below_threshold" );
    }
    if ( pairs == nullptr || count == 0u || count > kMemoryBridgeCapacity )
    {
        return make_status( Errc::Invalid, "memory_bridge_remap_pairs_invalid" );
    }
    if ( !validate_remap_pairs( pairs, count ) )
    {
        return make_status( Errc::Invalid, "memory_bridge_remap_pair_duplicate_or_range" );
    }
    if ( has_unremapped_live_collision( pairs, count ) )
    {
        return make_status( Errc::Invalid, "memory_bridge_remap_live_collision" );
    }
    std::copy_n( pairs, count, stage_.pairs.data() );
    stage_.count = count;
    stage_.target_bion_gen_id = target_bion_gen_id;
    stage_.jaccard_score = jaccard_score;
    stage_.active = true;
    return Status {};
}

Status MemoryIndexBridge::commit_tier1_remap( const uint64_t committed_bion_gen_id,
                                              const bool bion_ab_flipped,
                                              bool& out_notify_voice ) noexcept
{
    out_notify_voice = false;
    if ( !stage_.active || !bion_ab_flipped )
    {
        return make_status( Errc::Invalid, "memory_bridge_remap_commit_precondition" );
    }
    if ( committed_bion_gen_id == 0uLL || committed_bion_gen_id != stage_.target_bion_gen_id )
    {
        return make_status( Errc::Invalid, "memory_bridge_remap_gen_mismatch" );
    }
    if ( has_unremapped_live_collision( stage_.pairs.data(), stage_.count ) )
    {
        return make_status( Errc::Invalid, "memory_bridge_remap_commit_collision" );
    }
    remap_tier1_attr( stage_.pairs.data(), stage_.count );
    last_committed_bion_gen_id_ = committed_bion_gen_id;
    discard_tier1_remap();
    out_notify_voice = true;
    return Status {};
}

void MemoryIndexBridge::discard_tier1_remap() noexcept
{
    stage_ = Tier1RemapStage {};
}

size_t MemoryIndexBridge::collect_live_tier1_attrs( Tier1RemapPair* const out_pairs,
                                                    const size_t max_pairs ) const noexcept
{
    if ( out_pairs == nullptr || max_pairs == 0u || count_ == 0u )
        return 0u;
    size_t written = 0u;
    for ( size_t i = 0u; i < kMemoryBridgeCapacity && written < max_pairs; ++i )
    {
        const MemoryBridgeEntry& entry = entries_[i];
        if ( !entry.occupied || entry.tier1_attr_id == 0u )
            continue;
        const bool already_seen = std::any_of(
            out_pairs,
            out_pairs + written,
            [attr_id = entry.tier1_attr_id]( const Tier1RemapPair& pair ) noexcept { return pair.old_attr_id == attr_id; } );
        if ( already_seen )
            continue;
        out_pairs[written].old_attr_id = entry.tier1_attr_id;
        out_pairs[written].new_attr_id = entry.tier1_attr_id;
        ++written;
    }
    return written;
}

} // namespace light_ai::app
