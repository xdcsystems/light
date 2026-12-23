// SPDX-License-Identifier: MIT
// tests/test_memory_bridge_reindex_waf.cpp
// PR-W7-05b unit tests: MemoryIndexBridge deterministic LRU eviction/refill, Risk #23 2-phase
// post-sleep re-index & cycle-safe remap_tier1_attr, versioned IPC remap mailbox + resync,
// and BionSidecarStore full-sweep prohibition + daily NVMe WAF caps.

#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "app/memory_index_bridge.hpp"
#include "biocore/bion_sidecar_store.hpp"
#include "check.hpp"
#include "core/ipc_contracts.hpp"
#include "suites.hpp"
#include "sys/core_ipc_shm.hpp"

namespace
{
    using light_ai::app::kMemoryBridgeCapacity;
    using light_ai::app::kMemoryBridgeMaxTier1AttrId;
    using light_ai::app::MemoryBridgeEntry;
    using light_ai::app::MemoryIndexBridge;
    using light_ai::app::Tier1RemapPair;

    MemoryBridgeEntry make_entry( const uint64_t t0_key, const uint32_t t1_attr, const int64_t rowid ) noexcept
    {
        MemoryBridgeEntry e {};
        e.tier0_key = t0_key;
        e.tier1_attr_id = t1_attr;
        e.sqlite_rowid = rowid;
        e.source_trust = 1u;
        return e;
    }

    void check_entry_all_indices( TestRun& t,
                                  const MemoryIndexBridge& bridge,
                                  const uint64_t t0_key,
                                  const uint32_t expected_t1,
                                  const int64_t expected_rowid )
    {
        MemoryBridgeEntry by_t0 {};
        MemoryBridgeEntry by_t1 {};
        MemoryBridgeEntry by_row {};
        CHECK( t, bridge.find_by_tier0_key( t0_key, by_t0 ).ok() );
        CHECK_EQ( t, by_t0.tier1_attr_id, expected_t1 );
        CHECK_EQ( t, by_t0.sqlite_rowid, expected_rowid );
        CHECK( t, bridge.find_by_tier1_attr( expected_t1, by_t1 ).ok() );
        CHECK_EQ( t, by_t1.tier0_key, t0_key );
        CHECK_EQ( t, by_t1.sqlite_rowid, expected_rowid );
        CHECK( t, bridge.find_by_rowid( expected_rowid, by_row ).ok() );
        CHECK_EQ( t, by_row.tier0_key, t0_key );
        CHECK_EQ( t, by_row.tier1_attr_id, expected_t1 );
    }

    void test_bridge_lru_eviction_and_refill( TestRun& t )
    {
        MemoryIndexBridge bridge {};
        MemoryBridgeEntry sentinel_evicted = make_entry( 0xBEEFuLL, 77u, 88 );
        CHECK( t, !bridge.evict_oldest( sentinel_evicted ) );
        CHECK_EQ( t, sentinel_evicted.tier0_key, 0xBEEFuLL );

        for ( size_t i = 0u; i < kMemoryBridgeCapacity; ++i )
        {
            const MemoryBridgeEntry e = make_entry(
                static_cast<uint64_t>( i + 1u ),
                static_cast<uint32_t>( i + 10u ),
                static_cast<int64_t>( i + 100u ) );
            CHECK( t, bridge.insert( e ).ok() );
        }
        CHECK_EQ( t, bridge.size(), kMemoryBridgeCapacity );
        CHECK_EQ( t, bridge.evict_count(), 0uLL );

        // Refresh oldest entry (key 1) so key 2 becomes the oldest live slot.
        CHECK( t, !bridge.touch_tier0_key( 0uLL ) );
        CHECK( t, !bridge.touch_tier0_key( 999999uLL ) );
        CHECK( t, bridge.touch_tier0_key( 1uLL ) );

        // Duplicate or invalid insert_or_evict MUST NOT evict anything.
        bool did_evict = true;
        const MemoryBridgeEntry invalid_e = make_entry( 0uLL, 50000u, 50000 );
        const MemoryBridgeEntry dup_t0 = make_entry( 1uLL, 50001u, 50001 );
        const MemoryBridgeEntry dup_t1 = make_entry( 50002uLL, 10u, 50002 );
        const MemoryBridgeEntry dup_row = make_entry( 50003uLL, 50003u, 100 );
        CHECK_EQ( t, bridge.insert_or_evict( invalid_e, sentinel_evicted, did_evict ).code(), Errc::Invalid );
        CHECK( t, !did_evict );
        CHECK_EQ( t, bridge.insert_or_evict( dup_t0, sentinel_evicted, did_evict ).code(), Errc::Invalid );
        CHECK( t, !did_evict );
        CHECK_EQ( t, bridge.insert_or_evict( dup_t1, sentinel_evicted, did_evict ).code(), Errc::Invalid );
        CHECK( t, !did_evict );
        CHECK_EQ( t, bridge.insert_or_evict( dup_row, sentinel_evicted, did_evict ).code(), Errc::Invalid );
        CHECK( t, !did_evict );
        CHECK_EQ( t, bridge.evict_count(), 0uLL );
        CHECK_EQ( t, sentinel_evicted.tier0_key, 0xBEEFuLL );

        // Valid insert_or_evict on full bridge evicts key 2 (since key 1 was touched).
        const MemoryBridgeEntry fresh = make_entry( 9001uLL, 60001u, 90001 );
        MemoryBridgeEntry evicted {};
        CHECK( t, bridge.insert_or_evict( fresh, evicted, did_evict ).ok() );
        CHECK( t, did_evict );
        CHECK_EQ( t, evicted.tier0_key, 2uLL );
        CHECK_EQ( t, evicted.tier1_attr_id, 11u );
        CHECK_EQ( t, evicted.sqlite_rowid, static_cast<int64_t>( 101 ) );
        CHECK_EQ( t, bridge.evict_count(), 1uLL );
        CHECK_EQ( t, bridge.size(), kMemoryBridgeCapacity );

        MemoryBridgeEntry probe {};
        CHECK_EQ( t, bridge.find_by_tier0_key( 2uLL, probe ).code(), Errc::Absent );
        CHECK_EQ( t, bridge.find_by_tier1_attr( 11u, probe ).code(), Errc::Absent );
        CHECK_EQ( t, bridge.find_by_rowid( 101, probe ).code(), Errc::Absent );
        check_entry_all_indices( t, bridge, 1uLL, 10u, 100 );
        check_entry_all_indices( t, bridge, 9001uLL, 60001u, 90001 );

        bridge.clear();
        CHECK_EQ( t, bridge.size(), 0u );
        CHECK_EQ( t, bridge.evict_count(), 0uLL );
    }

    void test_bridge_2phase_swap_and_cycle( TestRun& t )
    {
        MemoryIndexBridge bridge {};
        CHECK( t, bridge.insert( make_entry( 101uLL, 10u, 1001 ) ).ok() );
        CHECK( t, bridge.insert( make_entry( 102uLL, 20u, 1002 ) ).ok() );
        CHECK( t, bridge.insert( make_entry( 103uLL, 30u, 1003 ) ).ok() );
        CHECK( t, bridge.insert( make_entry( 104uLL, 40u, 1004 ) ).ok() );
        CHECK( t, bridge.insert( make_entry( 105uLL, 50u, 1005 ) ).ok() );

        // 2-cycle swap: 10 <-> 20.
        const std::array<Tier1RemapPair, 2> swap_pairs = { { { 10u, 20u }, { 20u, 10u } } };
        CHECK( t, bridge.stage_tier1_remap( swap_pairs.data(), swap_pairs.size(), 7uLL, 0.97, true ).ok() );
        bool notify_voice = false;
        CHECK( t, bridge.commit_tier1_remap( 7uLL, true, notify_voice ).ok() );
        CHECK( t, notify_voice );
        CHECK_EQ( t, bridge.last_committed_bion_gen_id(), 7uLL );

        check_entry_all_indices( t, bridge, 101uLL, 20u, 1001 );
        check_entry_all_indices( t, bridge, 102uLL, 10u, 1002 );
        check_entry_all_indices( t, bridge, 103uLL, 30u, 1003 );
        check_entry_all_indices( t, bridge, 104uLL, 40u, 1004 );
        check_entry_all_indices( t, bridge, 105uLL, 50u, 1005 );

        // 3-cycle: 30 -> 40 -> 50 -> 30.
        const std::array<Tier1RemapPair, 3> cycle_pairs = { { { 30u, 40u }, { 40u, 50u }, { 50u, 30u } } };
        CHECK( t, bridge.stage_tier1_remap( cycle_pairs.data(), cycle_pairs.size(), 8uLL, 0.95, true ).ok() );
        notify_voice = false;
        CHECK( t, bridge.commit_tier1_remap( 8uLL, true, notify_voice ).ok() );
        CHECK( t, notify_voice );
        CHECK_EQ( t, bridge.last_committed_bion_gen_id(), 8uLL );

        check_entry_all_indices( t, bridge, 101uLL, 20u, 1001 );
        check_entry_all_indices( t, bridge, 102uLL, 10u, 1002 );
        check_entry_all_indices( t, bridge, 103uLL, 40u, 1003 );
        check_entry_all_indices( t, bridge, 104uLL, 50u, 1004 );
        check_entry_all_indices( t, bridge, 105uLL, 30u, 1005 );

        // Re-committing after stage was cleared must fail with out_notify_voice == false.
        notify_voice = true;
        CHECK_EQ( t, bridge.commit_tier1_remap( 8uLL, true, notify_voice ).code(), Errc::Invalid );
        CHECK( t, !notify_voice );
    }

    void test_bridge_remap_gates_and_rollback( TestRun& t )
    {
        MemoryIndexBridge bridge {};
        CHECK( t, bridge.insert( make_entry( 201uLL, 10u, 2001 ) ).ok() );
        CHECK( t, bridge.insert( make_entry( 202uLL, 20u, 2002 ) ).ok() );
        CHECK( t, bridge.insert( make_entry( 203uLL, 30u, 2003 ) ).ok() );

        const std::array<Tier1RemapPair, 1> ok_pair = { { { 10u, 100u } } };
        const std::array<Tier1RemapPair, 1> collide_pair = { { { 10u, 20u } } };
        const std::array<Tier1RemapPair, 2> dup_old = { { { 10u, 100u }, { 10u, 101u } } };
        const std::array<Tier1RemapPair, 2> dup_new = { { { 10u, 100u }, { 30u, 100u } } };
        const std::array<Tier1RemapPair, 1> bad_range = { { { 10u, kMemoryBridgeMaxTier1AttrId + 1u } } };

        // Phase 1 rejections: sleep gate, low jaccard, NaN jaccard, bad gen/count/pairs, collisions.
        CHECK_EQ( t, bridge.stage_tier1_remap( ok_pair.data(), 1u, 12uLL, 0.99, false ).code(), Errc::Invalid );
        CHECK_EQ( t, bridge.stage_tier1_remap( ok_pair.data(), 1u, 12uLL, 0.949, true ).code(), Errc::Invalid );
        CHECK_EQ( t,
                  bridge.stage_tier1_remap( ok_pair.data(), 1u, 12uLL,
                                            std::numeric_limits<double>::quiet_NaN(), true ).code(),
                  Errc::Invalid );
        CHECK_EQ( t, bridge.stage_tier1_remap( ok_pair.data(), 1u, 0uLL, 0.99, true ).code(), Errc::Invalid );
        CHECK_EQ( t, bridge.stage_tier1_remap( nullptr, 1u, 12uLL, 0.99, true ).code(), Errc::Invalid );
        CHECK_EQ( t, bridge.stage_tier1_remap( ok_pair.data(), 0u, 12uLL, 0.99, true ).code(), Errc::Invalid );
        CHECK_EQ( t,
                  bridge.stage_tier1_remap( ok_pair.data(), kMemoryBridgeCapacity + 1u, 12uLL, 0.99, true ).code(),
                  Errc::Invalid );
        CHECK_EQ( t, bridge.stage_tier1_remap( dup_old.data(), 2u, 12uLL, 0.99, true ).code(), Errc::Invalid );
        CHECK_EQ( t, bridge.stage_tier1_remap( dup_new.data(), 2u, 12uLL, 0.99, true ).code(), Errc::Invalid );
        CHECK_EQ( t, bridge.stage_tier1_remap( bad_range.data(), 1u, 12uLL, 0.99, true ).code(), Errc::Invalid );
        CHECK_EQ( t, bridge.stage_tier1_remap( collide_pair.data(), 1u, 12uLL, 0.99, true ).code(), Errc::Invalid );

        // Failed Phase 1 discards any previous valid stage so stale stage cannot commit later.
        CHECK( t, bridge.stage_tier1_remap( ok_pair.data(), 1u, 12uLL, 0.98, true ).ok() );
        CHECK_EQ( t, bridge.stage_tier1_remap( ok_pair.data(), 1u, 12uLL, 0.80, true ).code(), Errc::Invalid );
        bool notify_voice = true;
        CHECK_EQ( t, bridge.commit_tier1_remap( 12uLL, true, notify_voice ).code(), Errc::Invalid );
        CHECK( t, !notify_voice );

        // Phase 2 rejections: bion_ab_flipped == false, mismatched gen_id, and late live collision.
        CHECK( t, bridge.stage_tier1_remap( ok_pair.data(), 1u, 12uLL, 0.98, true ).ok() );
        notify_voice = true;
        CHECK_EQ( t, bridge.commit_tier1_remap( 12uLL, false, notify_voice ).code(), Errc::Invalid );
        CHECK( t, !notify_voice );
        notify_voice = true;
        CHECK_EQ( t, bridge.commit_tier1_remap( 13uLL, true, notify_voice ).code(), Errc::Invalid );
        CHECK( t, !notify_voice );
        CHECK( t, bridge.insert( make_entry( 204uLL, 100u, 2004 ) ).ok() );
        notify_voice = true;
        CHECK_EQ( t, bridge.commit_tier1_remap( 12uLL, true, notify_voice ).code(), Errc::Invalid );
        CHECK( t, !notify_voice );

        // Live state must remain completely untouched after every rejection.
        CHECK_EQ( t, bridge.last_committed_bion_gen_id(), 0uLL );
        check_entry_all_indices( t, bridge, 201uLL, 10u, 2001 );
        check_entry_all_indices( t, bridge, 202uLL, 20u, 2002 );
        check_entry_all_indices( t, bridge, 203uLL, 30u, 2003 );
        check_entry_all_indices( t, bridge, 204uLL, 100u, 2004 );

        bridge.discard_tier1_remap();
        CHECK_EQ( t, bridge.commit_tier1_remap( 12uLL, true, notify_voice ).code(), Errc::Invalid );
    }

    void test_ipc_remap_mailbox_and_resync( TestRun& t )
    {
        const std::string shm_name = "/light_ai_remap_mbx_" + std::to_string( ::getpid() );
        light_ai::sys::CoreIpcShmHost host {};
        light_ai::sys::CoreIpcShmClient client {};
        CHECK( t, host.open( shm_name, false ).ok() );
        CHECK( t, client.try_attach( shm_name ) );
        CHECK( t, !host.needs_remap_resync() );

        const std::array<ipc::MemoryRemapEntry, 2> batch_a = { { { 10u, 20u }, { 20u, 10u } } };
        CHECK_EQ( t, host.publish_remap_batch( 1000uLL, 0uLL, batch_a.data(), 2u ).code(), Errc::Invalid );
        CHECK_EQ( t,
                  host.publish_remap_batch( 1000uLL, 10uLL, batch_a.data(), ipc::kMemoryRemapMaxEntries + 1u ).code(),
                  Errc::Invalid );
        CHECK_EQ( t, host.publish_remap_batch( 1000uLL, 10uLL, nullptr, 1u ).code(), Errc::Invalid );

        CHECK( t, host.publish_remap_batch( 1000uLL, 10uLL, batch_a.data(), 2u ).ok() );
        CHECK( t, host.needs_remap_resync() );

        ipc::MemoryRemapMailbox polled {};
        bool resync_needed = false;
        CHECK( t, client.try_poll_remap_batch( polled, resync_needed ) );
        CHECK( t, resync_needed );
        CHECK_EQ( t, polled.bion_generation_id, 10uLL );
        CHECK_EQ( t, polled.entry_count, 2u );
        CHECK_EQ( t, polled.entries[0].old_attr_id, 10u );
        CHECK_EQ( t, polled.entries[0].new_attr_id, 20u );

        // Duplicate/stale batch is idempotently ignored without mutating out_batch.
        ipc::MemoryRemapMailbox sentinel {};
        sentinel.bion_generation_id = 0xCAFEuLL;
        CHECK( t, !client.try_poll_remap_batch( sentinel, resync_needed ) );
        CHECK( t, !resync_needed );
        CHECK_EQ( t, sentinel.bion_generation_id, 0xCAFEuLL );

        // Ack clears needs_remap_resync on host.
        CHECK( t, client.ack_remap_batch( 2000uLL, 10uLL, 0u ).ok() );
        uint64_t ack_gen = 0uLL;
        uint64_t ack_epoch = 0uLL;
        host.read_remap_ack( ack_gen, ack_epoch );
        CHECK_EQ( t, ack_gen, 10uLL );
        CHECK_EQ( t, ack_epoch, 1uLL );
        CHECK( t, !host.needs_remap_resync() );

        // Corrupt CRC in SHM mailbox (keep words[0] even): client fails closed without mutating out_batch.
        host.shm()->memory_remap_box.words[10] ^= 0x12345678u;
        CHECK( t, !client.try_poll_remap_batch( sentinel, resync_needed ) );
        CHECK( t, !resync_needed );
        CHECK_EQ( t, sentinel.bion_generation_id, 0xCAFEuLL );

        // Publish next generation on same epoch -> resync_needed == false.
        const std::array<ipc::MemoryRemapEntry, 1> batch_b = { { { 30u, 40u } } };
        CHECK( t, host.publish_remap_batch( 3000uLL, 11uLL, batch_b.data(), 1u ).ok() );
        CHECK( t, host.needs_remap_resync() );
        CHECK( t, client.try_poll_remap_batch( polled, resync_needed ) );
        CHECK( t, !resync_needed );
        CHECK_EQ( t, polled.bion_generation_id, 11uLL );
        CHECK( t, client.ack_remap_batch( 3100uLL, 11uLL, 0u ).ok() );
        CHECK( t, !host.needs_remap_resync() );

        // Core epoch bump + simulated light-ai-voice restart (new CoreIpcShmClient attach) triggers resync.
        host.close();
        CHECK( t, host.open( shm_name, true ).ok() );
        CHECK( t, host.needs_remap_resync() );
        CHECK( t, host.publish_remap_batch( 4000uLL, 11uLL, batch_b.data(), 1u ).ok() );
        CHECK( t, client.try_poll_remap_batch( polled, resync_needed ) );
        CHECK( t, resync_needed );
        CHECK_EQ( t, polled.core_epoch, 2uLL );
        CHECK( t, client.ack_remap_batch( 4100uLL, 11uLL, 0u ).ok() );
        CHECK( t, !host.needs_remap_resync() );

        light_ai::sys::CoreIpcShmClient restarted_voice {};
        CHECK( t, restarted_voice.try_attach( shm_name ) );
        CHECK( t, host.needs_remap_resync() );
        ipc::MemoryRemapMailbox resync_batch {};
        bool voice_resync = false;
        CHECK( t, restarted_voice.try_poll_remap_batch( resync_batch, voice_resync ) );
        CHECK( t, voice_resync );
        CHECK_EQ( t, resync_batch.bion_generation_id, 11uLL );
        CHECK( t, restarted_voice.ack_remap_batch( 4200uLL, 11uLL, 0u ).ok() );
        CHECK( t, !host.needs_remap_resync() );

        restarted_voice.detach();
        client.detach();
        host.close();
    }

    void test_sidecar_full_sweep_ban_and_cycle_caps( TestRun& t )
    {
        namespace fs = std::filesystem;
        const std::string base = "/tmp/light_ai_test_w7_05b_cycle_" + std::to_string( ::getpid() );
        const std::string nvme_dir = base + "/nvme";
        const std::string emmc_dir = base + "/emmc";
        std::error_code ec;
        fs::remove_all( base, ec );
        CHECK( t, fs::create_directories( nvme_dir, ec ) );
        CHECK( t, fs::create_directories( emmc_dir, ec ) );

        // Fail-closed init validation: zero caps and unapproved full-sweep cycle cap rejected.
        biocore::BionSidecarStore store {};
        biocore::BionSidecarStoreConfig bad_zero { nvme_dir, emmc_dir, 4096u };
        bad_zero.max_dirty_shards_per_cycle = 0u;
        CHECK_EQ( t, store.init( bad_zero ).code(), Errc::Invalid );
        bad_zero.max_dirty_shards_per_cycle = 4u;
        bad_zero.waf_multiplier = 0u;
        CHECK_EQ( t, store.init( bad_zero ).code(), Errc::Invalid );

        biocore::BionSidecarStoreConfig full_sweep_cfg { nvme_dir, emmc_dir, 4096u };
        full_sweep_cfg.max_dirty_shards_per_cycle = bion::kSidecarMaxShards;
        full_sweep_cfg.allow_cold_reinit_full_sweep = false;
        CHECK_EQ( t, store.init( full_sweep_cfg ).code(), Errc::Invalid );
        full_sweep_cfg.allow_cold_reinit_full_sweep = true;
        CHECK( t, store.init( full_sweep_cfg ).ok() );

        // Normal cycle cap = 2, daily shard cap = 4.
        biocore::BionSidecarStoreConfig cfg { nvme_dir, emmc_dir, 4096u };
        cfg.max_dirty_shards_per_cycle = 2u;
        cfg.max_dirty_shards_per_day = 4u;
        CHECK( t, store.init( cfg ).ok() );

        const std::vector<uint8_t> payload( 128u, uint8_t { 0x3Cu } );
        bion::SidecarShardEntry entry {};
        CHECK( t, store.write_dirty_shard_atomic( 0u, 0u, 600u, 1uLL, payload.data(), 128u, entry ).ok() );
        CHECK( t, store.write_dirty_shard_atomic( 1u, 0u, 600u, 1uLL, payload.data(), 128u, entry ).ok() );
        CHECK_EQ( t, store.cycle_dirty_shards(), 2u );
        CHECK_EQ( t, store.daily_dirty_shards(), 2u );

        // 3rd dirty shard in same cycle rejected fail-closed with Errc::Invalid and zero mutation.
        bion::SidecarShardEntry untouched {};
        untouched.shard_id = 999u;
        CHECK_EQ( t, store.write_dirty_shard_atomic( 2u, 0u, 600u, 1uLL, payload.data(), 128u, untouched ).code(),
                  Errc::Invalid );
        CHECK_EQ( t, untouched.shard_id, 999u );
        CHECK_EQ( t, store.cycle_dirty_shards(), 2u );
        CHECK_EQ( t, store.daily_dirty_shards(), 2u );

        // begin_flush_cycle resets cycle counter only; daily cap still enforced at 4.
        store.begin_flush_cycle();
        CHECK_EQ( t, store.cycle_dirty_shards(), 0u );
        CHECK_EQ( t, store.daily_dirty_shards(), 2u );
        CHECK( t, store.write_dirty_shard_atomic( 2u, 0u, 600u, 2uLL, payload.data(), 128u, entry ).ok() );
        CHECK( t, store.write_dirty_shard_atomic( 3u, 0u, 600u, 2uLL, payload.data(), 128u, entry ).ok() );
        store.begin_flush_cycle();
        CHECK_EQ( t, store.write_dirty_shard_atomic( 4u, 0u, 600u, 3uLL, payload.data(), 128u, untouched ).code(),
                  Errc::NoMemory );
        CHECK_EQ( t, store.daily_dirty_shards(), 4u );

        // Explicit cold_reinit_mode bypasses normal cycle/daily shard caps.
        store.set_cold_reinit_mode( true );
        CHECK( t, store.cold_reinit_mode() );
        CHECK( t, store.write_dirty_shard_atomic( 4u, 0u, 600u, 3uLL, payload.data(), 128u, entry ).ok() );
        CHECK_EQ( t, store.daily_dirty_shards(), 5u );
        store.set_cold_reinit_mode( false );
        CHECK( t, !store.cold_reinit_mode() );

        fs::remove_all( base, ec );
    }

    void test_sidecar_daily_logical_and_physical_waf_caps( TestRun& t )
    {
        namespace fs = std::filesystem;
        const std::string base = "/tmp/light_ai_test_w7_05b_waf_" + std::to_string( ::getpid() );
        const std::string nvme_dir = base + "/nvme";
        const std::string emmc_dir = base + "/emmc";
        std::error_code ec;
        fs::remove_all( base, ec );
        CHECK( t, fs::create_directories( nvme_dir, ec ) );
        CHECK( t, fs::create_directories( emmc_dir, ec ) );

        biocore::BionSidecarStore store {};
        const biocore::BionSidecarStoreConfig cfg { nvme_dir, emmc_dir, 4096u };
        CHECK( t, store.init( cfg ).ok() );

        // Daily 37 MiB logical delta cap: fail-closed with Errc::NoMemory and zero counter mutation.
        const uint64_t near_logical = biocore::kDefaultMaxDailyLogicalDeltaBytes - 512uLL;
        CHECK( t, store.record_external_nvme_write( near_logical, 0uLL ).ok() );
        CHECK_EQ( t, store.daily_logical_delta_bytes(), near_logical );

        const std::vector<uint8_t> big_payload( 1024u, uint8_t { 0x5Au } );
        const std::vector<uint8_t> fit_payload( 512u, uint8_t { 0x5Au } );
        bion::SidecarShardEntry entry {};
        CHECK_EQ( t, store.write_dirty_shard_atomic( 0u, 0u, 600u, 1uLL, big_payload.data(), 1024u, entry ).code(),
                  Errc::NoMemory );
        CHECK_EQ( t, store.daily_logical_delta_bytes(), near_logical );
        CHECK_EQ( t, store.daily_dirty_shards(), 0u );

        CHECK( t, store.write_dirty_shard_atomic( 0u, 0u, 600u, 1uLL, fit_payload.data(), 512u, entry ).ok() );
        CHECK_EQ( t, store.daily_logical_delta_bytes(), biocore::kDefaultMaxDailyLogicalDeltaBytes );
        CHECK_EQ( t, store.daily_physical_waf_bytes(), 512uLL * static_cast<uint64_t>( biocore::kDefaultWafMultiplier ) );

        // reset_daily_waf_budget clears both daily and cycle counters.
        store.reset_daily_waf_budget();
        CHECK_EQ( t, store.cycle_dirty_shards(), 0u );
        CHECK_EQ( t, store.daily_dirty_shards(), 0u );
        CHECK_EQ( t, store.daily_logical_delta_bytes(), 0uLL );
        CHECK_EQ( t, store.daily_physical_waf_bytes(), 0uLL );

        // Combined 5 GiB NVMe physical WAF cap (including record_external_nvme_write).
        const uint64_t near_phys = biocore::kDefaultMaxDailyPhysicalWafBytes - 4096uLL;
        CHECK( t, store.record_external_nvme_write( 0uLL, near_phys ).ok() );
        CHECK_EQ( t, store.record_external_nvme_write( 0uLL, 4097uLL ).code(), Errc::NoMemory );
        CHECK_EQ( t, store.daily_physical_waf_bytes(), near_phys );

        // Overflow-safe check on external write.
        CHECK_EQ( t,
                  store.record_external_nvme_write( std::numeric_limits<uint64_t>::max(), 0uLL ).code(),
                  Errc::NoMemory );
        CHECK_EQ( t,
                  store.record_external_nvme_write( 0uLL, std::numeric_limits<uint64_t>::max() ).code(),
                  Errc::NoMemory );
        CHECK_EQ( t, store.daily_physical_waf_bytes(), near_phys );

        // 512 B * 16 = 8192 B physical > 4096 B remaining -> rejected without mutating counters.
        CHECK_EQ( t, store.write_dirty_shard_atomic( 1u, 0u, 600u, 2uLL, fit_payload.data(), 512u, entry ).code(),
                  Errc::NoMemory );
        CHECK_EQ( t, store.daily_physical_waf_bytes(), near_phys );
        CHECK_EQ( t, store.daily_logical_delta_bytes(), 0uLL );

        // 256 B * 16 = 4096 B physical == 4096 B remaining -> succeeds and hits exact 5 GiB cap.
        CHECK( t, store.write_dirty_shard_atomic( 1u, 0u, 600u, 2uLL, fit_payload.data(), 256u, entry ).ok() );
        CHECK_EQ( t, store.daily_physical_waf_bytes(), biocore::kDefaultMaxDailyPhysicalWafBytes );
        CHECK_EQ( t, store.daily_logical_delta_bytes(), 256uLL );

        fs::remove_all( base, ec );
    }
}  // namespace

void test_memory_bridge_reindex_waf( TestRun& t )
{
    test_bridge_lru_eviction_and_refill( t );
    test_bridge_2phase_swap_and_cycle( t );
    test_bridge_remap_gates_and_rollback( t );
    test_ipc_remap_mailbox_and_resync( t );
    test_sidecar_full_sweep_ban_and_cycle_caps( t );
    test_sidecar_daily_logical_and_physical_waf_caps( t );
}
