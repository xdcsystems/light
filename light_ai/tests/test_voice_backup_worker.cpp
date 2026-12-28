// SPDX-License-Identifier: MIT
// tests/test_voice_backup_worker.cpp
// Unit and TSan tests for VoiceBackupWorker (H4: non-RT paired eMMC backup with independent SQLite connection).

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>

#include "audio/voice_daemon_helpers.hpp"
#include "check.hpp"
#include "core/bion_format.hpp"
#include "core/log.hpp"
#include "speech/voice_backup_worker.hpp"
#include "sys/core_ipc_shm.hpp"
#include "suites.hpp"

namespace
{

using light_ai::speech::ContextModality;
using light_ai::speech::EmmcBackupResult;
using light_ai::speech::EpisodicRecord;
using light_ai::speech::SourceTrust;
using light_ai::speech::SqliteConfig;
using light_ai::speech::SqliteWalStore;
using light_ai::speech::VoiceBackupWorker;
using light_ai::speech::VoiceBackupWorkerConfig;
using light_ai::speech::VoiceBackupWorkerStats;

struct SlowRunGate
{
    mutable std::mutex mu;
    std::condition_variable cv;
    bool first_entered = false;
    bool release_first = false;
    uint32_t calls = 0u;
    uint64_t last_gen = 0uLL;
};

std::string sql_file_path( const char* const filename )
{
#ifdef LIGHT_AI_SQL_DIR
    return std::string( LIGHT_AI_SQL_DIR ) + "/" + filename;
#else
    return std::string( "config/sql/" ) + filename;
#endif
}

Status slow_fake_runner( const ipc::CmdConsolidateEpisodes& cmd,
                         const std::string& /*bion_state_dir*/,
                         const std::string& /*emmc_backup_dir*/,
                         const int64_t /*epoch_sec*/,
                         const bool /*enforce_used_limit_75pct*/,
                         SqliteWalStore& /*episodic_store*/,
                         EmmcBackupResult& out_result,
                         void* const user_ctx ) noexcept
{
    if ( user_ctx == nullptr )
    {
        return make_status( Errc::Invalid, "missing_ctx" );
    }
    auto* const gate = static_cast<SlowRunGate*>( user_ctx );
    {
        std::unique_lock<std::mutex> lk( gate->mu );
        ++gate->calls;
        gate->last_gen = cmd.bion_generation_id;
        if ( gate->calls == 1u )
        {
            gate->first_entered = true;
            gate->cv.notify_all();
            gate->cv.wait( lk, [gate]() { return gate->release_first; } );
        }
    }
    out_result.bion_generation_id = cmd.bion_generation_id;
    return Status {};
}

bool wait_for_completed( const VoiceBackupWorker& worker, const uint64_t target, const int timeout_ms )
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds( timeout_ms );
    while ( std::chrono::steady_clock::now() < deadline )
    {
        if ( worker.stats().completed >= target )
        {
            return true;
        }
        std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
    }
    return worker.stats().completed >= target;
}

void test_worker_lifecycle_and_coalescing( TestRun& t )
{
    std::ostringstream out_s;
    std::ostringstream err_s;
    const Log log( out_s, err_s );

    SlowRunGate gate;

    VoiceBackupWorkerConfig cfg {};
    cfg.bion_state_dir = "/tmp/dummy_bion";
    cfg.emmc_backup_dir = "/tmp/dummy_emmc";
    cfg.lower_thread_priority = false;
    cfg.run_fn = &slow_fake_runner;
    cfg.run_ctx = &gate;

    VoiceBackupWorker worker;
    CHECK( t, !worker.running() );
    CHECK( t, worker.start( cfg, log ).ok() );
    CHECK( t, worker.running() );
    CHECK_EQ( t, static_cast<int>( worker.start( cfg, log ).code() ), static_cast<int>( Errc::Busy ) );

    ipc::CmdConsolidateEpisodes cmd {};
    cmd.run_emmc_backup = 1u;
    cmd.bion_generation_id = 1uLL;
    CHECK( t, worker.submit( cmd, 1767225600LL ) );

    {
        std::unique_lock<std::mutex> lk( gate.mu );
        gate.cv.wait( lk, [&gate]() { return gate.first_entered; } );
    }

    // Submit 3 rapid triggers while gen=1 is blocked; caller must not block and worker coalesces to gen=4.
    for ( uint64_t g = 2uLL; g <= 4uLL; ++g )
    {
        cmd.bion_generation_id = g;
        CHECK( t, worker.submit( cmd, 1767225600LL ) );
    }

    {
        const std::unique_lock<std::mutex> lk( gate.mu );
        gate.release_first = true;
        gate.cv.notify_all();
    }

    CHECK( t, wait_for_completed( worker, 2uLL, 3000 ) );
    worker.stop();
    worker.stop();  // Idempotent stop.
    CHECK( t, !worker.running() );

    const VoiceBackupWorkerStats st = worker.stats();
    CHECK_EQ( t, st.submitted, 4uLL );
    CHECK_EQ( t, st.coalesced, 2uLL );
    CHECK_EQ( t, st.completed, 2uLL );
    CHECK_EQ( t, st.failed, 0uLL );
    CHECK_EQ( t, st.last_completed_gen, 4uLL );
    CHECK( t, !worker.submit( cmd, 1767225600LL ) );
}

void test_worker_independent_sqlite_concurrent_backup( TestRun& t )
{
    const std::string root = ( std::filesystem::temp_directory_path() /
                               ( "light_ai_test_vbw_" +
                                 std::to_string( static_cast<unsigned long>( ::getpid() ) ) ) )
                                 .string();
    std::filesystem::remove_all( root );
    std::filesystem::create_directories( root + "/bion" );
    std::filesystem::create_directories( root + "/emmc" );

    const std::string db_path = root + "/episodic.db";
    SqliteWalStore main_store;
    SqliteConfig scfg {};
    scfg.db_path = db_path.c_str();
    scfg.busy_timeout_ms = 2000;
    CHECK( t, main_store.open( scfg ).ok() );
    CHECK( t, main_store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );

    // Write valid BIONV15 header for gen=7 in slot_A.bion.
    bion::HeaderV15 hdr {};
    std::memcpy( hdr.magic, "BIONV15\0", 8u );
    hdr.generation_id = 7uLL;
    {
        std::ofstream ofs( root + "/bion/slot_A.bion", std::ios::binary | std::ios::trunc );
        ofs.write( reinterpret_cast<const char*>( &hdr ), static_cast<std::streamsize>( sizeof( hdr ) ) );
    }

    std::ostringstream out_s;
    std::ostringstream err_s;
    const Log log( out_s, err_s );

    VoiceBackupWorkerConfig cfg {};
    cfg.bion_state_dir = root + "/bion";
    cfg.emmc_backup_dir = root + "/emmc";
    cfg.episodic_db_path = db_path;
    cfg.busy_timeout_ms = 2000;
    cfg.enforce_used_limit_75pct = false;
    cfg.lower_thread_priority = false;

    VoiceBackupWorker worker;
    CHECK( t, worker.start( cfg, log ).ok() );

    // Trigger backup on worker's independent SQLite connection while main_store concurrently inserts episodes.
    ipc::CmdConsolidateEpisodes cmd {};
    cmd.run_emmc_backup = 1u;
    cmd.bion_generation_id = 7uLL;
    CHECK( t, worker.submit( cmd, 1767225600LL ) );

    for ( int i = 0; i < 8; ++i )
    {
        EpisodicRecord rec {};
        rec.tier0_key = 100uLL + static_cast<uint64_t>( i );
        rec.tier1_attr_id = static_cast<uint32_t>( i + 1 );
        rec.ts_utc_ms = 1767225600000LL + static_cast<int64_t>( i ) * 1000LL;
        rec.clip_id = "clip_concurrent_" + std::to_string( i );
        rec.clip_path = root + "/clip_" + std::to_string( i ) + ".h265";
        rec.summary = "concurrent voice episode";
        rec.source_trust = SourceTrust::CuratorVerified;
        rec.context_modality = ContextModality::kVoice;
        int64_t row_id = 0;
        CHECK( t, main_store.insert_episode( rec, row_id ).ok() );
    }

    CHECK( t, wait_for_completed( worker, 1uLL, 5000 ) );
    worker.stop();

    const VoiceBackupWorkerStats st = worker.stats();
    CHECK_EQ( t, st.completed, 1uLL );
    CHECK_EQ( t, st.failed, 0uLL );
    CHECK_EQ( t, st.last_completed_gen, 7uLL );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20260101_g7/state.bion" ) );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20260101_g7/episodic.db" ) );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20260101_g7/manifest.json" ) );

    main_store.close();
    std::filesystem::remove_all( root );
}

void test_worker_shutdown_while_in_flight( TestRun& t )
{
    std::ostringstream out_s;
    std::ostringstream err_s;
    const Log log( out_s, err_s );

    SlowRunGate gate;

    VoiceBackupWorkerConfig cfg {};
    cfg.bion_state_dir = "/tmp/dummy_bion";
    cfg.emmc_backup_dir = "/tmp/dummy_emmc";
    cfg.lower_thread_priority = false;
    cfg.run_fn = &slow_fake_runner;
    cfg.run_ctx = &gate;

    VoiceBackupWorker worker;
    CHECK( t, worker.start( cfg, log ).ok() );

    ipc::CmdConsolidateEpisodes cmd {};
    cmd.run_emmc_backup = 1u;
    cmd.bion_generation_id = 10uLL;
    CHECK( t, worker.submit( cmd, 1767225600LL ) );

    {
        std::unique_lock<std::mutex> lk( gate.mu );
        gate.cv.wait( lk, [&gate]() { return gate.first_entered; } );
    }

    // Queue a second item, then stop() while first is in-flight; release first and verify second does not start.
    cmd.bion_generation_id = 11uLL;
    CHECK( t, worker.submit( cmd, 1767225600LL ) );

    std::thread releaser( [&gate, &worker]() {
        while ( worker.running() )
        {
            std::this_thread::yield();
        }
        const std::unique_lock<std::mutex> lk( gate.mu );
        gate.release_first = true;
        gate.cv.notify_all();
    } );
    worker.stop();
    releaser.join();

    const VoiceBackupWorkerStats st = worker.stats();
    CHECK_EQ( t, st.completed, 1uLL );
    CHECK_EQ( t, st.last_completed_gen, 10uLL );
}

void test_validate_voice_backup_config_warnings( TestRun& t )
{
    const auto count_lines = []( const std::string& text ) -> std::size_t {
        std::size_t n = 0u;
        for ( const char ch : text )
            n += ( ch == '\n' ) ? 1u : 0u;
        return n;
    };

    // 0 of 3 keys set: one warning listing all three missing flags.
    {
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        const light_ai::audio::VoiceDaemonConfig cfg {};
        CHECK( t, !light_ai::audio::validate_voice_backup_config( cfg, log ) );
        const std::string err = err_s.str();
        CHECK_EQ( t, count_lines( err ), static_cast<std::size_t>( 1u ) );
        CHECK( t, err.find( "--bio-state-dir" ) != std::string::npos );
        CHECK( t, err.find( "--bio-backup-dir" ) != std::string::npos );
        CHECK( t, err.find( "--episodic-db" ) != std::string::npos );
    }

    // 1 of 3 keys set: one warning listing the two missing flags only.
    {
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        light_ai::audio::VoiceDaemonConfig cfg {};
        cfg.bion_state_dir = "/var/lib/light_ai/bion";
        CHECK( t, !light_ai::audio::validate_voice_backup_config( cfg, log ) );
        const std::string err = err_s.str();
        CHECK_EQ( t, count_lines( err ), static_cast<std::size_t>( 1u ) );
        CHECK( t, err.find( "--bio-state-dir" ) == std::string::npos );
        CHECK( t, err.find( "--bio-backup-dir" ) != std::string::npos );
        CHECK( t, err.find( "--episodic-db" ) != std::string::npos );
    }

    // 2 of 3 keys set: one warning listing only --episodic-db.
    {
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        light_ai::audio::VoiceDaemonConfig cfg {};
        cfg.bion_state_dir = "/var/lib/light_ai/bion";
        cfg.emmc_backup_dir = "/var/backups/light_ai/bion";
        CHECK( t, !light_ai::audio::validate_voice_backup_config( cfg, log ) );
        const std::string err = err_s.str();
        CHECK_EQ( t, count_lines( err ), static_cast<std::size_t>( 1u ) );
        CHECK( t, err.find( "--bio-state-dir" ) == std::string::npos );
        CHECK( t, err.find( "--bio-backup-dir" ) == std::string::npos );
        CHECK( t, err.find( "--episodic-db" ) != std::string::npos );
    }

    // All 3 keys set: returns true with zero warnings.
    {
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        light_ai::audio::VoiceDaemonConfig cfg {};
        cfg.bion_state_dir = "/var/lib/light_ai/bion";
        cfg.emmc_backup_dir = "/var/backups/light_ai/bion";
        cfg.episodic_db_path = "/var/lib/light_ai/episodic.db";
        CHECK( t, light_ai::audio::validate_voice_backup_config( cfg, log ) );
        CHECK( t, err_s.str().empty() );
        CHECK( t, out_s.str().empty() );
    }
}

void test_worker_remap_queue_and_core_ipc_ack( TestRun& t )
{
    // Verify default-OFF social reward gate on VoiceDaemonConfig.
    const light_ai::audio::VoiceDaemonConfig default_cfg {};
    CHECK( t, !default_cfg.enable_social_reward );

    const std::string base =
        "/tmp/light_ai_voice_remap_" + std::to_string( static_cast<long long>( ::getpid() ) );
    std::error_code ec;
    std::filesystem::remove_all( base, ec );
    std::filesystem::create_directories( base, ec );
    const std::string db_path = base + "/episodic.db";

    // Seed episodic.db with two episodes.
    {
        SqliteConfig scfg {};
        scfg.db_path = db_path.c_str();
        SqliteWalStore seed;
        CHECK( t, seed.open( scfg ).ok() );
        CHECK( t, seed.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );
        EpisodicRecord ep {};
        ep.tier0_key = 777uLL;
        ep.tier1_attr_id = 11u;
        ep.ts_utc_ms = 1767225600000LL;
        ep.clip_id = "remap_ep_1";
        ep.clip_path = "/var/lib/light_ai/clips/remap_ep_1.mp4";
        ep.summary = "remap_test";
        ep.source_trust = SourceTrust::SensorObserved;
        int64_t rowid = 0;
        CHECK( t, seed.insert_episode( ep, rowid ).ok() );
        seed.close();
    }

    const std::string shm_name =
        "/light_ai_int05b_ipc_" + std::to_string( static_cast<long long>( ::getpid() ) );
    light_ai::sys::CoreIpcShmHost host;
    CHECK( t, host.open( shm_name, true ).ok() );
    light_ai::sys::CoreIpcShmClient client;
    CHECK( t, client.try_attach( shm_name ) );

    // Verify push_social_reward delivers EventSocialReward into voice_to_core ring and rejects ts=0.
    const ipc::EventSocialReward bad_ev { 0uLL, 1uLL, 16384, 0u };
    CHECK( t, !client.push_social_reward( bad_ev ) );
    const ipc::EventSocialReward good_ev { 123456789uLL, 42uLL, 16384, 7u };
    CHECK( t, client.push_social_reward( good_ev ) );
    uint16_t msg_type = 0u;
    uint16_t payload_len = 0u;
    uint8_t payload_buf[ipc::kRingPayloadMaxBytes] = {};
    CHECK( t, ipc::ring_try_pop( host.shm()->voice_to_core, msg_type, payload_len, payload_buf ) );
    CHECK_EQ( t, msg_type, static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ) );
    CHECK_EQ( t, payload_len, static_cast<uint16_t>( sizeof( ipc::EventSocialReward ) ) );
    ipc::EventSocialReward got_ev {};
    std::memcpy( &got_ev, payload_buf, sizeof( got_ev ) );
    CHECK_EQ( t, got_ev.ts_mono_ns, 123456789uLL );
    CHECK_EQ( t, got_ev.episode_id, 42uLL );
    CHECK_EQ( t, got_ev.da_social_q16, 16384 );
    CHECK_EQ( t, got_ev.knowledge_id, 7u );

    // Publish Tier-1 remap batch from host, poll on client, execute on non-RT VoiceBackupWorker, and ack.
    const ipc::MemoryRemapEntry entries[1] = { { 11u, 33u } };
    CHECK( t, host.publish_remap_batch( 1000000uLL, 9uLL, entries, 1u ).ok() );
    CHECK( t, host.needs_remap_resync() );

    ipc::MemoryRemapMailbox batch {};
    bool resync_needed = false;
    CHECK( t, client.try_poll_remap_batch( batch, resync_needed ) );
    CHECK_EQ( t, batch.bion_generation_id, 9uLL );

    std::ostringstream out_s;
    std::ostringstream err_s;
    const Log log( out_s, err_s );
    VoiceBackupWorkerConfig wcfg {};
    wcfg.bion_state_dir = base;
    wcfg.emmc_backup_dir = base;
    wcfg.episodic_db_path = db_path;
    wcfg.lower_thread_priority = false;

    VoiceBackupWorker worker;
    CHECK( t, worker.start( wcfg, log ).ok() );
    CHECK( t, worker.submit_remap( batch ) );

    uint64_t ack_gen = 0uLL;
    uint32_t ack_status = 99u;
    bool got_ack = false;
    const auto ack_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds( 5000 );
    while ( !got_ack && std::chrono::steady_clock::now() < ack_deadline )
    {
        if ( worker.take_completed_remap_ack( ack_gen, ack_status ) )
        {
            got_ack = true;
            break;
        }
        std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
    }
    CHECK( t, got_ack );
    CHECK_EQ( t, ack_gen, 9uLL );
    CHECK_EQ( t, ack_status, 0u );
    const VoiceBackupWorkerStats wst = worker.stats();
    CHECK_EQ( t, wst.remap_completed, 1uLL );
    CHECK_EQ( t, wst.remap_failed, 0uLL );
    CHECK_EQ( t, wst.last_remapped_gen, 9uLL );

    CHECK( t, client.ack_remap_batch( 2000000uLL, ack_gen, ack_status ).ok() );
    uint64_t host_acked_gen = 0uLL;
    uint64_t host_ack_epoch = 0uLL;
    host.read_remap_ack( host_acked_gen, host_ack_epoch );
    CHECK_EQ( t, host_acked_gen, 9uLL );
    CHECK( t, !host.needs_remap_resync() );

    worker.stop();
    client.detach();
    host.close();

    // Verify episodic.db was updated on disk.
    SqliteConfig verify_cfg {};
    verify_cfg.db_path = db_path.c_str();
    SqliteWalStore verify_store;
    CHECK( t, verify_store.open( verify_cfg ).ok() );
    EpisodicRecord out_ep {};
    CHECK( t, verify_store.lookup_episode_by_tier1_attr( 33u, false, out_ep ).ok() );
    CHECK_EQ( t, out_ep.tier0_key, 777uLL );
    uint64_t stored_gen = 0uLL;
    CHECK( t, verify_store.query_schema_meta_u64( light_ai::speech::kMetaLastRemapBionGenId, stored_gen ).ok() );
    CHECK_EQ( t, stored_gen, 9uLL );
    verify_store.close();
    std::filesystem::remove_all( base, ec );
}

void test_worker_remap_fifo_ordering_and_overflow( TestRun& t )
{
    const std::string base =
        "/tmp/light_ai_voice_remap_fifo_" + std::to_string( static_cast<long long>( ::getpid() ) );
    std::error_code ec;
    std::filesystem::remove_all( base, ec );
    std::filesystem::create_directories( base, ec );
    const std::string db_path = base + "/episodic.db";

    // Seed episodic.db with an episode at tier1_attr_id = 10.
    {
        SqliteConfig scfg {};
        scfg.db_path = db_path.c_str();
        SqliteWalStore seed;
        CHECK( t, seed.open( scfg ).ok() );
        CHECK( t, seed.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );
        EpisodicRecord ep {};
        ep.tier0_key = 888uLL;
        ep.tier1_attr_id = 10u;
        ep.ts_utc_ms = 1767225600000LL;
        ep.clip_id = "remap_fifo_ep";
        ep.clip_path = "/var/lib/light_ai/clips/remap_fifo_ep.mp4";
        ep.summary = "remap_fifo";
        ep.source_trust = SourceTrust::SensorObserved;
        int64_t rowid = 0;
        CHECK( t, seed.insert_episode( ep, rowid ).ok() );
        seed.close();
    }

    std::ostringstream out_s;
    std::ostringstream err_s;
    const Log log( out_s, err_s );
    SlowRunGate gate;

    VoiceBackupWorkerConfig wcfg {};
    wcfg.bion_state_dir = base;
    wcfg.emmc_backup_dir = base;
    wcfg.episodic_db_path = db_path;
    wcfg.lower_thread_priority = false;
    wcfg.run_fn = &slow_fake_runner;
    wcfg.run_ctx = &gate;

    VoiceBackupWorker worker;
    CHECK( t, worker.start( wcfg, log ).ok() );

    // Hold worker busy inside slow_fake_runner so subsequent remap batches queue up deterministically.
    ipc::CmdConsolidateEpisodes hold_cmd {};
    hold_cmd.ts_mono_ns = 1uLL;
    hold_cmd.bion_generation_id = 1uLL;
    CHECK( t, worker.submit( hold_cmd, 1770000000LL ) );
    {
        std::unique_lock<std::mutex> lk( gate.mu );
        // GCC 10 TSan does not intercept pthread_cond_clockwait() (used by wait_for): wait on system_clock.
        const bool entered = gate.cv.wait_until(
            lk, std::chrono::system_clock::now() + std::chrono::milliseconds( 5000 ),
            [&gate]() { return gate.first_entered; } );
        CHECK( t, entered );
    }

    // Submit gen=1 (10 -> 20), duplicate gen=1 (coalesces), and gen=2 (20 -> 30) while worker is busy.
    // Final tier1_attr_id == 30 proves gen=1 was NOT lost and ran strictly before gen=2.
    ipc::MemoryRemapMailbox gen1 {};
    gen1.bion_generation_id = 1uLL;
    gen1.entry_count = 1u;
    gen1.entries[0] = ipc::MemoryRemapEntry { 10u, 20u };

    ipc::MemoryRemapMailbox gen2 {};
    gen2.bion_generation_id = 2uLL;
    gen2.entry_count = 1u;
    gen2.entries[0] = ipc::MemoryRemapEntry { 20u, 30u };

    CHECK( t, worker.submit_remap( gen1 ) );
    CHECK( t, worker.submit_remap( gen1 ) );
    CHECK( t, worker.submit_remap( gen2 ) );
    const VoiceBackupWorkerStats mid_st = worker.stats();
    CHECK_EQ( t, mid_st.remap_coalesced, 1uLL );
    CHECK( t, !mid_st.remap_resync_needed );

    // Release gate so worker drains gen=1 then gen=2.
    {
        const std::unique_lock<std::mutex> lk( gate.mu );
        gate.release_first = true;
    }
    gate.cv.notify_all();

    const auto done_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds( 5000 );
    while ( worker.stats().remap_completed < 2uLL && std::chrono::steady_clock::now() < done_deadline )
    {
        std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
    }
    const VoiceBackupWorkerStats done_st = worker.stats();
    CHECK_EQ( t, done_st.remap_completed, 2uLL );
    CHECK_EQ( t, done_st.remap_failed, 0uLL );
    CHECK_EQ( t, done_st.last_remapped_gen, 2uLL );

    uint64_t ack_gen_1 = 0uLL;
    uint32_t ack_st_1 = 99u;
    CHECK( t, worker.take_completed_remap_ack( ack_gen_1, ack_st_1 ) );
    CHECK_EQ( t, ack_gen_1, 1uLL );
    CHECK_EQ( t, ack_st_1, 0u );

    uint64_t ack_gen_2 = 0uLL;
    uint32_t ack_st_2 = 99u;
    CHECK( t, worker.take_completed_remap_ack( ack_gen_2, ack_st_2 ) );
    CHECK_EQ( t, ack_gen_2, 2uLL );
    CHECK_EQ( t, ack_st_2, 0u );
    CHECK( t, !worker.take_completed_remap_ack( ack_gen_2, ack_st_2 ) );
    worker.stop();

    // Verify DB state reflects exact gen=1 -> gen=2 sequence (10 -> 20 -> 30).
    {
        SqliteConfig verify_cfg {};
        verify_cfg.db_path = db_path.c_str();
        SqliteWalStore verify_store;
        CHECK( t, verify_store.open( verify_cfg ).ok() );
        EpisodicRecord out_ep {};
        CHECK( t, verify_store.lookup_episode_by_tier1_attr( 30u, false, out_ep ).ok() );
        CHECK_EQ( t, out_ep.tier0_key, 888uLL );
        uint64_t stored_gen = 0uLL;
        CHECK( t, verify_store.query_schema_meta_u64( light_ai::speech::kMetaLastRemapBionGenId, stored_gen ).ok() );
        CHECK_EQ( t, stored_gen, 2uLL );
        verify_store.close();
    }

    // Verify overflow sets remap_resync_needed and rejects without overwriting queued generations.
    SlowRunGate ov_gate;
    wcfg.run_ctx = &ov_gate;
    VoiceBackupWorker ov_worker;
    CHECK( t, ov_worker.start( wcfg, log ).ok() );
    CHECK( t, ov_worker.submit( hold_cmd, 1770000001LL ) );
    {
        std::unique_lock<std::mutex> lk( ov_gate.mu );
        // GCC 10 TSan does not intercept pthread_cond_clockwait() (used by wait_for): wait on system_clock.
        const bool entered = ov_gate.cv.wait_until(
            lk, std::chrono::system_clock::now() + std::chrono::milliseconds( 5000 ),
            [&ov_gate]() { return ov_gate.first_entered; } );
        CHECK( t, entered );
    }
    for ( size_t i = 0u; i < light_ai::speech::kVoiceBackupRemapQueueCapacity; ++i )
    {
        ipc::MemoryRemapMailbox b {};
        b.bion_generation_id = 10uLL + static_cast<uint64_t>( i );
        b.entry_count = 0u;
        CHECK( t, ov_worker.submit_remap( b ) );
    }
    ipc::MemoryRemapMailbox extra {};
    extra.bion_generation_id = 100uLL;
    extra.entry_count = 0u;
    CHECK( t, !ov_worker.submit_remap( extra ) );
    CHECK( t, ov_worker.remap_resync_needed() );
    CHECK_EQ( t, ov_worker.stats().remap_overflows, 1uLL );
    {
        const std::unique_lock<std::mutex> lk( ov_gate.mu );
        ov_gate.release_first = true;
    }
    ov_gate.cv.notify_all();
    ov_worker.stop();

    std::filesystem::remove_all( base, ec );
}

// A generation that fails for a passing reason is neither acknowledged nor overtaken by the next one.
void test_worker_remap_failure_keeps_the_order( TestRun& t )
{
    const std::string base =
        "/tmp/light_ai_voice_remap_retry_" + std::to_string( static_cast<long long>( ::getpid() ) );
    std::error_code ec;
    std::filesystem::remove_all( base, ec );
    const std::string db_path = base + "/episodic.db";

    std::ostringstream out_s;
    std::ostringstream err_s;
    const Log log( out_s, err_s );
    VoiceBackupWorkerConfig wcfg {};
    wcfg.episodic_db_path = db_path;
    wcfg.lower_thread_priority = false;
    VoiceBackupWorker worker;
    CHECK( t, worker.start( wcfg, log ).ok() );

    const auto make_batch = []( const uint64_t gen, const uint32_t old_id, const uint32_t new_id )
    {
        ipc::MemoryRemapMailbox b {};
        b.bion_generation_id = gen;
        b.entry_count = 1u;
        b.entries[0] = ipc::MemoryRemapEntry { old_id, new_id };
        return b;
    };
    const auto wait_for = [&worker]( const uint64_t done, const uint64_t failed )
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds( 5000 );
        while ( std::chrono::steady_clock::now() < deadline )
        {
            const VoiceBackupWorkerStats st = worker.stats();
            if ( st.remap_completed >= done && st.remap_failed >= failed )
            {
                return true;
            }
            std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
        }
        return false;
    };

    // The directory does not exist yet: the store cannot be opened.
    CHECK( t, worker.submit_remap( make_batch( 1uLL, 10u, 20u ) ) );
    CHECK( t, wait_for( 0uLL, 1uLL ) );
    CHECK( t, worker.submit_remap( make_batch( 2uLL, 20u, 30u ) ) );
    CHECK( t, wait_for( 0uLL, 2uLL ) );
    uint64_t ack_gen = 0uLL;
    uint32_t ack_status = 99u;
    CHECK( t, !worker.take_completed_remap_ack( ack_gen, ack_status ) );
    CHECK_EQ( t, worker.stats().remap_completed, 0uLL );

    std::filesystem::create_directories( base, ec );
    SqliteConfig scfg {};
    scfg.db_path = db_path.c_str();
    {
        SqliteWalStore seed;
        CHECK( t, seed.open( scfg ).ok() );
        CHECK( t, seed.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );
        EpisodicRecord ep {};
        ep.tier0_key = 777uLL;
        ep.tier1_attr_id = 10u;
        ep.ts_utc_ms = 1767225600000LL;
        ep.clip_id = "remap_retry_ep";
        ep.clip_path = "/var/lib/light_ai/clips/remap_retry_ep.mp4";
        ep.summary = "remap_retry";
        ep.source_trust = SourceTrust::SensorObserved;
        int64_t rowid = 0;
        CHECK( t, seed.insert_episode( ep, rowid ).ok() );
        seed.close();
    }
    // The next submission wakes the queue: 10 -> 20 -> 30 -> 40, each generation acknowledged once.
    CHECK( t, worker.submit_remap( make_batch( 3uLL, 30u, 40u ) ) );
    CHECK( t, wait_for( 3uLL, 2uLL ) );
    for ( uint64_t gen = 1uLL; gen <= 3uLL; ++gen )
    {
        CHECK( t, worker.take_completed_remap_ack( ack_gen, ack_status ) );
        CHECK_EQ( t, ack_gen, gen );
        CHECK_EQ( t, ack_status, 0u );
    }
    CHECK( t, !worker.remap_resync_needed() );

    // A batch that can never be applied is rejected once and does not block the queue.
    ipc::MemoryRemapMailbox twice = make_batch( 4uLL, 40u, 50u );
    twice.entry_count = 2u;
    twice.entries[1] = ipc::MemoryRemapEntry { 40u, 60u };
    CHECK( t, worker.submit_remap( twice ) );
    CHECK( t, wait_for( 3uLL, 3uLL ) );
    CHECK( t, worker.take_completed_remap_ack( ack_gen, ack_status ) );
    CHECK_EQ( t, ack_gen, 4uLL );
    CHECK_EQ( t, ack_status, 1u );
    CHECK( t, worker.remap_resync_needed() );
    CHECK( t, worker.submit_remap( make_batch( 5uLL, 40u, 70u ) ) );
    CHECK( t, wait_for( 4uLL, 3uLL ) );
    CHECK_EQ( t, worker.stats().last_remapped_gen, 5uLL );
    // An older generation arriving later must not decrease last_remapped_gen_.
    CHECK( t, worker.submit_remap( make_batch( 2uLL, 70u, 80u ) ) );
    CHECK( t, wait_for( 5uLL, 3uLL ) );
    CHECK_EQ( t, worker.stats().last_remapped_gen, 5uLL );
    worker.stop();

    SqliteWalStore verify;
    CHECK( t, verify.open( scfg ).ok() );
    EpisodicRecord out_ep {};
    CHECK( t, verify.lookup_episode_by_tier1_attr( 70u, false, out_ep ).ok() );
    CHECK_EQ( t, out_ep.tier0_key, 777uLL );
    verify.close();
    std::filesystem::remove_all( base, ec );
}

}  // namespace

void test_voice_backup_worker( TestRun& t )
{
    test_worker_lifecycle_and_coalescing( t );
    test_worker_independent_sqlite_concurrent_backup( t );
    test_worker_shutdown_while_in_flight( t );
    test_validate_voice_backup_config_warnings( t );
    test_worker_remap_queue_and_core_ipc_ack( t );
    test_worker_remap_fifo_ordering_and_overflow( t );
    test_worker_remap_failure_keeps_the_order( t );
}
