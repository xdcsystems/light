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

}  // namespace

void test_voice_backup_worker( TestRun& t )
{
    test_worker_lifecycle_and_coalescing( t );
    test_worker_independent_sqlite_concurrent_backup( t );
    test_worker_shutdown_while_in_flight( t );
    test_validate_voice_backup_config_warnings( t );
}
