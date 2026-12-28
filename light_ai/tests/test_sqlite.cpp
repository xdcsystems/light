// SPDX-License-Identifier: MIT
// tests/test_sqlite.cpp
// Unit tests for PR-W4-01 (PR-C5-CLS-MEMORY-TIER2): SqliteWalStore (WAL, quarantine, SIGKILL recovery) & MemoryIndexBridge.

#include <array>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "app/memory_index_bridge.hpp"
#include "media/mpp_clip_encoder.hpp"
#include "speech/sqlite_wal_store.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace light_ai::app
{
struct MemoryIndexBridgeTestPeer
{
    void set_entry_tier1_attr( const size_t slot, const uint32_t attr_id ) const noexcept
    {
        if ( slot < kMemoryBridgeCapacity )
        {
            bridge.entries_[slot].tier1_attr_id = attr_id;
        }
    }

    MemoryIndexBridge& bridge;
};
} // namespace light_ai::app

namespace light_ai::speech
{
struct SqliteWalStoreTestPeer
{
    SqliteLibHandle& lib() const noexcept { return store.lib_; }

    SqliteWalStore& store;
};
} // namespace light_ai::speech

namespace
{

using light_ai::app::kMemoryBridgeCapacity;
using light_ai::app::kMemoryClipIdBytes;
using light_ai::app::kMemoryClipPathBytes;
using light_ai::app::kMemoryTrustUntrustedWeb;
using light_ai::app::MemoryBridgeEntry;
using light_ai::app::MemoryIndexBridge;
using light_ai::app::set_clip_ref_strings;
using light_ai::media::ClipMetadata;
using light_ai::speech::EpisodicRecord;
using light_ai::speech::kDailyWalWafBudgetBytes;
using light_ai::speech::kSecondsPerUtcDay;
using light_ai::speech::KnowledgeRecord;
using light_ai::speech::kWalCheckpointTruncate;
using light_ai::app::kMemoryModalityFused;
using light_ai::app::kMemoryModalityVision;
using light_ai::app::kMemoryModalityVoice;
using light_ai::speech::ContextModality;
using light_ai::speech::is_episode_consolidatable;
using light_ai::speech::is_episode_modality_match;
using light_ai::speech::kEpisodicSchemaVersionV2;
using light_ai::speech::SourceTrust;
using light_ai::speech::SqliteConfig;
using light_ai::speech::SqliteWalStore;

static_assert( kMemoryClipIdBytes == ClipMetadata::kMaxClipIdBytes, "MemoryClipRef clip_id size mismatch" );
static_assert( kMemoryClipPathBytes == ClipMetadata::kMaxFilePathBytes, "MemoryClipRef file_path size mismatch" );
static_assert( kMemoryModalityVoice == static_cast<uint8_t>( ContextModality::kVoice ), "Modality voice mismatch" );
static_assert( kMemoryModalityVision == static_cast<uint8_t>( ContextModality::kVision ), "Modality vision mismatch" );
static_assert( kMemoryModalityFused == static_cast<uint8_t>( ContextModality::kFused ), "Modality fused mismatch" );

std::string make_temp_db_path( const char* const tag )
{
    return std::string( "/tmp/light_ai_test_sqlite_" ) + tag + "_" + std::to_string( ::getpid() ) + ".db";
}

void remove_db_files( const std::string& db_path ) noexcept
{
    const std::string wal_path = db_path + "-wal";
    const std::string shm_path = db_path + "-shm";
    (void)::unlink( db_path.c_str() );
    (void)::unlink( wal_path.c_str() );
    (void)::unlink( shm_path.c_str() );
}

std::string sql_file_path( const char* const filename )
{
#ifdef LIGHT_AI_SQL_DIR
    return std::string( LIGHT_AI_SQL_DIR ) + "/" + filename;
#else
    return std::string( "config/sql/" ) + filename;
#endif
}

Status open_and_init_db( SqliteWalStore& store, const std::string& db_path )
{
    SqliteConfig cfg {};
    cfg.db_path = db_path.c_str();
    const Status st = store.open( cfg );
    if ( !st.ok() )
    {
        return st;
    }
    const std::string ep_sql = sql_file_path( "episodic_schema.sql" );
    const Status ep_st = store.exec_schema_file( ep_sql.c_str() );
    if ( !ep_st.ok() )
    {
        return ep_st;
    }
    const std::string kn_sql = sql_file_path( "knowledge_schema.sql" );
    return store.exec_schema_file( kn_sql.c_str() );
}

bool read_ready_byte_bounded( const int read_fd, char& out_byte ) noexcept
{
    struct pollfd pfd {};
    pfd.fd = read_fd;
    pfd.events = POLLIN;
    for ( int attempt = 0; attempt < 8; ++attempt )
    {
        const int prc = ::poll( &pfd, 1u, 5000 );
        if ( prc < 0 && errno == EINTR )
        {
            continue;
        }
        if ( prc <= 0 )
        {
            return false;
        }
        const ssize_t nread = ::read( read_fd, &out_byte, 1u );
        if ( nread < 0 && errno == EINTR )
        {
            continue;
        }
        return nread == 1;
    }
    return false;
}

void test_schema_and_wal_pragmas( TestRun& t )
{
    const std::string db_path = make_temp_db_path( "schema" );
    remove_db_files( db_path );

    SqliteWalStore store {};
    CHECK( t, open_and_init_db( store, db_path ).ok() );
    CHECK( t, store.is_open() );

    std::string mode;
    CHECK( t, store.query_journal_mode( mode ).ok() );
    CHECK_STR_EQ( t, mode, "wal" );

    bool qc_ok = false;
    CHECK( t, store.query_quick_check( qc_ok ).ok() );
    CHECK( t, qc_ok );

    store.close();
    CHECK( t, open_and_init_db( store, db_path ).ok() );
    store.close();
    remove_db_files( db_path );
}

void test_episodic_recall_and_injection( TestRun& t )
{
    const std::string db_path = make_temp_db_path( "episodic" );
    remove_db_files( db_path );

    SqliteWalStore store {};
    CHECK( t, open_and_init_db( store, db_path ).ok() );

    EpisodicRecord rec {};
    rec.tier0_key = 0xF123456789ABCDEFuLL;
    rec.tier1_attr_id = 4096u;
    rec.ts_utc_ms = 1797844000000LL;
    rec.clip_id = "clip_20261221_001";
    rec.clip_path = "clips/20261221/clip_001.h265";
    rec.clip_codec = 0u;
    rec.start_pts_us = 1000000LL;
    rec.end_pts_us = 2500000LL;
    rec.frames_encoded = 45u;
    rec.bytes_written = 131072u;
    rec.summary = "curator speech'; DROP TABLE episodes; --";
    rec.source_trust = SourceTrust::SensorObserved;

    int64_t rowid = 0;
    CHECK( t, store.insert_episode( rec, rowid ).ok() );
    CHECK( t, rowid > 0 );

    EpisodicRecord by_t0 {};
    CHECK( t, store.lookup_episode_by_tier0_key( rec.tier0_key, false, by_t0 ).ok() );
    CHECK_EQ( t, by_t0.tier0_key, rec.tier0_key );
    CHECK_EQ( t, by_t0.tier1_attr_id, rec.tier1_attr_id );
    CHECK_STR_EQ( t, by_t0.summary, rec.summary );

    EpisodicRecord by_t1 {};
    CHECK( t, store.lookup_episode_by_tier1_attr( rec.tier1_attr_id, false, by_t1 ).ok() );
    CHECK_EQ( t, by_t1.episode_id, rowid );

    EpisodicRecord by_clip {};
    CHECK( t, store.lookup_episode_by_clip_path( rec.clip_path, false, by_clip ).ok() );
    CHECK_STR_EQ( t, by_clip.clip_id, rec.clip_id );

    int log_frames = -1;
    int ckpt_frames = -1;
    CHECK( t, store.wal_checkpoint( kWalCheckpointTruncate, log_frames, ckpt_frames ).ok() );
    CHECK( t, store.estimated_wal_bytes_written() < kDailyWalWafBudgetBytes );

    store.close();
    remove_db_files( db_path );
}

void test_knowledge_quarantine_and_check_constraints( TestRun& t )
{
    const std::string db_path = make_temp_db_path( "knowledge" );
    remove_db_files( db_path );

    SqliteWalStore store {};
    CHECK( t, open_and_init_db( store, db_path ).ok() );

    KnowledgeRecord untrusted {};
    untrusted.tier0_key = 0x1122334455667788uLL;
    untrusted.tier1_attr_id = 777u;
    untrusted.subject = "web_claim";
    untrusted.predicate = "states";
    untrusted.object = "unverified_payload";
    untrusted.confidence_q15 = 16000;
    untrusted.updated_utc_ms = 1797844100000LL;
    untrusted.source_trust = SourceTrust::UntrustedWeb;
    untrusted.quarantined = false;

    int64_t fact_id = 0;
    CHECK( t, store.insert_knowledge( untrusted, fact_id ).ok() );

    KnowledgeRecord out {};
    const Status default_st = store.lookup_knowledge_by_tier0_key( untrusted.tier0_key, false, out );
    CHECK_EQ( t, default_st.code(), Errc::Absent );

    CHECK( t, store.lookup_knowledge_by_tier0_key( untrusted.tier0_key, true, out ).ok() );
    CHECK( t, out.quarantined );

    const Status bad_promo = store.promote_knowledge_trust( fact_id, SourceTrust::CuratorVerified, false );
    CHECK_EQ( t, bad_promo.code(), Errc::Invalid );

    CHECK( t, store.promote_knowledge_trust( fact_id, SourceTrust::CuratorVerified, true ).ok() );
    KnowledgeRecord promoted {};
    CHECK( t, store.lookup_knowledge_by_tier0_key( untrusted.tier0_key, false, promoted ).ok() );
    CHECK( t, !promoted.quarantined );

    const Status raw_bad = store.exec_schema(
        "INSERT INTO knowledge_facts(tier0_key,tier1_attr_id,subject,predicate,object,updated_utc_ms,source_trust,quarantined) "
        "VALUES(99,1,'s','p','o',1,'untrusted_web',0);" );
    CHECK( t, !raw_bad.ok() );

    store.close();
    remove_db_files( db_path );
}

void run_sigkill_child( const std::string& db_path, const int write_fd )
{
    SqliteWalStore child_store {};
    if ( !open_and_init_db( child_store, db_path ).ok() )
    {
        ::_exit( 2 );
    }
    EpisodicRecord committed {};
    committed.tier0_key = 0xCAFE0001uLL;
    committed.tier1_attr_id = 100u;
    committed.ts_utc_ms = 1797844200000LL;
    committed.summary = "committed_before_sigkill";
    committed.source_trust = SourceTrust::CuratorVerified;

    int64_t id_a = 0;
    const bool ok_a = child_store.begin_transaction().ok() &&
                      child_store.insert_episode( committed, id_a ).ok() &&
                      child_store.commit_transaction().ok();
    if ( !ok_a )
    {
        ::_exit( 3 );
    }

    EpisodicRecord uncommitted {};
    uncommitted.tier0_key = 0xDEAD0002uLL;
    uncommitted.tier1_attr_id = 101u;
    uncommitted.ts_utc_ms = 1797844201000LL;
    uncommitted.summary = "uncommitted_in_flight";
    uncommitted.source_trust = SourceTrust::SensorObserved;

    int64_t id_b = 0;
    const bool ok_b = child_store.begin_transaction().ok() && child_store.insert_episode( uncommitted, id_b ).ok();
    if ( !ok_b )
    {
        ::_exit( 4 );
    }
    const char ready = 'R';
    if ( ::write( write_fd, &ready, 1u ) != 1 )
    {
        ::_exit( 5 );
    }
    (void)::pause();
    ::_exit( 0 );
}

void test_wal_sigkill_crash_recovery( TestRun& t )
{
    const std::string db_path = make_temp_db_path( "sigkill" );
    remove_db_files( db_path );

    int pipefd[2] = { -1, -1 };
    if ( ::pipe2( pipefd, O_CLOEXEC ) != 0 )
    {
        CHECK( t, false );
        return;
    }
    const pid_t pid = ::fork();
    if ( pid < 0 )
    {
        (void)::close( pipefd[0] );
        (void)::close( pipefd[1] );
        CHECK( t, false );
        return;
    }
    if ( pid == 0 )
    {
        (void)::close( pipefd[0] );
        run_sigkill_child( db_path, pipefd[1] );
    }
    (void)::close( pipefd[1] );
    char ready = '\0';
    const bool got_ready = read_ready_byte_bounded( pipefd[0], ready );
    (void)::close( pipefd[0] );
    CHECK( t, got_ready );
    CHECK_EQ( t, ready, 'R' );

    CHECK( t, ::kill( pid, SIGKILL ) == 0 );
    int wstatus = 0;
    CHECK( t, ::waitpid( pid, &wstatus, 0 ) == pid );
    CHECK( t, WIFSIGNALED( wstatus ) && WTERMSIG( wstatus ) == SIGKILL );

    const std::string wal_path = db_path + "-wal";
    struct stat wal_stat {};
    CHECK( t, ::stat( wal_path.c_str(), &wal_stat ) == 0 );
    CHECK( t, wal_stat.st_size > 0 );

    SqliteWalStore recovered {};
    SqliteConfig cfg {};
    cfg.db_path = db_path.c_str();
    cfg.run_quick_check = true;
    CHECK( t, recovered.open( cfg ).ok() );

    EpisodicRecord got_a {};
    CHECK( t, recovered.lookup_episode_by_tier0_key( 0xCAFE0001uLL, false, got_a ).ok() );
    CHECK_STR_EQ( t, got_a.summary, "committed_before_sigkill" );

    EpisodicRecord got_b {};
    const Status st_b = recovered.lookup_episode_by_tier0_key( 0xDEAD0002uLL, true, got_b );
    CHECK_EQ( t, st_b.code(), Errc::Absent );

    recovered.close();
    remove_db_files( db_path );
}

void test_error_path_non_mutation( TestRun& t )
{
    SqliteWalStore bad_store {};
    SqliteConfig bad_cfg {};
    bad_cfg.db_path = "/tmp/light_ai_unused.db";
    bad_cfg.soname = "libsqlite3_nonexistent_999.so.0";
    CHECK_EQ( t, bad_store.open( bad_cfg ).code(), Errc::Absent );
    CHECK( t, !bad_store.is_open() );

    const std::string db_path = make_temp_db_path( "errpath" );
    remove_db_files( db_path );
    SqliteWalStore store {};
    CHECK( t, open_and_init_db( store, db_path ).ok() );

    EpisodicRecord bad_ep {};
    bad_ep.tier0_key = 0u;
    int64_t sentinel_rowid = 7777;
    CHECK_EQ( t, store.insert_episode( bad_ep, sentinel_rowid ).code(), Errc::Invalid );
    CHECK_EQ( t, sentinel_rowid, static_cast<int64_t>( 7777 ) );

    EpisodicRecord sentinel_rec {};
    sentinel_rec.episode_id = 42;
    sentinel_rec.summary = "untouched";
    CHECK_EQ( t, store.get_episode( 999999, true, sentinel_rec ).code(), Errc::Absent );
    CHECK_EQ( t, sentinel_rec.episode_id, static_cast<int64_t>( 42 ) );
    CHECK_STR_EQ( t, sentinel_rec.summary, "untouched" );

    store.close();
    remove_db_files( db_path );
}

void test_memory_index_bridge_ops( TestRun& t )
{
    MemoryIndexBridge bridge {};
    CHECK_EQ( t, bridge.capacity(), kMemoryBridgeCapacity );

    MemoryBridgeEntry e1 {};
    e1.tier0_key = 0xAA01uLL;
    e1.tier1_attr_id = 123u;
    e1.sqlite_rowid = 501;
    e1.source_trust = 1u;
    CHECK( t, set_clip_ref_strings( e1.clip, std::string_view {}, std::string_view {} ).ok() );
    CHECK( t, set_clip_ref_strings( e1.clip, "clip_a", "clips/a.h265" ).ok() );
    CHECK( t, bridge.insert( e1 ).ok() );

    MemoryBridgeEntry found {};
    CHECK( t, bridge.find_by_tier0_key( e1.tier0_key, found ).ok() );
    CHECK_EQ( t, found.sqlite_rowid, static_cast<int64_t>( 501 ) );
    CHECK( t, bridge.find_by_tier1_attr( e1.tier1_attr_id, found ).ok() );
    CHECK( t, bridge.find_by_rowid( e1.sqlite_rowid, found ).ok() );
    CHECK_EQ( t, bridge.insert( e1 ).code(), Errc::Invalid );

    MemoryBridgeEntry e2 {};
    e2.tier0_key = 0xBB02uLL;
    e2.tier1_attr_id = 124u;
    e2.sqlite_rowid = 502;
    e2.source_trust = kMemoryTrustUntrustedWeb;
    CHECK( t, bridge.insert( e2 ).ok() );
    CHECK_EQ( t, bridge.find_trusted_by_tier0_key( e2.tier0_key, found ).code(), Errc::Absent );

    CHECK( t, bridge.erase_by_tier0_key( e1.tier0_key ).ok() );
    CHECK_EQ( t, bridge.find_by_tier0_key( e1.tier0_key, found ).code(), Errc::Absent );
    CHECK( t, bridge.find_by_tier0_key( e2.tier0_key, found ).ok() );
}

void test_memory_index_bridge_capacity_and_erase_churn( TestRun& t )
{
    MemoryIndexBridge bridge {};
    for ( size_t i = 0u; i < kMemoryBridgeCapacity; ++i )
    {
        MemoryBridgeEntry e {};
        e.tier0_key = static_cast<uint64_t>( i + 1u );
        e.tier1_attr_id = static_cast<uint32_t>( i );
        e.sqlite_rowid = static_cast<int64_t>( i + 10u );
        const Status st = bridge.insert( e );
        if ( !st.ok() )
        {
            CHECK( t, false );
            return;
        }
    }
    CHECK_EQ( t, bridge.size(), kMemoryBridgeCapacity );

    MemoryBridgeEntry overflow {};
    overflow.tier0_key = 999999uLL;
    overflow.tier1_attr_id = 50000u;
    overflow.sqlite_rowid = 999999;
    CHECK_EQ( t, bridge.insert( overflow ).code(), Errc::NoMemory );

    // Erase all even keys to stress backward-shift deletion across heavy probe clusters.
    for ( size_t i = 0u; i < kMemoryBridgeCapacity; i += 2u )
    {
        CHECK( t, bridge.erase_by_tier0_key( static_cast<uint64_t>( i + 1u ) ).ok() );
    }
    // Verify every odd key remains reachable via all 3 indices.
    MemoryBridgeEntry got {};
    for ( size_t i = 1u; i < kMemoryBridgeCapacity; i += 2u )
    {
        const bool ok_all = bridge.find_by_tier0_key( static_cast<uint64_t>( i + 1u ), got ).ok() &&
                            bridge.find_by_tier1_attr( static_cast<uint32_t>( i ), got ).ok() &&
                            bridge.find_by_rowid( static_cast<int64_t>( i + 10u ), got ).ok();
        if ( !ok_all )
        {
            CHECK( t, false );
            return;
        }
    }

    MemoryBridgeEntry bad_clip {};
    const std::string too_long( kMemoryClipPathBytes + 10u, 'x' );
    CHECK_EQ( t, set_clip_ref_strings( bad_clip.clip, "ok", too_long ).code(), Errc::Invalid );
}

void test_is_self_voice_roundtrip_and_constraints( TestRun& t )
{
    const std::string db_path = make_temp_db_path( "selfvoice" );
    remove_db_files( db_path );

    SqliteWalStore store {};
    CHECK( t, open_and_init_db( store, db_path ).ok() );

    EpisodicRecord self_rec {};
    self_rec.tier0_key = 0x5E1F0001uLL;
    self_rec.tier1_attr_id = 10u;
    self_rec.ts_utc_ms = 1797844300000LL;
    self_rec.clip_id = "clip_self";
    self_rec.clip_path = "clips/self.h265";
    self_rec.summary = "aurora_tts";
    self_rec.source_trust = SourceTrust::SelfConsolidated;
    self_rec.is_self_voice = true;

    int64_t self_id = 0;
    CHECK( t, store.insert_episode( self_rec, self_id ).ok() );

    EpisodicRecord got_id {};
    EpisodicRecord got_t0 {};
    EpisodicRecord got_t1 {};
    EpisodicRecord got_clip {};
    CHECK( t, store.get_episode( self_id, false, got_id ).ok() );
    CHECK( t, got_id.is_self_voice );
    CHECK( t, store.lookup_episode_by_tier0_key( self_rec.tier0_key, false, got_t0 ).ok() );
    CHECK( t, got_t0.is_self_voice );
    CHECK( t, store.lookup_episode_by_tier1_attr( self_rec.tier1_attr_id, false, got_t1 ).ok() );
    CHECK( t, got_t1.is_self_voice );
    CHECK( t, store.lookup_episode_by_clip_path( self_rec.clip_path, false, got_clip ).ok() );
    CHECK( t, got_clip.is_self_voice );

    EpisodicRecord other_rec {};
    other_rec.tier0_key = 0x5E1F0002uLL;
    other_rec.tier1_attr_id = 11u;
    other_rec.ts_utc_ms = 1797844301000LL;
    other_rec.clip_id = "clip_other";
    other_rec.clip_path = "clips/other.h265";
    other_rec.summary = "curator_speech";
    other_rec.source_trust = SourceTrust::SensorObserved;
    other_rec.is_self_voice = false;

    int64_t other_id = 0;
    CHECK( t, store.insert_episode( other_rec, other_id ).ok() );

    EpisodicRecord other_got {};
    CHECK( t, store.get_episode( other_id, false, other_got ).ok() );
    CHECK( t, !other_got.is_self_voice );
    CHECK( t, store.lookup_episode_by_tier0_key( other_rec.tier0_key, false, other_got ).ok() );
    CHECK( t, !other_got.is_self_voice );

    const Status null_st = store.exec_schema(
        "INSERT INTO episodes(tier0_key,tier1_attr_id,ts_utc_ms,source_trust,quarantined,is_self_voice) "
        "VALUES(1,1,1,'sensor_observed',0,NULL);" );
    CHECK( t, !null_st.ok() );

    const Status omit_st = store.exec_schema(
        "INSERT INTO episodes(tier0_key,tier1_attr_id,ts_utc_ms,source_trust,quarantined) "
        "VALUES(2,1,1,'sensor_observed',0);" );
    CHECK( t, !omit_st.ok() );

    const Status bad_val_st = store.exec_schema(
        "INSERT INTO episodes(tier0_key,tier1_attr_id,ts_utc_ms,source_trust,quarantined,is_self_voice) "
        "VALUES(3,1,1,'sensor_observed',0,2);" );
    CHECK( t, !bad_val_st.ok() );

    store.close();
    remove_db_files( db_path );
}

void test_promote_sensor_observed_token_and_usability( TestRun& t )
{
    const std::string db_path = make_temp_db_path( "promo_token" );
    remove_db_files( db_path );

    SqliteWalStore store {};
    CHECK( t, open_and_init_db( store, db_path ).ok() );

    KnowledgeRecord sensor {};
    sensor.tier0_key = 0x2233445566778899uLL;
    sensor.tier1_attr_id = 88u;
    sensor.subject = "sensor_fact";
    sensor.predicate = "measured";
    sensor.object = "42";
    sensor.confidence_q15 = 24000;
    sensor.updated_utc_ms = 1797844400000LL;
    sensor.source_trust = SourceTrust::SensorObserved;
    sensor.quarantined = false;

    int64_t fact_id = 0;
    CHECK( t, store.insert_knowledge( sensor, fact_id ).ok() );

    const Status no_tok = store.promote_knowledge_trust( fact_id, SourceTrust::CuratorVerified, false );
    CHECK_EQ( t, static_cast<int>( no_tok.code() ), static_cast<int>( Errc::Invalid ) );

    KnowledgeRecord after_fail {};
    CHECK( t, store.get_knowledge( fact_id, false, after_fail ).ok() );
    CHECK_EQ( t, static_cast<int>( after_fail.source_trust ), static_cast<int>( SourceTrust::SensorObserved ) );

    KnowledgeRecord followup {};
    followup.tier0_key = 0x22334455667788AAuLL;
    followup.tier1_attr_id = 89u;
    followup.subject = "after_fail_ok";
    followup.predicate = "is";
    followup.object = "usable";
    followup.updated_utc_ms = 1797844401000LL;
    followup.source_trust = SourceTrust::SensorObserved;
    int64_t followup_id = 0;
    CHECK( t, store.insert_knowledge( followup, followup_id ).ok() );

    const Status ok_promo = store.promote_knowledge_trust( fact_id, SourceTrust::CuratorVerified, true );
    CHECK( t, ok_promo.ok() );

    KnowledgeRecord after_ok {};
    CHECK( t, store.get_knowledge( fact_id, false, after_ok ).ok() );
    CHECK_EQ( t, static_cast<int>( after_ok.source_trust ), static_cast<int>( SourceTrust::CuratorVerified ) );

    store.close();
    remove_db_files( db_path );
}

void test_wal_hook_accounting_and_budget( TestRun& t )
{
    const std::string db_path = make_temp_db_path( "wal_hook" );
    remove_db_files( db_path );

    SqliteWalStore store {};
    CHECK( t, open_and_init_db( store, db_path ).ok() );

    KnowledgeRecord kr {};
    kr.tier0_key = 0x33445566778899AAuLL;
    kr.tier1_attr_id = 5u;
    kr.subject = "wal";
    kr.predicate = "writes";
    kr.object = "page";
    kr.updated_utc_ms = 1797844500000LL;
    kr.source_trust = SourceTrust::SensorObserved;

    int64_t fact_id = 0;
    CHECK( t, store.insert_knowledge( kr, fact_id ).ok() );
    const uint64_t bytes_after_insert = store.estimated_wal_bytes_written();
    CHECK( t, bytes_after_insert >= 4096u );

    EpisodicRecord invalid_ep {};
    int64_t unused_id = 0;
    CHECK_EQ( t, static_cast<int>( store.insert_episode( invalid_ep, unused_id ).code() ),
              static_cast<int>( Errc::Invalid ) );
    CHECK_EQ( t, store.estimated_wal_bytes_written(), bytes_after_insert );

    const Status bad_sql = store.exec_schema(
        "INSERT INTO episodes(tier0_key,tier1_attr_id,ts_utc_ms,source_trust,quarantined,is_self_voice) "
        "VALUES(9,1,1,'sensor_observed',0,2);" );
    CHECK( t, !bad_sql.ok() );
    CHECK_EQ( t, store.estimated_wal_bytes_written(), bytes_after_insert );

    CHECK( t, store.promote_knowledge_trust( fact_id, SourceTrust::CuratorVerified, true ).ok() );
    const uint64_t bytes_after_promote = store.estimated_wal_bytes_written();
    CHECK( t, bytes_after_promote > bytes_after_insert );

    store.close();
    CHECK_EQ( t, store.estimated_wal_bytes_written(), bytes_after_promote );

    remove_db_files( db_path );

    const std::string budget_db_path = make_temp_db_path( "wal_budget" );
    remove_db_files( budget_db_path );

    SqliteWalStore init_budget {};
    CHECK( t, open_and_init_db( init_budget, budget_db_path ).ok() );
    init_budget.close();

    SqliteWalStore budget_store {};
    SqliteConfig cfg {};
    cfg.db_path = budget_db_path.c_str();
    cfg.daily_wal_waf_budget_bytes = 128u * 1024u;
    CHECK( t, budget_store.open( cfg ).ok() );
    const uint64_t baseline_bytes = budget_store.estimated_wal_bytes_written();
    budget_store.close();

    cfg.daily_wal_waf_budget_bytes = baseline_bytes + 4096u;
    CHECK( t, budget_store.open( cfg ).ok() );

    KnowledgeRecord kr2 {};
    kr2.tier0_key = 0x33445566778899BBuLL;
    kr2.tier1_attr_id = 6u;
    kr2.subject = "wal2";
    kr2.predicate = "trips";
    kr2.object = "budget";
    kr2.updated_utc_ms = 1797844501000LL;
    kr2.source_trust = SourceTrust::SensorObserved;
    int64_t fact2_id = 0;
    CHECK( t, budget_store.insert_knowledge( kr2, fact2_id ).ok() );
    CHECK( t, budget_store.estimated_wal_bytes_written() >= cfg.daily_wal_waf_budget_bytes );

    int64_t blocked_id = 0;
    const Status blocked_k = budget_store.insert_knowledge( kr2, blocked_id );
    CHECK_EQ( t, static_cast<int>( blocked_k.code() ), static_cast<int>( Errc::HorizonExpired ) );
    CHECK_EQ( t, blocked_id, 0 );

    const Status blocked_p = budget_store.promote_knowledge_trust( fact2_id, SourceTrust::CuratorVerified, true );
    CHECK_EQ( t, static_cast<int>( blocked_p.code() ), static_cast<int>( Errc::HorizonExpired ) );

    budget_store.close();
    remove_db_files( budget_db_path );
}

int64_t fake_unix_clock( const void* const ctx ) noexcept
{
    if ( ctx == nullptr )
    {
        return 0;
    }
    return *static_cast<const int64_t*>( ctx );
}

void test_wal_autocheckpoint_bounds_wal_file( TestRun& t )
{
    const std::string db_path = make_temp_db_path( "wal_autockpt" );
    remove_db_files( db_path );

    SqliteWalStore store {};
    SqliteConfig cfg {};
    cfg.db_path = db_path.c_str();
    cfg.wal_autocheckpoint_pages = 4;
    CHECK( t, store.open( cfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );

    const std::string payload( 1500u, 'a' );
    for ( uint32_t i = 0u; i < 60u; ++i )
    {
        EpisodicRecord ep {};
        ep.tier0_key = 0x5500000000000001uLL + i;
        ep.tier1_attr_id = i;
        ep.ts_utc_ms = 1797845000000LL + static_cast<int64_t>( i );
        ep.summary = payload;
        ep.source_trust = SourceTrust::SensorObserved;
        ep.is_self_voice = false;
        int64_t rowid = 0;
        CHECK( t, store.insert_episode( ep, rowid ).ok() );
    }

    struct stat wal_st {};
    const std::string wal_path = db_path + "-wal";
    CHECK_EQ( t, ::stat( wal_path.c_str(), &wal_st ), 0 );
    CHECK( t, wal_st.st_size > 0 );
    CHECK( t, wal_st.st_size <= 64 * 1024 );
    CHECK( t, store.estimated_wal_bytes_written() >= 40u * 4096u );

    store.close();
    remove_db_files( db_path );
}

void test_wal_budget_utc_day_rollover_and_persistence( TestRun& t )
{
    const std::string db_path = make_temp_db_path( "wal_utc_day" );
    remove_db_files( db_path );

    int64_t fake_now = 1797811200LL; // 2026-12-21T00:00:00Z
    SqliteConfig cfg {};
    cfg.db_path = db_path.c_str();
    cfg.daily_wal_waf_budget_bytes = 256u * 1024u;
    cfg.clock_fn = &fake_unix_clock;
    cfg.clock_ctx = &fake_now;

    SqliteWalStore init_store {};
    CHECK( t, init_store.open( cfg ).ok() );
    CHECK( t, init_store.exec_schema_file( sql_file_path( "knowledge_schema.sql" ).c_str() ).ok() );
    const uint64_t schema_bytes = init_store.estimated_wal_bytes_written();
    init_store.close();

    cfg.daily_wal_waf_budget_bytes = schema_bytes + 4096u;
    SqliteWalStore store {};
    CHECK( t, store.open( cfg ).ok() );
    CHECK_EQ( t, store.estimated_wal_bytes_written(), schema_bytes );

    KnowledgeRecord kr {};
    kr.tier0_key = 0x6600000000000001uLL;
    kr.tier1_attr_id = 11u;
    kr.subject = "day1";
    kr.predicate = "uses";
    kr.object = "budget";
    kr.updated_utc_ms = 1797811201000LL;
    kr.source_trust = SourceTrust::SensorObserved;
    int64_t id1 = 0;
    CHECK( t, store.insert_knowledge( kr, id1 ).ok() );
    const uint64_t day1_used = store.estimated_wal_bytes_written();
    CHECK( t, day1_used >= cfg.daily_wal_waf_budget_bytes );

    int64_t blocked_id = -99;
    const Status st_blocked = store.insert_knowledge( kr, blocked_id );
    CHECK_EQ( t, static_cast<int>( st_blocked.code() ), static_cast<int>( Errc::HorizonExpired ) );
    CHECK_EQ( t, blocked_id, -99 );
    store.close();

    fake_now += 3600;
    SqliteWalStore same_day_reopen {};
    CHECK( t, same_day_reopen.open( cfg ).ok() );
    CHECK_EQ( t, same_day_reopen.estimated_wal_bytes_written(), day1_used );
    int64_t blocked_reopen_id = -55;
    CHECK_EQ( t, static_cast<int>( same_day_reopen.insert_knowledge( kr, blocked_reopen_id ).code() ),
              static_cast<int>( Errc::HorizonExpired ) );
    CHECK_EQ( t, blocked_reopen_id, -55 );

    fake_now += kSecondsPerUtcDay;
    kr.tier0_key = 0x6600000000000002uLL;
    kr.subject = "day2";
    int64_t id2 = 0;
    CHECK( t, same_day_reopen.insert_knowledge( kr, id2 ).ok() );
    CHECK( t, id2 > 0 );
    CHECK( t, same_day_reopen.estimated_wal_bytes_written() < day1_used );
    same_day_reopen.close();

    fake_now += kSecondsPerUtcDay;
    SqliteWalStore day3_store {};
    CHECK( t, day3_store.open( cfg ).ok() );
    CHECK_EQ( t, day3_store.estimated_wal_bytes_written(), 0u );
    day3_store.close();
    remove_db_files( db_path );
}

void test_insert_knowledge_curator_token_required( TestRun& t )
{
    const std::string db_path = make_temp_db_path( "curator_insert" );
    remove_db_files( db_path );

    SqliteWalStore store {};
    CHECK( t, open_and_init_db( store, db_path ).ok() );

    KnowledgeRecord kr {};
    kr.tier0_key = 0x7700000000000001uLL;
    kr.tier1_attr_id = 12u;
    kr.subject = "curator";
    kr.predicate = "requires";
    kr.object = "token";
    kr.updated_utc_ms = 1797846000000LL;
    kr.source_trust = SourceTrust::CuratorVerified;

    int64_t rejected_id = -77;
    const Status st_no_tok = store.insert_knowledge( kr, rejected_id );
    CHECK_EQ( t, static_cast<int>( st_no_tok.code() ), static_cast<int>( Errc::Invalid ) );
    CHECK_EQ( t, rejected_id, -77 );

    int64_t ok_id = 0;
    CHECK( t, store.insert_knowledge( kr, ok_id, true ).ok() );
    CHECK( t, ok_id > 0 );

    KnowledgeRecord loaded {};
    CHECK( t, store.get_knowledge( ok_id, false, loaded ).ok() );
    CHECK_EQ( t, static_cast<int>( loaded.source_trust ), static_cast<int>( SourceTrust::CuratorVerified ) );

    store.close();
    remove_db_files( db_path );
}

void test_schema_v1_to_v2_migration_and_modality( TestRun& t )
{
    const std::string db_path = make_temp_db_path( "mig_v1_v2" );
    remove_db_files( db_path );
    SqliteConfig cfg {};
    cfg.db_path = db_path.c_str();
    // 1. Create a genuine v1 episodic DB (without context_modality column).
    SqliteWalStore s1;
    CHECK( t, s1.open( cfg ).ok() );
    constexpr const char* v1_ddl =
        "CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        "CREATE TABLE episodes ("
        "episode_id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "tier0_key INTEGER NOT NULL, tier1_attr_id INTEGER NOT NULL,"
        "ts_utc_ms INTEGER NOT NULL, clip_id TEXT NOT NULL DEFAULT '',"
        "clip_path TEXT NOT NULL DEFAULT '', clip_codec INTEGER NOT NULL DEFAULT 0,"
        "start_pts_us INTEGER NOT NULL DEFAULT 0, end_pts_us INTEGER NOT NULL DEFAULT 0,"
        "frames_encoded INTEGER NOT NULL DEFAULT 0, bytes_written INTEGER NOT NULL DEFAULT 0,"
        "summary TEXT NOT NULL DEFAULT '', payload_crc32c INTEGER NOT NULL DEFAULT 0,"
        "source_trust TEXT NOT NULL, quarantined INTEGER NOT NULL DEFAULT 0,"
        "is_self_voice INTEGER NOT NULL);"
        "INSERT INTO schema_meta(key, value) VALUES ('episodic_schema_version', '1');";
    CHECK( t, s1.exec_schema( v1_ddl ).ok() );
    EpisodicRecord legacy {};
    legacy.tier0_key = 101uLL;
    legacy.tier1_attr_id = 5u;
    legacy.clip_id = "legacy_v1";
    legacy.clip_path = "/tmp/legacy_v1.h265";
    legacy.summary = "v1 row";
    const uint32_t legacy_crc = light_ai::speech::compute_episode_crc32c( legacy );
    const std::string ins_v1 =
        "INSERT INTO episodes(tier0_key, tier1_attr_id, ts_utc_ms, clip_id, clip_path, summary, "
        "payload_crc32c, source_trust, quarantined, is_self_voice) VALUES (101, 5, 1000, 'legacy_v1', "
        "'/tmp/legacy_v1.h265', 'v1 row', " + std::to_string( legacy_crc ) + ", 'sensor_observed', 0, 0);";
    CHECK( t, s1.exec_schema( ins_v1 ).ok() );
    s1.close();
    // 2. Re-open: must auto-migrate v1 -> v2 idempotently preserving legacy rows as kVoice.
    SqliteWalStore s2;
    CHECK( t, s2.open( cfg ).ok() );
    uint64_t ver = 0u;
    CHECK( t, s2.query_schema_meta_u64( "episodic_schema_version", ver ).ok() );
    CHECK_EQ( t, ver, kEpisodicSchemaVersionV2 );
    EpisodicRecord loaded {};
    CHECK( t, s2.lookup_episode_by_tier0_key( 101uLL, false, loaded ).ok() );
    CHECK_EQ( t, static_cast<int>( loaded.context_modality ), static_cast<int>( ContextModality::kVoice ) );
    CHECK( t, is_episode_modality_match( loaded, ContextModality::kVoice ) );
    CHECK( t, is_episode_consolidatable( loaded ) );
    // 3. Insert vision & fused rows and verify CHECK constraint rejects invalid modality.
    EpisodicRecord vis = legacy;
    vis.tier0_key = 102uLL;
    vis.context_modality = ContextModality::kVision;
    int64_t vis_id = 0;
    CHECK( t, s2.insert_episode( vis, vis_id ).ok() );
    CHECK( t, s2.get_episode( vis_id, false, loaded ).ok() );
    CHECK_EQ( t, static_cast<int>( loaded.context_modality ), static_cast<int>( ContextModality::kVision ) );
    constexpr const char* bad_mod_sql =
        "INSERT INTO episodes(tier0_key, tier1_attr_id, ts_utc_ms, source_trust, is_self_voice, context_modality) "
        "VALUES (103, 5, 1000, 'sensor_observed', 0, 'audio');";
    CHECK( t, !s2.exec_schema( bad_mod_sql ).ok() );
    loaded.is_self_voice = true;
    CHECK( t, !is_episode_consolidatable( loaded, false ) );
    CHECK( t, is_episode_consolidatable( loaded, true ) );
    // 4. Bridge modality bounds check.
    MemoryIndexBridge bridge;
    MemoryBridgeEntry bad {};
    bad.tier0_key = 1uLL;
    bad.tier1_attr_id = 1u;
    bad.sqlite_rowid = 1;
    bad.context_modality = 9u;
    CHECK_EQ( t, static_cast<int>( bridge.insert( bad ).code() ), static_cast<int>( Errc::Invalid ) );
    // 4b. Verify kFused roundtrip, query_schema_meta_u64 absent vs corrupt, and vacuum_into quote rejection.
    EpisodicRecord fused = vis;
    fused.tier0_key = 104uLL;
    fused.context_modality = ContextModality::kFused;
    int64_t fused_id = 0;
    CHECK( t, s2.insert_episode( fused, fused_id ).ok() );
    CHECK( t, s2.get_episode( fused_id, false, loaded ).ok() );
    CHECK_EQ( t, static_cast<int>( loaded.context_modality ), static_cast<int>( ContextModality::kFused ) );
    uint64_t meta_val = 77uLL;
    CHECK_EQ( t, static_cast<int>( s2.query_schema_meta_u64( "no_such_key", meta_val ).code() ), static_cast<int>( Errc::Absent ) );
    CHECK_EQ( t, meta_val, 77uLL );
    CHECK( t, s2.exec_schema( "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('bad_u64', 'not_a_num');" ).ok() );
    CHECK_EQ( t, static_cast<int>( s2.query_schema_meta_u64( "bad_u64", meta_val ).code() ), static_cast<int>( Errc::Failed ) );
    CHECK_EQ( t, meta_val, 77uLL );
    CHECK_EQ( t, static_cast<int>( s2.vacuum_into( "/tmp/bad'quote.db" ).code() ), static_cast<int>( Errc::Invalid ) );
    s2.close();
    // 5. Re-open again to verify idempotency.
    SqliteWalStore s3;
    CHECK( t, s3.open( cfg ).ok() );
    s3.close();
    remove_db_files( db_path );
}

void test_apply_tier1_remap_batch_swap_chain_and_idempotency( TestRun& t )
{
    const std::string db_path = make_temp_db_path( "tier1_remap_batch" );
    remove_db_files( db_path );

    SqliteConfig cfg {};
    cfg.db_path = db_path.c_str();
    SqliteWalStore store;
    CHECK( t, store.open( cfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "knowledge_schema.sql" ).c_str() ).ok() );

    const auto make_ep = []( const uint64_t t0, const uint32_t attr, const char* id ) {
        EpisodicRecord r {};
        r.tier0_key = t0;
        r.tier1_attr_id = attr;
        r.ts_utc_ms = 1767225600000LL;
        r.clip_id = id;
        r.clip_path = std::string( "/var/lib/light_ai/clips/" ) + id + ".mp4";
        r.summary = std::string( "summary_" ) + id;
        r.source_trust = SourceTrust::SensorObserved;
        return r;
    };
    const auto make_kn = []( const uint64_t t0, const uint32_t attr, const char* subj ) {
        KnowledgeRecord k {};
        k.tier0_key = t0;
        k.tier1_attr_id = attr;
        k.subject = subj;
        k.predicate = "is";
        k.object = "object";
        k.updated_utc_ms = 1767225600000LL;
        k.source_trust = SourceTrust::SensorObserved;
        return k;
    };

    int64_t ep10 = 0;
    int64_t ep20 = 0;
    int64_t ep30 = 0;
    int64_t ep40 = 0;
    CHECK( t, store.insert_episode( make_ep( 1001uLL, 10u, "ep10" ), ep10 ).ok() );
    CHECK( t, store.insert_episode( make_ep( 1002uLL, 20u, "ep20" ), ep20 ).ok() );
    CHECK( t, store.insert_episode( make_ep( 1003uLL, 30u, "ep30" ), ep30 ).ok() );
    CHECK( t, store.insert_episode( make_ep( 1004uLL, 40u, "ep40" ), ep40 ).ok() );

    int64_t kn10 = 0;
    int64_t kn20 = 0;
    CHECK( t, store.insert_knowledge( make_kn( 2001uLL, 10u, "s10" ), kn10 ).ok() );
    CHECK( t, store.insert_knowledge( make_kn( 2002uLL, 20u, "s20" ), kn20 ).ok() );

    // Swap 10<->20 and chain 30->40, 40->50 in one batch: must NOT corrupt via chained updates.
    const light_ai::speech::Tier1RemapPair pairs[4] = {
        { 10u, 20u },
        { 20u, 10u },
        { 30u, 40u },
        { 40u, 50u },
    };
    bool applied = false;
    CHECK( t, store.apply_tier1_remap_batch( 7uLL, pairs, 4u, applied ).ok() );
    CHECK( t, applied );

    EpisodicRecord out_ep {};
    CHECK( t, store.get_episode( ep10, false, out_ep ).ok() );
    CHECK_EQ( t, out_ep.tier1_attr_id, 20u );
    CHECK( t, store.get_episode( ep20, false, out_ep ).ok() );
    CHECK_EQ( t, out_ep.tier1_attr_id, 10u );
    CHECK( t, store.get_episode( ep30, false, out_ep ).ok() );
    CHECK_EQ( t, out_ep.tier1_attr_id, 40u );
    CHECK( t, store.get_episode( ep40, false, out_ep ).ok() );
    CHECK_EQ( t, out_ep.tier1_attr_id, 50u );

    KnowledgeRecord out_kn {};
    CHECK( t, store.get_knowledge( kn10, false, out_kn ).ok() );
    CHECK_EQ( t, out_kn.tier1_attr_id, 20u );
    CHECK( t, store.get_knowledge( kn20, false, out_kn ).ok() );
    CHECK_EQ( t, out_kn.tier1_attr_id, 10u );

    uint64_t meta_gen = 0uLL;
    CHECK( t, store.query_schema_meta_u64( light_ai::speech::kMetaLastRemapBionGenId, meta_gen ).ok() );
    CHECK_EQ( t, meta_gen, 7uLL );

    // Idempotent on same or older generation.
    applied = true;
    CHECK( t, store.apply_tier1_remap_batch( 7uLL, pairs, 4u, applied ).ok() );
    CHECK( t, !applied );
    CHECK( t, store.apply_tier1_remap_batch( 5uLL, pairs, 4u, applied ).ok() );
    CHECK( t, !applied );
    CHECK( t, store.get_episode( ep10, false, out_ep ).ok() );
    CHECK_EQ( t, out_ep.tier1_attr_id, 20u );

    // Duplicate old_attr_id must fail and roll back atomically.
    const light_ai::speech::Tier1RemapPair dup_pairs[2] = { { 20u, 99u }, { 20u, 88u } };
    const Status dup_st = store.apply_tier1_remap_batch( 8uLL, dup_pairs, 2u, applied );
    CHECK_EQ( t, static_cast<int>( dup_st.code() ), static_cast<int>( Errc::Invalid ) );
    CHECK( t, !applied );
    CHECK( t, store.get_episode( ep10, false, out_ep ).ok() );
    CHECK_EQ( t, out_ep.tier1_attr_id, 20u );
    CHECK( t, store.query_schema_meta_u64( light_ai::speech::kMetaLastRemapBionGenId, meta_gen ).ok() );
    CHECK_EQ( t, meta_gen, 7uLL );

    store.close();
    remove_db_files( db_path );
}

// An unchanged id writes no row, and an unreadable generation mark is not taken for "never applied".
void test_apply_tier1_remap_identity_and_unreadable_mark( TestRun& t )
{
    const std::string db_path = make_temp_db_path( "tier1_remap_identity" );
    remove_db_files( db_path );
    SqliteConfig cfg {};
    cfg.db_path = db_path.c_str();
    SqliteWalStore store;
    CHECK( t, store.open( cfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );
    EpisodicRecord ep {};
    ep.tier0_key = 1uLL;
    ep.tier1_attr_id = 10u;
    ep.ts_utc_ms = 1767225600000LL;
    ep.clip_id = "identity";
    ep.clip_path = "/var/lib/light_ai/clips/identity.mp4";
    ep.summary = "identity";
    ep.source_trust = SourceTrust::SensorObserved;
    int64_t rowid = 0;
    CHECK( t, store.insert_episode( ep, rowid ).ok() );

    CHECK( t, store.exec_schema( "CREATE TRIGGER no_update BEFORE UPDATE ON episodes "
                                 "BEGIN SELECT RAISE(ABORT, 'row rewritten'); END;" ).ok() );
    const light_ai::speech::Tier1RemapPair same[1] = { { 10u, 10u } };
    const light_ai::speech::Tier1RemapPair moved[1] = { { 10u, 11u } };
    bool applied = false;
    CHECK( t, store.apply_tier1_remap_batch( 3uLL, same, 1u, applied ).ok() );
    CHECK( t, applied );
    CHECK( t, !store.apply_tier1_remap_batch( 4uLL, moved, 1u, applied ).ok() );
    CHECK( t, store.exec_schema( "DROP TRIGGER no_update;" ).ok() );

    CHECK( t, store.exec_schema( "UPDATE schema_meta SET value = 'broken' WHERE key = 'last_remap_bion_gen_id';" ).ok() );
    CHECK( t, !store.apply_tier1_remap_batch( 4uLL, moved, 1u, applied ).ok() );
    CHECK( t, !applied );
    EpisodicRecord out_ep {};
    CHECK( t, store.get_episode( rowid, false, out_ep ).ok() );
    CHECK_EQ( t, out_ep.tier1_attr_id, 10u );
    store.close();
    remove_db_files( db_path );
}

void test_apply_tier1_remap_attractor_links_collision_merge( TestRun& t )
{
    const std::string db_path = make_temp_db_path( "tier1_remap_attractor_links_merge" );
    remove_db_files( db_path );

    SqliteConfig cfg {};
    cfg.db_path = db_path.c_str();
    SqliteWalStore store;
    CHECK( t, store.open( cfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "knowledge_schema.sql" ).c_str() ).ok() );

    KnowledgeRecord kn {};
    kn.tier0_key = 5001uLL;
    kn.tier1_attr_id = 10u;
    kn.subject = "merge_subject";
    kn.predicate = "relates_to";
    kn.object = "attractor";
    kn.updated_utc_ms = 1767225600000LL;
    kn.source_trust = SourceTrust::SensorObserved;
    int64_t fact_id = 0;
    CHECK( t, store.insert_knowledge( kn, fact_id ).ok() );
    CHECK( t, fact_id > 0 );

    const std::string f_str = std::to_string( fact_id );
    const std::string seed_sql =
        "INSERT INTO attractor_links(tier0_key, tier1_attr_id, fact_id, weight_q15) VALUES "
        "(5001, 10, " + f_str + ", 12000),"
        "(5001, 20, " + f_str + ", 8000),"
        "(5002, 10, " + f_str + ", 25000),"
        "(5002, 20, " + f_str + ", 20000),"
        "(5003, 10, " + f_str + ", -25000),"
        "(5003, 20, " + f_str + ", -20000),"
        "(5004, 30, " + f_str + ", -20000),"
        "(5004, 10, " + f_str + ", 25000),"
        "(5004, 20, " + f_str + ", 20000),"
        "(5005, 40, " + f_str + ", 1111),"
        "(5005, 50, " + f_str + ", 2222),"
        "(5006, 60, " + f_str + ", 3333);";
    CHECK( t, store.exec_schema( seed_sql ).ok() );

    const light_ai::speech::Tier1RemapPair pairs[5] = {
        { 10u, 30u },
        { 20u, 30u },
        { 40u, 50u },
        { 50u, 40u },
        { 60u, 60u },
    };
    bool applied = false;
    CHECK( t, store.apply_tier1_remap_batch( 12uLL, pairs, 5u, applied ).ok() );
    CHECK( t, applied );

    int32_t w = 0;
    CHECK_EQ( t, static_cast<int>( store.query_attractor_link_weight( 5001uLL, 10u, fact_id, w ).code() ),
              static_cast<int>( Errc::Absent ) );
    CHECK_EQ( t, static_cast<int>( store.query_attractor_link_weight( 5001uLL, 20u, fact_id, w ).code() ),
              static_cast<int>( Errc::Absent ) );
    CHECK( t, store.query_attractor_link_weight( 5001uLL, 30u, fact_id, w ).ok() );
    CHECK_EQ( t, w, 20000 );

    CHECK( t, store.query_attractor_link_weight( 5002uLL, 30u, fact_id, w ).ok() );
    CHECK_EQ( t, w, 32767 );
    CHECK( t, store.query_attractor_link_weight( 5003uLL, 30u, fact_id, w ).ok() );
    CHECK_EQ( t, w, -32768 );

    CHECK( t, store.query_attractor_link_weight( 5004uLL, 30u, fact_id, w ).ok() );
    CHECK_EQ( t, w, 25000 );

    CHECK( t, store.query_attractor_link_weight( 5005uLL, 50u, fact_id, w ).ok() );
    CHECK_EQ( t, w, 1111 );
    CHECK( t, store.query_attractor_link_weight( 5005uLL, 40u, fact_id, w ).ok() );
    CHECK_EQ( t, w, 2222 );

    CHECK( t, store.query_attractor_link_weight( 5006uLL, 60u, fact_id, w ).ok() );
    CHECK_EQ( t, w, 3333 );

    CHECK( t, store.exec_schema(
                  "INSERT OR REPLACE INTO schema_meta(key, value) "
                  "SELECT 'al_count', CAST(COUNT(*) AS TEXT) FROM attractor_links;" )
                  .ok() );
    uint64_t total_rows = 0uLL;
    CHECK( t, store.query_schema_meta_u64( "al_count", total_rows ).ok() );
    CHECK_EQ( t, total_rows, 7uLL );

    store.close();
    remove_db_files( db_path );
}

using SqliteExpandedSqlFn = char* ( * )( void* );

constexpr const char* busy_target_table_literal( const int idx ) noexcept
{
    switch ( idx )
    {
    case 0:
        return "'episodes'";
    case 1:
        return "'knowledge_facts'";
    case 2:
        return "'attractor_links'";
    default:
        return "";
    }
}

template <int TableIdx>
int busy_step_on_master_table( void* const stmt ) noexcept
{
    constexpr int test_sqlite_busy = 5;
    void* const dl = ::dlopen( "libsqlite3.so.0", RTLD_LAZY | RTLD_NOLOAD );
    if ( dl == nullptr )
    {
        return test_sqlite_busy;
    }
    light_ai::speech::SqliteStepFn real_step = nullptr;
    SqliteExpandedSqlFn expanded_sql = nullptr;
    light_ai::speech::SqliteFreeFn free_fn = nullptr;
    const void* const raw_step = ::dlsym( dl, "sqlite3_step" );
    const void* const raw_exp = ::dlsym( dl, "sqlite3_expanded_sql" );
    const void* const raw_free = ::dlsym( dl, "sqlite3_free" );
    std::memcpy( &real_step, &raw_step, sizeof( real_step ) );
    std::memcpy( &expanded_sql, &raw_exp, sizeof( expanded_sql ) );
    std::memcpy( &free_fn, &raw_free, sizeof( free_fn ) );
    bool should_fail = false;
    if ( expanded_sql != nullptr && free_fn != nullptr )
    {
        char* const sql = expanded_sql( stmt );
        if ( sql != nullptr )
        {
            if ( std::strstr( sql, "sqlite_master" ) != nullptr &&
                 std::strstr( sql, busy_target_table_literal( TableIdx ) ) != nullptr )
            {
                should_fail = true;
            }
            free_fn( sql );
        }
    }
    const int rc = ( !should_fail && real_step != nullptr ) ? real_step( stmt ) : test_sqlite_busy;
    (void)::dlclose( dl );
    return rc;
}

template <int TableIdx>
void check_table_exists_busy_for_one_table( TestRun& t, const char* const tag )
{
    const std::string db_path = make_temp_db_path( tag );
    remove_db_files( db_path );

    SqliteConfig cfg {};
    cfg.db_path = db_path.c_str();
    SqliteWalStore store;
    CHECK( t, store.open( cfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "knowledge_schema.sql" ).c_str() ).ok() );

    EpisodicRecord ep {};
    ep.tier0_key = 9001uLL;
    ep.tier1_attr_id = 10u;
    ep.ts_utc_ms = 1767225600000LL;
    ep.clip_id = "busy_ep";
    ep.clip_path = "/var/lib/light_ai/clips/busy_ep.mp4";
    ep.summary = "busy_test";
    ep.source_trust = SourceTrust::SensorObserved;
    int64_t ep_id = 0;
    CHECK( t, store.insert_episode( ep, ep_id ).ok() );

    KnowledgeRecord kn {};
    kn.tier0_key = 9002uLL;
    kn.tier1_attr_id = 10u;
    kn.subject = "busy_subj";
    kn.predicate = "is";
    kn.object = "obj";
    kn.updated_utc_ms = 1767225600000LL;
    kn.source_trust = SourceTrust::SensorObserved;
    int64_t fact_id = 0;
    CHECK( t, store.insert_knowledge( kn, fact_id ).ok() );

    const std::string link_sql =
        "INSERT INTO attractor_links(tier0_key, tier1_attr_id, fact_id, weight_q15) VALUES (9003, 10, " +
        std::to_string( fact_id ) + ", 4321);";
    CHECK( t, store.exec_schema( link_sql ).ok() );

    // Establish prior generation mark = 3.
    const std::array<light_ai::speech::Tier1RemapPair, 1> seed_pair = { { { 99u, 99u } } };
    bool applied = false;
    CHECK( t, store.apply_tier1_remap_batch( 3uLL, seed_pair.data(), seed_pair.size(), applied ).ok() );
    CHECK( t, applied );

    // Inject SQLITE_BUSY on sqlite_master lookup for the selected table only.
    const light_ai::speech::SqliteWalStoreTestPeer peer { store };
    auto& lib = peer.lib();
    const light_ai::speech::SqliteStepFn orig_step = lib.step;
    lib.step = &busy_step_on_master_table<TableIdx>;

    const std::array<light_ai::speech::Tier1RemapPair, 1> remap_pair = { { { 10u, 20u } } };
    applied = true;
    const Status busy_st = store.apply_tier1_remap_batch( 4uLL, remap_pair.data(), remap_pair.size(), applied );
    lib.step = orig_step;

    CHECK( t, !busy_st.ok() );
    CHECK( t, !applied );

    // Transaction must have rolled back: all three tables still hold 10 and generation mark stays 3.
    EpisodicRecord out_ep {};
    CHECK( t, store.get_episode( ep_id, false, out_ep ).ok() );
    CHECK_EQ( t, out_ep.tier1_attr_id, 10u );

    KnowledgeRecord out_kn {};
    CHECK( t, store.get_knowledge( fact_id, false, out_kn ).ok() );
    CHECK_EQ( t, out_kn.tier1_attr_id, 10u );

    int32_t w = 0;
    CHECK( t, store.query_attractor_link_weight( 9003uLL, 10u, fact_id, w ).ok() );
    CHECK_EQ( t, w, 4321 );

    uint64_t meta_gen = 0uLL;
    CHECK( t, store.query_schema_meta_u64( light_ai::speech::kMetaLastRemapBionGenId, meta_gen ).ok() );
    CHECK_EQ( t, meta_gen, 3uLL );

    // Retry with real sqlite3_step succeeds and remaps all three tables to 20.
    CHECK( t, store.apply_tier1_remap_batch( 4uLL, remap_pair.data(), remap_pair.size(), applied ).ok() );
    CHECK( t, applied );
    CHECK( t, store.get_episode( ep_id, false, out_ep ).ok() );
    CHECK_EQ( t, out_ep.tier1_attr_id, 20u );
    CHECK( t, store.get_knowledge( fact_id, false, out_kn ).ok() );
    CHECK_EQ( t, out_kn.tier1_attr_id, 20u );
    CHECK( t, store.query_attractor_link_weight( 9003uLL, 20u, fact_id, w ).ok() );
    CHECK_EQ( t, w, 4321 );
    CHECK( t, store.query_schema_meta_u64( light_ai::speech::kMetaLastRemapBionGenId, meta_gen ).ok() );
    CHECK_EQ( t, meta_gen, 4uLL );

    store.close();
    remove_db_files( db_path );
}

void test_apply_tier1_remap_table_exists_busy_rolls_back( TestRun& t )
{
    check_table_exists_busy_for_one_table<0>( t, "remap_busy_episodes" );
    check_table_exists_busy_for_one_table<1>( t, "remap_busy_knowledge" );
    check_table_exists_busy_for_one_table<2>( t, "remap_busy_attractor_links" );
}

void test_apply_tier1_remap_identity_plus_dup_and_bridge_dedup( TestRun& t )
{
    // 1. MemoryIndexBridge::collect_live_tier1_attrs deduplicates shared tier1_attr_id without allocating.
    MemoryIndexBridge bridge;
    MemoryBridgeEntry e1 {};
    e1.tier0_key = 0xA001uLL;
    e1.tier1_attr_id = 42u;
    e1.sqlite_rowid = 1;
    e1.source_trust = 1u;
    e1.occupied = true;
    MemoryBridgeEntry e2 = e1;
    e2.tier0_key = 0xA002uLL;
    e2.tier1_attr_id = 43u;
    e2.sqlite_rowid = 2;
    MemoryBridgeEntry e3 = e1;
    e3.tier0_key = 0xA003uLL;
    e3.tier1_attr_id = 77u;
    e3.sqlite_rowid = 3;
    MemoryBridgeEntry evicted {};
    bool did_evict = false;
    CHECK( t, bridge.insert_or_evict( e1, evicted, did_evict ).ok() );
    CHECK( t, bridge.insert_or_evict( e2, evicted, did_evict ).ok() );
    CHECK( t, bridge.insert_or_evict( e3, evicted, did_evict ).ok() );
    // Two occupied episodes sharing tier1_attr_id == 42 must be deduplicated by collect_live_tier1_attrs().
    const light_ai::app::MemoryIndexBridgeTestPeer bpeer { bridge };
    bpeer.set_entry_tier1_attr( 1u, 42u );
    std::array<light_ai::app::Tier1RemapPair, 8> collected {};
    const size_t n_attrs = bridge.collect_live_tier1_attrs( collected.data(), collected.size() );
    CHECK_EQ( t, n_attrs, static_cast<size_t>( 2u ) );
    CHECK( t, collected[0].old_attr_id != collected[1].old_attr_id );
    CHECK( t, ( collected[0].old_attr_id == 42u && collected[1].old_attr_id == 77u ) ||
                  ( collected[0].old_attr_id == 77u && collected[1].old_attr_id == 42u ) );

    // 2. Contradictory batch {{10, 10}, {10, 20}} must be rejected with Errc::Invalid before any write.
    const std::string db_path = make_temp_db_path( "remap_identity_dup" );
    remove_db_files( db_path );
    SqliteConfig cfg {};
    cfg.db_path = db_path.c_str();
    SqliteWalStore store;
    CHECK( t, store.open( cfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );

    EpisodicRecord ep {};
    ep.tier0_key = 6001uLL;
    ep.tier1_attr_id = 10u;
    ep.ts_utc_ms = 1767225600000LL;
    ep.clip_id = "id_dup_ep";
    ep.clip_path = "/var/lib/light_ai/clips/id_dup_ep.mp4";
    ep.summary = "id_dup";
    ep.source_trust = SourceTrust::SensorObserved;
    int64_t ep_id = 0;
    CHECK( t, store.insert_episode( ep, ep_id ).ok() );

    const std::array<light_ai::speech::Tier1RemapPair, 2> bad_pairs = { { { 10u, 10u }, { 10u, 20u } } };
    bool applied = true;
    const Status st = store.apply_tier1_remap_batch( 2uLL, bad_pairs.data(), bad_pairs.size(), applied );
    CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::Invalid ) );
    CHECK( t, !applied );

    EpisodicRecord out_ep {};
    CHECK( t, store.get_episode( ep_id, false, out_ep ).ok() );
    CHECK_EQ( t, out_ep.tier1_attr_id, 10u );
    uint64_t meta_gen = 0uLL;
    CHECK_EQ( t, static_cast<int>( store.query_schema_meta_u64( light_ai::speech::kMetaLastRemapBionGenId, meta_gen ).code() ),
              static_cast<int>( Errc::Absent ) );

    store.close();
    remove_db_files( db_path );
}

} // namespace

void test_sqlite( TestRun& t )
{
    test_schema_and_wal_pragmas( t );
    test_episodic_recall_and_injection( t );
    test_knowledge_quarantine_and_check_constraints( t );
    test_wal_sigkill_crash_recovery( t );
    test_error_path_non_mutation( t );
    test_memory_index_bridge_ops( t );
    test_memory_index_bridge_capacity_and_erase_churn( t );
    test_is_self_voice_roundtrip_and_constraints( t );
    test_promote_sensor_observed_token_and_usability( t );
    test_wal_hook_accounting_and_budget( t );
    test_wal_autocheckpoint_bounds_wal_file( t );
    test_wal_budget_utc_day_rollover_and_persistence( t );
    test_insert_knowledge_curator_token_required( t );
    test_schema_v1_to_v2_migration_and_modality( t );
    test_apply_tier1_remap_batch_swap_chain_and_idempotency( t );
    test_apply_tier1_remap_identity_and_unreadable_mark( t );
    test_apply_tier1_remap_attractor_links_collision_merge( t );
    test_apply_tier1_remap_table_exists_busy_rolls_back( t );
    test_apply_tier1_remap_identity_plus_dup_and_bridge_dedup( t );
}
