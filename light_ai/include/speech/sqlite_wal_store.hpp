// SPDX-License-Identifier: MIT
// include/speech/sqlite_wal_store.hpp
// Tier 2 CLS SQLite3 WAL store loaded dynamically via dlopen("libsqlite3.so.0").
// Compiled strictly into light-ai-voice and light_ai_tests (never light_ai or light-ai-telemetry).

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace light_ai::speech
{

inline constexpr uint32_t kMaxTier1AttractorId = 65535u;
inline constexpr size_t kMaxClipIdLength = 96u;
inline constexpr size_t kMaxClipPathLength = 511u;
inline constexpr int32_t kMaxConfidenceQ15 = 32767;
inline constexpr uint64_t kDailyWalWafBudgetBytes = 5ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr int64_t kSecondsPerUtcDay = 86400;
inline constexpr int kWalCheckpointPassive = 0;
inline constexpr int kWalCheckpointTruncate = 3;
inline constexpr uint64_t kEpisodicSchemaVersionV2 = 2u;
inline constexpr const char* kMetaLastRemapBionGenId = "last_remap_bion_gen_id";

struct Tier1RemapPair
{
    uint32_t old_attr_id = 0u;
    uint32_t new_attr_id = 0u;
};

using UnixSecClockFn = int64_t ( * )( const void* ) noexcept;

enum class SourceTrust : uint8_t
{
    CuratorVerified = 0u,
    SensorObserved = 1u,
    SelfConsolidated = 2u,
    UntrustedWeb = 3u,
};

const char* source_trust_cstr( SourceTrust trust ) noexcept;
bool parse_source_trust( std::string_view text, SourceTrust& out ) noexcept;
bool is_valid_source_trust( SourceTrust trust ) noexcept;

enum class ContextModality : uint8_t
{
    kVoice = 0u,
    kVision = 1u,
    kFused = 2u,
};

const char* context_modality_cstr( ContextModality modality ) noexcept;
bool parse_context_modality( std::string_view text, ContextModality& out ) noexcept;
bool is_valid_context_modality( ContextModality modality ) noexcept;

struct SqliteConfig
{
    const char* db_path = nullptr;
    const char* soname = "libsqlite3.so.0";
    int busy_timeout_ms = 2000;
    int wal_autocheckpoint_pages = 1000;
    bool run_quick_check = true;
    bool create_if_missing = true;
    uint64_t daily_wal_waf_budget_bytes = kDailyWalWafBudgetBytes;
    UnixSecClockFn clock_fn = nullptr;
    const void* clock_ctx = nullptr;
};

struct EpisodicRecord
{
    int64_t episode_id = 0;
    uint64_t tier0_key = 0u;
    uint32_t tier1_attr_id = 0u;
    int64_t ts_utc_ms = 0;
    std::string clip_id;
    std::string clip_path;
    uint8_t clip_codec = 0u;
    int64_t start_pts_us = 0;
    int64_t end_pts_us = 0;
    uint32_t frames_encoded = 0u;
    uint64_t bytes_written = 0u;
    std::string summary;
    uint32_t payload_crc32c = 0u;
    SourceTrust source_trust = SourceTrust::SensorObserved;
    bool quarantined = false;
    bool is_self_voice = false;
    ContextModality context_modality = ContextModality::kVoice;
};

struct KnowledgeRecord
{
    int64_t fact_id = 0;
    uint64_t tier0_key = 0u;
    uint32_t tier1_attr_id = 0u;
    std::string subject;
    std::string predicate;
    std::string object;
    int32_t confidence_q15 = kMaxConfidenceQ15;
    int64_t updated_utc_ms = 0;
    uint32_t payload_crc32c = 0u;
    SourceTrust source_trust = SourceTrust::SensorObserved;
    bool quarantined = false;
};

uint32_t compute_episode_crc32c( const EpisodicRecord& rec ) noexcept;
uint32_t compute_knowledge_crc32c( const KnowledgeRecord& rec ) noexcept;
bool is_episode_consolidatable( const EpisodicRecord& rec, bool allow_self_voice = false ) noexcept;
bool is_episode_modality_match( const EpisodicRecord& rec, ContextModality expected ) noexcept;

using SqliteOpenV2Fn = int ( * )( const char*, void**, int, const char* );
using SqliteCloseV2Fn = int ( * )( void* );
using SqliteExecFn = int ( * )( void*, const char*, int ( * )( void*, int, char**, char** ), void*, char** );
using SqliteFreeFn = void ( * )( void* );
using SqliteBusyTimeoutFn = int ( * )( void*, int );
using SqlitePrepareV2Fn = int ( * )( void*, const char*, int, void**, const char** );
using SqliteFinalizeFn = int ( * )( void* );
using SqliteStepFn = int ( * )( void* );
using SqliteBindInt64Fn = int ( * )( void*, int, int64_t );
using SqliteBindTextFn = int ( * )( void*, int, const char*, int, void ( * )( void* ) );
using SqliteColumnInt64Fn = int64_t ( * )( void*, int );
using SqliteColumnTextFn = const unsigned char* ( * )( void*, int );
using SqliteColumnBytesFn = int ( * )( void*, int );
using SqliteLastInsertRowidFn = int64_t ( * )( void* );
using SqliteWalCheckpointV2Fn = int ( * )( void*, const char*, int, int*, int* );
using SqliteWalHookCb = int ( * )( void*, void*, const char*, int );
using SqliteWalHookFn = void* ( * )( void*, SqliteWalHookCb, void* );

class SqliteLibHandle : private NonMovable<SqliteLibHandle>
{
public:
    SqliteLibHandle() noexcept = default;
    ~SqliteLibHandle() noexcept { unload(); }

    Status load( const char* soname = "libsqlite3.so.0" ) noexcept;
    void unload() noexcept;
    bool loaded() const noexcept { return dl_handle_ != nullptr; }

public:
    SqliteOpenV2Fn open_v2 = nullptr;
    SqliteCloseV2Fn close_v2 = nullptr;
    SqliteExecFn exec = nullptr;
    SqliteFreeFn free_fn = nullptr;
    SqliteBusyTimeoutFn busy_timeout = nullptr;
    SqlitePrepareV2Fn prepare_v2 = nullptr;
    SqliteFinalizeFn finalize = nullptr;
    SqliteStepFn step = nullptr;
    SqliteBindInt64Fn bind_int64 = nullptr;
    SqliteBindTextFn bind_text = nullptr;
    SqliteColumnInt64Fn column_int64 = nullptr;
    SqliteColumnTextFn column_text = nullptr;
    SqliteColumnBytesFn column_bytes = nullptr;
    SqliteLastInsertRowidFn last_insert_rowid = nullptr;
    SqliteWalCheckpointV2Fn wal_checkpoint_v2 = nullptr;
    SqliteWalHookFn wal_hook = nullptr;

private:
    void* dl_handle_ = nullptr;
};

class SqliteStmtGuard : private NonMovable<SqliteStmtGuard>
{
public:
    SqliteStmtGuard( const SqliteLibHandle& lib, void* const stmt ) noexcept : lib_( &lib ), stmt_( stmt ) {}
    ~SqliteStmtGuard() noexcept
    {
        if ( stmt_ != nullptr && lib_ != nullptr && lib_->finalize != nullptr )
        {
            (void)lib_->finalize( stmt_ );
        }
    }

    void* get() const noexcept { return stmt_; }

private:
    const SqliteLibHandle* lib_ = nullptr;
    void* stmt_ = nullptr;
};

struct SqliteWalStoreTestPeer;

class SqliteWalStore : private NonMovable<SqliteWalStore>
{
    friend struct SqliteWalStoreTestPeer;

public:
    SqliteWalStore() noexcept = default;
    ~SqliteWalStore() noexcept { close(); }

    Status open( const SqliteConfig& cfg );
    void close() noexcept;
    bool is_open() const noexcept { return db_ != nullptr; }
    const std::string& db_path() const noexcept { return db_path_; }

    Status exec_schema( std::string_view sql );
    Status exec_schema_file( const char* sql_path );

    Status begin_transaction() noexcept;
    Status commit_transaction() noexcept;
    Status rollback_transaction() noexcept;

    Status query_journal_mode( std::string& out_mode );
    Status query_quick_check( bool& out_ok );
    Status wal_checkpoint( int mode, int& out_log_frames, int& out_checkpointed_frames ) noexcept;
    Status vacuum_into( const std::string& dest_path ) noexcept;
    Status verify_db_file_quick_check( const char* db_path, bool& out_ok );
    Status query_schema_meta_u64( const char* key, uint64_t& out_value ) noexcept;

    Status insert_episode( const EpisodicRecord& rec, int64_t& out_rowid ) noexcept;
    Status get_episode( int64_t episode_id, bool include_quarantined, EpisodicRecord& out_record );
    Status lookup_episode_by_tier0_key( uint64_t tier0_key, bool include_quarantined, EpisodicRecord& out_record );
    Status lookup_episode_by_tier1_attr( uint32_t tier1_attr_id, bool include_quarantined, EpisodicRecord& out_record );
    Status lookup_episode_by_clip_path( std::string_view clip_path, bool include_quarantined, EpisodicRecord& out_record );

    Status insert_knowledge( const KnowledgeRecord& rec, int64_t& out_rowid, bool curator_verified_token = false ) noexcept;
    Status get_knowledge( int64_t fact_id, bool include_quarantined, KnowledgeRecord& out_record );
    Status lookup_knowledge_by_tier0_key( uint64_t tier0_key, bool include_quarantined, KnowledgeRecord& out_record );
    Status promote_knowledge_trust( int64_t fact_id, SourceTrust new_trust, bool curator_verified_token );
    Status apply_tier1_remap_batch( uint64_t bion_generation_id,
                                    const Tier1RemapPair* pairs,
                                    size_t pair_count,
                                    bool& out_applied ) noexcept;
    Status query_attractor_link_weight( uint64_t tier0_key,
                                        uint32_t tier1_attr_id,
                                        int64_t fact_id,
                                        int32_t& out_weight_q15 ) noexcept;

    // Cumulative UTC-day WAL bytes observed via sqlite3_wal_hook (persisted in schema_meta and preserved across close).
    uint64_t estimated_wal_bytes_written() const noexcept
    {
        return estimated_wal_bytes_.load( std::memory_order_relaxed );
    }
    void record_wal_pages( int n_pages ) noexcept;
    void on_wal_hook( void* db, const char* db_name, int n_pages ) noexcept;

private:
    Status configure_wal_connection( const SqliteConfig& cfg );
    Status query_page_size( uint64_t& out_page_size );
    int64_t current_utc_day() const noexcept;
    void load_wal_budget_meta( int64_t today_utc_day ) noexcept;
    void persist_wal_budget_meta() noexcept;
    void close_internal( bool persist_meta ) noexcept;
    Status check_wal_budget() noexcept;
    Status ensure_episodic_schema_v2() noexcept;
    Status exec_pragma_text( const char* pragma_sql, std::string& out_value );
    Status exec_simple_sql( const char* sql ) noexcept;
    Status read_episode_row( void* stmt, EpisodicRecord& out_record ) const;
    Status read_knowledge_row( void* stmt, KnowledgeRecord& out_record ) const;
    Status apply_remap_tables_tx( const Tier1RemapPair* pairs, size_t pair_count,
                                  uint64_t bion_generation_id ) noexcept;

private:
    SqliteLibHandle lib_ {};
    void* db_ = nullptr;
    std::string db_path_;
    uint64_t page_size_ = 0u;
    int wal_autocheckpoint_pages_ = 1000;
    uint64_t daily_wal_waf_budget_bytes_ = kDailyWalWafBudgetBytes;
    UnixSecClockFn clock_fn_ = nullptr;
    const void* clock_ctx_ = nullptr;
    std::atomic<bool> in_wal_hook_ { false };
    std::atomic<bool> suppress_wal_accounting_ { false };
    std::atomic<int64_t> wal_budget_utc_day_ { 0 };
    std::atomic<uint64_t> last_wal_pages_ { 0u };
    std::atomic<uint64_t> estimated_wal_bytes_ { 0u };
};

} // namespace light_ai::speech
