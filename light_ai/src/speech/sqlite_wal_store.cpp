// SPDX-License-Identifier: MIT
// src/speech/sqlite_wal_store.cpp
// Dynamic dlopen("libsqlite3.so.0") Tier 2 CLS SQLite3 WAL store implementation.

#include <algorithm>
#include <array>
#include <bitset>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/bit_cast.hpp"
#include "core/crc32c.hpp"
#include "core/file_io.hpp"
#include "speech/sqlite_wal_store.hpp"

namespace light_ai::speech
{
namespace
{

constexpr int kSqliteOk = 0;
constexpr int kSqliteConstraint = 19;
constexpr int kSqlitePrimaryCodeMask = 0xff;
constexpr int kSqliteRow = 100;
constexpr int kSqliteDone = 101;
constexpr int kSqliteOpenReadWrite = 0x00000002;
constexpr int kSqliteOpenCreate = 0x00000004;
constexpr int kSqliteOpenFullMutex = 0x00010000;
constexpr size_t kMaxSchemaBytes = 1024u * 1024u;
constexpr int kMaxInt32 = std::numeric_limits<int>::max();
constexpr int64_t kMaxInt64 = std::numeric_limits<int64_t>::max();
constexpr int64_t kMaxUint32AsInt64 = static_cast<int64_t>( std::numeric_limits<uint32_t>::max() );
constexpr uint64_t kWalFrameHeaderBytes = 24u;
constexpr uint64_t kMinSqlitePageSize = 512u;
constexpr uint64_t kMaxSqlitePageSize = 65536u;
constexpr const char* kMetaWalBudgetUtcDay = "wal_budget_utc_day";
constexpr const char* kMetaWalBudgetBytesUsed = "wal_budget_bytes_used";
constexpr int kSqliteOpenReadOnlyFlag = 0x00000001;

int wal_hook_cb( void* const user, void* const db, const char* const db_name, const int n_pages ) noexcept
{
    if ( user != nullptr )
    {
        auto* const store = static_cast<SqliteWalStore*>( user );
        store->on_wal_hook( db, db_name, n_pages );
    }
    return kSqliteOk;
}

void ( *sqlite_transient_dtor() noexcept )( void* )
{
    const std::uintptr_t sentinel = ~static_cast<std::uintptr_t>( 0u );
    void ( *fn )( void* ) = nullptr;
    static_assert( sizeof( fn ) == sizeof( sentinel ), "function pointer size mismatch" );
    std::memcpy( &fn, &sentinel, sizeof( fn ) );
    return fn;
}

template <typename Fn>
bool load_sym( void* const handle, const char* const name, Fn& out ) noexcept
{
    const void* const sym = ::dlsym( handle, name );
    if ( sym == nullptr )
    {
        return false;
    }
    static_assert( sizeof( out ) == sizeof( sym ), "dlsym pointer size mismatch" );
    std::memcpy( &out, &sym, sizeof( out ) );
    return true;
}

bool equals_ascii_ci( const std::string_view a, const std::string_view b ) noexcept
{
    if ( a.size() != b.size() )
    {
        return false;
    }
    return std::equal( a.begin(), a.end(), b.begin(), []( const char ca, const char cb ) noexcept {
        const auto ua = static_cast<unsigned char>( ca );
        const auto ub = static_cast<unsigned char>( cb );
        return std::tolower( ua ) == std::tolower( ub );
    } );
}

std::string read_col_string( const SqliteLibHandle& lib, void* const stmt, const int col )
{
    const unsigned char* const raw = lib.column_text( stmt, col );
    const int nbytes = lib.column_bytes( stmt, col );
    if ( raw == nullptr || nbytes <= 0 )
    {
        return {};
    }
    return std::string( reinterpret_cast<const char*>( raw ), static_cast<size_t>( nbytes ) );
}

bool bind_str_param( const SqliteLibHandle& lib, void* const stmt, const int idx, const std::string_view text ) noexcept
{
    if ( text.size() > static_cast<size_t>( kMaxInt32 ) )
    {
        return false;
    }
    const char* const ptr = text.empty() ? "" : text.data();
    const int rc = lib.bind_text( stmt, idx, ptr, static_cast<int>( text.size() ), sqlite_transient_dtor() );
    return rc == kSqliteOk;
}

uint32_t crc_append_field( const uint32_t prev, const std::string_view field ) noexcept
{
    const uint8_t sep = 0x1Fu;
    uint32_t crc = prev;
    if ( !field.empty() )
    {
        crc = core::crc32c_update( crc, field.data(), field.size() );
    }
    return core::crc32c_update( crc, &sep, sizeof( sep ) );
}

bool is_safe_vacuum_path( const std::string_view path ) noexcept
{
    if ( path.empty() || path.size() > 1024u )
    {
        return false;
    }
    for ( const char ch : path )
    {
        const unsigned char u = static_cast<unsigned char>( ch );
        if ( u < 0x20u || u == 0x7Fu || ch == '\'' || ch == ';' )
        {
            return false;
        }
    }
    return true;
}

bool table_has_column( const SqliteLibHandle& lib,
                       void* const db,
                       const char* const pragma_sql,
                       const std::string_view col_name,
                       bool& out_table_exists,
                       bool& out_has_col ) noexcept
{
    void* raw_stmt = nullptr;
    const int prep_rc = lib.prepare_v2( db, pragma_sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        return false;
    }
    const SqliteStmtGuard guard( lib, raw_stmt );
    bool exists = false;
    bool found = false;
    int step_rc = lib.step( guard.get() );
    while ( step_rc == kSqliteRow )
    {
        exists = true;
        const unsigned char* const name_ptr = lib.column_text( guard.get(), 1 );
        const int name_len = lib.column_bytes( guard.get(), 1 );
        if ( name_ptr != nullptr && name_len >= 0 )
        {
            const std::string_view cur( reinterpret_cast<const char*>( name_ptr ), static_cast<size_t>( name_len ) );
            if ( cur == col_name )
            {
                found = true;
            }
        }
        step_rc = lib.step( guard.get() );
    }
    if ( step_rc != kSqliteDone )
    {
        return false;
    }
    out_table_exists = exists;
    out_has_col = found;
    return true;
}

bool validate_episode_input( const EpisodicRecord& rec ) noexcept
{
    if ( rec.tier0_key == 0u || rec.tier1_attr_id > kMaxTier1AttractorId || rec.ts_utc_ms < 0 )
    {
        return false;
    }
    if ( rec.clip_id.size() > kMaxClipIdLength || rec.clip_path.size() > kMaxClipPathLength )
    {
        return false;
    }
    if ( rec.clip_codec > 1u || rec.end_pts_us < rec.start_pts_us ||
         !is_valid_source_trust( rec.source_trust ) || !is_valid_context_modality( rec.context_modality ) )
    {
        return false;
    }
    if ( rec.bytes_written > static_cast<uint64_t>( kMaxInt64 ) )
    {
        return false;
    }
    const uint32_t expected_crc = compute_episode_crc32c( rec );
    return rec.payload_crc32c == 0u || rec.payload_crc32c == expected_crc;
}

bool validate_knowledge_input( const KnowledgeRecord& rec ) noexcept
{
    if ( rec.tier0_key == 0u || rec.tier1_attr_id > kMaxTier1AttractorId || rec.updated_utc_ms < 0 )
    {
        return false;
    }
    if ( rec.subject.empty() || rec.predicate.empty() )
    {
        return false;
    }
    if ( rec.confidence_q15 < 0 || rec.confidence_q15 > kMaxConfidenceQ15 || !is_valid_source_trust( rec.source_trust ) )
    {
        return false;
    }
    const uint32_t expected_crc = compute_knowledge_crc32c( rec );
    return rec.payload_crc32c == 0u || rec.payload_crc32c == expected_crc;
}

bool bind_episode_insert_stmt( const SqliteLibHandle& lib,
                               void* const stmt,
                               const EpisodicRecord& rec,
                               const uint32_t crc,
                               const bool eff_quarantined ) noexcept
{
    const bool ok_a = lib.bind_int64( stmt, 1, core::bit_cast<int64_t>( rec.tier0_key ) ) == kSqliteOk &&
                      lib.bind_int64( stmt, 2, static_cast<int64_t>( rec.tier1_attr_id ) ) == kSqliteOk &&
                      lib.bind_int64( stmt, 3, rec.ts_utc_ms ) == kSqliteOk &&
                      bind_str_param( lib, stmt, 4, rec.clip_id ) &&
                      bind_str_param( lib, stmt, 5, rec.clip_path ) &&
                      lib.bind_int64( stmt, 6, static_cast<int64_t>( rec.clip_codec ) ) == kSqliteOk;
    if ( !ok_a )
    {
        return false;
    }
    return lib.bind_int64( stmt, 7, rec.start_pts_us ) == kSqliteOk &&
           lib.bind_int64( stmt, 8, rec.end_pts_us ) == kSqliteOk &&
           lib.bind_int64( stmt, 9, static_cast<int64_t>( rec.frames_encoded ) ) == kSqliteOk &&
           lib.bind_int64( stmt, 10, static_cast<int64_t>( rec.bytes_written ) ) == kSqliteOk &&
           bind_str_param( lib, stmt, 11, rec.summary ) &&
           lib.bind_int64( stmt, 12, static_cast<int64_t>( crc ) ) == kSqliteOk &&
           bind_str_param( lib, stmt, 13, source_trust_cstr( rec.source_trust ) ) &&
           lib.bind_int64( stmt, 14, eff_quarantined ? 1 : 0 ) == kSqliteOk &&
           lib.bind_int64( stmt, 15, rec.is_self_voice ? 1 : 0 ) == kSqliteOk &&
           bind_str_param( lib, stmt, 16, context_modality_cstr( rec.context_modality ) );
}

bool bind_knowledge_insert_stmt( const SqliteLibHandle& lib,
                                 void* const stmt,
                                 const KnowledgeRecord& rec,
                                 const uint32_t crc,
                                 const bool eff_quarantined ) noexcept
{
    const bool ok_a = lib.bind_int64( stmt, 1, core::bit_cast<int64_t>( rec.tier0_key ) ) == kSqliteOk &&
                      lib.bind_int64( stmt, 2, static_cast<int64_t>( rec.tier1_attr_id ) ) == kSqliteOk &&
                      bind_str_param( lib, stmt, 3, rec.subject ) &&
                      bind_str_param( lib, stmt, 4, rec.predicate ) &&
                      bind_str_param( lib, stmt, 5, rec.object );
    if ( !ok_a )
    {
        return false;
    }
    return lib.bind_int64( stmt, 6, static_cast<int64_t>( rec.confidence_q15 ) ) == kSqliteOk &&
           lib.bind_int64( stmt, 7, rec.updated_utc_ms ) == kSqliteOk &&
           lib.bind_int64( stmt, 8, static_cast<int64_t>( crc ) ) == kSqliteOk &&
           bind_str_param( lib, stmt, 9, source_trust_cstr( rec.source_trust ) ) &&
           lib.bind_int64( stmt, 10, eff_quarantined ? 1 : 0 ) == kSqliteOk;
}

bool in_u32_range( const int64_t v ) noexcept
{
    return v >= 0 && v <= kMaxUint32AsInt64;
}

Status read_schema_meta_u64( const SqliteLibHandle& lib, void* const db, const char* const key, uint64_t& out_val ) noexcept
{
    if ( db == nullptr || key == nullptr || lib.prepare_v2 == nullptr || lib.step == nullptr )
    {
        return make_status( Errc::Invalid, "sqlite_meta_invalid" );
    }
    constexpr const char* sql = "SELECT value FROM schema_meta WHERE key = ?1 LIMIT 1;";
    void* raw_stmt = nullptr;
    const int prep_rc = lib.prepare_v2( db, sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        return sdk_status( Errc::Failed, "sqlite_meta_prepare", prep_rc );
    }
    const SqliteStmtGuard guard( lib, raw_stmt );
    if ( !bind_str_param( lib, guard.get(), 1, key ) )
    {
        return make_status( Errc::Failed, "sqlite_meta_bind" );
    }
    const int step_rc = lib.step( guard.get() );
    if ( step_rc == kSqliteDone )
    {
        return make_status( Errc::Absent, "sqlite_meta_absent" );
    }
    if ( step_rc != kSqliteRow )
    {
        return sdk_status( Errc::Failed, "sqlite_meta_step", step_rc );
    }
    const unsigned char* const raw = lib.column_text( guard.get(), 0 );
    const int nbytes = lib.column_bytes( guard.get(), 0 );
    if ( raw == nullptr || nbytes <= 0 )
    {
        return make_status( Errc::Failed, "sqlite_meta_corrupt" );
    }
    const char* const begin = reinterpret_cast<const char*>( raw );
    const char* const end = begin + nbytes;
    uint64_t parsed = 0u;
    const auto res = std::from_chars( begin, end, parsed );
    if ( res.ec != std::errc {} || res.ptr != end )
    {
        return make_status( Errc::Failed, "sqlite_meta_corrupt" );
    }
    out_val = parsed;
    return Status {};
}

Status write_schema_meta_u64( const SqliteLibHandle& lib,
                              void* const db,
                              const char* const key,
                              const uint64_t val ) noexcept
{
    if ( db == nullptr || key == nullptr || lib.prepare_v2 == nullptr || lib.bind_text == nullptr ||
         lib.step == nullptr )
    {
        return make_status( Errc::Invalid, "sqlite_write_schema_meta_invalid" );
    }
    std::array<char, 32> buf {};
    const auto conv = std::to_chars( buf.data(), buf.data() + buf.size(), val );
    if ( conv.ec != std::errc {} )
    {
        return make_status( Errc::Failed, "sqlite_write_schema_meta_fmt" );
    }
    constexpr const char* sql = "INSERT OR REPLACE INTO schema_meta(key, value) VALUES(?1, ?2);";
    void* raw_stmt = nullptr;
    const int prep_rc = lib.prepare_v2( db, sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        return sdk_status( Errc::Failed, "sqlite_prepare_write_meta", prep_rc );
    }
    const SqliteStmtGuard guard( lib, raw_stmt );
    const std::string_view val_view( buf.data(), static_cast<size_t>( conv.ptr - buf.data() ) );
    const bool bound = bind_str_param( lib, guard.get(), 1, key ) && bind_str_param( lib, guard.get(), 2, val_view );
    if ( !bound )
    {
        return make_status( Errc::Failed, "sqlite_bind_write_meta_failed" );
    }
    const int step_rc = lib.step( guard.get() );
    if ( step_rc != kSqliteDone )
    {
        return sdk_status( Errc::Failed, "sqlite_step_write_meta", step_rc );
    }
    return Status {};
}

Status sqlite_table_exists( const SqliteLibHandle& lib,
                            void* const db,
                            const char* const table_name,
                            bool& out_exists ) noexcept
{
    out_exists = false;
    if ( db == nullptr || table_name == nullptr || lib.prepare_v2 == nullptr || lib.bind_text == nullptr ||
         lib.step == nullptr )
    {
        return make_status( Errc::Invalid, "sqlite_table_exists_invalid" );
    }
    constexpr const char* sql = "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1 LIMIT 1;";
    void* raw_stmt = nullptr;
    const int prep_rc = lib.prepare_v2( db, sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        return sdk_status( Errc::Failed, "sqlite_prepare_table_exists", prep_rc );
    }
    const SqliteStmtGuard guard( lib, raw_stmt );
    const int bind_rc = lib.bind_text( guard.get(), 1, table_name, -1, sqlite_transient_dtor() );
    if ( bind_rc != kSqliteOk )
    {
        return sdk_status( Errc::Failed, "sqlite_bind_table_exists", bind_rc );
    }
    const int step_rc = lib.step( guard.get() );
    if ( step_rc == kSqliteRow )
    {
        out_exists = true;
        return Status {};
    }
    if ( step_rc == kSqliteDone )
    {
        out_exists = false;
        return Status {};
    }
    return sdk_status( Errc::Failed, "sqlite_step_table_exists", step_rc );
}

Status validate_tier1_remap_pairs( const Tier1RemapPair* const pairs, const size_t pair_count ) noexcept
{
    if ( pair_count > 0u && pairs == nullptr )
    {
        return make_status( Errc::Invalid, "sqlite_remap_null_pairs" );
    }
    std::bitset<kMaxTier1AttractorId + 1u> seen_old {};
    for ( size_t i = 0u; i < pair_count; ++i )
    {
        if ( pairs[i].old_attr_id > kMaxTier1AttractorId || pairs[i].new_attr_id > kMaxTier1AttractorId )
        {
            return make_status( Errc::Invalid, "sqlite_remap_attr_out_of_range" );
        }
        if ( seen_old.test( pairs[i].old_attr_id ) )
        {
            return make_status( Errc::Invalid, "sqlite_remap_duplicate_old_id" );
        }
        seen_old.set( pairs[i].old_attr_id );
    }
    return Status {};
}

Status populate_temp_remap_table( const SqliteLibHandle& lib,
                                  void* const db,
                                  const Tier1RemapPair* const pairs,
                                  const size_t pair_count ) noexcept
{
    constexpr const char* insert_sql = "INSERT INTO _tier1_remap_map(old_id, new_id) VALUES(?1, ?2);";
    for ( size_t i = 0u; i < pair_count; ++i )
    {
        if ( pairs[i].old_attr_id == pairs[i].new_attr_id )
        {
            continue;  // the row stays as it is: do not rewrite it (the daily WAL budget)
        }
        void* raw_row = nullptr;
        const int row_prep = lib.prepare_v2( db, insert_sql, -1, &raw_row, nullptr );
        if ( row_prep != kSqliteOk || raw_row == nullptr )
        {
            return sdk_status( Errc::Failed, "sqlite_prepare_remap_row", row_prep );
        }
        const SqliteStmtGuard row_guard( lib, raw_row );
        const bool bound =
            lib.bind_int64( row_guard.get(), 1, static_cast<int64_t>( pairs[i].old_attr_id ) ) == kSqliteOk &&
            lib.bind_int64( row_guard.get(), 2, static_cast<int64_t>( pairs[i].new_attr_id ) ) == kSqliteOk;
        if ( !bound )
        {
            return make_status( Errc::Failed, "sqlite_bind_remap_row" );
        }
        const int step_rc = lib.step( row_guard.get() );
        if ( ( step_rc & kSqlitePrimaryCodeMask ) == kSqliteConstraint )
        {
            return make_status( Errc::Invalid, "sqlite_remap_duplicate_old_id" );
        }
        if ( step_rc != kSqliteDone )
        {
            return sdk_status( Errc::Failed, "sqlite_step_remap_row", step_rc );
        }
    }
    return Status {};
}

bool write_schema_meta_pair_u64( const SqliteLibHandle& lib,
                                 void* const db,
                                 const char* const key_a,
                                 const uint64_t val_a,
                                 const char* const key_b,
                                 const uint64_t val_b ) noexcept
{
    if ( db == nullptr || key_a == nullptr || key_b == nullptr || lib.prepare_v2 == nullptr || lib.step == nullptr )
    {
        return false;
    }
    std::array<char, 32> buf_a {};
    std::array<char, 32> buf_b {};
    const auto res_a = std::to_chars( buf_a.data(), buf_a.data() + buf_a.size(), val_a );
    const auto res_b = std::to_chars( buf_b.data(), buf_b.data() + buf_b.size(), val_b );
    if ( res_a.ec != std::errc {} || res_b.ec != std::errc {} )
    {
        return false;
    }
    constexpr const char* sql = "INSERT OR REPLACE INTO schema_meta(key, value) VALUES(?1, ?2), (?3, ?4);";
    void* raw_stmt = nullptr;
    if ( lib.prepare_v2( db, sql, -1, &raw_stmt, nullptr ) != kSqliteOk || raw_stmt == nullptr )
    {
        return false;
    }
    const SqliteStmtGuard guard( lib, raw_stmt );
    const std::string_view view_a( buf_a.data(), static_cast<size_t>( res_a.ptr - buf_a.data() ) );
    const std::string_view view_b( buf_b.data(), static_cast<size_t>( res_b.ptr - buf_b.data() ) );
    const bool ok = bind_str_param( lib, guard.get(), 1, key_a ) && bind_str_param( lib, guard.get(), 2, view_a ) &&
                    bind_str_param( lib, guard.get(), 3, key_b ) && bind_str_param( lib, guard.get(), 4, view_b );
    if ( !ok )
    {
        return false;
    }
    return lib.step( guard.get() ) == kSqliteDone;
}

} // namespace

const char* source_trust_cstr( const SourceTrust trust ) noexcept
{
    switch ( trust )
    {
    case SourceTrust::CuratorVerified:
        return "curator_verified";
    case SourceTrust::SensorObserved:
        return "sensor_observed";
    case SourceTrust::SelfConsolidated:
        return "self_consolidated";
    case SourceTrust::UntrustedWeb:
        return "untrusted_web";
    }
    return "untrusted_web";
}

bool is_valid_source_trust( const SourceTrust trust ) noexcept
{
    switch ( trust )
    {
    case SourceTrust::CuratorVerified:
    case SourceTrust::SensorObserved:
    case SourceTrust::SelfConsolidated:
    case SourceTrust::UntrustedWeb:
        return true;
    }
    return false;
}

bool parse_source_trust( const std::string_view text, SourceTrust& out ) noexcept
{
    if ( text == "curator_verified" )
    {
        out = SourceTrust::CuratorVerified;
        return true;
    }
    if ( text == "sensor_observed" )
    {
        out = SourceTrust::SensorObserved;
        return true;
    }
    if ( text == "self_consolidated" )
    {
        out = SourceTrust::SelfConsolidated;
        return true;
    }
    if ( text == "untrusted_web" )
    {
        out = SourceTrust::UntrustedWeb;
        return true;
    }
    return false;
}

const char* context_modality_cstr( const ContextModality modality ) noexcept
{
    switch ( modality )
    {
    case ContextModality::kVoice:
        return "voice";
    case ContextModality::kVision:
        return "vision";
    case ContextModality::kFused:
        return "fused";
    }
    return "voice";
}

bool is_valid_context_modality( const ContextModality modality ) noexcept
{
    switch ( modality )
    {
    case ContextModality::kVoice:
    case ContextModality::kVision:
    case ContextModality::kFused:
        return true;
    }
    return false;
}

bool parse_context_modality( const std::string_view text, ContextModality& out ) noexcept
{
    if ( text == "voice" )
    {
        out = ContextModality::kVoice;
        return true;
    }
    if ( text == "vision" )
    {
        out = ContextModality::kVision;
        return true;
    }
    if ( text == "fused" )
    {
        out = ContextModality::kFused;
        return true;
    }
    return false;
}

bool is_episode_consolidatable( const EpisodicRecord& rec, const bool allow_self_voice ) noexcept
{
    if ( rec.quarantined || rec.source_trust == SourceTrust::UntrustedWeb )
    {
        return false;
    }
    if ( !is_valid_context_modality( rec.context_modality ) )
    {
        return false;
    }
    return allow_self_voice || !rec.is_self_voice;
}

bool is_episode_modality_match( const EpisodicRecord& rec, const ContextModality expected ) noexcept
{
    return is_valid_context_modality( rec.context_modality ) && rec.context_modality == expected;
}

uint32_t compute_episode_crc32c( const EpisodicRecord& rec ) noexcept
{
    uint32_t crc = 0u;
    crc = crc_append_field( crc, rec.clip_id );
    crc = crc_append_field( crc, rec.clip_path );
    crc = crc_append_field( crc, rec.summary );
    return crc;
}

uint32_t compute_knowledge_crc32c( const KnowledgeRecord& rec ) noexcept
{
    uint32_t crc = 0u;
    crc = crc_append_field( crc, rec.subject );
    crc = crc_append_field( crc, rec.predicate );
    crc = crc_append_field( crc, rec.object );
    return crc;
}

Status SqliteLibHandle::load( const char* const soname ) noexcept
{
    if ( soname == nullptr || soname[0] == '\0' )
    {
        return make_status( Errc::Invalid, "sqlite_soname_empty" );
    }
    unload();
    void* const handle = ::dlopen( soname, RTLD_NOW | RTLD_LOCAL );
    if ( handle == nullptr )
    {
        return make_status( Errc::Absent, "sqlite_dlopen_failed" );
    }
    const bool ok_a = load_sym( handle, "sqlite3_open_v2", open_v2 ) &&
                      load_sym( handle, "sqlite3_close_v2", close_v2 ) &&
                      load_sym( handle, "sqlite3_exec", exec ) &&
                      load_sym( handle, "sqlite3_free", free_fn ) &&
                      load_sym( handle, "sqlite3_busy_timeout", busy_timeout ) &&
                      load_sym( handle, "sqlite3_prepare_v2", prepare_v2 ) &&
                      load_sym( handle, "sqlite3_finalize", finalize ) &&
                      load_sym( handle, "sqlite3_step", step );
    const bool ok_b = load_sym( handle, "sqlite3_bind_int64", bind_int64 ) &&
                      load_sym( handle, "sqlite3_bind_text", bind_text ) &&
                      load_sym( handle, "sqlite3_column_int64", column_int64 ) &&
                      load_sym( handle, "sqlite3_column_text", column_text ) &&
                      load_sym( handle, "sqlite3_column_bytes", column_bytes ) &&
                      load_sym( handle, "sqlite3_last_insert_rowid", last_insert_rowid ) &&
                      load_sym( handle, "sqlite3_wal_checkpoint_v2", wal_checkpoint_v2 ) &&
                      load_sym( handle, "sqlite3_wal_hook", wal_hook );
    if ( !ok_a || !ok_b )
    {
        ::dlclose( handle );
        unload();
        return make_status( Errc::Failed, "sqlite_dlsym_missing" );
    }
    dl_handle_ = handle;
    return Status {};
}

void SqliteLibHandle::unload() noexcept
{
    if ( dl_handle_ != nullptr )
    {
        ::dlclose( dl_handle_ );
        dl_handle_ = nullptr;
    }
    open_v2 = nullptr;
    close_v2 = nullptr;
    exec = nullptr;
    free_fn = nullptr;
    busy_timeout = nullptr;
    prepare_v2 = nullptr;
    finalize = nullptr;
    step = nullptr;
    bind_int64 = nullptr;
    bind_text = nullptr;
    column_int64 = nullptr;
    column_text = nullptr;
    column_bytes = nullptr;
    last_insert_rowid = nullptr;
    wal_checkpoint_v2 = nullptr;
    wal_hook = nullptr;
}

Status SqliteWalStore::query_page_size( uint64_t& out_page_size )
{
    std::string text;
    const Status st = exec_pragma_text( "PRAGMA page_size;", text );
    if ( !st.ok() )
    {
        return st;
    }
    uint64_t parsed = 0u;
    const char* const begin = text.data();
    const char* const end = begin + text.size();
    const auto res = std::from_chars( begin, end, parsed );
    if ( res.ec != std::errc {} || res.ptr != end || parsed < kMinSqlitePageSize || parsed > kMaxSqlitePageSize )
    {
        return make_status( Errc::Failed, "sqlite_page_size_invalid" );
    }
    out_page_size = parsed;
    return Status {};
}

Status SqliteWalStore::configure_wal_connection( const SqliteConfig& cfg )
{
    const int bt_rc = lib_.busy_timeout( db_, cfg.busy_timeout_ms );
    if ( bt_rc != kSqliteOk )
    {
        return sdk_status( Errc::Failed, "sqlite_busy_timeout", bt_rc );
    }
    std::string mode;
    const Status wal_st = exec_pragma_text( "PRAGMA journal_mode=WAL;", mode );
    if ( !wal_st.ok() )
    {
        return wal_st;
    }
    if ( !equals_ascii_ci( mode, "wal" ) )
    {
        return make_status( Errc::Failed, "sqlite_wal_mode_required" );
    }
    const Status setup_st = exec_simple_sql( "PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;" );
    if ( !setup_st.ok() )
    {
        return setup_st;
    }
    uint64_t ps = 0u;
    const Status ps_st = query_page_size( ps );
    if ( !ps_st.ok() )
    {
        return ps_st;
    }
    page_size_ = ps;
    wal_autocheckpoint_pages_ = cfg.wal_autocheckpoint_pages;
    daily_wal_waf_budget_bytes_ = cfg.daily_wal_waf_budget_bytes;
    clock_fn_ = cfg.clock_fn;
    clock_ctx_ = cfg.clock_ctx;
    const int64_t today = current_utc_day();
    wal_budget_utc_day_.store( today, std::memory_order_relaxed );
    estimated_wal_bytes_.store( 0u, std::memory_order_relaxed );
    load_wal_budget_meta( today );
    last_wal_pages_.store( 0u, std::memory_order_relaxed );
    (void)lib_.wal_hook( db_, &wal_hook_cb, this );
    return Status {};
}

Status SqliteWalStore::open( const SqliteConfig& cfg )
{
    if ( cfg.db_path == nullptr || cfg.db_path[0] == '\0' || cfg.busy_timeout_ms < 0 ||
         cfg.wal_autocheckpoint_pages <= 0 || cfg.daily_wal_waf_budget_bytes == 0u )
    {
        return make_status( Errc::Invalid, "sqlite_open_invalid_cfg" );
    }
    close();
    const Status load_st = lib_.load( cfg.soname );
    if ( !load_st.ok() )
    {
        return load_st;
    }
    const int flags = kSqliteOpenReadWrite | kSqliteOpenFullMutex | ( cfg.create_if_missing ? kSqliteOpenCreate : 0 );
    void* raw_db = nullptr;
    const int open_rc = lib_.open_v2( cfg.db_path, &raw_db, flags, nullptr );
    if ( open_rc != kSqliteOk || raw_db == nullptr )
    {
        if ( raw_db != nullptr )
        {
            (void)lib_.close_v2( raw_db );
        }
        lib_.unload();
        return sdk_status( Errc::Failed, "sqlite_open_v2", open_rc );
    }
    db_ = raw_db;
    db_path_ = cfg.db_path;
    const Status cfg_st = configure_wal_connection( cfg );
    if ( !cfg_st.ok() )
    {
        close_internal( false );
        return cfg_st;
    }
    if ( cfg.run_quick_check )
    {
        bool ok = false;
        const Status qc_st = query_quick_check( ok );
        if ( !qc_st.ok() || !ok )
        {
            close_internal( false );
            return make_status( Errc::Failed, "sqlite_quick_check_failed" );
        }
    }
    const Status mig_st = ensure_episodic_schema_v2();
    if ( !mig_st.ok() )
    {
        close_internal( false );
        return mig_st;
    }
    return Status {};
}

int64_t SqliteWalStore::current_utc_day() const noexcept
{
    const int64_t now_sec = ( clock_fn_ != nullptr ) ? clock_fn_( clock_ctx_ ) : static_cast<int64_t>( std::time( nullptr ) );
    if ( now_sec <= 0 )
    {
        return 0;
    }
    return now_sec / kSecondsPerUtcDay;
}

void SqliteWalStore::load_wal_budget_meta( const int64_t today_utc_day ) noexcept
{
    uint64_t stored_day = 0u;
    uint64_t stored_bytes = 0u;
    const bool has_day = read_schema_meta_u64( lib_, db_, kMetaWalBudgetUtcDay, stored_day ).ok();
    const bool has_bytes = read_schema_meta_u64( lib_, db_, kMetaWalBudgetBytesUsed, stored_bytes ).ok();
    if ( !has_day || !has_bytes )
    {
        return;
    }
    if ( today_utc_day >= 0 && stored_day == static_cast<uint64_t>( today_utc_day ) )
    {
        estimated_wal_bytes_.store( stored_bytes, std::memory_order_relaxed );
        return;
    }
    persist_wal_budget_meta();
}

void SqliteWalStore::persist_wal_budget_meta() noexcept
{
    if ( db_ == nullptr )
    {
        return;
    }
    const int64_t day = wal_budget_utc_day_.load( std::memory_order_relaxed );
    const uint64_t day_u64 = ( day > 0 ) ? static_cast<uint64_t>( day ) : 0u;
    const uint64_t used = estimated_wal_bytes_.load( std::memory_order_relaxed );
    suppress_wal_accounting_.store( true, std::memory_order_release );
    (void)write_schema_meta_pair_u64( lib_, db_, kMetaWalBudgetUtcDay, day_u64, kMetaWalBudgetBytesUsed, used );
    suppress_wal_accounting_.store( false, std::memory_order_release );
}

void SqliteWalStore::close_internal( const bool persist_meta ) noexcept
{
    if ( db_ != nullptr )
    {
        if ( lib_.wal_hook != nullptr )
        {
            (void)lib_.wal_hook( db_, nullptr, nullptr );
        }
        if ( persist_meta )
        {
            persist_wal_budget_meta();
        }
        if ( lib_.close_v2 != nullptr )
        {
            (void)lib_.close_v2( db_ );
        }
        db_ = nullptr;
    db_path_.clear();
    }
    lib_.unload();
    page_size_ = 0u;
    wal_autocheckpoint_pages_ = 1000;
    clock_fn_ = nullptr;
    clock_ctx_ = nullptr;
    last_wal_pages_.store( 0u, std::memory_order_relaxed );
}

void SqliteWalStore::close() noexcept
{
    close_internal( true );
}

void SqliteWalStore::record_wal_pages( const int n_pages ) noexcept
{
    if ( n_pages <= 0 || page_size_ == 0u )
    {
        return;
    }
    const auto cur_pages = static_cast<uint64_t>( n_pages );
    const uint64_t prev_pages = last_wal_pages_.exchange( cur_pages, std::memory_order_relaxed );
    if ( suppress_wal_accounting_.load( std::memory_order_acquire ) )
    {
        return;
    }
    const uint64_t delta_pages = ( cur_pages > prev_pages ) ? ( cur_pages - prev_pages ) : cur_pages;
    const uint64_t delta_bytes = delta_pages * ( page_size_ + kWalFrameHeaderBytes );
    estimated_wal_bytes_.fetch_add( delta_bytes, std::memory_order_relaxed );
}

void SqliteWalStore::on_wal_hook( void* const db, const char* const db_name, const int n_pages ) noexcept
{
    record_wal_pages( n_pages );
    if ( wal_autocheckpoint_pages_ <= 0 || n_pages < wal_autocheckpoint_pages_ || db == nullptr ||
         lib_.wal_checkpoint_v2 == nullptr )
    {
        return;
    }
    if ( in_wal_hook_.exchange( true, std::memory_order_acq_rel ) )
    {
        return;
    }
    const char* const target_db = ( db_name != nullptr && db_name[0] != '\0' ) ? db_name : "main";
    int log_frames = 0;
    int ckpt_frames = 0;
    const int rc = lib_.wal_checkpoint_v2( db, target_db, kWalCheckpointPassive, &log_frames, &ckpt_frames );
    if ( rc == kSqliteOk && log_frames >= 0 && ckpt_frames >= log_frames )
    {
        last_wal_pages_.store( 0u, std::memory_order_relaxed );
    }
    in_wal_hook_.store( false, std::memory_order_release );
}

Status SqliteWalStore::check_wal_budget() noexcept
{
    const int64_t today = current_utc_day();
    const int64_t prev_day = wal_budget_utc_day_.load( std::memory_order_relaxed );
    if ( today != prev_day )
    {
        wal_budget_utc_day_.store( today, std::memory_order_relaxed );
        estimated_wal_bytes_.store( 0u, std::memory_order_relaxed );
    }
    if ( estimated_wal_bytes_.load( std::memory_order_relaxed ) >= daily_wal_waf_budget_bytes_ )
    {
        return make_status( Errc::HorizonExpired, "sqlite_wal_waf_budget_exceeded" );
    }
    return Status {};
}

Status SqliteWalStore::exec_simple_sql( const char* const sql ) noexcept
{
    if ( db_ == nullptr || sql == nullptr || sql[0] == '\0' )
    {
        return make_status( Errc::Invalid, "sqlite_exec_invalid" );
    }
    char* errmsg = nullptr;
    const int rc = lib_.exec( db_, sql, nullptr, nullptr, &errmsg );
    if ( errmsg != nullptr )
    {
        lib_.free_fn( errmsg );
    }
    if ( rc != kSqliteOk )
    {
        return sdk_status( Errc::Failed, "sqlite_exec", rc );
    }
    return Status {};
}

Status SqliteWalStore::exec_pragma_text( const char* const pragma_sql, std::string& out_value )
{
    if ( db_ == nullptr || pragma_sql == nullptr )
    {
        return make_status( Errc::Invalid, "sqlite_pragma_invalid" );
    }
    void* raw_stmt = nullptr;
    const int prep_rc = lib_.prepare_v2( db_, pragma_sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        return sdk_status( Errc::Failed, "sqlite_prepare_pragma", prep_rc );
    }
    const SqliteStmtGuard guard( lib_, raw_stmt );
    const int step_rc = lib_.step( guard.get() );
    if ( step_rc != kSqliteRow )
    {
        return sdk_status( Errc::Failed, "sqlite_step_pragma", step_rc );
    }
    out_value = read_col_string( lib_, guard.get(), 0 );
    return Status {};
}

Status SqliteWalStore::exec_schema( const std::string_view sql )
{
    if ( db_ == nullptr || sql.empty() || sql.size() > kMaxSchemaBytes || sql.find( '\0' ) != std::string_view::npos )
    {
        return make_status( Errc::Invalid, "sqlite_schema_invalid" );
    }
    const std::string owned( sql );
    return exec_simple_sql( owned.c_str() );
}

Status SqliteWalStore::exec_schema_file( const char* const sql_path )
{
    if ( db_ == nullptr || sql_path == nullptr || sql_path[0] == '\0' )
    {
        return make_status( Errc::Invalid, "sqlite_schema_path_invalid" );
    }
    std::vector<uint8_t> bytes;
    const Status rd_st = core::read_file_bytes( sql_path, bytes, 1u, kMaxSchemaBytes );
    if ( !rd_st.ok() )
    {
        return rd_st;
    }
    const std::string_view view( reinterpret_cast<const char*>( bytes.data() ), bytes.size() );
    return exec_schema( view );
}

Status SqliteWalStore::begin_transaction() noexcept
{
    return exec_simple_sql( "BEGIN IMMEDIATE;" );
}

Status SqliteWalStore::commit_transaction() noexcept
{
    return exec_simple_sql( "COMMIT;" );
}

Status SqliteWalStore::rollback_transaction() noexcept
{
    return exec_simple_sql( "ROLLBACK;" );
}

Status SqliteWalStore::query_journal_mode( std::string& out_mode )
{
    std::string mode;
    const Status st = exec_pragma_text( "PRAGMA journal_mode;", mode );
    if ( !st.ok() )
    {
        return st;
    }
    out_mode = std::move( mode );
    return Status {};
}

Status SqliteWalStore::query_quick_check( bool& out_ok )
{
    std::string result;
    const Status st = exec_pragma_text( "PRAGMA quick_check;", result );
    if ( !st.ok() )
    {
        return st;
    }
    out_ok = equals_ascii_ci( result, "ok" );
    return Status {};
}

Status SqliteWalStore::wal_checkpoint( const int mode, int& out_log_frames, int& out_checkpointed_frames ) noexcept
{
    if ( db_ == nullptr )
    {
        return make_status( Errc::Invalid, "sqlite_not_open" );
    }
    int log_frames = 0;
    int ckpt_frames = 0;
    const int rc = lib_.wal_checkpoint_v2( db_, "main", mode, &log_frames, &ckpt_frames );
    if ( rc != kSqliteOk )
    {
        return sdk_status( Errc::Failed, "sqlite_wal_checkpoint_v2", rc );
    }
    if ( mode == kWalCheckpointTruncate || ( log_frames == 0 && ckpt_frames == 0 ) )
    {
        last_wal_pages_.store( 0u, std::memory_order_relaxed );
    }
    out_log_frames = log_frames;
    out_checkpointed_frames = ckpt_frames;
    return Status {};
}

Status SqliteWalStore::ensure_episodic_schema_v2() noexcept
{
    if ( db_ == nullptr )
    {
        return make_status( Errc::Invalid, "sqlite_not_open" );
    }
    bool table_exists = false;
    bool has_col = false;
    if ( !table_has_column( lib_, db_, "PRAGMA table_info(episodes);", "context_modality", table_exists, has_col ) )
    {
        return make_status( Errc::Failed, "sqlite_table_info_failed" );
    }
    if ( !table_exists || has_col )
    {
        return Status {};
    }
    const Status tx_st = begin_transaction();
    if ( !tx_st.ok() )
    {
        return tx_st;
    }
    constexpr const char* alter_sql =
        "ALTER TABLE episodes ADD COLUMN context_modality TEXT NOT NULL DEFAULT 'voice' "
        "CHECK (context_modality IN ('voice', 'vision', 'fused'));";
    const Status alt_st = exec_simple_sql( alter_sql );
    if ( !alt_st.ok() )
    {
        (void)rollback_transaction();
        return alt_st;
    }
    constexpr const char* idx_modality_sql =
        "CREATE INDEX IF NOT EXISTS idx_episodes_modality ON episodes(context_modality, is_self_voice, quarantined);";
    const Status idx_st = exec_simple_sql( idx_modality_sql );
    if ( !idx_st.ok() )
    {
        (void)rollback_transaction();
        return idx_st;
    }
    constexpr const char* bump_meta_sql =
        "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('episodic_schema_version', '2');";
    const Status meta_st = exec_simple_sql( bump_meta_sql );
    if ( !meta_st.ok() )
    {
        (void)rollback_transaction();
        return meta_st;
    }
    const Status cmt_st = commit_transaction();
    if ( !cmt_st.ok() )
    {
        (void)rollback_transaction();
        return cmt_st;
    }
    return Status {};
}

Status SqliteWalStore::query_schema_meta_u64( const char* const key, uint64_t& out_value ) noexcept
{
    if ( db_ == nullptr || key == nullptr )
    {
        return make_status( Errc::Invalid, "sqlite_meta_invalid" );
    }
    uint64_t tmp = 0u;
    const Status st = read_schema_meta_u64( lib_, db_, key, tmp );
    if ( !st.ok() )
    {
        return st;
    }
    out_value = tmp;
    return Status {};
}

Status SqliteWalStore::vacuum_into( const std::string& dest_path ) noexcept
{
    if ( db_ == nullptr || !is_safe_vacuum_path( dest_path ) )
    {
        return make_status( Errc::Invalid, "sqlite_vacuum_into_invalid" );
    }
    std::string sql;
    sql.reserve( dest_path.size() + 24u );
    sql.append( "VACUUM INTO '" );
    sql.append( dest_path );
    sql.append( "';" );
    return exec_simple_sql( sql.c_str() );
}

Status SqliteWalStore::verify_db_file_quick_check( const char* const db_path, bool& out_ok )
{
    if ( !lib_.loaded() || db_path == nullptr || db_path[0] == '\0' )
    {
        return make_status( Errc::Invalid, "sqlite_verify_db_invalid" );
    }
    void* raw_db = nullptr;
    const int open_rc = lib_.open_v2( db_path, &raw_db, kSqliteOpenReadOnlyFlag, nullptr );
    if ( open_rc != kSqliteOk || raw_db == nullptr )
    {
        if ( raw_db != nullptr )
        {
            (void)lib_.close_v2( raw_db );
        }
        return sdk_status( Errc::Failed, "sqlite_verify_open_ro", open_rc );
    }
    void* raw_stmt = nullptr;
    const int prep_rc = lib_.prepare_v2( raw_db, "PRAGMA quick_check;", -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        (void)lib_.close_v2( raw_db );
        return sdk_status( Errc::Failed, "sqlite_verify_prepare_qc", prep_rc );
    }
    bool ok = false;
    int step_rc = 0;
    {
        const SqliteStmtGuard guard( lib_, raw_stmt );
        step_rc = lib_.step( guard.get() );
        if ( step_rc == kSqliteRow )
        {
            ok = read_col_string( lib_, guard.get(), 0 ) == "ok";
        }
    }
    (void)lib_.close_v2( raw_db );
    if ( step_rc != kSqliteRow )
    {
        return sdk_status( Errc::Failed, "sqlite_verify_step_qc", step_rc );
    }
    out_ok = ok;
    return Status {};
}

Status SqliteWalStore::insert_episode( const EpisodicRecord& rec, int64_t& out_rowid ) noexcept
{
    if ( db_ == nullptr || !validate_episode_input( rec ) )
    {
        return make_status( Errc::Invalid, "sqlite_insert_episode_invalid" );
    }
    const Status budget_st = check_wal_budget();
    if ( !budget_st.ok() )
    {
        return budget_st;
    }
    constexpr const char* sql =
        "INSERT INTO episodes("
        "tier0_key, tier1_attr_id, ts_utc_ms, clip_id, clip_path, clip_codec, "
        "start_pts_us, end_pts_us, frames_encoded, bytes_written, summary, "
        "payload_crc32c, source_trust, quarantined, is_self_voice, context_modality) "
        "VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16);";
    void* raw_stmt = nullptr;
    const int prep_rc = lib_.prepare_v2( db_, sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        return sdk_status( Errc::Failed, "sqlite_prepare_insert_episode", prep_rc );
    }
    const SqliteStmtGuard guard( lib_, raw_stmt );
    const uint32_t crc = compute_episode_crc32c( rec );
    const bool eff_quarantined = rec.quarantined || ( rec.source_trust == SourceTrust::UntrustedWeb );
    if ( !bind_episode_insert_stmt( lib_, guard.get(), rec, crc, eff_quarantined ) )
    {
        return make_status( Errc::Failed, "sqlite_bind_episode_failed" );
    }
    const int step_rc = lib_.step( guard.get() );
    if ( step_rc != kSqliteDone )
    {
        return sdk_status( Errc::Failed, "sqlite_step_insert_episode", step_rc );
    }
    const int64_t inserted_id = lib_.last_insert_rowid( db_ );
    persist_wal_budget_meta();
    out_rowid = inserted_id;
    return Status {};
}

Status SqliteWalStore::read_episode_row( void* const stmt, EpisodicRecord& out_record ) const
{
    const int64_t attr_i64 = lib_.column_int64( stmt, 2 );
    const int64_t codec_i64 = lib_.column_int64( stmt, 6 );
    const int64_t frames_i64 = lib_.column_int64( stmt, 9 );
    const int64_t bytes_i64 = lib_.column_int64( stmt, 10 );
    const int64_t crc_i64 = lib_.column_int64( stmt, 12 );
    const bool range_ok = attr_i64 >= 0 && attr_i64 <= static_cast<int64_t>( kMaxTier1AttractorId ) &&
                          codec_i64 >= 0 && codec_i64 <= 1 &&
                          in_u32_range( frames_i64 ) && bytes_i64 >= 0 && in_u32_range( crc_i64 );
    if ( !range_ok )
    {
        return make_status( Errc::Failed, "sqlite_episode_column_corrupt" );
    }
    EpisodicRecord tmp {};
    tmp.episode_id = lib_.column_int64( stmt, 0 );
    tmp.tier0_key = core::bit_cast<uint64_t>( lib_.column_int64( stmt, 1 ) );
    tmp.tier1_attr_id = static_cast<uint32_t>( attr_i64 );
    tmp.ts_utc_ms = lib_.column_int64( stmt, 3 );
    tmp.clip_id = read_col_string( lib_, stmt, 4 );
    tmp.clip_path = read_col_string( lib_, stmt, 5 );
    tmp.clip_codec = static_cast<uint8_t>( codec_i64 );
    tmp.start_pts_us = lib_.column_int64( stmt, 7 );
    tmp.end_pts_us = lib_.column_int64( stmt, 8 );
    tmp.frames_encoded = static_cast<uint32_t>( frames_i64 );
    tmp.bytes_written = static_cast<uint64_t>( bytes_i64 );
    tmp.summary = read_col_string( lib_, stmt, 11 );
    tmp.payload_crc32c = static_cast<uint32_t>( crc_i64 );
    const std::string trust_str = read_col_string( lib_, stmt, 13 );
    if ( !parse_source_trust( trust_str, tmp.source_trust ) )
    {
        return make_status( Errc::Failed, "sqlite_episode_trust_corrupt" );
    }
    tmp.quarantined = lib_.column_int64( stmt, 14 ) != 0;
    const int64_t self_voice_i64 = lib_.column_int64( stmt, 15 );
    if ( self_voice_i64 != 0 && self_voice_i64 != 1 )
    {
        return make_status( Errc::Failed, "sqlite_episode_column_corrupt" );
    }
    tmp.is_self_voice = self_voice_i64 != 0;
    const std::string modality_str = read_col_string( lib_, stmt, 16 );
    if ( !parse_context_modality( modality_str, tmp.context_modality ) )
    {
        return make_status( Errc::Failed, "sqlite_episode_modality_corrupt" );
    }
    if ( tmp.payload_crc32c != compute_episode_crc32c( tmp ) )
    {
        return make_status( Errc::Failed, "sqlite_episode_crc_mismatch" );
    }
    out_record = std::move( tmp );
    return Status {};
}

Status SqliteWalStore::get_episode( const int64_t episode_id,
                                    const bool include_quarantined,
                                    EpisodicRecord& out_record )
{
    if ( db_ == nullptr || episode_id <= 0 )
    {
        return make_status( Errc::Invalid, "sqlite_get_episode_invalid" );
    }
    constexpr const char* sql =
        "SELECT episode_id, tier0_key, tier1_attr_id, ts_utc_ms, clip_id, clip_path, clip_codec, "
        "start_pts_us, end_pts_us, frames_encoded, bytes_written, summary, payload_crc32c, "
        "source_trust, quarantined, is_self_voice, context_modality "
        "FROM episodes WHERE episode_id = ?1 AND (?2 = 1 OR quarantined = 0) LIMIT 1;";
    void* raw_stmt = nullptr;
    const int prep_rc = lib_.prepare_v2( db_, sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        return sdk_status( Errc::Failed, "sqlite_prepare_get_episode", prep_rc );
    }
    const SqliteStmtGuard guard( lib_, raw_stmt );
    const bool ok = lib_.bind_int64( guard.get(), 1, episode_id ) == kSqliteOk &&
                    lib_.bind_int64( guard.get(), 2, include_quarantined ? 1 : 0 ) == kSqliteOk;
    if ( !ok )
    {
        return make_status( Errc::Failed, "sqlite_bind_get_episode" );
    }
    const int step_rc = lib_.step( guard.get() );
    if ( step_rc == kSqliteDone )
    {
        return make_status( Errc::Absent, "sqlite_episode_absent" );
    }
    if ( step_rc != kSqliteRow )
    {
        return sdk_status( Errc::Failed, "sqlite_step_get_episode", step_rc );
    }
    return read_episode_row( guard.get(), out_record );
}

Status SqliteWalStore::lookup_episode_by_tier0_key( const uint64_t tier0_key,
                                                    const bool include_quarantined,
                                                    EpisodicRecord& out_record )
{
    if ( db_ == nullptr || tier0_key == 0u )
    {
        return make_status( Errc::Invalid, "sqlite_lookup_t0_invalid" );
    }
    constexpr const char* sql =
        "SELECT episode_id, tier0_key, tier1_attr_id, ts_utc_ms, clip_id, clip_path, clip_codec, "
        "start_pts_us, end_pts_us, frames_encoded, bytes_written, summary, payload_crc32c, "
        "source_trust, quarantined, is_self_voice, context_modality "
        "FROM episodes WHERE tier0_key = ?1 AND (?2 = 1 OR quarantined = 0) ORDER BY episode_id DESC LIMIT 1;";
    void* raw_stmt = nullptr;
    const int prep_rc = lib_.prepare_v2( db_, sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        return sdk_status( Errc::Failed, "sqlite_prepare_lookup_t0", prep_rc );
    }
    const SqliteStmtGuard guard( lib_, raw_stmt );
    const bool ok = lib_.bind_int64( guard.get(), 1, core::bit_cast<int64_t>( tier0_key ) ) == kSqliteOk &&
                    lib_.bind_int64( guard.get(), 2, include_quarantined ? 1 : 0 ) == kSqliteOk;
    if ( !ok )
    {
        return make_status( Errc::Failed, "sqlite_bind_lookup_t0" );
    }
    const int step_rc = lib_.step( guard.get() );
    if ( step_rc == kSqliteDone )
    {
        return make_status( Errc::Absent, "sqlite_episode_absent" );
    }
    if ( step_rc != kSqliteRow )
    {
        return sdk_status( Errc::Failed, "sqlite_step_lookup_t0", step_rc );
    }
    return read_episode_row( guard.get(), out_record );
}

Status SqliteWalStore::lookup_episode_by_tier1_attr( const uint32_t tier1_attr_id,
                                                     const bool include_quarantined,
                                                     EpisodicRecord& out_record )
{
    if ( db_ == nullptr || tier1_attr_id > kMaxTier1AttractorId )
    {
        return make_status( Errc::Invalid, "sqlite_lookup_t1_invalid" );
    }
    constexpr const char* sql =
        "SELECT episode_id, tier0_key, tier1_attr_id, ts_utc_ms, clip_id, clip_path, clip_codec, "
        "start_pts_us, end_pts_us, frames_encoded, bytes_written, summary, payload_crc32c, "
        "source_trust, quarantined, is_self_voice, context_modality "
        "FROM episodes WHERE tier1_attr_id = ?1 AND (?2 = 1 OR quarantined = 0) ORDER BY episode_id DESC LIMIT 1;";
    void* raw_stmt = nullptr;
    const int prep_rc = lib_.prepare_v2( db_, sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        return sdk_status( Errc::Failed, "sqlite_prepare_lookup_t1", prep_rc );
    }
    const SqliteStmtGuard guard( lib_, raw_stmt );
    const bool ok = lib_.bind_int64( guard.get(), 1, static_cast<int64_t>( tier1_attr_id ) ) == kSqliteOk &&
                    lib_.bind_int64( guard.get(), 2, include_quarantined ? 1 : 0 ) == kSqliteOk;
    if ( !ok )
    {
        return make_status( Errc::Failed, "sqlite_bind_lookup_t1" );
    }
    const int step_rc = lib_.step( guard.get() );
    if ( step_rc == kSqliteDone )
    {
        return make_status( Errc::Absent, "sqlite_episode_absent" );
    }
    if ( step_rc != kSqliteRow )
    {
        return sdk_status( Errc::Failed, "sqlite_step_lookup_t1", step_rc );
    }
    return read_episode_row( guard.get(), out_record );
}

Status SqliteWalStore::lookup_episode_by_clip_path( const std::string_view clip_path,
                                                    const bool include_quarantined,
                                                    EpisodicRecord& out_record )
{
    if ( db_ == nullptr || clip_path.empty() || clip_path.size() > kMaxClipPathLength )
    {
        return make_status( Errc::Invalid, "sqlite_lookup_clip_invalid" );
    }
    constexpr const char* sql =
        "SELECT episode_id, tier0_key, tier1_attr_id, ts_utc_ms, clip_id, clip_path, clip_codec, "
        "start_pts_us, end_pts_us, frames_encoded, bytes_written, summary, payload_crc32c, "
        "source_trust, quarantined, is_self_voice, context_modality "
        "FROM episodes WHERE clip_path = ?1 AND (?2 = 1 OR quarantined = 0) ORDER BY episode_id DESC LIMIT 1;";
    void* raw_stmt = nullptr;
    const int prep_rc = lib_.prepare_v2( db_, sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        return sdk_status( Errc::Failed, "sqlite_prepare_lookup_clip", prep_rc );
    }
    const SqliteStmtGuard guard( lib_, raw_stmt );
    const bool ok = bind_str_param( lib_, guard.get(), 1, clip_path ) &&
                    lib_.bind_int64( guard.get(), 2, include_quarantined ? 1 : 0 ) == kSqliteOk;
    if ( !ok )
    {
        return make_status( Errc::Failed, "sqlite_bind_lookup_clip" );
    }
    const int step_rc = lib_.step( guard.get() );
    if ( step_rc == kSqliteDone )
    {
        return make_status( Errc::Absent, "sqlite_episode_absent" );
    }
    if ( step_rc != kSqliteRow )
    {
        return sdk_status( Errc::Failed, "sqlite_step_lookup_clip", step_rc );
    }
    return read_episode_row( guard.get(), out_record );
}

Status SqliteWalStore::insert_knowledge( const KnowledgeRecord& rec,
                                         int64_t& out_rowid,
                                         const bool curator_verified_token ) noexcept
{
    if ( db_ == nullptr || !validate_knowledge_input( rec ) )
    {
        return make_status( Errc::Invalid, "sqlite_insert_knowledge_invalid" );
    }
    if ( rec.source_trust == SourceTrust::CuratorVerified && !curator_verified_token )
    {
        return make_status( Errc::Invalid, "sqlite_insert_curator_requires_token" );
    }
    const Status budget_st = check_wal_budget();
    if ( !budget_st.ok() )
    {
        return budget_st;
    }
    constexpr const char* sql =
        "INSERT INTO knowledge_facts("
        "tier0_key, tier1_attr_id, subject, predicate, object, confidence_q15, "
        "updated_utc_ms, payload_crc32c, source_trust, quarantined) "
        "VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10);";
    void* raw_stmt = nullptr;
    const int prep_rc = lib_.prepare_v2( db_, sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        return sdk_status( Errc::Failed, "sqlite_prepare_insert_knowledge", prep_rc );
    }
    const SqliteStmtGuard guard( lib_, raw_stmt );
    const uint32_t crc = compute_knowledge_crc32c( rec );
    const bool eff_quarantined = rec.quarantined || ( rec.source_trust == SourceTrust::UntrustedWeb );
    if ( !bind_knowledge_insert_stmt( lib_, guard.get(), rec, crc, eff_quarantined ) )
    {
        return make_status( Errc::Failed, "sqlite_bind_knowledge_failed" );
    }
    const int step_rc = lib_.step( guard.get() );
    if ( step_rc != kSqliteDone )
    {
        return sdk_status( Errc::Failed, "sqlite_step_insert_knowledge", step_rc );
    }
    const int64_t inserted_id = lib_.last_insert_rowid( db_ );
    persist_wal_budget_meta();
    out_rowid = inserted_id;
    return Status {};
}

Status SqliteWalStore::read_knowledge_row( void* const stmt, KnowledgeRecord& out_record ) const
{
    const int64_t attr_i64 = lib_.column_int64( stmt, 2 );
    const int64_t conf_i64 = lib_.column_int64( stmt, 6 );
    const int64_t crc_i64 = lib_.column_int64( stmt, 8 );
    const bool range_ok = attr_i64 >= 0 && attr_i64 <= static_cast<int64_t>( kMaxTier1AttractorId ) &&
                          conf_i64 >= 0 && conf_i64 <= static_cast<int64_t>( kMaxConfidenceQ15 ) &&
                          in_u32_range( crc_i64 );
    if ( !range_ok )
    {
        return make_status( Errc::Failed, "sqlite_knowledge_column_corrupt" );
    }
    KnowledgeRecord tmp {};
    tmp.fact_id = lib_.column_int64( stmt, 0 );
    tmp.tier0_key = core::bit_cast<uint64_t>( lib_.column_int64( stmt, 1 ) );
    tmp.tier1_attr_id = static_cast<uint32_t>( attr_i64 );
    tmp.subject = read_col_string( lib_, stmt, 3 );
    tmp.predicate = read_col_string( lib_, stmt, 4 );
    tmp.object = read_col_string( lib_, stmt, 5 );
    tmp.confidence_q15 = static_cast<int32_t>( conf_i64 );
    tmp.updated_utc_ms = lib_.column_int64( stmt, 7 );
    tmp.payload_crc32c = static_cast<uint32_t>( crc_i64 );
    const std::string trust_str = read_col_string( lib_, stmt, 9 );
    if ( !parse_source_trust( trust_str, tmp.source_trust ) )
    {
        return make_status( Errc::Failed, "sqlite_knowledge_trust_corrupt" );
    }
    tmp.quarantined = lib_.column_int64( stmt, 10 ) != 0;
    if ( tmp.payload_crc32c != compute_knowledge_crc32c( tmp ) )
    {
        return make_status( Errc::Failed, "sqlite_knowledge_crc_mismatch" );
    }
    out_record = std::move( tmp );
    return Status {};
}

Status SqliteWalStore::get_knowledge( const int64_t fact_id,
                                      const bool include_quarantined,
                                      KnowledgeRecord& out_record )
{
    if ( db_ == nullptr || fact_id <= 0 )
    {
        return make_status( Errc::Invalid, "sqlite_get_knowledge_invalid" );
    }
    constexpr const char* sql =
        "SELECT fact_id, tier0_key, tier1_attr_id, subject, predicate, object, confidence_q15, "
        "updated_utc_ms, payload_crc32c, source_trust, quarantined "
        "FROM knowledge_facts WHERE fact_id = ?1 AND (?2 = 1 OR quarantined = 0) LIMIT 1;";
    void* raw_stmt = nullptr;
    const int prep_rc = lib_.prepare_v2( db_, sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        return sdk_status( Errc::Failed, "sqlite_prepare_get_knowledge", prep_rc );
    }
    const SqliteStmtGuard guard( lib_, raw_stmt );
    const bool ok = lib_.bind_int64( guard.get(), 1, fact_id ) == kSqliteOk &&
                    lib_.bind_int64( guard.get(), 2, include_quarantined ? 1 : 0 ) == kSqliteOk;
    if ( !ok )
    {
        return make_status( Errc::Failed, "sqlite_bind_get_knowledge" );
    }
    const int step_rc = lib_.step( guard.get() );
    if ( step_rc == kSqliteDone )
    {
        return make_status( Errc::Absent, "sqlite_knowledge_absent" );
    }
    if ( step_rc != kSqliteRow )
    {
        return sdk_status( Errc::Failed, "sqlite_step_get_knowledge", step_rc );
    }
    return read_knowledge_row( guard.get(), out_record );
}

Status SqliteWalStore::lookup_knowledge_by_tier0_key( const uint64_t tier0_key,
                                                      const bool include_quarantined,
                                                      KnowledgeRecord& out_record )
{
    if ( db_ == nullptr || tier0_key == 0u )
    {
        return make_status( Errc::Invalid, "sqlite_lookup_knowledge_t0_invalid" );
    }
    constexpr const char* sql =
        "SELECT fact_id, tier0_key, tier1_attr_id, subject, predicate, object, confidence_q15, "
        "updated_utc_ms, payload_crc32c, source_trust, quarantined "
        "FROM knowledge_facts WHERE tier0_key = ?1 AND (?2 = 1 OR quarantined = 0) ORDER BY fact_id DESC LIMIT 1;";
    void* raw_stmt = nullptr;
    const int prep_rc = lib_.prepare_v2( db_, sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        return sdk_status( Errc::Failed, "sqlite_prepare_lookup_k_t0", prep_rc );
    }
    const SqliteStmtGuard guard( lib_, raw_stmt );
    const bool ok = lib_.bind_int64( guard.get(), 1, core::bit_cast<int64_t>( tier0_key ) ) == kSqliteOk &&
                    lib_.bind_int64( guard.get(), 2, include_quarantined ? 1 : 0 ) == kSqliteOk;
    if ( !ok )
    {
        return make_status( Errc::Failed, "sqlite_bind_lookup_k_t0" );
    }
    const int step_rc = lib_.step( guard.get() );
    if ( step_rc == kSqliteDone )
    {
        return make_status( Errc::Absent, "sqlite_knowledge_absent" );
    }
    if ( step_rc != kSqliteRow )
    {
        return sdk_status( Errc::Failed, "sqlite_step_lookup_k_t0", step_rc );
    }
    return read_knowledge_row( guard.get(), out_record );
}

Status SqliteWalStore::promote_knowledge_trust( const int64_t fact_id,
                                                const SourceTrust new_trust,
                                                const bool curator_verified_token )
{
    if ( db_ == nullptr || fact_id <= 0 || !is_valid_source_trust( new_trust ) )
    {
        return make_status( Errc::Invalid, "sqlite_promote_invalid" );
    }
    const Status budget_st = check_wal_budget();
    if ( !budget_st.ok() )
    {
        return budget_st;
    }
    const Status tx_st = begin_transaction();
    if ( !tx_st.ok() )
    {
        return tx_st;
    }
    KnowledgeRecord current {};
    const Status rd_st = get_knowledge( fact_id, true, current );
    if ( !rd_st.ok() )
    {
        (void)rollback_transaction();
        return rd_st;
    }
    const bool from_untrusted = current.source_trust == SourceTrust::UntrustedWeb || current.quarantined;
    const bool to_curator = new_trust == SourceTrust::CuratorVerified;
    if ( from_untrusted && ( !curator_verified_token || !to_curator ) )
    {
        (void)rollback_transaction();
        return make_status( Errc::Invalid, "sqlite_promote_requires_curator_verification" );
    }
    if ( to_curator && !curator_verified_token )
    {
        (void)rollback_transaction();
        return make_status( Errc::Invalid, "sqlite_promote_requires_curator_verification" );
    }
    const bool next_quarantined = ( new_trust == SourceTrust::UntrustedWeb );
    constexpr const char* sql = "UPDATE knowledge_facts SET source_trust = ?1, quarantined = ?2 WHERE fact_id = ?3;";
    void* raw_stmt = nullptr;
    const int prep_rc = lib_.prepare_v2( db_, sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        (void)rollback_transaction();
        return sdk_status( Errc::Failed, "sqlite_prepare_promote", prep_rc );
    }
    const SqliteStmtGuard guard( lib_, raw_stmt );
    const bool ok = bind_str_param( lib_, guard.get(), 1, source_trust_cstr( new_trust ) ) &&
                    lib_.bind_int64( guard.get(), 2, next_quarantined ? 1 : 0 ) == kSqliteOk &&
                    lib_.bind_int64( guard.get(), 3, fact_id ) == kSqliteOk;
    if ( !ok || lib_.step( guard.get() ) != kSqliteDone )
    {
        (void)rollback_transaction();
        return make_status( Errc::Failed, "sqlite_promote_update_failed" );
    }
    const Status commit_st = commit_transaction();
    if ( !commit_st.ok() )
    {
        (void)rollback_transaction();
        return commit_st;
    }
    persist_wal_budget_meta();
    return commit_st;
}

Status SqliteWalStore::apply_remap_tables_tx( const Tier1RemapPair* const pairs,
                                              const size_t pair_count,
                                              const uint64_t bion_generation_id ) noexcept
{
    Status st = exec_simple_sql(
        "CREATE TEMP TABLE IF NOT EXISTS _tier1_remap_map "
        "(old_id INTEGER PRIMARY KEY, new_id INTEGER NOT NULL); "
        "DELETE FROM _tier1_remap_map;" );
    if ( st.ok() && pair_count > 0u )
    {
        st = populate_temp_remap_table( lib_, db_, pairs, pair_count );
    }
    const auto exec_if_table = [this]( const char* const table_name, const char* const sql ) noexcept -> Status
    {
        bool exists = false;
        const Status ex_st = sqlite_table_exists( lib_, db_, table_name, exists );
        if ( !ex_st.ok() || !exists )
            return ex_st;
        return exec_simple_sql( sql );
    };
    if ( st.ok() && pair_count > 0u )
    {
        st = exec_if_table(
            "episodes",
            "UPDATE episodes SET tier1_attr_id = "
            "(SELECT new_id FROM _tier1_remap_map WHERE old_id = episodes.tier1_attr_id) "
            "WHERE tier1_attr_id IN (SELECT old_id FROM _tier1_remap_map);" );
    }
    if ( st.ok() && pair_count > 0u )
    {
        st = exec_if_table(
            "knowledge_facts",
            "UPDATE knowledge_facts SET tier1_attr_id = "
            "(SELECT new_id FROM _tier1_remap_map WHERE old_id = knowledge_facts.tier1_attr_id) "
            "WHERE tier1_attr_id IN (SELECT old_id FROM _tier1_remap_map);" );
    }
    if ( st.ok() && pair_count > 0u )
    {
        st = exec_if_table(
            "attractor_links",
            "CREATE TEMP TABLE IF NOT EXISTS _tier1_remap_links "
            "(tier0_key INTEGER NOT NULL, tier1_attr_id INTEGER NOT NULL, "
            "fact_id INTEGER NOT NULL, weight_sum INTEGER NOT NULL, "
            "PRIMARY KEY (tier0_key, tier1_attr_id, fact_id)); "
            "DELETE FROM _tier1_remap_links; "
            "INSERT INTO _tier1_remap_links(tier0_key, tier1_attr_id, fact_id, weight_sum) "
            "SELECT al.tier0_key, m.new_id, al.fact_id, SUM(al.weight_q15) "
            "FROM attractor_links AS al "
            "INNER JOIN _tier1_remap_map AS m ON m.old_id = al.tier1_attr_id "
            "GROUP BY al.tier0_key, m.new_id, al.fact_id; "
            "DELETE FROM attractor_links "
            "WHERE tier1_attr_id IN (SELECT old_id FROM _tier1_remap_map); "
            "INSERT INTO attractor_links(tier0_key, tier1_attr_id, fact_id, weight_q15) "
            "SELECT r.tier0_key, r.tier1_attr_id, r.fact_id, MAX(-32768, MIN(32767, r.weight_sum)) "
            "FROM _tier1_remap_links AS r WHERE 1 "
            "ON CONFLICT(tier0_key, tier1_attr_id, fact_id) DO UPDATE SET "
            "weight_q15 = MAX(-32768, MIN(32767, attractor_links.weight_q15 + "
            "(SELECT r2.weight_sum FROM _tier1_remap_links AS r2 "
            "WHERE r2.tier0_key = attractor_links.tier0_key "
            "AND r2.tier1_attr_id = attractor_links.tier1_attr_id "
            "AND r2.fact_id = attractor_links.fact_id))); "
            "DELETE FROM _tier1_remap_links;" );
    }
    if ( st.ok() )
    {
        st = write_schema_meta_u64( lib_, db_, kMetaLastRemapBionGenId, bion_generation_id );
    }
    if ( st.ok() )
    {
        st = exec_simple_sql( "DELETE FROM _tier1_remap_map;" );
    }
    return st;
}

Status SqliteWalStore::apply_tier1_remap_batch( const uint64_t bion_generation_id,
                                                const Tier1RemapPair* const pairs,
                                                const size_t pair_count,
                                                bool& out_applied ) noexcept
{
    out_applied = false;
    if ( db_ == nullptr || bion_generation_id == 0uLL )
    {
        return make_status( Errc::Invalid, "sqlite_remap_invalid_args" );
    }
    const Status val_st = validate_tier1_remap_pairs( pairs, pair_count );
    if ( !val_st.ok() )
    {
        return val_st;
    }
    const Status budget_st = check_wal_budget();
    if ( !budget_st.ok() )
    {
        return budget_st;
    }
    uint64_t prev_gen = 0uLL;
    const Status prev_st = read_schema_meta_u64( lib_, db_, kMetaLastRemapBionGenId, prev_gen );
    if ( !prev_st.ok() && prev_st.code() != Errc::Absent )
    {
        return prev_st;  // unknown is not "never applied": a map such as a swap must not run twice
    }
    if ( prev_st.ok() && prev_gen >= bion_generation_id )
    {
        return Status {};
    }

    const Status tx_st = begin_transaction();
    if ( !tx_st.ok() )
    {
        return tx_st;
    }
    Status op_st = apply_remap_tables_tx( pairs, pair_count, bion_generation_id );
    if ( !op_st.ok() )
    {
        (void)rollback_transaction();
        return op_st;
    }
    const Status cmt_st = commit_transaction();
    if ( !cmt_st.ok() )
    {
        (void)rollback_transaction();
        return cmt_st;
    }
    persist_wal_budget_meta();
    out_applied = true;
    return Status {};
}

Status SqliteWalStore::query_attractor_link_weight( const uint64_t tier0_key,
                                                    const uint32_t tier1_attr_id,
                                                    const int64_t fact_id,
                                                    int32_t& out_weight_q15 ) noexcept
{
    out_weight_q15 = 0;
    if ( db_ == nullptr || tier1_attr_id > kMaxTier1AttractorId || fact_id <= 0 )
    {
        return make_status( Errc::Invalid, "sqlite_query_attractor_link_invalid" );
    }
    constexpr const char* sql =
        "SELECT weight_q15 FROM attractor_links "
        "WHERE tier0_key = ?1 AND tier1_attr_id = ?2 AND fact_id = ?3 LIMIT 1;";
    void* raw_stmt = nullptr;
    const int prep_rc = lib_.prepare_v2( db_, sql, -1, &raw_stmt, nullptr );
    if ( prep_rc != kSqliteOk || raw_stmt == nullptr )
    {
        return sdk_status( Errc::Failed, "sqlite_prepare_query_attractor_link", prep_rc );
    }
    const SqliteStmtGuard guard( lib_, raw_stmt );
    const bool bound = lib_.bind_int64( guard.get(), 1, core::bit_cast<int64_t>( tier0_key ) ) == kSqliteOk &&
                       lib_.bind_int64( guard.get(), 2, static_cast<int64_t>( tier1_attr_id ) ) == kSqliteOk &&
                       lib_.bind_int64( guard.get(), 3, fact_id ) == kSqliteOk;
    if ( !bound )
    {
        return make_status( Errc::Failed, "sqlite_bind_query_attractor_link" );
    }
    const int step_rc = lib_.step( guard.get() );
    if ( step_rc == kSqliteRow )
    {
        out_weight_q15 = static_cast<int32_t>( lib_.column_int64( guard.get(), 0 ) );
        return Status {};
    }
    if ( step_rc == kSqliteDone )
    {
        return make_status( Errc::Absent, "sqlite_attractor_link_not_found" );
    }
    return sdk_status( Errc::Failed, "sqlite_step_query_attractor_link", step_rc );
}

} // namespace light_ai::speech
