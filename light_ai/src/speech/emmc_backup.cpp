// SPDX-License-Identifier: MIT
// src/speech/emmc_backup.cpp
// Two-phase atomic paired eMMC backup (.bion + episodic.db) with CRC32C manifest and zero-heap formatting.

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "core/bion_format.hpp"
#include "core/bion_format_v16.hpp"
#include "core/crc32c.hpp"
#include "platform/unique_dir.hpp"
#include "platform/unique_fd.hpp"
#include "speech/emmc_backup.hpp"

namespace light_ai::speech
{
namespace
{

constexpr size_t kCopyBufBytes = 65536u;
constexpr size_t kManifestBufBytes = 1024u;
constexpr int kMaxEintrRetries = 16;
constexpr mode_t kDirMode = 0750;
constexpr mode_t kFileMode = 0640;

bool is_safe_date_tag( const std::string_view tag ) noexcept
{
    if ( tag.size() != 8u )
    {
        return false;
    }
    return std::all_of( tag.begin(), tag.end(), []( const char ch ) {
        return ch >= '0' && ch <= '9';
    } );
}

bool has_prefix( const std::string_view s, const std::string_view prefix ) noexcept
{
    return s.size() >= prefix.size() && s.substr( 0u, prefix.size() ) == prefix;
}

bool has_suffix( const std::string_view s, const std::string_view suffix ) noexcept
{
    return s.size() >= suffix.size() && s.substr( s.size() - suffix.size() ) == suffix;
}

int fsync_retry( const int fd ) noexcept
{
    int rc = -1;
    for ( int attempt = 0; attempt < kMaxEintrRetries; ++attempt )
    {
        rc = ::fsync( fd );
        if ( rc == 0 || errno != EINTR )
        {
            return rc;
        }
    }
    return rc;
}

bool fsync_dir_path( const std::string& dir_path ) noexcept
{
    const platform::UniqueFd dfd( ::open( dir_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW ) );
    if ( !dfd.valid() )
    {
        return false;
    }
    return fsync_retry( dfd.get() ) == 0;
}

bool write_all_fd( const int fd, const char* data, const size_t len ) noexcept
{
    size_t off = 0u;
    int retries = 0;
    while ( off < len )
    {
        const ssize_t n = ::write( fd, data + off, len - off );
        if ( n > 0 )
        {
            off += static_cast<size_t>( n );
            retries = 0;
            continue;
        }
        if ( n < 0 && errno == EINTR && retries < kMaxEintrRetries )
        {
            ++retries;
            continue;
        }
        return false;
    }
    return true;
}

bool remove_dir_flat_no_symlink( const std::string& dir_path ) noexcept;

void remove_child_entry_no_symlink( const std::string& child ) noexcept
{
    struct stat child_st {};
    if ( ::lstat( child.c_str(), &child_st ) != 0 )
    {
        return;
    }
    if ( S_ISDIR( child_st.st_mode ) )
    {
        (void)remove_dir_flat_no_symlink( child );
        return;
    }
    (void)::unlink( child.c_str() );
}

bool remove_dir_flat_no_symlink( const std::string& dir_path ) noexcept
{
    struct stat dir_st {};
    if ( ::lstat( dir_path.c_str(), &dir_st ) != 0 || !S_ISDIR( dir_st.st_mode ) )
    {
        return false;
    }
    const platform::UniqueDir dir( ::opendir( dir_path.c_str() ) );
    if ( !dir.valid() )
    {
        return false;
    }
    const struct dirent* ent = ::readdir( dir.get() );
    while ( ent != nullptr )
    {
        const std::string_view name( ent->d_name );
        if ( name != "." && name != ".." )
        {
            remove_child_entry_no_symlink( dir_path + "/" + ent->d_name );
        }
        ent = ::readdir( dir.get() );
    }
    return ::rmdir( dir_path.c_str() ) == 0;
}

bool copy_file_with_crc32c( const std::string& src_path,
                            const std::string& dst_path,
                            uint64_t& out_bytes,
                            uint32_t& out_crc ) noexcept
{
    const platform::UniqueFd in_fd( ::open( src_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW ) );
    if ( !in_fd.valid() )
    {
        return false;
    }
    const platform::UniqueFd out_fd( ::open( dst_path.c_str(),
                                             O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW,
                                             kFileMode ) );
    if ( !out_fd.valid() )
    {
        return false;
    }
    std::array<unsigned char, kCopyBufBytes> buf {};
    uint32_t crc = 0u;
    uint64_t total = 0u;
    int retries = 0;
    for ( ssize_t n = ::read( in_fd.get(), buf.data(), buf.size() ); n != 0;
          n = ::read( in_fd.get(), buf.data(), buf.size() ) )
    {
        if ( n < 0 )
        {
            if ( errno == EINTR && retries < kMaxEintrRetries )
            {
                ++retries;
                continue;
            }
            return false;
        }
        retries = 0;
        const size_t chunk = static_cast<size_t>( n );
        crc = core::crc32c_update( crc, buf.data(), chunk );
        if ( !write_all_fd( out_fd.get(), reinterpret_cast<const char*>( buf.data() ), chunk ) )
        {
            return false;
        }
        total += static_cast<uint64_t>( chunk );
    }
    if ( fsync_retry( out_fd.get() ) != 0 )
    {
        return false;
    }
    out_bytes = total;
    out_crc = crc;
    return true;
}

constexpr uint8_t kReadOk = 0u;
constexpr uint8_t kReadMissing = 1u;
constexpr uint8_t kReadIoError = 2u;

uint8_t classify_open_errno( const int err ) noexcept
{
    if ( err == ENOENT || err == ENOTDIR )
    {
        return kReadMissing;
    }
    return kReadIoError;
}

uint8_t compute_file_crc32c_status( const std::string& path, uint64_t& out_bytes, uint32_t& out_crc ) noexcept
{
    const platform::UniqueFd fd( ::open( path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW ) );
    if ( !fd.valid() )
    {
        return classify_open_errno( errno );
    }
    std::array<unsigned char, kCopyBufBytes> buf {};
    uint32_t crc = 0u;
    uint64_t total = 0u;
    int retries = 0;
    for ( ssize_t n = ::read( fd.get(), buf.data(), buf.size() ); n != 0;
          n = ::read( fd.get(), buf.data(), buf.size() ) )
    {
        if ( n < 0 )
        {
            if ( errno == EINTR && retries < kMaxEintrRetries )
            {
                ++retries;
                continue;
            }
            return kReadIoError;
        }
        retries = 0;
        const size_t chunk = static_cast<size_t>( n );
        crc = core::crc32c_update( crc, buf.data(), chunk );
        total += static_cast<uint64_t>( chunk );
    }
    out_bytes = total;
    out_crc = crc;
    return kReadOk;
}

bool compute_file_crc32c( const std::string& path, uint64_t& out_bytes, uint32_t& out_crc ) noexcept
{
    return compute_file_crc32c_status( path, out_bytes, out_crc ) == kReadOk;
}

bool append_sv( char*& ptr, const char* const end, const std::string_view sv ) noexcept
{
    if ( static_cast<size_t>( end - ptr ) < sv.size() )
    {
        return false;
    }
    ptr = std::copy( sv.begin(), sv.end(), ptr );
    return true;
}

bool append_u64( char*& ptr, char* const end, const uint64_t value ) noexcept
{
    const std::to_chars_result res = std::to_chars( ptr, end, value );
    if ( res.ec != std::errc {} )
    {
        return false;
    }
    ptr = res.ptr;
    return true;
}

bool append_u64_hex( char*& ptr, char* const end, const uint64_t value ) noexcept
{
    if ( !append_sv( ptr, end, "\"0x" ) )
    {
        return false;
    }
    const std::to_chars_result res = std::to_chars( ptr, end, value, 16 );
    if ( res.ec != std::errc {} )
    {
        return false;
    }
    ptr = res.ptr;
    return append_sv( ptr, end, "\"" );
}

bool format_u64_str( const uint64_t value, std::string& out_str ) noexcept
{
    std::array<char, 24> buf {};
    const std::to_chars_result res = std::to_chars( buf.data(), buf.data() + buf.size(), value );
    if ( res.ec != std::errc {} )
    {
        return false;
    }
    out_str.assign( buf.data(), static_cast<size_t>( res.ptr - buf.data() ) );
    return true;
}

bool write_manifest_json( const std::string& manifest_path,
                          const std::string_view date_tag,
                          const EmmcBackupResult& info ) noexcept
{
    std::array<char, kManifestBufBytes> buf {};
    char* ptr = buf.data();
    char* const end = buf.data() + buf.size();
    const bool ok =
        append_sv( ptr, end, R"({"schema_version":)" ) &&
        append_u64( ptr, end, kEmmcBackupManifestVersion ) &&
        append_sv( ptr, end, R"(,"backup_date":")" ) &&
        append_sv( ptr, end, date_tag ) &&
        append_sv( ptr, end, R"(","bion_generation_id":)" ) &&
        append_u64( ptr, end, info.bion_generation_id ) &&
        append_sv( ptr, end, R"(,"bion_file":"state.bion","bion_bytes":)" ) &&
        append_u64( ptr, end, info.bion_bytes ) &&
        append_sv( ptr, end, R"(,"bion_crc32c":)" ) &&
        append_u64_hex( ptr, end, info.bion_crc32c ) &&
        append_sv( ptr, end, R"(,"db_file":"episodic.db","db_bytes":)" ) &&
        append_u64( ptr, end, info.db_bytes ) &&
        append_sv( ptr, end, R"(,"db_crc32c":)" ) &&
        append_u64_hex( ptr, end, info.db_crc32c ) &&
        append_sv( ptr, end, "}\n" );
    if ( !ok )
    {
        return false;
    }
    const platform::UniqueFd fd( ::open( manifest_path.c_str(),
                                         O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW,
                                         kFileMode ) );
    if ( !fd.valid() )
    {
        return false;
    }
    const size_t len = static_cast<size_t>( ptr - buf.data() );
    if ( !write_all_fd( fd.get(), buf.data(), len ) )
    {
        return false;
    }
    return fsync_retry( fd.get() ) == 0;
}

bool query_file_size( const std::string& path, uint64_t& out_size ) noexcept
{
    struct stat st {};
    if ( ::lstat( path.c_str(), &st ) != 0 || !S_ISREG( st.st_mode ) || st.st_size < 0 )
    {
        return false;
    }
    out_size = static_cast<uint64_t>( st.st_size );
    return true;
}

Status stage_and_commit_backup( const EmmcBackupConfig& cfg,
                                SqliteWalStore& episodic_store,
                                const std::string& tmp_dir,
                                const std::string& final_dir,
                                EmmcBackupResult& tmp_res ) noexcept
{
    const std::string tmp_bion = tmp_dir + "/state.bion";
    const std::string tmp_db = tmp_dir + "/episodic.db";
    const std::string tmp_manifest = tmp_dir + "/manifest.json";
    if ( !copy_file_with_crc32c( cfg.bion_source_path, tmp_bion, tmp_res.bion_bytes, tmp_res.bion_crc32c ) )
    {
        return make_status( Errc::Failed, "emmc_backup_bion_copy_failed" );
    }
    const Status vac_st = episodic_store.vacuum_into( tmp_db );
    if ( !vac_st.ok() )
    {
        return vac_st;
    }
    bool qc_ok = false;
    const Status qc_st = episodic_store.verify_db_file_quick_check( tmp_db.c_str(), qc_ok );
    if ( !qc_st.ok() || !qc_ok )
    {
        return make_status( Errc::Failed, "emmc_backup_db_quick_check_failed" );
    }
    const platform::UniqueFd db_fd( ::open( tmp_db.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW ) );
    if ( !db_fd.valid() || fsync_retry( db_fd.get() ) != 0 )
    {
        return make_status( Errc::Failed, "emmc_backup_db_fsync_failed" );
    }
    if ( !compute_file_crc32c( tmp_db, tmp_res.db_bytes, tmp_res.db_crc32c ) ||
         !write_manifest_json( tmp_manifest, cfg.backup_date_tag, tmp_res ) ||
         !fsync_dir_path( tmp_dir ) )
    {
        return make_status( Errc::Failed, "emmc_backup_finalize_tmp_failed" );
    }
    if ( ::rename( tmp_dir.c_str(), final_dir.c_str() ) != 0 || !fsync_dir_path( cfg.backup_root_dir ) )
    {
        return make_status( Errc::Failed, "emmc_backup_rename_failed" );
    }
    return Status {};
}

}  // namespace

Status cleanup_orphan_backup_tmp_dirs( const std::string& backup_root_dir, uint32_t& out_removed ) noexcept
{
    if ( backup_root_dir.empty() )
    {
        return make_status( Errc::Invalid, "emmc_backup_root_empty" );
    }
    struct stat root_st {};
    if ( ::lstat( backup_root_dir.c_str(), &root_st ) != 0 || !S_ISDIR( root_st.st_mode ) )
    {
        return make_status( Errc::Failed, "emmc_backup_root_missing" );
    }
    const platform::UniqueDir dir( ::opendir( backup_root_dir.c_str() ) );
    if ( !dir.valid() )
    {
        return make_status( Errc::Failed, "emmc_backup_opendir_failed" );
    }
    uint32_t removed = 0u;
    const struct dirent* ent = ::readdir( dir.get() );
    while ( ent != nullptr )
    {
        const std::string_view name( ent->d_name );
        if ( has_prefix( name, "backup_" ) && has_suffix( name, ".tmp" ) )
        {
            const std::string full = backup_root_dir + "/" + ent->d_name;
            if ( remove_dir_flat_no_symlink( full ) )
            {
                ++removed;
            }
        }
        ent = ::readdir( dir.get() );
    }
    if ( removed > 0u && !fsync_dir_path( backup_root_dir ) )
    {
        return make_status( Errc::Failed, "emmc_backup_fsync_cleanup_failed" );
    }
    out_removed = removed;
    return Status {};
}

namespace
{

Status check_emmc_capacity_75pct_projected( const std::string& backup_root_dir,
                                            const uint64_t required_bytes,
                                            const uint64_t reclaimed_bytes,
                                            bool& out_ok ) noexcept
{
    if ( backup_root_dir.empty() )
    {
        return make_status( Errc::Invalid, "emmc_capacity_root_empty" );
    }
    struct statvfs st {};
    if ( ::statvfs( backup_root_dir.c_str(), &st ) != 0 || st.f_blocks == 0u )
    {
        return make_status( Errc::Failed, "emmc_statvfs_failed" );
    }
    const uint64_t block_size = static_cast<uint64_t>( ( st.f_frsize != 0u ) ? st.f_frsize : st.f_bsize );
    const uint64_t total_blocks = static_cast<uint64_t>( st.f_blocks );
    const uint64_t avail_blocks = static_cast<uint64_t>( st.f_bavail );
    if ( block_size == 0u || total_blocks > ( std::numeric_limits<uint64_t>::max() / block_size ) )
    {
        return make_status( Errc::Failed, "emmc_statvfs_overflow" );
    }
    const uint64_t total_bytes = total_blocks * block_size;
    const uint64_t avail_bytes = ( avail_blocks <= total_blocks ) ? ( avail_blocks * block_size ) : 0u;
    const uint64_t raw_used = total_bytes - avail_bytes;
    const uint64_t eff_used = ( raw_used > reclaimed_bytes ) ? ( raw_used - reclaimed_bytes ) : 0uLL;
    const uint64_t eff_avail = total_bytes - eff_used;
    if ( eff_avail < required_bytes || eff_used > ( std::numeric_limits<uint64_t>::max() - required_bytes ) )
    {
        out_ok = false;
        return Status {};
    }
    const uint64_t predicted_used = eff_used + required_bytes;
    const uint64_t max_allowed_used = ( total_bytes / kEmmcBackupMaxUsedPctDen ) * kEmmcBackupMaxUsedPctNum;
    out_ok = ( eff_used <= max_allowed_used ) && ( predicted_used <= max_allowed_used );
    return Status {};
}

}  // namespace

Status check_emmc_capacity_75pct( const std::string& backup_root_dir,
                                  const uint64_t required_bytes,
                                  bool& out_ok ) noexcept
{
    return check_emmc_capacity_75pct_projected( backup_root_dir, required_bytes, 0uLL, out_ok );
}

namespace
{

constexpr size_t kMaxManifestReadBytes = 4096u;

bool parse_completed_backup_dir_name( const std::string_view name,
                                      uint32_t& out_date,
                                      uint64_t& out_gen ) noexcept
{
    constexpr std::string_view prefix = "backup_";
    constexpr std::string_view gen_sep = "_g";
    if ( !has_prefix( name, prefix ) || has_suffix( name, ".tmp" ) )
    {
        return false;
    }
    // Expected exact format: backup_<YYYYMMDD>_g<u64>
    if ( name.size() <= prefix.size() + 8u + gen_sep.size() )
    {
        return false;
    }
    const std::string_view date_sv = name.substr( prefix.size(), 8u );
    if ( !is_safe_date_tag( date_sv ) )
    {
        return false;
    }
    if ( name.substr( prefix.size() + 8u, gen_sep.size() ) != gen_sep )
    {
        return false;
    }
    const std::string_view gen_sv = name.substr( prefix.size() + 8u + gen_sep.size() );
    uint32_t date_val = 0u;
    const std::from_chars_result d_res =
        std::from_chars( date_sv.data(), date_sv.data() + date_sv.size(), date_val );
    if ( d_res.ec != std::errc {} || d_res.ptr != date_sv.data() + date_sv.size() )
    {
        return false;
    }
    uint64_t gen_val = 0uLL;
    const std::from_chars_result g_res =
        std::from_chars( gen_sv.data(), gen_sv.data() + gen_sv.size(), gen_val );
    if ( g_res.ec != std::errc {} || g_res.ptr != gen_sv.data() + gen_sv.size() )
    {
        return false;
    }
    out_date = date_val;
    out_gen = gen_val;
    return true;
}

uint8_t read_bounded_text_file_status( const std::string& path, std::string& out_text ) noexcept
{
    const platform::UniqueFd fd( ::open( path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW ) );
    if ( !fd.valid() )
    {
        return classify_open_errno( errno );
    }
    struct stat st {};
    if ( ::fstat( fd.get(), &st ) != 0 )
    {
        return kReadIoError;
    }
    if ( !S_ISREG( st.st_mode ) || st.st_size <= 0 ||
         static_cast<uint64_t>( st.st_size ) > kMaxManifestReadBytes )
    {
        return kReadMissing;
    }
    std::array<char, kMaxManifestReadBytes> buf {};
    size_t off = 0u;
    const size_t target = static_cast<size_t>( st.st_size );
    int retries = 0;
    while ( off < target )
    {
        const ssize_t n = ::read( fd.get(), buf.data() + off, target - off );
        if ( n > 0 )
        {
            off += static_cast<size_t>( n );
            retries = 0;
            continue;
        }
        if ( n < 0 && errno == EINTR && retries < kMaxEintrRetries )
        {
            ++retries;
            continue;
        }
        return ( n == 0 ) ? kReadMissing : kReadIoError;
    }
    try
    {
        out_text.assign( buf.data(), off );
    }
    catch ( const std::exception& )
    {
        return kReadIoError;
    }
    return kReadOk;
}

bool parse_manifest_u64_field( const std::string_view json,
                               const std::string_view key,
                               uint64_t& out_val ) noexcept
{
    const size_t pos = json.find( key );
    if ( pos == std::string_view::npos || pos == 0u ||
         ( json[pos - 1u] != '{' && json[pos - 1u] != ',' ) )
    {
        return false;
    }
    const char* const start = json.data() + pos + key.size();
    const char* const end = json.data() + json.size();
    uint64_t val = 0uLL;
    const std::from_chars_result res = std::from_chars( start, end, val );
    if ( res.ec != std::errc {} || res.ptr == start || res.ptr >= end ||
         ( *res.ptr != ',' && *res.ptr != '}' ) )
    {
        return false;
    }
    out_val = val;
    return true;
}

bool parse_manifest_hex_u32_field( const std::string_view json,
                                   const std::string_view key,
                                   uint32_t& out_val ) noexcept
{
    const size_t pos = json.find( key );
    if ( pos == std::string_view::npos || pos == 0u ||
         ( json[pos - 1u] != '{' && json[pos - 1u] != ',' ) )
    {
        return false;
    }
    const char* const start = json.data() + pos + key.size();
    const char* const end = json.data() + json.size();
    uint32_t val = 0u;
    const std::from_chars_result res = std::from_chars( start, end, val, 16 );
    if ( res.ec != std::errc {} || res.ptr == start || res.ptr >= end || *res.ptr != '"' )
    {
        return false;
    }
    out_val = val;
    return true;
}

uint8_t check_bion_magic_usable( const std::string& bion_path, bool& out_usable ) noexcept
{
    out_usable = false;
    const platform::UniqueFd fd( ::open( bion_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW ) );
    if ( !fd.valid() )
    {
        return classify_open_errno( errno );
    }
    std::array<uint8_t, 8u> magic {};
    size_t off = 0u;
    int retries = 0;
    while ( off < magic.size() )
    {
        const ssize_t n = ::read( fd.get(), magic.data() + off, magic.size() - off );
        if ( n > 0 )
        {
            off += static_cast<size_t>( n );
            retries = 0;
            continue;
        }
        if ( n < 0 && errno == EINTR && retries < kMaxEintrRetries )
        {
            ++retries;
            continue;
        }
        return ( n == 0 ) ? kReadMissing : kReadIoError;
    }
    const bool v15 = ( std::memcmp( magic.data(), bion::kMagic.data(), 8u ) == 0 );
    const bool v16 = ( std::memcmp( magic.data(), bion::kMagicV16.data(), 8u ) == 0 );
    out_usable = v15 || v16;
    return kReadOk;
}

BackupDirState classify_corrupt_with_bion_probe( const std::string& dir_path, bool& out_has_usable_bion ) noexcept
{
    try
    {
        const uint8_t bion_st = check_bion_magic_usable( dir_path + "/state.bion", out_has_usable_bion );
        if ( bion_st == kReadIoError )
        {
            out_has_usable_bion = false;
            return BackupDirState::Unknown;
        }
    }
    catch ( const std::exception& )
    {
        out_has_usable_bion = false;
        return BackupDirState::Unknown;
    }
    return BackupDirState::Corrupt;
}

BackupDirState classify_completed_backup_dir( const std::string& dir_path, bool& out_has_usable_bion ) noexcept
{
    out_has_usable_bion = false;
    std::string manifest;
    uint8_t manifest_st = kReadIoError;
    try
    {
        manifest_st = read_bounded_text_file_status( dir_path + "/manifest.json", manifest );
    }
    catch ( const std::exception& )
    {
        return BackupDirState::Unknown;
    }
    if ( manifest_st == kReadIoError )
    {
        return BackupDirState::Unknown;
    }
    if ( manifest_st != kReadOk )
    {
        return classify_corrupt_with_bion_probe( dir_path, out_has_usable_bion );
    }
    const std::string_view msv( manifest );
    uint64_t schema_ver = 0uLL;
    uint64_t exp_bion_bytes = 0uLL;
    uint32_t exp_bion_crc = 0u;
    uint64_t exp_db_bytes = 0uLL;
    uint32_t exp_db_crc = 0u;
    if ( !parse_manifest_u64_field( msv, "\"schema_version\":", schema_ver ) ||
         schema_ver != kEmmcBackupManifestVersion ||
         !parse_manifest_u64_field( msv, "\"bion_bytes\":", exp_bion_bytes ) ||
         !parse_manifest_hex_u32_field( msv, R"("bion_crc32c":"0x)", exp_bion_crc ) ||
         !parse_manifest_u64_field( msv, "\"db_bytes\":", exp_db_bytes ) ||
         !parse_manifest_hex_u32_field( msv, R"("db_crc32c":"0x)", exp_db_crc ) )
    {
        return classify_corrupt_with_bion_probe( dir_path, out_has_usable_bion );
    }
    uint64_t actual_bion_bytes = 0uLL;
    uint32_t actual_bion_crc = 0u;
    uint64_t actual_db_bytes = 0uLL;
    uint32_t actual_db_crc = 0u;
    uint8_t bion_st = kReadIoError;
    uint8_t db_st = kReadIoError;
    try
    {
        bion_st = compute_file_crc32c_status( dir_path + "/state.bion", actual_bion_bytes, actual_bion_crc );
        db_st = compute_file_crc32c_status( dir_path + "/episodic.db", actual_db_bytes, actual_db_crc );
    }
    catch ( const std::exception& )
    {
        return BackupDirState::Unknown;
    }
    if ( bion_st == kReadIoError || db_st == kReadIoError )
    {
        return BackupDirState::Unknown;
    }
    const bool bion_ok = ( bion_st == kReadOk ) && ( actual_bion_bytes == exp_bion_bytes ) &&
                         ( actual_bion_crc == exp_bion_crc );
    out_has_usable_bion = bion_ok;
    const bool db_ok =
        ( db_st == kReadOk ) && ( actual_db_bytes == exp_db_bytes ) && ( actual_db_crc == exp_db_crc );
    return ( bion_ok && db_ok ) ? BackupDirState::Valid : BackupDirState::Corrupt;
}

bool try_get_regular_child_bytes( const std::string& dir_path,
                                  const char* const entry_name,
                                  uint64_t& out_bytes ) noexcept
{
    out_bytes = 0uLL;
    const std::string_view name( entry_name );
    if ( name == "." || name == ".." )
    {
        return true;
    }
    try
    {
        const std::string child = dir_path + "/" + entry_name;
        struct stat st {};
        if ( ::lstat( child.c_str(), &st ) == 0 && S_ISREG( st.st_mode ) && st.st_size > 0 && st.st_nlink == 1 )
        {
            uint64_t sz = static_cast<uint64_t>( st.st_size );
            if ( st.st_blocks > 0 )
            {
                const uint64_t alloc_bytes = static_cast<uint64_t>( st.st_blocks ) * 512uLL;
                sz = std::min( sz, alloc_bytes );
            }
            out_bytes = sz;
        }
    }
    catch ( const std::exception& )
    {
        return false;
    }
    return true;
}

uint64_t compute_dir_regular_bytes( const std::string& dir_path ) noexcept
{
    const platform::UniqueDir dir( ::opendir( dir_path.c_str() ) );
    if ( !dir.valid() )
    {
        return 0uLL;
    }
    uint64_t total = 0uLL;
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    const struct dirent* ent = ::readdir( dir.get() );
    while ( ent != nullptr )
    {
        uint64_t child_bytes = 0uLL;
        if ( !try_get_regular_child_bytes( dir_path, ent->d_name, child_bytes ) )
        {
            return total;
        }
        total = ( child_bytes > max_u64 - total ) ? max_u64 : ( total + child_bytes );
        ent = ::readdir( dir.get() );
    }
    return total;
}

bool backup_dir_entry_less( const BackupDirEntry& a, const BackupDirEntry& b ) noexcept
{
    if ( a.generation_id != b.generation_id )
    {
        return a.generation_id < b.generation_id;
    }
    if ( a.date_yyyymmdd != b.date_yyyymmdd )
    {
        return a.date_yyyymmdd < b.date_yyyymmdd;
    }
    return a.name < b.name;
}

bool try_append_backup_dir_entry( const std::string& backup_root_dir,
                                  const char* const entry_name,
                                  std::vector<BackupDirEntry>& out_entries ) noexcept
{
    uint32_t date_val = 0u;
    uint64_t gen_val = 0uLL;
    if ( !parse_completed_backup_dir_name( std::string_view( entry_name ), date_val, gen_val ) )
    {
        return true;
    }
    try
    {
        const std::string full = backup_root_dir + "/" + entry_name;
        struct stat st {};
        if ( ::lstat( full.c_str(), &st ) != 0 )
        {
            return errno == ENOENT || errno == ENOTDIR;
        }
        if ( !S_ISDIR( st.st_mode ) )
        {
            return true;
        }
        BackupDirEntry item {};
        item.name = entry_name;
        item.full_path = full;
        item.generation_id = gen_val;
        item.size_bytes = compute_dir_regular_bytes( full );
        item.date_yyyymmdd = date_val;
        item.state = classify_completed_backup_dir( full, item.has_usable_bion );
        out_entries.push_back( std::move( item ) );
    }
    catch ( const std::exception& )
    {
        return false;
    }
    return true;
}

bool list_completed_backup_dirs( const std::string& backup_root_dir,
                                 std::vector<BackupDirEntry>& out_entries ) noexcept
{
    out_entries.clear();
    const platform::UniqueDir dir( ::opendir( backup_root_dir.c_str() ) );
    if ( !dir.valid() )
    {
        return false;
    }
    errno = 0;
    const struct dirent* ent = ::readdir( dir.get() );
    while ( ent != nullptr )
    {
        if ( !try_append_backup_dir_entry( backup_root_dir, ent->d_name, out_entries ) )
        {
            return false;
        }
        errno = 0;
        ent = ::readdir( dir.get() );
    }
    if ( errno != 0 )
    {
        return false;
    }
    std::sort( out_entries.begin(), out_entries.end(), &backup_dir_entry_less );
    return true;
}

Status eval_emmc_capacity( const EmmcBackupConfig& cfg,
                           const uint64_t required_bytes,
                           const uint64_t reclaimed_bytes,
                           bool& out_ok ) noexcept
{
    if ( cfg.capacity_check_fn != nullptr )
    {
        return cfg.capacity_check_fn(
            cfg.backup_root_dir, required_bytes, reclaimed_bytes, cfg.capacity_check_ctx, out_ok );
    }
    return check_emmc_capacity_75pct_projected( cfg.backup_root_dir, required_bytes, reclaimed_bytes, out_ok );
}

uint32_t count_valid_backups( const std::vector<BackupDirEntry>& entries ) noexcept
{
    return static_cast<uint32_t>( std::count_if( entries.begin(), entries.end(), []( const BackupDirEntry& e ) {
        return e.state == BackupDirState::Valid;
    } ) );
}

uint32_t count_usable_bion_backups( const std::vector<BackupDirEntry>& entries ) noexcept
{
    return static_cast<uint32_t>( std::count_if( entries.begin(), entries.end(), []( const BackupDirEntry& e ) {
        return e.has_usable_bion;
    } ) );
}

bool can_prune_entry( const BackupDirEntry& e,
                      const BackupDirState target_state,
                      const uint32_t valid_count,
                      const uint32_t usable_bion_count ) noexcept
{
    if ( e.state != target_state )
    {
        return false;
    }
    if ( target_state == BackupDirState::Valid && valid_count <= 1u )
    {
        return false;
    }
    if ( e.has_usable_bion && usable_bion_count <= 1u )
    {
        return false;
    }
    return true;
}

uint64_t compute_eligible_reclaim_bytes( const std::vector<BackupDirEntry>& entries,
                                         const uint32_t valid_count,
                                         const uint32_t usable_bion_count ) noexcept
{
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    uint64_t total = 0uLL;
    uint32_t sim_valid = valid_count;
    uint32_t sim_usable = usable_bion_count;
    const std::array<BackupDirState, 2u> passes { BackupDirState::Corrupt, BackupDirState::Valid };
    for ( const BackupDirState target_state : passes )
    {
        for ( const BackupDirEntry& e : entries )
        {
            if ( !can_prune_entry( e, target_state, sim_valid, sim_usable ) )
            {
                continue;
            }
            total = ( e.size_bytes > max_u64 - total ) ? max_u64 : ( total + e.size_bytes );
            if ( target_state == BackupDirState::Valid )
            {
                --sim_valid;
            }
            if ( e.has_usable_bion )
            {
                --sim_usable;
            }
        }
    }
    return total;
}

constexpr uint8_t kRemoveIntact = 0u;
constexpr uint8_t kRemoveComplete = 1u;
constexpr uint8_t kRemovePartial = 2u;

uint8_t remove_backup_dir_safely( const std::string& dir_path ) noexcept
{
    std::string removing_path;
    try
    {
        removing_path = dir_path + ".removing.tmp";
    }
    catch ( const std::exception& )
    {
        return kRemoveIntact;
    }
    if ( ::rename( dir_path.c_str(), removing_path.c_str() ) != 0 )
    {
        return kRemoveIntact;
    }
    if ( remove_dir_flat_no_symlink( removing_path ) )
    {
        return kRemoveComplete;
    }
    return kRemovePartial;
}

Status prune_pass_for_capacity( const EmmcBackupConfig& cfg,
                                const uint64_t required_bytes,
                                const std::vector<BackupDirEntry>& entries,
                                const BackupDirState target_state,
                                uint32_t& valid_count,
                                uint32_t& usable_bion_count,
                                uint32_t& pruned,
                                bool& out_cap_ok,
                                bool& out_partial ) noexcept
{
    for ( const BackupDirEntry& e : entries )
    {
        if ( out_cap_ok )
        {
            break;
        }
        if ( !can_prune_entry( e, target_state, valid_count, usable_bion_count ) )
        {
            continue;
        }
        const uint8_t rm_res = remove_backup_dir_safely( e.full_path );
        if ( rm_res == kRemoveIntact )
        {
            continue;
        }
        if ( target_state == BackupDirState::Valid )
        {
            --valid_count;
        }
        if ( e.has_usable_bion )
        {
            --usable_bion_count;
        }
        ++pruned;
        const Status st = eval_emmc_capacity( cfg, required_bytes, 0uLL, out_cap_ok );
        if ( !st.ok() )
        {
            return st;
        }
        if ( rm_res == kRemovePartial )
        {
            out_partial = true;
            break;
        }
    }
    return Status {};
}

Status pre_prune_for_capacity( const EmmcBackupConfig& cfg,
                               const uint64_t required_bytes,
                               uint32_t& out_pruned,
                               bool& out_cap_ok ) noexcept
{
    out_pruned = 0u;
    std::vector<BackupDirEntry> entries;
    if ( !list_completed_backup_dirs( cfg.backup_root_dir, entries ) )
    {
        return make_status( Errc::Failed, "emmc_backup_list_failed" );
    }
    uint32_t valid_count = count_valid_backups( entries );
    uint32_t usable_bion_count = count_usable_bion_backups( entries );
    const uint64_t reclaimable = compute_eligible_reclaim_bytes( entries, valid_count, usable_bion_count );
    bool projected_ok = false;
    const Status proj_st = eval_emmc_capacity( cfg, required_bytes, reclaimable, projected_ok );
    if ( !proj_st.ok() )
    {
        return proj_st;
    }
    if ( !projected_ok )
    {
        out_cap_ok = false;
        return Status {};
    }
    uint32_t pruned = 0u;
    bool hit_partial = false;
    // Pass 1: reclaim Corrupt dirs first (never Unknown dirs or the last usable state.bion).
    Status st = prune_pass_for_capacity( cfg,
                                         required_bytes,
                                         entries,
                                         BackupDirState::Corrupt,
                                         valid_count,
                                         usable_bion_count,
                                         pruned,
                                         out_cap_ok,
                                         hit_partial );
    if ( st.ok() && !out_cap_ok && !hit_partial )
    {
        // Pass 2: reclaim oldest Valid backups until <= 75%, strictly preserving the last Valid/usable backup.
        st = prune_pass_for_capacity( cfg,
                                      required_bytes,
                                      entries,
                                      BackupDirState::Valid,
                                      valid_count,
                                      usable_bion_count,
                                      pruned,
                                      out_cap_ok,
                                      hit_partial );
    }
    if ( pruned > 0u )
    {
        (void)fsync_dir_path( cfg.backup_root_dir );
    }
    out_pruned = pruned;
    return st;
}

uint32_t prune_old_valid_backups( const EmmcBackupConfig& cfg, const std::string_view protected_name ) noexcept
{
    const uint32_t keep_limit =
        ( cfg.max_retained_backups == 0u ) ? kEmmcDefaultMaxRetainedBackups : cfg.max_retained_backups;
    std::vector<BackupDirEntry> entries;
    if ( !list_completed_backup_dirs( cfg.backup_root_dir, entries ) )
    {
        return 0u;
    }
    uint32_t valid_count = count_valid_backups( entries );
    uint32_t pruned = 0u;
    for ( const BackupDirEntry& e : entries )
    {
        if ( valid_count <= keep_limit )
        {
            break;
        }
        if ( e.state != BackupDirState::Valid || e.name == protected_name )
        {
            continue;
        }
        const uint8_t rm_res = remove_backup_dir_safely( e.full_path );
        if ( rm_res == kRemoveIntact )
        {
            continue;
        }
        --valid_count;
        ++pruned;
        if ( rm_res == kRemovePartial )
        {
            break;
        }
    }
    if ( pruned > 0u )
    {
        (void)fsync_dir_path( cfg.backup_root_dir );
    }
    return pruned;
}

Status verify_emmc_backup_capacity( const EmmcBackupConfig& cfg,
                                    const SqliteWalStore& episodic_store,
                                    const uint64_t bion_src_size,
                                    uint32_t& out_pre_pruned ) noexcept
{
    out_pre_pruned = 0u;
    if ( !cfg.enforce_used_limit_75pct )
    {
        return Status {};
    }
    uint64_t db_src_size = 0u;
    uint64_t wal_src_size = 0u;
    const std::string& src_db = episodic_store.db_path();
    if ( !src_db.empty() )
    {
        if ( !query_file_size( src_db, db_src_size ) )
        {
            return make_status( Errc::Failed, "emmc_backup_db_stat_failed" );
        }
        const std::string src_wal = src_db + "-wal";
        struct stat wal_st {};
        if ( ::lstat( src_wal.c_str(), &wal_st ) == 0 && S_ISREG( wal_st.st_mode ) && wal_st.st_size > 0 )
        {
            wal_src_size = static_cast<uint64_t>( wal_st.st_size );
        }
    }
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    if ( db_src_size > max_u64 - bion_src_size ||
         wal_src_size > max_u64 - ( bion_src_size + db_src_size ) ||
         kManifestBufBytes > max_u64 - ( bion_src_size + db_src_size + wal_src_size ) )
    {
        return make_status( Errc::NoMemory, "emmc_backup_size_overflow" );
    }
    const uint64_t required_bytes = bion_src_size + db_src_size + wal_src_size + kManifestBufBytes;
    bool cap_ok = false;
    const Status cap_st = eval_emmc_capacity( cfg, required_bytes, 0uLL, cap_ok );
    if ( !cap_st.ok() )
    {
        return cap_st;
    }
    if ( !cap_ok )
    {
        const Status pre_st = pre_prune_for_capacity( cfg, required_bytes, out_pre_pruned, cap_ok );
        if ( !pre_st.ok() )
        {
            return pre_st;
        }
    }
    if ( !cap_ok )
    {
        return make_status( Errc::NoMemory, "emmc_backup_capacity_limit" );
    }
    return Status {};
}

}  // namespace

Status run_paired_emmc_backup( const EmmcBackupConfig& cfg,
                               SqliteWalStore& episodic_store,
                               EmmcBackupResult& out_result ) noexcept
{
    if ( cfg.backup_root_dir.empty() || cfg.bion_source_path.empty() || !is_safe_date_tag( cfg.backup_date_tag ) )
    {
        return make_status( Errc::Invalid, "emmc_backup_invalid_cfg" );
    }
    if ( !episodic_store.is_open() )
    {
        return make_status( Errc::Invalid, "emmc_backup_store_closed" );
    }
    uint32_t orphans = 0u;
    const Status cln_st = cleanup_orphan_backup_tmp_dirs( cfg.backup_root_dir, orphans );
    if ( !cln_st.ok() )
    {
        return cln_st;
    }
    uint64_t bion_src_size = 0u;
    if ( !query_file_size( cfg.bion_source_path, bion_src_size ) )
    {
        return make_status( Errc::Failed, "emmc_backup_bion_stat_failed" );
    }
    std::string gen_str;
    if ( !format_u64_str( cfg.bion_generation_id, gen_str ) )
    {
        return make_status( Errc::Failed, "emmc_backup_gen_format_failed" );
    }
    const std::string base_name = "backup_" + cfg.backup_date_tag + "_g" + gen_str;
    const std::string tmp_dir = cfg.backup_root_dir + "/" + base_name + ".tmp";
    const std::string final_dir = cfg.backup_root_dir + "/" + base_name;
    struct stat exist_st {};
    if ( ::lstat( final_dir.c_str(), &exist_st ) == 0 )
    {
        return make_status( Errc::Busy, "emmc_backup_snapshot_exists" );
    }
    int log_frames = 0;
    int ckpt_frames = 0;
    const Status ckpt_st = episodic_store.wal_checkpoint( kWalCheckpointTruncate, log_frames, ckpt_frames );
    if ( !ckpt_st.ok() )
    {
        return ckpt_st;
    }
    uint32_t pre_pruned = 0u;
    const Status cap_st = verify_emmc_backup_capacity( cfg, episodic_store, bion_src_size, pre_pruned );
    if ( !cap_st.ok() )
    {
        return cap_st;
    }
    if ( ::mkdir( tmp_dir.c_str(), kDirMode ) != 0 )
    {
        return make_status( Errc::Failed, "emmc_backup_mkdir_tmp_failed" );
    }
    EmmcBackupResult tmp_res {};
    tmp_res.final_dir = final_dir;
    tmp_res.manifest_path = final_dir + "/manifest.json";
    tmp_res.bion_generation_id = cfg.bion_generation_id;
    tmp_res.orphans_removed = orphans;
    const Status stage_st = stage_and_commit_backup( cfg, episodic_store, tmp_dir, final_dir, tmp_res );
    if ( !stage_st.ok() )
    {
        (void)remove_dir_flat_no_symlink( tmp_dir );
        return stage_st;
    }
    const uint32_t post_pruned = prune_old_valid_backups( cfg, base_name );
    tmp_res.pruned_count = pre_pruned + post_pruned;
    out_result = std::move( tmp_res );
    return Status {};
}

namespace
{

constexpr size_t kBionGenHeaderBytes = 24u;
static_assert( offsetof( bion::HeaderV15, generation_id ) == 16u );
static_assert( offsetof( bion::HeaderV16, generation_id ) == 16u );

bool read_bion_slot_generation( const std::string& path, uint64_t& out_gen ) noexcept
{
    const platform::UniqueFd fd( ::open( path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC ) );
    if ( !fd.valid() )
    {
        return false;
    }
    std::array<uint8_t, kBionGenHeaderBytes> hdr {};
    std::size_t off = 0u;
    while ( off < hdr.size() )
    {
        const ssize_t n = ::read( fd.get(), hdr.data() + off, hdr.size() - off );
        if ( n < 0 && errno == EINTR )
            continue;
        if ( n <= 0 )
            return false;
        off += static_cast<std::size_t>( n );
    }
    const bool v15 = ( std::memcmp( hdr.data(), bion::kMagic.data(), 8u ) == 0 );
    const bool v16 = ( std::memcmp( hdr.data(), bion::kMagicV16.data(), 8u ) == 0 );
    if ( !v15 && !v16 )
    {
        return false;
    }
    uint64_t gen = 0uLL;
    std::memcpy( &gen, hdr.data() + 16u, sizeof( gen ) );
    out_gen = gen;
    return true;
}

bool format_utc_yyyymmdd( const int64_t epoch_sec, std::string& out_tag ) noexcept
{
    if ( epoch_sec < ipc::kMinValidEpochSec )
    {
        return false;
    }
    const time_t raw_t = static_cast<time_t>( epoch_sec );
    struct tm utc_tm {};
    if ( ::gmtime_r( &raw_t, &utc_tm ) == nullptr )
    {
        return false;
    }
    const int year = utc_tm.tm_year + 1900;
    const int mon = utc_tm.tm_mon + 1;
    const int day = utc_tm.tm_mday;
    if ( year < 2026 || year > 9999 || mon < 1 || mon > 12 || day < 1 || day > 31 )
    {
        return false;
    }
    std::array<char, 8> buf {};
    buf[0] = static_cast<char>( '0' + ( ( year / 1000 ) % 10 ) );
    buf[1] = static_cast<char>( '0' + ( ( year / 100 ) % 10 ) );
    buf[2] = static_cast<char>( '0' + ( ( year / 10 ) % 10 ) );
    buf[3] = static_cast<char>( '0' + ( year % 10 ) );
    buf[4] = static_cast<char>( '0' + ( ( mon / 10 ) % 10 ) );
    buf[5] = static_cast<char>( '0' + ( mon % 10 ) );
    buf[6] = static_cast<char>( '0' + ( ( day / 10 ) % 10 ) );
    buf[7] = static_cast<char>( '0' + ( day % 10 ) );
    try
    {
        out_tag.assign( buf.data(), buf.size() );
    }
    catch ( const std::exception& )
    {
        return false;
    }
    return true;
}

}  // namespace

Status execute_consolidate_backup_cmd( const ipc::CmdConsolidateEpisodes& cmd,
                                       const std::string& bion_state_dir,
                                       const std::string& emmc_backup_dir,
                                       const int64_t epoch_sec,
                                       const bool enforce_used_limit_75pct,
                                       SqliteWalStore& episodic_store,
                                       EmmcBackupResult& out_result,
                                       const uint32_t max_retained_backups ) noexcept
{
    if ( cmd.run_emmc_backup == 0u || cmd.bion_generation_id == 0uLL || bion_state_dir.empty() || emmc_backup_dir.empty() )
    {
        return make_status( Errc::Invalid, "emmc_backup_cmd_invalid" );
    }
    std::string date_tag;
    if ( !format_utc_yyyymmdd( epoch_sec, date_tag ) )
    {
        return make_status( Errc::Busy, "emmc_backup_rtc_unsynced" );
    }
    std::string matched_slot;
    try
    {
        const std::array<const char*, 2> slot_names { "slot_A.bion", "slot_B.bion" };
        for ( const char* const name : slot_names )
        {
            const std::string cand = bion_state_dir + "/" + name;
            uint64_t gen = 0uLL;
            if ( read_bion_slot_generation( cand, gen ) && gen == cmd.bion_generation_id )
            {
                matched_slot = cand;
                break;
            }
        }
    }
    catch ( const std::exception& )
    {
        return make_status( Errc::NoMemory, "emmc_backup_slot_alloc_failed" );
    }
    if ( matched_slot.empty() )
    {
        return make_status( Errc::Absent, "emmc_backup_generation_not_found" );
    }
    EmmcBackupConfig cfg {};
    try
    {
        cfg.backup_root_dir = emmc_backup_dir;
        cfg.bion_source_path = std::move( matched_slot );
        cfg.backup_date_tag = std::move( date_tag );
    }
    catch ( const std::exception& )
    {
        return make_status( Errc::NoMemory, "emmc_backup_cfg_alloc_failed" );
    }
    cfg.bion_generation_id = cmd.bion_generation_id;
    cfg.enforce_used_limit_75pct = enforce_used_limit_75pct;
    cfg.max_retained_backups = max_retained_backups;
    return run_paired_emmc_backup( cfg, episodic_store, out_result );
}

}  // namespace light_ai::speech
