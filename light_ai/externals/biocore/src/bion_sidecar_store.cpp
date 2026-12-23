// SPDX-License-Identifier: MIT
// externals/biocore/src/bion_sidecar_store.cpp
// POSIX atomic NVMe sidecar shard writer (510 blocks <= 600N, 4.58 MiB ping-pong),
// manifest CRC32C + bion_generation_id pin, A/B rollback, and emmc_backup.cpp recovery contract.

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "biocore/bion_sidecar_store.hpp"
#include "core/crc32c.hpp"
#include "platform/unique_dir.hpp"
#include "platform/unique_fd.hpp"

namespace
{
    constexpr uint32_t kMaxEintrRetries = 64u;
    constexpr size_t kSidecarPathBufBytes = 1024u;
    constexpr std::string_view kWorstCaseShardTmpName = "shard_509_g18446744073709551615.bin.tmp";
    using PathBuf = std::array<char, kSidecarPathBufBytes>;
    using RealPathBuf = std::array<char, PATH_MAX>;

    bool has_nul( const std::string_view sv ) noexcept
    {
        return sv.find( '\0' ) != std::string_view::npos;
    }

    std::string_view strip_trailing_slashes( std::string_view sv ) noexcept
    {
        while ( sv.size() > 1u && sv.back() == '/' )
        {
            sv.remove_suffix( 1u );
        }
        return sv;
    }

    bool paths_overlap( const std::string_view raw_a, const std::string_view raw_b ) noexcept
    {
        if ( raw_a.empty() || raw_b.empty() )
        {
            return false;
        }
        const std::string_view a = strip_trailing_slashes( raw_a );
        const std::string_view b = strip_trailing_slashes( raw_b );
        if ( a == b )
        {
            return true;
        }
        if ( a.size() < b.size() && b.substr( 0u, a.size() ) == a &&
             ( a == "/" || b[a.size()] == '/' ) )
        {
            return true;
        }
        if ( b.size() < a.size() && a.substr( 0u, b.size() ) == b &&
             ( b == "/" || a[b.size()] == '/' ) )
        {
            return true;
        }
        return false;
    }

    bool append_path_component( RealPathBuf& out, size_t& out_len, const std::string_view comp ) noexcept
    {
        if ( comp.empty() || comp == "." )
        {
            return true;
        }
        if ( comp == ".." )
        {
            while ( out_len > 1u && out[out_len - 1u] != '/' )
            {
                --out_len;
            }
            if ( out_len > 1u )
            {
                --out_len;
            }
            out[out_len] = '\0';
            return true;
        }
        const size_t need_sep = ( out_len > 1u ) ? 1u : 0u;
        if ( comp.size() + need_sep >= out.size() - out_len )
        {
            return false;
        }
        if ( need_sep != 0u )
        {
            out[out_len] = '/';
            ++out_len;
        }
        std::memcpy( out.data() + out_len, comp.data(), comp.size() );
        out_len += comp.size();
        out[out_len] = '\0';
        return true;
    }

    bool normalize_tail_into( const std::string_view base_real,
                              const std::string_view tail,
                              RealPathBuf& out ) noexcept
    {
        if ( base_real.empty() || base_real.size() >= out.size() )
        {
            return false;
        }
        const std::string_view clean_base = strip_trailing_slashes( base_real );
        std::memcpy( out.data(), clean_base.data(), clean_base.size() );
        size_t out_len = clean_base.size();
        out[out_len] = '\0';
        size_t pos = 0u;
        while ( pos < tail.size() )
        {
            while ( pos < tail.size() && tail[pos] == '/' )
            {
                ++pos;
            }
            const size_t start = pos;
            while ( pos < tail.size() && tail[pos] != '/' )
            {
                ++pos;
            }
            if ( pos > start && !append_path_component( out, out_len, tail.substr( start, pos - start ) ) )
            {
                return false;
            }
        }
        return true;
    }

    bool make_abs_path( const std::string_view raw, RealPathBuf& out, size_t& out_len ) noexcept
    {
        if ( raw.empty() || has_nul( raw ) )
        {
            return false;
        }
        if ( raw.front() == '/' )
        {
            if ( raw.size() >= out.size() )
            {
                return false;
            }
            std::memcpy( out.data(), raw.data(), raw.size() );
            out[raw.size()] = '\0';
            out_len = raw.size();
            return true;
        }
        if ( ::getcwd( out.data(), out.size() ) == nullptr )
        {
            return false;
        }
        const size_t cwd_len = std::strlen( out.data() );
        const size_t need_sep = ( cwd_len > 0u && out[cwd_len - 1u] != '/' ) ? 1u : 0u;
        if ( raw.size() + need_sep >= out.size() - cwd_len )
        {
            return false;
        }
        size_t pos = cwd_len;
        if ( need_sep != 0u )
        {
            out[pos] = '/';
            ++pos;
        }
        std::memcpy( out.data() + pos, raw.data(), raw.size() );
        pos += raw.size();
        out[pos] = '\0';
        out_len = pos;
        return true;
    }

    int try_resolve_prefix( RealPathBuf& work,
                            const size_t abs_len,
                            const size_t prefix_len,
                            RealPathBuf& out ) noexcept
    {
        RealPathBuf ancestor_real {};
        const char saved = work[prefix_len];
        work[prefix_len] = '\0';
        const bool resolved = ( ::realpath( work.data(), ancestor_real.data() ) != nullptr );
        const int err = errno;
        work[prefix_len] = saved;
        if ( !resolved )
        {
            return ( err == ENOENT || err == ENOTDIR ) ? 0 : -1;
        }
        const std::string_view tail( work.data() + prefix_len, abs_len - prefix_len );
        if ( !normalize_tail_into( ancestor_real.data(), tail, out ) )
        {
            return -1;
        }
        if ( ::realpath( out.data(), ancestor_real.data() ) != nullptr )
        {
            out = ancestor_real;
            return 1;
        }
        return ( errno == ENOENT || errno == ENOTDIR ) ? 1 : -1;
    }

    bool resolve_ancestor_and_normalize( const std::string_view raw, RealPathBuf& out ) noexcept
    {
        RealPathBuf work {};
        size_t abs_len = 0u;
        if ( !make_abs_path( raw, work, abs_len ) )
        {
            return false;
        }
        if ( ::realpath( work.data(), out.data() ) != nullptr )
        {
            return true;
        }
        if ( errno != ENOENT && errno != ENOTDIR )
        {
            return false;
        }
        size_t split = abs_len;
        while ( split > 0u )
        {
            const size_t slash = std::string_view( work.data(), split ).rfind( '/' );
            if ( slash == std::string_view::npos )
            {
                return false;
            }
            const size_t prefix_len = ( slash == 0u ) ? 1u : slash;
            const int rc = try_resolve_prefix( work, abs_len, prefix_len, out );
            if ( rc != 0 )
            {
                return rc > 0;
            }
            split = slash;
        }
        return false;
    }

    bool join_path_buf( const std::string_view dir, const std::string_view name, PathBuf& out ) noexcept
    {
        out[0] = '\0';
        if ( dir.empty() || name.empty() || has_nul( dir ) || has_nul( name ) )
        {
            return false;
        }
        const size_t sep = ( dir.back() == '/' ) ? 0u : 1u;
        if ( dir.size() >= out.size() )
        {
            return false;
        }
        const size_t room_after_dir = out.size() - dir.size();
        if ( sep >= room_after_dir )
        {
            return false;
        }
        const size_t room_for_name = room_after_dir - sep;
        if ( name.size() >= room_for_name )
        {
            return false;
        }
        std::memcpy( out.data(), dir.data(), dir.size() );
        if ( sep != 0u )
        {
            out[dir.size()] = '/';
        }
        const size_t name_pos = dir.size() + sep;
        std::memcpy( out.data() + name_pos, name.data(), name.size() );
        out[name_pos + name.size()] = '\0';
        return true;
    }

    bool format_shard_filename( const uint32_t shard_id,
                                const uint64_t shard_gen,
                                const bool is_tmp,
                                std::array<char, 96>& out ) noexcept
    {
        out[0] = '\0';
        constexpr std::string_view prefix = "shard_";
        constexpr std::string_view mid = "_g";
        const std::string_view suffix = is_tmp ? ".bin.tmp" : ".bin";
        char* cur = out.data();
        char* const end = out.data() + out.size() - 1u;
        if ( static_cast<size_t>( end - cur ) < prefix.size() )
        {
            return false;
        }
        std::memcpy( cur, prefix.data(), prefix.size() );
        cur += prefix.size();
        const std::to_chars_result r_id = std::to_chars( cur, end, shard_id );
        if ( r_id.ec != std::errc {} )
        {
            return false;
        }
        cur = r_id.ptr;
        if ( static_cast<size_t>( end - cur ) < mid.size() )
        {
            return false;
        }
        std::memcpy( cur, mid.data(), mid.size() );
        cur += mid.size();
        const std::to_chars_result r_gen = std::to_chars( cur, end, shard_gen );
        if ( r_gen.ec != std::errc {} )
        {
            return false;
        }
        cur = r_gen.ptr;
        if ( static_cast<size_t>( end - cur ) < suffix.size() )
        {
            return false;
        }
        std::memcpy( cur, suffix.data(), suffix.size() );
        cur += suffix.size();
        *cur = '\0';
        return true;
    }

    const char* manifest_filename( const biocore::BionSlotId slot, const bool is_tmp ) noexcept
    {
        if ( slot == biocore::BionSlotId::SlotB )
        {
            return is_tmp ? "manifest_B.bin.tmp" : "manifest_B.bin";
        }
        return is_tmp ? "manifest_A.bin.tmp" : "manifest_A.bin";
    }

    int open_retry( const char* const path, const int flags, const mode_t mode ) noexcept
    {
        for ( uint32_t i = 0u; i < kMaxEintrRetries; ++i )
        {
            const int fd = ::open( path, flags, mode );
            if ( fd >= 0 || errno != EINTR )
            {
                return fd;
            }
        }
        errno = EINTR;
        return -1;
    }

    int fsync_retry( const int fd ) noexcept
    {
        for ( uint32_t i = 0u; i < kMaxEintrRetries; ++i )
        {
            const int rc = ::fsync( fd );
            if ( rc == 0 || errno != EINTR )
            {
                return rc;
            }
        }
        errno = EINTR;
        return -1;
    }

    int fdatasync_retry( const int fd ) noexcept
    {
        for ( uint32_t i = 0u; i < kMaxEintrRetries; ++i )
        {
            const int rc = ::fdatasync( fd );
            if ( rc == 0 || errno != EINTR )
            {
                return rc;
            }
        }
        errno = EINTR;
        return -1;
    }

    Status write_all_fd( const int fd, const uint8_t* const data, const size_t len ) noexcept
    {
        size_t written = 0u;
        uint32_t retries = 0u;
        while ( written < len && retries < kMaxEintrRetries )
        {
            const ssize_t n = ::write( fd, data + written, len - written );
            if ( n < 0 )
            {
                if ( errno == EINTR )
                {
                    ++retries;
                    continue;
                }
                return errno_status( Errc::Failed, "bion_sidecar_store write failed", errno );
            }
            if ( n == 0 )
            {
                return errno_status( Errc::Failed, "bion_sidecar_store write returned 0", EIO );
            }
            written += static_cast<size_t>( n );
        }
        if ( written < len )
        {
            return errno_status( Errc::Failed, "bion_sidecar_store write EINTR limit", EINTR );
        }
        return {};
    }

    Status read_exact_fd( const int fd, uint8_t* const dst, const size_t len ) noexcept
    {
        size_t pos = 0u;
        uint32_t retries = 0u;
        while ( pos < len && retries < kMaxEintrRetries )
        {
            const ssize_t n = ::read( fd, dst + pos, len - pos );
            if ( n < 0 )
            {
                if ( errno == EINTR )
                {
                    ++retries;
                    continue;
                }
                return errno_status( Errc::Failed, "bion_sidecar_store read failed", errno );
            }
            if ( n == 0 )
            {
                break;
            }
            pos += static_cast<size_t>( n );
        }
        if ( pos != len )
        {
            return errno_status( Errc::Failed, "bion_sidecar_store short read", EIO );
        }
        return {};
    }

    Status fsync_dir( const char* const dir_path ) noexcept
    {
        const light_ai::platform::UniqueFd dir_fd( open_retry( dir_path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC, 0 ) );
        if ( !dir_fd.valid() )
        {
            return errno_status( Errc::Failed, "bion_sidecar_store open dir failed", errno );
        }
        if ( fsync_retry( dir_fd.get() ) != 0 )
        {
            return errno_status( Errc::Failed, "bion_sidecar_store fsync dir failed", errno );
        }
        return {};
    }

    void remove_tmp_best_effort( const char* const path ) noexcept
    {
        if ( ::unlink( path ) != 0 )
        {
            errno = 0;
        }
    }

    bool is_hard_io_fault( const Status& st ) noexcept
    {
        return !st.ok() && st.kind() == Status::Sys::Errno &&
               ( st.sys() == EIO || st.sys() == EROFS || st.sys() == EACCES || st.sys() == EPERM );
    }

    Status atomic_write_file( const char* const dir_path,
                              const char* const tmp_path,
                              const char* const final_path,
                              const uint8_t* const data,
                              const size_t len ) noexcept
    {
        light_ai::platform::UniqueFd fd(
            open_retry( tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644 ) );
        if ( !fd.valid() )
        {
            return errno_status( Errc::Failed, "bion_sidecar_store open tmp failed", errno );
        }
        const Status wst = write_all_fd( fd.get(), data, len );
        if ( !wst.ok() )
        {
            remove_tmp_best_effort( tmp_path );
            return wst;
        }
        if ( fdatasync_retry( fd.get() ) != 0 )
        {
            const int err = errno;
            remove_tmp_best_effort( tmp_path );
            return errno_status( Errc::Failed, "bion_sidecar_store fdatasync failed", err );
        }
        if ( fd.close_checked() != 0 )
        {
            const int err = errno;
            remove_tmp_best_effort( tmp_path );
            return errno_status( Errc::Failed, "bion_sidecar_store close failed", err );
        }
        if ( ::rename( tmp_path, final_path ) != 0 )
        {
            const int err = errno;
            remove_tmp_best_effort( tmp_path );
            return errno_status( Errc::Failed, "bion_sidecar_store rename failed", err );
        }
        return fsync_dir( dir_path );
    }

    Status read_whole_regular_file( const char* const path,
                                    const uint64_t max_bytes,
                                    std::vector<uint8_t>& out ) noexcept
    {
        const light_ai::platform::UniqueFd fd( open_retry( path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC, 0 ) );
        if ( !fd.valid() )
        {
            const Errc ec = ( errno == ENOENT ) ? Errc::Absent : Errc::Failed;
            return errno_status( ec, "bion_sidecar_store open for read failed", errno );
        }
        struct stat st {};
        if ( ::fstat( fd.get(), &st ) != 0 )
        {
            return errno_status( Errc::Failed, "bion_sidecar_store fstat failed", errno );
        }
        if ( !S_ISREG( st.st_mode ) || st.st_size < 0 )
        {
            return make_status( Errc::Invalid, "bion_sidecar_store path is not a regular file" );
        }
        const uint64_t file_len = static_cast<uint64_t>( st.st_size );
        if ( file_len > max_bytes )
        {
            return make_status( Errc::Invalid, "bion_sidecar_store file exceeds size cap" );
        }
        std::vector<uint8_t> staged;
        try
        {
            staged.resize( static_cast<size_t>( file_len ) );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "bion_sidecar_store read alloc failed" );
        }
        if ( file_len > 0uLL )
        {
            const Status rst = read_exact_fd( fd.get(), staged.data(), staged.size() );
            if ( !rst.ok() )
            {
                return rst;
            }
        }
        out.swap( staged );
        return {};
    }

    bool ends_with_tmp( const std::string_view name ) noexcept
    {
        constexpr std::string_view suffix = ".tmp";
        return name.size() > suffix.size() &&
               name.substr( name.size() - suffix.size() ) == suffix;
    }

    bool try_unlink_orphan_tmp( const std::string_view dir_path, const std::string_view name ) noexcept
    {
        if ( !ends_with_tmp( name ) )
        {
            return false;
        }
        PathBuf full_path {};
        if ( !join_path_buf( dir_path, name, full_path ) )
        {
            return false;
        }
        return ::unlink( full_path.data() ) == 0;
    }

    Status validate_waf_config( const biocore::BionSidecarStoreConfig& cfg ) noexcept
    {
        if ( cfg.max_dirty_shards_per_cycle == 0u || cfg.max_dirty_shards_per_day == 0u ||
             cfg.max_daily_logical_delta_bytes == 0uLL || cfg.max_daily_physical_waf_bytes == 0uLL ||
             cfg.waf_multiplier == 0u )
        {
            return make_status( Errc::Invalid, "bion_sidecar_store zero WAF or shard cap" );
        }
        if ( cfg.max_dirty_shards_per_cycle >= bion::kSidecarMaxShards && !cfg.allow_cold_reinit_full_sweep )
        {
            return make_status( Errc::Invalid,
                                "bion_sidecar_store full-sweep cycle cap requires allow_cold_reinit_full_sweep" );
        }
        return {};
    }

    Status resolve_and_validate_sidecar_dirs( const biocore::BionSidecarStoreConfig& cfg,
                                              RealPathBuf& out_canon_nvme ) noexcept
    {
        if ( cfg.nvme_sidecar_dir.empty() || has_nul( cfg.nvme_sidecar_dir ) || has_nul( cfg.emmc_backup_dir ) )
        {
            return make_status( Errc::Invalid, "bion_sidecar_store invalid directory path" );
        }
        const std::string_view lstat_sv = strip_trailing_slashes( cfg.nvme_sidecar_dir );
        RealPathBuf lstat_buf {};
        if ( lstat_sv.size() >= lstat_buf.size() )
        {
            return make_status( Errc::Invalid, "bion_sidecar_store nvme_sidecar_dir path too long" );
        }
        std::memcpy( lstat_buf.data(), lstat_sv.data(), lstat_sv.size() );
        lstat_buf[lstat_sv.size()] = '\0';
        struct stat lst {};
        if ( ::lstat( lstat_buf.data(), &lst ) != 0 )
        {
            return make_status( Errc::Invalid, "bion_sidecar_store nvme_sidecar_dir does not exist" );
        }
        if ( S_ISLNK( lst.st_mode ) )
        {
            return make_status( Errc::Invalid, "bion_sidecar_store forbids symlink nvme_sidecar_dir" );
        }
        if ( !S_ISDIR( lst.st_mode ) )
        {
            return make_status( Errc::Invalid, "bion_sidecar_store nvme_sidecar_dir is not a directory" );
        }
        RealPathBuf canon_nvme {};
        if ( ::realpath( cfg.nvme_sidecar_dir.c_str(), canon_nvme.data() ) == nullptr )
        {
            return errno_status( Errc::Invalid, "bion_sidecar_store nvme_sidecar_dir realpath failed", errno );
        }
        if ( !cfg.emmc_backup_dir.empty() )
        {
            RealPathBuf canon_emmc {};
            if ( !resolve_ancestor_and_normalize( cfg.emmc_backup_dir, canon_emmc ) )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store emmc_backup_dir canonicalize failed" );
            }
            if ( paths_overlap( canon_nvme.data(), canon_emmc.data() ) )
            {
                return make_status( Errc::Invalid,
                                    "bion_sidecar_store forbids sidecar writes inside emmc_backup_dir" );
            }
        }
        PathBuf probe {};
        if ( !join_path_buf( canon_nvme.data(), kWorstCaseShardTmpName, probe ) )
        {
            return make_status( Errc::Invalid, "bion_sidecar_store nvme_sidecar_dir path too long" );
        }
        out_canon_nvme = canon_nvme;
        return {};
    }
}  // namespace

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        Status BionSidecarStore::init( const BionSidecarStoreConfig& cfg ) noexcept
        {
            const Status waf_st = validate_waf_config( cfg );
            if ( !waf_st.ok() )
            {
                return waf_st;
            }
            RealPathBuf canon_nvme {};
            const Status dir_st = resolve_and_validate_sidecar_dirs( cfg, canon_nvme );
            if ( !dir_st.ok() )
            {
                return dir_st;
            }
            BionSidecarStoreConfig next_cfg {};
            try
            {
                next_cfg.nvme_sidecar_dir.assign( canon_nvme.data() );
                next_cfg.emmc_backup_dir = cfg.emmc_backup_dir;
                next_cfg.ping_pong_half_bytes = cfg.ping_pong_half_bytes;
                next_cfg.max_dirty_shards_per_cycle = cfg.max_dirty_shards_per_cycle;
                next_cfg.max_dirty_shards_per_day = cfg.max_dirty_shards_per_day;
                next_cfg.max_daily_logical_delta_bytes = cfg.max_daily_logical_delta_bytes;
                next_cfg.max_daily_physical_waf_bytes = cfg.max_daily_physical_waf_bytes;
                next_cfg.waf_multiplier = cfg.waf_multiplier;
                next_cfg.allow_cold_reinit_full_sweep = cfg.allow_cold_reinit_full_sweep;
            }
            catch ( const std::bad_alloc& )
            {
                return make_status( Errc::NoMemory, "bion_sidecar_store config allocation failed" );
            }
            const Status pp_st = ping_pong_.init( cfg.ping_pong_half_bytes );
            if ( !pp_st.ok() )
            {
                return pp_st;
            }
            config_ = std::move( next_cfg );
            dirty_shards_written_ = 0uLL;
            dirty_bytes_written_ = 0uLL;
            cycle_dirty_shards_ = 0u;
            daily_dirty_shards_ = 0u;
            daily_logical_delta_bytes_ = 0uLL;
            daily_physical_waf_bytes_ = 0uLL;
            cold_reinit_mode_ = false;
            read_only_ = false;
            initialized_ = true;
            return {};
        }

        Status BionSidecarStore::check_dirty_shard_budget( const uint64_t payload_bytes,
                                                           uint64_t& out_delta_waf ) const noexcept
        {
            const uint64_t mult = static_cast<uint64_t>( config_.waf_multiplier );
            if ( payload_bytes > std::numeric_limits<uint64_t>::max() / mult )
            {
                return make_status( Errc::NoMemory, "bion_sidecar_store physical WAF byte overflow" );
            }
            const uint64_t delta_waf = payload_bytes * mult;
            if ( !cold_reinit_mode_ &&
                 ( cycle_dirty_shards_ >= config_.max_dirty_shards_per_cycle ||
                   cycle_dirty_shards_ >= ( bion::kSidecarMaxShards - 1u ) ) )
            {
                return make_status( Errc::Invalid,
                                    "bion_sidecar_store cycle dirty shard or full-sweep cap exceeded" );
            }
            if ( !cold_reinit_mode_ && daily_dirty_shards_ >= config_.max_dirty_shards_per_day )
            {
                return make_status( Errc::NoMemory, "bion_sidecar_store daily dirty shard cap exceeded" );
            }
            if ( payload_bytes > config_.max_daily_logical_delta_bytes - daily_logical_delta_bytes_ )
            {
                return make_status( Errc::NoMemory, "bion_sidecar_store daily logical delta cap exceeded" );
            }
            if ( delta_waf > config_.max_daily_physical_waf_bytes - daily_physical_waf_bytes_ )
            {
                return make_status( Errc::NoMemory, "bion_sidecar_store daily physical WAF cap exceeded" );
            }
            out_delta_waf = delta_waf;
            return {};
        }

        Status BionSidecarStore::write_dirty_shard_atomic( const uint32_t shard_id,
                                                           const uint16_t area_id,
                                                           const uint16_t neuron_count,
                                                           const uint64_t shard_generation_id,
                                                           const uint8_t* const payload,
                                                           const uint32_t payload_len,
                                                           bion::SidecarShardEntry& out_entry ) noexcept
        {
            if ( !initialized_ )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store not initialized" );
            }
            if ( read_only_ )
            {
                return make_status( Errc::Failed, "bion_sidecar_store latched read-only after storage I/O fault" );
            }
            if ( payload == nullptr || payload_len == 0u || payload_len > ping_pong_.half_capacity() )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store invalid dirty shard payload" );
            }
            bion::SidecarShardEntry candidate {};
            candidate.shard_id = shard_id;
            candidate.area_id = area_id;
            candidate.neuron_count = neuron_count;
            candidate.byte_length = payload_len;
            candidate.shard_generation_id = shard_generation_id;
            candidate.payload_crc32c = core::crc32c( payload, payload_len );
            const Status vst = bion::validate_sidecar_shard_entry(
                candidate, shard_generation_id, bion::kSidecarMaxNeuronsPerShard );
            if ( !vst.ok() )
            {
                return vst;
            }
            uint64_t delta_waf = 0uLL;
            const Status budget_st = check_dirty_shard_budget( static_cast<uint64_t>( payload_len ), delta_waf );
            if ( !budget_st.ok() )
            {
                return budget_st;
            }

            uint32_t staged_idx = 0u;
            const Status stage_st = ping_pong_.stage_dirty_payload( payload, payload_len, staged_idx );
            if ( !stage_st.ok() )
            {
                return stage_st;
            }
            std::array<char, 96> tmp_name {};
            std::array<char, 96> final_name {};
            if ( !format_shard_filename( shard_id, shard_generation_id, true, tmp_name ) ||
                 !format_shard_filename( shard_id, shard_generation_id, false, final_name ) )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store shard filename format failed" );
            }
            PathBuf tmp_path {};
            PathBuf final_path {};
            if ( !join_path_buf( config_.nvme_sidecar_dir, tmp_name.data(), tmp_path ) ||
                 !join_path_buf( config_.nvme_sidecar_dir, final_name.data(), final_path ) )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store shard path too long" );
            }
            const Status wst = atomic_write_file( config_.nvme_sidecar_dir.c_str(),
                                                  tmp_path.data(),
                                                  final_path.data(),
                                                  ping_pong_.staging_data(),
                                                  ping_pong_.staging_size() );
            if ( !wst.ok() )
            {
                if ( is_hard_io_fault( wst ) )
                {
                    read_only_ = true;
                }
                return wst;
            }
            ping_pong_.flip_active();
            ++dirty_shards_written_;
            dirty_bytes_written_ += payload_len;
            ++cycle_dirty_shards_;
            ++daily_dirty_shards_;
            daily_logical_delta_bytes_ += static_cast<uint64_t>( payload_len );
            daily_physical_waf_bytes_ += delta_waf;
            out_entry = candidate;
            return {};
        }

        Status BionSidecarStore::commit_manifest_slot_atomic( const BionSlotId slot,
                                                              const bion::SidecarManifest& manifest,
                                                              uint32_t& out_manifest_crc32c ) noexcept
        {
            if ( !initialized_ )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store not initialized" );
            }
            if ( read_only_ )
            {
                return make_status( Errc::Failed, "bion_sidecar_store latched read-only after storage I/O fault" );
            }
            if ( slot != BionSlotId::SlotA && slot != BionSlotId::SlotB )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store manifest slot must be SlotA or SlotB" );
            }
            std::array<uint8_t, bion::kSidecarMaxManifestBytes> wire_buf {};
            size_t wire_len = 0u;
            uint32_t manifest_crc = 0u;
            const Status ser_st = bion::serialize_sidecar_manifest_into(
                manifest, wire_buf.data(), wire_buf.size(), wire_len, manifest_crc );
            if ( !ser_st.ok() )
            {
                return ser_st;
            }
            PathBuf tmp_path {};
            PathBuf final_path {};
            if ( !join_path_buf( config_.nvme_sidecar_dir, manifest_filename( slot, true ), tmp_path ) ||
                 !join_path_buf( config_.nvme_sidecar_dir, manifest_filename( slot, false ), final_path ) )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store manifest path too long" );
            }
            const Status wst = atomic_write_file( config_.nvme_sidecar_dir.c_str(),
                                                  tmp_path.data(),
                                                  final_path.data(),
                                                  wire_buf.data(),
                                                  wire_len );
            if ( !wst.ok() )
            {
                if ( is_hard_io_fault( wst ) )
                {
                    read_only_ = true;
                }
                return wst;
            }
            out_manifest_crc32c = manifest_crc;
            return {};
        }

        Status BionSidecarStore::read_and_verify_shard( const bion::SidecarShardEntry& entry,
                                                        std::vector<uint8_t>& out_payload ) const noexcept
        {
            if ( !initialized_ )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store not initialized" );
            }
            const Status vst = bion::validate_sidecar_shard_entry(
                entry, entry.shard_generation_id, bion::kSidecarMaxNeuronsPerShard );
            if ( !vst.ok() )
            {
                return vst;
            }
            std::array<char, 96> shard_name {};
            if ( !format_shard_filename( entry.shard_id, entry.shard_generation_id, false, shard_name ) )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store shard filename format failed" );
            }
            PathBuf shard_path {};
            if ( !join_path_buf( config_.nvme_sidecar_dir, shard_name.data(), shard_path ) )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store shard path too long" );
            }
            std::vector<uint8_t> staged;
            const Status rst = read_whole_regular_file( shard_path.data(), bion::kSidecarMaxShardPayloadBytes, staged );
            if ( !rst.ok() )
            {
                return rst;
            }
            if ( staged.size() != entry.byte_length )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store shard byte_length mismatch" );
            }
            const uint32_t actual_crc = core::crc32c( staged.data(), staged.size() );
            if ( actual_crc != entry.payload_crc32c )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store shard payload_crc32c mismatch" );
            }
            out_payload.swap( staged );
            return {};
        }

        Status BionSidecarStore::verify_slot_sidecar_pair( const BionSlotId slot,
                                                           const uint8_t* const bion_bytes,
                                                           const uint64_t bion_len,
                                                           bion::SidecarManifest& out_manifest,
                                                           uint64_t& out_gen_id ) const noexcept
        {
            if ( slot != BionSlotId::SlotA && slot != BionSlotId::SlotB )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store invalid slot for pair verification" );
            }
            const Status val_st = bion::validate_file_v16( bion_bytes, bion_len );
            if ( !val_st.ok() )
            {
                return val_st;
            }
            bion::HeaderV16 hdr {};
            std::memcpy( &hdr, bion_bytes, sizeof( hdr ) );
            bool has_r3 = false;
            bion::Tier1SchemaMetaV16R3 meta_r3 {};
            const Status r3_st = bion::extract_tier1_meta_v16_r3( bion_bytes, bion_len, has_r3, meta_r3 );
            if ( !r3_st.ok() || !has_r3 )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store slot is not valid v16 r3" );
            }
            PathBuf manifest_path {};
            if ( !join_path_buf( config_.nvme_sidecar_dir, manifest_filename( slot, false ), manifest_path ) )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store manifest path too long" );
            }
            std::vector<uint8_t> raw_manifest;
            const Status read_st =
                read_whole_regular_file( manifest_path.data(), bion::kSidecarMaxManifestBytes, raw_manifest );
            if ( !read_st.ok() )
            {
                return read_st;
            }
            bion::SidecarManifest parsed {};
            const Status dec_st =
                bion::deserialize_sidecar_manifest( raw_manifest.data(), raw_manifest.size(), parsed );
            if ( !dec_st.ok() )
            {
                return dec_st;
            }
            const Status pin_st = bion::verify_sidecar_manifest_pin(
                parsed, hdr.generation_id, meta_r3.sidecar_manifest_crc32c, hdr.struct_schema_hash );
            if ( !pin_st.ok() )
            {
                return pin_st;
            }
            if ( parsed.header.shard_count != meta_r3.shard_count ||
                 parsed.header.total_neurons != meta_r3.total_neurons ||
                 parsed.header.max_neurons_per_shard != static_cast<uint32_t>( meta_r3.max_neurons_per_shard ) )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store manifest topology mismatch with r3 meta" );
            }
            std::vector<uint8_t> shard_buf;
            for ( const bion::SidecarShardEntry& entry : parsed.entries )
            {
                const Status sst = read_and_verify_shard( entry, shard_buf );
                if ( !sst.ok() )
                {
                    return sst;
                }
            }
            out_manifest = std::move( parsed );
            out_gen_id = hdr.generation_id;
            return {};
        }

        Status BionSidecarStore::recover_paired_with_bion( const BionRecoveryResult& primary_bion,
                                                           const BionSlotId fallback_slot,
                                                           const uint8_t* const fallback_bion_bytes,
                                                           const uint64_t fallback_bion_len,
                                                           BionSidecarRecoveryResult& out_result ) const noexcept
        {
            if ( !initialized_ )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store not initialized" );
            }
            // Risk #28 emmc_backup.cpp recovery contract: never load orphan NVMe shards on eMMC/Seed restore.
            if ( primary_bion.source == RecoverySource::EmmcBackup ||
                 primary_bion.source == RecoverySource::SeedGenome )
            {
                out_result = BionSidecarRecoveryResult {};
                out_result.action = SidecarRecoveryAction::ColdReinitFromSeed;
                out_result.active_slot = primary_bion.active_slot;
                return {};
            }
            if ( primary_bion.source != RecoverySource::SlotA && primary_bion.source != RecoverySource::SlotB )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store invalid primary recovery source" );
            }
            const BionSlotId expected_slot =
                ( primary_bion.source == RecoverySource::SlotA ) ? BionSlotId::SlotA : BionSlotId::SlotB;
            if ( primary_bion.active_slot != expected_slot )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store primary active_slot mismatches source" );
            }
            bion::Tier1SchemaKind kind = bion::Tier1SchemaKind::Unknown;
            if ( primary_bion.format_tag == bion::BionFormatTag::V16 )
            {
                const Status kind_st = bion::detect_tier1_schema_kind_v16(
                    primary_bion.bytes.data(), primary_bion.bytes.size(), kind );
                if ( !kind_st.ok() )
                {
                    return kind_st;
                }
            }
            if ( kind != bion::Tier1SchemaKind::V16R3 )
            {
                out_result = BionSidecarRecoveryResult {};
                out_result.action = SidecarRecoveryAction::NotRequiredLegacyFormat;
                out_result.active_slot = primary_bion.active_slot;
                out_result.generation_id = primary_bion.generation_id;
                return {};
            }
            bion::SidecarManifest manifest {};
            uint64_t gen = 0uLL;
            if ( verify_slot_sidecar_pair( primary_bion.active_slot, primary_bion.bytes.data(),
                                           primary_bion.bytes.size(), manifest, gen ).ok() )
            {
                out_result = BionSidecarRecoveryResult { SidecarRecoveryAction::LoadedPrimary,
                                                         primary_bion.active_slot, gen,
                                                         manifest.header.shard_count, std::move( manifest ) };
                return {};
            }
            const bool can_fallback = ( fallback_bion_bytes != nullptr ) &&
                                      ( fallback_bion_len >= bion::kHeaderBytesV16 ) &&
                                      ( fallback_slot != BionSlotId::None ) &&
                                      ( fallback_slot != primary_bion.active_slot );
            if ( can_fallback &&
                 verify_slot_sidecar_pair( fallback_slot, fallback_bion_bytes, fallback_bion_len,
                                           manifest, gen ).ok() )
            {
                out_result = BionSidecarRecoveryResult { SidecarRecoveryAction::RolledBackToPreviousSlot,
                                                         fallback_slot, gen,
                                                         manifest.header.shard_count, std::move( manifest ) };
                return {};
            }
            out_result = BionSidecarRecoveryResult {};
            out_result.action = SidecarRecoveryAction::ColdReinitFromSeed;
            return {};
        }

        Status BionSidecarStore::cleanup_orphan_tmp_files( uint32_t& out_removed ) const noexcept
        {
            if ( !initialized_ )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store not initialized" );
            }
            light_ai::platform::UniqueFd dir_fd(
                open_retry( config_.nvme_sidecar_dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC, 0 ) );
            if ( !dir_fd.valid() )
            {
                return errno_status( Errc::Failed, "bion_sidecar_store open dir failed", errno );
            }
            const light_ai::platform::UniqueDir dir( ::fdopendir( dir_fd.get() ) );
            if ( !dir.valid() )
            {
                return errno_status( Errc::Failed, "bion_sidecar_store fdopendir failed", errno );
            }
            static_cast<void>( dir_fd.release() );
            uint32_t removed = 0u;
            const dirent* ent = ::readdir( dir.get() );
            while ( ent != nullptr )
            {
                if ( try_unlink_orphan_tmp( config_.nvme_sidecar_dir, ent->d_name ) )
                {
                    ++removed;
                }
                ent = ::readdir( dir.get() );
            }
            if ( removed > 0u )
            {
                const Status sync_st = fsync_dir( config_.nvme_sidecar_dir.c_str() );
                if ( !sync_st.ok() )
                {
                    return sync_st;
                }
            }
            out_removed = removed;
            return {};
        }

        void BionSidecarStore::begin_flush_cycle() noexcept
        {
            cycle_dirty_shards_ = 0u;
        }

        void BionSidecarStore::reset_daily_waf_budget() noexcept
        {
            cycle_dirty_shards_ = 0u;
            daily_dirty_shards_ = 0u;
            daily_logical_delta_bytes_ = 0uLL;
            daily_physical_waf_bytes_ = 0uLL;
        }

        void BionSidecarStore::set_cold_reinit_mode( const bool enabled ) noexcept
        {
            cold_reinit_mode_ = enabled;
        }

        Status BionSidecarStore::record_external_nvme_write( const uint64_t logical_bytes,
                                                             const uint64_t physical_bytes ) noexcept
        {
            if ( !initialized_ )
            {
                return make_status( Errc::Invalid, "bion_sidecar_store not initialized" );
            }
            if ( logical_bytes > config_.max_daily_logical_delta_bytes - daily_logical_delta_bytes_ )
            {
                return make_status( Errc::NoMemory,
                                    "bion_sidecar_store external write exceeds daily logical delta cap" );
            }
            if ( physical_bytes > config_.max_daily_physical_waf_bytes - daily_physical_waf_bytes_ )
            {
                return make_status( Errc::NoMemory,
                                    "bion_sidecar_store external write exceeds daily physical WAF cap" );
            }
            daily_logical_delta_bytes_ += logical_bytes;
            daily_physical_waf_bytes_ += physical_bytes;
            return {};
        }
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
