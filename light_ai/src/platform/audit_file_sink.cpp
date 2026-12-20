// SPDX-License-Identifier: MIT
#include <array>
#include <cerrno>
#include <climits>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

#include "platform/audit_file_sink.hpp"

namespace light_ai::platform
{
    namespace
    {
        constexpr int kMaxEintrRetries = 16;

        Status write_all_fd( const int fd, const uint8_t* const data, const std::size_t len,
                             std::size_t& out_written ) noexcept
        {
            out_written = 0u;
            std::size_t done = 0u;
            int eintr_count = 0;
            while ( done < len )
            {
                const ssize_t n = ::write( fd, data + done, len - done );
                if ( n > 0 )
                {
                    done += static_cast<std::size_t>( n );
                    out_written = done;
                    eintr_count = 0;
                    continue;
                }
                if ( ( n < 0 ) && ( errno == EINTR ) && ( eintr_count < kMaxEintrRetries ) )
                {
                    ++eintr_count;
                    continue;
                }
                const int err = ( n < 0 ) ? errno : EIO;
                return errno_status( Errc::Failed, "AuditFileSink: write failed", err );
            }
            return {};
        }

        Status fdatasync_fd( const int fd ) noexcept
        {
            for ( int i = 0; i < kMaxEintrRetries; ++i )
            {
                if ( ::fdatasync( fd ) == 0 )
                {
                    return {};
                }
                if ( errno != EINTR )
                {
                    return errno_status( Errc::Failed, "AuditFileSink: fdatasync failed", errno );
                }
            }
            return errno_status( Errc::Failed, "AuditFileSink: fdatasync interrupted", EINTR );
        }

        Status ftruncate_fd( const int fd, const off_t length ) noexcept
        {
            for ( int i = 0; i < kMaxEintrRetries; ++i )
            {
                if ( ::ftruncate( fd, length ) == 0 )
                {
                    return {};
                }
                if ( errno != EINTR )
                {
                    return errno_status( Errc::Failed, "AuditFileSink: ftruncate failed", errno );
                }
            }
            return errno_status( Errc::Failed, "AuditFileSink: ftruncate interrupted", EINTR );
        }

        Status fsync_parent_dir( const std::string_view file_path ) noexcept
        {
            const std::size_t slash = file_path.rfind( '/' );
            std::string_view dir_view = ".";
            if ( slash == 0u )
            {
                dir_view = "/";
            }
            if ( ( slash != std::string_view::npos ) && ( slash > 0u ) )
            {
                dir_view = file_path.substr( 0u, slash );
            }
            std::array<char, PATH_MAX> dir_buf {};
            if ( dir_view.size() >= dir_buf.size() )
            {
                return make_status( Errc::Invalid, "AuditFileSink: parent dir path too long" );
            }
            std::memcpy( dir_buf.data(), dir_view.data(), dir_view.size() );
            dir_buf[dir_view.size()] = '\0';
            const UniqueFd dfd( ::open( dir_buf.data(), O_RDONLY | O_DIRECTORY | O_CLOEXEC ) );
            if ( !dfd )
            {
                return errno_status( Errc::Failed, "AuditFileSink: open parent dir failed", errno );
            }
            for ( int i = 0; i < kMaxEintrRetries; ++i )
            {
                if ( ::fsync( dfd.get() ) == 0 )
                {
                    return {};
                }
                if ( errno != EINTR )
                {
                    return errno_status( Errc::Failed, "AuditFileSink: fsync parent dir failed", errno );
                }
            }
            return errno_status( Errc::Failed, "AuditFileSink: fsync parent dir interrupted", EINTR );
        }

        Status read_exact_at( const int fd, uint8_t* const out, const std::size_t len, const off_t offset ) noexcept
        {
            std::size_t done = 0u;
            int eintr_count = 0;
            while ( done < len )
            {
                const ssize_t n = ::pread( fd, out + done, len - done, offset + static_cast<off_t>( done ) );
                if ( n > 0 )
                {
                    done += static_cast<std::size_t>( n );
                    eintr_count = 0;
                    continue;
                }
                if ( ( n < 0 ) && ( errno == EINTR ) && ( eintr_count < kMaxEintrRetries ) )
                {
                    ++eintr_count;
                    continue;
                }
                const int err = ( n < 0 ) ? errno : EIO;
                return errno_status( Errc::Failed, "AuditFileSink: pread trailing record failed", err );
            }
            return {};
        }

        Status inspect_existing_tail( const int fd, const uint64_t file_size, uint64_t& out_seq,
                                      uint32_t& out_crc ) noexcept
        {
            if ( file_size == 0uLL )
            {
                out_seq = 0uLL;
                out_crc = 0u;
                return {};
            }
            if ( ( file_size % sizeof( core::AuditRecord ) ) != 0uLL )
            {
                return make_status( Errc::Invalid, "AuditFileSink: existing file size is not 64-byte aligned" );
            }
            uint8_t raw[sizeof( core::AuditRecord )] {};
            const off_t tail_off = static_cast<off_t>( file_size - sizeof( core::AuditRecord ) );
            const Status rd_st = read_exact_at( fd, raw, sizeof( raw ), tail_off );
            if ( !rd_st.ok() )
            {
                return rd_st;
            }
            core::AuditRecord tail {};
            std::memcpy( &tail, raw, sizeof( tail ) );
            if ( !core::verify_audit_record( tail ) )
            {
                return make_status( Errc::Invalid, "AuditFileSink: trailing audit record failed CRC32C verification" );
            }
            out_seq = tail.seq;
            out_crc = tail.crc32c;
            return {};
        }

        Status open_regular_append_fd( const std::string& path_str, UniqueFd& out_fd, bool& out_created,
                                       struct stat& out_st ) noexcept
        {
            out_created = false;
            constexpr int base_flags = O_RDWR | O_APPEND | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK;
            UniqueFd fd( ::open( path_str.c_str(), base_flags | O_CREAT | O_EXCL, 0600 ) );
            if ( fd )
            {
                out_created = true;
            }
            else
            {
                if ( errno != EEXIST )
                {
                    return errno_status( Errc::Failed, "AuditFileSink::open: open failed", errno );
                }
                fd.reset( ::open( path_str.c_str(), base_flags ) );
                if ( !fd )
                {
                    return errno_status( Errc::Failed, "AuditFileSink::open: open existing failed", errno );
                }
            }
            if ( ::fstat( fd.get(), &out_st ) != 0 )
            {
                const int err = errno;
                fd.reset();
                if ( out_created )
                {
                    (void)::unlink( path_str.c_str() );
                }
                return errno_status( Errc::Failed, "AuditFileSink::open: fstat failed", err );
            }
            if ( !S_ISREG( out_st.st_mode ) || ( out_st.st_size < 0 ) )
            {
                fd.reset();
                if ( out_created )
                {
                    (void)::unlink( path_str.c_str() );
                }
                return make_status( Errc::Invalid, "AuditFileSink::open: target is not a regular file" );
            }
            const int fl = ::fcntl( fd.get(), F_GETFL, 0 );
            if ( ( fl < 0 ) || ( ::fcntl( fd.get(), F_SETFL, fl & ~O_NONBLOCK ) != 0 ) )
            {
                const int err = errno;
                fd.reset();
                if ( out_created )
                {
                    (void)::unlink( path_str.c_str() );
                }
                return errno_status( Errc::Failed, "AuditFileSink::open: clear O_NONBLOCK failed", err );
            }
            out_fd = std::move( fd );
            return {};
        }

        Status sink_write_cb( void* const ctx, const core::AuditRecord& rec ) noexcept
        {
            auto* const sink = static_cast<AuditFileSink*>( ctx );
            if ( sink == nullptr )
            {
                return make_status( Errc::Invalid, "AuditFileSink: null callback context" );
            }
            return sink->write_record( rec );
        }
    }  // namespace

    Status AuditFileSink::open( const std::string_view path, uint64_t& out_last_seq,
                                uint32_t& out_last_crc32c ) noexcept
    {
        if ( fd_ )
        {
            return make_status( Errc::Busy, "AuditFileSink::open: sink already open" );
        }
        if ( path.empty() || ( path.find( '\0' ) != std::string_view::npos ) || ( path.back() == '/' ) )
        {
            return make_status( Errc::Invalid, "AuditFileSink::open: invalid file path" );
        }
        const std::string path_str( path );
        UniqueFd new_fd {};
        bool created = false;
        struct stat st_buf {};
        const Status open_st = open_regular_append_fd( path_str, new_fd, created, st_buf );
        if ( !open_st.ok() )
        {
            degraded_ = true;
            ++io_errors_;
            return open_st;
        }
        uint64_t seq = 0uLL;
        uint32_t crc = 0u;
        const Status tail_st = inspect_existing_tail( new_fd.get(), static_cast<uint64_t>( st_buf.st_size ), seq, crc );
        if ( !tail_st.ok() )
        {
            new_fd.reset();
            if ( created )
            {
                (void)::unlink( path_str.c_str() );
            }
            degraded_ = true;
            ++io_errors_;
            return tail_st;
        }
        if ( created )
        {
            const Status dir_st = fsync_parent_dir( path );
            if ( !dir_st.ok() )
            {
                new_fd.reset();
                (void)::unlink( path_str.c_str() );
                degraded_ = true;
                ++io_errors_;
                return dir_st;
            }
        }
        fd_ = std::move( new_fd );
        committed_size_ = static_cast<uint64_t>( st_buf.st_size );
        degraded_ = false;
        poisoned_ = false;
        out_last_seq = seq;
        out_last_crc32c = crc;
        return {};
    }

    Status AuditFileSink::write_record( const core::AuditRecord& rec ) noexcept
    {
        if ( !fd_ )
        {
            ++io_errors_;
            return make_status( Errc::Failed, "AuditFileSink::write_record: sink not open" );
        }
        if ( poisoned_ )
        {
            ++io_errors_;
            return make_status( Errc::Failed, "AuditFileSink::write_record: sink poisoned after rollback failure" );
        }
        uint8_t raw[sizeof( core::AuditRecord )] {};
        std::memcpy( raw, &rec, sizeof( raw ) );
        std::size_t written = 0u;
        const Status st = write_all_fd( fd_.get(), raw, sizeof( raw ), written );
        if ( !st.ok() )
        {
            degraded_ = true;
            ++io_errors_;
            if ( written > 0u )
            {
                if ( committed_size_ > static_cast<uint64_t>( std::numeric_limits<off_t>::max() ) )
                {
                    poisoned_ = true;
                    return make_status( Errc::Failed, "AuditFileSink::write_record: committed_size overflow" );
                }
                const Status tr_st = ftruncate_fd( fd_.get(), static_cast<off_t>( committed_size_ ) );
                if ( !tr_st.ok() )
                {
                    poisoned_ = true;
                    return tr_st;
                }
            }
            return st;
        }
        bytes_written_ += sizeof( raw );
        committed_size_ += sizeof( raw );
        return {};
    }

    Status AuditFileSink::flush_ring( core::AuditLog& log, const uint32_t max_records ) noexcept
    {
        if ( !fd_ )
        {
            ++io_errors_;
            return make_status( Errc::Failed, "AuditFileSink::flush_ring: sink not open" );
        }
        if ( poisoned_ )
        {
            ++io_errors_;
            return make_status( Errc::Failed, "AuditFileSink::flush_ring: sink poisoned after rollback failure" );
        }
        const uint64_t before = log.stats().flushed;
        const Status fl_st = log.flush( &sink_write_cb, this, max_records );
        if ( !fl_st.ok() )
        {
            if ( log.stats().flushed > before )
            {
                (void)sync();
            }
            degraded_ = true;
            return fl_st;
        }
        if ( log.stats().flushed > before )
        {
            return sync();
        }
        return {};
    }

    Status AuditFileSink::sync() noexcept
    {
        if ( !fd_ )
        {
            ++io_errors_;
            return make_status( Errc::Failed, "AuditFileSink::sync: sink not open" );
        }
        const Status st = fdatasync_fd( fd_.get() );
        if ( !st.ok() )
        {
            degraded_ = true;
            ++io_errors_;
            return st;
        }
        return {};
    }

    Status AuditFileSink::close() noexcept
    {
        if ( !fd_ )
        {
            return {};
        }
        const Status sync_st = sync();
        const int rc = fd_.close_checked();
        const int close_err = ( rc != 0 ) ? errno : 0;
        committed_size_ = 0uLL;
        poisoned_ = false;
        if ( !sync_st.ok() )
        {
            return sync_st;
        }
        if ( rc != 0 )
        {
            degraded_ = true;
            ++io_errors_;
            return errno_status( Errc::Failed, "AuditFileSink::close: close failed", close_err );
        }
        return {};
    }
}  // namespace light_ai::platform
