// SPDX-License-Identifier: MIT
// modules/telemetry/shm_reader.cpp

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "shm_reader.hpp"

namespace telemetry
{
    namespace
    {
        constexpr uint32_t kInitialBackoffMs = 200u;
        constexpr uint32_t kMaxBackoffMs = 2000u;
        constexpr uint32_t kSeqlockMaxRetries = 5u;
        constexpr uint64_t kInodeRecheckIntervalNs = 1000000000ULL;
        constexpr uint64_t kNsPerMs = 1000000ULL;

        int open_shm_ro( const std::string& name ) noexcept
        {
            const int fd = ::shm_open( name.c_str(), O_RDONLY | O_CLOEXEC, 0 );
            if ( fd >= 0 )
            {
                const int flags = ::fcntl( fd, F_GETFD );
                if ( flags >= 0 && ( flags & FD_CLOEXEC ) == 0 )
                {
                    ::fcntl( fd, F_SETFD, flags | FD_CLOEXEC );
                }
            }
            return fd;
        }
    }  // namespace

    TelemetryShmReader::TelemetryShmReader( std::string shm_name ) noexcept : shm_name_( std::move( shm_name ) ) {}

    TelemetryShmReader::~TelemetryShmReader() { detach(); }

    bool TelemetryShmReader::is_attached() const noexcept { return map_ptr_ != nullptr; }

    void TelemetryShmReader::detach() noexcept
    {
        if ( map_ptr_ != nullptr )
        {
            ::munmap( map_ptr_, sizeof( ipc::SeqlockBox<ipc::TelemetrySnapshotShm> ) );
            map_ptr_ = nullptr;
            attached_dev_ = 0;
            attached_ino_ = 0;
        }
    }

    bool TelemetryShmReader::try_attach( const uint64_t now_mono_ns ) noexcept
    {
        const int fd = open_shm_ro( shm_name_ );
        if ( fd < 0 )
        {
            next_retry_mono_ns_ = now_mono_ns + ( static_cast<uint64_t>( backoff_ms_ ) * kNsPerMs );
            backoff_ms_ = std::min( backoff_ms_ * 2u, kMaxBackoffMs );
            return false;
        }

        struct stat st
        {};
        constexpr size_t min_bytes = sizeof( ipc::SeqlockBox<ipc::TelemetrySnapshotShm> );
        if ( ::fstat( fd, &st ) != 0 || !S_ISREG( st.st_mode ) || st.st_size < 0 || static_cast<size_t>( st.st_size ) != min_bytes )
        {
            ::close( fd );
            next_retry_mono_ns_ = now_mono_ns + ( static_cast<uint64_t>( backoff_ms_ ) * kNsPerMs );
            backoff_ms_ = std::min( backoff_ms_ * 2u, kMaxBackoffMs );
            return false;
        }

        void* const ptr = ::mmap( nullptr, min_bytes, PROT_READ, MAP_SHARED, fd, 0 );
        ::close( fd );
        if ( ptr == reinterpret_cast<void*>( -1 ) )  // MAP_FAILED: ((void *) -1) is a C-style cast
        {
            next_retry_mono_ns_ = now_mono_ns + ( static_cast<uint64_t>( backoff_ms_ ) * kNsPerMs );
            backoff_ms_ = std::min( backoff_ms_ * 2u, kMaxBackoffMs );
            return false;
        }

        detach();
        map_ptr_ = ptr;
        attached_dev_ = st.st_dev;
        attached_ino_ = st.st_ino;
        backoff_ms_ = kInitialBackoffMs;
        next_retry_mono_ns_ = now_mono_ns;
        last_inode_check_ns_ = now_mono_ns;
        return true;
    }

    void TelemetryShmReader::check_recreate( const uint64_t now_mono_ns ) noexcept
    {
        if ( map_ptr_ == nullptr || now_mono_ns < last_inode_check_ns_ || ( now_mono_ns - last_inode_check_ns_ ) < kInodeRecheckIntervalNs )
        {
            return;
        }
        last_inode_check_ns_ = now_mono_ns;
        const int fd = open_shm_ro( shm_name_ );
        if ( fd < 0 )
        {
            if ( errno == ENOENT )
            {
                detach();
            }
            return;
        }
        struct stat st
        {};
        const bool ok_stat = ( ::fstat( fd, &st ) == 0 );
        ::close( fd );
        if ( ok_stat && ( st.st_dev != attached_dev_ || st.st_ino != attached_ino_ ) )
        {
            if ( !try_attach( now_mono_ns ) )
            {
                detach();
            }
        }
    }

    Status TelemetryShmReader::read_snapshot( const uint64_t now_mono_ns, ipc::TelemetrySnapshotShm& out, bool& out_attached ) noexcept
    {
        if ( map_ptr_ == nullptr )
        {
            if ( now_mono_ns >= next_retry_mono_ns_ )
            {
                (void)try_attach( now_mono_ns );
            }
        }
        else
        {
            check_recreate( now_mono_ns );
        }

        out_attached = ( map_ptr_ != nullptr );
        if ( !out_attached )
        {
            return Status( Errc::Absent, "telemetry shm segment unavailable" );
        }

        ipc::TelemetrySnapshotShm tmp {};
        const auto* const box = static_cast<const ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( map_ptr_ );
        if ( !ipc::seqlock_read( *box, tmp, kSeqlockMaxRetries ) )
        {
            return Status( Errc::Busy, "telemetry seqlock busy after 5 retries" );
        }
        if ( tmp.abi_magic != ipc::kTelemetryMagic || tmp.abi_version != ipc::kTelemetryAbiVersion )
        {
            return Status( Errc::Invalid, "telemetry shm abi magic/version mismatch" );
        }
        out = tmp;
        return Status();
    }
}  // namespace telemetry
