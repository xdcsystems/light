// SPDX-License-Identifier: MIT
// externals/biocore/src/retina_y8.cpp
// Stage 2 retina helpers (see biocore/retina_y8.hpp for the formula and the fd ownership contract).

#include <linux/dma-buf.h>
#include <linux/magic.h>
#include <linux/sync_file.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statfs.h>

#include <cerrno>
#include <ctime>

#include "biocore/basal_ganglia.hpp"
#include "biocore/retina_y8.hpp"

namespace
{
    int64_t monotonic_ns() noexcept
    {
        timespec ts{};
        ::clock_gettime( CLOCK_MONOTONIC, &ts );
        return ( static_cast<int64_t>( ts.tv_sec ) * 1000000000LL ) + static_cast<int64_t>( ts.tv_nsec );
    }

    // Milliseconds left until deadline_ns, rounded up so a sub-millisecond remainder still waits; 0 once expired.
    int remaining_ms( const int64_t deadline_ns ) noexcept
    {
        const int64_t left_ns = deadline_ns - monotonic_ns();
        if ( left_ns <= 0 )
        {
            return 0;
        }
        return static_cast<int>( ( left_ns + 999999LL ) / 1000000LL );
    }

    Status classify_fence_revents( const short revents ) noexcept
    {
        if ( ( revents & POLLNVAL ) != 0 )
        {
            return make_status( Errc::Invalid, "biocore retina fence: POLLNVAL (not an open fd)" );
        }
        if ( ( revents & POLLERR ) != 0 )
        {
            return make_status( Errc::Failed, "biocore retina fence: POLLERR" );
        }
        if ( ( revents & POLLIN ) != 0 )
        {
            return {};
        }
        return make_status( Errc::Failed, "biocore retina fence: hang-up without signal" );
    }

    // Linux sync_file_poll reports POLLIN even when a dma_fence signaled with an error (status < 0).
    // Query SYNC_IOC_FILE_INFO so faulted hardware fences fail closed; ENOTTY/EINVAL allows non-sync_file pollables
    // (such as eventfd in unit tests and benchmarks).
    Status check_sync_file_status( const int fence_fd ) noexcept
    {
        for ( uint32_t attempt = 0u; attempt < biocore::kMaxEintrRetries; ++attempt )
        {
            sync_file_info info{};
            const int rc = ::ioctl( fence_fd, SYNC_IOC_FILE_INFO, &info );
            const int err = errno;
            if ( rc == 0 )
            {
                if ( info.status < 0 )
                {
                    return make_status( Errc::Failed, "biocore retina fence: sync_file signaled with error" );
                }
                if ( info.status == 0 )
                {
                    return make_status( Errc::Failed, "biocore retina fence: sync_file still active after POLLIN" );
                }
                return {};
            }
            if ( err == ENOTTY || err == EINVAL )
            {
                return {};
            }
            if ( err != EINTR )
            {
                return errno_status( Errc::Failed, "biocore retina fence: SYNC_IOC_FILE_INFO failed", err );
            }
        }
        return make_status( Errc::Timeout, "biocore retina fence: SYNC_IOC_FILE_INFO EINTR retries exhausted" );
    }
}  // namespace

namespace biocore
{
    Status make_retina_geometry( const uint32_t width,
                                 const uint32_t height,
                                 const uint32_t stride_bytes,
                                 const uint32_t active_neurons,
                                 RetinaGeometry& out ) noexcept
    {
        if ( width == 0u && height == 0u && stride_bytes == 0u )
        {
            out = RetinaGeometry{};
            return {};
        }
        if ( active_neurons == 0u || width == 0u || height == 0u || stride_bytes < width )
        {
            return make_status( Errc::Invalid, "biocore retina: bad width/height/stride" );
        }
        const uint32_t grid_y = ( ( active_neurons - 1u ) / kRetinaGridX ) + 1u;
        const uint32_t cell_w = width / kRetinaGridX;
        const uint32_t cell_h = height / grid_y;
        if ( cell_w < kRetinaPatch || cell_h < kRetinaPatch )
        {
            return make_status( Errc::Invalid, "biocore retina: frame too small for one patch per neuron" );
        }
        RetinaGeometry geo{};
        geo.enabled = true;
        geo.width = width;
        geo.height = height;
        geo.stride_bytes = stride_bytes;
        geo.cell_w = cell_w;
        geo.cell_h = cell_h;
        geo.off_x = ( cell_w - kRetinaPatch ) / 2u;
        geo.off_y = ( cell_h - kRetinaPatch ) / 2u;
        geo.min_bytes = static_cast<size_t>( stride_bytes ) * static_cast<size_t>( height );
        out = geo;
        return {};
    }

    Status wait_sync_fence( const int fence_fd, const int timeout_ms ) noexcept
    {
        if ( fence_fd < 0 )
        {
            return {};
        }
        if ( timeout_ms < 0 )
        {
            return make_status( Errc::Invalid, "biocore retina fence: negative timeout" );
        }
        const int64_t deadline_ns = monotonic_ns() + ( static_cast<int64_t>( timeout_ms ) * 1000000LL );
        for ( uint32_t attempt = 0u; attempt < kMaxEintrRetries; ++attempt )
        {
            pollfd pfd{};
            pfd.fd = fence_fd;
            pfd.events = POLLIN;
            const int rc = ::poll( &pfd, 1u, remaining_ms( deadline_ns ) );
            const int err = errno;
            if ( rc > 0 )
            {
                const Status rev_st = classify_fence_revents( pfd.revents );
                if ( !rev_st.ok() )
                {
                    return rev_st;
                }
                return check_sync_file_status( fence_fd );
            }
            if ( rc == 0 )
            {
                return make_status( Errc::Timeout, "biocore retina fence: wait timed out" );
            }
            if ( err != EINTR )
            {
                return errno_status( Errc::Failed, "biocore retina fence: poll failed", err );
            }
        }
        return make_status( Errc::Timeout, "biocore retina fence: EINTR retries exhausted" );
    }

    Status stat_dma_buf( const int fd, DmaBufId& out ) noexcept
    {
        if ( fd < 0 )
        {
            return make_status( Errc::Invalid, "biocore retina: negative dma-buf fd" );
        }
        struct stat st{};
        const int rc = ::fstat( fd, &st );
        const int err = errno;
        if ( rc != 0 )
        {
            return errno_status( Errc::Invalid, "biocore retina: fstat on dma-buf fd failed", err );
        }
        if ( st.st_size <= 0 )
        {
            return make_status( Errc::Invalid, "biocore retina: dma-buf reports no size" );
        }
        out = DmaBufId{ static_cast<uint64_t>( st.st_dev ), static_cast<uint64_t>( st.st_ino ),
                        static_cast<uint64_t>( st.st_size ) };
        return {};
    }

    Status query_dma_buf( const int fd, DmaBufId& out ) noexcept
    {
        DmaBufId tmp{};
        const Status st = stat_dma_buf( fd, tmp );
        if ( !st.ok() )
        {
            return st;
        }
        struct statfs fs{};
        const int rc = ::fstatfs( fd, &fs );
        const int err = errno;
        if ( rc != 0 )
        {
            return errno_status( Errc::Invalid, "biocore retina: fstatfs on dma-buf fd failed", err );
        }
        if ( static_cast<uint64_t>( fs.f_type ) != static_cast<uint64_t>( DMA_BUF_MAGIC ) )
        {
            return make_status( Errc::Invalid, "biocore retina: fd is not a dma-buf" );
        }
        out = tmp;
        return {};
    }

    Status dma_buf_cpu_sync( const int fd, const uint64_t flags ) noexcept
    {
        dma_buf_sync sync{};
        sync.flags = flags;
        for ( uint32_t attempt = 0u; attempt < kMaxEintrRetries; ++attempt )
        {
            const int rc = ::ioctl( fd, DMA_BUF_IOCTL_SYNC, &sync );
            const int err = errno;
            if ( rc == 0 )
            {
                return {};
            }
            if ( err != EINTR && err != EAGAIN )
            {
                return errno_status( Errc::Failed, "biocore retina: DMA_BUF_IOCTL_SYNC failed", err );
            }
        }
        return make_status( Errc::Timeout, "biocore retina: DMA_BUF_IOCTL_SYNC retries exhausted" );
    }

    void compute_retina_currents( const uint8_t* const y8,
                                  const RetinaGeometry& geo,
                                  const uint32_t active_neurons,
                                  float* const out_na ) noexcept
    {
        for ( uint32_t n = 0u; n < active_neurons; ++n )
        {
            if ( n >= kBgMotorSliceBegin && n < kBgMotorSliceEnd )
            {
                out_na[n] = 0.0f;
                continue;
            }
            const uint32_t x0 = ( ( n % kRetinaGridX ) * geo.cell_w ) + geo.off_x;
            const uint32_t y0 = ( ( n / kRetinaGridX ) * geo.cell_h ) + geo.off_y;
            uint32_t sum = 0u;
            for ( uint32_t j = 0u; j < kRetinaPatch; ++j )
            {
                const size_t row = ( static_cast<size_t>( y0 + j ) * geo.stride_bytes ) + x0;
                for ( uint32_t i = 0u; i < kRetinaPatch; ++i )
                {
                    sum += static_cast<uint32_t>( y8[row + i] );
                }
            }
            out_na[n] = static_cast<float>( sum ) * kRetinaGainNa;
        }
    }

    Status read_retina_currents_mapped( const int dma_fd,
                                        const RetinaGeometry& geo,
                                        const uint32_t active_neurons,
                                        float* const out_na ) noexcept
    {
        DmaBufId id{};
        const Status q = query_dma_buf( dma_fd, id );
        if ( !q.ok() )
        {
            return q;
        }
        if ( id.size < static_cast<uint64_t>( geo.min_bytes ) )
        {
            return make_status( Errc::Invalid, "biocore retina: dma-buf smaller than stride * height" );
        }
        void* const map = ::mmap( nullptr, geo.min_bytes, PROT_READ, MAP_SHARED, dma_fd, 0 );
        const int err = errno;
        // MAP_FAILED is ((void *) -1); spelled out because the macro's C-style cast trips the cstyle-cast check.
        if ( map == reinterpret_cast<void*>( -1 ) )
        {
            return errno_status( Errc::NoMemory, "biocore retina: mmap of dma-buf failed", err );
        }
        Status st = dma_buf_cpu_sync( dma_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ );
        if ( st.ok() )
        {
            compute_retina_currents( static_cast<const uint8_t*>( map ), geo, active_neurons, out_na );
            st = dma_buf_cpu_sync( dma_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ );
        }
        ::munmap( map, geo.min_bytes );
        return st;
    }
}  // namespace biocore
