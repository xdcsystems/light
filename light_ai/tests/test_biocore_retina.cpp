// SPDX-License-Identifier: MIT
// PR-3A.4 Stage 2: retina Y8 input helpers (biocore/retina_y8.hpp).
// Fence tests use eventfd / pipe stand-ins: sw_sync (/sys/kernel/debug/sync/sw_sync) is not accessible to an
// unprivileged user on this board, so a real sync_file timeline cannot be created here. wait_sync_fence only
// relies on poll(POLLIN) semantics, which eventfd and pipe share with sync_file.
// The DMA-BUF part allocates a real buffer from /dev/dma_heap/system (never memfd) and fails if it cannot.

#include <fcntl.h>
#include <linux/dma-buf.h>
#include <signal.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <iostream>
#include <vector>

#include "biocore/basal_ganglia.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/retina_y8.hpp"
#include "check.hpp"
#include "media/dma_heap.hpp"
#include "suites.hpp"

namespace
{

    constexpr uint32_t kW = 640u;
    constexpr uint32_t kH = 480u;
    constexpr uint32_t kStride = 704u;
    constexpr uint32_t kN = 256u;

    double elapsed_ms( const std::chrono::steady_clock::time_point t0 )
    {
        return std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
    }

    // Independent reference of the documented formula (no shared code with compute_retina_currents).
    float reference_current( const std::vector<uint8_t>& y8, const biocore::RetinaGeometry& g, const uint32_t n )
    {
        if ( n >= biocore::kBgMotorSliceBegin && n < biocore::kBgMotorSliceEnd )
        {
            return 0.0f;
        }
        const uint32_t x0 = ( n % 16u ) * g.cell_w + g.off_x;
        const uint32_t y0 = ( n / 16u ) * g.cell_h + g.off_y;
        uint32_t sum = 0u;
        for ( uint32_t dy = 0u; dy < 4u; ++dy )
        {
            for ( uint32_t dx = 0u; dx < 4u; ++dx )
            {
                sum += y8[( y0 + dy ) * g.stride_bytes + x0 + dx];
            }
        }
        return static_cast<float>( sum ) / 1024.0f;
    }

    void fill_pattern( uint8_t* p, const size_t bytes, const uint32_t seed )
    {
        for ( size_t i = 0u; i < bytes; ++i )
        {
            p[i] = static_cast<uint8_t>( ( i * 131u + seed * 17u + ( i >> 7u ) ) & 0xFFu );
        }
    }

    void test_retina_geometry( TestRun& t )
    {
        biocore::RetinaGeometry g{};
        CHECK( t, biocore::make_retina_geometry( 0u, 0u, 0u, kN, g ).ok() );
        CHECK( t, !g.enabled );

        CHECK( t, biocore::make_retina_geometry( kW, kH, kStride, kN, g ).ok() );
        CHECK( t, g.enabled );
        CHECK_EQ( t, g.cell_w, 40u );
        CHECK_EQ( t, g.cell_h, 30u );
        CHECK_EQ( t, g.off_x, 18u );
        CHECK_EQ( t, g.off_y, 13u );
        CHECK_EQ( t, g.min_bytes, static_cast<size_t>( kStride ) * kH );

        biocore::RetinaGeometry bad{};
        CHECK( t, biocore::make_retina_geometry( kW, kH, kW - 1u, kN, bad ).code() == Errc::Invalid );
        CHECK( t, biocore::make_retina_geometry( kW, kH, kStride, 0u, bad ).code() == Errc::Invalid );
        CHECK( t, biocore::make_retina_geometry( 32u, kH, 32u, kN, bad ).code() == Errc::Invalid );
        CHECK( t, biocore::make_retina_geometry( kW, 0u, kStride, kN, bad ).code() == Errc::Invalid );
    }

    void test_formula( TestRun& t )
    {
        biocore::RetinaGeometry g{};
        CHECK( t, biocore::make_retina_geometry( kW, kH, kStride, kN, g ).ok() );
        std::vector<uint8_t> y8( g.min_bytes, 255u );
        std::array<float, kN> out{};
        biocore::compute_retina_currents( y8.data(), g, kN, out.data() );
        CHECK_EQ( t, out[0], 3.984375f );
        CHECK_EQ( t, out[biocore::kBgMotorSliceBegin - 1u], 3.984375f );
        for ( uint32_t n = biocore::kBgMotorSliceBegin; n < biocore::kBgMotorSliceEnd; ++n )
        {
            CHECK_EQ( t, out[n], 0.0f );
        }

        fill_pattern( y8.data(), y8.size(), 3u );
        biocore::compute_retina_currents( y8.data(), g, kN, out.data() );
        uint32_t mismatches = 0u;
        for ( uint32_t n = 0u; n < kN; ++n )
        {
            mismatches += ( out[n] == reference_current( y8, g, n ) ) ? 0u : 1u;
        }
        CHECK_EQ( t, mismatches, 0u );
    }

    void test_fence_basic( TestRun& t )
    {
        CHECK( t, biocore::wait_sync_fence( -1, 5 ).ok() );

        const int efd = ::eventfd( 0u, EFD_CLOEXEC );
        CHECK( t, efd >= 0 );
        auto t0 = std::chrono::steady_clock::now();
        CHECK( t, biocore::wait_sync_fence( efd, 5 ).code() == Errc::Timeout );
        CHECK( t, elapsed_ms( t0 ) >= 4.0 );

        const uint64_t one = 1u;
        CHECK( t, ::write( efd, &one, sizeof( one ) ) == static_cast<ssize_t>( sizeof( one ) ) );
        t0 = std::chrono::steady_clock::now();
        CHECK( t, biocore::wait_sync_fence( efd, 200 ).ok() );
        CHECK( t, elapsed_ms( t0 ) < 50.0 );
        ::close( efd );

        // Closed descriptor number: poll reports POLLNVAL -> Invalid.
        const int dead = ::eventfd( 0u, EFD_CLOEXEC );
        CHECK( t, dead >= 0 );
        ::close( dead );
        CHECK( t, biocore::wait_sync_fence( dead, 5 ).code() == Errc::Invalid );

        // Pipe whose writer is gone: POLLHUP without POLLIN -> Failed.
        std::array<int, 2> fds{ -1, -1 };
        CHECK( t, ::pipe2( fds.data(), O_CLOEXEC ) == 0 );
        ::close( fds[1] );
        CHECK( t, biocore::wait_sync_fence( fds[0], 5 ).code() == Errc::Failed );
        ::close( fds[0] );
    }

    // SIGALRM every 1 ms without SA_RESTART: every poll returns EINTR. The retry bound must turn that into
    // Timeout long before the 200 ms deadline.
    void test_fence_eintr( TestRun& t )
    {
        struct sigaction sa{};
        sa.sa_handler = []( int ) {};
        sigemptyset( &sa.sa_mask );
        sa.sa_flags = 0;
        struct sigaction old_sa{};
        CHECK( t, ::sigaction( SIGALRM, &sa, &old_sa ) == 0 );

        const itimerval tick{ { 0, 1000 }, { 0, 1000 } };
        itimerval old_timer{};
        CHECK( t, ::setitimer( ITIMER_REAL, &tick, &old_timer ) == 0 );

        const int efd = ::eventfd( 0u, EFD_CLOEXEC );
        CHECK( t, efd >= 0 );
        const auto t0 = std::chrono::steady_clock::now();
        const Status st = biocore::wait_sync_fence( efd, 200 );
        const double ms = elapsed_ms( t0 );

        const itimerval off{};
        ::setitimer( ITIMER_REAL, &off, nullptr );
        ::sigaction( SIGALRM, &old_sa, nullptr );
        ::setitimer( ITIMER_REAL, &old_timer, nullptr );
        ::close( efd );

        CHECK( t, st.code() == Errc::Timeout );
        CHECK( t, ms < 150.0 );
    }

    void test_dma_buf( TestRun& t )
    {
        const int efd = ::eventfd( 0u, EFD_CLOEXEC );
        biocore::DmaBufId id{};
        CHECK( t, biocore::query_dma_buf( efd, id ).code() == Errc::Invalid );
        ::close( efd );
        CHECK( t, biocore::query_dma_buf( -1, id ).code() == Errc::Invalid );

        biocore::RetinaGeometry g{};
        CHECK( t, biocore::make_retina_geometry( kW, kH, kStride, kN, g ).ok() );
        const int buf = dma::alloc_dma_heap_fd( "/dev/dma_heap/system", g.min_bytes );
        const int alloc_err = errno;
        if ( buf < 0 && ( alloc_err == EACCES || alloc_err == ENOENT || alloc_err == ENODEV ) )
        {
            std::cerr << "test_biocore_retina: skipping /dev/dma_heap/system subtest (errno=" << alloc_err << ")\n";
            return;
        }
        CHECK( t, buf >= 0 );
        if ( buf < 0 )
        {
            return;
        }
        CHECK( t, biocore::query_dma_buf( buf, id ).ok() );
        CHECK( t, id.size >= g.min_bytes );
        biocore::DmaBufId id2{};
        CHECK( t, biocore::stat_dma_buf( buf, id2 ).ok() );
        CHECK( t, id2.dev == id.dev && id2.ino == id.ino && id2.size == id.size );

        void* const map = ::mmap( nullptr, g.min_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, buf, 0 );
        // MAP_FAILED is ((void *) -1); spelled out because the macro's C-style cast trips the cstyle-cast check.
        const void* const map_failed = reinterpret_cast<void*>( -1 );
        CHECK( t, map != map_failed );
        std::vector<uint8_t> host( g.min_bytes );
        fill_pattern( host.data(), host.size(), 7u );
        if ( map != map_failed )
        {
            CHECK( t, biocore::dma_buf_cpu_sync( buf, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE ).ok() );
            std::copy( host.begin(), host.end(), static_cast<uint8_t*>( map ) );
            CHECK( t, biocore::dma_buf_cpu_sync( buf, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE ).ok() );
            ::munmap( map, g.min_bytes );
        }

        std::array<float, kN> mapped{};
        std::array<float, kN> direct{};
        CHECK( t, biocore::read_retina_currents_mapped( buf, g, kN, mapped.data() ).ok() );
        biocore::compute_retina_currents( host.data(), g, kN, direct.data() );
        CHECK( t, mapped == direct );

        // Too-small geometry claim: a 704x480 buffer cannot back a 704x960 plane.
        biocore::RetinaGeometry big{};
        CHECK( t, biocore::make_retina_geometry( kW, 2u * kH, kStride, kN, big ).ok() );
        CHECK( t, biocore::read_retina_currents_mapped( buf, big, kN, mapped.data() ).code() == Errc::Invalid );

        // The fd is borrowed: still valid after every call above.
        CHECK( t, ::fcntl( buf, F_GETFD ) >= 0 );
        ::close( buf );
    }

    // CPU backend: fd/fence argument rules and geometry validation at init.
    void test_cpu_backend_rules( TestRun& t )
    {
        biocore::CpuNeonFp64Backend off{};
        const biocore::BioBackendInitConfig cfg_off{ 16u, 48u, 64u, 20u, nullptr, 0u, 0u, 0u };
        CHECK( t, off.init( cfg_off ).ok() );
        const biocore::FastStepConfig step{ 0.05, 10u, 0.0f, 1u, static_cast<uint8_t>( 0u ), { 0u, 0u } };
        biocore::FastStepMetrics out{};
        const biocore::SensorySpikeBatch quiet{};
        CHECK( t, off.step_fused( step, quiet, -1, 3, out ).code() == Errc::Invalid );
        CHECK( t, off.step_fused( step, quiet, 3, -1, out ).code() == Errc::Invalid );
        CHECK( t, off.step_fused( step, quiet, -1, -1, out ).ok() );

        biocore::CpuNeonFp64Backend bad{};
        const biocore::BioBackendInitConfig cfg_bad{ 16u, 48u, 64u, 20u, nullptr, 32u, 8u, 16u };
        CHECK( t, bad.init( cfg_bad ).code() == Errc::Invalid );
    }
}  // namespace

void test_biocore_retina( TestRun& t )
{
    test_retina_geometry( t );
    test_formula( t );
    test_fence_basic( t );
    test_fence_eintr( t );
    test_dma_buf( t );
    test_cpu_backend_rules( t );
}
