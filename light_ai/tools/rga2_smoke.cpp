// SPDX-License-Identifier: MIT
// tools/rga2_smoke.cpp -- verify RGA2 DMA32 (< 4 GB), Y8 wstride=128, and Face-ID crop paths.

#include <cstddef>  // NULL: im2d headers use it without including

#include <im2d.h>
#include <rga.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string_view>
#include <system_error>
#include <vector>

#include "core/rga_limits.hpp"
#include "media/dma_heap.hpp"

namespace
{
    constexpr int kExitOk = 0;
    constexpr int kExitError = 1;
    constexpr int kExitBadCli = 2;
    constexpr int kStressIterations = 250;
    constexpr size_t kStressPressureCount = 16U;
    constexpr size_t kStressPressureBytes = 4ULL * 1024ULL * 1024ULL;
    constexpr int kY8TargetDim = 80;
    constexpr int kY8RequiredStride = 128;
    static_assert( rga_limits::align_y8_stride( kY8TargetDim ) == kY8RequiredStride );
    constexpr int kFaceCropDim = 112;
    constexpr int kRga2MaxScaleRatio = 8;

    void print_usage()
    {
        std::cerr << "Usage: rga2_smoke --src-size WxH --dst-y8 WxH --crop XxY:WxH [--stress-dma32]\n";
    }

    int align_up( const int value, const int alignment )
    {
        return ( ( value + alignment - 1 ) / alignment ) * alignment;
    }

    bool parse_nonneg_int( const std::string_view text, int& out_value ) noexcept
    {
        if ( text.empty() )
        {
            return false;
        }
        const char* const first = text.data();
        const char* const last = first + text.size();
        int parsed = 0;
        const std::from_chars_result res = std::from_chars( first, last, parsed, 10 );
        if ( res.ec != std::errc {} || res.ptr != last || parsed < 0 || parsed > 65536 )
        {
            return false;
        }
        out_value = parsed;
        return true;
    }

    bool parse_pair( const std::string_view text, int& out_a, int& out_b ) noexcept
    {
        const size_t x_pos = text.find( 'x' );
        if ( x_pos == std::string_view::npos || x_pos == 0U || x_pos + 1U >= text.size() )
        {
            return false;
        }
        return parse_nonneg_int( text.substr( 0U, x_pos ), out_a ) && parse_nonneg_int( text.substr( x_pos + 1U ), out_b );
    }

    bool parse_crop( const std::string_view text, int& out_x, int& out_y, int& out_w, int& out_h ) noexcept
    {
        const size_t colon_pos = text.find( ':' );
        if ( colon_pos == std::string_view::npos || colon_pos == 0U || colon_pos + 1U >= text.size() )
        {
            return false;
        }
        return parse_pair( text.substr( 0U, colon_pos ), out_x, out_y ) &&
               parse_pair( text.substr( colon_pos + 1U ), out_w, out_h );
    }

    bool parse_args( const std::vector<std::string_view>& args,
                     int& out_src_w,
                     int& out_src_h,
                     int& out_dst_w,
                     int& out_dst_h,
                     int& out_crop_x,
                     int& out_crop_y,
                     int& out_crop_w,
                     int& out_crop_h,
                     bool& out_stress )
    {
        bool has_src = false;
        bool has_dst = false;
        bool has_crop = false;
        out_stress = false;

        for ( size_t i = 1U; i < args.size(); ++i )
        {
            const std::string_view arg = args[i];
            if ( arg == "--stress-dma32" )
            {
                out_stress = true;
                continue;
            }
            if ( arg == "--src-size" && i + 1U < args.size() )
            {
                ++i;
                has_src = parse_pair( args[i], out_src_w, out_src_h );
                continue;
            }
            if ( arg == "--dst-y8" && i + 1U < args.size() )
            {
                ++i;
                has_dst = parse_pair( args[i], out_dst_w, out_dst_h );
                continue;
            }
            if ( arg == "--crop" && i + 1U < args.size() )
            {
                ++i;
                has_crop = parse_crop( args[i], out_crop_x, out_crop_y, out_crop_w, out_crop_h );
                continue;
            }
            return false;
        }
        const bool dims_ok = ( out_src_w > 0 && out_src_h > 0 && out_dst_w > 0 && out_dst_h > 0 );
        const bool crop_ok = ( out_crop_w > 0 && out_crop_h > 0 && out_crop_x + out_crop_w <= out_src_w &&
                               out_crop_y + out_crop_h <= out_src_h );
        return has_src && has_dst && has_crop && dims_ok && crop_ok;
    }

    int alloc_with_fallback( const char* const p0,
                             const char* const p1,
                             const char* const p2,
                             const size_t bytes,
                             const char* const label )
    {
        const std::array<const char*, 3> paths = { p0, p1, p2 };
        for ( const char* const path : paths )
        {
            if ( path == nullptr )
            {
                continue;
            }
            const int fd = dma::alloc_dma_heap_fd( path, bytes );
            if ( fd >= 0 )
            {
                return fd;
            }
        }
        std::cerr << "Error: DMA32 heap alloc failed for " << label << " (" << bytes
                  << " bytes): " << std::strerror( errno ) << "\n";
        return -1;
    }

    bool allocate_pressure_buffers( std::vector<int>& pressure_fds )
    {
        pressure_fds.reserve( kStressPressureCount );
        for ( size_t i = 0U; i < kStressPressureCount; ++i )
        {
            const int pfd = alloc_with_fallback( "/dev/dma_heap/system-uncached-dma32",
                                                 "/dev/dma_heap/system-dma32",
                                                 "/dev/dma_heap/cma-uncached",
                                                 kStressPressureBytes,
                                                 "stress-pressure" );
            if ( pfd < 0 )
            {
                return false;
            }
            pressure_fds.push_back( pfd );
        }
        return true;
    }

    rga_buffer_handle_t import_rga_fd( const int fd, const int wstride, const int hstride, const int format )
    {
        im_handle_param_t param{};
        param.width = static_cast<uint32_t>( wstride );
        param.height = static_cast<uint32_t>( hstride );
        param.format = static_cast<uint32_t>( format );
        return importbuffer_fd( fd, &param );
    }

    void close_fds_and_handles( const rga_buffer_handle_t h0,
                                const rga_buffer_handle_t h1,
                                const rga_buffer_handle_t h2,
                                const int fd0,
                                const int fd1,
                                const int fd2,
                                std::vector<int>& pressure_fds )
    {
        const std::array<rga_buffer_handle_t, 3> handles = { h2, h1, h0 };
        for ( const rga_buffer_handle_t h : handles )
        {
            if ( h != 0U )
            {
                releasebuffer_handle( h );
            }
        }
        const std::array<int, 3> fds = { fd2, fd1, fd0 };
        for ( const int fd : fds )
        {
            if ( fd >= 0 )
            {
                ::close( fd );
            }
        }
        for ( const int pfd : pressure_fds )
        {
            if ( pfd >= 0 )
            {
                ::close( pfd );
            }
        }
        pressure_fds.clear();
    }

    bool handle_rga_status( const IM_STATUS st,
                            const IM_STATUS ok_val,
                            const char* const stage,
                            const char* const label,
                            const bool allow_scale_limit )
    {
        if ( st == ok_val )
        {
            return true;
        }
        const bool is_scale_limit_err =
            ( st == IM_STATUS_NOT_SUPPORTED || st == IM_STATUS_INVALID_PARAM || st == IM_STATUS_ILLEGAL_PARAM );
        if ( allow_scale_limit && is_scale_limit_err )
        {
            std::cout << "RGA2 scale note (" << label << "): " << stage << " status=" << st << " ("
                      << imStrError_t( st ) << ")\n";
            return true;
        }
        std::cerr << "Error: " << stage << " failed (" << label << ") status=" << st << " (" << imStrError_t( st )
                  << ")\n";
        return false;
    }

    bool run_rga2_checked( const rga_buffer_t& src,
                           const rga_buffer_t& dst,
                           const im_rect& srect,
                           const im_rect& drect,
                           const int iterations,
                           const char* const label,
                           const bool allow_scale_limit )
    {
        const rga_buffer_t empty_pat{};
        const im_rect empty_pat_rect{};
        const IM_STATUS chk = imcheck_t( src, dst, empty_pat, srect, drect, empty_pat_rect, 0 );
        if ( chk != IM_STATUS_NOERROR )
        {
            return handle_rga_status( chk, IM_STATUS_NOERROR, "imcheck", label, allow_scale_limit );
        }

        im_opt_t opt{};
        opt.version = RGA_CURRENT_API_HEADER_VERSION;
        opt.core = IM_SCHEDULER_RGA2_CORE0;

        for ( int i = 0; i < iterations; ++i )
        {
            const IM_STATUS st =
                improcess( src, dst, empty_pat, srect, drect, empty_pat_rect, -1, nullptr, &opt, IM_SYNC );
            if ( st != IM_STATUS_SUCCESS )
            {
                return handle_rga_status( st, IM_STATUS_SUCCESS, "improcess", label, allow_scale_limit );
            }
        }
        std::cout << "RGA2 step PASS (" << label << "): iterations=" << iterations << "\n";
        return true;
    }

    bool run_smoke_sequence( const rga_buffer_t& src,
                             const rga_buffer_t& dst_y8,
                             const rga_buffer_t& dst_face,
                             const int src_w,
                             const int src_h,
                             const int dst_w,
                             const int dst_h,
                             const int crop_x,
                             const int crop_y,
                             const int crop_w,
                             const int crop_h,
                             const int iterations )
    {
        const bool over_8x = ( src_w > dst_w * kRga2MaxScaleRatio ) || ( src_h > dst_h * kRga2MaxScaleRatio );
        const im_rect full_src{ 0, 0, src_w, src_h };
        const im_rect full_dst{ 0, 0, dst_w, dst_h };
        if ( !run_rga2_checked( src, dst_y8, full_src, full_dst, 1, "full-to-y8", over_8x ) )
        {
            return false;
        }

        const int canon_w = std::min( src_w, dst_w * kRga2MaxScaleRatio );
        const int canon_h = std::min( src_h, dst_h * kRga2MaxScaleRatio );
        const im_rect canon_src{ 0, 0, canon_w, canon_h };
        if ( !run_rga2_checked( src, dst_y8, canon_src, full_dst, 1, "canonical-8x-y8", false ) )
        {
            return false;
        }

        const im_rect crop_src{ crop_x, crop_y, crop_w, crop_h };
        if ( !run_rga2_checked( src, dst_y8, crop_src, full_dst, iterations, "crop-to-y8", false ) )
        {
            return false;
        }

        const im_rect face_dst{ 0, 0, kFaceCropDim, kFaceCropDim };
        return run_rga2_checked( src, dst_face, crop_src, face_dst, iterations, "crop-to-rgb888", false );
    }

    int execute_smoke( const int src_w,
                       const int src_h,
                       const int dst_w,
                       const int dst_h,
                       const int crop_x,
                       const int crop_y,
                       const int crop_w,
                       const int crop_h,
                       const bool stress )
    {
        const int src_wstride = align_up( src_w, 16 );
        const int src_hstride = align_up( src_h, 2 );
        const int dst_wstride = rga_limits::align_y8_stride( dst_w );
        const int face_wstride = align_up( kFaceCropDim, 16 );

        const size_t src_bytes = static_cast<size_t>( src_wstride ) * static_cast<size_t>( src_hstride ) * 3U;
        const size_t dst_bytes = rga_limits::y8_bytes( dst_w, dst_h, dst_wstride );
        if ( dst_wstride <= 0 || dst_bytes == 0U )
        {
            std::cerr << "Error: invalid Y8 destination geometry " << dst_w << "x" << dst_h << "\n";
            return kExitError;
        }
        const size_t face_bytes = static_cast<size_t>( face_wstride ) * static_cast<size_t>( kFaceCropDim ) * 3U;

        std::vector<int> pressure_fds;
        int src_fd = -1;
        int dst_fd = -1;
        int face_fd = -1;
        rga_buffer_handle_t src_hnd = 0U;
        rga_buffer_handle_t dst_hnd = 0U;
        rga_buffer_handle_t face_hnd = 0U;
        bool ok = true;

        if ( stress )
        {
            ok = allocate_pressure_buffers( pressure_fds );
        }
        if ( ok )
        {
            src_fd = alloc_with_fallback(
                "/dev/dma_heap/cma-uncached", "/dev/dma_heap/system-uncached-dma32", nullptr, src_bytes, "src" );
            dst_fd = alloc_with_fallback(
                "/dev/dma_heap/cma-uncached", "/dev/dma_heap/system-uncached-dma32", nullptr, dst_bytes, "dst_y8" );
            face_fd = alloc_with_fallback(
                "/dev/dma_heap/cma-uncached", "/dev/dma_heap/system-uncached-dma32", nullptr, face_bytes, "dst_face" );
            ok = ( src_fd >= 0 && dst_fd >= 0 && face_fd >= 0 );
        }
        if ( ok )
        {
            src_hnd = import_rga_fd( src_fd, src_wstride, src_hstride, RK_FORMAT_RGB_888 );
            dst_hnd = import_rga_fd( dst_fd, dst_wstride, dst_h, RK_FORMAT_YCbCr_400 );
            face_hnd = import_rga_fd( face_fd, face_wstride, kFaceCropDim, RK_FORMAT_RGB_888 );
            ok = ( src_hnd != 0U && dst_hnd != 0U && face_hnd != 0U );
        }
        if ( ok )
        {
            const rga_buffer_t src =
                wrapbuffer_handle_t( src_hnd, src_w, src_h, src_wstride, src_hstride, RK_FORMAT_RGB_888 );
            rga_buffer_t dst_y8 =
                wrapbuffer_handle_t( dst_hnd, dst_w, dst_h, dst_wstride, dst_h, RK_FORMAT_YCbCr_400 );
            dst_y8.color_space_mode = IM_RGB_TO_YUV_BT601_FULL;
            const rga_buffer_t dst_face = wrapbuffer_handle_t(
                face_hnd, kFaceCropDim, kFaceCropDim, face_wstride, kFaceCropDim, RK_FORMAT_RGB_888 );
            const int iterations = stress ? kStressIterations : 1;
            ok = run_smoke_sequence(
                src, dst_y8, dst_face, src_w, src_h, dst_w, dst_h, crop_x, crop_y, crop_w, crop_h, iterations );
            if ( ok )
            {
                std::cout << "RGA2 smoke PASS: iterations=" << iterations << " dst_wstride=" << dst_wstride << "\n";
            }
        }

        close_fds_and_handles( src_hnd, dst_hnd, face_hnd, src_fd, dst_fd, face_fd, pressure_fds );
        return ok ? kExitOk : kExitError;
    }
}  // namespace

int main( int argc, char** argv )
{
    int src_w = 0;
    int src_h = 0;
    int dst_w = 0;
    int dst_h = 0;
    int crop_x = 0;
    int crop_y = 0;
    int crop_w = 0;
    int crop_h = 0;
    bool stress = false;

    const std::vector<std::string_view> args( argv, argv + argc );
    if ( !parse_args( args, src_w, src_h, dst_w, dst_h, crop_x, crop_y, crop_w, crop_h, stress ) )
    {
        print_usage();
        return kExitBadCli;
    }
    return execute_smoke( src_w, src_h, dst_w, dst_h, crop_x, crop_y, crop_w, crop_h, stress );
}
