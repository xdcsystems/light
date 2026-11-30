#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

// RK3588 RGA hardware limits as pure functions (SDK-free: host-tested in
// test_rga_limits). RgaResizer, SourceChannel, AnalyticsStage and RknnEngine
// share them, so the aux-buffer decision and its size cannot drift apart.
//  - RGA3 (the core of every job but the small crop_resize() ones, which go
//    to RGA2) rejects any side < 68 px (hardware probe: 64x64 -> st=0).
//  - One pass scales at most 8x per axis (down or up).
//  - RGB888 buffers need a 16-aligned width stride ("width stride should
//    be 16 aligned"); YUV420SP/422SP rects need even sizes.
namespace rga_limits
{
    // The layout of a YUV semi-planar RGA source frame.
    enum class YuvPixelFmt : uint8_t
    {
        Nv12,  // 4:2:0
        Nv16   // 4:2:2
    };

    // The matrix and range of a YUV source for its conversion to RGB: the YUV -> RGB modes of the vendor librga
    // 1.10.6 (im2d_type.h). It has no BT.709 full-range mode.
    enum class YuvColorMode : uint8_t
    {
        Bt601Full,     // JFIF: every MJPEG source
        Bt601Limited,
        Bt709Limited
    };

    constexpr int kMinPx = 68;
    constexpr int kMaxRatio = 8;
    constexpr int kStrideAlign = 16;

    constexpr int align16( int v ) noexcept
    {
        return ( v + 15 ) & ~15;
    }

    constexpr int even_down( int v ) noexcept
    {
        return v & ~1;
    }

    // Both sides of a rect are large enough for RGA3.
    constexpr bool rga3_size_ok( int w, int h ) noexcept
    {
        return w >= kMinPx && h >= kMinPx;
    }

    // One axis of one pass: src -> dst within 1/8x .. 8x. 64-bit products: any int side is safe.
    constexpr bool ratio_ok( int src, int dst ) noexcept
    {
        return src > 0 && dst > 0 && src <= static_cast<int64_t>( kMaxRatio ) * dst &&
               dst <= static_cast<int64_t>( kMaxRatio ) * src;
    }

    // A two-pass job src -> aux -> dst: each pass is within the 8x limit on each axis.
    constexpr bool two_pass_ratio_ok( int src_w, int src_h, int aux_w, int aux_h, int dst_w, int dst_h ) noexcept
    {
        return ratio_ok( src_w, aux_w ) && ratio_ok( src_h, aux_h ) && ratio_ok( aux_w, dst_w ) && ratio_ok( aux_h, dst_h );
    }

    // The source downscale into the dst tensor exceeds 8x on an axis (with a
    // quarter turn the source axes swap): the two-pass path through aux is needed.
    constexpr bool needs_two_pass( int w_src, int h_src, int w_dst, int h_dst, bool swap_wh ) noexcept
    {
        const int ew = swap_wh ? h_src : w_src;
        const int eh = swap_wh ? w_src : h_src;
        return ew > static_cast<int64_t>( kMaxRatio ) * w_dst || eh > static_cast<int64_t>( kMaxRatio ) * h_dst;
    }

    // Re-ID crops (AnalyticsStage::run_reid_stage) come from the detector tensor
    // (model_w x model_h) through crop_resize into the Re-ID input (reid_w x
    // reid_h). True: the largest crop, the whole tensor, is over the 8x
    // downscale of one pass, so AnalyticsStage::start_reid allocates an RGB888
    // aux buffer. YOLO 640x640 into OSNet 128x256 fits one pass.
    constexpr bool reid_crop_needs_aux( int model_w, int model_h, int reid_w, int reid_h ) noexcept
    {
        return needs_two_pass( model_w, model_h, reid_w, reid_h, false );
    }

    // The downscale limit of a two-pass job: 8x per pass.
    constexpr int kMaxTwoPassRatio = kMaxRatio * kMaxRatio;

    // The whole detector tensor reaches the Re-ID input in two passes (<= 64x
    // on each side); over that, Re-ID stays off. False for a non-positive side.
    constexpr bool reid_crop_fits_two_pass( int model_w, int model_h, int reid_w, int reid_h ) noexcept
    {
        return model_w > 0 && model_h > 0 && reid_w > 0 && reid_h > 0 &&
               model_w <= static_cast<int64_t>( kMaxTwoPassRatio ) * reid_w &&
               model_h <= static_cast<int64_t>( kMaxTwoPassRatio ) * reid_h;
    }

    // The aux (pass-1) side for a source side: half, rounded up to even
    // (NV12 needs even sides; plain v / 2 truncates an odd half).
    constexpr int aux_side( int v ) noexcept
    {
        return ( ( v / 2 ) + 1 ) & ~1;
    }

    // Bytes the NV12 aux buffer needs for a w x h source: 16-aligned strides,
    // x2 headroom over the 3/2 NV12 size (rga_resizer.hpp contract).
    constexpr size_t aux_bytes( int w, int h ) noexcept
    {
        return static_cast<size_t>( align16( aux_side( w ) ) ) * static_cast<size_t>( align16( aux_side( h ) ) ) * 2;
    }

    // The Re-ID pass-1 side on one axis of crop_side -> aux -> dst_side. Within
    // 8x the axis stays 1:1, so a narrow side is not shrunk below kMinPx.
    // Over 8x: aux_side(), capped at 8x of dst_side; both passes then stay
    // within 8x up to a 64x crop. 0 for a non-positive side.
    constexpr int reid_aux_side( int crop_side, int dst_side ) noexcept
    {
        if ( crop_side <= 0 || dst_side <= 0 )
            return 0;
        const int64_t lim = static_cast<int64_t>( kMaxRatio ) * dst_side;
        if ( crop_side <= lim )
            return crop_side;
        return static_cast<int>( std::min<int64_t>( aux_side( crop_side ), lim ) );
    }

    // The largest reid_aux_side() of any crop of a model_side axis; 0 for a non-positive side.
    constexpr int reid_aux_max_side( int model_side, int reid_side ) noexcept
    {
        if ( model_side <= 0 || reid_side <= 0 )
            return 0;
        return static_cast<int>( std::min<int64_t>( model_side, static_cast<int64_t>( kMaxRatio ) * reid_side ) );
    }

    // Bytes of the RGB888 Re-ID aux buffer, 16-aligned strides (rga_resizer.hpp
    // contract). Aligned in size_t: a side near INT_MAX does not overflow.
    constexpr size_t reid_aux_bytes( int model_w, int model_h, int reid_w, int reid_h ) noexcept
    {
        const size_t mw = ( static_cast<size_t>( reid_aux_max_side( model_w, reid_w ) ) + 15U ) & ~size_t { 15 };
        const size_t mh = ( static_cast<size_t>( reid_aux_max_side( model_h, reid_h ) ) + 15U ) & ~size_t { 15 };
        return mw * mh * 3U;
    }

    // An RGB888 tensor row of stride_bytes, width w px, is usable by RGA:
    // whole pixels, at least w wide, 16-aligned in pixels.
    constexpr bool rgb888_stride_ok( uint32_t stride_bytes, int w ) noexcept
    {
        return w > 0 && stride_bytes % 3 == 0 && stride_bytes / 3 >= static_cast<uint32_t>( w ) &&
               ( stride_bytes / 3 ) % kStrideAlign == 0;
    }

    // RGB888 stride in pixels; 0 (unknown) = the tight width.
    constexpr int rgb888_stride_px( uint32_t stride_bytes, int w ) noexcept
    {
        return stride_bytes >= 3 ? static_cast<int>( stride_bytes / 3 ) : w;
    }
}  // namespace rga_limits
