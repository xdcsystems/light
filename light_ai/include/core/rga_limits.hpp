#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

// RK3588 RGA hardware limits as pure functions (SDK-free: host-tested in
// test_rga_limits). RgaResizer, SourceChannel, AnalyticsStage and RknnEngine
// share them, so the aux-buffer decision and its size cannot drift apart.
//  - RGA3 (the core of every job but the small crop_resize() ones, which go
//    to RGA2) rejects any side < 68 px (hardware probe: 64x64 -> st=0).
//  - One pass scales at most 8x per axis (down or up).
//  - RGB888 buffers need a 16-aligned width stride ("width stride should
//    be 16 aligned"); YUV420SP/422SP rects need even sizes.
//  - Y8 (RK_FORMAT_YCbCr_400, 1 byte/px) is RGA2-only on RK3588, requires
//    DMA32 (< 4 GiB) on every buffer and a 64-byte-aligned row stride
//    (hardware probe: 80x80 -> 128 B stride).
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
    constexpr int kY8StrideAlign = 64;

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

    // Y8 (RK_FORMAT_YCbCr_400, 1 byte/px) row stride rounded up to 64 bytes.
    // Returns 0 for non-positive width or if rounding up would overflow int.
    constexpr int align_y8_stride( int w ) noexcept
    {
        constexpr int max_alignable = std::numeric_limits<int>::max() - ( kY8StrideAlign - 1 );
        if ( w <= 0 || w > max_alignable )
            return 0;
        return ( w + ( kY8StrideAlign - 1 ) ) & ~( kY8StrideAlign - 1 );
    }

    // Y8 destination row stride is usable by RK3588 RGA2: >= w and 64-byte aligned.
    constexpr bool y8_stride_ok( int w_stride, int w ) noexcept
    {
        return w > 0 && w_stride >= w && ( w_stride % kY8StrideAlign ) == 0;
    }

    // Total bytes of a Y8 plane (w_stride * h), overflow-checked; 0 on invalid geometry.
    constexpr size_t y8_bytes( int w, int h, int w_stride ) noexcept
    {
        if ( w <= 0 || h <= 0 || !y8_stride_ok( w_stride, w ) )
            return 0U;
        const auto ws = static_cast<size_t>( w_stride );
        const auto hs = static_cast<size_t>( h );
        if ( hs > std::numeric_limits<size_t>::max() / ws )
            return 0U;
        return ws * hs;
    }

    // Validation status of a pure RGB888 -> Y8 (RK_FORMAT_YCbCr_400) RGA2 blit plan.
    enum class Y8PlanErr : uint8_t
    {
        Ok,
        InvalidBufferOrSize,
        InvalidSrcStride,
        InvalidDstStride,
        ExceedsUpscaleLimit,
        MissingAux,
        InvalidAuxRatio,
        RequiresDma32
    };

    // SDK-free input description for planning RgaResizer::resize_to_y8().
    struct Y8BlitInput
    {
        int src_fd = -1;
        int src_w = 0;
        int src_h = 0;
        int src_w_stride = 0;
        bool src_dma32 = false;
        int dst_fd = -1;
        int dst_w = 0;
        int dst_h = 0;
        int dst_w_stride = 0;
        bool dst_dma32 = false;
        int aux_fd = -1;
        int aux_w = 0;
        int aux_h = 0;
        bool aux_dma32 = false;
    };

    // Validated parameters for RgaResizer::resize_to_y8(); never mutated on error.
    struct Y8BlitPlan
    {
        int src_w_stride = 0;
        int dst_w_stride = 0;
        int aux_w_stride = 0;
        int aux_h_stride = 0;
        size_t dst_bytes = 0U;
        bool two_pass = false;
    };

    // Validates the intermediate RGB888 aux buffer for a two-pass Y8 downscale.
    constexpr Y8PlanErr plan_y8_aux( const Y8BlitInput& in, int& aux_ws, int& aux_hs ) noexcept
    {
        if ( in.aux_fd < 0 || in.aux_w <= 0 || in.aux_h <= 0 )
            return Y8PlanErr::MissingAux;
        constexpr int max_align16 = std::numeric_limits<int>::max() - ( kStrideAlign - 1 );
        if ( in.aux_w > max_align16 || in.aux_h > max_align16 ||
             !two_pass_ratio_ok( in.src_w, in.src_h, in.aux_w, in.aux_h, in.dst_w, in.dst_h ) )
            return Y8PlanErr::InvalidAuxRatio;
        aux_ws = align16( in.aux_w );
        aux_hs = align16( in.aux_h );
        return Y8PlanErr::Ok;
    }

    // Validates and resolves strides, two-pass routing, and DMA32 requirements for
    // RGB888 -> Y8 (RK_FORMAT_YCbCr_400) on RK3588 RGA2. Out is left untouched on error.
    constexpr Y8PlanErr plan_y8_blit( const Y8BlitInput& in, Y8BlitPlan& out ) noexcept
    {
        if ( in.src_fd < 0 || in.dst_fd < 0 || in.src_w <= 0 || in.src_h <= 0 || in.dst_w <= 0 || in.dst_h <= 0 )
            return Y8PlanErr::InvalidBufferOrSize;
        const int src_ws = in.src_w_stride == 0 ? in.src_w : in.src_w_stride;
        if ( src_ws < in.src_w || ( src_ws % kStrideAlign ) != 0 )
            return Y8PlanErr::InvalidSrcStride;

        const int dst_ws = in.dst_w_stride == 0 ? align_y8_stride( in.dst_w ) : in.dst_w_stride;
        const size_t bytes = y8_bytes( in.dst_w, in.dst_h, dst_ws );
        if ( bytes == 0U )
            return Y8PlanErr::InvalidDstStride;

        if ( in.dst_w > static_cast<int64_t>( kMaxRatio ) * in.src_w ||
             in.dst_h > static_cast<int64_t>( kMaxRatio ) * in.src_h )
            return Y8PlanErr::ExceedsUpscaleLimit;

        const bool two_pass = needs_two_pass( in.src_w, in.src_h, in.dst_w, in.dst_h, false );
        int aux_ws = 0;
        int aux_hs = 0;
        if ( two_pass )
        {
            if ( const Y8PlanErr aux_err = plan_y8_aux( in, aux_ws, aux_hs ); aux_err != Y8PlanErr::Ok )
                return aux_err;
        }

        if ( !in.src_dma32 || !in.dst_dma32 || ( two_pass && !in.aux_dma32 ) )
            return Y8PlanErr::RequiresDma32;

        out = Y8BlitPlan { src_ws, dst_ws, aux_ws, aux_hs, bytes, two_pass };
        return Y8PlanErr::Ok;
    }
}  // namespace rga_limits
