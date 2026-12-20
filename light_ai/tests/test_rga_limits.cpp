// core/rga_limits.hpp: the RK3588 RGA limits shared by RgaResizer,
// SourceChannel, AnalyticsStage and RknnEngine (M-9, M-11).

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

#include "core/rga_limits.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    void check_y8_stride_and_bytes( TestRun& t )
    {
        using namespace rga_limits;

        // Y8 (RK_FORMAT_YCbCr_400): 64-byte aligned row stride (80x80 -> 128 B).
        CHECK( t, align_y8_stride( 80 ) == 128 );
        CHECK( t, align_y8_stride( 64 ) == 64 );
        CHECK( t, align_y8_stride( 65 ) == 128 );
        CHECK( t, align_y8_stride( 1 ) == 64 );
        CHECK( t, align_y8_stride( 320 ) == 320 );
        CHECK( t, align_y8_stride( 0 ) == 0 );
        CHECK( t, align_y8_stride( -8 ) == 0 );
        constexpr int low = std::numeric_limits<int>::min();
        CHECK( t, align_y8_stride( low ) == 0 && !y8_stride_ok( low, 80 ) && y8_bytes( 80, low, 128 ) == 0U );
        constexpr int big = std::numeric_limits<int>::max();
        CHECK( t, align_y8_stride( big ) == 0 );
        CHECK( t, align_y8_stride( big - 62 ) == 0 );
        CHECK( t, align_y8_stride( big - 63 ) == ( big - 63 ) );
        CHECK( t, align_y8_stride( big - 64 ) == ( big - 63 ) );

        CHECK( t, y8_stride_ok( 128, 80 ) );
        CHECK( t, y8_stride_ok( 64, 64 ) );
        CHECK( t, y8_stride_ok( 192, 80 ) );
        CHECK( t, !y8_stride_ok( 80, 80 ) );    // not 64-aligned
        CHECK( t, !y8_stride_ok( 96, 80 ) );    // not 64-aligned
        CHECK( t, !y8_stride_ok( 64, 80 ) );    // narrower than width
        CHECK( t, !y8_stride_ok( 64, 0 ) );
        CHECK( t, !y8_stride_ok( 0, 80 ) );

        CHECK( t, y8_bytes( 80, 80, 128 ) == static_cast<size_t>( 128 ) * 80U );
        CHECK( t, y8_bytes( 80, 80, 80 ) == 0U );
        CHECK( t, y8_bytes( 0, 80, 128 ) == 0U );
        CHECK( t, y8_bytes( 80, 0, 128 ) == 0U );
        CHECK( t, y8_bytes( 80, -1, 128 ) == 0U );
    }

    void check_y8_plan_valid_and_errors( TestRun& t )
    {
        using namespace rga_limits;

        // 1-pass canonical retina: 640x640 RGB888 -> 80x80 Y8 (exact 8x downscale, auto stride -> 128).
        Y8BlitInput base {};
        base.src_fd = 3;
        base.src_w = 640;
        base.src_h = 640;
        base.src_w_stride = 0;
        base.src_dma32 = true;
        base.dst_fd = 4;
        base.dst_w = 80;
        base.dst_h = 80;
        base.dst_w_stride = 0;
        base.dst_dma32 = true;

        Y8BlitPlan plan {};
        CHECK( t, plan_y8_blit( base, plan ) == Y8PlanErr::Ok );
        CHECK( t, plan.src_w_stride == 640 );
        CHECK( t, plan.dst_w_stride == 128 );
        CHECK( t, plan.aux_w_stride == 0 && plan.aux_h_stride == 0 );
        CHECK( t, plan.dst_bytes == static_cast<size_t>( 128 ) * 80U );
        CHECK( t, !plan.two_pass );

        // 2-pass retina: 1280x1280 -> aux 320x320 -> 80x80 (4x then 4x, all DMA32).
        Y8BlitInput two = base;
        two.src_w = 1280;
        two.src_h = 1280;
        two.aux_fd = 5;
        two.aux_w = 320;
        two.aux_h = 320;
        two.aux_dma32 = true;
        Y8BlitPlan plan2 {};
        CHECK( t, plan_y8_blit( two, plan2 ) == Y8PlanErr::Ok );
        CHECK( t, plan2.two_pass );
        CHECK( t, plan2.aux_w_stride == 320 && plan2.aux_h_stride == 320 );
        CHECK( t, plan2.dst_w_stride == 128 );

        // Helper: verify error code and zero mutation of caller's Y8BlitPlan.
        const auto expect_err = [ &t ]( const Y8BlitInput& bad, Y8PlanErr want ) {
            const Y8BlitPlan sentinel { 111, 222, 333, 444, 555U, true };
            Y8BlitPlan out = sentinel;
            CHECK( t, plan_y8_blit( bad, out ) == want );
            CHECK( t, out.src_w_stride == sentinel.src_w_stride && out.dst_w_stride == sentinel.dst_w_stride &&
                          out.aux_w_stride == sentinel.aux_w_stride && out.aux_h_stride == sentinel.aux_h_stride &&
                          out.dst_bytes == sentinel.dst_bytes && out.two_pass == sentinel.two_pass );
        };

        // Invalid FDs / dimensions.
        {
            Y8BlitInput b = base;
            b.src_fd = -1;
            expect_err( b, Y8PlanErr::InvalidBufferOrSize );
        }
        {
            Y8BlitInput b = base;
            b.dst_fd = -1;
            expect_err( b, Y8PlanErr::InvalidBufferOrSize );
        }
        {
            Y8BlitInput b = base;
            b.src_w = 0;
            expect_err( b, Y8PlanErr::InvalidBufferOrSize );
        }
        {
            Y8BlitInput b = base;
            b.dst_h = -80;
            expect_err( b, Y8PlanErr::InvalidBufferOrSize );
        }

        // Source stride validation (negative, < width, not 16-aligned).
        {
            Y8BlitInput b = base;
            b.src_w_stride = -16;
            expect_err( b, Y8PlanErr::InvalidSrcStride );
        }
        {
            Y8BlitInput b = base;
            b.src_w_stride = 624;
            expect_err( b, Y8PlanErr::InvalidSrcStride );
        }
        {
            Y8BlitInput b = base;
            b.src_w = 650;
            b.src_w_stride = 0;  // tight 650 is not 16-aligned
            expect_err( b, Y8PlanErr::InvalidSrcStride );
        }

        // Destination Y8 stride validation (negative, < width, not 64-aligned, overflow).
        {
            Y8BlitInput b = base;
            b.dst_w_stride = -64;
            expect_err( b, Y8PlanErr::InvalidDstStride );
        }
        {
            Y8BlitInput b = base;
            b.dst_w_stride = 80;
            expect_err( b, Y8PlanErr::InvalidDstStride );
        }
        {
            Y8BlitInput b = base;
            b.dst_w_stride = 64;
            expect_err( b, Y8PlanErr::InvalidDstStride );
        }
        {
            Y8BlitInput b = base;
            b.dst_w = std::numeric_limits<int>::max();
            expect_err( b, Y8PlanErr::InvalidDstStride );
        }

        // Upscale > 8x rejected (64-bit safe).
        {
            Y8BlitInput b = base;
            b.src_w = 16;
            b.src_h = 16;
            b.dst_w = 129;
            b.dst_h = 80;
            expect_err( b, Y8PlanErr::ExceedsUpscaleLimit );
        }

        // Two-pass missing aux or out-of-range aux ratio (> 8x per pass / > 64x total).
        {
            Y8BlitInput b = base;
            b.src_w = 641;
            b.src_w_stride = 656;
            expect_err( b, Y8PlanErr::MissingAux );
        }
        {
            Y8BlitInput b = two;
            b.aux_w = 641;  // pass 2: 641 -> 80 exceeds 8x
            expect_err( b, Y8PlanErr::InvalidAuxRatio );
        }

        // DMA32 fail-closed on src, dst, and (two-pass) aux.
        {
            Y8BlitInput b = base;
            b.src_dma32 = false;
            expect_err( b, Y8PlanErr::RequiresDma32 );
        }
        {
            Y8BlitInput b = base;
            b.dst_dma32 = false;
            expect_err( b, Y8PlanErr::RequiresDma32 );
        }
        {
            Y8BlitInput b = two;
            b.aux_dma32 = false;
            expect_err( b, Y8PlanErr::RequiresDma32 );
        }
    }
    void check_y8_plan_boundaries( TestRun& t )
    {
        using namespace rga_limits;

        Y8BlitInput base {};
        base.src_fd = 3;
        base.src_w = 640;
        base.src_h = 640;
        base.src_dma32 = true;
        base.dst_fd = 4;
        base.dst_w = 80;
        base.dst_h = 80;
        base.dst_dma32 = true;

        // Explicit valid padded src and dst strides.
        {
            Y8BlitInput pad = base;
            pad.src_w = 650;
            pad.src_w_stride = 656;
            pad.dst_w_stride = 192;
            pad.aux_fd = 5;
            pad.aux_w = 320;
            pad.aux_h = 320;
            pad.aux_dma32 = true;
            Y8BlitPlan out {};
            CHECK( t, plan_y8_blit( pad, out ) == Y8PlanErr::Ok );
            CHECK( t, out.src_w_stride == 656 && out.dst_w_stride == 192 && out.two_pass );
            CHECK( t, out.dst_bytes == static_cast<size_t>( 192 ) * 80U );
        }

        // Explicit unaligned src_w_stride >= src_w rejected.
        {
            Y8BlitInput bad = base;
            bad.src_w_stride = 648;
            Y8BlitPlan out {};
            CHECK( t, plan_y8_blit( bad, out ) == Y8PlanErr::InvalidSrcStride );
        }

        // Exact 8x upscale passes; height-axis > 8x upscale fails.
        {
            Y8BlitInput up = base;
            up.src_w = 16;
            up.src_h = 16;
            up.dst_w = 128;
            up.dst_h = 128;
            Y8BlitPlan out {};
            CHECK( t, plan_y8_blit( up, out ) == Y8PlanErr::Ok && !out.two_pass );
            up.dst_h = 129;
            CHECK( t, plan_y8_blit( up, out ) == Y8PlanErr::ExceedsUpscaleLimit );
        }

        // Height-only two-pass trigger passes; pass-1 ratio failure and near-INT_MAX aux fail.
        {
            Y8BlitInput h2 = base;
            h2.src_h = 1280;
            h2.aux_fd = 5;
            h2.aux_w = 320;
            h2.aux_h = 320;
            h2.aux_dma32 = true;
            Y8BlitPlan out {};
            CHECK( t, plan_y8_blit( h2, out ) == Y8PlanErr::Ok && out.two_pass );

            h2.src_w = 1280;
            h2.aux_w = 159;  // pass 1: 1280 -> 159 exceeds 8x
            CHECK( t, plan_y8_blit( h2, out ) == Y8PlanErr::InvalidAuxRatio );

            h2.aux_w = std::numeric_limits<int>::max() - 14;
            CHECK( t, plan_y8_blit( h2, out ) == Y8PlanErr::InvalidAuxRatio );
        }
    }
}  // namespace

void test_rga_limits( TestRun& t )
{
    using namespace rga_limits;

    // RGA3 minimum side: 68 px (hardware probe: 64x64 rejected).
    CHECK( t, rga3_size_ok( 68, 68 ) );
    CHECK( t, !rga3_size_ok( 67, 640 ) );
    CHECK( t, !rga3_size_ok( 640, 64 ) );

    // One pass: 1/8x .. 8x per axis, both directions; zero sides never pass.
    CHECK( t, ratio_ok( 5120, 640 ) );   // exactly 8x down
    CHECK( t, !ratio_ok( 5121, 640 ) );
    CHECK( t, ratio_ok( 80, 640 ) );     // exactly 8x up
    CHECK( t, !ratio_ok( 79, 640 ) );
    CHECK( t, !ratio_ok( 0, 640 ) && !ratio_ok( 640, 0 ) );

    // Two-pass decision: over 8x of the dst on an axis; a quarter turn swaps the source axes.
    CHECK( t, !needs_two_pass( 1280, 960, 640, 640, false ) );
    CHECK( t, needs_two_pass( 5130, 960, 640, 640, false ) );
    CHECK( t, !needs_two_pass( 5120, 400, 640, 5200, false ) );  // exactly 8x: one pass
    CHECK( t, needs_two_pass( 400, 5130, 640, 5200, true ) );    // tall source, turned: its height meets dst width
    CHECK( t, !needs_two_pass( 400, 5130, 640, 5200, false ) );  // unturned it fits the tall dst

    // Re-ID crops: the whole detector tensor must fit one pass into the Re-ID input.
    CHECK( t, !reid_crop_needs_aux( 640, 640, 128, 256 ) );  // YOLO 640 -> OSNet 128x256
    CHECK( t, !reid_crop_needs_aux( 512, 640, 64, 80 ) );    // exactly 8x on both sides
    CHECK( t, reid_crop_needs_aux( 513, 640, 64, 80 ) );     // over 8x in width
    CHECK( t, reid_crop_needs_aux( 640, 648, 128, 80 ) );    // over 8x in height
    CHECK( t, reid_crop_needs_aux( 1280, 1280, 128, 256 ) ); // a 1280 detector into OSNet

    // Two-pass Re-ID: the whole tensor within 64x on each side.
    CHECK( t, reid_crop_fits_two_pass( 1280, 1280, 128, 256 ) );
    CHECK( t, reid_crop_fits_two_pass( 8192, 16384, 128, 256 ) );  // exactly 64x on both sides
    CHECK( t, !reid_crop_fits_two_pass( 8193, 256, 128, 256 ) );
    CHECK( t, !reid_crop_fits_two_pass( 256, 16385, 128, 256 ) );
    CHECK( t, !reid_crop_fits_two_pass( 0, 640, 128, 256 ) && !reid_crop_fits_two_pass( 640, 0, 128, 256 ) );
    CHECK( t, !reid_crop_fits_two_pass( 640, 640, 0, 256 ) && !reid_crop_fits_two_pass( 640, 640, 128, -1 ) );
    // Near INT_MAX no product overflows.
    constexpr int big = std::numeric_limits<int>::max();
    CHECK( t, reid_crop_fits_two_pass( big, big, big, big ) );
    CHECK( t, !reid_crop_fits_two_pass( big, big, 128, 256 ) );
    CHECK( t, ratio_ok( big, big ) && !ratio_ok( big, 128 ) && !ratio_ok( 128, big ) );
    CHECK( t, !needs_two_pass( big, big, big, big, false ) );

    // Re-ID aux side: 1:1 within 8x, halved over it, capped at 8x of the dst side.
    CHECK( t, reid_aux_side( 80, 128 ) == 80 );
    CHECK( t, reid_aux_side( 40, 256 ) == 40 );
    CHECK( t, reid_aux_side( 640, 128 ) == 640 );
    CHECK( t, reid_aux_side( 1024, 128 ) == 1024 );  // exactly 8x: still 1:1
    CHECK( t, reid_aux_side( 1280, 128 ) == 640 );
    CHECK( t, reid_aux_side( 1025, 128 ) == 512 );   // 512.5 -> 512
    CHECK( t, reid_aux_side( 4096, 128 ) == 1024 );
    CHECK( t, reid_aux_side( 8192, 128 ) == 1024 );
    CHECK( t, reid_aux_side( 0, 128 ) == 0 && reid_aux_side( 128, 0 ) == 0 && reid_aux_side( -2, 128 ) == 0 );
    CHECK( t, reid_aux_side( big, big ) == big );

    // Both passes stay within 8x for even crops from 8x upscale to 64x downscale.
    struct Crop
    {
        int w;
        int h;
    };
    constexpr std::array<Crop, 8> crops { { { 16, 32 }, { 68, 68 }, { 1024, 2048 }, { 1026, 40 },
                                             { 1088, 40 }, { 1280, 1280 }, { 40, 2050 }, { 8192, 16384 } } };
    CHECK( t, std::all_of( crops.begin(), crops.end(), []( const Crop& c ) {
        return two_pass_ratio_ok( c.w, c.h, reid_aux_side( c.w, 128 ), reid_aux_side( c.h, 256 ), 128, 256 );
    } ) );

    // The aux buffer: the largest aux side per axis, 16-aligned, RGB888.
    CHECK( t, reid_aux_max_side( 1280, 128 ) == 1024 && reid_aux_max_side( 1280, 256 ) == 1280 );
    CHECK( t, reid_aux_max_side( 0, 128 ) == 0 && reid_aux_max_side( 1280, 0 ) == 0 );
    CHECK( t, reid_aux_max_side( big, big ) == big );
    CHECK( t, reid_aux_bytes( 1280, 1280, 128, 256 ) == static_cast<size_t>( 1024 ) * 1280 * 3 );
    CHECK( t, reid_aux_bytes( 1000, 1290, 128, 256 ) == static_cast<size_t>( 1008 ) * 1296 * 3 );  // 16-aligned
    CHECK( t, reid_aux_bytes( 0, 1280, 128, 256 ) == 0 );
    CHECK( t, reid_aux_bytes( big, 16, big, 256 ) == ( static_cast<size_t>( big ) + 1U ) * 16 * 3 );

    // Two passes src -> aux -> dst: each one within 8x per axis, down or up.
    CHECK( t, two_pass_ratio_ok( 1152, 2304, 512, 1024, 128, 256 ) );    // 2.25x, then 4x
    CHECK( t, two_pass_ratio_ok( 1088, 2112, 1024, 2048, 128, 256 ) );   // exactly 8x in pass 2
    CHECK( t, !two_pass_ratio_ok( 4104, 2048, 512, 1024, 128, 256 ) );   // pass 1 over 8x in width
    CHECK( t, !two_pass_ratio_ok( 2048, 8200, 512, 1024, 128, 256 ) );   // pass 1 over 8x in height
    CHECK( t, !two_pass_ratio_ok( 2048, 2048, 1032, 1024, 128, 256 ) );  // pass 2 over 8x in width
    CHECK( t, !two_pass_ratio_ok( 2048, 4096, 512, 2056, 128, 256 ) );   // pass 2 over 8x in height
    CHECK( t, !two_pass_ratio_ok( 100, 100, 801, 100, 800, 100 ) );      // pass 1 over 8x up in width
    CHECK( t, !two_pass_ratio_ok( 100, 100, 100, 801, 100, 800 ) );      // pass 1 over 8x up in height
    CHECK( t, !two_pass_ratio_ok( 100, 100, 100, 100, 801, 100 ) );      // pass 2 over 8x up in width
    CHECK( t, !two_pass_ratio_ok( 100, 100, 100, 100, 100, 801 ) );      // pass 2 over 8x up in height
    CHECK( t, !two_pass_ratio_ok( 1152, 2304, 0, 1024, 128, 256 ) );

    // Aux sides: half, rounded up to even (an odd half would break NV12).
    CHECK( t, aux_side( 1280 ) == 640 );
    CHECK( t, aux_side( 1282 ) == 642 );   // 641 -> 642
    CHECK( t, aux_side( 1279 ) == 640 );   // 639 -> 640
    CHECK( t, aux_side( 2 ) == 2 );
    CHECK( t, aux_side( 6000 ) % 2 == 0 && aux_side( 6002 ) % 2 == 0 );
    // Aux bytes: 16-aligned strides of the aux sides, x2 over NV12 3/2.
    CHECK( t, aux_bytes( 6000, 4000 ) == static_cast<size_t>( 3008 ) * 2000 * 2 );
    CHECK( t, aux_bytes( 1282, 962 ) == static_cast<size_t>( 656 ) * 496 * 2 );
    CHECK( t, aux_bytes( 1282, 962 ) >= static_cast<size_t>( align16( aux_side( 1282 ) ) ) * align16( aux_side( 962 ) ) * 3 / 2 );

    // Even crop of YUV rects.
    CHECK( t, even_down( 721 ) == 720 && even_down( 720 ) == 720 && even_down( 1 ) == 0 );

    // RGB888 tensor rows: whole pixels, >= width, 16-aligned in pixels.
    CHECK( t, rgb888_stride_ok( 640 * 3, 640 ) );
    CHECK( t, rgb888_stride_ok( 128 * 3, 128 ) );
    CHECK( t, rgb888_stride_ok( 656 * 3, 650 ) );    // padded row
    CHECK( t, !rgb888_stride_ok( 650 * 3, 650 ) );   // tight but not 16-aligned
    CHECK( t, !rgb888_stride_ok( 640 * 3 + 1, 640 ) );  // not whole pixels
    CHECK( t, !rgb888_stride_ok( 624 * 3, 640 ) );   // shorter than the width
    CHECK( t, !rgb888_stride_ok( 640 * 3, 0 ) );
    CHECK( t, rgb888_stride_px( 656 * 3, 650 ) == 656 );
    CHECK( t, rgb888_stride_px( 0, 640 ) == 640 );   // unknown = tight

    check_y8_stride_and_bytes( t );
    check_y8_plan_valid_and_errors( t );
    check_y8_plan_boundaries( t );
}
