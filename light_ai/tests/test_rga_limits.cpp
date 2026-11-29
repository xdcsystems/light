// core/rga_limits.hpp: the RK3588 RGA limits shared by RgaResizer,
// SourceChannel, AnalyticsStage and RknnEngine (M-9, M-11).

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

#include "core/rga_limits.hpp"
#include "check.hpp"
#include "suites.hpp"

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
}
