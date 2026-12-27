// SPDX-License-Identifier: MIT
// tests/test_vision_foa_feature_dump.cpp
// Unit & end-to-end tests for tools/vision_foa_feature_dump_lib.hpp (VisionFoaLoop 00d exporter).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "check.hpp"
#include "suites.hpp"
#include "vision_foa_feature_dump_lib.hpp"

namespace
{

using light_ai::tools::bbox_iou;
using light_ai::tools::ClipDumpRecord;
using light_ai::tools::ClipFoaConfig;
using light_ai::tools::ClipFoaSummary;
using light_ai::tools::compute_letterbox_geom;
using light_ai::tools::compute_retina_motion_target;
using light_ai::tools::concat_and_l2_norm;
using light_ai::tools::FeatureDtype;
using light_ai::tools::FeatureLayout;
using light_ai::tools::FeatureMapView;
using light_ai::tools::foa_crop_to_norm_bbox;
using light_ai::tools::format_sample_record_json;
using light_ai::tools::fp16_to_fp32;
using light_ai::tools::kDumpRetinaNeurons;
using light_ai::tools::NormBBox;
using light_ai::tools::nv12_to_rgb888_letterbox;
using light_ai::tools::RetinaMotionTarget;
using light_ai::tools::roi_avg_pool_l2;
using light_ai::tools::run_real_foa_on_y8_sequence;
using light_ai::tools::select_disjoint_bg_bbox;
using light_ai::tools::src_norm_to_letterbox_norm;
using light_ai::tools::yuv420p_to_rgb888_letterbox;

void test_bbox_and_disjoint_bg( TestRun& t )
{
    light_ai::vision::FoaRgaCropPlan plan {};
    plan.full_frame = false;
    plan.crop_roi = LbGeom { 160, 320, 120, 240 };
    const NormBBox b = foa_crop_to_norm_bbox( plan, 640, 480 );
    CHECK( t, std::fabs( b.x - 0.25f ) < 1e-4f );
    CHECK( t, std::fabs( b.y - 0.25f ) < 1e-4f );
    CHECK( t, std::fabs( b.w - 0.50f ) < 1e-4f );
    CHECK( t, std::fabs( b.h - 0.50f ) < 1e-4f );

    NormBBox bg {};
    const NormBBox center_foa { 0.35f, 0.35f, 0.30f, 0.30f };
    CHECK( t, select_disjoint_bg_bbox( center_foa, 42uLL, bg ) );
    CHECK( t, bg.w >= 0.15f && bg.h >= 0.15f );
    CHECK( t, bbox_iou( center_foa, bg ) == 0.0f );

    // Review B1 case 1: large off-center box where fixed 0.40x0.40 corners overlap, but a strip disjoint box fits.
    NormBBox bg_strip {};
    const NormBBox large_foa { 0.05f, 0.05f, 0.60f, 0.60f };
    CHECK( t, select_disjoint_bg_bbox( large_foa, 7uLL, bg_strip ) );
    CHECK( t, bg_strip.w >= 0.15f && bg_strip.h >= 0.15f );
    CHECK( t, bbox_iou( large_foa, bg_strip ) == 0.0f );

    // Review B1 case 2: no-fit boxes (0.80x0.80 centered and full frame) must report false, not overlap.
    NormBBox bg_nofit {};
    CHECK( t, !select_disjoint_bg_bbox( NormBBox { 0.10f, 0.10f, 0.80f, 0.80f }, 13uLL, bg_nofit ) );
    CHECK( t, bg_nofit.w == 0.0f && bg_nofit.h == 0.0f );
    CHECK( t, !select_disjoint_bg_bbox( NormBBox { 0.0f, 0.0f, 1.0f, 1.0f }, 19uLL, bg_nofit ) );
    CHECK( t, bg_nofit.w == 0.0f && bg_nofit.h == 0.0f );

    plan.full_frame = true;
    const NormBBox full = foa_crop_to_norm_bbox( plan, 640, 480 );
    CHECK( t, full.x == 0.0f && full.y == 0.0f && full.w == 1.0f && full.h == 1.0f );

    // 16:9 (1280x720) -> 640x640 letterbox has left=0, w=640, top=140, h=360.
    LbGeom lb169 {};
    CHECK( t, compute_letterbox_geom( 1280, 720, 640, 640, lb169 ).ok() );
    CHECK( t, lb169.left == 0 && lb169.w == 640 && lb169.top == 140 && lb169.h == 360 );
    const NormBBox mapped = src_norm_to_letterbox_norm( NormBBox { 0.0f, 0.0f, 1.0f, 1.0f }, lb169, 640, 640 );
    CHECK( t, std::fabs( mapped.x - 0.0f ) < 1e-4f );
    CHECK( t, std::fabs( mapped.y - ( 140.0f / 640.0f ) ) < 1e-4f );
    CHECK( t, std::fabs( mapped.w - 1.0f ) < 1e-4f );
    CHECK( t, std::fabs( mapped.h - ( 360.0f / 640.0f ) ) < 1e-4f );
}

void test_roi_avg_pool_dtypes_and_layouts( TestRun& t )
{
    // 2 channels, 4x4 spatial map; channel 0 = 3.0 in top-left quadrant, channel 1 = 4.0 in top-left quadrant.
    std::array<float, 32> nchw_f32 {};
    for ( std::size_t y = 0u; y < 2u; ++y )
    {
        for ( std::size_t x = 0u; x < 2u; ++x )
        {
            nchw_f32[( y * 4u ) + x] = 3.0f;
            nchw_f32[16u + ( y * 4u ) + x] = 4.0f;
        }
    }
    FeatureMapView fm_f32 {};
    fm_f32.data = nchw_f32.data();
    fm_f32.data_bytes = nchw_f32.size() * sizeof( float );
    fm_f32.c = 2u;
    fm_f32.h = 4u;
    fm_f32.w = 4u;
    fm_f32.dtype = FeatureDtype::Fp32;
    fm_f32.layout = FeatureLayout::Nchw;

    std::vector<float> out_f32;
    CHECK( t, roi_avg_pool_l2( fm_f32, NormBBox { 0.0f, 0.0f, 0.5f, 0.5f }, out_f32 ).ok() );
    CHECK( t, out_f32.size() == 2u );
    CHECK( t, std::fabs( out_f32[0] - 0.6f ) < 1e-4f );
    CHECK( t, std::fabs( out_f32[1] - 0.8f ) < 1e-4f );

    // Reject undersized FeatureMapView::data_bytes fail-closed.
    FeatureMapView fm_short = fm_f32;
    fm_short.data_bytes = 16u;
    std::vector<float> out_bad;
    CHECK( t, !roi_avg_pool_l2( fm_short, NormBBox { 0.0f, 0.0f, 0.5f, 0.5f }, out_bad ).ok() );
    CHECK( t, out_bad.empty() );

    // Same tensor in NHWC INT8 with zp=10, scale=0.5 -> 3.0 = (16-10)*0.5, 4.0 = (18-10)*0.5.
    std::array<int8_t, 32> nhwc_i8 {};
    nhwc_i8.fill( static_cast<int8_t>( 10 ) );
    for ( std::size_t y = 0u; y < 2u; ++y )
    {
        for ( std::size_t x = 0u; x < 2u; ++x )
        {
            nhwc_i8[( ( y * 4u ) + x ) * 2u] = static_cast<int8_t>( 16 );
            nhwc_i8[( ( y * 4u ) + x ) * 2u + 1u] = static_cast<int8_t>( 18 );
        }
    }
    FeatureMapView fm_i8 {};
    fm_i8.data = nhwc_i8.data();
    fm_i8.data_bytes = nhwc_i8.size();
    fm_i8.c = 2u;
    fm_i8.h = 4u;
    fm_i8.w = 4u;
    fm_i8.dtype = FeatureDtype::Int8;
    fm_i8.layout = FeatureLayout::Nhwc;
    fm_i8.zp = 10;
    fm_i8.scale = 0.5f;

    std::vector<float> out_i8;
    CHECK( t, roi_avg_pool_l2( fm_i8, NormBBox { 0.0f, 0.0f, 0.5f, 0.5f }, out_i8 ).ok() );
    CHECK( t, std::fabs( out_i8[0] - 0.6f ) < 1e-4f );
    CHECK( t, std::fabs( out_i8[1] - 0.8f ) < 1e-4f );

    // End-to-end FP16 NCHW pooling: 0x4200 = 3.0f, 0x4400 = 4.0f.
    std::array<uint16_t, 32> nchw_f16 {};
    for ( std::size_t y = 0u; y < 2u; ++y )
    {
        for ( std::size_t x = 0u; x < 2u; ++x )
        {
            nchw_f16[( y * 4u ) + x] = 0x4200u;
            nchw_f16[16u + ( y * 4u ) + x] = 0x4400u;
        }
    }
    FeatureMapView fm_f16 {};
    fm_f16.data = nchw_f16.data();
    fm_f16.data_bytes = nchw_f16.size() * sizeof( uint16_t );
    fm_f16.c = 2u;
    fm_f16.h = 4u;
    fm_f16.w = 4u;
    fm_f16.dtype = FeatureDtype::Fp16;
    fm_f16.layout = FeatureLayout::Nchw;
    std::vector<float> out_f16;
    CHECK( t, roi_avg_pool_l2( fm_f16, NormBBox { 0.0f, 0.0f, 0.5f, 0.5f }, out_f16 ).ok() );
    CHECK( t, std::fabs( out_f16[0] - 0.6f ) < 1e-4f );
    CHECK( t, std::fabs( out_f16[1] - 0.8f ) < 1e-4f );

    // FP16 scalar sanity: 0x3C00 = 1.0f, 0x4200 = 3.0f, 0xC000 = -2.0f.
    CHECK( t, std::fabs( fp16_to_fp32( 0x3C00u ) - 1.0f ) < 1e-6f );
    CHECK( t, std::fabs( fp16_to_fp32( 0x4200u ) - 3.0f ) < 1e-6f );
    CHECK( t, std::fabs( fp16_to_fp32( 0xC000u ) + 2.0f ) < 1e-6f );

    std::vector<float> cat;
    CHECK( t, concat_and_l2_norm( out_f32, out_i8, cat ).ok() );
    CHECK( t, cat.size() == 4u );
    double n2 = 0.0;
    for ( const float v : cat )
        n2 += static_cast<double>( v ) * static_cast<double>( v );
    CHECK( t, std::fabs( n2 - 1.0 ) < 1e-4 );
}

void test_real_foa_on_moving_and_dark_y8_clips( TestRun& t )
{
    const int w = 320;
    const int h = 240;
    const std::size_t frame_bytes = static_cast<std::size_t>( w ) * static_cast<std::size_t>( h );

    // 1. Moving bright square across a lit gray background -> FoaController tracks non-full crop.
    std::vector<std::vector<uint8_t>> moving_frames;
    for ( int f = 0; f < 24; ++f )
    {
        std::vector<uint8_t> y8( frame_bytes, static_cast<uint8_t>( 90u ) );
        const int bx = 40 + ( f * 6 );
        const int by = 60 + ( f * 2 );
        for ( int r = by; r < std::min( h, by + 48 ); ++r )
        {
            for ( int c = bx; c < std::min( w, bx + 48 ); ++c )
                y8[( static_cast<std::size_t>( r ) * static_cast<std::size_t>( w ) ) + static_cast<std::size_t>( c )] = 240u;
        }
        moving_frames.push_back( std::move( y8 ) );
    }

    ClipFoaConfig cfg {};
    cfg.src_w = w;
    cfg.src_h = h;
    cfg.fps = 30.0f;
    ClipFoaSummary sum {};
    CHECK( t, run_real_foa_on_y8_sequence( moving_frames, cfg, sum ).ok() );
    CHECK( t, sum.keyframe_idx == 12u );
    CHECK( t, sum.total_frames == 24u );
    CHECK( t, sum.frames_processed == 13u );
    CHECK( t, sum.foa_bbox_area > 0.0f );
    CHECK( t, sum.valid_motion_frames >= 2u );
    CHECK( t, !sum.foa_fallback_full );
    CHECK( t, sum.foa_bbox.w < 0.99f && sum.foa_bbox.h < 0.99f );
    // When FOA crop still covers >85% of the frame, no >=0.15 disjoint BG fits: must report honestly (no overlap).
    CHECK( t, sum.bg_disjoint ? ( bbox_iou( sum.foa_bbox, sum.bg_random_bbox ) == 0.0f && sum.bg_bbox_area > 0.0f )
                              : ( sum.bg_bbox_area == 0.0f && sum.bg_foa_iou == 0.0f ) );

    // 1b. Longer moving clip (60 frames, keyframe_idx=30) so FoaController tightens crop and a >=0.15 disjoint BG fits.
    std::vector<std::vector<uint8_t>> tight_frames;
    tight_frames.reserve( 60u );
    for ( int f = 0; f < 60; ++f )
    {
        std::vector<uint8_t> y8( frame_bytes, static_cast<uint8_t>( 90u ) );
        const int bx = 20 + ( ( f * 4 ) % 180 );
        const int by = 30 + ( ( f * 2 ) % 100 );
        for ( int r = by; r < std::min( h, by + 24 ); ++r )
        {
            for ( int c = bx; c < std::min( w, bx + 24 ); ++c )
                y8[( static_cast<std::size_t>( r ) * static_cast<std::size_t>( w ) ) + static_cast<std::size_t>( c )] = 240u;
        }
        tight_frames.push_back( std::move( y8 ) );
    }
    ClipFoaSummary tight_sum {};
    CHECK( t, run_real_foa_on_y8_sequence( tight_frames, cfg, tight_sum ).ok() );
    CHECK( t, !tight_sum.foa_fallback_full );
    CHECK( t, tight_sum.bg_disjoint );
    CHECK( t, tight_sum.bg_bbox_area >= 0.022f );
    CHECK( t, tight_sum.bg_foa_iou == 0.0f );
    CHECK( t, bbox_iou( tight_sum.foa_bbox, tight_sum.bg_random_bbox ) == 0.0f );

    // 2. Pitch-dark static clip -> FoaController falls back to full frame and reports no disjoint BG.
    const std::vector<std::vector<uint8_t>> dark_frames( 8u, std::vector<uint8_t>( frame_bytes, 2u ) );
    ClipFoaSummary dark_sum {};
    CHECK( t, run_real_foa_on_y8_sequence( dark_frames, cfg, dark_sum ).ok() );
    CHECK( t, dark_sum.foa_fallback_full );
    CHECK( t, !dark_sum.bg_disjoint );
    CHECK( t, dark_sum.bg_bbox_area == 0.0f );
    CHECK( t, dark_sum.foa_bbox.w == 1.0f && dark_sum.foa_bbox.h == 1.0f );

    // 3. Review NB4 / Gate 2: well-lit static clip (luma 140 > dark threshold, >500ms timeout) -> full-frame fallback.
    const std::vector<std::vector<uint8_t>> lit_static( 40u, std::vector<uint8_t>( frame_bytes, 140u ) );
    ClipFoaSummary lit_sum {};
    CHECK( t, run_real_foa_on_y8_sequence( lit_static, cfg, lit_sum ).ok() );
    CHECK( t, lit_sum.valid_motion_frames == 0u );
    CHECK( t, lit_sum.foa_fallback_full );
    CHECK( t, !lit_sum.bg_disjoint );

    // 4. Review NB4 / Gate 2: motion early in clip, then static for >500ms before keyframe_idx -> full-frame fallback.
    std::vector<std::vector<uint8_t>> stop_frames;
    stop_frames.reserve( 60u );
    for ( int f = 0; f < 60; ++f )
    {
        std::vector<uint8_t> y8( frame_bytes, static_cast<uint8_t>( 110u ) );
        const int step = std::min( f, 7 );
        const int bx = 40 + ( step * 10 );
        const int by = 60 + ( step * 3 );
        for ( int r = by; r < std::min( h, by + 48 ); ++r )
        {
            for ( int c = bx; c < std::min( w, bx + 48 ); ++c )
                y8[( static_cast<std::size_t>( r ) * static_cast<std::size_t>( w ) ) + static_cast<std::size_t>( c )] = 240u;
        }
        stop_frames.push_back( std::move( y8 ) );
    }
    ClipFoaSummary stop_sum {};
    CHECK( t, run_real_foa_on_y8_sequence( stop_frames, cfg, stop_sum ).ok() );
    CHECK( t, stop_sum.valid_motion_frames >= 2u );
    CHECK( t, stop_sum.foa_fallback_full );
    CHECK( t, !stop_sum.bg_disjoint );
}

void test_yuv_letterbox_and_json_format( TestRun& t )
{
    const int sw = 16;
    const int sh = 8;
    const std::vector<uint8_t> y( static_cast<std::size_t>( sw * sh ), 200u );
    const std::vector<uint8_t> u( static_cast<std::size_t>( ( sw / 2 ) * ( sh / 2 ) ), 128u );
    const std::vector<uint8_t> v( static_cast<std::size_t>( ( sw / 2 ) * ( sh / 2 ) ), 128u );
    const std::vector<uint8_t> uv( static_cast<std::size_t>( sw * ( sh / 2 ) ), 128u );

    std::vector<uint8_t> rgb1;
    LbGeom lb1 {};
    CHECK( t, yuv420p_to_rgb888_letterbox( y.data(), sw, u.data(), sw / 2, v.data(), sw / 2, sw, sh, 16, 16, rgb1, lb1 ).ok() );
    CHECK( t, lb1.w == 16 && lb1.h == 8 && lb1.left == 0 && lb1.top == 4 );
    CHECK( t, rgb1[0] == 114u );  // Top letterbox pad

    std::vector<uint8_t> rgb2;
    LbGeom lb2 {};
    CHECK( t, nv12_to_rgb888_letterbox( y.data(), sw, uv.data(), sw, sw, sh, 16, 16, rgb2, lb2 ).ok() );
    CHECK( t, rgb1 == rgb2 );

    // Reject negative / undersized strides fail-closed.
    std::vector<uint8_t> rgb_bad;
    LbGeom lb_bad {};
    CHECK( t, !yuv420p_to_rgb888_letterbox( y.data(), -sw, u.data(), sw / 2, v.data(), sw / 2, sw, sh, 16, 16, rgb_bad, lb_bad ).ok() );
    CHECK( t, !nv12_to_rgb888_letterbox( y.data(), sw, uv.data(), sw - 2, sw, sh, 16, 16, rgb_bad, lb_bad ).ok() );

    ClipDumpRecord rec {};
    rec.sample_id = "s_001";
    rec.object_id = "cup_a";
    rec.clip_id = "clip_01";
    rec.source_path = "/tmp/synthetic_clip_01.y8";
    rec.keyframe_idx = 12u;
    rec.source_sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    rec.num_frames = 24u;
    rec.foa_fallback_full = false;
    rec.bg_disjoint = true;
    rec.bg_foa_iou = 0.0f;
    rec.foa_bbox = NormBBox { 0.2f, 0.3f, 0.4f, 0.4f };
    rec.bg_random_bbox = NormBBox { 0.02f, 0.02f, 0.18f, 0.25f };
    rec.foa_bbox_area = 0.16f;
    rec.bg_bbox_area = 0.045f;
    rec.p4_vec_foa = { 0.6f, 0.8f };
    rec.p4_vec_bg = { 0.8f, 0.6f };
    std::string js;
    CHECK( t, format_sample_record_json( rec, js ).ok() );
    CHECK( t, js.find( "\"sample_id\":\"s_001\"" ) != std::string::npos );
    CHECK( t, js.find( "\"source_path\":\"/tmp/synthetic_clip_01.y8\"" ) != std::string::npos );
    CHECK( t, js.find( "\"keyframe_idx\":12" ) != std::string::npos );
    CHECK( t, js.find( "\"source_sha256\":\"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\"" ) !=
                  std::string::npos );
    CHECK( t, js.find( "\"p4_vec_foa\":[0.600000,0.800000]" ) != std::string::npos );
    CHECK( t, js.find( "\"foa_fallback_full\":false" ) != std::string::npos );
    CHECK( t, js.find( "\"bg_disjoint\":true" ) != std::string::npos );
    CHECK( t, js.find( "\"foa_bbox_area\":0.16000" ) != std::string::npos );
    CHECK( t, js.find( "\"bg_bbox_area\":0.04500" ) != std::string::npos );
    CHECK( t, js.find( "\"p4p5_vec_foa\":null" ) != std::string::npos );

    // Review B1: when no disjoint BG box fits, JSON explicitly exports bg_disjoint=false and null bg fields.
    ClipDumpRecord no_bg_rec = rec;
    no_bg_rec.bg_disjoint = false;
    no_bg_rec.p4_vec_bg.clear();
    std::string no_bg_js;
    CHECK( t, format_sample_record_json( no_bg_rec, no_bg_js ).ok() );
    CHECK( t, no_bg_js.find( "\"bg_disjoint\":false" ) != std::string::npos );
    CHECK( t, no_bg_js.find( "\"bg_random_bbox\":null" ) != std::string::npos );
    CHECK( t, no_bg_js.find( "\"p4_vec_bg\":null" ) != std::string::npos );

    // Reject missing or malformed provenance fail-closed.
    ClipDumpRecord bad_rec = rec;
    bad_rec.source_sha256 = "not_a_sha256";
    CHECK( t, !format_sample_record_json( bad_rec, js ).ok() );
    bad_rec.source_sha256 = rec.source_sha256;
    bad_rec.source_path.clear();
    CHECK( t, !format_sample_record_json( bad_rec, js ).ok() );

    std::array<float, kDumpRetinaNeurons> cur {};
    cur[20u] = 2.0f;
    const RetinaMotionTarget mt = compute_retina_motion_target( cur.data(), kDumpRetinaNeurons );
    CHECK( t, mt.valid && mt.confidence > 0.35f );
}


void test_causal_keyframe_alignment_and_short_clip( TestRun& t )
{
    const int w = 160;
    const int h = 120;
    const std::size_t frame_bytes = static_cast<std::size_t>( w ) * static_cast<std::size_t>( h );
    const auto make_square_frame = [&]( const int x0, const int y0, const int sz )
    {
        std::vector<uint8_t> frame( frame_bytes, 24u );
        for ( int y = std::max( 0, y0 ); y < std::min( h, y0 + sz ); ++y )
        {
            for ( int x = std::max( 0, x0 ); x < std::min( w, x0 + sz ); ++x )
                frame[( static_cast<std::size_t>( y ) * static_cast<std::size_t>( w ) ) +
                      static_cast<std::size_t>( x )] = 235u;
        }
        return frame;
    };

    ClipFoaConfig cfg {};
    cfg.src_w = w;
    cfg.src_h = h;
    cfg.fps = 30.0f;

    // Entry 115 Test 1: Moving square crosses the entire frame left -> right over 24 frames.
    // At keyframe_idx = 12, the square is near center (x ~ 0.45..0.55), NOT at the far right edge (frame 23).
    std::vector<std::vector<uint8_t>> sweep_frames;
    sweep_frames.reserve( 24u );
    for ( int f = 0; f < 24; ++f )
    {
        const int x0 = 6 + ( f * 5 );  // f=12 -> x0=66..90 (center ~0.49); f=23 -> x0=121..145 (center ~0.83)
        sweep_frames.push_back( make_square_frame( x0, 48, 24 ) );
    }
    const uint32_t kf = light_ai::tools::select_keyframe_index( sweep_frames.size() );
    CHECK( t, kf == 12u );
    ClipFoaSummary sweep_sum {};
    CHECK( t, run_real_foa_on_y8_sequence( sweep_frames, cfg, kf, sweep_sum ).ok() );
    CHECK( t, !sweep_sum.foa_fallback_full );
    const float kf_sq_cx = ( 66.0f + 12.0f ) / static_cast<float>( w );
    const float kf_sq_cy = ( 48.0f + 12.0f ) / static_cast<float>( h );
    CHECK( t, sweep_sum.foa_bbox.x <= kf_sq_cx && ( sweep_sum.foa_bbox.x + sweep_sum.foa_bbox.w ) >= kf_sq_cx );
    CHECK( t, sweep_sum.foa_bbox.y <= kf_sq_cy && ( sweep_sum.foa_bbox.y + sweep_sum.foa_bbox.h ) >= kf_sq_cy );
    const float box_cx = sweep_sum.foa_bbox.x + ( 0.5f * sweep_sum.foa_bbox.w );
    CHECK( t, box_cx < 0.70f );  // On v2 this drifted to the far-right end of the clip.

    // Entry 115 Test 2: Short clip (< max_frames / 2, e.g. 6 frames when max_frames = 30) picks its own middle (3),
    // NOT frame 0 where no motion exists yet.
    CHECK( t, light_ai::tools::select_keyframe_index( 6u ) == 3u );
    std::vector<std::vector<uint8_t>> short_clip;
    short_clip.reserve( 6u );
    for ( int f = 0; f < 6; ++f )
        short_clip.push_back( make_square_frame( 20 + ( f * 12 ), 44, 24 ) );
    ClipFoaSummary short_sum {};
    CHECK( t, run_real_foa_on_y8_sequence( short_clip, cfg, light_ai::tools::select_keyframe_index( short_clip.size() ), short_sum ).ok() );
    CHECK( t, short_sum.keyframe_idx == 3u );
    CHECK( t, short_sum.frames_processed == 4u );
    CHECK( t, !short_sum.foa_fallback_full );

    // Entry 115 Test 3: Causality — mutating frames strictly after keyframe_idx must NOT change bbox or fallback.
    std::vector<std::vector<uint8_t>> mutated = sweep_frames;
    for ( std::size_t f = static_cast<std::size_t>( kf ) + 1u; f < mutated.size(); ++f )
        mutated[f] = make_square_frame( ( ( f % 2u ) == 0u ) ? 2 : 130, ( ( f % 2u ) == 0u ) ? 2 : 90, 28 );
    ClipFoaSummary mut_sum {};
    CHECK( t, run_real_foa_on_y8_sequence( mutated, cfg, kf, mut_sum ).ok() );
    CHECK( t, mut_sum.foa_fallback_full == sweep_sum.foa_fallback_full );
    CHECK( t, std::fabs( mut_sum.foa_bbox.x - sweep_sum.foa_bbox.x ) < 1e-6f );
    CHECK( t, std::fabs( mut_sum.foa_bbox.y - sweep_sum.foa_bbox.y ) < 1e-6f );
    CHECK( t, std::fabs( mut_sum.foa_bbox.w - sweep_sum.foa_bbox.w ) < 1e-6f );
    CHECK( t, std::fabs( mut_sum.foa_bbox.h - sweep_sum.foa_bbox.h ) < 1e-6f );
    CHECK( t, std::fabs( mut_sum.bg_random_bbox.x - sweep_sum.bg_random_bbox.x ) < 1e-6f );
    CHECK( t, std::fabs( mut_sum.bg_random_bbox.y - sweep_sum.bg_random_bbox.y ) < 1e-6f );
}

}  // namespace

void test_vision_foa_feature_dump( TestRun& t )
{
    test_bbox_and_disjoint_bg( t );
    test_roi_avg_pool_dtypes_and_layouts( t );
    test_real_foa_on_moving_and_dark_y8_clips( t );
    test_yuv_letterbox_and_json_format( t );
    test_causal_keyframe_alignment_and_short_clip( t );
}
