// SPDX-License-Identifier: MIT
// tools/vision_foa_feature_dump_lib.hpp
// Pure C++17 VisionFoaLoop (FoaController + RetinaTemporalDiff) feature & bbox extractor for 00d.
// Zero edits to production src/ or include/; zero SDK deps in this header so x86_64 tests run natively.

#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/retina_temporal_diff.hpp"
#include "biocore/retina_y8.hpp"
#include "core/detection.hpp"
#include "core/geometry.hpp"
#include "core/sha256.hpp"
#include "core/status.hpp"
#include "vision/vision_foa_loop.hpp"

namespace light_ai::tools
{

constexpr uint32_t kDumpRetinaNeurons = 208u;       // Exclude BG motor slice [208, 256)
constexpr uint32_t kDumpRetinaGridY = 13u;          // 208 / 16 = 13 rows
// Frozen Experiment D tool-only motion-target constants (not yet in production src/app/pipeline.cpp;
// see docs/sight_00d_manifest_spec.md Section 5).
constexpr float kDumpMotionActiveFloorNa = 0.12f;
constexpr float kDumpMotionScaleMult = 1.4f;
constexpr float kDumpMotionScaleMin = 0.25f;
constexpr float kDumpMotionScaleMax = 1.0f;
constexpr float kDumpMotionConfBase = 0.35f;
constexpr float kDumpMotionConfSlope = 0.65f;
constexpr float kDumpDefaultFps = 30.0f;

// Unified keyframe rule for both decoded video and Y8 sequences: middle of actually decoded frames.
inline uint32_t select_keyframe_index( const std::size_t decoded_frames ) noexcept
{
    return ( decoded_frames == 0u ) ? 0u : static_cast<uint32_t>( decoded_frames / 2u );
}
constexpr uint8_t kDumpLetterboxPad = 114u;
constexpr float kDumpMinBgBoxSide = 0.15f;
constexpr float kDumpMaxBgBoxSide = 0.40f;
constexpr float kDumpBgMargin = 0.02f;

enum class FeatureDtype : uint8_t
{
    Fp32 = 0u,
    Fp16 = 1u,
    Int8 = 2u
};

enum class FeatureLayout : uint8_t
{
    Nchw = 0u,
    Nhwc = 1u
};

struct NormBBox
{
    float x = 0.0f;
    float y = 0.0f;
    float w = 1.0f;
    float h = 1.0f;
};

struct FeatureMapView
{
    const void* data = nullptr;
    std::size_t data_bytes = 0u;
    uint32_t c = 0u;
    uint32_t h = 0u;
    uint32_t w = 0u;
    FeatureDtype dtype = FeatureDtype::Fp32;
    FeatureLayout layout = FeatureLayout::Nchw;
    int32_t zp = 0;
    float scale = 1.0f;
};

struct RetinaMotionTarget
{
    vision::FoaPose pose {};
    bool valid = false;
    float confidence = 0.0f;
    float salience = 0.0f;
    float peak_na = 0.0f;
};

struct ClipFoaConfig
{
    int src_w = 640;
    int src_h = 480;
    int dst_w = 224;
    int dst_h = 224;
    float fps = kDumpDefaultFps;
    uint64_t bg_seed = 0x51C0000D12345678uLL;
};

struct ClipFoaSummary
{
    NormBBox foa_bbox {};
    NormBBox bg_random_bbox {};
    float foa_bbox_area = 1.0f;
    float bg_bbox_area = 0.0f;
    uint32_t keyframe_idx = 0u;
    uint32_t total_frames = 0u;
    uint32_t frames_processed = 0u;
    uint32_t valid_motion_frames = 0u;
    uint32_t fallback_frames = 0u;
    uint64_t saccade_count = 0uLL;
    uint64_t cd_count = 0uLL;
    bool foa_fallback_full = true;
    bool bg_disjoint = false;
    float bg_foa_iou = 0.0f;
};

struct DumpDetection
{
    int cls = -1;
    float conf = 0.0f;
    float cx = 0.5f;
    float cy = 0.5f;
};

struct ClipDumpRecord
{
    std::string sample_id {};
    std::string object_id {};
    std::string group = "coco";
    std::string split = "eval";
    std::string clip_id {};
    std::string session_id {};
    std::string source_path {};
    uint32_t keyframe_idx = 0u;
    std::string source_sha256 {};
    std::string pair_id {};
    std::string view_tag = "center";
    uint32_t num_frames = 0u;
    float fps = kDumpDefaultFps;
    int coco_cls = -1;
    bool foa_fallback_full = true;
    bool bg_disjoint = false;
    float bg_foa_iou = 0.0f;
    NormBBox foa_bbox {};
    NormBBox bg_random_bbox {};
    float foa_bbox_area = 1.0f;
    float bg_bbox_area = 0.0f;
    std::vector<DumpDetection> detections {};
    std::vector<float> p4_vec_foa {};
    std::vector<float> p4_vec_bg {};
    std::vector<float> p4p5_vec_foa {};
    std::vector<float> p4p5_vec_bg {};
};

inline NormBBox clamp_norm_bbox( const NormBBox& in ) noexcept
{
    const float x = std::clamp( std::isfinite( in.x ) ? in.x : 0.0f, 0.0f, 1.0f );
    const float y = std::clamp( std::isfinite( in.y ) ? in.y : 0.0f, 0.0f, 1.0f );
    const float w = std::clamp( std::isfinite( in.w ) ? in.w : 0.0f, 0.0f, 1.0f - x );
    const float h = std::clamp( std::isfinite( in.h ) ? in.h : 0.0f, 0.0f, 1.0f - y );
    return NormBBox { x, y, w, h };
}

inline float bbox_iou( const NormBBox& a, const NormBBox& b ) noexcept
{
    const float x1 = std::max( a.x, b.x );
    const float y1 = std::max( a.y, b.y );
    const float x2 = std::min( a.x + a.w, b.x + b.w );
    const float y2 = std::min( a.y + a.h, b.y + b.h );
    const float iw = std::max( 0.0f, x2 - x1 );
    const float ih = std::max( 0.0f, y2 - y1 );
    const float inter = iw * ih;
    const float denom = ( a.w * a.h ) + ( b.w * b.h ) - inter;
    return ( denom > 1e-7f ) ? ( inter / denom ) : 0.0f;
}

inline NormBBox foa_crop_to_norm_bbox( const vision::FoaRgaCropPlan& plan,
                                       const int src_w,
                                       const int src_h ) noexcept
{
    if ( src_w <= 0 || src_h <= 0 || plan.full_frame || plan.crop_roi.w <= 0 || plan.crop_roi.h <= 0 )
        return NormBBox { 0.0f, 0.0f, 1.0f, 1.0f };
    const float fw = static_cast<float>( src_w );
    const float fh = static_cast<float>( src_h );
    const NormBBox raw {
        static_cast<float>( plan.crop_roi.left ) / fw,
        static_cast<float>( plan.crop_roi.top ) / fh,
        static_cast<float>( plan.crop_roi.w ) / fw,
        static_cast<float>( plan.crop_roi.h ) / fh,
    };
    return clamp_norm_bbox( raw );
}

inline bool bboxes_strictly_disjoint( const NormBBox& a, const NormBBox& b ) noexcept
{
    const bool sep_x = ( ( a.x + a.w ) <= b.x ) || ( ( b.x + b.w ) <= a.x );
    const bool sep_y = ( ( a.y + a.h ) <= b.y ) || ( ( b.y + b.h ) <= a.y );
    return sep_x || sep_y;
}

inline NormBBox make_strip_candidate( const float x_min,
                                      const float x_max,
                                      const float y_min,
                                      const float y_max,
                                      const float pref_w,
                                      const float pref_h,
                                      const bool prefer_far_x,
                                      const bool prefer_far_y ) noexcept
{
    const float avail_w = std::max( 0.0f, x_max - x_min );
    const float avail_h = std::max( 0.0f, y_max - y_min );
    if ( avail_w < kDumpMinBgBoxSide || avail_h < kDumpMinBgBoxSide )
        return NormBBox { 0.0f, 0.0f, 0.0f, 0.0f };
    const float w = std::min( pref_w, avail_w );
    const float h = std::min( pref_h, avail_h );
    const float pad_x = std::min( kDumpBgMargin, std::max( 0.0f, avail_w - w ) );
    const float pad_y = std::min( kDumpBgMargin, std::max( 0.0f, avail_h - h ) );
    const float x = prefer_far_x ? std::max( x_min, x_max - w - pad_x ) : std::min( x_max - w, x_min + pad_x );
    const float y = prefer_far_y ? std::max( y_min, y_max - h - pad_y ) : std::min( y_max - h, y_min + pad_y );
    float safe_w = std::min( w, std::max( 0.0f, x_max - x ) );
    float safe_h = std::min( h, std::max( 0.0f, y_max - y ) );
    if ( ( x + safe_w ) > x_max )
        safe_w = std::nextafter( safe_w, 0.0f );
    if ( ( y + safe_h ) > y_max )
        safe_h = std::nextafter( safe_h, 0.0f );
    return NormBBox { x, y, std::max( 0.0f, safe_w ), std::max( 0.0f, safe_h ) };
}

inline bool select_disjoint_bg_bbox( const NormBBox& foa_in, const uint64_t seed, NormBBox& out_bg ) noexcept
{
    const NormBBox foa = clamp_norm_bbox( foa_in );
    const float bw = std::clamp( foa.w, kDumpMinBgBoxSide, kDumpMaxBgBoxSide );
    const float bh = std::clamp( foa.h, kDumpMinBgBoxSide, kDumpMaxBgBoxSide );
    const bool far_x = ( ( seed & 1uLL ) != 0uLL );
    const bool far_y = ( ( seed & 2uLL ) != 0uLL );
    const float foa_x2 = std::min( 1.0f, foa.x + foa.w );
    const float foa_y2 = std::min( 1.0f, foa.y + foa.h );

    const std::array<NormBBox, 8> candidates { {
        NormBBox { kDumpBgMargin, kDumpBgMargin, bw, bh },
        NormBBox { std::max( 0.0f, ( 1.0f - kDumpBgMargin ) - bw ), kDumpBgMargin, bw, bh },
        NormBBox { kDumpBgMargin, std::max( 0.0f, ( 1.0f - kDumpBgMargin ) - bh ), bw, bh },
        NormBBox { std::max( 0.0f, ( 1.0f - kDumpBgMargin ) - bw ),
                   std::max( 0.0f, ( 1.0f - kDumpBgMargin ) - bh ), bw, bh },
        make_strip_candidate( 0.0f, foa.x, 0.0f, 1.0f, bw, bh, false, far_y ),
        make_strip_candidate( foa_x2, 1.0f, 0.0f, 1.0f, bw, bh, true, far_y ),
        make_strip_candidate( 0.0f, 1.0f, 0.0f, foa.y, bw, bh, far_x, false ),
        make_strip_candidate( 0.0f, 1.0f, foa_y2, 1.0f, bw, bh, far_x, true ),
    } };

    const std::size_t start = static_cast<std::size_t>( seed % candidates.size() );
    bool found = false;
    float best_area = -1.0f;
    NormBBox best { 0.0f, 0.0f, 0.0f, 0.0f };
    for ( std::size_t k = 0u; k < candidates.size(); ++k )
    {
        const NormBBox cand = candidates[( start + k ) % candidates.size()];
        const bool size_ok = ( cand.w >= ( kDumpMinBgBoxSide - 1e-5f ) ) && ( cand.h >= ( kDumpMinBgBoxSide - 1e-5f ) );
        const bool in_bounds = ( cand.x >= 0.0f ) && ( cand.y >= 0.0f ) &&
                               ( ( cand.x + cand.w ) <= 1.00001f ) && ( ( cand.y + cand.h ) <= 1.00001f );
        if ( !size_ok || !in_bounds || !bboxes_strictly_disjoint( foa, cand ) || bbox_iou( foa, cand ) > 0.0f )
            continue;
        const float area = cand.w * cand.h;
        if ( !found || ( area > ( best_area + 1e-5f ) ) )
        {
            found = true;
            best_area = area;
            best = cand;
        }
    }
    out_bg = found ? best : NormBBox { 0.0f, 0.0f, 0.0f, 0.0f };
    return found;
}

inline RetinaMotionTarget compute_retina_motion_target( const float* const currents_na,
                                                        const uint32_t active_neurons ) noexcept
{
    RetinaMotionTarget out {};
    if ( currents_na == nullptr || active_neurons == 0u )
        return out;
    const uint32_t n = std::min<uint32_t>( active_neurons, kDumpRetinaNeurons );
    double sum_w = 0.0;
    double sum_x = 0.0;
    double sum_y = 0.0;
    float min_x = 1.0f;
    float max_x = 0.0f;
    float min_y = 1.0f;
    float max_y = 0.0f;
    uint32_t active_cnt = 0u;

    for ( uint32_t i = 0u; i < n; ++i )
    {
        const float val = std::isfinite( currents_na[i] ) ? std::max( 0.0f, currents_na[i] ) : 0.0f;
        out.peak_na = std::max( out.peak_na, val );
        if ( val < kDumpMotionActiveFloorNa )
            continue;
        const float gx = ( static_cast<float>( i % biocore::kRetinaGridX ) + 0.5f ) /
                         static_cast<float>( biocore::kRetinaGridX );
        const uint32_t grid_row = i / biocore::kRetinaGridX;
        const float gy = ( static_cast<float>( grid_row ) + 0.5f ) /
                         static_cast<float>( kDumpRetinaGridY );
        sum_w += static_cast<double>( val );
        sum_x += static_cast<double>( val ) * static_cast<double>( gx );
        sum_y += static_cast<double>( val ) * static_cast<double>( gy );
        min_x = std::min( min_x, gx );
        max_x = std::max( max_x, gx );
        min_y = std::min( min_y, gy );
        max_y = std::max( max_y, gy );
        ++active_cnt;
    }

    if ( active_cnt == 0u || sum_w <= 1e-6 )
        return out;

    const float span_x = ( max_x - min_x ) + ( 1.0f / static_cast<float>( biocore::kRetinaGridX ) );
    const float span_y = ( max_y - min_y ) + ( 1.0f / static_cast<float>( kDumpRetinaGridY ) );
    out.pose.cx = std::clamp( static_cast<float>( sum_x / sum_w ), 0.0f, 1.0f );
    out.pose.cy = std::clamp( static_cast<float>( sum_y / sum_w ), 0.0f, 1.0f );
    out.pose.scale = std::clamp( std::max( span_x, span_y ) * kDumpMotionScaleMult,
                                 kDumpMotionScaleMin, kDumpMotionScaleMax );
    out.salience = std::clamp( out.peak_na / biocore::kRetinaMaxCurrentNa, 0.0f, 1.0f );
    out.confidence = std::clamp( kDumpMotionConfBase + ( kDumpMotionConfSlope * out.salience ), 0.0f, 1.0f );
    out.valid = true;
    return out;
}

inline float fp16_to_fp32( const uint16_t bits ) noexcept
{
    const uint32_t sign = ( static_cast<uint32_t>( bits ) & 0x8000u ) << 16u;
    const uint32_t exp = ( static_cast<uint32_t>( bits ) >> 10u ) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>( bits ) & 0x03FFu;
    uint32_t out_bits = 0u;
    if ( exp == 0u )
    {
        if ( mant == 0u )
        {
            out_bits = sign;
        }
        else
        {
            const float v = static_cast<float>( mant ) * 5.960464477539063e-8f;
            return ( sign != 0u ) ? -v : v;
        }
    }
    if ( exp == 31u )
        out_bits = sign | 0x7F800000u | ( mant << 13u );
    if ( exp > 0u && exp < 31u )
        out_bits = sign | ( ( exp + 112u ) << 23u ) | ( mant << 13u );
    float f = 0.0f;
    std::memcpy( &f, &out_bits, sizeof( f ) );
    return f;
}

inline std::size_t feature_dtype_bytes( const FeatureDtype dtype ) noexcept
{
    switch ( dtype )
    {
        case FeatureDtype::Fp32:
            return sizeof( float );
        case FeatureDtype::Fp16:
            return sizeof( uint16_t );
        case FeatureDtype::Int8:
            return sizeof( int8_t );
    }
    return 0u;
}

inline bool checked_feature_bytes( const uint32_t c,
                                   const uint32_t h,
                                   const uint32_t w,
                                   const std::size_t elem_bytes,
                                   std::size_t& total_bytes ) noexcept
{
    if ( c == 0u || h == 0u || w == 0u || elem_bytes == 0u )
        return false;
    const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
    const std::size_t cs = static_cast<std::size_t>( c );
    const std::size_t hs = static_cast<std::size_t>( h );
    const std::size_t ws = static_cast<std::size_t>( w );
    if ( cs > max_sz / hs )
        return false;
    const std::size_t ch = cs * hs;
    if ( ch > max_sz / ws )
        return false;
    const std::size_t chw = ch * ws;
    if ( chw > max_sz / elem_bytes )
        return false;
    total_bytes = chw * elem_bytes;
    return true;
}

inline float read_feature_elem( const FeatureMapView& fm, const std::size_t idx ) noexcept
{
    const auto* const bytes = static_cast<const uint8_t*>( fm.data );
    switch ( fm.dtype )
    {
        case FeatureDtype::Fp32:
        {
            float v = 0.0f;
            std::memcpy( &v, bytes + ( idx * sizeof( float ) ), sizeof( float ) );
            return v;
        }
        case FeatureDtype::Fp16:
        {
            uint16_t bits = 0u;
            std::memcpy( &bits, bytes + ( idx * sizeof( uint16_t ) ), sizeof( uint16_t ) );
            return fp16_to_fp32( bits );
        }
        case FeatureDtype::Int8:
        {
            uint8_t raw_u = 0u;
            std::memcpy( &raw_u, bytes + idx, sizeof( uint8_t ) );
            const int32_t q =
                ( raw_u >= 128u ) ? ( static_cast<int32_t>( raw_u ) - 256 ) : static_cast<int32_t>( raw_u );
            return static_cast<float>( q - fm.zp ) * fm.scale;
        }
    }
    return 0.0f;
}

inline void l2_normalize_vec( std::vector<float>& vec ) noexcept
{
    double norm2 = 0.0;
    for ( const float v : vec )
        norm2 += static_cast<double>( v ) * static_cast<double>( v );
    const double norm = std::sqrt( norm2 );
    if ( norm <= 1e-12 || !std::isfinite( norm ) )
        return;
    const float inv = static_cast<float>( 1.0 / norm );
    for ( float& v : vec )
        v *= inv;
}

inline Status roi_avg_pool_l2( const FeatureMapView& fm, const NormBBox& bbox_in, std::vector<float>& out )
{
    if ( fm.data == nullptr || fm.c == 0u || fm.h == 0u || fm.w == 0u )
        return make_status( Errc::Invalid, "feature map view must be non-empty" );
    std::size_t req_bytes = 0u;
    if ( !checked_feature_bytes( fm.c, fm.h, fm.w, feature_dtype_bytes( fm.dtype ), req_bytes ) )
        return make_status( Errc::Invalid, "feature map dimensions overflow size_t" );
    if ( fm.data_bytes < req_bytes )
        return make_status( Errc::Invalid, "feature map buffer smaller than tensor byte size" );
    if ( fm.dtype == FeatureDtype::Int8 && !std::isfinite( fm.scale ) )
        return make_status( Errc::Invalid, "INT8 feature map scale must be finite" );
    const NormBBox b = clamp_norm_bbox( bbox_in );
    const uint32_t x0 = std::min<uint32_t>( fm.w - 1u, static_cast<uint32_t>( b.x * static_cast<float>( fm.w ) ) );
    const uint32_t y0 = std::min<uint32_t>( fm.h - 1u, static_cast<uint32_t>( b.y * static_cast<float>( fm.h ) ) );
    const uint32_t x1 = std::clamp<uint32_t>(
        static_cast<uint32_t>( std::ceil( ( b.x + b.w ) * static_cast<float>( fm.w ) ) ), x0 + 1u, fm.w );
    const uint32_t y1 = std::clamp<uint32_t>(
        static_cast<uint32_t>( std::ceil( ( b.y + b.h ) * static_cast<float>( fm.h ) ) ), y0 + 1u, fm.h );

    const std::size_t area = static_cast<std::size_t>( x1 - x0 ) * static_cast<std::size_t>( y1 - y0 );
    std::vector<float> pooled( fm.c, 0.0f );
    const std::size_t hw = static_cast<std::size_t>( fm.h ) * static_cast<std::size_t>( fm.w );
    for ( uint32_t c = 0u; c < fm.c; ++c )
    {
        double sum = 0.0;
        for ( uint32_t y = y0; y < y1; ++y )
        {
            for ( uint32_t x = x0; x < x1; ++x )
            {
                const std::size_t idx = ( fm.layout == FeatureLayout::Nchw )
                                            ? ( ( static_cast<std::size_t>( c ) * hw ) +
                                                ( static_cast<std::size_t>( y ) * fm.w ) + x )
                                            : ( ( ( static_cast<std::size_t>( y ) * fm.w ) + x ) * fm.c + c );
                const float val = read_feature_elem( fm, idx );
                if ( std::isfinite( val ) )
                    sum += static_cast<double>( val );
            }
        }
        pooled[c] = static_cast<float>( sum / static_cast<double>( area ) );
    }
    l2_normalize_vec( pooled );
    out = std::move( pooled );
    return {};
}

inline Status concat_and_l2_norm( const std::vector<float>& a,
                                  const std::vector<float>& b,
                                  std::vector<float>& out )
{
    if ( a.empty() || b.empty() )
        return make_status( Errc::Invalid, "cannot concat empty feature vectors" );
    std::vector<float> tmp;
    tmp.reserve( a.size() + b.size() );
    tmp.insert( tmp.end(), a.begin(), a.end() );
    tmp.insert( tmp.end(), b.begin(), b.end() );
    l2_normalize_vec( tmp );
    out = std::move( tmp );
    return {};
}

inline void retina_cd_reset_cb( void* const ctx ) noexcept
{
    if ( ctx != nullptr )
        static_cast<biocore::RetinaTemporalDiff*>( ctx )->reset_history();
}

inline float mean_y8_luma( const uint8_t* const y8, const std::size_t count ) noexcept
{
    if ( y8 == nullptr || count == 0u )
        return 0.0f;
    const std::size_t step = std::max<std::size_t>( 1u, count / 4096u );
    uint64_t sum = 0uLL;
    uint64_t samples = 0uLL;
    for ( std::size_t i = 0u; i < count; i += step )
    {
        sum += static_cast<uint64_t>( y8[i] );
        ++samples;
    }
    return ( samples > 0uLL ) ? static_cast<float>( static_cast<double>( sum ) / ( static_cast<double>( samples ) * 255.0 ) )
                              : 0.0f;
}

// Causal keyframe-locked FOA execution: processes frames [0..keyframe_idx] only (never future frames)
// and fixes foa_bbox + foa_fallback_full strictly at keyframe_idx so bbox and P4 features match the same frame.
inline void finalize_foa_summary_boxes( const vision::FoaRgaCropPlan& plan,
                                        const ClipFoaConfig& cfg,
                                        ClipFoaSummary& sum ) noexcept
{
    sum.foa_fallback_full = plan.full_frame;
    sum.foa_bbox = foa_crop_to_norm_bbox( plan, cfg.src_w, cfg.src_h );
    sum.bg_disjoint = select_disjoint_bg_bbox( sum.foa_bbox, cfg.bg_seed, sum.bg_random_bbox );
    sum.foa_bbox_area = sum.foa_bbox.w * sum.foa_bbox.h;
    sum.bg_bbox_area = sum.bg_disjoint ? ( sum.bg_random_bbox.w * sum.bg_random_bbox.h ) : 0.0f;
    sum.bg_foa_iou = sum.bg_disjoint ? bbox_iou( sum.foa_bbox, sum.bg_random_bbox ) : 0.0f;
}

inline Status step_foa_y8_frame( const std::vector<uint8_t>& frame,
                                 const std::size_t expected_bytes,
                                 const biocore::RetinaGeometry& geo,
                                 const uint64_t now_us,
                                 biocore::RetinaTemporalDiff& rtd,
                                 vision::FoaController& foa,
                                 std::array<float, kDumpRetinaNeurons>& currents,
                                 ClipFoaSummary& sum,
                                 vision::FoaStepOutput& step_out )
{
    if ( frame.size() < expected_bytes )
        return make_status( Errc::Invalid, "y8 frame shorter than src_w * src_h" );
    const Status pst = rtd.process_frame( frame.data(), geo, kDumpRetinaNeurons, currents.data() );
    if ( !pst.ok() )
        return pst;
    const RetinaMotionTarget mt = compute_retina_motion_target( currents.data(), kDumpRetinaNeurons );
    vision::FoaStepInput in {};
    in.now_us = now_us;
    in.target_pose = mt.pose;
    in.target_valid = mt.valid;
    in.target_confidence = mt.confidence;
    in.target_salience = mt.salience;
    in.frame_luma = mean_y8_luma( frame.data(), expected_bytes );
    const Status sst = foa.step( in, step_out );
    if ( !sst.ok() )
        return sst;
    ++sum.frames_processed;
    sum.valid_motion_frames += mt.valid ? 1u : 0u;
    sum.fallback_frames += step_out.crop_plan.full_frame ? 1u : 0u;
    return {};
}

inline Status run_real_foa_on_y8_sequence( const std::vector<std::vector<uint8_t>>& y8_frames,
                                           const ClipFoaConfig& cfg,
                                           const uint32_t keyframe_idx,
                                           ClipFoaSummary& out )
{
    if ( y8_frames.empty() || cfg.src_w <= 0 || cfg.src_h <= 0 || !std::isfinite( cfg.fps ) || cfg.fps <= 0.0f )
        return make_status( Errc::Invalid, "invalid y8_frames or ClipFoaConfig" );
    if ( static_cast<std::size_t>( keyframe_idx ) >= y8_frames.size() )
        return make_status( Errc::Invalid, "keyframe_idx out of range for y8_frames" );
    const std::size_t expected_bytes = static_cast<std::size_t>( cfg.src_w ) * static_cast<std::size_t>( cfg.src_h );

    biocore::RetinaGeometry geo {};
    const Status gst = biocore::make_retina_geometry(
        static_cast<uint32_t>( cfg.src_w ), static_cast<uint32_t>( cfg.src_h ),
        static_cast<uint32_t>( cfg.src_w ), kDumpRetinaNeurons, geo );
    if ( !gst.ok() )
        return gst;

    biocore::RetinaTemporalDiff rtd {};
    const Status rst = rtd.init( kDumpRetinaNeurons, biocore::RetinaTemporalDiffConfig {} );
    if ( !rst.ok() )
        return rst;

    vision::FoaConfig fcfg {};
    fcfg.src_w = cfg.src_w;
    fcfg.src_h = cfg.src_h;
    fcfg.dst_w = cfg.dst_w;
    fcfg.dst_h = cfg.dst_h;
    vision::FoaController foa {};
    const Status fist = foa.init( fcfg, &retina_cd_reset_cb, &rtd );
    if ( !fist.ok() )
        return fist;

    ClipFoaSummary sum {};
    sum.keyframe_idx = keyframe_idx;
    sum.total_frames = static_cast<uint32_t>( y8_frames.size() );
    const uint64_t step_us = std::max<uint64_t>( 1000uLL, static_cast<uint64_t>( 1000000.0 / static_cast<double>( cfg.fps ) ) );
    std::array<float, kDumpRetinaNeurons> currents {};
    vision::FoaStepOutput kf_foa {};

    for ( std::size_t i = 0u; i <= static_cast<std::size_t>( keyframe_idx ); ++i )
    {
        const uint64_t now_us = 1000000uLL + ( static_cast<uint64_t>( i ) * step_us );
        vision::FoaStepOutput step_out {};
        const Status sst = step_foa_y8_frame( y8_frames[i], expected_bytes, geo, now_us, rtd, foa, currents, sum, step_out );
        if ( !sst.ok() )
            return sst;
        if ( i == static_cast<std::size_t>( keyframe_idx ) )
            kf_foa = step_out;
    }

    sum.saccade_count = foa.saccade_count();
    sum.cd_count = foa.corollary_discharge_count();
    finalize_foa_summary_boxes( kf_foa.crop_plan, cfg, sum );
    out = sum;
    return {};
}

inline Status run_real_foa_on_y8_sequence( const std::vector<std::vector<uint8_t>>& y8_frames,
                                           const ClipFoaConfig& cfg,
                                           ClipFoaSummary& out )
{
    return run_real_foa_on_y8_sequence( y8_frames, cfg, select_keyframe_index( y8_frames.size() ), out );
}

inline uint8_t clamp_u8_i32( const int32_t v ) noexcept
{
    return static_cast<uint8_t>( std::clamp( v, 0, 255 ) );
}

inline void yuv_pixel_to_rgb888( const uint8_t yv, const uint8_t uv, const uint8_t vv, uint8_t* const dst ) noexcept
{
    const int32_t c = static_cast<int32_t>( yv ) - 16;
    const int32_t d = static_cast<int32_t>( uv ) - 128;
    const int32_t e = static_cast<int32_t>( vv ) - 128;
    dst[0] = clamp_u8_i32( ( ( 298 * c ) + ( 409 * e ) + 128 ) >> 8 );
    dst[1] = clamp_u8_i32( ( ( 298 * c ) - ( 100 * d ) - ( 208 * e ) + 128 ) >> 8 );
    dst[2] = clamp_u8_i32( ( ( 298 * c ) + ( 516 * d ) + 128 ) >> 8 );
}

inline Status compute_letterbox_geom( const int src_w, const int src_h, const int dst_w, const int dst_h, LbGeom& out ) noexcept
{
    if ( src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0 )
        return make_status( Errc::Invalid, "letterbox dimensions must be positive" );
    const float sx = static_cast<float>( dst_w ) / static_cast<float>( src_w );
    const float sy = static_cast<float>( dst_h ) / static_cast<float>( src_h );
    const float s = std::min( sx, sy );
    out.w = std::clamp( static_cast<int>( std::lround( static_cast<float>( src_w ) * s ) ), 1, dst_w );
    out.h = std::clamp( static_cast<int>( std::lround( static_cast<float>( src_h ) * s ) ), 1, dst_h );
    out.left = ( dst_w - out.w ) / 2;
    out.top = ( dst_h - out.h ) / 2;
    return {};
}

inline NormBBox src_norm_to_letterbox_norm( const NormBBox& src_box,
                                            const LbGeom& lb,
                                            const int dst_w,
                                            const int dst_h ) noexcept
{
    if ( dst_w <= 0 || dst_h <= 0 || lb.w <= 0 || lb.h <= 0 )
        return clamp_norm_bbox( src_box );
    const NormBBox b = clamp_norm_bbox( src_box );
    const float inv_w = 1.0f / static_cast<float>( dst_w );
    const float inv_h = 1.0f / static_cast<float>( dst_h );
    NormBBox mapped {};
    mapped.x = ( static_cast<float>( lb.left ) + ( b.x * static_cast<float>( lb.w ) ) ) * inv_w;
    mapped.y = ( static_cast<float>( lb.top ) + ( b.y * static_cast<float>( lb.h ) ) ) * inv_h;
    mapped.w = ( b.w * static_cast<float>( lb.w ) ) * inv_w;
    mapped.h = ( b.h * static_cast<float>( lb.h ) ) * inv_h;
    return clamp_norm_bbox( mapped );
}

inline Status yuv420p_to_rgb888_letterbox( const uint8_t* const y_plane,
                                           const int y_stride,
                                           const uint8_t* const u_plane,
                                           const int u_stride,
                                           const uint8_t* const v_plane,
                                           const int v_stride,
                                           const int src_w,
                                           const int src_h,
                                           const int dst_w,
                                           const int dst_h,
                                           std::vector<uint8_t>& rgb_out,
                                           LbGeom& lb_out )
{
    if ( y_plane == nullptr || u_plane == nullptr || v_plane == nullptr )
        return make_status( Errc::Invalid, "null yuv420p plane" );
    LbGeom lb {};
    const Status lst = compute_letterbox_geom( src_w, src_h, dst_w, dst_h, lb );
    if ( !lst.ok() )
        return lst;
    const int chroma_w = ( src_w + 1 ) / 2;
    if ( y_stride < src_w || u_stride < chroma_w || v_stride < chroma_w )
        return make_status( Errc::Invalid, "yuv420p stride smaller than row width" );
    std::vector<uint8_t> buf( static_cast<std::size_t>( dst_w ) * static_cast<std::size_t>( dst_h ) * 3u,
                              kDumpLetterboxPad );
    for ( int dy = 0; dy < lb.h; ++dy )
    {
        const int sy = std::min( src_h - 1, static_cast<int>( ( static_cast<int64_t>( dy ) * src_h ) / lb.h ) );
        const uint8_t* const y_row = y_plane + ( static_cast<std::size_t>( sy ) * static_cast<std::size_t>( y_stride ) );
        const uint8_t* const u_row = u_plane + ( static_cast<std::size_t>( sy / 2 ) * static_cast<std::size_t>( u_stride ) );
        const uint8_t* const v_row = v_plane + ( static_cast<std::size_t>( sy / 2 ) * static_cast<std::size_t>( v_stride ) );
        uint8_t* const dst_row = buf.data() + ( static_cast<std::size_t>( lb.top + dy ) * static_cast<std::size_t>( dst_w ) +
                                                static_cast<std::size_t>( lb.left ) ) * 3u;
        for ( int dx = 0; dx < lb.w; ++dx )
        {
            const int sx = std::min( src_w - 1, static_cast<int>( ( static_cast<int64_t>( dx ) * src_w ) / lb.w ) );
            yuv_pixel_to_rgb888( y_row[sx], u_row[sx / 2], v_row[sx / 2], dst_row + ( static_cast<std::size_t>( dx ) * 3u ) );
        }
    }
    rgb_out = std::move( buf );
    lb_out = lb;
    return {};
}

inline Status nv12_to_rgb888_letterbox( const uint8_t* const y_plane,
                                        const int y_stride,
                                        const uint8_t* const uv_plane,
                                        const int uv_stride,
                                        const int src_w,
                                        const int src_h,
                                        const int dst_w,
                                        const int dst_h,
                                        std::vector<uint8_t>& rgb_out,
                                        LbGeom& lb_out )
{
    if ( y_plane == nullptr || uv_plane == nullptr )
        return make_status( Errc::Invalid, "null nv12 plane" );
    LbGeom lb {};
    const Status lst = compute_letterbox_geom( src_w, src_h, dst_w, dst_h, lb );
    if ( !lst.ok() )
        return lst;
    const int min_uv_stride = ( ( src_w + 1 ) / 2 ) * 2;
    if ( y_stride < src_w || uv_stride < min_uv_stride )
        return make_status( Errc::Invalid, "nv12 stride smaller than row width" );
    std::vector<uint8_t> buf( static_cast<std::size_t>( dst_w ) * static_cast<std::size_t>( dst_h ) * 3u,
                              kDumpLetterboxPad );
    for ( int dy = 0; dy < lb.h; ++dy )
    {
        const int sy = std::min( src_h - 1, static_cast<int>( ( static_cast<int64_t>( dy ) * src_h ) / lb.h ) );
        const uint8_t* const y_row = y_plane + ( static_cast<std::size_t>( sy ) * static_cast<std::size_t>( y_stride ) );
        const uint8_t* const uv_row = uv_plane + ( static_cast<std::size_t>( sy / 2 ) * static_cast<std::size_t>( uv_stride ) );
        uint8_t* const dst_row = buf.data() + ( static_cast<std::size_t>( lb.top + dy ) * static_cast<std::size_t>( dst_w ) +
                                                static_cast<std::size_t>( lb.left ) ) * 3u;
        for ( int dx = 0; dx < lb.w; ++dx )
        {
            const int sx = std::min( src_w - 1, static_cast<int>( ( static_cast<int64_t>( dx ) * src_w ) / lb.w ) );
            const int uv_idx = ( sx / 2 ) * 2;
            yuv_pixel_to_rgb888( y_row[sx], uv_row[uv_idx], uv_row[uv_idx + 1],
                                 dst_row + ( static_cast<std::size_t>( dx ) * 3u ) );
        }
    }
    rgb_out = std::move( buf );
    lb_out = lb;
    return {};
}

inline void append_json_escaped( std::string& out, const std::string_view text )
{
    constexpr char hex_digits[] = "0123456789abcdef";
    out.push_back( '"' );
    for ( const char ch : text )
    {
        const auto uc = static_cast<unsigned char>( ch );
        switch ( ch )
        {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if ( uc < 0x20u )
                {
                    out += "\\u00";
                    out.push_back( hex_digits[( uc >> 4u ) & 0x0Fu] );
                    out.push_back( hex_digits[uc & 0x0Fu] );
                }
                else
                {
                    out.push_back( ch );
                }
                break;
        }
    }
    out.push_back( '"' );
}

inline void append_i64( std::string& out, const int64_t val )
{
    std::array<char, 32> buf {};
    const auto res = std::to_chars( buf.data(), buf.data() + buf.size(), val );
    if ( res.ec == std::errc {} )
        out.append( buf.data(), static_cast<std::size_t>( res.ptr - buf.data() ) );
}

inline void append_fixed_f32( std::string& out, const float val, const uint32_t decimals_in )
{
    const uint32_t decimals = std::min<uint32_t>( decimals_in, 9u );
    const double safe = std::isfinite( val ) ? std::clamp( static_cast<double>( val ), -1e9, 1e9 ) : 0.0;
    int64_t mult = 1LL;
    for ( uint32_t i = 0u; i < decimals; ++i )
        mult *= 10LL;
    const int64_t scaled = static_cast<int64_t>( std::llround( safe * static_cast<double>( mult ) ) );
    if ( scaled < 0LL )
        out.push_back( '-' );
    const int64_t mag = ( scaled < 0LL ) ? -scaled : scaled;
    append_i64( out, mag / mult );
    if ( decimals == 0u )
        return;
    out.push_back( '.' );
    int64_t frac = mag % mult;
    std::string digits;
    digits.resize( decimals, '0' );
    for ( uint32_t i = decimals; i > 0u; --i )
    {
        digits[i - 1u] = static_cast<char>( '0' + ( frac % 10LL ) );
        frac /= 10LL;
    }
    out += digits;
}

inline void append_bbox_json( std::string& out, const NormBBox& b )
{
    out += "{\"x\":";
    append_fixed_f32( out, b.x, 5u );
    out += ",\"y\":";
    append_fixed_f32( out, b.y, 5u );
    out += ",\"w\":";
    append_fixed_f32( out, b.w, 5u );
    out += ",\"h\":";
    append_fixed_f32( out, b.h, 5u );
    out.push_back( '}' );
}

inline void append_float_array_json( std::string& out, const std::vector<float>& vec )
{
    if ( vec.empty() )
    {
        out += "null";
        return;
    }
    out.push_back( '[' );
    for ( std::size_t i = 0u; i < vec.size(); ++i )
    {
        if ( i > 0u )
            out.push_back( ',' );
        append_fixed_f32( out, vec[i], 6u );
    }
    out.push_back( ']' );
}

inline void append_detections_json( std::string& out, const std::vector<DumpDetection>& dets )
{
    out.push_back( '[' );
    for ( std::size_t i = 0u; i < dets.size(); ++i )
    {
        if ( i > 0u )
            out.push_back( ',' );
        out += "{\"cls\":";
        append_i64( out, dets[i].cls );
        out += ",\"conf\":";
        append_fixed_f32( out, dets[i].conf, 4u );
        out += ",\"cx\":";
        append_fixed_f32( out, dets[i].cx, 5u );
        out += ",\"cy\":";
        append_fixed_f32( out, dets[i].cy, 5u );
        out.push_back( '}' );
    }
    out.push_back( ']' );
}

inline bool is_valid_sha256_hex( const std::string_view hex ) noexcept
{
    if ( hex.size() != 64u )
        return false;
    for ( const char ch : hex )
    {
        const bool is_num = ( ch >= '0' && ch <= '9' );
        const bool is_lo = ( ch >= 'a' && ch <= 'f' );
        const bool is_up = ( ch >= 'A' && ch <= 'F' );
        if ( !is_num && !is_lo && !is_up )
            return false;
    }
    return true;
}

inline Status compute_file_sha256_hex( const std::string& path, std::string& out_hex )
{
    std::ifstream ifs( path, std::ios::binary );
    if ( !ifs.is_open() )
        return make_status( Errc::Failed, "failed to open source file for sha256" );
    core::Sha256Hasher hasher;
    std::array<char, 65536u> buf {};
    while ( ifs.good() )
    {
        ifs.read( buf.data(), static_cast<std::streamsize>( buf.size() ) );
        const std::streamsize got = ifs.gcount();
        if ( got > 0 )
            hasher.update( reinterpret_cast<const uint8_t*>( buf.data() ), static_cast<std::size_t>( got ) );
    }
    if ( ifs.bad() )
        return make_status( Errc::Failed, "read error while hashing source file" );
    out_hex = hasher.finish_hex();
    return {};
}

inline void append_nullable_float_array_json( std::string& buf,
                                              const std::vector<float>& vals,
                                              const bool enabled )
{
    if ( !enabled || vals.empty() )
    {
        buf += "null";
        return;
    }
    append_float_array_json( buf, vals );
}

inline void append_record_identity_json( std::string& buf, const ClipDumpRecord& rec )
{
    buf += "{\"sample_id\":";
    append_json_escaped( buf, rec.sample_id );
    buf += ",\"object_id\":";
    append_json_escaped( buf, rec.object_id );
    buf += ",\"group\":";
    append_json_escaped( buf, rec.group );
    buf += ",\"split\":";
    append_json_escaped( buf, rec.split );
    buf += ",\"clip_id\":";
    append_json_escaped( buf, rec.clip_id );
    buf += ",\"session_id\":";
    append_json_escaped( buf, rec.session_id.empty() ? rec.clip_id : rec.session_id );
    buf += ",\"source_path\":";
    append_json_escaped( buf, rec.source_path );
    buf += ",\"keyframe_idx\":";
    append_i64( buf, static_cast<int64_t>( rec.keyframe_idx ) );
    buf += ",\"source_sha256\":";
    append_json_escaped( buf, rec.source_sha256 );
    buf += ",\"num_frames\":";
    append_i64( buf, static_cast<int64_t>( rec.num_frames ) );
    buf += ",\"fps\":";
    append_fixed_f32( buf, rec.fps, 2u );
}

inline Status format_sample_record_json( const ClipDumpRecord& rec, std::string& out )
{
    if ( rec.sample_id.empty() || rec.object_id.empty() || rec.clip_id.empty() )
        return make_status( Errc::Invalid, "sample_id, object_id, and clip_id are required" );
    if ( rec.source_path.empty() || !is_valid_sha256_hex( rec.source_sha256 ) )
        return make_status( Errc::Invalid, "source_path and valid 64-hex source_sha256 are required" );
    std::string buf;
    buf.reserve( 1024u + ( rec.p4_vec_foa.size() * 12u ) );
    append_record_identity_json( buf, rec );
    buf += ",\"pair_id\":";
    if ( rec.pair_id.empty() )
        buf += "null";
    else
        append_json_escaped( buf, rec.pair_id );
    buf += ",\"view_tag\":";
    append_json_escaped( buf, rec.view_tag );
    buf += ",\"coco_cls\":";
    append_i64( buf, rec.coco_cls );
    buf += ",\"foa_fallback_full\":";
    buf += rec.foa_fallback_full ? "true" : "false";
    buf += ",\"bg_disjoint\":";
    buf += rec.bg_disjoint ? "true" : "false";
    buf += ",\"bg_foa_iou\":";
    append_fixed_f32( buf, rec.bg_foa_iou, 5u );
    buf += ",\"foa_bbox\":";
    append_bbox_json( buf, rec.foa_bbox );
    buf += ",\"bg_random_bbox\":";
    if ( rec.bg_disjoint )
        append_bbox_json( buf, rec.bg_random_bbox );
    else
        buf += "null";
    buf += ",\"foa_bbox_area\":";
    append_fixed_f32( buf, rec.foa_bbox_area, 5u );
    buf += ",\"bg_bbox_area\":";
    append_fixed_f32( buf, rec.bg_disjoint ? rec.bg_bbox_area : 0.0f, 5u );
    buf += ",\"detections\":";
    append_detections_json( buf, rec.detections );
    buf += R"(,"tracks":[],"p4_vec_foa":)";
    append_nullable_float_array_json( buf, rec.p4_vec_foa, true );
    buf += ",\"p4_vec_bg\":";
    append_nullable_float_array_json( buf, rec.p4_vec_bg, rec.bg_disjoint );
    buf += ",\"p4p5_vec_foa\":";
    append_nullable_float_array_json( buf, rec.p4p5_vec_foa, true );
    buf += ",\"p4p5_vec_bg\":";
    append_nullable_float_array_json( buf, rec.p4p5_vec_bg, rec.bg_disjoint );
    buf += "}\n";
    out = std::move( buf );
    return {};
}

}  // namespace light_ai::tools
