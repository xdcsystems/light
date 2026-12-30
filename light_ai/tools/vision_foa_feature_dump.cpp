// SPDX-License-Identifier: MIT
// tools/vision_foa_feature_dump.cpp
// Standalone CoolPi RK3588 & host CLI tool that extracts real VisionFoaLoop (FoaController +
// RetinaTemporalDiff) bboxes and YOLOv5s P4/P5 RoI-AvgPool features for PR-SIGHT-00d.
// Zero edits to production src/ or include/; strictly pins RKNN to CORE_0_1 (0 CORE_2 touches).

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef LIGHT_AI_HAS_AV
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
}
#endif

#ifdef LIGHT_AI_HAS_RKNN
#include <rknn_api.h>
#include "core/yolo_decoder.hpp"
#include "npu/rknn_engine.hpp"
#endif

#include "core/log.hpp"
#include "platform/log_sink.hpp"
#include "sys/cpu_affinity.hpp"
#ifdef LIGHT_AI_HAS_AV
#include "sys/rpath_verify.hpp"
#endif
#include "vision_foa_feature_dump_lib.hpp"

namespace
{

using light_ai::tools::ClipDumpRecord;
using light_ai::tools::ClipFoaConfig;
using light_ai::tools::ClipFoaSummary;
using light_ai::tools::FeatureDtype;
using light_ai::tools::FeatureLayout;
using light_ai::tools::FeatureMapView;
using light_ai::tools::NormBBox;

enum class DumpCliAction : uint8_t
{
    Run = 0u,
    Help = 1u,
    Error = 2u
};

struct DumpCliOptions
{
    std::string video_path {};
    std::string y8_path {};
    std::string rknn_path {};
    std::string p4_bin_path {};
    std::string out_json_path {};
    ClipDumpRecord meta {};
    uint32_t width = 640u;
    uint32_t height = 480u;
    uint32_t max_frames = 90u;
    uint32_t p4_c = 0u;
    uint32_t p4_h = 0u;
    uint32_t p4_w = 0u;
    int p4_output_idx = -1;
    int p5_output_idx = -1;
    uint64_t bg_seed = 0x51C0000D12345678uLL;
};

void print_usage( std::ostream& os )
{
    os << "Usage: vision_foa_feature_dump [options]\n"
       << "  --video <path>           Input video clip (MP4/MKV/AVI via LGPL FFmpeg on CoolPi)\n"
       << "  --y8-in <path>           Offline raw Y8 frame sequence (width * height * N bytes)\n"
       << "  --width <px>             Frame width for --y8-in (default: 640)\n"
       << "  --height <px>            Frame height for --y8-in (default: 480)\n"
       << "  --max-frames <n>         Max frames to decode per clip (default: 90)\n"
       << "  --rknn <model.rknn>      RKNN model exposing P4 (and optional P5) feature maps\n"
       << "  --p4-output-idx <i32>    Explicit RKNN output index for P4 feature map\n"
       << "  --p5-output-idx <i32>    Optional RKNN output index for P5 feature map\n"
       << "  --p4-bin <path>          Offline FP32 NCHW P4 feature map binary (with --p4-shape)\n"
       << "  --p4-shape <C,H,W>       Shape for --p4-bin (e.g. 256,40,40)\n"
       << "  --sample-id <id>         SampleRecord sample_id (required)\n"
       << "  --object-id <id>         SampleRecord object_id (required)\n"
       << "  --clip-id <id>           SampleRecord clip_id (required)\n"
       << "  --session-id <id>        SampleRecord session_id (default: clip_id)\n"
       << "  --group <name>           coco|intra_pair|non_coco (default: coco)\n"
       << "  --split <name>           train|eval (default: eval)\n"
       << "  --pair-id <id>           Optional intra_pair pair_id\n"
       << "  --view-tag <tag>         center|corner|scale_05|scale_15 (default: center)\n"
       << "  --coco-cls <i32>         COCO class index or -1 (default: -1)\n"
       << "  --fps <f32>              Fallback FPS for --y8-in (default: 30.0)\n"
       << "  --out-json <path>        Output single SampleRecord JSON path (required)\n"
       << "  --help                   Show this help message\n";
}

bool parse_u32( const std::string_view text, uint32_t& out ) noexcept
{
    if ( text.empty() )
        return false;
    uint32_t v = 0u;
    const auto res = std::from_chars( text.data(), text.data() + text.size(), v );
    if ( res.ec != std::errc {} || res.ptr != text.data() + text.size() )
        return false;
    out = v;
    return true;
}

bool parse_i32( const std::string_view text, int& out ) noexcept
{
    if ( text.empty() )
        return false;
    int v = 0;
    const auto res = std::from_chars( text.data(), text.data() + text.size(), v );
    if ( res.ec != std::errc {} || res.ptr != text.data() + text.size() )
        return false;
    out = v;
    return true;
}

bool parse_f32( const std::string_view text, float& out )
{
    if ( text.empty() )
        return false;
    const std::string copy( text );
    char* end = nullptr;
    errno = 0;
    const float v = std::strtof( copy.c_str(), &end );
    if ( errno == ERANGE || end == nullptr || *end != '\0' || !std::isfinite( v ) )
        return false;
    out = v;
    return true;
}

bool parse_shape_chw( const std::string_view text, uint32_t& c, uint32_t& h, uint32_t& w ) noexcept
{
    const std::size_t p1 = text.find( ',' );
    if ( p1 == std::string_view::npos )
        return false;
    const std::size_t p2 = text.find( ',', p1 + 1u );
    if ( p2 == std::string_view::npos )
        return false;
    return parse_u32( text.substr( 0u, p1 ), c ) &&
           parse_u32( text.substr( p1 + 1u, p2 - p1 - 1u ), h ) &&
           parse_u32( text.substr( p2 + 1u ), w ) && ( c > 0u ) && ( h > 0u ) && ( w > 0u );
}

bool apply_path_or_num_option( const std::string_view arg, const std::string_view val, DumpCliOptions& opts )
{
    if ( arg == "--video" )
    {
        opts.video_path = std::string( val );
        return !opts.video_path.empty();
    }
    if ( arg == "--y8-in" )
    {
        opts.y8_path = std::string( val );
        return !opts.y8_path.empty();
    }
    if ( arg == "--rknn" )
    {
        opts.rknn_path = std::string( val );
        return !opts.rknn_path.empty();
    }
    if ( arg == "--p4-bin" )
    {
        opts.p4_bin_path = std::string( val );
        return !opts.p4_bin_path.empty();
    }
    if ( arg == "--out-json" )
    {
        opts.out_json_path = std::string( val );
        return !opts.out_json_path.empty();
    }
    if ( arg == "--width" )
        return parse_u32( val, opts.width ) && opts.width > 0u;
    if ( arg == "--height" )
        return parse_u32( val, opts.height ) && opts.height > 0u;
    if ( arg == "--max-frames" )
        return parse_u32( val, opts.max_frames ) && opts.max_frames > 0u;
    if ( arg == "--p4-output-idx" )
        return parse_i32( val, opts.p4_output_idx ) && opts.p4_output_idx >= 0;
    if ( arg == "--p5-output-idx" )
        return parse_i32( val, opts.p5_output_idx ) && opts.p5_output_idx >= 0;
    if ( arg == "--p4-shape" )
        return parse_shape_chw( val, opts.p4_c, opts.p4_h, opts.p4_w );
    return false;
}

bool apply_meta_option( const std::string_view arg, const std::string_view val, DumpCliOptions& opts )
{
    if ( arg == "--sample-id" )
    {
        opts.meta.sample_id = std::string( val );
        return !opts.meta.sample_id.empty();
    }
    if ( arg == "--object-id" )
    {
        opts.meta.object_id = std::string( val );
        return !opts.meta.object_id.empty();
    }
    if ( arg == "--clip-id" )
    {
        opts.meta.clip_id = std::string( val );
        return !opts.meta.clip_id.empty();
    }
    if ( arg == "--session-id" )
    {
        opts.meta.session_id = std::string( val );
        return !opts.meta.session_id.empty();
    }
    if ( arg == "--group" )
    {
        opts.meta.group = std::string( val );
        return ( val == "coco" || val == "intra_pair" || val == "non_coco" );
    }
    if ( arg == "--split" )
    {
        opts.meta.split = std::string( val );
        return ( val == "train" || val == "eval" );
    }
    if ( arg == "--pair-id" )
    {
        opts.meta.pair_id = std::string( val );
        return true;
    }
    if ( arg == "--view-tag" )
    {
        opts.meta.view_tag = std::string( val );
        return !opts.meta.view_tag.empty();
    }
    if ( arg == "--coco-cls" )
        return parse_i32( val, opts.meta.coco_cls );
    if ( arg == "--fps" )
        return parse_f32( val, opts.meta.fps ) && opts.meta.fps > 0.0f;
    return false;
}

DumpCliAction parse_cli( const int argc, char* const* const argv, DumpCliOptions& opts, std::ostream& err )
{
    for ( int i = 1; i < argc; ++i )
    {
        const std::string_view arg( argv[i] );
        if ( arg == "--help" || arg == "-h" )
            return DumpCliAction::Help;
        if ( i + 1 >= argc )
        {
            err << "Missing value for option: " << arg << '\n';
            return DumpCliAction::Error;
        }
        ++i;
        const std::string_view val( argv[i] );
        if ( !apply_path_or_num_option( arg, val, opts ) && !apply_meta_option( arg, val, opts ) )
        {
            err << "Invalid option or value: " << arg << '\n';
            return DumpCliAction::Error;
        }
    }
    if ( opts.out_json_path.empty() || opts.meta.sample_id.empty() || opts.meta.object_id.empty() ||
         opts.meta.clip_id.empty() )
    {
        err << "Required: --sample-id, --object-id, --clip-id, --out-json\n";
        return DumpCliAction::Error;
    }
    if ( opts.video_path.empty() == opts.y8_path.empty() )
    {
        err << "Specify exactly one of --video or --y8-in\n";
        return DumpCliAction::Error;
    }
    if ( !opts.p4_bin_path.empty() && !opts.rknn_path.empty() )
    {
        err << "Specify at most one of --p4-bin or --rknn\n";
        return DumpCliAction::Error;
    }
    if ( !opts.y8_path.empty() && !opts.rknn_path.empty() )
    {
        err << "--rknn requires --video (cannot be combined with --y8-in)\n";
        return DumpCliAction::Error;
    }
    return DumpCliAction::Run;
}

Status load_y8_frames_from_file( const std::string& path,
                                 const uint32_t width,
                                 const uint32_t height,
                                 const uint32_t max_frames,
                                 std::vector<std::vector<uint8_t>>& frames )
{
    std::size_t frame_bytes = 0u;
    if ( !light_ai::tools::checked_feature_bytes( 1u, height, width, 1u, frame_bytes ) ||
         frame_bytes > static_cast<std::size_t>( std::numeric_limits<std::streamsize>::max() ) )
    {
        return make_status( Errc::Invalid, "y8 frame dimensions overflow" );
    }
    std::ifstream ifs( path, std::ios::binary );
    if ( !ifs )
        return make_status( Errc::Failed, "failed to open y8 input file" );
    std::vector<std::vector<uint8_t>> out;
    while ( out.size() < max_frames )
    {
        std::vector<uint8_t> buf( frame_bytes, 0u );
        ifs.read( reinterpret_cast<char*>( buf.data() ), static_cast<std::streamsize>( frame_bytes ) );
        const std::streamsize got = ifs.gcount();
        if ( got == 0 )
            break;
        if ( static_cast<std::size_t>( got ) < frame_bytes )
            return make_status( Errc::Invalid, "truncated trailing frame in y8 input" );
        out.push_back( std::move( buf ) );
    }
    if ( out.empty() )
        return make_status( Errc::Invalid, "no frames read from y8 input" );
    frames = std::move( out );
    return {};
}

Status pool_offline_p4_bin( const DumpCliOptions& opts, const ClipFoaSummary& sum, ClipDumpRecord& rec )
{
    if ( opts.p4_bin_path.empty() )
        return {};
    std::size_t total_bytes = 0u;
    if ( !light_ai::tools::checked_feature_bytes( opts.p4_c, opts.p4_h, opts.p4_w, sizeof( float ), total_bytes ) ||
         total_bytes > static_cast<std::size_t>( std::numeric_limits<std::streamsize>::max() ) )
    {
        return make_status( Errc::Invalid, "--p4-bin requires valid --p4-shape C,H,W" );
    }
    const std::size_t count = total_bytes / sizeof( float );
    std::vector<float> buf( count, 0.0f );
    std::ifstream ifs( opts.p4_bin_path, std::ios::binary );
    if ( !ifs )
        return make_status( Errc::Failed, "failed to open --p4-bin" );
    ifs.read( reinterpret_cast<char*>( buf.data() ), static_cast<std::streamsize>( total_bytes ) );
    if ( static_cast<std::size_t>( ifs.gcount() ) != total_bytes || ifs.peek() != std::ifstream::traits_type::eof() )
        return make_status( Errc::Invalid, "--p4-bin size mismatch with --p4-shape" );
    FeatureMapView fm {};
    fm.data = buf.data();
    fm.data_bytes = total_bytes;
    fm.c = opts.p4_c;
    fm.h = opts.p4_h;
    fm.w = opts.p4_w;
    fm.dtype = FeatureDtype::Fp32;
    fm.layout = FeatureLayout::Nchw;
    std::vector<float> p4_foa;
    std::vector<float> p4_bg;
    const Status s1 = light_ai::tools::roi_avg_pool_l2( fm, sum.foa_bbox, p4_foa );
    if ( !s1.ok() )
        return s1;
    if ( sum.bg_disjoint )
    {
        const Status s2 = light_ai::tools::roi_avg_pool_l2( fm, sum.bg_random_bbox, p4_bg );
        if ( !s2.ok() )
            return s2;
    }
    rec.p4_vec_foa = std::move( p4_foa );
    rec.p4_vec_bg = std::move( p4_bg );
    return {};
}

#ifdef LIGHT_AI_HAS_AV
struct DecodedClip
{
    int width = 0;
    int height = 0;
    float fps = 30.0f;
    std::vector<std::vector<uint8_t>> y8_frames {};
    std::vector<uint8_t> keyframe_rgb640 {};
    LbGeom keyframe_lb {};
    uint32_t keyframe_idx = 0u;
};

struct AvFormatGuard
{
    AvFormatGuard() = default;
    ~AvFormatGuard()
    {
        if ( ptr != nullptr )
            avformat_close_input( &ptr );
    }
    AvFormatGuard( const AvFormatGuard& ) = delete;
    AvFormatGuard& operator=( const AvFormatGuard& ) = delete;
    AVFormatContext* ptr = nullptr;
};

struct AvCodecCtxGuard
{
    explicit AvCodecCtxGuard( AVCodecContext* const p ) noexcept : ptr( p ) {}
    ~AvCodecCtxGuard()
    {
        if ( ptr != nullptr )
            avcodec_free_context( &ptr );
    }
    AvCodecCtxGuard( const AvCodecCtxGuard& ) = delete;
    AvCodecCtxGuard& operator=( const AvCodecCtxGuard& ) = delete;
    AVCodecContext* ptr = nullptr;
};

struct AvPacketGuard
{
    AvPacketGuard() noexcept : ptr( av_packet_alloc() ) {}
    ~AvPacketGuard()
    {
        if ( ptr != nullptr )
            av_packet_free( &ptr );
    }
    AvPacketGuard( const AvPacketGuard& ) = delete;
    AvPacketGuard& operator=( const AvPacketGuard& ) = delete;
    AVPacket* ptr = nullptr;
};

struct AvFrameGuard
{
    AvFrameGuard() noexcept : ptr( av_frame_alloc() ) {}
    ~AvFrameGuard()
    {
        if ( ptr != nullptr )
            av_frame_free( &ptr );
    }
    AvFrameGuard( const AvFrameGuard& ) = delete;
    AvFrameGuard& operator=( const AvFrameGuard& ) = delete;
    AVFrame* ptr = nullptr;
};

Status copy_av_y_plane( const AVFrame* const frame, std::vector<uint8_t>& y_out )
{
    if ( frame == nullptr || frame->data[0] == nullptr || frame->width <= 0 || frame->height <= 0 )
        return make_status( Errc::Invalid, "invalid decoded AVFrame Y plane" );
    if ( frame->linesize[0] < frame->width )
        return make_status( Errc::Invalid, "AVFrame Y linesize smaller than width" );
    const int w = frame->width;
    const int h = frame->height;
    std::vector<uint8_t> tmp( static_cast<std::size_t>( w ) * static_cast<std::size_t>( h ), 0u );
    for ( int r = 0; r < h; ++r )
    {
        const uint8_t* const src = frame->data[0] + ( static_cast<std::size_t>( r ) *
                                                      static_cast<std::size_t>( frame->linesize[0] ) );
        std::memcpy( tmp.data() + ( static_cast<std::size_t>( r ) * static_cast<std::size_t>( w ) ), src,
                     static_cast<std::size_t>( w ) );
    }
    y_out = std::move( tmp );
    return {};
}

Status convert_av_keyframe_640( const AVFrame* const frame, std::vector<uint8_t>& rgb_out, LbGeom& lb_out )
{
    if ( frame == nullptr )
        return make_status( Errc::Invalid, "null AVFrame for keyframe conversion" );
    if ( frame->format == AV_PIX_FMT_YUV420P || frame->format == AV_PIX_FMT_YUVJ420P )
    {
        return light_ai::tools::yuv420p_to_rgb888_letterbox(
            frame->data[0], frame->linesize[0], frame->data[1], frame->linesize[1], frame->data[2],
            frame->linesize[2], frame->width, frame->height, 640, 640, rgb_out, lb_out );
    }
    if ( frame->format == AV_PIX_FMT_NV12 )
    {
        return light_ai::tools::nv12_to_rgb888_letterbox(
            frame->data[0], frame->linesize[0], frame->data[1], frame->linesize[1], frame->width, frame->height,
            640, 640, rgb_out, lb_out );
    }
    return make_status( Errc::Invalid, "unsupported decoded AV pixel format (expected YUV420P or NV12)" );
}

Status drain_av_y8_frames( AVCodecContext* const cctx,
                           AVFrame* const frm,
                           const uint32_t max_frames,
                           DecodedClip& clip )
{
    while ( clip.y8_frames.size() < max_frames )
    {
        const int rret = avcodec_receive_frame( cctx, frm );
        if ( rret == AVERROR( EAGAIN ) || rret == AVERROR_EOF )
            return {};
        if ( rret < 0 )
            return make_status( Errc::Failed, "avcodec_receive_frame failed during Y8 decode" );
        if ( clip.y8_frames.empty() )
        {
            clip.width = frm->width;
            clip.height = frm->height;
        }
        if ( frm->width != clip.width || frm->height != clip.height )
            return make_status( Errc::Invalid, "mid-stream video resolution change is unsupported" );
        std::vector<uint8_t> y8;
        const Status yst = copy_av_y_plane( frm, y8 );
        if ( !yst.ok() )
            return yst;
        clip.y8_frames.push_back( std::move( y8 ) );
    }
    return {};
}

Status drain_av_target_keyframe( AVCodecContext* const cctx,
                                 AVFrame* const frm,
                                 const uint32_t target_idx,
                                 uint32_t& io_seen,
                                 bool& io_found,
                                 std::vector<uint8_t>& rgb_out,
                                 LbGeom& lb_out )
{
    while ( !io_found )
    {
        const int rret = avcodec_receive_frame( cctx, frm );
        if ( rret == AVERROR( EAGAIN ) || rret == AVERROR_EOF )
            return {};
        if ( rret < 0 )
            return make_status( Errc::Failed, "avcodec_receive_frame failed on keyframe pass" );
        if ( io_seen == target_idx )
        {
            const Status kst = convert_av_keyframe_640( frm, rgb_out, lb_out );
            if ( !kst.ok() )
                return kst;
            io_found = true;
            return {};
        }
        ++io_seen;
    }
    return {};
}

Status send_av_packet_checked( AVCodecContext* const cctx, const AVPacket* const pkt, const char* const stage )
{
    const int sret = avcodec_send_packet( cctx, pkt );
    if ( pkt == nullptr && sret == AVERROR_EOF )
        return {};
    if ( sret < 0 )
        return make_status( Errc::Failed, stage );
    return {};
}

Status open_av_video_decoder( const std::string& path,
                              AvFormatGuard& fmt,
                              AvCodecCtxGuard& cctx,
                              int& out_stream_idx,
                              float& out_fps )
{
    if ( avformat_open_input( &fmt.ptr, path.c_str(), nullptr, nullptr ) < 0 )
        return make_status( Errc::Failed, "avformat_open_input failed" );
    if ( avformat_find_stream_info( fmt.ptr, nullptr ) < 0 )
        return make_status( Errc::Failed, "avformat_find_stream_info failed" );
    const int stream_idx = av_find_best_stream( fmt.ptr, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0 );
    if ( stream_idx < 0 )
        return make_status( Errc::Invalid, "no video stream in clip" );
    const AVStream* const st = fmt.ptr->streams[stream_idx];
    const AVCodec* const codec = avcodec_find_decoder( st->codecpar->codec_id );
    cctx.ptr = ( codec != nullptr ) ? avcodec_alloc_context3( codec ) : nullptr;
    if ( cctx.ptr == nullptr || avcodec_parameters_to_context( cctx.ptr, st->codecpar ) < 0 ||
         avcodec_open2( cctx.ptr, codec, nullptr ) < 0 )
    {
        return make_status( Errc::Failed, "avcodec_open2 failed" );
    }
    out_stream_idx = stream_idx;
    out_fps = ( st->avg_frame_rate.den > 0 && st->avg_frame_rate.num > 0 )
                  ? static_cast<float>( av_q2d( st->avg_frame_rate ) )
                  : 30.0f;
    return {};
}

Status read_av_keyframe_packets( AVFormatContext* const fmt_ctx,
                                 AVCodecContext* const codec_ctx,
                                 AVPacket* const pkt,
                                 AVFrame* const frm,
                                 const int stream_idx,
                                 const uint32_t target_idx,
                                 uint32_t& seen,
                                 bool& found,
                                 std::vector<uint8_t>& rgb_out,
                                 LbGeom& lb_out )
{
    bool eof = false;
    while ( !found && !eof )
    {
        const int rret = av_read_frame( fmt_ctx, pkt );
        if ( rret == AVERROR_EOF )
        {
            eof = true;
            continue;
        }
        if ( rret < 0 )
            return make_status( Errc::Failed, "av_read_frame failed on keyframe pass" );
        Status dst {};
        if ( pkt->stream_index == stream_idx )
        {
            dst = send_av_packet_checked( codec_ctx, pkt, "avcodec_send_packet failed on keyframe pass" );
            if ( dst.ok() )
                dst = drain_av_target_keyframe( codec_ctx, frm, target_idx, seen, found, rgb_out, lb_out );
        }
        av_packet_unref( pkt );
        if ( !dst.ok() )
            return dst;
    }
    return {};
}

Status extract_video_keyframe_rgb640_av( const std::string& path,
                                         const uint32_t target_idx,
                                         std::vector<uint8_t>& rgb_out,
                                         LbGeom& lb_out )
{
    AvFormatGuard fmt {};
    AvCodecCtxGuard cctx( nullptr );
    int stream_idx = -1;
    float unused_fps = 0.0f;
    const Status ost = open_av_video_decoder( path, fmt, cctx, stream_idx, unused_fps );
    if ( !ost.ok() )
        return ost;
    const AvPacketGuard pkt {};
    const AvFrameGuard frm {};
    if ( pkt.ptr == nullptr || frm.ptr == nullptr )
        return make_status( Errc::Failed, "failed to allocate AVPacket or AVFrame" );

    uint32_t seen = 0u;
    bool found = false;
    const Status rst =
        read_av_keyframe_packets( fmt.ptr, cctx.ptr, pkt.ptr, frm.ptr, stream_idx, target_idx, seen, found, rgb_out, lb_out );
    if ( !rst.ok() )
        return rst;
    if ( !found )
    {
        const Status sst = send_av_packet_checked( cctx.ptr, nullptr, "avcodec_send_packet(flush) failed on keyframe pass" );
        if ( !sst.ok() )
            return sst;
        const Status fst = drain_av_target_keyframe( cctx.ptr, frm.ptr, target_idx, seen, found, rgb_out, lb_out );
        if ( !fst.ok() )
            return fst;
    }
    if ( !found )
        return make_status( Errc::Failed, "target keyframe index not reached during second pass" );
    return {};
}

Status read_av_y8_packets( AVFormatContext* const fmt_ctx,
                           AVCodecContext* const codec_ctx,
                           AVPacket* const pkt,
                           AVFrame* const frm,
                           const int stream_idx,
                           const uint32_t max_frames,
                           DecodedClip& clip )
{
    bool eof = false;
    while ( clip.y8_frames.size() < max_frames && !eof )
    {
        const int rret = av_read_frame( fmt_ctx, pkt );
        if ( rret == AVERROR_EOF )
        {
            eof = true;
            continue;
        }
        if ( rret < 0 )
            return make_status( Errc::Failed, "av_read_frame failed during Y8 decode" );
        Status dst {};
        if ( pkt->stream_index == stream_idx )
        {
            dst = send_av_packet_checked( codec_ctx, pkt, "avcodec_send_packet failed during Y8 decode" );
            if ( dst.ok() )
                dst = drain_av_y8_frames( codec_ctx, frm, max_frames, clip );
        }
        av_packet_unref( pkt );
        if ( !dst.ok() )
            return dst;
    }
    return {};
}

Status decode_video_clip_av( const std::string& path, const uint32_t max_frames, DecodedClip& out )
{
    AvFormatGuard fmt {};
    AvCodecCtxGuard cctx( nullptr );
    int stream_idx = -1;
    DecodedClip clip {};
    const Status ost = open_av_video_decoder( path, fmt, cctx, stream_idx, clip.fps );
    if ( !ost.ok() )
        return ost;

    const AvPacketGuard pkt {};
    const AvFrameGuard frm {};
    if ( pkt.ptr == nullptr || frm.ptr == nullptr )
        return make_status( Errc::Failed, "failed to allocate AVPacket or AVFrame" );
    const Status rst = read_av_y8_packets( fmt.ptr, cctx.ptr, pkt.ptr, frm.ptr, stream_idx, max_frames, clip );
    if ( !rst.ok() )
        return rst;
    if ( clip.y8_frames.size() < max_frames )
    {
        const Status sst = send_av_packet_checked( cctx.ptr, nullptr, "avcodec_send_packet(flush) failed during Y8 decode" );
        if ( !sst.ok() )
            return sst;
        const Status fst = drain_av_y8_frames( cctx.ptr, frm.ptr, max_frames, clip );
        if ( !fst.ok() )
            return fst;
    }
    if ( clip.y8_frames.empty() )
        return make_status( Errc::Invalid, "decoded zero video frames" );
    clip.keyframe_idx = light_ai::tools::select_keyframe_index( clip.y8_frames.size() );
    const Status kst = extract_video_keyframe_rgb640_av( path, clip.keyframe_idx, clip.keyframe_rgb640, clip.keyframe_lb );
    if ( !kst.ok() )
        return kst;
    out = std::move( clip );
    return {};
}
#endif

#ifdef LIGHT_AI_HAS_RKNN
Status rknn_attr_to_view( const rknn_tensor_attr& attr, const int8_t* const data, FeatureMapView& view ) noexcept
{
    if ( data == nullptr || attr.n_dims != 4u )
        return make_status( Errc::Invalid, "RKNN feature tensor must be 4D" );
    if ( attr.dims[0] != 1u )
        return make_status( Errc::Invalid, "RKNN feature tensor batch dimension must be 1" );
    FeatureMapView v {};
    v.data = data;
    v.data_bytes = static_cast<std::size_t>( attr.size );
    v.zp = attr.zp;
    v.scale = attr.scale;
    switch ( attr.fmt )
    {
        case RKNN_TENSOR_NHWC:
            v.layout = FeatureLayout::Nhwc;
            v.h = attr.dims[1];
            v.w = attr.dims[2];
            v.c = attr.dims[3];
            break;
        case RKNN_TENSOR_NCHW:
            v.layout = FeatureLayout::Nchw;
            v.c = attr.dims[1];
            v.h = attr.dims[2];
            v.w = attr.dims[3];
            break;
        default:
            return make_status( Errc::Invalid, "unsupported RKNN output tensor layout (expected NCHW or NHWC)" );
    }
    switch ( attr.type )
    {
        case RKNN_TENSOR_FLOAT32:
            v.dtype = FeatureDtype::Fp32;
            break;
        case RKNN_TENSOR_FLOAT16:
            v.dtype = FeatureDtype::Fp16;
            break;
        case RKNN_TENSOR_INT8:
            v.dtype = FeatureDtype::Int8;
            break;
        default:
            return make_status( Errc::Invalid, "unsupported RKNN output tensor dtype" );
    }
    std::size_t req_bytes = 0u;
    if ( !light_ai::tools::checked_feature_bytes( v.c, v.h, v.w, light_ai::tools::feature_dtype_bytes( v.dtype ),
                                                  req_bytes ) ||
         v.data_bytes < req_bytes )
    {
        return make_status( Errc::Invalid, "RKNN output tensor byte size smaller than C*H*W*elem" );
    }
    if ( v.dtype == FeatureDtype::Int8 && !std::isfinite( v.scale ) )
        return make_status( Errc::Invalid, "RKNN INT8 output scale is non-finite" );
    view = v;
    return {};
}

Status pool_rknn_output_pair( const RknnEngine& eng,
                              const int out_idx_signed,
                              const NormBBox& lb_foa_bbox,
                              const NormBBox& lb_bg_bbox,
                              const bool pool_bg,
                              std::vector<float>& foa_out,
                              std::vector<float>& bg_out )
{
    const auto& attrs = eng.output_attrs();
    const auto out_idx = static_cast<std::size_t>( out_idx_signed );
    if ( out_idx_signed < 0 || out_idx >= attrs.size() )
        return make_status( Errc::Invalid, "RKNN feature output index out of range" );
    const Status st_sync = eng.sync_output( out_idx );
    if ( !st_sync.ok() )
        return st_sync;
    FeatureMapView fm_view {};
    const Status st_view = rknn_attr_to_view( attrs[out_idx], eng.output_data( out_idx ), fm_view );
    if ( !st_view.ok() )
        return st_view;
    std::vector<float> tmp_foa;
    std::vector<float> tmp_bg;
    const Status pf = light_ai::tools::roi_avg_pool_l2( fm_view, lb_foa_bbox, tmp_foa );
    if ( !pf.ok() )
        return pf;
    if ( pool_bg )
    {
        const Status pb = light_ai::tools::roi_avg_pool_l2( fm_view, lb_bg_bbox, tmp_bg );
        if ( !pb.ok() )
            return pb;
    }
    foa_out = std::move( tmp_foa );
    bg_out = std::move( tmp_bg );
    return {};
}

Status pool_rknn_p4_p5( const RknnEngine& eng,
                        const DumpCliOptions& opts,
                        const LbGeom& keyframe_lb,
                        const ClipFoaSummary& sum,
                        ClipDumpRecord& rec )
{
    const NormBBox lb_foa = light_ai::tools::src_norm_to_letterbox_norm( sum.foa_bbox, keyframe_lb, 640, 640 );
    const NormBBox lb_bg = sum.bg_disjoint
                               ? light_ai::tools::src_norm_to_letterbox_norm( sum.bg_random_bbox, keyframe_lb, 640, 640 )
                               : NormBBox { 0.0f, 0.0f, 0.0f, 0.0f };
    std::vector<float> p4_foa;
    std::vector<float> p4_bg;
    const Status s4 = pool_rknn_output_pair( eng, opts.p4_output_idx, lb_foa, lb_bg, sum.bg_disjoint, p4_foa, p4_bg );
    if ( !s4.ok() )
        return s4;

    std::vector<float> p4p5_foa;
    std::vector<float> p4p5_bg;
    if ( opts.p5_output_idx >= 0 )
    {
        std::vector<float> p5_foa;
        std::vector<float> p5_bg;
        const Status s5 =
            pool_rknn_output_pair( eng, opts.p5_output_idx, lb_foa, lb_bg, sum.bg_disjoint, p5_foa, p5_bg );
        if ( !s5.ok() )
            return s5;
        const Status cf = light_ai::tools::concat_and_l2_norm( p4_foa, p5_foa, p4p5_foa );
        if ( !cf.ok() )
            return cf;
        if ( sum.bg_disjoint )
        {
            const Status cb = light_ai::tools::concat_and_l2_norm( p4_bg, p5_bg, p4p5_bg );
            if ( !cb.ok() )
                return cb;
        }
    }
    rec.p4_vec_foa = std::move( p4_foa );
    rec.p4_vec_bg = std::move( p4_bg );
    rec.p4p5_vec_foa = std::move( p4p5_foa );
    rec.p4p5_vec_bg = std::move( p4p5_bg );
    return {};
}

Status run_rknn_feature_extraction( const DumpCliOptions& opts,
                                    const std::vector<uint8_t>& rgb640,
                                    const LbGeom& keyframe_lb,
                                    const ClipFoaSummary& sum,
                                    const Log& log,
                                    ClipDumpRecord& rec )
{
    if ( opts.rknn_path.empty() )
        return {};
    if ( opts.p4_output_idx < 0 )
        return make_status( Errc::Invalid, "--rknn requires explicit --p4-output-idx <idx> for P4 feature tensor" );
    try
    {
        RknnEngine eng( opts.rknn_path.c_str(), log );
        const Status mst = eng.set_core_mask( RKNN_NPU_CORE_0_1 );
        if ( !mst.ok() )
            return mst;
        const Status ist = eng.setup_io( true, 1, InputLayout::Rgb888Image, false );
        if ( !ist.ok() )
            return ist;
        const TensorRef in_ref = eng.input_tensor( 0 );
        constexpr std::size_t expected_rgb640_bytes = 640u * 640u * 3u;
        if ( in_ref.data == nullptr || in_ref.size != expected_rgb640_bytes || rgb640.size() != in_ref.size )
            return make_status( Errc::Invalid, "RKNN input tensor size mismatch with 640x640 RGB888" );
        std::memcpy( in_ref.data, rgb640.data(), in_ref.size );
        eng.sync_input_to_device( 0 );
        const Status rst = eng.run();
        if ( !rst.ok() )
            return rst;
        return pool_rknn_p4_p5( eng, opts, keyframe_lb, sum, rec );
    }
    catch ( const std::runtime_error& e )
    {
        return make_status( Errc::Failed, e.what() );
    }
}
#endif

Status write_json_atomic( const std::string& out_json_path, const std::string& json_text )
{
    const std::filesystem::path out_path( out_json_path );
    const std::filesystem::path tmp_path( out_json_path + ".tmp" );
    std::error_code rm_ec {};
    {
        std::ofstream ofs( tmp_path, std::ios::binary | std::ios::trunc );
        if ( !ofs )
            return make_status( Errc::Failed, "failed to open temporary --out-json" );
        ofs << json_text;
        ofs.flush();
        ofs.close();
        if ( !ofs )
        {
            std::filesystem::remove( tmp_path, rm_ec );
            return make_status( Errc::Failed, "failed to flush/close temporary --out-json" );
        }
    }
    std::error_code ren_ec {};
    std::filesystem::rename( tmp_path, out_path, ren_ec );
    if ( ren_ec )
    {
        std::filesystem::remove( tmp_path, rm_ec );
        return make_status( Errc::Failed, "failed to atomically rename temporary --out-json" );
    }
    return {};
}

Status load_dump_input_frames( const DumpCliOptions& opts,
                               ClipFoaConfig& fcfg,
                               std::vector<std::vector<uint8_t>>& y8_frames,
                               std::vector<uint8_t>& keyframe_rgb640,
                               LbGeom& keyframe_lb,
                               uint32_t& keyframe_idx )
{
    if ( !opts.y8_path.empty() )
    {
        const Status st = load_y8_frames_from_file( opts.y8_path, opts.width, opts.height, opts.max_frames, y8_frames );
        if ( !st.ok() )
            return st;
        keyframe_idx = light_ai::tools::select_keyframe_index( y8_frames.size() );
        return {};
    }
#ifdef LIGHT_AI_HAS_AV
    if ( !opts.video_path.empty() )
    {
        DecodedClip clip {};
        const Status st = decode_video_clip_av( opts.video_path, opts.max_frames, clip );
        if ( !st.ok() )
            return st;
        fcfg.src_w = clip.width;
        fcfg.src_h = clip.height;
        fcfg.fps = clip.fps;
        y8_frames = std::move( clip.y8_frames );
        keyframe_rgb640 = std::move( clip.keyframe_rgb640 );
        keyframe_lb = clip.keyframe_lb;
        keyframe_idx = clip.keyframe_idx;
        return {};
    }
#else
    static_cast<void>( fcfg );
    static_cast<void>( keyframe_rgb640 );
    static_cast<void>( keyframe_lb );
    if ( !opts.video_path.empty() )
        return make_status( Errc::Unsupported, "built without LIGHT_AI_HAS_AV; use --y8-in on host" );
#endif
    return {};
}

Status execute_dump( const DumpCliOptions& opts, const Log& log )
{
    std::vector<std::vector<uint8_t>> y8_frames;
    std::vector<uint8_t> keyframe_rgb640;
    LbGeom keyframe_lb { 0, 640, 0, 640 };
    uint32_t keyframe_idx = 0u;
    ClipFoaConfig fcfg {};
    fcfg.src_w = static_cast<int>( opts.width );
    fcfg.src_h = static_cast<int>( opts.height );
    fcfg.fps = opts.meta.fps;
    fcfg.bg_seed = opts.bg_seed;

    const Status lst = load_dump_input_frames( opts, fcfg, y8_frames, keyframe_rgb640, keyframe_lb, keyframe_idx );
    if ( !lst.ok() )
        return lst;

    ClipFoaSummary sum {};
    const Status fst = light_ai::tools::run_real_foa_on_y8_sequence( y8_frames, fcfg, keyframe_idx, sum );
    if ( !fst.ok() )
        return fst;

    const std::string& src_path = !opts.video_path.empty() ? opts.video_path : opts.y8_path;
    std::string src_sha256;
    const Status hst = light_ai::tools::compute_file_sha256_hex( src_path, src_sha256 );
    if ( !hst.ok() )
        return hst;

    ClipDumpRecord rec = opts.meta;
    rec.source_path = src_path;
    rec.keyframe_idx = keyframe_idx;
    rec.source_sha256 = std::move( src_sha256 );
    rec.num_frames = sum.total_frames;
    rec.fps = fcfg.fps;
    rec.foa_fallback_full = sum.foa_fallback_full;
    rec.bg_disjoint = sum.bg_disjoint;
    rec.bg_foa_iou = sum.bg_foa_iou;
    rec.foa_bbox = sum.foa_bbox;
    rec.bg_random_bbox = sum.bg_random_bbox;
    rec.foa_bbox_area = sum.foa_bbox_area;
    rec.bg_bbox_area = sum.bg_bbox_area;

    const Status pst = pool_offline_p4_bin( opts, sum, rec );
    if ( !pst.ok() )
        return pst;

#ifdef LIGHT_AI_HAS_RKNN
    if ( !opts.rknn_path.empty() )
    {
        const Status rst = run_rknn_feature_extraction( opts, keyframe_rgb640, keyframe_lb, sum, log, rec );
        if ( !rst.ok() )
            return rst;
    }
#else
    static_cast<void>( keyframe_rgb640 );
    static_cast<void>( keyframe_lb );
    static_cast<void>( log );
    if ( !opts.rknn_path.empty() )
        return make_status( Errc::Unsupported, "built without LIGHT_AI_HAS_RKNN; use --p4-bin on host" );
#endif

    std::string json_text;
    const Status jst = light_ai::tools::format_sample_record_json( rec, json_text );
    if ( !jst.ok() )
        return jst;
    return write_json_atomic( opts.out_json_path, json_text );
}

}  // namespace

int main( const int argc, char* const* const argv )
{
    DumpCliOptions opts {};
    const DumpCliAction action = parse_cli( argc, argv, opts, std::cerr );
    if ( action == DumpCliAction::Help )
    {
        print_usage( std::cout );
        return 0;
    }
    if ( action == DumpCliAction::Error )
    {
        print_usage( std::cerr );
        return 2;
    }

    light_ai::platform::AsyncLogSink async_sink( std::cout, std::cerr );
    const Log log( async_sink.sink_fn(), Log::Level::Info );
    pin_current_thread_to_little_cores( "vision_foa_feature_dump", log );

#ifdef LIGHT_AI_HAS_AV
    const Status rpath_st = light_ai::sys::verify_ffmpeg_rpath( LIGHT_AI_DEPS_LIB_PREFIX, log, true );
    if ( !rpath_st.ok() )
    {
        std::cerr << "vision_foa_feature_dump: FFmpeg DT_RPATH verification failed: " << rpath_st << '\n';
        return 2;
    }
#endif

    const Status st = execute_dump( opts, log );
    if ( !st.ok() )
    {
        std::cerr << "vision_foa_feature_dump: error: " << st << '\n';
        return 2;
    }
    return 0;
}
