#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <thread>

extern "C"
{
#include <libavcodec/avcodec.h>
#include <libavutil/dict.h>
#include <libavutil/error.h>
#include <libavutil/pixfmt.h>
}

#include "net/av_common.hpp"  // av_err_str
#include "core/log.hpp"
#include "core/param_set_cache.hpp"  // annexb::is_idr
#include "net/h264_encoder.hpp"
#include "net/stream_color.hpp"

namespace
{
    // RAII guard for avcodec_open2 option dictionary.
    struct AvDictGuard
    {
        AvDictGuard() = default;
        ~AvDictGuard() { av_dict_free( &d ); }
        AvDictGuard( const AvDictGuard& ) = delete;
        AvDictGuard& operator=( const AvDictGuard& ) = delete;

        AVDictionary* d = nullptr;
    };
}  // namespace

H264Encoder::H264Encoder( const EncoderConfig& cfg, const Log& log ) : log_( log ), pts_( cfg.vfr() )
{
    const AVCodec* codec = avcodec_find_encoder_by_name( "h264_rkmpp" );
    if ( !codec )
        throw std::runtime_error( "net encoder: h264_rkmpp not found in this ffmpeg" );
    auto* ctx = avcodec_alloc_context3( codec );
    if ( !ctx )
        throw std::runtime_error( "net encoder: avcodec_alloc_context3 failed" );
    ctx_ = ctx;
    ctx->width = cfg.layout.w;
    ctx->height = cfg.layout.h;
    // DRM_PRIME input: the wrapper takes the frame as a DRM descriptor and
    // imports our dma-buf by fd (rkmpp_submit_frame, DRM_PRIME branch) -
    // zero CPU pixel copies. sw_pix_fmt carries the underlying NV12: the
    // wrapper derives MPP_FMT_YUV420SP from it while pix_fmt is the hw
    // container. With DRM_PRIME the wrapper skips creating its own
    // hwdevice/hwframes pools entirely (encode_init returns early).
    ctx->pix_fmt = AV_PIX_FMT_DRM_PRIME;
    ctx->sw_pix_fmt = AV_PIX_FMT_NV12;
    // The SPS VUI: set before avcodec_open2(), where the wrapper hands the
    // four fields to MPP, which writes them into the SPS it generates.
    ctx->color_range = stream_color::kRange;
    ctx->colorspace = stream_color::kMatrix;
    ctx->color_primaries = stream_color::kPrimaries;
    ctx->color_trc = stream_color::kTransfer;
    // net-fps 0 = follow the source. The codec gets the native
    // MPEG-TS time base (1/90000) and stamps pts from the real publish
    // times (VFR): single view follows every publish, multi-view the fastest
    // source up to ~30 (EncodePacer). The auto GOP is 30 frames (about one
    // second at 30 fps) for a late joiner; --net-gop overrides it.
    // CFR keeps the legacy 1/fps setup verbatim.
    ctx->time_base = cfg.vfr() ? AVRational { 1, 90000 } : AVRational { 1, cfg.fps };
    // VFR: rc still needs a numeric fps — 0/1 reaches MPP as the auto
    // marker (65535) and the CBR per-frame budget collapses (stream
    // dries to ~83 kbps). EncoderConfig::nominal_fps() is 30 for rate
    // control, so h264_rkmpp allocates bit_rate / 30 per frame: output
    // holds about net_bitrate at 30 fps and scales with the paced rate
    // below it (e.g. ~20/30 = 2/3 of net_bitrate at 20 fps).
    ctx->framerate = AVRational { cfg.nominal_fps(), 1 };
    ctx->bit_rate = cfg.bit_rate();
    // gop_size reaches MPP as rc:gop (rkmpp_set_enc_cfg):
    // a captured stream shows I-frames every gop + 1 frames.
    ctx->gop_size = cfg.gop();
    ctx->max_b_frames = 0;  // no reorder: minimal latency
    // Synchronous MPP output collection per frame: prevents rkmppenc from holding
    // 4-5 DRM buffers in flight concurrently with RGA writes and cuts latency by 4 frames.
    ctx->flags |= AV_CODEC_FLAG_LOW_DELAY;
    // Rate control: pass standard AVOption rc_mode=CBR to h264_rkmpp (no private
    // ABI mirror needed). Unconsumed options stay in opts and are logged cleanly.
    AvDictGuard opts;
    const bool rc_opt_set = ( av_dict_set( &opts.d, "rc_mode", "CBR", 0 ) >= 0 );
    if ( avcodec_open2( ctx, codec, &opts.d ) < 0 )
    {
        avcodec_free_context( &ctx_ );
        throw std::runtime_error( "net encoder: avcodec_open2(h264_rkmpp) failed" );
    }
    if ( rc_opt_set && av_dict_get( opts.d, "rc_mode", nullptr, 0 ) == nullptr )
        log_.info() << "enc: rc mode CBR applied via rc_mode option\n";
    else
        log_.info() << "enc: rc_mode=CBR unavailable or unconsumed, encoder default stays\n";
    log_.info() << "enc: h264_rkmpp open: " << cfg.layout.w << 'x' << cfg.layout.h << ", " << cfg.kbps()
                << " kbps, nominal " << cfg.nominal_fps() << " fps, gop " << ctx->gop_size << '\n';
    if ( cfg.vfr() )
        log_.info() << "enc: VFR follow-source mode: time_base 1/90000, pts from publish times\n";
}

H264Encoder::~H264Encoder()
{
    if ( ctx_ )
    {
        drain();
        avcodec_free_context( &ctx_ );
    }
}

void H264Encoder::drain()
{
    // Drain the encoder: send EOF and collect EVERY pending packet
    // until AVERROR_EOF, so the rkmpp wrapper releases its
    // queued MppFrames while its own MPP context is still alive.
    // Without the flush the wrapper tears down its pools first and
    // then runs mpp_frame_deinit on the leftovers — "non-positive
    // ref_count" / "invalid mem pool ptr" at exit.
    // Drain only if the codec ever accepted a frame: EOF on an idle
    // encoder makes the wrapper's flush path touch an already-torn-down
    // MPP pool ("invalid mem pool ptr" at exit, idle-run case).
    if ( total_frames_sent_ == 0 )
        return;
    // AV_CODEC_FLAG_LOW_DELAY is already set before avcodec_open2(), so rkmppenc
    // drains synchronously (MPP_TIMEOUT_BLOCK) without mutating ctx_->flags post-open.
    // Note: collect_pending()'s 512x1 ms EAGAIN bound assumes MPP responds rather than
    // wedges indefinitely, which is accepted here at teardown once frames were sent.
    send_eof();
    // Telemetry: pulled / eof / eagains make the drain outcome
    // visible for the shutdown-print investigation.
    const DrainTally tally = collect_pending();
    Log::Line line = log_.info();
    line << "enc: drain: " << tally.pulled << " packet(s), " << ( tally.eof ? "EOF reached" : "NO EOF (EAGAIN x" );
    if ( !tally.eof )
        line << tally.eagains << ")";
    line << "\n";
}

// Blocking drain (AV_CODEC_FLAG_LOW_DELAY is active): EAGAIN during flush
// means frames are still in flight, not "done". Stopping early would leave
// queued frames + EOS inside MPP so mpp_destroy tears down live packets
// ("mpp_meta: put_meta negative ref_count" /
// "mpp_mem_pool ... caller mpp_packet_deinit" at exit).
// Bounded: the encoder holds at most kSlots frames and
// codes ~1-2 ms each, so the guards below can never loop
// forever.
// EOF must reach the wrapper: on EAGAIN from send (input
// queue full) pull one output packet out first, then retry
// the EOF.
void H264Encoder::send_eof()
{
    AVPacket* pkt = pkt_.get();
    for ( int attempt = 0; attempt < 8; ++attempt )
    {
        if ( avcodec_send_frame( ctx_, nullptr ) == 0 )
            break;
        if ( avcodec_receive_packet( ctx_, pkt ) == 0 )
        {
            av_packet_unref( pkt );
            continue;
        }
        break;  // non-EAGAIN error: drain only as far as it goes
    }
}

// Drain until EOF; EAGAIN here = async frames in flight (see send_eof).
H264Encoder::DrainTally H264Encoder::collect_pending()
{
    AVPacket* pkt = pkt_.get();
    DrainTally tally;
    for ( int guard = 0; guard < 512; ++guard )
    {
        const int r = avcodec_receive_packet( ctx_, pkt );
        if ( r == 0 )
        {
            av_packet_unref( pkt );
            ++tally.pulled;
            continue;
        }
        if ( r == AVERROR_EOF )
        {
            tally.eof = true;
            break;
        }
        if ( r == AVERROR( EAGAIN ) )
        {
            ++tally.eagains;
            std::this_thread::sleep_for( std::chrono::milliseconds( 1 ) );
            continue;
        }
        log_.warn() << "enc: drain receive error, residual frames possible\n";
        break;
    }
    return tally;
}

Status H264Encoder::encode( AVFrame* fr, int64_t ts_us, const NetSessionGate::Session& s, PacketQueue& queue )
{
    // A new session (its first encode): the pts restart from zero with
    // the session's step, and its first frame is an IDR -- a TCP viewer
    // and a UDP (re)open alike, so a UDP receiver that stayed listening
    // across a reopen resumes at once instead of at the next GOP boundary.
    prepare_frame_idr( s );
    const bool forcing_idr = force_idr_;
    int64_t fpts = 0;
    fr->pts = pts_.next_frame_pts( ts_us, session_frames_sent_, fpts, forcing_idr );

    // Force an IDR frame through standard FFmpeg AVFrame::pict_type
    // (handled directly by h264_rkmpp via MPP_ENC_SET_IDR_FRAME), with the
    // matching AV_FRAME_FLAG_KEY. fr is reused: both are cleared otherwise.
    if ( force_idr_ )
    {
        force_idr_ = false;
        fr->pict_type = AV_PICTURE_TYPE_I;
        fr->flags |= AV_FRAME_FLAG_KEY;
    }
    else
    {
        fr->pict_type = AV_PICTURE_TYPE_NONE;
        fr->flags &= ~AV_FRAME_FLAG_KEY;
    }

    // EAGAIN from send = the rkmpp input queue is temporarily full
    // under a VFR clump. The FFmpeg contract: pull one output
    // packet out first, then retry the send (the dtor flush loop uses
    // the same pattern for EOF). Was: fatal -> a full stream
    // session restart over a transient backpressure.
    AVPacket* pkt = pkt_.get();
    int ret = 0;
    bool submitted = false;
    for ( int attempt = 0; attempt < 8; ++attempt )
    {
        ret = avcodec_send_frame( ctx_, fr );
        if ( ret == 0 )
        {
            submitted = true;
            break;
        }
        if ( ret != AVERROR( EAGAIN ) )
            break;
        ++eagain_cnt_;
        if ( avcodec_receive_packet( ctx_, pkt ) < 0 )
            break;  // nothing ready to drain: bounded retries exhausted
        enqueue( s.stream_index, has_prev_fpts_ ? prev_fpts_ : fpts, queue );
    }
    if ( ret < 0 && ret != AVERROR( EAGAIN ) )
    {
        log_.error() << "enc: send_frame: " << av_err_str( ret ) << '\n';
        return sdk_status( Errc::Failed, "send_frame", ret );
    }
    if ( !submitted )
    {
        // Queue still full with no output to drain: drop the frame
        // instead of tearing the session. IDR on the next frame keeps
        // the stream decodable; advance() keeps the CFR pts monotonic,
        // session_frames_sent_ stays put (the frame was never encoded).
        log_.warn() << "enc: send_frame: input queue full, frame dropped, IDR next frame\n";
        force_idr_ = true;
        pts_.on_submit_failed( forcing_idr );
        pts_.advance();
        return {};
    }
    ++total_frames_sent_;  // before receive: a failure there still leaves MPP busy

    ret = avcodec_receive_packet( ctx_, pkt );
    while ( ret >= 0 )  // drains the burst; EAGAIN/EOF end it
    {
        enqueue( s.stream_index, fpts, queue );
        ret = avcodec_receive_packet( ctx_, pkt );
    }
    if ( ret != AVERROR( EAGAIN ) && ret != AVERROR_EOF )
    {
        log_.error() << "enc: receive_packet: " << av_err_str( ret ) << '\n';
        return sdk_status( Errc::Failed, "receive_packet", ret );
    }
    prev_fpts_ = fpts;
    has_prev_fpts_ = true;
    pts_.advance();
    ++session_frames_sent_;
    return {};
}

// One finished encoder packet -> the queue for the serve thread to mux.
// Shared by the EAGAIN retry and the post-send drain in encode(): the
// pipeline thread never touches the network (av_packet_move_ref, zero
// per-frame heap allocs).
Status H264Encoder::drain_ready( const NetSessionGate::Session& s, PacketQueue& queue )
{
    AVPacket* const pkt = pkt_.get();
    const bool stale_epoch = ( s.epoch != seen_epoch_ || !has_prev_fpts_ );
    int ret = avcodec_receive_packet( ctx_, pkt );
    while ( ret == 0 )
    {
        if ( stale_epoch )
            av_packet_unref( pkt );
        else
            enqueue( s.stream_index, prev_fpts_, queue );
        ret = avcodec_receive_packet( ctx_, pkt );
    }
    if ( ret != AVERROR( EAGAIN ) && ret != AVERROR_EOF )
    {
        log_.error() << "enc: drain_ready: " << av_err_str( ret ) << '\n';
        return sdk_status( Errc::Failed, "drain_ready", ret );
    }
    return {};
}

void H264Encoder::prepare_frame_idr( const NetSessionGate::Session& s ) noexcept
{
    if ( s.epoch != seen_epoch_ )
    {
        seen_epoch_ = s.epoch;
        pts_.on_epoch( s.frame_step );
        session_frames_sent_ = 0;
        force_idr_ = true;
        has_flush_idr_ = false;
        pending_flush_idr_ = false;
        prev_fpts_ = 0;
        has_prev_fpts_ = false;
        return;
    }
    if ( !pending_flush_idr_ )
        return;
    const auto now = std::chrono::steady_clock::now();
    constexpr auto flush_idr_cooldown = std::chrono::milliseconds( 750 );
    if ( has_flush_idr_ && ( now - last_flush_idr_at_ ) < flush_idr_cooldown )
        return;
    force_idr_ = true;
    pending_flush_idr_ = false;
    last_flush_idr_at_ = now;
    has_flush_idr_ = true;
}

void H264Encoder::enqueue( int stream_index, int64_t fpts, PacketQueue& queue )
{
    AVPacket* pkt = pkt_.get();
    int64_t ts = 0;
    const bool has_pts = ( pkt->pts != AV_NOPTS_VALUE );
    const int64_t raw_pkt_pts = pkt->pts;
    const bool is_key = is_key_av_packet( pkt );
    if ( !pts_.stamp_packet( has_pts, raw_pkt_pts, is_key, fpts, ts ) )
    {
        av_packet_unref( pkt );
        return;
    }
    pkt->stream_index = stream_index;
    pkt->pts = pkt->dts = ts;
    // Overflow = serve() stalled (slow viewer / Wi-Fi burst): the queue
    // flushed itself and re-armed its key gate (core/packet_queue.hpp);
    // an IDR on the next frame makes the gap one frame, not a full GOP.
    const PacketQueue::Pushed pu = queue.push( pkt_.slot(), packet_queue_now_us(), [&]( AVPacket*& p, int flushed ) {
        if ( is_key )
        {
            const int64_t rebased_ts = pts_.rebase_flushed_key( has_pts, raw_pkt_pts, fpts, flushed );
            p->pts = p->dts = rebased_ts;
            return;
        }
        pts_.on_queue_flush( false, flushed );
    } );
    if ( pu.flushed > 0 )
    {
        ++q_flush_cnt_;
        if ( is_key )
        {
            log_.warn() << "enc: packet queue flushed " << pu.flushed << " pkts (drop " << pu.drops
                        << "), keyframe already queued\n";
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        constexpr auto flush_idr_cooldown = std::chrono::milliseconds( 750 );
        if ( !has_flush_idr_ || ( now - last_flush_idr_at_ ) >= flush_idr_cooldown )
        {
            force_idr_ = true;
            last_flush_idr_at_ = now;
            has_flush_idr_ = true;
            log_.warn() << "enc: packet queue flushed " << pu.flushed << " pkts (drop " << pu.drops
                        << "), IDR next frame\n";
            return;
        }
        pending_flush_idr_ = true;
        log_.warn() << "enc: packet queue flushed " << pu.flushed << " pkts (drop " << pu.drops
                    << "), IDR deferred (cooldown)\n";
    }
}
