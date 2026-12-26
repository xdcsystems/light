#include <algorithm>
#include <cerrno>
#include <chrono>
#include <iterator>
#include <limits>
#include <mutex>
#include <new>
#include <poll.h>
#include <system_error>
#include <thread>
#include <utility>

extern "C"
{
#include <libavcodec/bsf.h>
#include <libavcodec/packet.h>
#include <libavformat/avformat.h>
#include <libavutil/dict.h>
#include <libavutil/error.h>
#include <libavutil/mathematics.h>
}

#include "source/net_rtsp_source.hpp"
#include "core/log.hpp"
#include "core/perf_clock.hpp"
#include "net/av_dict_guard.hpp"
#include "source/source_types.hpp"  // dequeue_status
#include "sys/cpu_affinity.hpp"

namespace
{
    constexpr int64_t ms_to_us( int ms ) noexcept
    {
        return int64_t { ms } * 1000;
    }

    bool raised( const std::atomic<const std::atomic<bool>*>& flag ) noexcept
    {
        const std::atomic<bool>* p = flag.load( std::memory_order_acquire );
        return p != nullptr && p->load( std::memory_order_acquire );
    }

    bool rtsp_cancelled( const RtspInterruptGate& g ) noexcept
    {
        return g.worker_stop.load( std::memory_order_acquire ) || raised( g.stop ) ||
               ( g.attaching && raised( g.prober_quit ) );
    }

    // AVIOInterruptCB: non-zero ends the blocking libavformat call.
    // NOLINTNEXTLINE(misc-const-correctness): AVIOInterruptCB fixes the callback type, opaque is void*
    int interrupt_cb( void* opaque )
    {
        return static_cast<const RtspInterruptGate*>( opaque )->expired() ? 1 : 0;
    }

    // The url without the user:password part, for the log.
    std::string shown_url( const std::string& url )
    {
        const size_t host = url.find( "//" );
        const size_t path = host == std::string::npos ? std::string::npos : url.find( '/', host + 2 );
        const size_t at = url.rfind( '@', path );
        if ( host == std::string::npos || at == std::string::npos || at < host )
            return url;
        return url.substr( 0, host + 2 ) + "***" + url.substr( at );
    }

    // The errors of avformat_open_input() that say nobody is there: another transport cannot help.
    bool nobody_there( int rc ) noexcept
    {
        switch ( rc )
        {
            case AVERROR( ECONNREFUSED ):
            case AVERROR( EHOSTUNREACH ):
            case AVERROR( ENETUNREACH ):
            case AVERROR( ETIMEDOUT ):
            case AVERROR_HTTP_NOT_FOUND:
            case AVERROR_EXIT:
                return true;
            default:
                return false;
        }
    }

    // The YUV -> RGB mode from the VUI. librga has no BT.709 full-range mode. A
    // phone may signal limited range with the RGB matrix: no usable matrix, so
    // as with an unspecified one, by the picture height (HD from 720).
    rga_limits::YuvColorMode yuv_color_mode( MppFrameColorRange range, MppFrameColorSpace space, int h ) noexcept
    {
        if ( range == MPP_FRAME_RANGE_JPEG )
            return rga_limits::YuvColorMode::Bt601Full;
        switch ( space )
        {
            case MPP_FRAME_SPC_BT709:
                return rga_limits::YuvColorMode::Bt709Limited;
            case MPP_FRAME_SPC_SMPTE170M:
            case MPP_FRAME_SPC_BT470BG:
                return rga_limits::YuvColorMode::Bt601Limited;
            default:
                return h >= 720 ? rga_limits::YuvColorMode::Bt709Limited : rga_limits::YuvColorMode::Bt601Limited;
        }
    }

    const char* color_mode_name( rga_limits::YuvColorMode mode ) noexcept
    {
        switch ( mode )
        {
            case rga_limits::YuvColorMode::Bt601Full:
                return "Bt601Full";
            case rga_limits::YuvColorMode::Bt601Limited:
                return "Bt601Limited";
            case rga_limits::YuvColorMode::Bt709Limited:
                return "Bt709Limited";
        }
        return "?";
    }

    const char* transport_name( bool tcp ) noexcept
    {
        return tcp ? "tcp" : "udp";
    }
}  // namespace

bool RtspInterruptGate::expired() const noexcept
{
    if ( !closing )
    {
        if ( worker_stop.load( std::memory_order_acquire ) || raised( stop ) )
            return true;
        if ( attaching && raised( prober_quit ) )
            return true;
    }
    return steady_now_us() > deadline_us;
}

Status NetRtspSource::setup_device( const std::string& url )
{
    teardown();
    const auto warn = [&]( const Status& st ) {
        log_.warn() << "net-src: " << shown_url( url ) << ": " << st << '\n';
        return st;
    };
    if ( url.compare( 0, 7, "rtsp://" ) != 0 || url.size() <= 7 )
        return warn( make_status( Errc::Invalid, "not an rtsp:// url" ) );
    if ( !event_fd_.open() )
        return warn( errno_status( Errc::Failed, "eventfd failed", errno ) );
    gate_.worker_stop.store( false, std::memory_order_release );
    gate_.attaching = true;
    Status st;
    switch ( transport_ )
    {
        case RtspTransport::Tcp:
            st = connect_and_prime( url, true );
            break;
        case RtspTransport::Udp:
            st = connect_and_prime( url, false );
            break;
        case RtspTransport::Auto:
        {
            st = connect_and_prime( url, false );
            const bool cancelled = raised( gate_.stop ) || raised( gate_.prober_quit );
            if ( !st.ok() && st.code() != Errc::Absent && !cancelled )
            {
                log_.warn() << "net-src: " << shown_url( url ) << ": rtsp over udp: " << st << " - trying tcp\n";
                st = connect_and_prime( url, true );
            }
            break;
        }
    }
    if ( !st.ok() )
    {
        teardown();
        return warn( st );
    }
    log_.info() << "net-src: connected " << shown_url( url ) << " (" << width_ << 'x' << height_
                << "), rtsp transport=" << transport_name( tcp_ ) << '\n';
    return {};
}

Status NetRtspSource::connect_and_prime( const std::string& url, bool tcp )
{
    close_session();
    tcp_ = tcp;
    try
    {
        au_.reserve( kAuReserveBytes );
    }
    catch ( const std::bad_alloc& )
    {
        return make_status( Errc::NoMemory, "rtsp unit buffer alloc failed" );
    }
    if ( jitter_ms_ > 0 )
    {
        // Once per session: the paced loop does not allocate.
        if ( const Status st = jitter_ring_.init( jitter_ms_ ); !st.ok() )
            return st;
        try
        {
            // As a slot: pop() swaps the two buffers.
            pace_au_.reserve( RtspJitterPacer::kDefaultSlotReserve );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "rtsp unit buffer alloc failed" );
        }
    }
    // One access unit per packet: av_read_frame() hands out whole units.
    if ( const Status st = dec_.init( false ); !st.ok() )
        return st;
    if ( const Status st = open_demuxer( url, tcp ); !st.ok() )
        return st;
    if ( const Status st = setup_stream(); !st.ok() )
        return st;
    return prime();
}

Status NetRtspSource::open_demuxer( const std::string& url, bool tcp )
{
    fmt_ = avformat_alloc_context();
    if ( fmt_ == nullptr )
        return make_status( Errc::NoMemory, "avformat_alloc_context failed" );
    fmt_->interrupt_callback = AVIOInterruptCB { interrupt_cb, &gate_ };

    AvDictGuard opts;
    opts.set( "rtsp_transport", transport_name( tcp ) );
    opts.set( "allowed_media_types", "video" );  // no SETUP of an audio track
    opts.set( "fflags", "nobuffer" );
    opts.set( "flags", "low_delay" );  // a codec flag: the RTSP demuxer leaves it unused
    opts.set_int( "timeout", ms_to_us( kReadTimeoutMs ) );  // socket I/O, microseconds
    gate_.deadline_us = steady_now_us() + ms_to_us( kOpenTimeoutMs );
    // On a failure avformat_open_input() frees the context and sets fmt_ to nullptr.
    const int rc = avformat_open_input( &fmt_, url.c_str(), nullptr, &opts.d );
    if ( rc < 0 )
        return sdk_status( nobody_there( rc ) ? Errc::Absent : Errc::Failed, "rtsp open failed", rc );
    return {};
}

Status NetRtspSource::setup_stream()
{
    // No avformat_find_stream_info(): the SDP names the codec and the 90 kHz time base, the decoder reports the size.
    int index = -1;
    for ( unsigned i = 0; i < fmt_->nb_streams && index < 0; ++i )
    {
        const AVCodecParameters* par = fmt_->streams[i]->codecpar;
        if ( par->codec_type == AVMEDIA_TYPE_VIDEO && par->codec_id == AV_CODEC_ID_H264 )
            index = static_cast<int>( i );
    }
    if ( index < 0 )
        return make_status( Errc::Unsupported, "rtsp: no H.264 video stream" );
    video_index_ = index;

    const AVCodecParameters* par = fmt_->streams[index]->codecpar;
    const bool avcc = par->extradata != nullptr && par->extradata_size > 0 && par->extradata[0] == 1;
    if ( avcc )
    {
        if ( const Status st = setup_bsf( index ); !st.ok() )
            return st;
        par = bsf_->par_out;
    }
    if ( par->extradata != nullptr && par->extradata_size > 0 )
    {
        try
        {
            headers_.assign( par->extradata, par->extradata + par->extradata_size );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "rtsp parameter sets alloc failed" );
        }
    }
    pkt_ = av_packet_alloc();
    if ( pkt_ == nullptr )
        return make_status( Errc::NoMemory, "av_packet_alloc failed" );
    return {};
}

Status NetRtspSource::setup_bsf( int index )
{
    const AVBitStreamFilter* filter = av_bsf_get_by_name( "h264_mp4toannexb" );
    if ( filter == nullptr )
        return make_status( Errc::Unsupported, "no h264_mp4toannexb filter" );
    if ( const int rc = av_bsf_alloc( filter, &bsf_ ); rc < 0 )
        return sdk_status( Errc::NoMemory, "av_bsf_alloc failed", rc );
    if ( const int rc = avcodec_parameters_copy( bsf_->par_in, fmt_->streams[index]->codecpar ); rc < 0 )
        return sdk_status( Errc::NoMemory, "avcodec_parameters_copy failed", rc );
    bsf_->time_base_in = fmt_->streams[index]->time_base;
    if ( const int rc = av_bsf_init( bsf_ ); rc < 0 )
        return sdk_status( Errc::Failed, "av_bsf_init failed", rc );
    return {};
}

bool NetRtspSource::has_picture() const noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    return latest_.fd >= 0;
}

Status NetRtspSource::prime()
{
    const int64_t start = steady_now_us();
    last_unit_us_ = start;
    Status st;
    bool got = false;
    while ( st.ok() && !got && !rtsp_cancelled( gate_ ) )
    {
        // Packets that arrive earn the longer wait: the key frame may be a GOP away.
        read_limit_us_ = start + ms_to_us( units_ == 0 ? kFirstUnitMs : kPrimeTimeoutMs );
        if ( steady_now_us() >= read_limit_us_ )
            return make_status( Errc::Timeout, units_ == 0 ? "rtsp: no video packet" : "rtsp: no decoded picture" );
        st = pump();
        got = has_picture();
    }
    if ( !got && st.ok() && rtsp_cancelled( gate_ ) )
        return make_status( Errc::Lost, "rtsp: prime interrupted" );
    return got ? Status {} : st;
}

void NetRtspSource::close_session() noexcept
{
    // The frames first: their buffers belong to the decoder's group.
    in_flight_.release();
    latest_.release();
    dec_.teardown();
    av_bsf_free( &bsf_ );
    av_packet_free( &pkt_ );
    if ( fmt_ != nullptr )
    {
        // TEARDOWN goes through the interrupt callback too: after a stop request it still gets kCloseTimeoutMs.
        gate_.closing = true;
        gate_.deadline_us = steady_now_us() + ms_to_us( kCloseTimeoutMs );
        avformat_close_input( &fmt_ );
        gate_.closing = false;
    }
    video_index_ = -1;
    // No thread runs: the hand-off of the paced mode starts over (the slot buffers stay).
    paced_ = false;
    rx_done_ = false;
    jitter_stop_ = false;
    rx_status_ = {};
    jitter_ring_.clear();
    pace_au_.clear();
    headers_.clear();
    au_.clear();
    clock_.reset();
    need_key_ = true;
    lost_ = false;
    latest_cap_us_ = -1;
    dropped_seen_ = 0;
    first_unit_us_ = 0;
    units_ = 0;
    unit_bytes_ = 0;
    pictures_ = 0;
    resyncs_ = 0;
    std::fill( std::begin( net_jitter_hist_ ), std::end( net_jitter_hist_ ), uint64_t { 0 } );
    max_net_jitter_us_ = 0;
    width_ = 0;
    height_ = 0;
    hor_stride_ = 0;
    ver_stride_ = 0;
    event_fd_.drain();
}

Status NetRtspSource::start() noexcept
{
    if ( fmt_ == nullptr || !event_fd_.valid() )
        return make_status( Errc::Failed, "rtsp start: not set up" );
    if ( worker_.joinable() )
        return {};
    gate_.attaching = false;
    read_limit_us_ = std::numeric_limits<int64_t>::max();
    last_unit_us_ = steady_now_us();
    // Before the threads: constant while they run.
    paced_ = jitter_ms_ > 0;
    rx_done_ = false;
    jitter_stop_ = false;
    rx_status_ = {};
    if ( paced_ )
    {
        if ( const Status st = pace_worker_.start<NetRtspSource, &NetRtspSource::pace_loop>( *this, kPaceStackBytes ); !st.ok() )
        {
            teardown();
            return st;
        }
    }
    try
    {
        worker_.start( [this] { worker_loop(); } );
    }
    catch ( const std::system_error& )
    {
        teardown();
        return make_status( Errc::Failed, "rtsp: the worker thread did not start" );
    }
    catch ( const std::bad_alloc& )
    {
        teardown();
        return make_status( Errc::NoMemory, "rtsp: no memory for the worker thread" );
    }
    return {};
}

void NetRtspSource::teardown() noexcept
{
    gate_.worker_stop.store( true, std::memory_order_release );
    // Without a pacer nobody waits on the buffer.
    if ( pace_worker_.joinable() )
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( jitter_mx_ );
        jitter_stop_ = true;
        jitter_cv_.notify_all();
    }
    const bool ran = worker_.joinable();
    worker_.join();
    pace_worker_.join();
    if ( ran )
        log_session_summary();
    close_session();
    aux_pool_.reset();
    aux_bytes_ = 0;
    event_fd_.close();
}

void NetRtspSource::log_session_summary() const noexcept
{
    const int64_t span_us = last_unit_us_ - first_unit_us_;
    // bits per millisecond == kbit/s
    const uint64_t kbps = span_us >= 1000 ? unit_bytes_ * 8U / static_cast<uint64_t>( span_us / 1000 ) : 0U;
    Log::Line line = log_.info();
    line << "rtsp: session closed: transport=" << transport_name( tcp_ ) << " units=" << units_ << " bytes=" << unit_bytes_
         << " span_ms=" << span_us / 1000 << " kbps=" << kbps << " pictures=" << pictures_ << " superseded_total=" << superseded_
         << " resyncs=" << resyncs_ << " dropped=" << dec_.dropped() << " clock_resyncs=" << clock_.resyncs()
         << " net_jitter_max_ms=" << max_net_jitter_us_ / 1000 << " net_jitter_hist=";
    for ( int b = 0; b < kNetJitterBuckets; ++b )
        line << ( b == 0 ? "" : "/" ) << net_jitter_hist_[b];
    line << " jitter_ms=" << jitter_ms_;
    if ( jitter_ms_ > 0 )
        line << " jitter_ff=" << jitter_ring_.fast_forwards() << " jitter_skip_idr=" << jitter_ring_.idr_skips()
             << " jitter_underrun=" << jitter_ring_.underruns() << " jitter_ovf_resync=" << jitter_ring_.overflow_resyncs()
             << " jitter_max_q=" << jitter_ring_.max_depth()
             << " jitter_buf_kb=" << ( jitter_ring_.reserved_bytes() + pace_au_.capacity() ) / 1024;
    line << '\n';
}

Status NetRtspSource::pump() noexcept
{
    gate_.deadline_us = std::min( steady_now_us() + ms_to_us( kReadTimeoutMs ), read_limit_us_ );
    const int rc = av_read_frame( fmt_, pkt_ );
    if ( rc == AVERROR( EAGAIN ) )
    {
        if ( rtsp_cancelled( gate_ ) )
            return make_status( Errc::Lost, "rtsp: read interrupted" );
        if ( steady_now_us() - last_unit_us_ > ms_to_us( kReadTimeoutMs ) )
            return make_status( Errc::Lost, "rtsp: no packet within the read timeout" );
        // Sleep: a rare EAGAIN of a demuxer that normally blocks; bounded by the read timeout above.
        std::this_thread::sleep_for( std::chrono::milliseconds( 1 ) );
        return {};
    }
    if ( rc < 0 )
        return sdk_status( Errc::Lost, "av_read_frame failed", rc );
    Status st;
    if ( pkt_->stream_index == video_index_ )
        st = on_video_packet( steady_now_us() );
    av_packet_unref( pkt_ );
    return st;
}

Status NetRtspSource::on_video_packet( int64_t recv_us ) noexcept
{
    if ( units_ == 0 )
        first_unit_us_ = recv_us;
    last_unit_us_ = recv_us;
    ++units_;
    unit_bytes_ += static_cast<uint64_t>( std::max( pkt_->size, 0 ) );
    if ( bsf_ == nullptr )
        return feed_unit( recv_us );
    // The filter takes the packet's data over; its output comes back in pkt_.
    if ( const int rc = av_bsf_send_packet( bsf_, pkt_ ); rc < 0 )
        return sdk_status( Errc::Lost, "av_bsf_send_packet failed", rc );
    Status st;
    int rc = av_bsf_receive_packet( bsf_, pkt_ );
    while ( st.ok() && rc == 0 )
    {
        st = feed_unit( recv_us );
        av_packet_unref( pkt_ );
        rc = av_bsf_receive_packet( bsf_, pkt_ );
    }
    if ( st.ok() && rc != AVERROR( EAGAIN ) )
        return sdk_status( Errc::Lost, "av_bsf_receive_packet failed", rc );
    return st;
}

Status NetRtspSource::feed_unit( int64_t recv_us ) noexcept
{
    if ( ( pkt_->flags & AV_PKT_FLAG_CORRUPT ) != 0 )
    {
        if ( paced_ )
            drop_queued();  // the pacer owns the decoder: it resets it
        else
            resync( "corrupt packet", make_status( Errc::Invalid, "flagged by the demuxer" ) );
        return {};
    }
    // The clock sees every unit, the skipped ones too.
    const int64_t pts_us = pkt_->pts == AV_NOPTS_VALUE
                                   ? int64_t { RtpClock::kNoPts }
                                   : av_rescale_q( pkt_->pts, fmt_->streams[video_index_]->time_base, AVRational { 1, 1000000 } );
    const int64_t cap_us = clock_.map( pts_us, recv_us );
    note_net_jitter( recv_us - cap_us );
    const auto size = static_cast<size_t>( std::max( pkt_->size, 0 ) );
    const bool is_key = ( pkt_->flags & AV_PKT_FLAG_KEY ) != 0;
    if ( !paced_ )
        return decode_unit( pkt_->data, size, cap_us, is_key );
    queue_unit( pkt_->data, size, cap_us, is_key );
    return {};
}

Status NetRtspSource::decode_unit( const uint8_t* data, size_t size, int64_t cap_us, bool is_key ) noexcept
{
    if ( size == 0 || ( need_key_ && !is_key ) )
        return {};
    if ( need_key_ && !headers_.empty() )
    {
        try
        {
            au_.assign( headers_.begin(), headers_.end() );
            au_.insert( au_.end(), data, data + size );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "rtsp unit buffer alloc failed" );
        }
        data = au_.data();
        size = au_.size();
    }
    Status session;
    const Status put = put_unit( data, size, cap_us, session );
    if ( !session.ok() )
        return session;
    if ( !put.ok() )
    {
        resync( "put_packet", put );
        return {};
    }
    need_key_ = false;
    return drain( cap_us );
}

void NetRtspSource::queue_unit( const uint8_t* data, size_t size, int64_t cap_us, bool is_key ) noexcept
{
    const PacedPush result = push_paced_unit( handoff(), data, size, cap_us, is_key );
    if ( result.pushed == RtspJitterPacer::Push::Rejected )
        log_.warn() << "rtsp: jitter buffer refused a unit of " << size << " bytes\n";
    // Once per session: the session summary counts the rest (jitter_ovf_resync).
    if ( result.first_overflow )
        log_.warn() << "rtsp: jitter buffer full with no key unit, decoder reset (is --rtsp-jitter-ms too long for the frame rate?)\n";
}

void NetRtspSource::drop_queued() noexcept
{
    drop_paced_units( handoff() );
}

void NetRtspSource::note_net_jitter( int64_t jitter_us ) noexcept
{
    // Under 0 only when RtpClock had to step past recv_us to stay increasing.
    const int64_t us = std::max<int64_t>( jitter_us, 0 );
    max_net_jitter_us_ = std::max( max_net_jitter_us_, us );
    ++net_jitter_hist_[std::min<int64_t>( us / kNetJitterStepUs, kNetJitterBuckets - 1 )];
}

Status NetRtspSource::put_unit( const uint8_t* data, size_t size, int64_t cap_us, Status& session ) noexcept
{
    Status put = dec_.put_packet( data, size, cap_us );
    for ( int tries = 1; tries < kPutTries && put.code() == Errc::Timeout && session.ok(); ++tries )
    {
        DecodedFrame frame;
        const Status gf = dec_.get_frame( frame );
        if ( gf.ok() && frame.fd >= 0 )
            session = accept( frame );
        if ( gf.code() == Errc::Unsupported || gf.code() == Errc::NoMemory )
            session = gf;
        if ( session.ok() )
            put = dec_.put_packet( data, size, cap_us );
    }
    return put;
}

Status NetRtspSource::drain( int64_t cap_us ) noexcept
{
    bool more = true;
    for ( int k = 0; k < kDrainMax && more; ++k )
    {
        DecodedFrame frame;
        const Status st = dec_.get_frame( frame );
        if ( st.code() == Errc::Unsupported || st.code() == Errc::NoMemory )
            return st;
        if ( !st.ok() && st.code() != Errc::Timeout )
        {
            resync( "get_frame", st );
            return {};
        }
        more = st.ok() && frame.fd >= 0 && frame.pts_us < cap_us;
        if ( st.ok() && frame.fd >= 0 )
        {
            if ( Status bad = accept( frame ); !bad.ok() )
                return bad;
        }
    }
    // A dropped picture breaks the references of the ones after it (and each of them would cost a full wait).
    if ( dec_.dropped() != dropped_seen_ )
    {
        dropped_seen_ = dec_.dropped();
        resync( "decoder dropped a picture", make_status( Errc::Invalid, "errinfo or discard" ) );
    }
    return {};
}

Status NetRtspSource::accept( DecodedFrame& frame ) noexcept
{
    const rga_limits::YuvColorMode mode = yuv_color_mode( frame.color_range, frame.color_space, frame.h );
    if ( width_ == 0 )
    {
        width_ = frame.w;
        height_ = frame.h;
        hor_stride_ = frame.hor_stride;
        ver_stride_ = frame.ver_stride;
        color_mode_ = mode;
        log_.info() << "rtsp: picture " << width_ << 'x' << height_ << " stride=" << hor_stride_ << 'x' << ver_stride_
                    << " color_range=" << static_cast<int>( frame.color_range )
                    << " color_space=" << static_cast<int>( frame.color_space ) << " -> " << color_mode_name( mode ) << '\n';
    }
    if ( frame.w != width_ || frame.h != height_ || frame.hor_stride != hor_stride_ || frame.ver_stride != ver_stride_ ||
         mode != color_mode_ )
    {
        log_.warn() << "rtsp: picture changed " << width_ << 'x' << height_ << " -> " << frame.w << 'x' << frame.h << " stride="
                    << frame.hor_stride << 'x' << frame.ver_stride << ' ' << color_mode_name( mode ) << '\n';
        return make_status( Errc::Lost, "rtsp: the picture format changed" );
    }
    ++pictures_;
    publish( frame );
    return {};
}

void NetRtspSource::resync( const char* why, const Status& st ) noexcept
{
    ++resyncs_;
    log_.warn() << "rtsp: " << why << ": " << st << " - decoder reset, waiting for a key frame\n";
    // May block while the hardware finishes its task: here only, never on the frame thread.
    if ( const Status rs = dec_.reset(); !rs.ok() )
        log_.warn() << "rtsp: decoder reset: " << rs << '\n';
    need_key_ = true;
}

void NetRtspSource::publish( DecodedFrame& frame ) noexcept
{
    DecodedFrame old;  // released after the lock
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        if ( latest_.fd >= 0 )
            ++superseded_;
        old = std::move( latest_ );
        latest_cap_us_ = frame.pts_us;
        latest_ = std::move( frame );
        event_fd_.signal();
    }
}

void NetRtspSource::worker_loop() noexcept
{
    pin_current_thread_to_little_cores( "rtsp worker", log_ );
    Status st;
    while ( st.ok() && !gate_.worker_stop.load( std::memory_order_acquire ) && !raised( gate_.stop ) )
        st = pump();
    if ( paced_ )
        finish_rx( st );  // on every exit: the pacer must never be left waiting
    else
        end_session( st );
}

void NetRtspSource::finish_rx( const Status& st ) noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lk( jitter_mx_ );
    rx_status_ = st;
    rx_done_ = true;
    // An application stop ends the reads before any teardown(): the pacer stops too, and leaves the tail.
    if ( raised( gate_.stop ) )
        jitter_stop_ = true;
    jitter_cv_.notify_all();
}

void NetRtspSource::end_session( const Status& st ) noexcept
{
    if ( gate_.worker_stop.load( std::memory_order_acquire ) )
        return;
    if ( !raised( gate_.stop ) )
        log_.warn() << "rtsp: session lost: " << st << '\n';
    mark_lost();
}

void NetRtspSource::pace_loop() noexcept
{
    pin_current_thread_to_little_cores( "rtsp pacer", log_ );
    const JitterHandoff shared = handoff();
    PacedUnit next;
    Status st;
    while ( st.ok() && wait_paced_unit( shared, pace_au_, next ) )
    {
        if ( next.resync )
            resync( "jitter buffer", make_status( Errc::Invalid, "a damaged or lost unit" ) );
        else
            st = decode_unit( pace_au_.data(), pace_au_.size(), next.unit.cap_us, next.unit.is_key );
    }
    if ( st.ok() )
    {
        // A stop, or the rx thread's end with nothing left to decode: its status says why.
        Status rx;
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( jitter_mx_ );
            rx = rx_status_;
        }
        end_session( rx );
        return;
    }
    end_session( st );  // silent after retire(), as without the buffer
    gate_.worker_stop.store( true, std::memory_order_release );  // ends av_read_frame() through the interrupt callback
}

void NetRtspSource::mark_lost() noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    lost_ = true;
    event_fd_.signal();
}

Status NetRtspSource::take_latest( int& index, uint32_t& size ) noexcept
{
    DecodedFrame old;  // released after the lock
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    superseded_seen_ = superseded_;
    if ( lost_ )
        return dequeue_status( EIO );  // the fd stays readable up to the teardown
    if ( latest_.fd < 0 )
    {
        event_fd_.drain();
        return dequeue_status( EAGAIN );
    }
    old = std::move( in_flight_ );
    in_flight_ = std::move( latest_ );
    last_cap_us_ = latest_cap_us_;
    event_fd_.drain();
    index = 0;
    size = 1;
    return {};
}

Status NetRtspSource::dequeue( int& index, uint32_t& size, int timeout_ms ) noexcept
{
    index = -1;
    size = 0;
    if ( !event_fd_.valid() )
        return dequeue_status( ENODEV );
    if ( const Status st = take_latest( index, size ); st.code() != Errc::Timeout )
        return st;
    if ( timeout_ms == 0 )
        return dequeue_status( EAGAIN );
    pollfd fds[2] = { { event_fd_.fd(), POLLIN, 0 }, { wake_fd_, POLLIN, 0 } };  // a negative fd is ignored
    const int rc = ::poll( fds, 2, timeout_ms < 0 ? static_cast<int>( kPollMs ) : timeout_ms );
    if ( rc < 0 )
        return dequeue_status( errno == EINTR ? EINTR : EIO );
    if ( ( fds[1].revents & POLLIN ) != 0 )
        return dequeue_status( EINTR );  // a stop request
    if ( rc == 0 )
        return dequeue_status( timeout_ms < 0 ? EIO : EAGAIN );
    return take_latest( index, size );
}

void NetRtspSource::requeue( int index ) noexcept
{
    if ( index == 0 )
        in_flight_.release();
}

int NetRtspSource::aux_fd( size_t bytes ) noexcept
{
    if ( !aux_pool_ || bytes > aux_bytes_ )
    {
        aux_pool_.emplace();
        aux_bytes_ = bytes;
        if ( const Status st = aux_pool_->alloc( bytes, "light_ai_rtsp_aux", __func__ ); !st.ok() )
        {
            log_.warn() << "rtsp: aux buffer: " << st << '\n';
            aux_pool_.reset();
            aux_bytes_ = 0;
            return -1;
        }
    }
    return mpp_buffer_get_fd( aux_pool_->buf[0] );
}
