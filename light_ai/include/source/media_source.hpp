#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <variant>

#include "source/camera_v4l2.hpp"
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "source/net_mjpeg_source.hpp"
#include "source/net_rtsp_source.hpp"

// Dispatch: the 16 uniform per-kind methods use std::visit with a generic lambda:
//   6 on the frame path: dequeue, requeue, buffer, poll_fd, last_cap_us, skip_parts_cnt;
//   3 on attach / detach only: width, height, teardown;
//   7 of the pre-decoded dma-buf contract: predecoded, dma_buf_fd, hor_stride, ver_stride,
//     pixel_fmt, color_mode (frame path; predecoded also on attach / detach), aux_fd (attach).
// Alternatives are derived, not named, so a new source kind edits the
// variant list only. visit throws bad_variant_access on a valueless
// variant (reachable only after a failed use_net() emplace, startup
// only); the narrow catch in each dispatch maps it to the method's
// no-object result -- the same outcome the explicit ladders produced.
// open()/trial() stay explicit get_if: their flows differ per kind.

class MediaSource : private NonMovable<MediaSource>
{
public:
    explicit MediaSource( const Log& log ) : log_( log ), src_( std::in_place_type<CameraV4L2>, log ) {}
    ~MediaSource() = default;

    // One-time kind selection (SourceChannel::configure): constructs the
    // chosen alternative in place.
    void use_camera() { src_.emplace<CameraV4L2>( log_ ); }
    // Throws on a failed frame-pool mmap (startup only; the variant is left
    // valueless and only destroyed).
    void use_net() { src_.emplace<NetMjpegSource>( log_ ); }
    void use_rtsp( RtspTransport transport = RtspTransport::Tcp, int jitter_ms = 0 )
    {
        src_.emplace<NetRtspSource>( log_, transport, jitter_ms );
    }
    void set_cancel( const std::atomic<bool>* stop, const std::atomic<bool>* prober_quit ) noexcept
    {
        if ( auto* net = std::get_if<NetMjpegSource>( &src_ ) )
            net->set_cancel( stop, prober_quit );
        if ( auto* rtsp = std::get_if<NetRtspSource>( &src_ ) )
            rtsp->set_cancel( stop, prober_quit );
    }
    void set_wake_fd( int fd ) noexcept
    {
        if ( auto* cam = std::get_if<CameraV4L2>( &src_ ) )
            cam->set_wake_fd( fd );
        if ( auto* net = std::get_if<NetMjpegSource>( &src_ ) )
            net->set_wake_fd( fd );
        if ( auto* rtsp = std::get_if<NetRtspSource>( &src_ ) )
            rtsp->set_wake_fd( fd );
    }

    // Starts streaming from id, tearing down whatever was open:
    //   camera -- reconnect(): teardown + full setup + STREAMON;
    //   net    -- setup_device() (connect, headers, first frame), then start():
    //             drains the frames queued in the socket, so the first
    //             dequeue is at the live edge;
    //   rtsp   -- setup_device() (RTSP session, first decoded picture), then
    //             start(): the worker thread; not ok when it did not start.
    // ok, or the reason. Never throws. (Explicit get_if: per-kind flow.)
    Status open( const std::string& id )
    {
        if ( auto* cam = std::get_if<CameraV4L2>( &src_ ) )
            return cam->reconnect( id );
        if ( auto* rtsp = std::get_if<NetRtspSource>( &src_ ) )
        {
            if ( Status st = rtsp->setup_device( id ); !st.ok() )
                return st;
            return rtsp->start();
        }
        auto* net = std::get_if<NetMjpegSource>( &src_ );
        if ( net == nullptr )  // only after a failed use_net() emplace: never thrown into the frame path
            return make_status( Errc::Unsupported, "source: variant is valueless" );
        if ( Status st = net->setup_device( id ); !st.ok() )
            return st;
        net->start();
        return {};
    }
    // Node discovery trial (UsbNodeLocator): the full camera setup on node,
    // then teardown -- the camera is closed on every outcome. ok = usable.
    // The net source has no discovery: always "not usable". (Explicit
    // get_if: per-kind flow.)
    Status trial( const std::string& node )
    {
        auto* cam = std::get_if<CameraV4L2>( &src_ );
        if ( cam == nullptr )
            return make_status( Errc::Unsupported, "net source: no node discovery" );
        const Status st = cam->setup_device( node );
        cam->teardown();
        return st;
    }
    // Identical ladder on both kinds (dequeue_status, source/source_types.hpp):
    // Lost = a recoverable stall or closed by teardown, Timeout = nothing
    // ready in timeout_ms (timeout_ms < 0 = the blocking single-source mode).
    Status dequeue( int& index, uint32_t& size, int timeout_ms = -1 ) noexcept
    {
        return visit_or( make_status( Errc::Unsupported, "source: variant is valueless" ),
                         [&]( auto& s ) noexcept { return s.dequeue( index, size, timeout_ms ); } );
    }
    void requeue( int idx ) noexcept
    {
        visit_void( [idx]( auto& s ) noexcept { s.requeue( idx ); } );
    }
    // mmap'd MJPEG payload of the dequeued buffer (both: void* bufs_[i].start).
    int poll_fd() const noexcept
    {
        return visit_or( -1, []( const auto& s ) noexcept { return s.poll_fd(); } );
    }
    void* buffer( int idx ) const noexcept
    {
        return visit_or<void*>( nullptr, [idx]( const auto& s ) noexcept { return s.buffer( idx ); } );
    }
    int width() const
    {
        return visit_or( -1, []( const auto& s ) noexcept { return s.width(); } );
    }
    int height() const
    {
        return visit_or( -1, []( const auto& s ) noexcept { return s.height(); } );
    }
    int64_t last_cap_us() const noexcept
    {
        return visit_or( int64_t { -1 }, []( const auto& s ) noexcept { return s.last_cap_us(); } );
    }
    uint64_t skip_parts_cnt() const noexcept
    {
        return visit_or( uint64_t { 0 }, []( const auto& s ) noexcept { return s.skip_parts_cnt(); } );
    }
    void teardown() noexcept
    {
        visit_void( []( auto& s ) noexcept { s.teardown(); } );
    }
    // Frame thread, a lost source: what it may do without waiting for another
    // thread. A source with a worker (RTSP) only retires -- its next open() or
    // its destructor joins and closes; the other kinds tear down here.
    void detach_device() noexcept
    {
        if ( auto* rtsp = std::get_if<NetRtspSource>( &src_ ) )
            rtsp->retire();
        else
            teardown();
    }
    // The pre-decoded dma-buf contract (source/source_channel.hpp).
    bool predecoded() const noexcept
    {
        return visit_or( false, []( const auto& s ) noexcept { return s.predecoded(); } );
    }
    int dma_buf_fd( int idx ) const noexcept
    {
        return visit_or( -1, [idx]( const auto& s ) noexcept { return s.dma_buf_fd( idx ); } );
    }
    int hor_stride() const noexcept
    {
        return visit_or( 0, []( const auto& s ) noexcept { return s.hor_stride(); } );
    }
    int ver_stride() const noexcept
    {
        return visit_or( 0, []( const auto& s ) noexcept { return s.ver_stride(); } );
    }
    rga_limits::YuvPixelFmt pixel_fmt() const noexcept
    {
        return visit_or( rga_limits::YuvPixelFmt::Nv12, []( const auto& s ) noexcept { return s.pixel_fmt(); } );
    }
    rga_limits::YuvColorMode color_mode() const noexcept
    {
        return visit_or( rga_limits::YuvColorMode::Bt601Full, []( const auto& s ) noexcept { return s.color_mode(); } );
    }
    int aux_fd( size_t bytes )
    {
        return visit_or( -1, [bytes]( auto& s ) noexcept { return s.aux_fd( bytes ); } );
    }

private:
    // fn of the active kind; none after a failed use_net() emplace (startup only).
    template <class R, class Fn>
    R visit_or( R none, Fn&& fn ) const noexcept
    {
        try
        {
            return std::visit( fn, src_ );
        }
        catch ( const std::bad_variant_access& )
        {
            return none;
        }
    }

    template <class R, class Fn>
    R visit_or( R none, Fn&& fn ) noexcept
    {
        try
        {
            return std::visit( fn, src_ );
        }
        catch ( const std::bad_variant_access& )
        {
            return none;
        }
    }

    template <class Fn>
    void visit_void( Fn&& fn ) noexcept
    {
        try
        {
            std::visit( fn, src_ );
        }
        catch ( const std::bad_variant_access& )
        {
        }
    }

private:
    const Log& log_;
    std::variant<CameraV4L2, NetMjpegSource, NetRtspSource> src_;
};
