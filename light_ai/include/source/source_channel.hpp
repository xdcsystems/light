// SourceChannel: one source from attach to decoded frame -- the device
// (MediaSource), its MJPEG decoder, its geometry and its warm-up counter.
//
// Two kinds of device, told apart by Src::predecoded():
//   packets (MJPEG) -- decode() runs the channel's decoder over the packet and
//                      requeues the packet buffer before it returns;
//   pre-decoded     -- the device hands out decoded dma-buf frames: the decoder
//                      stays untouched (never initialized), the aux buffer comes
//                      from the device, and a published buffer stays dequeued
//                      until release_frame() (after the last read of its fd).
//                      The geometry is taken at attach: such a device reports a new
//                      picture size as Lost, so that the channel attaches again.
//
// State:
//   NeverAttached -- configured, never Live; the decoder is not initialized yet;
//   Detached      -- was Live, the frame thread saw it fail; the decoder stays;
//   Live          -- the frame thread may poll and decode it.
//
// Thread rule (one owner at a time, the state is the hand-over): the attaching
// thread (the Pipeline ctor before the prober starts, then the prober) owns
// every field while state != Live, writes them all and stores Live LAST
// (release); the frame thread loads the state (acquire) and touches the fields
// only while Live; detach() clears the warm-up, then stores Detached (release)
// and stops touching the fields. Outside the rule: last_ok is atomic (stamped
// by attach() and by the frame thread), node() is written by attach() only and
// read only on the attaching thread (busy-node list).
//
// Contracts: the dequeue status ladder lives in source_types.hpp, the Locator
// contract in source/usb_node_locator.hpp.

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

#include "config/config.hpp"  // SourceKind, SourceEndpoint
#include "core/geometry.hpp"
#include "core/log.hpp"
#include "core/rga_limits.hpp"  // needs_two_pass, aux_bytes: shared with RgaResizer
#include "core/status.hpp"
#include "core/jpeg_probe.hpp"
#include "core/non_copyable.hpp"
#include "source/source_types.hpp"

template <class Src, class Dec>
class BasicSourceChannel : private NonMovable<BasicSourceChannel<Src, Dec>>
{
    using clk = std::chrono::steady_clock;

    enum
    {
        kWarmupFrames = 3,  // valid decodes discarded after a hot attach or V4L2 cold start (AE settling)
        kDecErrMax = 4,     // consecutive decoder failures before detaching
    };

public:
    enum class State : uint8_t
    {
        NeverAttached,
        Detached,
        Live
    };
    // attach() outcome; anything but Live leaves the state unchanged.
    enum class Attach : uint8_t
    {
        Live,
        Absent,         // device not there / not streaming: the prober retries
        DecoderFailed,  // decoder init failed
        AuxFailed       // two-pass aux buffer allocation failed
    };

    explicit BasicSourceChannel( const Log& log ) : log_( log ), src_( log ), dec_( log ) {}
    // Tests: hands each fake its control block (Src( log, sa ), Dec( da )).
    template <class SrcArg, class DecArg>
    BasicSourceChannel( const Log& log, SrcArg& sa, DecArg& da ) : log_( log ), src_( log, sa ), dec_( da )
    {
    }
    ~BasicSourceChannel() = default;

    // Pipeline ctor, once, before any attach.
    void configure( int idx, const SourceEndpoint& ep, int model_w, int model_h )
    {
        idx_ = idx;
        kind_ = ep.kind;
        node_ = ep.uri;
        rot_deg_ = ep.rot_deg;
        rot_auto_ = ep.rot_auto;
        model_w_ = model_w;
        model_h_ = model_h;

        switch ( kind_ )
        {
            case SourceKind::V4L2:
                src_.use_camera();
                break;
            case SourceKind::NetMjpeg:
                src_.use_net();
                break;
            case SourceKind::NetRtsp:
                src_.use_rtsp( ep.rtsp_transport, ep.rtsp_jitter_ms );
                break;
        }
    }

    void set_cancel( const std::atomic<bool>* stop, const std::atomic<bool>* prober_quit ) noexcept
    {
        src_.set_cancel( stop, prober_quit );
    }
    void set_wake_fd( int fd ) noexcept
    {
        src_.set_wake_fd( fd );
    }

    // The one attach path (startup, hot attach, re-attach), attaching thread only,
    // never while Live. hot: false = the Pipeline ctor (startup log texts; V4L2 still warms up).
    // why: the reason when the result is not Live (ok when Live).
    template <class Locator>
    Attach attach( const NodeList& busy, Locator& loc, bool hot, Status& why ) noexcept
    {
        const bool first = state_.load( std::memory_order_acquire ) == State::NeverAttached;
        why = {};
        if ( kind_ == SourceKind::V4L2 )
            why = locate_node( busy, loc, hot, first );
        if ( why.ok() )
            why = src_.open( node_ );
        if ( !why.ok() )
            return Attach::Absent;
        const Attach a = prepare_decode( src_.width(), src_.height(), hot, why );
        if ( a != Attach::Live )
        {
            src_.teardown();
            return a;
        }
        warmup_left_ = ( hot || kind_ == SourceKind::V4L2 ) ? kWarmupFrames : 0;
        dec_err_streak_ = 0;
        exif_rot_.store( -1, std::memory_order_relaxed );
        attach_seq_.fetch_add( 1u, std::memory_order_relaxed );
        last_ok_.store( clk::now() );
        state_.store( State::Live, std::memory_order_release );  // LAST: publishes every field above
        if ( !hot )
            log_.info() << "source: geometry " << geom_.w << 'x' << geom_.h << '\n';
        else
            log_.info() << "source s" << idx_ << ( first ? ": attached (hot) - geometry " : ": re-attached - geometry " )
                        << geom_.w << 'x' << geom_.h << '\n';
        return Attach::Live;
    }

    // Frame thread, after a Detached/Fatal poll: lets go of the source and hands back to
    // prober. It does not wait for a source's worker (MediaSource::detach_device).
    void detach() noexcept
    {
        warmup_left_ = 0;
        dec_err_streak_ = 0;
        exif_rot_.store( -1, std::memory_order_relaxed );
        if ( src_.predecoded() )
            geom_.aux_fd = -1;  // the device owns it and drops it on teardown
        src_.detach_device();
        state_.store( State::Detached, std::memory_order_release );
    }

    // Frame thread, Live only. wait_ms < 0: the blocking single-source dequeue
    // (the camera's own 2 s watchdog reports EIO).
    FrameStatus poll( int wait_ms, EncodedFrame& out ) noexcept
    {
        out.src = idx_;
        out.buf = -1;
        out.size = 0;
        out.cap_us = -1;
        out.st = src_.dequeue( out.buf, out.size, wait_ms );
        switch ( out.st.code() )
        {
            case Errc::Ok:
                last_ok_.store( clk::now() );
                out.cap_us = src_.last_cap_us();
                skip_parts_ = src_.skip_parts_cnt();
                return FrameStatus::Frame;
            case Errc::Timeout:
                return FrameStatus::NotReady;
            case Errc::Lost:
                return FrameStatus::Detached;
            default:
                return FrameStatus::Fatal;
        }
    }

    // Frame thread, after a Frame poll: decodes, requeues the buffer and applies
    // the warm-up. Returns the decoded dma-buf fd, or -1 when there is no frame
    // to publish:
    //   empty packet -- a dying/reconnecting camera hands out bytesused == 0; MPP
    //                   "decodes" it into a stale buffer, so it is never decoded;
    //   decode error -- does not consume the warm-up;
    //   warm-up      -- the first valid decodes after a hot attach (mid-stream start)
    //                   or V4L2 cold start (AE settling after STREAMON): decoded, then discarded.
    // Pre-decoded source: no decoder and no EXIF probe; the returned fd is the
    // device's buffer, and it is requeued by release_frame( f ). On -1 (an empty
    // frame, no dma-buf, warm-up) the buffer is requeued here.
    int decode( const EncodedFrame& f, Status* err = nullptr ) noexcept
    {
        if ( src_.predecoded() )
            return take_predecoded( f );
        int fd = -1;
        Status st;
        if ( f.size > 0 )
        {
            const auto* jpg = static_cast<const uint8_t*>( src_.buffer( f.buf ) );
            maybe_probe_exif( jpg, f.size );
            st = dec_.decode( jpg, f.size, fd );
        }
        else
            log_.warn() << "source s" << idx_ << ": zero-size frame skipped\n";
        src_.requeue( f.buf );
        if ( !st.ok() )
        {
            ++dec_err_streak_;
            if ( st.code() == Errc::NoMemory )
            {
                dec_ready_ = false;
                geom_.aux_fd = -1;
            }
            if ( err != nullptr && ( st.code() == Errc::NoMemory || dec_err_streak_ >= kDecErrMax ) )
                *err = Status( Errc::Lost, st.what(), st.kind(), st.sys() );
            return -1;
        }
        if ( fd < 0 )
            return -1;
        dec_err_streak_ = 0;
        if ( consume_warmup() )
            return -1;
        return fd;
    }

    // Frame thread, once for a frame whose decode() returned an fd, after the
    // last read of it: hands the buffer of a pre-decoded source back. A no-op
    // for a packet source (decode() has requeued it).
    void release_frame( const EncodedFrame& f ) noexcept
    {
        if ( src_.predecoded() && f.buf >= 0 )
            src_.requeue( f.buf );
    }

    State state() const { return state_.load( std::memory_order_acquire ); }
    bool live() const { return state() == State::Live; }
    int poll_fd() const noexcept { return live() ? src_.poll_fd() : -1; }
    SourceKind kind() const { return kind_; }
    int index() const { return idx_; }
    // Frame thread while Live (see the thread rule).
    const SourceGeom& geom() const { return geom_; }
    uint32_t attach_seq() const noexcept { return attach_seq_.load( std::memory_order_acquire ); }
    int exif_rot() const noexcept { return exif_rot_.load( std::memory_order_relaxed ); }
    bool rot_auto() const noexcept { return rot_auto_; }
    int rot_deg() const noexcept { return rot_deg_; }
    bool predecoded() const noexcept { return src_.predecoded(); }
    // The decoder's output format: packet sources only (pre-decoded: src_pixel_fmt()).
    auto out_fmt() const { return dec_.out_fmt(); }
    rga_limits::YuvPixelFmt src_pixel_fmt() const noexcept { return src_.pixel_fmt(); }
    rga_limits::YuvColorMode color_mode() const noexcept
    {
        return src_.predecoded() ? src_.color_mode() : rga_limits::YuvColorMode::Bt601Full;
    }
    int hor_stride() const noexcept { return src_.predecoded() ? src_.hor_stride() : dec_.hor_stride(); }
    int ver_stride() const noexcept { return src_.predecoded() ? src_.ver_stride() : dec_.ver_stride(); }
    // Attaching thread only.
    const std::string& node() const { return node_; }

    clk::time_point last_ok() const { return last_ok_.load(); }
    void stamp_ok( clk::time_point tp ) { last_ok_.store( tp ); }
    uint64_t skip_parts_cnt() const noexcept { return skip_parts_; }

private:
    // Camera node lookup with the startup / hot-attach / re-attach log texts.
    template <class Locator>
    Status locate_node( const NodeList& busy, Locator& loc, bool hot, bool first )
    {
        if ( !hot && !loc.exists( node_ ) )
            log_.warn() << "camera: configured node " << node_ << " not present, falling back to USB discovery\n";
        std::string found;
        auto trial = [this]( const std::string& n ) { return src_.trial( n ); };
        if ( Status st = loc.locate( node_, busy, trial, found ); !st.ok() )
            return st;
        if ( found == node_ )
            return {};
        if ( !hot )
            log_.info() << "camera: discovery adopted " << found << '\n';
        if ( hot && first )
            log_.info() << "camera: hot-attach adopted " << node_ << " -> " << found << '\n';
        if ( hot && !first )
            log_.info() << "source s" << idx_ << ": identity adopted: " << node_ << " -> " << found << '\n';
        node_ = found;
        return {};
    }

    void maybe_probe_exif( const uint8_t* jpg, uint32_t size ) noexcept
    {
        if ( !rot_auto_ || jpg == nullptr || exif_rot_.load( std::memory_order_relaxed ) != -1 )
            return;
        JpegSofInfo sof {};
        if ( probe_jpeg_sof( jpg, size, sof ) )
            exif_rot_.store( sof.exif_rot_deg >= 0 ? sof.exif_rot_deg : -2, std::memory_order_relaxed );
    }

    // decode() of a pre-decoded source.
    int take_predecoded( const EncodedFrame& f ) noexcept
    {
        const int fd = f.size > 0 ? src_.dma_buf_fd( f.buf ) : -1;
        if ( fd < 0 )
        {
            log_.warn() << "source s" << idx_ << ": frame without a dma-buf skipped\n";
            src_.requeue( f.buf );
            return -1;
        }
        if ( consume_warmup() )
        {
            src_.requeue( f.buf );
            return -1;
        }
        return fd;
    }

    // True: this good frame is one of the warm-up frames and is not published.
    bool consume_warmup() noexcept
    {
        if ( warmup_left_ <= 0 )
            return false;
        --warmup_left_;
        if ( warmup_left_ == 0 )
            log_.info() << "source s" << idx_ << ": warm-up done, publishing resumed\n";
        return true;
    }

    bool quarter_turn() const noexcept
    {
        return rot_deg_ == 90 || rot_deg_ == 270;
    }

    bool needs_aux( int w, int h ) const noexcept
    {
        if ( rga_limits::needs_two_pass( w, h, model_w_, model_h_, false ) )
            return true;
        return ( rot_auto_ || quarter_turn() ) && rga_limits::needs_two_pass( w, h, model_w_, model_h_, true );
    }

    // Decoder (packet sources), aux buffer, letterbox.
    Attach prepare_decode( int w, int h, bool hot, Status& why )
    {
        if ( !src_.predecoded() )
        {
            if ( const Attach a = prepare_decoder( w, h, hot, why ); a != Attach::Live )
                return a;
        }
        if ( const Attach a = prepare_aux( w, h, hot, why ); a != Attach::Live )
            return a;
        geom_.raw_w = w;
        geom_.raw_h = h;
        geom_.rot_deg = rot_deg_;
        const bool swap = quarter_turn();
        geom_.w = swap ? h : w;
        geom_.h = swap ? w : h;
        geom_.lb = band_geom( geom_.w, geom_.h, model_w_, model_h_ );
        return Attach::Live;
    }

    // The decoder: first attach, or a re-attach at another size.
    // A geometry change re-initializes the decoder like the NoMemory path:
    // attach runs only while the channel is not Live, so the frame thread holds
    // no decoded buffer of the old decoder (frame_dispatch uses the decoded fd
    // synchronously), and MppDecoder::init tears the old decoder down first.
    Attach prepare_decoder( int w, int h, bool hot, Status& why )
    {
        if ( dec_ready_ && ( w != dec_w_ || h != dec_h_ ) )
        {
            log_.info() << "source s" << idx_ << ": geometry changed " << dec_w_ << 'x' << dec_h_ << " -> " << w << 'x' << h
                        << ", re-initializing the decoder\n";
            geom_.aux_fd = -1;  // sized for the old geometry; the decoder owns it and drops it on init
            dec_ready_ = false;
        }
        if ( dec_ready_ )
            return Attach::Live;
        if ( const Status st = dec_.init( w, h ); !st.ok() )
        {
            if ( hot )
                log_.warn() << "probe s" << idx_ << ": mpp decoder init failed - staying absent\n";
            why = st;
            return Attach::DecoderFailed;
        }
        dec_ready_ = true;
        dec_w_ = w;
        dec_h_ = h;
        return Attach::Live;
    }

    // The two-pass aux buffer: from the decoder, kept across attaches while the
    // decoder stays; from a pre-decoded device, asked again on every attach (it
    // dies with the device's teardown, and the geometry may differ).
    Attach prepare_aux( int w, int h, bool hot, Status& why )
    {
        const bool pre = src_.predecoded();
        if ( pre )
            geom_.aux_fd = -1;
        if ( !needs_aux( w, h ) || geom_.aux_fd >= 0 )
            return Attach::Live;
        const size_t bytes = rga_limits::aux_bytes( w, h );
        geom_.aux_fd = pre ? src_.aux_fd( bytes ) : dec_.aux_fd( bytes );
        if ( geom_.aux_fd >= 0 )
            return Attach::Live;
        if ( hot )
            log_.warn() << "probe s" << idx_ << ": aux buffer alloc failed - staying absent\n";
        why = make_status( Errc::NoMemory, "aux buffer alloc failed" );
        return Attach::AuxFailed;
    }

private:
    const Log& log_;
    Src src_;  // declared before dec_: the decoder dies first, as in the old SourceSlot
    Dec dec_;
    std::atomic<State> state_ { State::NeverAttached };
    std::atomic<clk::time_point> last_ok_ {};  // last good dequeue: the stall detector's clock
    std::atomic<uint32_t> attach_seq_ { 0 };
    std::atomic<int> exif_rot_ { -1 };

    SourceKind kind_ = SourceKind::V4L2;
    std::string node_;  // V4L2 node or URL; discovery may adopt another node
    int idx_ = 0;
    int rot_deg_ = 0;
    bool rot_auto_ = true;
    int model_w_ = 0;
    int model_h_ = 0;
    SourceGeom geom_ {};
    int warmup_left_ = 0;
    int dec_err_streak_ = 0;
    bool dec_ready_ = false;  // decoder initialized (replaces the old w = h = 0 rollbacks)
    int dec_w_ = 0;
    int dec_h_ = 0;  // the geometry the decoder was initialized for
    uint64_t skip_parts_ = 0;
};
