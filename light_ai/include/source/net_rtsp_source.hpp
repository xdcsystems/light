// RTSP H.264 pull source (IP Webcam and other RTSP servers): libavformat as the
// RTSP / RTP demuxer only, the RKVDEC decoder (MppH264Decoder, one access unit
// per packet), and a latest-frame hand-off of decoded dma-bufs. A pre-decoded
// source of the SourceChannel contract (source/source_channel.hpp).
//
// Transport (RtspTransport, --rtsp-transport): auto = RTP over UDP first, TCP
// (interleaved) when the UDP attempt fails after the server answered (the
// session setup or the first picture); tcp / udp = that transport only.
//
// The worker thread (A55, SCHED_OTHER) reads every access unit and feeds the
// decoder: no unit is skipped before it. A decoder error, a dropped picture or
// a corrupt packet resets the decoder there and waits for the next key frame;
// the first unit after a start or a reset is prefixed with the parameter sets
// of the SDP. Only the newest decoded picture waits for the frame thread; an
// older one that was not taken is released and counted (skip_parts_cnt()).
// A new picture size, stride or colour mode ends the session (Lost), so that
// the channel attaches again.
//
// Latency: FFmpeg's H.264 parser (AVSTREAM_PARSE_FULL, set by its RTP
// depacketizer) hands a unit out when the next one begins: one frame interval
// inside av_read_frame(). last_cap_us() is the RtpClock time of the unit
// (core/rtp_clock.hpp), based on when av_read_frame() returned it: neither that
// interval nor the network is in it.
//
// Threading:
//   setup_device, start, teardown, aux_fd -> the attaching thread (Pipeline ctor
//                       or SourceProber), channel state != Live; teardown() also
//                       the dtor. It joins the worker, so never the frame thread
//   dequeue, requeue    -> frame thread (channel Live)
//   retire              -> frame thread, a detach: no join, no blocking call into
//                       the session
//   the worker          -> from start() to the join in teardown(): it owns the
//                       demuxer, the decoder and the clock
// Shared by the worker and the frame thread, under mx_ (PI mutex): latest_,
// latest_cap_us_, superseded_, lost_ and the state of event_fd_. event_fd_ is
// readable while latest_ holds a picture or lost_ is set; with a worker it is
// drained only under mx_ with neither. in_flight_ belongs to the frame thread. The geometry
// is fixed before the worker starts. The wake fd (StopFlag::wake_fd, level
// triggered) is only polled, never written.
//
// Limits: a host name is resolved by FFmpeg with a blocking getaddrinfo() that
// the interrupt callback cannot cut short; dec_.reset() and the join of a
// worker inside it have no time limit (a wedged decoder).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "config/config.hpp"  // RtspTransport
#include "core/non_copyable.hpp"
#include "core/rga_limits.hpp"  // YuvPixelFmt, YuvColorMode
#include "core/rtp_clock.hpp"
#include "core/status.hpp"
#include "media/mpp_h264_decoder.hpp"
#include "media/rkmpp_drm_pool.hpp"
#include "net/network_init.hpp"
#include "platform/joining_thread.hpp"
#include "platform/pi_mutex.hpp"

class Log;
struct AVBSFContext;
struct AVFormatContext;
struct AVPacket;

// What libavformat's interrupt callback looks at: it ends a blocking call.
// The plain fields belong to the thread that is inside libavformat (the
// attaching thread, then the worker; the thread start and the join hand over).
struct RtspInterruptGate
{
    bool expired() const noexcept;

public:
    std::atomic<const std::atomic<bool>*> stop { nullptr };
    // Read only while attaching: it belongs to the prober, which a Live source outlives.
    std::atomic<const std::atomic<bool>*> prober_quit { nullptr };
    std::atomic<bool> worker_stop { false };
    int64_t deadline_us = 0;  // steady clock
    bool attaching = true;
    bool closing = false;  // the close of the session (TEARDOWN): only the deadline counts
};

class NetRtspSource : private NonMovable<NetRtspSource>
{
    enum
    {
        kOpenTimeoutMs = 6000,   // connect, DESCRIBE, SETUP, PLAY
        kFirstUnitMs = 4000,     // prime: the first video packet
        kPrimeTimeoutMs = 8000,  // prime: the first decoded picture (the key frame may be a GOP away)
        kReadTimeoutMs = 4000,   // one av_read_frame(); also the socket "timeout" option
        kCloseTimeoutMs = 500,   // TEARDOWN
        kPollMs = 2000,          // blocking dequeue: the watchdog, the same window as the camera
        kPutTries = 4,           // put_packet() on a full input queue
        kDrainMax = 4,           // pictures taken from the decoder after one unit
        kAuReserveBytes = 512 * 1024,
    };

public:
    explicit NetRtspSource( const Log& log, RtspTransport transport = RtspTransport::Auto )
      : log_( log ), transport_( transport ), mx_( &log ), dec_( log )
    {
    }
    ~NetRtspSource() { teardown(); }

    // Any thread that holds the channel set: the worker may be reading the gate.
    void set_cancel( const std::atomic<bool>* stop, const std::atomic<bool>* prober_quit = nullptr ) noexcept
    {
        gate_.stop.store( stop, std::memory_order_release );
        gate_.prober_quit.store( prober_quit, std::memory_order_release );
    }
    void set_wake_fd( int fd ) noexcept { wake_fd_ = fd; }

    // rtsp://host[:port]/path: the session, then the first decoded picture,
    // which fixes the geometry. Tears down first; not ok leaves nothing open
    // and says why (Absent = nobody there, so the prober retries).
    Status setup_device( const std::string& url );
    // Starts the worker; after a successful setup_device(). Not ok: torn down.
    Status start() noexcept;
    // Joins the worker, releases every picture, then the decoder, the session,
    // the aux buffer and the event fd. Safe to repeat.
    void teardown() noexcept;
    // Releases the held picture and asks the worker to end. The rest waits for
    // teardown(): from the next setup_device() or the destructor.
    void retire() noexcept
    {
        gate_.worker_stop.store( true, std::memory_order_release );
        in_flight_.release();
    }

    // ok: the newest decoded picture is held until requeue(); index 0, size 1.
    // EAGAIN (Timeout): none within timeout_ms. EIO (Lost): the session ended,
    // or timeout_ms < 0 and none within kPollMs. ENODEV (Lost): not open.
    Status dequeue( int& index, uint32_t& size, int timeout_ms = -1 ) noexcept;
    void requeue( int index ) noexcept;
    void* buffer( int ) const noexcept { return nullptr; }  // pre-decoded: no packet bytes
    int poll_fd() const noexcept { return event_fd_; }
    int width() const noexcept { return width_; }
    int height() const noexcept { return height_; }
    uint64_t skip_parts_cnt() const noexcept { return superseded_seen_; }
    int64_t last_cap_us() const noexcept { return last_cap_us_; }
    // The pre-decoded dma-buf contract (source/source_channel.hpp).
    bool predecoded() const noexcept { return true; }
    int dma_buf_fd( int index ) const noexcept { return index == 0 ? in_flight_.fd : -1; }
    int hor_stride() const noexcept { return hor_stride_; }
    int ver_stride() const noexcept { return ver_stride_; }
    rga_limits::YuvPixelFmt pixel_fmt() const noexcept { return rga_limits::YuvPixelFmt::Nv12; }
    rga_limits::YuvColorMode color_mode() const noexcept { return color_mode_; }
    // The RGA two-pass buffer, until teardown(); -1 when the allocation fails.
    int aux_fd( size_t bytes ) noexcept;

private:
    // One transport: a fresh decoder, the session, pictures until the first one.
    Status connect_and_prime( const std::string& url, bool tcp );
    Status open_demuxer( const std::string& url, bool tcp );
    // The H.264 stream, its parameter sets (through h264_mp4toannexb for AVCC extradata) and the packet.
    Status setup_stream();
    Status setup_bsf( int index );
    Status prime();
    bool has_picture() const noexcept;
    // Frames, decoder, bitstream filter, demuxer: everything of one attempt. No worker may run.
    void close_session() noexcept;

    // Everything from here to publish(): the attaching thread in prime(), then the worker.
    // One av_read_frame(). Not ok: the session is over.
    Status pump() noexcept;
    Status on_video_packet( int64_t recv_us ) noexcept;
    // The access unit in pkt_.
    Status feed_unit( int64_t recv_us ) noexcept;
    // put_packet(), with get_frame() between the tries on a full input queue.
    Status put_unit( const uint8_t* data, size_t size, int64_t cap_us, Status& session ) noexcept;
    // Takes the pictures up to the one of cap_us.
    Status drain( int64_t cap_us ) noexcept;
    Status accept( DecodedFrame& frame ) noexcept;
    // Decoder reset; units are skipped up to the next key frame.
    void resync( const char* why, const Status& st ) noexcept;
    void publish( DecodedFrame& frame ) noexcept;

    void worker_loop() noexcept;
    void mark_lost() noexcept;
    void signal_event() const noexcept;  // under mx_
    void drain_event() const noexcept;   // under mx_
    // latest_ -> in_flight_. Ok, Timeout (nothing there) or Lost.
    Status take_latest( int& index, uint32_t& size ) noexcept;
    void log_session_summary() const noexcept;

private:
    const Log& log_;
    RtspTransport transport_ = RtspTransport::Auto;
    NetworkInit net_;  // before everything of libavformat: deinit runs after teardown()
    RtspInterruptGate gate_;
    mutable light_ai::platform::PiMutex mx_;
    MppH264Decoder dec_;
    DecodedFrame latest_;     // under mx_ while the worker runs
    DecodedFrame in_flight_;  // frame thread; declared after dec_: released first
    int64_t latest_cap_us_ = -1;
    uint64_t superseded_ = 0;
    bool lost_ = false;
    uint64_t superseded_seen_ = 0;  // frame thread's copy
    int64_t last_cap_us_ = -1;
    int event_fd_ = -1;
    int wake_fd_ = -1;

    AVFormatContext* fmt_ = nullptr;
    AVBSFContext* bsf_ = nullptr;
    AVPacket* pkt_ = nullptr;
    int video_index_ = -1;
    std::vector<uint8_t> headers_;  // Annex-B parameter sets of the SDP
    std::vector<uint8_t> au_;       // headers_ + the first unit after a start or reset
    RtpClock clock_;
    bool need_key_ = true;
    int64_t read_limit_us_ = 0;
    int64_t last_unit_us_ = 0;
    uint64_t dropped_seen_ = 0;
    // The session summary.
    bool tcp_ = false;
    int64_t first_unit_us_ = 0;
    uint64_t units_ = 0;
    uint64_t unit_bytes_ = 0;
    uint64_t pictures_ = 0;
    uint64_t resyncs_ = 0;

    int width_ = 0, height_ = 0;
    int hor_stride_ = 0, ver_stride_ = 0;
    rga_limits::YuvColorMode color_mode_ = rga_limits::YuvColorMode::Bt709Limited;
    std::optional<RkmppDrmPool<1>> aux_pool_;
    size_t aux_bytes_ = 0;
    JoiningThread worker_;  // last: joined first
};
