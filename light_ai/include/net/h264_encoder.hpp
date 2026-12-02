// H264Encoder: the h264_rkmpp codec -- opened with the stream geometry,
// rate and GOP of EncoderConfig, rc_mode=CBR option, DRM_PRIME input
// (the dma-buf frames of EncoderFramePool: no CPU pixel copies).
//
// encode() sends one frame and queues every packet the codec returns. It
// runs under NetSessionGate::run() and owns the per-session encoder state:
// on the first encode of a new session epoch it restarts the pts clock
// with the session's frame_step and arms the forced IDR (every session,
// TCP or UDP, starts with an IDR). A full rkmpp input queue drops the frame
// and forces an IDR next; a packet-queue overflow forces one too.
//
// The destructor drains the codec (EOF, then every pending packet) while
// its MPP context is alive, then frees it: without the flush the wrapper
// tears its pools down first and mpp_frame_deinit runs on the leftovers
// ("non-positive ref_count" / "invalid mem pool ptr" at exit). The owner
// destroys the packet queue BEFORE this object (the queued packets
// reference codec buffers) and the frame pool AFTER it (MPP references
// the dma-bufs).
// Thread: the pipeline thread only (ctor / dtor on the owner's thread).

#pragma once

#include <chrono>
#include <cstdint>

#include "core/encoder_config.hpp"
#include "core/non_copyable.hpp"
#include "core/pts_clock.hpp"
#include "core/session_gate.hpp"
#include "net/av_packet.hpp"
#include "net/av_packet_queue.hpp"
#include "core/status.hpp"

class Log;
struct AVCodecContext;
struct AVFrame;

class H264Encoder : private NonMovable<H264Encoder>
{
    // The receive loop of drain(): its telemetry for the summary line.
    struct DrainTally
    {
        int pulled = 0;    // packets received (and dropped)
        bool eof = false;  // AVERROR_EOF reached
        int eagains = 0;   // EAGAIN answers: frames still in flight
    };

public:
    // Opens the codec; throws std::runtime_error on failure (nothing leaks).
    H264Encoder( const EncoderConfig& cfg, const Log& log );
    ~H264Encoder();

    // One frame of session `s` (call under NetSessionGate::run()). ts_us: the
    // publish time (VFR pts), < 0 = none. false = a codec error: the caller
    // fails the session.
    Status encode( AVFrame* fr, int64_t ts_us, const NetSessionGate::Session& s, PacketQueue& queue );
    // Non-blocking drain of ready packets (call under NetSessionGate::run()) to release VPU input refs.
    Status drain_ready( const NetSessionGate::Session& s, PacketQueue& queue );

    uint64_t eagain_cnt() const noexcept { return eagain_cnt_; }
    uint64_t q_flush_cnt() const noexcept { return q_flush_cnt_; }
    uint64_t pts_clamp_cnt() const noexcept { return pts_.clamp_cnt(); }

private:
    bool idr_cooldown_elapsed( std::chrono::steady_clock::time_point now ) const noexcept;
    void prepare_frame_idr( const NetSessionGate::Session& s ) noexcept;
    void enqueue( int stream_index, int64_t fpts, PacketQueue& queue );  // pkt_ -> the queue
    // EOF flush at exit (the destructor only): send_eof(), collect_pending(), the summary line.
    void drain();
    void send_eof();               // EOF into the codec; a full input queue -> pull one packet, retry
    DrainTally collect_pending();  // every pending packet until AVERROR_EOF (bounded)

private:
    const Log& log_;
    AVCodecContext* ctx_ = nullptr;  // h264_rkmpp
    AvPacket pkt_;                   // the packet being received
    SessionPtsFilter pts_;           // rebased per session epoch, filters stale packets
    bool force_idr_ = false;         // the next encode becomes an IDR
    bool has_flush_idr_ = false;
    bool pending_flush_idr_ = false;
    std::chrono::steady_clock::time_point last_flush_idr_at_ {};
    bool has_prev_fpts_ = false;     // true once at least one frame submitted in this epoch
    int64_t prev_fpts_ = 0;          // session-relative fpts of previously submitted frame
    uint32_t seen_epoch_ = 0;        // the session the state above belongs to
    // Frames accepted by avcodec_send_frame over the encoder's lifetime, never
    // reset: gates the EOF drain of drain(), so the destructor releases the MPP
    // buffers even when the last session ended with no encoded frame.
    uint64_t total_frames_sent_ = 0;
    // Frames encoded successfully in the current viewer session: reset on a new
    // session epoch (prepare_frame_idr), the VFR fallback pts grid.
    uint64_t session_frames_sent_ = 0;
    uint64_t eagain_cnt_ = 0;
    uint64_t q_flush_cnt_ = 0;
};
