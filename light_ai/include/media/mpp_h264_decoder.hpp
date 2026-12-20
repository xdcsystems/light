// SPDX-License-Identifier: MIT
// MppH264Decoder: the RKVDEC H.264 / H.265 (Annex-B) decoder of a pre-decoded
// dma-buf source. Separate from MppDecoder (MJPEG, task interface): this one
// uses the put_packet / get_frame interface, and the decoder picks the output
// buffer from its DPB pool.
#pragma once
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <rockchip/rk_mpi.h>
#include <rockchip/mpp_buffer.h>
#include <rockchip/mpp_frame.h>
#include <rockchip/mpp_packet.h>

#include "core/non_copyable.hpp"
#include "core/status.hpp"

class Log;

// One output of MppH264Decoder::get_frame(). It owns the MppFrame, and with it a
// reference to a DPB buffer: fd stays valid, and the decoder does not write the
// buffer again, until release() (or the destructor, or a move-assignment over
// it). eos with frame == nullptr: the end-of-stream marker, no picture (fd -1).
// Release every DecodedFrame before the decoder's init(), teardown() or
// destructor: the buffers belong to its group.
struct DecodedFrame : private NonCopyable<DecodedFrame>
{
    DecodedFrame() = default;
    ~DecodedFrame()
    {
        if ( frame != nullptr )
            mpp_frame_deinit( &frame );
    }
    DecodedFrame( DecodedFrame&& o ) noexcept
        : frame( std::exchange( o.frame, nullptr ) ),
          fd( std::exchange( o.fd, -1 ) ),
          w( std::exchange( o.w, 0 ) ),
          h( std::exchange( o.h, 0 ) ),
          hor_stride( std::exchange( o.hor_stride, 0 ) ),
          ver_stride( std::exchange( o.ver_stride, 0 ) ),
          color_range( std::exchange( o.color_range, MPP_FRAME_RANGE_UNSPECIFIED ) ),
          color_space( std::exchange( o.color_space, MPP_FRAME_SPC_UNSPECIFIED ) ),
          pts_us( std::exchange( o.pts_us, -1 ) ),
          eos( std::exchange( o.eos, false ) )
    {}
    DecodedFrame& operator=( DecodedFrame&& o ) noexcept
    {
        if ( this != &o )
        {
            if ( frame != nullptr )
                mpp_frame_deinit( &frame );
            frame = std::exchange( o.frame, nullptr );
            fd = std::exchange( o.fd, -1 );
            w = std::exchange( o.w, 0 );
            h = std::exchange( o.h, 0 );
            hor_stride = std::exchange( o.hor_stride, 0 );
            ver_stride = std::exchange( o.ver_stride, 0 );
            color_range = std::exchange( o.color_range, MPP_FRAME_RANGE_UNSPECIFIED );
            color_space = std::exchange( o.color_space, MPP_FRAME_SPC_UNSPECIFIED );
            pts_us = std::exchange( o.pts_us, -1 );
            eos = std::exchange( o.eos, false );
        }
        return *this;
    }

    // Returns the buffer to the DPB pool and resets every field; safe to repeat.
    void release() noexcept { *this = DecodedFrame {}; }

public:
    MppFrame frame = nullptr;
    int fd = -1;
    int w = 0;
    int h = 0;
    int hor_stride = 0;  // bytes; equal to pixels for 8-bit NV12
    int ver_stride = 0;  // rows; the chroma plane starts at hor_stride * ver_stride
    MppFrameColorRange color_range = MPP_FRAME_RANGE_UNSPECIFIED;
    MppFrameColorSpace color_space = MPP_FRAME_SPC_UNSPECIFIED;
    int64_t pts_us = -1;  // as given to put_packet()
    bool eos = false;
};

// One thread at a time: every method belongs to the thread that currently owns
// the decoder. put_packet() and get_frame() do not allocate on the host side of
// this class (MPP copies each packet into its own memory).
class MppH264Decoder : private NonMovable<MppH264Decoder>
{
public:
    enum class Codec : uint8_t
    {
        H264 = 0,
        H265 = 1
    };

    enum : int
    {
        // get_frame() wait. Not MPP_POLL_NON_BLOCK: the VPU decodes
        // asynchronously, and a non-blocking get would report Timeout for a
        // frame that is a few ms away. Not unbounded: a wedged decoder must
        // not hang the caller.
        kPollTimeoutMs = 50,
        // DPB pool limit: 4+ reference frames, the pictures in flight and one
        // DecodedFrame held by the caller. At most 64 MiB at 1080p (MPP's
        // buf_size there is 4177920 B); the buffers are allocated as the stream
        // needs them. A stream with close to 16 reference frames may run out of
        // buffers: put_packet() and get_frame() would then both report Timeout.
        kMaxDpbSlots = 16,
        // get_frame(): info_change and dropped frames consumed per call.
        kMaxGetSteps = 8,
        // The largest input packet (one access unit, or one chunk of the byte stream).
        kMaxPacketBytes = 4 * 1024 * 1024,
    };

    // Diagnostics go to log.
    explicit MppH264Decoder( const Log& log ) : log_( log ) {}
    ~MppH264Decoder() { teardown(); }

    // One-shot setup (an earlier setup is torn down first). Ok, or the failing
    // step (Failed / NoMemory), logged inside; nothing is left allocated then.
    // The picture size comes from the stream (info_change).
    // split_mode: MPP's parser split mode. true: put_packet() takes the byte
    // stream in any chunking. false: each packet is one whole access unit (or
    // parameter sets alone); a picture then does not wait for the next one.
    // codec: Codec::H264 (default) or Codec::H265 (HEVC Annex-B clip playback).
    Status init( bool split_mode = true, Codec codec = Codec::H264 ) noexcept;

    // The one release path: the MPP context first, then the DPB group. A no-op
    // before init(). Every DecodedFrame must be released first.
    void teardown() noexcept;

    // Queues size bytes of an Annex-B stream (the split mode: any chunking, MPP
    // splits the frames; without it: one access unit). The split mode closes a
    // picture only when the next one starts:
    // fed one access unit at a time, picture N comes out after unit N + 1 or
    // eos, and the picture drained by an empty eos packet repeats the previous
    // pts (board smoke). The bytes are copied before the return. eos marks the
    // last packet; size 0 with eos drains without data. Ok: queued. Timeout: the
    // input queue is full, nothing was taken -- call get_frame(), then retry.
    // Invalid: bad arguments, over kMaxPacketBytes, or a packet after eos
    // without reset(). Failed: not initialized, or an SDK step.
    Status put_packet( const uint8_t* data, size_t size, int64_t pts_us, bool eos = false ) noexcept;

    // The next decoded picture into out (released on entry). Ok with
    // out.fd >= 0: a picture, owned by out; out.eos may be set on it. Ok with
    // out.fd < 0 and out.eos: the stream is drained. Timeout: nothing within a
    // kPollTimeoutMs wait, or only skipped frames in kMaxGetSteps; every step
    // waits on its own, so one call can take kMaxGetSteps * kPollTimeoutMs. NoMemory /
    // Failed: the info_change setup or an SDK step -- reset() or init() before
    // the next use. Unsupported: a frame that is not linear 8-bit NV12.
    // Frames with errinfo / discard / no buffer are counted in dropped().
    Status get_frame( DecodedFrame& out ) noexcept;

    // Flushes the queued packets and pictures: a resync point after packet loss
    // or a reconnect (feed from an IDR next). The DPB group and the counters
    // stay; the frames the caller holds stay valid. Blocks with no time limit:
    // MPP waits for its parser thread, which waits for the task already in the
    // hardware (mpp_dec_normal.c, the parser_reset / hal_reset semaphores). Not
    // for a thread with a deadline.
    Status reset() noexcept;

    uint64_t dropped() const noexcept { return dropped_; }
    Codec codec() const noexcept { return codec_; }

private:
    // The steps of init() after pkt_data_ is sized; on a failure init() tears down.
    Status create_context( bool split_mode, Codec codec ) noexcept;
    // The DPB group for the geometry of the info_change frame f, then
    // INFO_CHANGE_READY. f stays owned by the caller.
    Status apply_info_change( MppFrame f ) noexcept;
    // Creates the DPB group and hands it to the decoder, or clears the existing one.
    Status prepare_dpb_group() noexcept;
    // One frame from decode_get_frame(), not an info_change one: takes the
    // ownership of f. done: out holds the result of this get_frame() call;
    // else f was dropped and the next one is wanted.
    Status accept_frame( MppFrame f, DecodedFrame& out, bool& done ) noexcept;

private:
    const Log& log_;
    MppCtx ctx_ = nullptr;
    MppApi* mpi_ = nullptr;
    MppBufferGroup buf_group_ = nullptr;
    // The input staging buffer, sized once by init(): MPP's packet takes a
    // non-const pointer. An MppPacket over plain memory goes MPP's copy path,
    // which returns MPP_ERR_BUFFER_FULL on a full queue; a packet that carries
    // an MppBuffer takes the zero-copy path, and that one ends in
    // mpp_poll( MPP_POLL_BLOCK ) (mpp/mpp.c, mpp_put_packet).
    std::vector<uint8_t> pkt_data_;
    uint64_t dropped_ = 0;
    Codec codec_ = Codec::H264;
    bool ready_ = false;
    bool eos_sent_ = false;
};
