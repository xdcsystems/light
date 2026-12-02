// The one colour description of the encoded stream: limited-range BT.709.
// H264Encoder (the codec context, which h264_rkmpp turns into the SPS VUI),
// EncoderFramePool (the AVFrames) and MuxSession (codecpar) all state it.
// The pixels are made to match by the RGA modes of FrameComposer
// (IM_RGB_TO_YUV_BT709_LIMIT for the canvas, IM_YUV_TO_RGB_BT709_LIMIT for
// the NO SIGNAL tiles): change both places together.

#pragma once

extern "C"
{
#include <libavcodec/avcodec.h>
#include <libavcodec/codec_par.h>
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
}

namespace stream_color
{
    constexpr AVColorRange kRange = AVCOL_RANGE_MPEG;  // video_full_range_flag = 0
    constexpr AVColorSpace kMatrix = AVCOL_SPC_BT709;
    constexpr AVColorPrimaries kPrimaries = AVCOL_PRI_BT709;
    constexpr AVColorTransferCharacteristic kTransfer = AVCOL_TRC_BT709;

    inline void apply_stream_color( AVFrame& fr ) noexcept
    {
        fr.color_range = kRange;
        fr.colorspace = kMatrix;
        fr.color_primaries = kPrimaries;
        fr.color_trc = kTransfer;
    }

    inline void apply_stream_color( AVCodecContext& ctx ) noexcept
    {
        ctx.color_range = kRange;
        ctx.colorspace = kMatrix;
        ctx.color_primaries = kPrimaries;
        ctx.color_trc = kTransfer;
    }

    inline void apply_stream_color( AVCodecParameters& par ) noexcept
    {
        par.color_range = kRange;
        par.color_space = kMatrix;
        par.color_primaries = kPrimaries;
        par.color_trc = kTransfer;
    }
}  // namespace stream_color
