// The one colour description of the encoded stream: limited-range BT.709.
// H264Encoder (the codec context, which h264_rkmpp turns into the SPS VUI),
// EncoderFramePool (the AVFrames) and MuxSession (codecpar) all state it.
// The pixels are made to match by the RGA modes of FrameComposer
// (IM_RGB_TO_YUV_BT709_LIMIT for the canvas, IM_YUV_TO_RGB_BT709_LIMIT for
// the NO SIGNAL tiles): change both places together.

#pragma once

extern "C"
{
#include <libavutil/pixfmt.h>
}

namespace stream_color
{
    constexpr AVColorRange kRange = AVCOL_RANGE_MPEG;  // video_full_range_flag = 0
    constexpr AVColorSpace kMatrix = AVCOL_SPC_BT709;
    constexpr AVColorPrimaries kPrimaries = AVCOL_PRI_BT709;
    constexpr AVColorTransferCharacteristic kTransfer = AVCOL_TRC_BT709;
}  // namespace stream_color
