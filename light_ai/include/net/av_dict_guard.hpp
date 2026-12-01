// RAII guard for FFmpeg AVDictionary option dictionaries (avcodec_open2).
// Kept separate from net/h264_encoder.hpp so that header stays free of libav* includes.

#pragma once

extern "C"
{
#include <libavutil/dict.h>
}

#include "core/non_copyable.hpp"

struct AvDictGuard : private NonMovable<AvDictGuard>
{
    AvDictGuard() = default;
    ~AvDictGuard() { av_dict_free( &d ); }

public:
    AVDictionary* d = nullptr;
};
