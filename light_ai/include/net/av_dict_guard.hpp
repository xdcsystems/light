// RAII guard for FFmpeg AVDictionary option dictionaries (avcodec_open2, avformat_open_input, avformat_write_header).
// Kept separate from net/h264_encoder.hpp so that header stays free of libav* includes.

#pragma once

#include <cstdint>

extern "C"
{
#include <libavutil/dict.h>
}

#include "core/non_copyable.hpp"

struct AvDictGuard : private NonMovable<AvDictGuard>
{
    AvDictGuard() = default;
    ~AvDictGuard() { av_dict_free( &d ); }

    bool set( const char* k, const char* v ) noexcept { return av_dict_set( &d, k, v, 0 ) >= 0; }
    bool set_int( const char* k, int64_t v ) noexcept { return av_dict_set_int( &d, k, v, 0 ) >= 0; }

public:
    AVDictionary* d = nullptr;
};
