// Internal FFmpeg-backed session guard for NetPreview (src/net/net_preview.cpp).
// Kept out of net/net_preview.hpp so the public header stays free of libav* includes.

#pragma once

extern "C"
{
#include <libavformat/avformat.h>
}

#include "core/non_copyable.hpp"
#include "net/muxer_teardown.hpp"
#include "net/tcp_avio.hpp"
#include "platform/tcp_pull_server.hpp"

struct NutSessionGuard : private NonMovable<NutSessionGuard>
{
    explicit NutSessionGuard( TcpPullServer& s ) : tcp( s ) {}
    ~NutSessionGuard()
    {
        teardown_muxer( fc );  // shared with NetEncoder::FcGuard
        avio.close();
        tcp.close_client();
    }

public:
    TcpPullServer& tcp;
    TcpAvio avio;
    AVFormatContext* fc = nullptr;
};
