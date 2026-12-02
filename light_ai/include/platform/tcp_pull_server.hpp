// Single-viewer POSIX TCP pull listener and accepted client socket.
// Owns the listening socket and accepted client socket; FFmpeg AVIO binding
// lives in net/tcp_avio.hpp so platform/ stays SDK-free.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>

#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "core/stop_flag.hpp"
#include "platform/pi_mutex.hpp"
#include "platform/unique_fd.hpp"

class TcpPullServer : private NonMovable<TcpPullServer>
{
public:
    struct WriteCtx
    {
        explicit WriteCtx( int to ) noexcept : sndtimeo_sec( to ) {}

    public:
        std::atomic<int> cfd { -1 };
        const int sndtimeo_sec;
        mutable std::atomic<uint64_t> wait_writable_cnt { 0 };
    };

    TcpPullServer( int port, int sndbuf_bytes, int sndtimeo_sec );
    ~TcpPullServer();

    // Opens, binds (SO_REUSEADDR) and listens on port_; clears an earlier
    // abort_client(). Status: Busy (EADDRINUSE), Failed (any other
    // socket/bind/listen errno).
    Status listen();

    // Polls lfd_ until a viewer connects or quit is set; applies
    // TCP_NODELAY, SO_SNDBUF and TCP_NOTSENT_LOWAT on the accepted socket
    // before publishing it. ECONNABORTED / EPROTO keep the poll going.
    // Status: Ok (client accepted), Timeout (quit / no viewer),
    // Failed (poll/accept errno), Invalid (no listening socket).
    Status accept_client( const std::atomic<bool>& quit );

    // Closes the accepted client socket; keeps the listening socket open
    // for the next viewer session.
    void close_client() noexcept;

    // Shuts down any active client socket to unblock a stalled send() on stop.
    void abort_client() noexcept;

    // Closes both the client session and the listening socket.
    void close_all() noexcept;

    bool has_client() const noexcept { return write_ctx_.cfd.load( std::memory_order_acquire ) >= 0; }
    WriteCtx& write_ctx() noexcept { return write_ctx_; }
    const WriteCtx& write_ctx() const noexcept { return write_ctx_; }

    uint64_t wait_writable_cnt() const noexcept
    {
        return write_ctx_.wait_writable_cnt.load( std::memory_order_relaxed );
    }

private:
    bool adopt_client( int cfd ) noexcept;

private:
    const int port_;
    const int sndbuf_bytes_;
    light_ai::platform::UniqueFd lfd_;
    light_ai::platform::PiMutex cfd_mx_;
    bool aborted_ = false;
    WriteCtx write_ctx_;
};

// One chunk onto the client socket of ctx, all of it or an error
// (src/platform/tcp_send.cpp: POSIX only, no FFmpeg -- host-tested). Returns
// buf_size (or 0 when buf_size == 0), or a negative code: -EINVAL
// (buf_size < 0), -EPIPE (no client, peer gone, shut down by abort_client),
// -ETIMEDOUT (the chunk missed its sndtimeo_sec deadline), -EIO (any other
// errno), kTcpSendEof (send returned 0).
constexpr int kTcpSendEof = -0x10000;
int tcp_send_chunk( const TcpPullServer::WriteCtx& ctx, const uint8_t* buf, int buf_size ) noexcept;

// The serve-thread bind with a retry: every listen() failure is retried,
// not only EADDRINUSE -- the run keeps going without a viewer whatever the
// errno (the policy: recognition never sleeps for the output side; README,
// Run, "Output side and recognition"). Logging on state change only: one
// warn on the first failure, the success line is the caller's (its texts
// differ per side: enc / net).
// try_listen: one bind attempt, normally a lambda over TcpPullServer::listen.
// period_ms: the retry cadence, 2000 in production; tests pass less.
// Returns the last Status: Ok = bound; a failure = quit ended the wait, the
// caller returns and the output side sleeps.
template <typename ListenFn>
Status retry_listen( ListenFn try_listen, const std::atomic<bool>& quit, const Log& log,
                     const char* tag, int port, int period_ms = 2000 )
{
    Status st = try_listen();
    bool warned = false;
    while ( !st.ok() && !quit.load( std::memory_order_acquire ) )
    {
        if ( !warned )
        {
            const bool whole_s = period_ms % 1000 == 0;
            log.warn() << tag << ": tcp listener on port " << port << ": " << st
                       << "; retrying every " << ( whole_s ? period_ms / 1000 : period_ms )
                       << ( whole_s ? " s" : " ms" ) << '\n';
            warned = true;
        }
        if ( sleep_interruptible( quit, period_ms ) )
            break;
        st = try_listen();
    }
    return st;
}
