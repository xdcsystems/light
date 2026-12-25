// SPDX-License-Identifier: MIT
// modules/telemetry/http_server.hpp
// Non-blocking HTTP/SSE server for telemetry snapshot streaming (<= 4 SSE clients, 5s write timeout).
#pragma once

#include <poll.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "core/stop_flag.hpp"
#include "fixed_buf.hpp"
#include "platform/unique_fd.hpp"
#include "shm_reader.hpp"
#include "telemetry_config.hpp"

namespace telemetry
{
    inline constexpr size_t kMaxConns = 16u;
    inline constexpr size_t kRxBufBytes = 8192u;
    inline constexpr size_t kTxBufBytes = 6144u;
    inline constexpr size_t kMaxTokenBytes = 4096u;

    // Per-client state: fixed-capacity buffers only, so the request/SSE paths never touch the heap.
    // "Pending tx" is !tx_buf.empty(); drain_tx() consumes sent bytes via consume_prefix().
    struct ClientConn
    {
        light_ai::platform::UniqueFd fd;
        FixedBuf<kRxBufBytes> rx_buf;
        FixedBuf<kTxBufBytes> tx_buf;
        uint64_t accepted_ms = 0u;
        uint64_t last_progress_ms = 0u;
        bool is_sse = false;
        bool close_after_tx = false;
    };

    // Main-thread-only: not thread-safe. The object is large (~228 KiB of inline connection buffers), so construct it
    // in main()'s frame or as a member of a long-lived owner, never on a small worker-thread stack.
    class TelemetryHttpServer : private NonMovable<TelemetryHttpServer>
    {
    public:
        TelemetryHttpServer( TelemetryConfig cfg, std::string expected_token, TelemetryShmReader& shm_reader, const Log& log ) noexcept;
        ~TelemetryHttpServer();

        Status start() noexcept;
        uint16_t bound_port() const noexcept;
        uint32_t active_sse_count() const noexcept;
        Status step( uint64_t now_ms, int poll_timeout_ms, int wake_fd ) noexcept;
        // Not noexcept: logs (eviction deltas, step errors) outside the noexcept step() hot path.
        void run( const StopFlag& stop );
        void close_all() noexcept;

    private:
        void accept_pending( uint64_t now_ms ) noexcept;
        void handle_readable( ClientConn& conn, uint64_t now_ms ) noexcept;
        void process_request( ClientConn& conn, uint64_t now_ms ) noexcept;
        void route_request( ClientConn& conn, std::string_view request, uint64_t now_ms ) noexcept;
        void dispatch_get( ClientConn& conn, std::string_view path, uint64_t now_ms ) noexcept;
        void handle_health_get( ClientConn& conn, uint64_t now_ms ) noexcept;
        void handle_snapshot_get( ClientConn& conn, uint64_t now_ms ) noexcept;
        void queue_response( ClientConn& conn, int code, std::string_view reason, std::string_view content_type,
                std::string_view extra_headers, std::string_view body, bool keep_open, uint64_t now_ms ) noexcept;
        void emit_sse_tick( uint64_t now_ms ) noexcept;
        bool drain_tx( ClientConn& conn, uint64_t now_ms ) noexcept;
        void handle_client_event( ClientConn& conn, short rev, uint64_t now_ms ) noexcept;
        void handle_poll_events( const std::array<pollfd, kMaxConns + 2u>& pfds, const std::array<size_t, kMaxConns + 2u>& slot_map,
                nfds_t nfds, uint64_t now_ms ) noexcept;
        void evict_timed_out( uint64_t now_ms ) noexcept;
        void close_conn( ClientConn& conn ) noexcept;

    private:
        const TelemetryConfig cfg_;
        FixedString<kMaxTokenBytes> expected_token_buf_;
        bool expected_token_overflow_ = false;
        TelemetryShmReader& shm_reader_;
        const Log& log_;
        light_ai::platform::UniqueFd listen_fd_;
        uint16_t bound_port_ = 0u;
        uint64_t next_sse_ms_ = 0u;
        uint64_t evicted_timeout_count_ = 0u;
        std::array<ClientConn, kMaxConns> conns_ {};
    };
}  // namespace telemetry
