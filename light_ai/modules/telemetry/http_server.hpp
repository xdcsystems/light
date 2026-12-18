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
#include "platform/unique_fd.hpp"
#include "shm_reader.hpp"
#include "telemetry_config.hpp"

namespace telemetry
{
    inline constexpr size_t kMaxConns = 16u;

    struct ClientConn
    {
        light_ai::platform::UniqueFd fd;
        std::string rx_buf;
        std::string tx_buf;
        size_t tx_offset = 0u;
        uint64_t accepted_ms = 0u;
        uint64_t last_progress_ms = 0u;
        bool is_sse = false;
        bool close_after_tx = false;
    };

    class TelemetryHttpServer : private NonMovable<TelemetryHttpServer>
    {
    public:
        TelemetryHttpServer( TelemetryConfig cfg, std::string expected_token, TelemetryShmReader& shm_reader, const Log& log ) noexcept;
        ~TelemetryHttpServer();

        Status start() noexcept;
        uint16_t bound_port() const noexcept;
        uint32_t active_sse_count() const noexcept;
        Status step( uint64_t now_ms, int poll_timeout_ms, int wake_fd ) noexcept;
        void run( const StopFlag& stop ) noexcept;
        void close_all() noexcept;

    private:
        void accept_pending( uint64_t now_ms ) noexcept;
        // Intentionally non-noexcept until PR-NOEXCEPT-1 eliminates heap allocations in request/SSE formatting.
        void handle_readable( ClientConn& conn, uint64_t now_ms );
        void process_request( ClientConn& conn, uint64_t now_ms );
        void dispatch_get( ClientConn& conn, std::string_view path, uint64_t now_ms );
        void queue_response( ClientConn& conn, int code, std::string_view reason, std::string_view content_type,
                std::string_view extra_headers, std::string_view body, bool keep_open, uint64_t now_ms );
        void emit_sse_tick( uint64_t now_ms );
        bool drain_tx( ClientConn& conn, uint64_t now_ms ) noexcept;
        void handle_client_event( ClientConn& conn, short rev, uint64_t now_ms ) noexcept;
        void handle_poll_events( const std::array<pollfd, kMaxConns + 2u>& pfds, const std::array<size_t, kMaxConns + 2u>& slot_map,
                nfds_t nfds, uint64_t now_ms ) noexcept;
        void evict_timed_out( uint64_t now_ms ) noexcept;
        void close_conn( ClientConn& conn ) noexcept;

    private:
        const TelemetryConfig cfg_;
        std::string expected_token_;
        TelemetryShmReader& shm_reader_;
        const Log& log_;
        light_ai::platform::UniqueFd listen_fd_;
        uint16_t bound_port_ = 0u;
        uint64_t next_sse_ms_ = 0u;
        std::array<ClientConn, kMaxConns> conns_ {};
    };
}  // namespace telemetry
