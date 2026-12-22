// SPDX-License-Identifier: MIT
// modules/curiosity/curiosity_https_fetch.hpp
// Pinned-IP HTTPS (TLS 1.2/1.3 via dynamically loaded OpenSSL 3.x) transport and strict HTTP/1.1 framing.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "curiosity_ipc.hpp"

namespace light_ai::curiosity
{
    inline constexpr std::size_t kHttpsMaxHeaderBytes = 16384u;
    inline constexpr std::size_t kHttpsMaxTrailerBytes = 4096u;
    inline constexpr std::size_t kHttpsMaxChunkSizeLineBytes = 128u;
    inline constexpr int kHttpsPollSliceMs = 25;

    struct ParsedHttpHead
    {
        uint32_t status_code = 0u;
        bool has_content_length = false;
        uint64_t content_length = 0u;
        bool is_chunked = false;
        std::string location;
    };

    // Builds a strict HTTP/1.1 GET request with CRLF/control-char injection guards.
    // Never mutates out_request on error.
    [[nodiscard]] Status build_http11_get_request(
        std::string_view host,
        uint16_t port,
        std::string_view path_query,
        std::string& out_request ) noexcept;

    // Parses an HTTP/1.0 or HTTP/1.1 response header block (excluding the terminating "\r\n\r\n").
    // Enforces RFC 9112 smuggling guards (rejects simultaneous Content-Length + Transfer-Encoding,
    // duplicate Transfer-Encoding, conflicting duplicate Content-Length, obs-fold, invalid token
    // header names, non-identity Content-Encoding, 1xx interim). Never mutates out_head on error.
    [[nodiscard]] Status parse_http11_response_head(
        std::string_view head_bytes,
        ParsedHttpHead& out_head ) noexcept;

    // Incremental RFC 9112 Transfer-Encoding: chunked decoder with hard max_raw_bytes cap.
    class ChunkedBodyDecoder final
    {
       public:
        explicit ChunkedBodyDecoder( uint32_t max_raw_bytes ) noexcept;

        [[nodiscard]] Status feed( std::string_view data, std::string& out_body, bool& out_size_exceeded ) noexcept;
        [[nodiscard]] bool done() const noexcept { return state_ == State::Done; }

       private:
        enum class State : uint8_t
        {
            SizeLine,
            ChunkData,
            ChunkDataCr,
            ChunkDataLf,
            Trailers,
            Done
        };

        [[nodiscard]] Status step_state(
            std::string_view data,
            std::size_t& pos,
            std::string& out_body,
            bool& out_size_exceeded ) noexcept;
        [[nodiscard]] Status process_size_line(
            std::string_view data,
            std::size_t& pos,
            const std::string& out_body,
            bool& out_size_exceeded ) noexcept;
        [[nodiscard]] Status process_chunk_data(
            std::string_view data,
            std::size_t& pos,
            std::string& out_body,
            bool& out_size_exceeded ) noexcept;
        [[nodiscard]] Status process_trailers( std::string_view data, std::size_t& pos ) noexcept;

        uint32_t max_raw_bytes_ = 0u;
        State state_ = State::SizeLine;
        uint64_t chunk_remaining_ = 0u;
        std::size_t trailer_bytes_ = 0u;
        std::string line_buf_;
    };

    struct PinnedHttpsConfig
    {
        std::string ca_bundle_path;           // Empty => system default CA trust paths (/etc/ssl/certs)
        bool allow_loopback_for_test = false; // MUST remain false in production daemon
    };

    namespace detail
    {
        struct OsslMethod;
        struct OsslCtx;
        struct OsslSsl;

        struct OpenSsl3Api
        {
            const OsslMethod* ( *tls_client_method )() = nullptr;
            OsslCtx* ( *ssl_ctx_new )( const OsslMethod* ) = nullptr;
            void ( *ssl_ctx_free )( OsslCtx* ) = nullptr;
            long ( *ssl_ctx_ctrl )( OsslCtx*, int, long, void* ) = nullptr;
            uint64_t ( *ssl_ctx_set_options )( OsslCtx*, uint64_t ) = nullptr;
            void ( *ssl_ctx_set_verify )( OsslCtx*, int, void* ) = nullptr;
            int ( *ssl_ctx_set_default_verify_paths )( OsslCtx* ) = nullptr;
            int ( *ssl_ctx_load_verify_locations )( OsslCtx*, const char*, const char* ) = nullptr;
            OsslSsl* ( *ssl_new )( OsslCtx* ) = nullptr;
            void ( *ssl_free )( OsslSsl* ) = nullptr;
            int ( *ssl_set_fd )( OsslSsl*, int ) = nullptr;
            long ( *ssl_ctrl )( OsslSsl*, int, long, void* ) = nullptr;
            void ( *ssl_set_hostflags )( OsslSsl*, unsigned int ) = nullptr;
            int ( *ssl_set1_host )( OsslSsl*, const char* ) = nullptr;
            int ( *ssl_connect )( OsslSsl* ) = nullptr;
            int ( *ssl_read )( OsslSsl*, void*, int ) = nullptr;
            int ( *ssl_write )( OsslSsl*, const void*, int ) = nullptr;
            int ( *ssl_shutdown )( OsslSsl* ) = nullptr;
            int ( *ssl_get_error )( const OsslSsl*, int ) = nullptr;
            long ( *ssl_get_verify_result )( const OsslSsl* ) = nullptr;
        };
    }  // namespace detail

    // Reusable pinned-IP HTTPS client backed by dynamically loaded OpenSSL 3.x (NEVER libssl1.1).
    // Holds a single SSL_CTX to stay well within light-ai-curiosity.service MemoryMax=64M.
    // Thread-safety: externally serialized (invoked by CuriosityServer's single fetch_worker_ thread).
    class PinnedHttpsFetcher final : private NonMovable<PinnedHttpsFetcher>
    {
       public:
        PinnedHttpsFetcher() noexcept = default;
        ~PinnedHttpsFetcher() noexcept;

        // Loads OpenSSL 3.x (/opt/light_ai/deps/lib/libssl.so.3 then libssl.so.3) and initializes SSL_CTX.
        [[nodiscard]] Status init( const PinnedHttpsConfig& cfg ) noexcept;
        void shutdown() noexcept;

        [[nodiscard]] bool initialized() const noexcept { return ssl_ctx_ != nullptr; }

        // Executes one pinned-IP HTTPS GET request (no DNS lookup, no automatic redirect following).
        [[nodiscard]] Status fetch(
            std::string_view host,
            std::string_view pinned_ip,
            uint16_t port,
            std::string_view path_query,
            uint32_t max_raw_bytes,
            uint32_t timeout_ms,
            const std::atomic<bool>& abort_flag,
            HttpFetchReply& out_reply ) noexcept;

       private:
        [[nodiscard]] bool is_allowed_target_ip( std::string_view pinned_ip ) const noexcept;

        void* ssl_lib_ = nullptr;
        detail::OsslCtx* ssl_ctx_ = nullptr;
        detail::OpenSsl3Api api_{};
        bool allow_loopback_for_test_ = false;
    };

    // PinnedHttpsFetchFn adapter for CuriosityWorkerConfig::fetch_fn (ctx must be PinnedHttpsFetcher*).
    [[nodiscard]] Status pinned_https_fetch_callback(
        void* ctx,
        std::string_view host,
        std::string_view pinned_ip,
        uint16_t port,
        std::string_view path_query,
        uint32_t max_raw_bytes,
        uint32_t timeout_ms,
        const std::atomic<bool>& abort_flag,
        HttpFetchReply& out_reply ) noexcept;
}  // namespace light_ai::curiosity
