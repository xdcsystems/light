// SPDX-License-Identifier: MIT
// modules/curiosity/curiosity_ipc.hpp
// AF_UNIX SOCK_SEQPACKET framing (CurioHeader + CRC32C), SO_PEERCRED auth, and fetch pipeline.
#pragma once

#include <sys/types.h>

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "allowlist_config.hpp"
#include "core/ipc_contracts.hpp"
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "core/stop_flag.hpp"
#include "platform/unique_fd.hpp"

namespace light_ai::curiosity
{
    inline constexpr uint16_t kCurioProtocolVersion = 1u;
    inline constexpr std::size_t kCurioMaxFrameBytes = sizeof( ipc::CurioHeader ) + ipc::kCurioMaxPayloadBytes;

    inline constexpr uint32_t kRejectSsrfBlocked = 1u;
    inline constexpr uint32_t kRejectAllowlistDenied = 2u;
    inline constexpr uint32_t kRejectSizeExceeded = 3u;
    inline constexpr uint32_t kRejectTimeout = 4u;
    inline constexpr uint32_t kRejectAborted = 5u;

    struct HttpFetchReply
    {
        uint32_t http_status = 0u;
        std::string location_header;  // non-empty on 301/302/303/307/308 redirects
        std::string body;
        bool size_exceeded = false;
        bool timed_out = false;
        bool aborted = false;
    };

    // Transport callback invoked ONLY after URL parsing, allowlist validation, and DNS SSRF pinning.
    using PinnedHttpsFetchFn = Status ( * )(
        void* ctx,
        std::string_view host,
        std::string_view pinned_ip,
        uint16_t port,
        std::string_view path_query,
        uint32_t max_raw_bytes,
        uint32_t timeout_ms,
        const std::atomic<bool>& abort_flag,
        HttpFetchReply& out_reply ) noexcept;

    struct PeerAuthPolicy
    {
        bool check_uid = false;
        uid_t expected_uid = 0u;
        bool check_gid = false;
        gid_t expected_gid = 0u;
    };

    struct CuriosityWorkerConfig
    {
        std::string socket_path = "/run/light_ai_curiosity/curiosity.sock";
        CuriosityAllowlistConfig allowlist;
        PeerAuthPolicy peer_auth;
        PinnedHttpsFetchFn fetch_fn = nullptr;
        void* fetch_ctx = nullptr;
        bool skip_dns_for_test = false;
    };

    // Encodes a CurioHeader + payload into out_frame with computed CRC32C.
    [[nodiscard]] Status encode_curio_frame(
        ipc::CurioMsgType msg_type,
        uint64_t req_id,
        uint32_t flags,
        const void* payload,
        std::size_t payload_len,
        std::vector<uint8_t>& out_frame ) noexcept;

    // Validates magic, version, payload_len, exact frame size, and CRC32C BEFORE exposing body.
    [[nodiscard]] Status decode_curio_frame(
        const uint8_t* frame_bytes,
        std::size_t frame_len,
        ipc::CurioHeader& out_hdr,
        const uint8_t*& out_payload ) noexcept;

    // Verifies peer credentials via SO_PEERCRED against policy.
    [[nodiscard]] Status verify_peer_credentials( int sock_fd, const PeerAuthPolicy& policy ) noexcept;

    // Executes one validated fetch pipeline (allowlist -> SSRF DNS pin -> <= 3 redirects -> sanitize).
    // Returns an encoded RespCleanText or RespRejected frame in out_resp_frame.
    [[nodiscard]] Status handle_fetch_query_request(
        const CuriosityWorkerConfig& cfg,
        uint64_t req_id,
        const ipc::CurioCmdFetchQuery& cmd,
        std::string_view url,
        const std::atomic<bool>& abort_flag,
        std::vector<uint8_t>& out_resp_frame ) noexcept;

    // AF_UNIX SOCK_SEQPACKET server supporting direct bind (0660) or passed listen fd.
    class CuriosityServer final : private NonMovable<CuriosityServer>
    {
       public:
        CuriosityServer( CuriosityWorkerConfig cfg, const Log& log ) noexcept;
        ~CuriosityServer() noexcept;

        // Opens/binds AF_UNIX SOCK_SEQPACKET socket with 0660 mode (or adopts systemd listen_fd >= 0).
        [[nodiscard]] Status start( int inherited_listen_fd = -1 ) noexcept;

        // Runs non-blocking poll() loop until stop.requested().
        [[nodiscard]] Status run( const StopFlag& stop ) noexcept;

        void close_socket() noexcept;
        [[nodiscard]] int listen_fd() const noexcept { return listen_fd_.get(); }

       private:
        void start_worker() noexcept;
        void stop_worker() noexcept;
        void worker_loop() noexcept;
        void abort_and_wait_idle() noexcept;
        void handle_client_connection( int client_fd, const StopFlag& stop ) noexcept;
        void dispatch_frame( int client_fd, const uint8_t* frame, std::size_t len ) noexcept;
        void enqueue_fetch( int client_fd, uint64_t req_id, const ipc::CurioCmdFetchQuery& cmd, std::string_view url ) noexcept;
        void send_frame( int client_fd, const std::vector<uint8_t>& frame ) noexcept;

        CuriosityWorkerConfig cfg_;
        const Log& log_;
        platform::UniqueFd listen_fd_;
        bool owns_socket_path_ = false;
        std::atomic<bool> abort_flag_{ false };
        std::atomic<uint64_t> abort_epoch_{ 0u };
        std::atomic<uint32_t> active_requests_{ 0u };
        std::mutex send_mu_;
        std::mutex fetch_mu_;
        std::condition_variable fetch_cv_;
        std::condition_variable idle_cv_;
        std::thread fetch_worker_;
        bool worker_started_ = false;
        bool worker_shutdown_ = false;
        bool fetch_busy_ = false;
        int pending_client_fd_ = -1;
        uint64_t pending_req_id_ = 0u;
        ipc::CurioCmdFetchQuery pending_cmd_{};
        std::string pending_url_;
    };
}  // namespace light_ai::curiosity
