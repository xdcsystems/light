// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "core/ipc_contracts.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "guard_protocol.hpp"
#include "platform/unique_fd.hpp"

namespace light_ai::guard
{
    inline constexpr std::size_t kGuardSocketPathMaxBytes = 108u;

    struct GuardLinkConfig
    {
        std::string_view socket_path {};
        uint32_t allowed_uid = 0u;
        bool enforce_uid = true;
        uint32_t socket_mode = 0660u;
    };

    struct GuardLinkPollResult
    {
        bool hb_received = false;
        uint64_t hb_rx_mono_ns = 0ULL;
        bool stop_requested = false;
        ipc::GuardStopReason stop_reason = ipc::GuardStopReason::None;
        bool client_connected = false;
    };

    bool is_peer_uid_allowed( uint32_t peer_uid, uint32_t allowed_uid, bool enforce_uid ) noexcept;

    // Non-blocking single-client AF_UNIX SOCK_STREAM link server with SO_PEERCRED auth
    // and bounded kWireLineMaxBytes line parsing via HostWireSession.
    class GuardLinkSocket : private NonMovable<GuardLinkSocket>
    {
    public:
        GuardLinkSocket() noexcept = default;
        ~GuardLinkSocket() { stop(); }

        Status start( const GuardLinkConfig& cfg ) noexcept;
        void stop() noexcept;

        // Non-blocking poll: accepts authorized peers (rejecting foreign UIDs immediately),
        // drains available wire lines up to bounded per-tick cap, and parses via session.
        // If rx_mono_ns_override == 0, captures CLOCK_MONOTONIC at heartbeat arrival.
        void poll_io( HostWireSession& session,
                      GuardLinkPollResult& out,
                      uint64_t rx_mono_ns_override = 0ULL ) noexcept;

        bool is_listening() const noexcept { return listen_fd_.valid(); }
        bool has_client() const noexcept { return client_fd_.valid(); }
        uint64_t rejected_peer_count() const noexcept { return rejected_peer_count_; }
        uint64_t malformed_line_count() const noexcept { return malformed_line_count_; }

    private:
        // Takes one pending connection off the backlog (adopted or rejected); false = none pending.
        bool accept_pending() noexcept;
        // True = the current client has nothing left to read now (or there is none) and no STOP was seen.
        bool drain_client( HostWireSession& session,
                           uint64_t rx_mono_ns_override,
                           GuardLinkPollResult& out ) noexcept;
        void process_byte( char ch,
                           HostWireSession& session,
                           uint64_t rx_mono_ns_override,
                           GuardLinkPollResult& out ) noexcept;
        void close_client() noexcept;

    private:
        platform::UniqueFd listen_fd_ {};
        platform::UniqueFd client_fd_ {};
        std::array<char, kGuardSocketPathMaxBytes> socket_path_ {};
        bool owns_socket_path_ = false;
        uint32_t allowed_uid_ = 0u;
        bool enforce_uid_ = true;

        std::array<char, kWireLineMaxBytes> line_buf_ {};
        std::size_t line_len_ = 0u;
        uint64_t rejected_peer_count_ = 0ULL;
        uint64_t malformed_line_count_ = 0ULL;
    };
}  // namespace light_ai::guard
