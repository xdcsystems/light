// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "core/ipc_contracts.hpp"
#include "core/status.hpp"

namespace light_ai::guard
{
    inline constexpr size_t kWireSessionIdMaxLen = 64u;
    inline constexpr size_t kWireLineMaxBytes = 160u;

    enum class WireMsgKind : uint8_t
    {
        None = 0u,
        Heartbeat = 1u,
        Stop = 2u,
    };

    // Frozen wire format (Entry 040, shared with PR-GUARD-01c):
    //   HB,1,<session_id>,<seq starting at 1>,<mono_ms>\n
    // One-way: the host watcher writes these lines, the board only parses them, so there is no encoder here.
    // The guard may attach mid-stream, so the first accepted HB can carry any seq >= 1.
    //   STOP,1,<session_id>,<reason_code 1..17>\n
    // session_id: ASCII [A-Za-z0-9_-], length 1..64 (distinct from GuardControlShm::session_id u64).
    // mono_ms: host PC clock, NEVER compared against board CLOCK_MONOTONIC.
    struct WireMessage
    {
        std::string_view session_id_view() const noexcept
        {
            return { session_id.data(), session_id_len };
        }

    public:
        WireMsgKind kind = WireMsgKind::None;
        std::array<char, kWireSessionIdMaxLen> session_id {};
        uint8_t session_id_len = 0u;
        uint64_t seq = 0ULL;
        uint64_t host_mono_ms = 0ULL;
        ipc::GuardStopReason stop_reason = ipc::GuardStopReason::None;
    };

    // Pure zero-alloc parser for a single LF-terminated wire line (atomic on error).
    Status parse_wire_line( std::string_view line, WireMessage& out_msg ) noexcept;

    enum class WireAcceptOutcome : uint8_t
    {
        AcceptedHeartbeat = 0u,
        StopRequested = 1u,
        ProtocolViolationStop = 2u,
    };

    struct WireAcceptResult
    {
        WireAcceptOutcome outcome = WireAcceptOutcome::ProtocolViolationStop;
        ipc::GuardStopReason reason = ipc::GuardStopReason::None;
    };

    // Tracks wire session_id (locked on first valid HB) and strictly increasing seq.
    // A ProtocolViolationStop is reported, not latched here: the caller must feed it into external_stop at once.
    // Freshness is ALWAYS computed by the caller from local board arrival time (never host_mono_ms).
    class HostWireSession
    {
    public:
        WireAcceptResult ingest_line( std::string_view line ) noexcept;

        bool session_locked() const noexcept
        {
            return locked_;
        }

        std::string_view locked_session_id() const noexcept
        {
            return { session_id_.data(), session_id_len_ };
        }

        uint64_t last_seq() const noexcept
        {
            return last_seq_;
        }

    private:
        std::array<char, kWireSessionIdMaxLen> session_id_ {};
        uint8_t session_id_len_ = 0u;
        bool locked_ = false;
        uint64_t last_seq_ = 0ULL;
    };
}  // namespace light_ai::guard
