// SPDX-License-Identifier: MIT
// include/audio/curiosity_client.hpp
// Non-blocking AF_UNIX SOCK_SEQPACKET client for light-ai-voice -> light-ai-curiosity.
// Uses header-only ipc_contracts.hpp (zero modules/curiosity linkage, zero post-init heap).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "core/ipc_contracts.hpp"
#include "core/non_copyable.hpp"

namespace light_ai::audio
{
    inline constexpr const char* kDefaultCuriositySockPath = "/run/light_ai_curiosity/curiosity.sock";
    inline constexpr std::size_t kCurioSockPathMaxBytes = 108u;

    enum class CurioAbortReason : uint32_t
    {
        VadSpeech = 1u,
        PersonDetected = 2u,
        BargeIn = 3u,
        ThermalL1 = 4u,
    };

    class CuriosityClient : private NonMovable<CuriosityClient>
    {
    public:
        CuriosityClient() noexcept = default;
        ~CuriosityClient() = default;

        // Configures target AF_UNIX socket path into fixed inline storage (0 heap).
        // Returns false if path is empty or exceeds sockaddr_un::sun_path limit.
        bool configure( std::string_view sock_path ) noexcept;

        // Connects on-demand (SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC), sends CRC32C-signed
        // CurioCmdAbortAll with MSG_NOSIGNAL | MSG_DONTWAIT, and closes immediately so CuriosityServer's
        // single-client accept loop is never held open.
        bool send_abort_all( uint64_t ts_mono_ns, CurioAbortReason reason ) noexcept;

        // Sends CmdPing and waits up to timeout_ms for RespPong with valid CRC32C.
        bool ping( uint64_t ts_mono_ns, ipc::CurioPingPong& out_pong, int timeout_ms ) noexcept;

        bool configured() const noexcept { return configured_; }
        uint64_t aborts_sent() const noexcept { return aborts_sent_; }

    private:
        int connect_nonblock() const noexcept;

        std::array<char, kCurioSockPathMaxBytes> sock_path_ {};
        uint64_t next_req_id_ = 1uLL;
        uint64_t aborts_sent_ = 0uLL;
        bool configured_ = false;
    };
}  // namespace light_ai::audio
