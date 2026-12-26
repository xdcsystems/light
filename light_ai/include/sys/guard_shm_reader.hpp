// SPDX-License-Identifier: MIT
// Read-only POSIX SHM reader and pure safety evaluator for GuardControlShm (PR-GUARD-01a G2).
#pragma once

#include <cstdint>

#include "core/ipc_contracts.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "platform/unique_fd.hpp"

namespace sys
{
    constexpr uint64_t kGuardHeartbeatTimeoutNs = 500000000uLL;  // 500 ms (G2)

    struct GuardPollOutcome
    {
        bool latch_safe_hold = false;
        bool arming = false;
        uint32_t reason = 0u;
        uint64_t session_id = 0uLL;
    };

    // Pure, zero-I/O evaluator of a GuardControlShm snapshot (fuzzable directly).
    GuardPollOutcome evaluate_guard_control( const ipc::GuardControlShm& snap, bool read_ok, bool segment_present,
                                             uint64_t now_mono_ns ) noexcept;

    // Strict O_RDONLY + PROT_READ reader for /light_ai_guard_v1; keeps fd open so mid-run shm_unlink is caught via fstat.
    class GuardShmReader : private NonMovable<GuardShmReader>
    {
    public:
        GuardShmReader() noexcept = default;
        ~GuardShmReader() noexcept;

        Status open_ro( const char* shm_name ) noexcept;
        void close() noexcept;
        bool is_open() const noexcept { return map_ != nullptr; }

        GuardPollOutcome poll() noexcept;
        GuardPollOutcome poll( uint64_t now_mono_ns ) noexcept;

    private:
        GuardPollOutcome poll_impl( bool use_live_clock, uint64_t override_now_ns ) noexcept;

        light_ai::platform::UniqueFd fd_;
        void* map_ = nullptr;
        ipc::GuardControlShm last_valid_snap_ {};
        bool has_last_valid_ = false;
    };
}  // namespace sys
