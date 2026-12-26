// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "core/ipc_contracts.hpp"
#include "guard_limits.hpp"

namespace light_ai::guard
{
    inline constexpr size_t kGuardReasonCount = 18u;  // GuardStopReason 0..17

    struct GuardSensorSample
    {
        uint64_t sample_seq = 0ULL;

        bool thermal_ok = false;
        float max_temp_c = 0.0f;

        bool meminfo_ok = false;
        uint32_t mem_available_kib = 0u;
        uint32_t cma_free_kib = 0u;

        bool cgroup_ok = false;
        uint32_t cgroup_mem_kib = 0u;
        uint64_t cgroup_oom_delta = 0ULL;
        uint64_t cgroup_oom_kill_delta = 0ULL;

        bool slot_check_ok = false;
        bool slot_tampered = false;
    };

    struct GuardTickInput
    {
        uint64_t now_mono_ns = 0ULL;
        bool post_300k_profile = false;

        bool core_alive = false;
        bool telem_attached = false;
        bool telem_read_ok = false;
        ipc::TelemetrySnapshotShm snap {};

        bool host_hb_required = false;
        bool host_hb_seen = false;
        uint64_t last_host_rx_mono_ns = 0ULL;

        bool dose_mismatch = false;
        double dose_observed = 0.0;
        double dose_limit = 0.0;

        bool corridor_other_fault = false;
        double corridor_observed = 0.0;
        double corridor_limit = 0.0;

        bool external_stop = false;
        ipc::GuardStopReason external_reason = ipc::GuardStopReason::None;
        double external_observed = 0.0;
        double external_limit = 0.0;

        GuardSensorSample sensors {};
    };

    struct GuardEvalState
    {
        ipc::GuardState state = ipc::GuardState::Arming;
        bool latched = false;
        ipc::GuardStopReason reason = ipc::GuardStopReason::None;
        double observed_value = 0.0;
        double limit_value = 0.0;
        uint64_t stop_mono_ns = 0ULL;

        bool arm_started = false;
        uint64_t arm_start_mono_ns = 0ULL;

        uint32_t last_telem_seq = 0u;
        uint64_t last_telem_ts_mono_ns = 0ULL;
        uint64_t last_telem_advance_mono_ns = 0ULL;

        bool rate_high_active = false;
        uint64_t rate_high_last_ts_mono_ns = 0ULL;
        double rate_high_bio_sec = 0.0;
        std::array<uint32_t, kGuardReasonCount> confirm_counts {};
        std::array<uint64_t, kGuardReasonCount> last_confirm_sample_id {};
        std::array<bool, kGuardReasonCount> confirm_sample_seen {};
    };

    struct GuardDecision
    {
        ipc::GuardState state = ipc::GuardState::Arming;
        bool latched = false;
        ipc::GuardStopReason reason = ipc::GuardStopReason::None;
        double observed_value = 0.0;
        double limit_value = 0.0;
        uint64_t stop_mono_ns = 0ULL;
    };

    // Caller contract:
    // - limits come from load/parse_guard_limits_* or are defaults: they are validated there, not on every tick;
    // - host_hb_required must be set for every supervised session (it is false only for bench runs without a host);
    // - snap.train_state 3/4 (done/aborted) is not a rule here: the caller ends the session on it.
    // Pure I/O-free rule evaluator (B1, B2, B4, B5, B6, B7, B10, all 17 reason codes).
    // Once latched in GuardState::Stop, subsequent calls are strictly idempotent (B9: no resume).
    GuardDecision evaluate_guard_tick( const GuardLimits& limits,
                                       const GuardTickInput& input,
                                       GuardEvalState& state ) noexcept;
}  // namespace light_ai::guard
