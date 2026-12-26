// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/ipc_contracts.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "guard_rules.hpp"

namespace light_ai::guard
{
    // Preallocated once at startup: 1024 entries (~160 KiB) covers > 10 s at 50-100 Hz.
    inline constexpr std::size_t kGuardIncidentRingCapacity = 1024u;
    inline constexpr uint64_t kGuardIncidentWindowNs = 10000000000ULL;

    struct GuardIncidentSnapshot
    {
        uint64_t captured_mono_ns = 0ULL;
        uint32_t seq = 0u;
        uint32_t ext_flags = 0u;
        uint64_t ts_mono_ns = 0ULL;
        uint32_t inv_flags = 0u;
        uint32_t nonfinite_mask = 0u;
        uint64_t train_session_id = 0ULL;
        uint64_t train_lesson_seq = 0ULL;
        uint64_t w_curr_fnv1a = 0ULL;
        uint32_t train_state = 0u;
        uint32_t train_trial_idx = 0u;
        uint32_t slow_stdp_passes = 0u;
        uint32_t rewards_applied = 0u;
        uint32_t rewards_rejected = 0u;
        uint32_t w_hot_bytes = 0u;
        uint32_t safe_hold_reason = 0u;
        uint32_t mem_available_kib = 0u;
        uint32_t cma_free_kib = 0u;
        uint32_t cgroup_mem_kib = 0u;
        float ion_drift_max = 0.0f;
        float w_min = 0.0f;
        float w_p50 = 0.0f;
        float w_max = 0.0f;
        float w_sat_frac = 0.0f;
        float dw_mean_rel = 0.0f;
        float dw_max_abs = 0.0f;
        float rate_hz_win = 0.0f;
        float silence_bio_sec = 0.0f;
        float high_hz_bio_sec = 0.0f;
        float last_da_applied = 0.0f;
        float rt_p99_jitter_ms = 0.0f;
        float max_temp_c = 0.0f;
        bool thermal_ok = false;
        bool meminfo_ok = false;
        bool cgroup_ok = false;
    };

    struct GuardIncidentMeta
    {
        ipc::GuardStopReason reason = ipc::GuardStopReason::None;
        double observed_value = 0.0;
        double limit_value = 0.0;
        uint64_t stop_mono_ns = 0ULL;
        uint32_t limits_crc32c = 0u;
        uint64_t session_id = 0ULL;
        uint64_t lesson_seq = 0ULL;
        uint32_t trial_idx = 0u;
        std::string_view wire_session_id {};
    };

    GuardIncidentSnapshot make_incident_snapshot( uint64_t captured_mono_ns,
                                                  const ipc::TelemetrySnapshotShm& snap,
                                                  const GuardSensorSample& sensors ) noexcept;

    const char* guard_stop_reason_name( ipc::GuardStopReason reason ) noexcept;

    // Preallocated startup-only ring buffer for B8 incident snapshot history (zero hot-path allocs).
    class GuardSnapshotRing : private NonMovable<GuardSnapshotRing>
    {
    public:
        GuardSnapshotRing() noexcept = default;
        ~GuardSnapshotRing() = default;

        // Allocates the backing vector ONCE at startup (cap in 1..kGuardIncidentRingCapacity).
        Status init( std::size_t cap = kGuardIncidentRingCapacity ) noexcept;

        // O(1), zero-allocation push; overwrites oldest entry once full.
        void push( const GuardIncidentSnapshot& entry ) noexcept;
        void clear() noexcept;

        std::size_t size() const noexcept { return count_; }
        std::size_t capacity() const noexcept { return buf_.size(); }
        bool empty() const noexcept { return count_ == 0u; }

        // Index 0 = oldest retained entry, size() - 1 = newest.
        const GuardIncidentSnapshot& at_chronological( std::size_t idx ) const noexcept;

    private:
        std::vector<GuardIncidentSnapshot> buf_ {};
        std::size_t head_ = 0u;
        std::size_t count_ = 0u;
    };

    // B8 atomic JSON incident writer: writes reason, values, session/lesson/trial, and last 10 s
    // of snapshots from ring into incident_dir/incident_<stop_mono_ns>_<pid>_<attempt>.json.
    // Synchronous: the file is fsync'ed before the atomic rename, so it may stall on slow storage.
    // Never throws; leaves *out_written_path untouched on error.
    Status write_guard_incident_json( std::string_view incident_dir,
                                      const GuardIncidentMeta& meta,
                                      const GuardSnapshotRing& ring,
                                      std::string* out_written_path = nullptr ) noexcept;
}  // namespace light_ai::guard
