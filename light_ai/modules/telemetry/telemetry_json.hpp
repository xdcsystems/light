// SPDX-License-Identifier: MIT
// modules/telemetry/telemetry_json.hpp
// Zero-PII JSON formatting for TelemetrySnapshotShm and health endpoint.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "core/ipc_contracts.hpp"
#include "fixed_buf.hpp"

namespace telemetry
{
    // Capacity of one serialized snapshot (worst case with ABI v3 training fields is under 4.5 KiB) and one SSE frame.
    constexpr size_t kJsonBufBytes = 6144u;
    inline constexpr uint64_t kStaleThresholdMs = 1000uLL;
    using JsonBuf = FixedBuf<kJsonBufBytes>;

    // Computes snapshot age in ms from CLOCK_MONOTONIC timestamps (PR-GUARD-01a G8).
    // ts_mono_ns == 0 is always stale; now_mono_ns <= ts_mono_ns clamps age_ms to 0 (fresh);
    // age_ms > kStaleThresholdMs marks out_stale = true.
    [[nodiscard]] uint64_t compute_snapshot_age_ms( uint64_t now_mono_ns, uint64_t ts_mono_ns, bool& out_stale ) noexcept;

    // Computes combined G9 nonfinite_mask: snap.nonfinite_mask OR every kNonFinite* bit whose float field is non-finite.
    [[nodiscard]] uint32_t compute_nonfinite_mask( const ipc::TelemetrySnapshotShm& snap ) noexcept;

    // Static health bodies (no allocation): {"status":"ok","shm_attached":true|false}\n
    [[nodiscard]] std::string_view format_health_json_sv( bool shm_attached ) noexcept;

    // Formats /health JSON with age_ms and optional stale reason (PR-GUARD-01a G8) into out without clearing it.
    [[nodiscard]] bool append_health_json_buf( bool shm_attached, bool stale, uint64_t age_ms, bool age_known, JsonBuf& out ) noexcept;

    // Formats /api/v1/snapshot 503 stale error body with reason "stale" and age_ms (PR-GUARD-01a G8).
    [[nodiscard]] bool append_stale_error_json_buf( uint64_t age_ms, bool age_known, JsonBuf& out ) noexcept;

    // Appends the snapshot JSON (terminated by "]}\n") to out without clearing it. Returns false, with out.overflow set,
    // when the bytes do not fit; the bytes appended before the failure stay in out.
    [[nodiscard]] bool append_telemetry_json_buf( const ipc::TelemetrySnapshotShm& snap, JsonBuf& out ) noexcept;

    // Same as above, including top-level "age_ms" (for /api/v1/snapshot per PR-GUARD-01a G8).
    [[nodiscard]] bool append_telemetry_json_buf( const ipc::TelemetrySnapshotShm& snap, uint64_t age_ms, JsonBuf& out ) noexcept;

    // Allocating wrappers (tests and tooling): clear out, then delegate to the functions above.
    void format_health_json( bool shm_attached, std::string& out );
    void format_telemetry_json( const ipc::TelemetrySnapshotShm& snap, std::string& out );
}  // namespace telemetry
