// SPDX-License-Identifier: MIT
// modules/telemetry/telemetry_json.hpp
// Zero-PII JSON formatting for TelemetrySnapshotShm and health endpoint.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

#include "core/ipc_contracts.hpp"
#include "fixed_buf.hpp"

namespace telemetry
{
    // Capacity of one serialized snapshot (the worst case is well under 2 KiB) and of one SSE frame.
    constexpr size_t kJsonBufBytes = 4096u;
    using JsonBuf = FixedBuf<kJsonBufBytes>;

    // Static health bodies (no allocation): {"status":"ok","shm_attached":true|false}\n
    [[nodiscard]] std::string_view format_health_json_sv( bool shm_attached ) noexcept;

    // Appends the snapshot JSON (terminated by "]}\n") to out without clearing it. Returns false, with out.overflow set,
    // when the bytes do not fit; the bytes appended before the failure stay in out.
    [[nodiscard]] bool append_telemetry_json_buf( const ipc::TelemetrySnapshotShm& snap, JsonBuf& out ) noexcept;

    // Allocating wrappers (tests and tooling): clear out, then delegate to the functions above.
    void format_health_json( bool shm_attached, std::string& out );
    void format_telemetry_json( const ipc::TelemetrySnapshotShm& snap, std::string& out );
}  // namespace telemetry
