// SPDX-License-Identifier: MIT
// modules/telemetry/telemetry_json.hpp
// Zero-PII JSON formatting for TelemetrySnapshotShm and health endpoint.
#pragma once

#include <string>

#include "core/ipc_contracts.hpp"

namespace telemetry
{
    void format_health_json( bool shm_attached, std::string& out );
    void format_telemetry_json( const ipc::TelemetrySnapshotShm& snap, std::string& out );
}  // namespace telemetry
