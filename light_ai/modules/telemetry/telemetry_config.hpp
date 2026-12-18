// SPDX-License-Identifier: MIT
// modules/telemetry/telemetry_config.hpp
// Configuration, file-permission checks (<= 0600), loopback detection, and constant-time Bearer auth.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "core/status.hpp"

namespace telemetry
{
    inline constexpr uint16_t kDefaultPort = 8088u;
    inline constexpr uint32_t kDefaultSseIntervalMs = 250u;
    inline constexpr uint32_t kDefaultWriteTimeoutMs = 5000u;
    inline constexpr uint32_t kMaxSseClientsLimit = 4u;

    struct TelemetryConfig
    {
        std::string bind_host = "127.0.0.1";
        uint16_t port = kDefaultPort;
        std::string shm_name = "/light_ai_telemetry_v1";
        std::string token_file;
        uint32_t sse_interval_ms = kDefaultSseIntervalMs;
        uint32_t write_timeout_ms = kDefaultWriteTimeoutMs;
        uint32_t max_sse_clients = kMaxSseClientsLimit;
        bool allow_ephemeral_port = false;
    };

    void scrub_string( std::string& s ) noexcept;
    bool is_loopback_address( const std::string& host ) noexcept;
    bool constant_time_equals( std::string_view expected, std::string_view candidate ) noexcept;
    Status load_bearer_token( const std::string& path, std::string& out_token ) noexcept;
    Status validate_telemetry_config_fields( const TelemetryConfig& cfg ) noexcept;
    Status validate_telemetry_config( const TelemetryConfig& cfg, std::string& out_token ) noexcept;
    Status load_telemetry_config( const std::string& path, TelemetryConfig& out_cfg, std::string& out_token );
}  // namespace telemetry
