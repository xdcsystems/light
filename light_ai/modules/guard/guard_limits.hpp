// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "core/status.hpp"

namespace light_ai::guard
{
    // Hardcoded safety ceilings/floors (B3: INI values may be stricter, never softer).
    // Every constant cites its primary source (TZ = PR-GUARD-01 TZ, Plan = Master Plan v3.0).

    // TZ 4.3 B4 (proposal): max arming wait for first valid snapshot (ms)
    inline constexpr uint64_t kCodeArmingTimeoutMs = 60000ULL;
    // TZ 4.2 G8 & 4.3 B5: max telemetry snapshot age / seq freeze (ms)
    inline constexpr uint64_t kCodeTelemetryStaleMs = 1000ULL;
    // TZ 4.3 B6 & 4.5: max host heartbeat gap over link.sock (ms)
    inline constexpr uint64_t kCodeHostHeartbeatTimeoutMs = 5000ULL;

    // TZ 4.5, Plan 1.1/6.4, config/training/phase*.ini: ion conservation drift ceiling
    inline constexpr double kCodeIonDriftMax = 1.0e-9;
    // TZ 4.2 G5 & 5.3 T11 (proposal): silence duration with stimulus active (s)
    inline constexpr float kCodeSilenceBioSecMax = 0.5f;
    // TZ 4.2 G5 & 5.3 T11 (proposal): over-excitation duration above rate_hz_max (s)
    inline constexpr float kCodeHighHzBioSecMax = 0.5f;
    // TZ 4.2 G5 & config/training/phase*.ini: firing rate upper bound (Hz)
    inline constexpr float kCodeRateHzMax = 80.0f;
    // Plan 4.1: synaptic weight corridor floor (enforced once weights are published)
    inline constexpr float kCodeWMinFloor = 0.02f;
    // Plan 4.1 & TZ 4.5 (3.9 injection aborts on 1 sample): synaptic weight ceiling
    inline constexpr float kCodeWMaxCeil = 3.8f;
    // config/training/phase*.ini: max fraction of saturated weights
    inline constexpr float kCodeWSatFracMax = 0.10f;
    // TZ 5.3 T15: max single-weight absolute delta per training session
    inline constexpr float kCodeDwMaxAbsMax = 0.05f;
    // Plan 1.1 & config/training/phase*.ini: hot working set cap (768 KiB)
    inline constexpr uint32_t kCodeWHotMaxBytes = 786432u;
    // TZ 5.3 T4 & config/training/phase*.ini: max |da_delta| per step
    inline constexpr float kCodeDaDeltaAbsMax = 0.25f;
    // config/training/phase*.ini [hard_abort]: max RT p99 jitter (ms)
    inline constexpr float kCodeRtP99JitterMaxMs = 2.0f;

    // include/core/thermal_policy.hpp kThermalEnterL3C & TZ 4.5 (81 C injection)
    inline constexpr float kCodeTempMaxC = 80.0f;
    // Plan 1.1 & include/sys/meminfo_preflight.hpp: MemAvailable floor (600 MiB)
    inline constexpr uint32_t kCodeMemAvailableMinKiB = 600u * 1024u;
    // Plan 1.1 & include/sys/meminfo_preflight.hpp: CmaFree floor (150 MiB)
    inline constexpr uint32_t kCodeCmaFreeMinKiB = 150u * 1024u;
    // TZ 5.3 T12 (proposal, strictly below light_ai.service MemoryMax=1150M): 1000 MiB
    inline constexpr uint32_t kCodeCgroupMemMaxKiB = 1000u * 1024u;
    // Plan 1.2 & light_ai.service MemoryMax=1150M: post-300K hard cap <= 1000 MiB proposal
    inline constexpr uint32_t kCodeCgroupMemMax300kKiB = 1000u * 1024u;

    // TZ 4.5: critical faults abort on 1 sample; confirm counts > 1 are unspecified in TZ/Plan
    inline constexpr uint32_t kCodeMaxConfirmSamples = 1u;

    // Bounded INI file size cap matching modules/telemetry/telemetry_config.cpp
    inline constexpr size_t kGuardLimitsIniMaxBytes = 65536u;

    struct GuardLimits
    {
        uint64_t arming_timeout_ms = kCodeArmingTimeoutMs;
        uint64_t telemetry_stale_ms = kCodeTelemetryStaleMs;
        uint64_t host_heartbeat_timeout_ms = kCodeHostHeartbeatTimeoutMs;

        double ion_drift_max = kCodeIonDriftMax;
        float silence_bio_sec_max = kCodeSilenceBioSecMax;
        float high_hz_bio_sec_max = kCodeHighHzBioSecMax;
        float rate_hz_max = kCodeRateHzMax;
        float w_min_floor = kCodeWMinFloor;
        float w_max_ceil = kCodeWMaxCeil;
        float w_sat_frac_max = kCodeWSatFracMax;
        float dw_max_abs_max = kCodeDwMaxAbsMax;
        uint32_t w_hot_max_bytes = kCodeWHotMaxBytes;
        float da_delta_abs_max = kCodeDaDeltaAbsMax;
        float rt_p99_jitter_max_ms = kCodeRtP99JitterMaxMs;

        float temp_max_c = kCodeTempMaxC;
        uint32_t mem_available_min_kib = kCodeMemAvailableMinKiB;
        uint32_t cma_free_min_kib = kCodeCmaFreeMinKiB;
        uint32_t cgroup_mem_max_kib = kCodeCgroupMemMaxKiB;
        uint32_t cgroup_mem_max_300k_kib = kCodeCgroupMemMax300kKiB;

        uint32_t temp_confirm_samples = 1u;
        uint32_t mem_confirm_samples = 1u;
        uint32_t jitter_confirm_samples = 1u;
    };

    // Validate all fields against B3 ceilings/floors (stricter allowed, softer rejected).
    Status validate_guard_limits( const GuardLimits& limits ) noexcept;

    // Canonical deterministic CRC32C over explicit fields (padding-independent, -0.0 normalized).
    uint32_t compute_guard_limits_crc32c( const GuardLimits& limits ) noexcept;

    // Parse INI text into out_limits (atomic: out_limits is untouched on error).
    Status parse_guard_limits_ini_text( std::string_view ini_text, GuardLimits& out_limits ) noexcept;

    // Load INI file from path (O_NOFOLLOW, regular file, <= 64 KiB; atomic on error).
    Status load_guard_limits_ini_file( const char* path, GuardLimits& out_limits ) noexcept;
}  // namespace light_ai::guard
