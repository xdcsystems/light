// SPDX-License-Identifier: MIT
// include/sys/thermal_sysfs.hpp
// RK3588 sysfs thermal governor driver: reads 5 thermal zones (soc, bigcore0, bigcore1, gpu, npu),
// feeds core::ThermalPolicy, and applies Cortex-A76 policy4/policy6 cpufreq OPP caps (< 64 KiB, 0 heap).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "core/thermal_policy.hpp"

namespace light_ai::sys
{
    inline constexpr std::size_t kThermalZoneCount = 5u;
    inline constexpr std::size_t kA76PolicyCount = 2u;
    inline constexpr std::size_t kSysfsPathMaxBytes = 256u;
    inline constexpr std::size_t kMaxScannedThermalZones = 32u;

    enum class ThermalZoneSlot : std::size_t
    {
        Soc = 0u,
        BigCore0 = 1u,
        BigCore1 = 2u,
        Gpu = 3u,
        Npu = 4u,
    };

    // Pure parsers (zero heap, std::from_chars) for sysfs millidegrees C and kHz files.
    bool parse_millidegrees_c( std::string_view text, float& out_c ) noexcept;
    bool parse_khz_value( std::string_view text, uint32_t& out_khz ) noexcept;

    class ThermalSysfs : private NonMovable<ThermalSysfs>
    {
    public:
        ThermalSysfs() noexcept = default;
        ~ThermalSysfs() = default;

        // Discovers the 5 RK3588 thermal zones and caches initial policy4/policy6 max OPPs under sysfs_root.
        // Never throws and performs zero heap allocations. Missing zones are allowed at init so poll_once()
        // fails closed into Emergency (NaN sensor fault) rather than silently skipping thermal protection.
        Status init( std::string_view sysfs_root = "/sys",
                     const core::ThermalPolicyConfig& policy_cfg = core::ThermalPolicyConfig{} ) noexcept;

        // Reads all 5 thermal zones into out. Any missing/unreadable/malformed zone is set to quiet_NaN
        // and returns false so ThermalPolicy::update() triggers fail-closed L3 Emergency.
        bool read_sample( uint64_t ts_mono_ns, core::ThermalSample& out ) const noexcept;

        // Applies A76 policy4/policy6 scaling_max_freq cap (restoring cached hardware max OPP when
        // action.a76_max_freq_khz == 0). Skips pwm1 writes when policy_cfg.has_pwm_fan == false (PF-9).
        Status apply_action( const core::ThermalAction& action ) noexcept;

        // 1 Hz governor tick: reads sensors, updates hysteresis policy, and applies cpufreq action.
        core::ThermalAction poll_once( uint64_t ts_mono_ns, Status* apply_st = nullptr ) noexcept;

        void ack_emergency_checkpoint() noexcept { policy_.ack_emergency_checkpoint(); }
        bool pending_emergency_checkpoint() const noexcept { return policy_.pending_emergency_checkpoint(); }
        core::ThermalLevel level() const noexcept { return policy_.level(); }
        const core::ThermalSample& last_sample() const noexcept { return last_sample_; }
        bool initialized() const noexcept { return initialized_; }
        bool zone_discovered( ThermalZoneSlot slot ) const noexcept;
        uint32_t cached_policy_max_khz( std::size_t policy_idx ) const noexcept;

    private:
        using PathBuf = std::array<char, kSysfsPathMaxBytes>;

        void discover_zones( std::string_view sysfs_root ) noexcept;
        void setup_cpufreq_paths( std::string_view sysfs_root ) noexcept;
        void setup_pwm_path( std::string_view sysfs_root ) noexcept;

        core::ThermalPolicy policy_ {};
        core::ThermalSample last_sample_ {};
        std::array<PathBuf, kThermalZoneCount> zone_temp_paths_ {};
        std::array<bool, kThermalZoneCount> zone_found_ {};
        std::array<PathBuf, kA76PolicyCount> a76_max_freq_paths_ {};
        std::array<uint32_t, kA76PolicyCount> initial_a76_max_khz_ {};
        std::array<uint32_t, kA76PolicyCount> last_applied_khz_ {};
        PathBuf pwm_path_ {};
        bool initialized_ = false;
    };

    static_assert( sizeof( ThermalSysfs ) < 65536u, "ThermalSysfs must stay strictly under 64 KiB RAM budget" );
}  // namespace light_ai::sys
