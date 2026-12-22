// SPDX-License-Identifier: MIT
// include/core/thermal_policy.hpp
// SDK-free 3-level hysteresis thermal governor state machine (Master Plan v3.0 s4.5.9 C + PF-9 passive heatsink).
#pragma once

#include <cstdint>

#include "core/ipc_contracts.hpp"

namespace core
{
    enum class ThermalLevel : uint8_t
    {
        Normal = 0,     // L0 (< 70 C)
        Throttle1 = 1,  // L1 (>= 70 C, exit < 65 C -> L0)
        Throttle2 = 2,  // L2 (>= 75 C, exit < 70 C -> L1)
        Emergency = 3,  // L3 (>= 80 C, exit < 72 C -> L1)
    };

    inline constexpr float kThermalEnterL1C = 70.0f;
    inline constexpr float kThermalExitL1ToL0C = 65.0f;
    inline constexpr float kThermalEnterL2C = 75.0f;
    inline constexpr float kThermalExitL2ToL1C = 70.0f;
    inline constexpr float kThermalEnterL3C = 80.0f;
    inline constexpr float kThermalExitL3ToL1C = 72.0f;

    // PF-9 RK3588 passive heatsink: exact cpufreq OPP <= 1.8 GHz on Cortex-A76 policy4/policy6.
    inline constexpr uint32_t kThermalA76Throttle1MaxKhz = 1800000u;

    struct ThermalSample
    {
        uint64_t ts_mono_ns = 0u;
        float soc_c = 0.0f;
        float bigcore0_c = 0.0f;
        float bigcore1_c = 0.0f;
        float gpu_c = 0.0f;
        float npu_c = 0.0f;
    };

    struct ThermalPolicyConfig
    {
        bool has_pwm_fan = false;  // PF-9: passive heatsink has no pwm1 (false avoids ENOENT writes)
        uint32_t normal_a76_max_khz = 0u;  // 0 = unclamped / restore hardware max OPP
        uint32_t throttle1_a76_max_khz = kThermalA76Throttle1MaxKhz;
        uint8_t normal_llama_threads = 3u;
        uint8_t throttle1_llama_threads = 2u;
        uint8_t normal_vision_fps = 30u;
        uint8_t throttle2_vision_fps = 18u;
    };

    struct ThermalAction
    {
        ThermalLevel level = ThermalLevel::Normal;
        float t_policy_c = 0.0f;
        bool level_changed = false;
        bool sensor_fault = false;
        bool request_bion_checkpoint = false;
        bool freeze_biocore_idle = false;
        bool set_pwm_full = false;
        uint32_t a76_max_freq_khz = 0u;
        float opencl_duty_scale = 1.0f;
        uint8_t target_vision_fps = 30u;
        ipc::ThermalPolicyUpdate ipc_update{};
    };

    // Returns max(soc, bigcore0, bigcore1, gpu, npu), or quiet_NaN if any sensor reading is non-finite.
    float compute_policy_temp_c( const ThermalSample& sample ) noexcept;

    class ThermalPolicy
    {
    public:
        explicit ThermalPolicy( const ThermalPolicyConfig& config = ThermalPolicyConfig{} ) noexcept;

        ThermalAction update( const ThermalSample& sample ) noexcept;
        void ack_emergency_checkpoint() noexcept { pending_emergency_checkpoint_ = false; }
        bool pending_emergency_checkpoint() const noexcept { return pending_emergency_checkpoint_; }
        ThermalLevel level() const noexcept { return level_; }
        const ThermalPolicyConfig& config() const noexcept { return config_; }

    private:
        ThermalPolicyConfig config_;
        ThermalLevel level_ = ThermalLevel::Normal;
        bool pending_emergency_checkpoint_ = false;
    };
}  // namespace core
