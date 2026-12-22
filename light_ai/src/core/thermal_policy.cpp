// SPDX-License-Identifier: MIT
// src/core/thermal_policy.cpp
// Pure hysteresis thermal policy state machine (zero POSIX I/O; hardware sysfs writes belong to sys/).

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

#include "core/thermal_policy.hpp"

namespace
{
    core::ThermalLevel step_from_normal( const float t_c ) noexcept
    {
        if ( t_c >= core::kThermalEnterL3C )
        {
            return core::ThermalLevel::Emergency;
        }
        if ( t_c >= core::kThermalEnterL2C )
        {
            return core::ThermalLevel::Throttle2;
        }
        if ( t_c >= core::kThermalEnterL1C )
        {
            return core::ThermalLevel::Throttle1;
        }
        return core::ThermalLevel::Normal;
    }

    core::ThermalLevel step_from_throttle1( const float t_c ) noexcept
    {
        if ( t_c >= core::kThermalEnterL3C )
        {
            return core::ThermalLevel::Emergency;
        }
        if ( t_c >= core::kThermalEnterL2C )
        {
            return core::ThermalLevel::Throttle2;
        }
        if ( t_c < core::kThermalExitL1ToL0C )
        {
            return core::ThermalLevel::Normal;
        }
        return core::ThermalLevel::Throttle1;
    }

    core::ThermalLevel step_from_throttle2( const float t_c ) noexcept
    {
        if ( t_c >= core::kThermalEnterL3C )
        {
            return core::ThermalLevel::Emergency;
        }
        if ( t_c < core::kThermalExitL2ToL1C )
        {
            return core::ThermalLevel::Throttle1;
        }
        return core::ThermalLevel::Throttle2;
    }

    core::ThermalLevel step_from_emergency( const float t_c ) noexcept
    {
        if ( t_c < core::kThermalExitL3ToL1C )
        {
            return core::ThermalLevel::Throttle1;
        }
        return core::ThermalLevel::Emergency;
    }

    core::ThermalLevel next_level( const core::ThermalLevel current, const float t_c ) noexcept
    {
        if ( !std::isfinite( t_c ) )
        {
            return core::ThermalLevel::Emergency;
        }

        switch ( current )
        {
            case core::ThermalLevel::Normal:
                return step_from_normal( t_c );
            case core::ThermalLevel::Throttle1:
                return step_from_throttle1( t_c );
            case core::ThermalLevel::Throttle2:
                return step_from_throttle2( t_c );
            case core::ThermalLevel::Emergency:
                return step_from_emergency( t_c );
        }
        return core::ThermalLevel::Emergency;
    }

    void populate_level_outputs( const core::ThermalPolicyConfig& cfg,
                                 const core::ThermalLevel level,
                                 core::ThermalAction& action ) noexcept
    {
        action.a76_max_freq_khz = ( level == core::ThermalLevel::Normal ) ? cfg.normal_a76_max_khz : cfg.throttle1_a76_max_khz;
        action.set_pwm_full = cfg.has_pwm_fan && ( level != core::ThermalLevel::Normal );
        action.freeze_biocore_idle = ( level == core::ThermalLevel::Emergency );

        switch ( level )
        {
            case core::ThermalLevel::Normal:
                action.opencl_duty_scale = 1.0f;
                action.target_vision_fps = cfg.normal_vision_fps;
                action.ipc_update.pause_curiosity = 0u;
                action.ipc_update.max_llama_threads = cfg.normal_llama_threads;
                action.ipc_update.pause_noncritical_llm = 0u;
                action.ipc_update.pause_voice = 0u;
                return;
            case core::ThermalLevel::Throttle1:
                action.opencl_duty_scale = 0.5f;
                action.target_vision_fps = cfg.normal_vision_fps;
                action.ipc_update.pause_curiosity = 1u;
                action.ipc_update.max_llama_threads = cfg.throttle1_llama_threads;
                action.ipc_update.pause_noncritical_llm = 0u;
                action.ipc_update.pause_voice = 0u;
                return;
            case core::ThermalLevel::Throttle2:
                action.opencl_duty_scale = 0.5f;
                action.target_vision_fps = cfg.throttle2_vision_fps;
                action.ipc_update.pause_curiosity = 1u;
                action.ipc_update.max_llama_threads = cfg.throttle1_llama_threads;
                action.ipc_update.pause_noncritical_llm = 1u;
                action.ipc_update.pause_voice = 0u;
                return;
            case core::ThermalLevel::Emergency:
                action.opencl_duty_scale = 0.0f;
                action.target_vision_fps = 0u;
                action.ipc_update.pause_curiosity = 1u;
                action.ipc_update.max_llama_threads = 0u;
                action.ipc_update.pause_noncritical_llm = 1u;
                action.ipc_update.pause_voice = 1u;
                return;
        }
    }
}  // namespace

namespace core
{
    float compute_policy_temp_c( const ThermalSample& sample ) noexcept
    {
        const std::array<float, 5> temps = { { sample.soc_c, sample.bigcore0_c, sample.bigcore1_c, sample.gpu_c, sample.npu_c } };
        // Fail-closed: any non-finite sensor makes the policy temperature NaN (sensor fault), never a partial max.
        if ( !std::all_of( temps.begin(), temps.end(), []( const float t ) noexcept { return std::isfinite( t ); } ) )
        {
            return std::numeric_limits<float>::quiet_NaN();
        }
        return *std::max_element( temps.begin(), temps.end() );
    }

    ThermalPolicy::ThermalPolicy( const ThermalPolicyConfig& config ) noexcept
      : config_( config )
    {
    }

    ThermalAction ThermalPolicy::update( const ThermalSample& sample ) noexcept
    {
        const float t_policy = compute_policy_temp_c( sample );
        const bool fault = !std::isfinite( t_policy );
        const ThermalLevel prev = std::exchange( level_, next_level( level_, t_policy ) );

        if ( ( level_ == ThermalLevel::Emergency ) && ( prev != ThermalLevel::Emergency ) )
        {
            pending_emergency_checkpoint_ = true;
        }

        ThermalAction action{};
        action.level = level_;
        action.t_policy_c = t_policy;
        action.level_changed = ( level_ != prev );
        action.sensor_fault = fault;
        action.request_bion_checkpoint = pending_emergency_checkpoint_;

        action.ipc_update.ts_mono_ns = sample.ts_mono_ns;
        action.ipc_update.thermal_level = static_cast<uint8_t>( level_ );
        action.ipc_update.temp_soc_c = sample.soc_c;
        action.ipc_update.temp_gpu_c = sample.gpu_c;

        populate_level_outputs( config_, level_, action );
        return action;
    }
}  // namespace core
