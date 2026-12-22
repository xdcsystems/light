// SPDX-License-Identifier: MIT
// Unit tests for core/thermal_policy.hpp (3-level hysteresis, passive PF-9 OPP cap, NaN fail-safe, checkpoint latch).

#include <cmath>
#include <limits>

#include "check.hpp"
#include "core/thermal_policy.hpp"
#include "suites.hpp"

namespace
{
    core::ThermalSample make_uniform_sample( const uint64_t ts_ns, const float temp_c ) noexcept
    {
        return core::ThermalSample { ts_ns, temp_c, temp_c, temp_c, temp_c, temp_c };
    }

    void check_master_plan_trajectory( TestRun& t )
    {
        core::ThermalPolicy policy {};
        CHECK_EQ( t, static_cast<uint8_t>( policy.level() ), static_cast<uint8_t>( core::ThermalLevel::Normal ) );

        // 60 -> L0
        const core::ThermalAction a60 = policy.update( make_uniform_sample( 1u, 60.0f ) );
        CHECK_EQ( t, static_cast<uint8_t>( a60.level ), 0u );
        CHECK( t, !a60.level_changed );
        CHECK( t, !a60.set_pwm_full );
        CHECK_EQ( t, a60.a76_max_freq_khz, 0u );
        CHECK_EQ( t, a60.ipc_update.pause_curiosity, 0u );
        CHECK_EQ( t, a60.ipc_update.max_llama_threads, 3u );

        // 70 -> L1 (PF-9 passive cap 1800000 kHz, no pwm1 write)
        const core::ThermalAction a70 = policy.update( make_uniform_sample( 2u, 70.0f ) );
        CHECK_EQ( t, static_cast<uint8_t>( a70.level ), 1u );
        CHECK( t, a70.level_changed );
        CHECK( t, !a70.set_pwm_full );
        CHECK_EQ( t, a70.a76_max_freq_khz, core::kThermalA76Throttle1MaxKhz );
        CHECK_NEAR( t, a70.opencl_duty_scale, 0.5f, 1e-6f );
        CHECK_EQ( t, a70.ipc_update.pause_curiosity, 1u );
        CHECK_EQ( t, a70.ipc_update.max_llama_threads, 2u );
        CHECK_EQ( t, a70.ipc_update.pause_noncritical_llm, 0u );

        // 67 -> hold L1 (hysteresis exit is < 65 C)
        const core::ThermalAction a67 = policy.update( make_uniform_sample( 3u, 67.0f ) );
        CHECK_EQ( t, static_cast<uint8_t>( a67.level ), 1u );
        CHECK( t, !a67.level_changed );

        // 64 -> return L0
        const core::ThermalAction a64 = policy.update( make_uniform_sample( 4u, 64.0f ) );
        CHECK_EQ( t, static_cast<uint8_t>( a64.level ), 0u );
        CHECK( t, a64.level_changed );
        CHECK_EQ( t, a64.ipc_update.pause_curiosity, 0u );
    }

    void check_l2_l3_and_recovery( TestRun& t )
    {
        core::ThermalPolicy policy {};

        // 75 -> L2
        const core::ThermalAction a75 = policy.update( make_uniform_sample( 10u, 75.0f ) );
        CHECK_EQ( t, static_cast<uint8_t>( a75.level ), 2u );
        CHECK_EQ( t, a75.ipc_update.pause_noncritical_llm, 1u );
        CHECK_EQ( t, a75.ipc_update.pause_voice, 0u );
        CHECK_EQ( t, a75.target_vision_fps, 18u );

        // 72 -> hold L2 (exit is < 70 C)
        const core::ThermalAction a72 = policy.update( make_uniform_sample( 11u, 72.0f ) );
        CHECK_EQ( t, static_cast<uint8_t>( a72.level ), 2u );

        // 80 -> L3 Emergency (latched checkpoint + pause_voice + freeze)
        const core::ThermalAction a80 = policy.update( make_uniform_sample( 12u, 80.0f ) );
        CHECK_EQ( t, static_cast<uint8_t>( a80.level ), 3u );
        CHECK( t, a80.request_bion_checkpoint );
        CHECK( t, policy.pending_emergency_checkpoint() );
        CHECK( t, a80.freeze_biocore_idle );
        CHECK_EQ( t, a80.ipc_update.pause_voice, 1u );
        CHECK_EQ( t, a80.ipc_update.pause_curiosity, 1u );

        // 79 -> stay L3, checkpoint remains latched until caller acknowledges completion
        const core::ThermalAction a79_unacked = policy.update( make_uniform_sample( 13u, 79.0f ) );
        CHECK_EQ( t, static_cast<uint8_t>( a79_unacked.level ), 3u );
        CHECK( t, a79_unacked.request_bion_checkpoint );
        CHECK( t, a79_unacked.freeze_biocore_idle );

        // Once acknowledged, checkpoint must NOT re-trigger while remaining in L3
        policy.ack_emergency_checkpoint();
        CHECK( t, !policy.pending_emergency_checkpoint() );
        const core::ThermalAction a79_acked = policy.update( make_uniform_sample( 14u, 79.0f ) );
        CHECK_EQ( t, static_cast<uint8_t>( a79_acked.level ), 3u );
        CHECK( t, !a79_acked.request_bion_checkpoint );
        CHECK( t, a79_acked.freeze_biocore_idle );

        // 71 -> exit L3 directly to L1 (< 72 C)
        const core::ThermalAction a71 = policy.update( make_uniform_sample( 15u, 71.0f ) );
        CHECK_EQ( t, static_cast<uint8_t>( a71.level ), 1u );
        CHECK( t, !a71.freeze_biocore_idle );
        CHECK_EQ( t, a71.ipc_update.pause_voice, 0u );

        // Re-entering L3 re-arms the emergency checkpoint latch
        const core::ThermalAction a81 = policy.update( make_uniform_sample( 16u, 81.0f ) );
        CHECK_EQ( t, static_cast<uint8_t>( a81.level ), 3u );
        CHECK( t, a81.request_bion_checkpoint );
        CHECK( t, policy.pending_emergency_checkpoint() );
    }

    void check_max_sensor_pwm_and_fault( TestRun& t )
    {
        // T_policy = max(soc, bigcore0, bigcore1, gpu, npu)
        const core::ThermalSample mixed { 20u, 55.0f, 58.0f, 76.5f, 61.0f, 60.0f };
        CHECK_NEAR( t, core::compute_policy_temp_c( mixed ), 76.5f, 1e-6f );

        core::ThermalPolicyConfig fan_cfg {};
        fan_cfg.has_pwm_fan = true;
        core::ThermalPolicy fan_policy( fan_cfg );
        const core::ThermalAction act = fan_policy.update( mixed );
        CHECK_EQ( t, static_cast<uint8_t>( act.level ), 2u );
        CHECK( t, act.set_pwm_full );
        CHECK_NEAR( t, act.ipc_update.temp_soc_c, 55.0f, 1e-6f );
        CHECK_NEAR( t, act.ipc_update.temp_gpu_c, 61.0f, 1e-6f );

        // Non-finite sensor reading triggers fail-safe L3 Emergency
        core::ThermalSample nan_sample = make_uniform_sample( 21u, 50.0f );
        nan_sample.npu_c = std::numeric_limits<float>::quiet_NaN();
        CHECK( t, std::isnan( core::compute_policy_temp_c( nan_sample ) ) );

        core::ThermalPolicy fault_policy {};
        const core::ThermalAction fault_act = fault_policy.update( nan_sample );
        CHECK( t, fault_act.sensor_fault );
        CHECK_EQ( t, static_cast<uint8_t>( fault_act.level ), 3u );
        CHECK( t, fault_act.request_bion_checkpoint );
        CHECK_EQ( t, fault_act.ipc_update.pause_voice, 1u );
    }
}  // namespace

void test_thermal_policy( TestRun& t )
{
    check_master_plan_trajectory( t );
    check_l2_l3_and_recovery( t );
    check_max_sensor_pwm_and_fault( t );
}
