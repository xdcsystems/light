// SPDX-License-Identifier: MIT
// Unit tests for PR-W7-04b:
//   - Core kQuietWatch fix: compute_gpu_qos_schedule_ex() guaranteed P1 floor on human_addressed
//   - Two-threshold VisionFoaLoop attention override (soft/hard thresholds + 100 ms anti-chatter)
//   - AreaRegistry::route_sdr_by_modality() deterministic 8-modality SDR routing on Profile A1

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include "biocore/adex_tier1_event_qos.hpp"
#include "biocore/area_registry.hpp"
#include "check.hpp"
#include "suites.hpp"
#include "vision/vision_foa_loop.hpp"

namespace
{
    namespace bc = biocore;

    using light_ai::vision::FoaConfig;
    using light_ai::vision::FoaController;
    using light_ai::vision::FoaFallbackReason;
    using light_ai::vision::FoaPose;
    using light_ai::vision::FoaState;
    using light_ai::vision::FoaStepInput;
    using light_ai::vision::FoaStepOutput;

    constexpr double kPi = 3.14159265358979323846;

    struct ExpectedSdrRoute
    {
        bc::SdrModality modality;
        uint8_t primary_col;
        uint8_t secondary_col;
        uint16_t t0_slice_begin;
        uint16_t t0_slice_end;
        bc::AreaPriorityClass priority;
    };

    FoaConfig make_override_cfg( const float soft, const float hard, const uint64_t min_interval_us ) noexcept
    {
        FoaConfig cfg {};
        cfg.override_soft_salience = soft;
        cfg.override_hard_salience = hard;
        cfg.override_min_interval_us = min_interval_us;
        return cfg;
    }

    void check_qos_human_floor_quiet_watch( TestRun& t )
    {
        bc::GpuQosBudget budget {};
        budget.frame_budget_ms = 10.0;
        budget.p0_reserved_ms = 1.5;
        budget.p1_max_ms = 3.0;
        budget.p2_max_ms = 1.5;
        budget.p3_min_slack_ms = 1.0;

        constexpr uint32_t quiet_watch_frames = 16u;
        constexpr uint32_t frame_ms = 10u;
        uint32_t first_exit_ms = 0u;

        // 16 consecutive 10 ms frames (160 ms) under P0 saturation (p0_elapsed_ms > frame_budget_ms).
        for ( uint32_t f = 0u; f < quiet_watch_frames; ++f )
        {
            bc::GpuQosDecision human_dec {};
            const Status st_h = bc::compute_gpu_qos_schedule_ex(
                budget, 10.5, 0.01, 256u, true, true, 4u, human_dec );
            CHECK( t, st_h.ok() );
            CHECK( t, human_dec.allow_p0 );
            CHECK( t, human_dec.overrun );
            CHECK( t, human_dec.allow_p1 );
            CHECK( t, human_dec.p1_edge_budget > 0u );
            CHECK_EQ( t, human_dec.p1_edge_budget, 4u );
            CHECK( t, human_dec.human_floor_applied );
            CHECK_NEAR( t, human_dec.p1_allocated_ms, 0.04, 1e-12 );
            if ( ( first_exit_ms == 0u ) && ( human_dec.p1_edge_budget > 0u ) )
            {
                first_exit_ms = ( f + 1u ) * frame_ms;
            }

            bc::GpuQosDecision bg_dec {};
            const Status st_b = bc::compute_gpu_qos_schedule_ex(
                budget, 10.5, 0.01, 256u, true, false, 4u, bg_dec );
            CHECK( t, st_b.ok() );
            CHECK( t, bg_dec.overrun );
            CHECK( t, !bg_dec.allow_p1 );
            CHECK_EQ( t, bg_dec.p1_edge_budget, 0u );
            CHECK( t, !bg_dec.human_floor_applied );
            CHECK_EQ( t, bg_dec.p1_allocated_ms, 0.0 );
        }
        CHECK( t, ( first_exit_ms > 0u ) && ( first_exit_ms <= 160u ) );

        // Tight remaining_ms where p1_cap_ms < p1_est_edge_ms and floor_edges == 0 clamps to >= 1 edge.
        bc::GpuQosDecision tight_dec {};
        CHECK( t, bc::compute_gpu_qos_schedule_ex(
                      budget, 9.9, 0.5, 10u, false, true, 0u, tight_dec ).ok() );
        CHECK( t, !tight_dec.overrun );
        CHECK( t, tight_dec.allow_p1 );
        CHECK_EQ( t, tight_dec.p1_edge_budget, 1u );
        CHECK( t, tight_dec.human_floor_applied );
        CHECK_NEAR( t, tight_dec.p1_allocated_ms, 0.5, 1e-12 );

        // Pending edges smaller than floor request caps at p1_pending_edges.
        bc::GpuQosDecision cap_dec {};
        CHECK( t, bc::compute_gpu_qos_schedule_ex(
                      budget, 10.5, 0.02, 2u, false, true, 8u, cap_dec ).ok() );
        CHECK_EQ( t, cap_dec.p1_edge_budget, 2u );
        CHECK( t, cap_dec.human_floor_applied );

        // Normal headroom: floor not needed (human_floor_applied == false).
        bc::GpuQosDecision norm_dec {};
        CHECK( t, bc::compute_gpu_qos_schedule_ex(
                      budget, 1.0, 0.01, 100u, true, true, 4u, norm_dec ).ok() );
        CHECK_EQ( t, norm_dec.p1_edge_budget, 100u );
        CHECK( t, !norm_dec.human_floor_applied );

        // Zero pending edges: floor not applied.
        bc::GpuQosDecision zero_dec {};
        CHECK( t, bc::compute_gpu_qos_schedule_ex(
                      budget, 10.5, 0.01, 0u, false, true, 4u, zero_dec ).ok() );
        CHECK( t, !zero_dec.allow_p1 );
        CHECK_EQ( t, zero_dec.p1_edge_budget, 0u );
        CHECK( t, !zero_dec.human_floor_applied );
    }

    void check_qos_human_floor_fail_closed( TestRun& t )
    {
        const bc::GpuQosBudget valid_budget {};
        bc::GpuQosDecision sentinel {};
        sentinel.allow_p1 = true;
        sentinel.p1_edge_budget = 77u;
        sentinel.p1_allocated_ms = 1.23;
        sentinel.human_floor_applied = true;

        bc::GpuQosDecision out = sentinel;
        bc::GpuQosBudget nan_budget = valid_budget;
        nan_budget.frame_budget_ms = std::numeric_limits<double>::quiet_NaN();
        const Status st_nan = bc::compute_gpu_qos_schedule_ex(
            nan_budget, 1.0, 0.01, 16u, false, true, 4u, out );
        CHECK_EQ( t, st_nan.code(), Errc::Invalid );

        bc::GpuQosBudget zero_budget = valid_budget;
        zero_budget.frame_budget_ms = 0.0;
        const Status st_zero = bc::compute_gpu_qos_schedule_ex(
            zero_budget, 1.0, 0.01, 16u, false, true, 4u, out );
        CHECK_EQ( t, st_zero.code(), Errc::Invalid );

        const Status st_neg_p0 = bc::compute_gpu_qos_schedule_ex(
            valid_budget, -0.5, 0.01, 16u, false, true, 4u, out );
        CHECK_EQ( t, st_neg_p0.code(), Errc::Invalid );

        const Status st_neg_p1 = bc::compute_gpu_qos_schedule_ex(
            valid_budget, 1.0, -0.01, 16u, false, true, 4u, out );
        CHECK_EQ( t, st_neg_p1.code(), Errc::Invalid );

        const Status st_inf = bc::compute_gpu_qos_schedule_ex(
            valid_budget, 1.0, std::numeric_limits<double>::infinity(), 16u, false, true, 4u, out );
        CHECK_EQ( t, st_inf.code(), Errc::Invalid );

        CHECK_EQ( t, out.allow_p1, sentinel.allow_p1 );
        CHECK_EQ( t, out.p1_edge_budget, sentinel.p1_edge_budget );
        CHECK_EQ( t, out.p1_allocated_ms, sentinel.p1_allocated_ms );
        CHECK_EQ( t, out.human_floor_applied, sentinel.human_floor_applied );
    }

    void check_foa_soft_override_and_antichatter( TestRun& t )
    {
        FoaController ctrl {};
        FoaConfig cfg {};
        cfg.min_dwell_us = 120000u;
        cfg.cooldown_us = 150000u;
        cfg.override_soft_salience = 0.75f;
        cfg.override_hard_salience = 0.92f;
        cfg.override_min_interval_us = 100000u;
        cfg.max_slew_per_sec = 2.0f;
        cfg.requested_gain = 0.5;
        CHECK( t, ctrl.init( cfg ).ok() );

        FoaStepOutput out {};
        FoaStepInput in {};
        in.now_us = 10000u;
        in.target_valid = true;
        in.target_confidence = 0.95f;
        in.frame_luma = 0.5f;
        in.target_pose = FoaPose { 0.5f, 0.5f, 1.0f };
        in.target_salience = 0.0f;
        CHECK( t, ctrl.step( in, out ).ok() );
        CHECK_EQ( t, out.state, FoaState::Fixate );
        CHECK( t, !out.saccade_triggered && !out.override_triggered );

        // Below soft salience during Fixate dwell (20 ms < 120 ms min_dwell_us) -> blocked.
        in.now_us = 20000u;
        in.target_pose = FoaPose { 0.25f, 0.50f, 0.60f };
        in.target_salience = 0.50f;
        CHECK( t, ctrl.step( in, out ).ok() );
        CHECK_EQ( t, out.state, FoaState::Fixate );
        CHECK( t, !out.saccade_triggered && !out.override_triggered );

        // Soft salience >= 0.75 breaks Fixate min_dwell_us (30 ms < 120 ms) immediately -> Saccade.
        in.now_us = 30000u;
        in.target_salience = 0.80f;
        CHECK( t, ctrl.step( in, out ).ok() );
        CHECK_EQ( t, out.state, FoaState::Saccade );
        CHECK( t, out.saccade_triggered && out.override_triggered );

        // Snap target to active pose to transition Saccade -> Cooldown at t = 40000u.
        in.now_us = 40000u;
        in.target_pose = out.active_pose;
        in.target_salience = 0.0f;
        CHECK( t, ctrl.step( in, out ).ok() );
        CHECK_EQ( t, out.state, FoaState::Cooldown );

        // Rapid re-trigger within 100 ms anti-chatter window (30 ms since last override) -> blocked.
        in.now_us = 60000u;
        in.target_pose = FoaPose { 0.80f, 0.80f, 0.50f };
        in.target_salience = 0.95f;
        CHECK( t, ctrl.step( in, out ).ok() );
        CHECK_EQ( t, out.state, FoaState::Cooldown );
        CHECK( t, !out.saccade_triggered && !out.override_triggered );

        // After >= 100 ms since last override (90 ms in 150 ms Cooldown) -> breaks Cooldown.
        in.now_us = 130000u;
        in.target_salience = 0.80f;
        CHECK( t, ctrl.step( in, out ).ok() );
        CHECK_EQ( t, out.state, FoaState::Saccade );
        CHECK( t, out.saccade_triggered && out.override_triggered );
    }

    void check_foa_hard_override_oscillation( TestRun& t )
    {
        FoaController ctrl {};
        FoaConfig cfg {};
        cfg.min_dwell_us = 120000u;
        cfg.cooldown_us = 80000u;
        cfg.target_timeout_us = 200000u;
        cfg.requested_gain = 2.0;
        CHECK( t, ctrl.init( cfg ).ok() );

        constexpr uint64_t step_us = 10000u;
        uint64_t ts = 2000000u;
        bool saw_osc = false;
        FoaStepOutput out {};

        // Excite 10 Hz oscillation until FallbackFull(Oscillation) triggers.
        for ( uint32_t i = 0u; i < 120u; ++i )
        {
            const double t_sec = static_cast<double>( i ) * static_cast<double>( step_us ) * 1e-6;
            const float wave = static_cast<float>( 0.25 * std::sin( 2.0 * kPi * 10.0 * t_sec ) );
            FoaStepInput oin {};
            oin.now_us = ts;
            oin.target_valid = true;
            oin.target_confidence = 0.95f;
            oin.frame_luma = 0.5f;
            oin.target_pose = FoaPose { 0.5f + wave, 0.5f, 0.6f };
            oin.target_salience = 0.20f;
            CHECK( t, ctrl.step( oin, out ).ok() );
            if ( ( out.state == FoaState::FallbackFull ) &&
                 ( out.fallback_reason == FoaFallbackReason::Oscillation ) )
            {
                saw_osc = true;
                break;
            }
            ts += step_us;
        }
        CHECK( t, saw_osc );

        // Hard salience >= 0.92 breaks FallbackFull(Oscillation) directly into Saccade & resets osc detector.
        FoaStepInput hard_in {};
        hard_in.now_us = ts + step_us;
        hard_in.target_valid = true;
        hard_in.target_confidence = 0.95f;
        hard_in.frame_luma = 0.5f;
        hard_in.target_pose = FoaPose { 0.20f, 0.25f, 0.50f };
        hard_in.target_salience = 0.95f;
        CHECK( t, ctrl.step( hard_in, out ).ok() );
        CHECK_EQ( t, out.state, FoaState::Saccade );
        CHECK_EQ( t, out.fallback_reason, FoaFallbackReason::None );
        CHECK( t, out.saccade_triggered && out.override_triggered );

        // Subsequent steady target stays out of FallbackFull (osc detector cleanly reset).
        FoaStepInput follow_in = hard_in;
        follow_in.now_us = ts + ( 2u * step_us );
        follow_in.target_salience = 0.0f;
        CHECK( t, ctrl.step( follow_in, out ).ok() );
        CHECK( t, out.state != FoaState::FallbackFull );
        CHECK_EQ( t, out.fallback_reason, FoaFallbackReason::None );
        CHECK( t, !out.override_triggered );
    }

    void check_foa_hard_override_timeout_and_guards( TestRun& t )
    {
        FoaController ctrl {};
        FoaConfig cfg {};
        cfg.min_dwell_us = 120000u;
        cfg.cooldown_us = 80000u;
        cfg.target_timeout_us = 200000u;
        CHECK( t, ctrl.init( cfg ).ok() );

        FoaStepOutput out {};
        FoaStepInput init_in {};
        init_in.now_us = 1000000u;
        init_in.target_valid = true;
        init_in.target_confidence = 0.95f;
        init_in.frame_luma = 0.5f;
        init_in.target_pose = FoaPose { 0.5f, 0.5f, 1.0f };
        CHECK( t, ctrl.step( init_in, out ).ok() );

        // Trigger Timeout fallback.
        FoaStepInput to_in {};
        to_in.now_us = 1300000u;
        to_in.target_valid = false;
        to_in.frame_luma = 0.5f;
        CHECK( t, ctrl.step( to_in, out ).ok() );
        CHECK_EQ( t, out.state, FoaState::FallbackFull );
        CHECK_EQ( t, out.fallback_reason, FoaFallbackReason::Timeout );

        // Hard override exits Timeout fallback directly into Saccade.
        FoaStepInput hard_in = init_in;
        hard_in.now_us = 1310000u;
        hard_in.target_pose = FoaPose { 0.25f, 0.30f, 0.50f };
        hard_in.target_salience = 0.95f;
        CHECK( t, ctrl.step( hard_in, out ).ok() );
        CHECK_EQ( t, out.state, FoaState::Saccade );
        CHECK_EQ( t, out.fallback_reason, FoaFallbackReason::None );
        CHECK( t, out.saccade_triggered && out.override_triggered );

        // Safety fallbacks (NpuOverload, DarkFrame, Occlusion) MUST NOT be overridden even at salience 1.0.
        FoaStepInput npu_in = hard_in;
        npu_in.now_us = 1500000u;
        npu_in.npu_overloaded = true;
        npu_in.target_salience = 1.0f;
        CHECK( t, ctrl.step( npu_in, out ).ok() );
        CHECK_EQ( t, out.state, FoaState::FallbackFull );
        CHECK_EQ( t, out.fallback_reason, FoaFallbackReason::NpuOverload );
        CHECK( t, !out.override_triggered );

        FoaStepInput dark_in = hard_in;
        dark_in.now_us = 1700000u;
        dark_in.frame_luma = 0.01f;
        dark_in.target_salience = 1.0f;
        CHECK( t, ctrl.step( dark_in, out ).ok() );
        CHECK_EQ( t, out.state, FoaState::FallbackFull );
        CHECK_EQ( t, out.fallback_reason, FoaFallbackReason::DarkFrame );
        CHECK( t, !out.override_triggered );

        FoaStepInput occ_in = hard_in;
        occ_in.now_us = 1900000u;
        occ_in.target_confidence = 0.05f;
        occ_in.target_salience = 1.0f;
        CHECK( t, ctrl.step( occ_in, out ).ok() );
        CHECK_EQ( t, out.state, FoaState::FallbackFull );
        CHECK_EQ( t, out.fallback_reason, FoaFallbackReason::Occlusion );
        CHECK( t, !out.override_triggered );
    }

    void check_foa_override_fail_closed_validation( TestRun& t )
    {
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        FoaController ctrl {};
        const FoaConfig good_cfg {};
        CHECK( t, ctrl.init( good_cfg ).ok() );

        // Invalid override configs must fail closed without mutating initialized controller.
        const std::array<FoaConfig, 7u> bad_cfgs = { {
            make_override_cfg( 0.0f, 0.92f, 100000u ),
            make_override_cfg( 1.0f, 0.92f, 100000u ),
            make_override_cfg( nan_f, 0.92f, 100000u ),
            make_override_cfg( 0.75f, 0.75f, 100000u ),
            make_override_cfg( 0.75f, 1.05f, 100000u ),
            make_override_cfg( 0.75f, nan_f, 100000u ),
            make_override_cfg( 0.75f, 0.92f, 99999u ),
        } };
        for ( const FoaConfig& bad_cfg : bad_cfgs )
        {
            CHECK_EQ( t, ctrl.init( bad_cfg ).code(), Errc::Invalid );
        }
        CHECK( t, ctrl.initialized() );
        CHECK_EQ( t, ctrl.config().override_soft_salience, good_cfg.override_soft_salience );
        CHECK_EQ( t, ctrl.config().override_hard_salience, good_cfg.override_hard_salience );
        CHECK_EQ( t, ctrl.config().override_min_interval_us, good_cfg.override_min_interval_us );

        // Invalid target_salience (NaN, -0.1, 1.5) must fail closed with zero mutation to out or state.
        FoaStepOutput sentinel {};
        sentinel.state = FoaState::Cooldown;
        sentinel.override_triggered = true;
        sentinel.effective_gain = 0.42;

        FoaStepOutput out = sentinel;
        const std::array<float, 3u> bad_saliences = { { nan_f, -0.1f, 1.5f } };
        for ( const float bad_sal : bad_saliences )
        {
            FoaStepInput bad_in {};
            bad_in.now_us = 1000000u;
            bad_in.target_valid = true;
            bad_in.target_confidence = 0.95f;
            bad_in.frame_luma = 0.5f;
            bad_in.target_pose = FoaPose { 0.25f, 0.25f, 0.50f };
            bad_in.target_salience = bad_sal;
            CHECK_EQ( t, ctrl.step( bad_in, out ).code(), Errc::Invalid );
        }
        CHECK_EQ( t, out.state, sentinel.state );
        CHECK_EQ( t, out.override_triggered, sentinel.override_triggered );
        CHECK_EQ( t, out.effective_gain, sentinel.effective_gain );
        CHECK_EQ( t, ctrl.state(), FoaState::Fixate );
        CHECK_EQ( t, ctrl.saccade_count(), uint64_t { 0u } );
    }

    void check_area_registry_sdr_modality_routing( TestRun& t )
    {
        bc::AreaRegistry reg {};
        bc::AreaSdrRoute sentinel {};
        sentinel.primary_col = 99u;
        sentinel.secondary_col = 88u;
        sentinel.t0_slice_begin = 11u;
        sentinel.t0_slice_end = 22u;
        sentinel.priority = bc::AreaPriorityClass::P1PfcSalience;

        // Uninitialized registry fails closed without mutating out_route.
        bc::AreaSdrRoute out = sentinel;
        CHECK_EQ( t, reg.route_sdr_by_modality( bc::SdrModality::Vision, out ).code(), Errc::Invalid );
        CHECK_EQ( t, out.primary_col, sentinel.primary_col );
        CHECK_EQ( t, out.secondary_col, sentinel.secondary_col );
        CHECK_EQ( t, out.t0_slice_begin, sentinel.t0_slice_begin );
        CHECK_EQ( t, out.t0_slice_end, sentinel.t0_slice_end );
        CHECK_EQ( t, out.priority, sentinel.priority );

        CHECK( t, reg.init_profile_a1().ok() );

        const std::array<ExpectedSdrRoute, 8u> expected = { {
            { bc::SdrModality::Vision, 0u, 1u, 0u, 24u, bc::AreaPriorityClass::P3SensoryFoa },
            { bc::SdrModality::Audio, 2u, 3u, 44u, 60u, bc::AreaPriorityClass::P3SensoryFoa },
            { bc::SdrModality::SpeechLexicon, 3u, 14u, 60u, 76u, bc::AreaPriorityClass::P3SensoryFoa },
            { bc::SdrModality::MultimodalBind, 4u, 6u, 76u, 92u, bc::AreaPriorityClass::P2AssocMemory },
            { bc::SdrModality::SpatialFoa, 5u, 0u, 92u, 108u, bc::AreaPriorityClass::P3SensoryFoa },
            { bc::SdrModality::SalienceControl, 10u, 11u, 164u, 174u, bc::AreaPriorityClass::P1PfcSalience },
            { bc::SdrModality::ExecutiveWm, 13u, 14u, 192u, 200u, bc::AreaPriorityClass::P1PfcSalience },
            { bc::SdrModality::MemoryEpisodic, 8u, 9u, 136u, 150u, bc::AreaPriorityClass::P2AssocMemory },
        } };

        for ( const ExpectedSdrRoute& row : expected )
        {
            bc::AreaSdrRoute route {};
            CHECK( t, reg.route_sdr_by_modality( row.modality, route ).ok() );
            CHECK_EQ( t, route.primary_col, row.primary_col );
            CHECK_EQ( t, route.secondary_col, row.secondary_col );
            CHECK_EQ( t, route.t0_slice_begin, row.t0_slice_begin );
            CHECK_EQ( t, route.t0_slice_end, row.t0_slice_end );
            CHECK_EQ( t, route.priority, row.priority );

            const bc::AreaSpec* spec = reg.area_ptr( route.primary_col );
            CHECK( t, spec != nullptr );
            if ( spec != nullptr )
            {
                CHECK_EQ( t, route.t0_slice_begin, spec->t0_slice_begin );
                CHECK_EQ( t, route.t0_slice_end, spec->t0_slice_end );
                CHECK_EQ( t, route.priority, spec->priority );
            }
        }

        // Invalid enum values fail closed without mutating out_route.
        out = sentinel;
        CHECK_EQ( t, reg.route_sdr_by_modality( static_cast<bc::SdrModality>( 8u ), out ).code(), Errc::Invalid );
        CHECK_EQ( t, reg.route_sdr_by_modality( static_cast<bc::SdrModality>( 255u ), out ).code(), Errc::Invalid );
        CHECK_EQ( t, out.primary_col, sentinel.primary_col );
        CHECK_EQ( t, out.secondary_col, sentinel.secondary_col );
        CHECK_EQ( t, out.t0_slice_begin, sentinel.t0_slice_begin );
        CHECK_EQ( t, out.t0_slice_end, sentinel.t0_slice_end );
        CHECK_EQ( t, out.priority, sentinel.priority );
    }
}  // namespace

void test_qos_floor_foa_override( TestRun& t )
{
    check_qos_human_floor_quiet_watch( t );
    check_qos_human_floor_fail_closed( t );
    check_foa_soft_override_and_antichatter( t );
    check_foa_hard_override_oscillation( t );
    check_foa_hard_override_timeout_and_guards( t );
    check_foa_override_fail_closed_validation( t );
    check_area_registry_sdr_modality_routing( t );
}
