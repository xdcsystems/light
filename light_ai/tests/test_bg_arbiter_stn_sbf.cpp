// SPDX-License-Identifier: MIT
// tests/test_bg_arbiter_stn_sbf.cpp -- Unit tests for PR-W7-04a (5-channel BgCognitiveArbiter, STN brake, SBF,
// 64N logical intent-readout adapter, and Col 14 VLPFC_E W_hot <= 620.3 KiB budget).
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "biocore/area_registry.hpp"
#include "biocore/basal_ganglia.hpp"
#include "check.hpp"
#include "core/bg_action_directive.hpp"

namespace
{
    biocore::BgState make_neutral_bg() noexcept
    {
        biocore::BgState st {};
        st.theta_go = 0.55;
        st.conflict_threshold = 0.80;
        st.go.fill( 0.40 );
        st.no_go.fill( 0.10 );
        return st;
    }

    void test_five_channels_and_speech_gate_fail_closed( TestRun& t )
    {
        // Neutral/resting sub-threshold state must return kQuietWatch and speech_disinhibited == false.
        biocore::BgState st_quiet = make_neutral_bg();
        biocore::SbfTimingState sbf_quiet {};
        const biocore::BgArbiterConfig cfg {};
        biocore::BgArbiterInput in_quiet {};
        in_quiet.dt_ms = 0.5;
        biocore::BgArbiterStepResult res_quiet {};
        CHECK( t, biocore::bg_cognitive_arbiter_step( cfg, in_quiet, st_quiet, sbf_quiet, res_quiet ).ok() );
        CHECK( t, !res_quiet.stn_brake_fired );
        CHECK( t, !res_quiet.speech_disinhibited );
        CHECK_EQ( t, static_cast<uint8_t>( res_quiet.directive ),
                  static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ) );

        // Verify each of the 5 channels wins cleanly; speech_disinhibited is true ONLY when Ch 2 > theta_go.
        for ( std::size_t ch = 0u; ch < biocore::kBgChannelCount; ++ch )
        {
            biocore::BgState st = make_neutral_bg();
            st.go[ch] = 0.72;
            biocore::SbfTimingState sbf {};
            biocore::BgArbiterInput in {};
            in.eligibility[ch] = 1.0;
            in.rpe = 0.20;
            in.dt_ms = 0.5;
            in.task_switch_requested = ( ch == biocore::kBgChTaskSwitch );
            biocore::BgArbiterStepResult res {};
            CHECK( t, biocore::bg_cognitive_arbiter_step( cfg, in, st, sbf, res ).ok() );
            CHECK( t, !res.stn_brake_fired );
            const uint8_t expected =
                static_cast<uint8_t>( core::BgActionDirective::kChannel0 ) + static_cast<uint8_t>( ch );
            CHECK_EQ( t, static_cast<uint8_t>( res.directive ), expected );
            if ( ch == biocore::kBgChPbwmWm )
            {
                CHECK( t, res.pbwm_mode == biocore::BgPbwmGateMode::kUpdate );
            }
            CHECK_EQ( t, res.speech_disinhibited, ( ch == biocore::kBgChSpeechGate ) );
        }
    }

    void test_pace_da_isolation_positive_negative_and_coactive( TestRun& t )
    {
        biocore::SbfTimingState sbf {};
        biocore::BgArbiterConfig cfg {};
        cfg.pace_rpe_cap = 0.25;

        // Positive RPE clamped to +pace_rpe_cap when Ch 4 alone; non-PACE channels untouched.
        biocore::BgState st_pos = make_neutral_bg();
        st_pos.go[biocore::kBgChPaceCuriosity] = 0.65;
        biocore::BgArbiterInput in_pos {};
        in_pos.eligibility[biocore::kBgChPaceCuriosity] = 1.0;
        in_pos.rpe = 1.0;
        in_pos.pace_curiosity_drive = 0.8;
        biocore::BgArbiterStepResult res_pos {};
        CHECK( t, biocore::bg_cognitive_arbiter_step( cfg, in_pos, st_pos, sbf, res_pos ).ok() );
        CHECK( t, res_pos.pace_isolated );
        CHECK_NEAR( t, st_pos.rpe, 0.25, 1e-12 );
        CHECK_NEAR( t, st_pos.go[biocore::kBgChPbwmWm], 0.40, 1e-12 );

        // Negative RPE clamped to -pace_rpe_cap when Ch 4 alone.
        biocore::BgState st_neg = make_neutral_bg();
        st_neg.go[biocore::kBgChPaceCuriosity] = 0.65;
        biocore::BgArbiterInput in_neg {};
        in_neg.eligibility[biocore::kBgChPaceCuriosity] = 1.0;
        in_neg.rpe = -1.0;
        biocore::BgArbiterStepResult res_neg {};
        CHECK( t, biocore::bg_cognitive_arbiter_step( cfg, in_neg, st_neg, sbf, res_neg ).ok() );
        CHECK( t, res_neg.pace_isolated );
        CHECK_NEAR( t, st_neg.rpe, -0.25, 1e-12 );

        // When a non-PACE channel is co-active, Ch 4 eligibility is capped to pace_max_elig_when_other_active.
        biocore::BgState st_co = make_neutral_bg();
        biocore::BgArbiterInput in_co {};
        in_co.eligibility[biocore::kBgChPbwmWm] = 1.0;
        in_co.eligibility[biocore::kBgChPaceCuriosity] = 1.0;
        in_co.rpe = 0.8;
        biocore::BgArbiterStepResult res_co {};
        CHECK( t, biocore::bg_cognitive_arbiter_step( cfg, in_co, st_co, sbf, res_co ).ok() );
        CHECK( t, res_co.pace_isolated );
        CHECK_NEAR( t, st_co.go[biocore::kBgChPbwmWm], 0.48, 1e-12 );
        CHECK_NEAR( t, st_co.go[biocore::kBgChPaceCuriosity], 0.416, 1e-12 );
    }

    void test_stn_brake_acc_conflict_and_speech_inhibit( TestRun& t )
    {
        // Multi-channel conflict STN brake (>= 2 channels > conflict_threshold) suppresses PACE boost & forces quiet.
        biocore::BgState st = make_neutral_bg();
        st.go[biocore::kBgChPbwmWm] = 0.85;
        st.go[biocore::kBgChSpeechGate] = 0.88;
        biocore::SbfTimingState sbf {};
        const biocore::BgArbiterConfig cfg {};
        biocore::BgArbiterInput in {};
        in.pace_curiosity_drive = 1.0;
        in.dt_ms = 0.5;
        biocore::BgArbiterStepResult res {};
        CHECK( t, biocore::bg_cognitive_arbiter_step( cfg, in, st, sbf, res ).ok() );
        CHECK( t, res.stn_brake_fired );
        CHECK( t, !res.acc_conflict_brake_fired );
        CHECK( t, !res.speech_disinhibited );
        CHECK_NEAR( t, st.gpi[biocore::kBgChPaceCuriosity], 0.0, 1e-12 );
        CHECK_EQ( t, static_cast<uint8_t>( res.directive ),
                  static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ) );

        // ACC_CON external conflict brake forces kQuietWatch even with a single strong channel + PACE drive.
        biocore::BgState st_acc = make_neutral_bg();
        st_acc.go[biocore::kBgChTaskSwitch] = 0.78;
        biocore::BgArbiterInput in_acc {};
        in_acc.acc_conflict = 0.75;
        in_acc.pace_curiosity_drive = 1.0;
        in_acc.task_switch_requested = true;
        in_acc.dt_ms = 0.5;
        biocore::BgArbiterStepResult res_acc {};
        CHECK( t, biocore::bg_cognitive_arbiter_step( cfg, in_acc, st_acc, sbf, res_acc ).ok() );
        CHECK( t, res_acc.stn_brake_fired );
        CHECK( t, res_acc.acc_conflict_brake_fired );
        CHECK_NEAR( t, st_acc.gpi[biocore::kBgChPaceCuriosity], 0.0, 1e-12 );
        CHECK_EQ( t, static_cast<uint8_t>( res_acc.directive ),
                  static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ) );

        // Speech inhibit suppresses Ch 2 disinhibition without firing global STN brake.
        biocore::BgState st_sp = make_neutral_bg();
        st_sp.go[biocore::kBgChSpeechGate] = 0.76;
        biocore::BgArbiterInput in_sp {};
        in_sp.speech_inhibit = true;
        in_sp.dt_ms = 0.5;
        biocore::BgArbiterStepResult res_sp {};
        CHECK( t, biocore::bg_cognitive_arbiter_step( cfg, in_sp, st_sp, sbf, res_sp ).ok() );
        CHECK( t, !res_sp.stn_brake_fired );
        CHECK( t, !res_sp.speech_disinhibited );
        CHECK_EQ( t, static_cast<uint8_t>( res_sp.directive ),
                  static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ) );

        // PBWM clear mode when Ch 0 D2 NoGo >= pbwm_clear_nogo_threshold.
        biocore::BgState st_clr = make_neutral_bg();
        st_clr.no_go[biocore::kBgChPbwmWm] = 0.70;
        biocore::BgArbiterInput in_clr {};
        in_clr.dt_ms = 0.5;
        biocore::BgArbiterStepResult res_clr {};
        CHECK( t, biocore::bg_cognitive_arbiter_step( cfg, in_clr, st_clr, sbf, res_clr ).ok() );
        CHECK( t, res_clr.pbwm_mode == biocore::BgPbwmGateMode::kClear );
    }

    void test_sbf_zero_cerebellum_timing_and_fail_closed( TestRun& t )
    {
        biocore::SbfTimingState sbf {};
        // Invalid arm calls fail closed without mutation.
        CHECK( t, !biocore::sbf_arm( sbf, 5.0 ).ok() );
        CHECK( t, !biocore::sbf_arm( sbf, std::nan( "" ) ).ok() );
        CHECK( t, !biocore::sbf_arm( sbf, 100.0, 0.0 ).ok() );
        CHECK( t, !sbf.armed );

        // Arm for 100.0 ms interval and step via bg_cognitive_arbiter_step at dt = 0.5 ms (200 steps).
        CHECK( t, biocore::sbf_arm( sbf, 100.0, 0.90 ).ok() );
        CHECK( t, sbf.armed );
        // Direct sbf_step fail-closed checks on invalid dt_ms and corrupted non-finite phase.
        CHECK( t, !biocore::sbf_step( sbf, 0.0 ).ok() );
        CHECK( t, !biocore::sbf_step( sbf, -1.0 ).ok() );
        CHECK( t, !biocore::sbf_step( sbf, 1001.0 ).ok() );
        CHECK_NEAR( t, sbf.elapsed_ms, 0.0, 1e-12 );
        biocore::SbfTimingState bad_sbf = sbf;
        bad_sbf.phase[0] = std::nan( "" );
        CHECK( t, !biocore::sbf_step( bad_sbf, 0.5 ).ok() );
        CHECK_NEAR( t, bad_sbf.elapsed_ms, 0.0, 1e-12 );

        biocore::BgState st = make_neutral_bg();
        const biocore::BgArbiterConfig cfg {};
        biocore::BgArbiterInput in {};
        in.dt_ms = 0.5;
        biocore::BgArbiterStepResult res {};
        for ( uint32_t step = 0u; step < 200u; ++step )
        {
            CHECK( t, biocore::bg_cognitive_arbiter_step( cfg, in, st, sbf, res ).ok() );
            if ( step < 149u )
            {
                CHECK( t, !res.sbf_interval_ready );
            }
        }
        CHECK_NEAR( t, res.sbf_elapsed_ms, 100.0, 1e-9 );
        CHECK_NEAR( t, res.sbf_coincidence, 1.0, 1e-9 );
        CHECK( t, res.sbf_interval_ready );

        // Invalid arbiter input must not mutate st, sbf, or out.
        const double saved_elapsed = sbf.elapsed_ms;
        const double saved_go0 = st.go[0];
        biocore::BgArbiterInput bad_in = in;
        bad_in.acc_conflict = std::nan( "" );
        biocore::BgArbiterStepResult sentinel {};
        sentinel.sbf_elapsed_ms = 777.0;
        CHECK( t, !biocore::bg_cognitive_arbiter_step( cfg, bad_in, st, sbf, sentinel ).ok() );
        CHECK_NEAR( t, sbf.elapsed_ms, saved_elapsed, 1e-12 );
        CHECK_NEAR( t, st.go[0], saved_go0, 1e-12 );
        CHECK_NEAR( t, sentinel.sbf_elapsed_ms, 777.0, 1e-12 );

        biocore::sbf_reset( sbf );
        CHECK( t, !sbf.armed );
    }

    void test_intent_readout_64n_and_col14_hot_budget( TestRun& t )
    {
        // Verify exact 768 B (+0.75 KiB) hot state and Col 14 (VLPFC_E) W_hot <= 620.3 KiB (floor = 635,187 B).
        CHECK_EQ( t, sizeof( biocore::IntentReadoutHotState ),
                  static_cast<std::size_t>( biocore::kVlpfcIntentReadoutHotBytes ) );

        biocore::AreaRegistry reg;
        CHECK( t, reg.init_profile_a1().ok() );
        const auto& budgets = reg.budgets();
        constexpr uint64_t max_col14_hot_bytes = 635187uLL;
        CHECK( t, budgets.col_hot_sdr1_bytes[14] <= max_col14_hot_bytes );
        CHECK( t, budgets.col_hot_sdr2_bytes[14] <= max_col14_hot_bytes );
        CHECK_EQ( t, reg.areas()[14].extra_hot_bytes,
                  static_cast<uint64_t>( sizeof( biocore::IntentReadoutHotState ) ) );

        biocore::IntentReadoutHotState state {};
        biocore::intent_readout_reset( state );
        const std::array<uint32_t, 5> spk = { 7u, 71u, 135u, 2u, 199u };
        const std::array<float, 4> t0_slice = { 0.0f, 0.0f, 0.0f, 0.2f };
        biocore::IntentReadoutOutput out {};
        CHECK( t, biocore::intent_readout_step( state, spk.data(), spk.size(), 16384u, t0_slice, true, false, 0.8f,
                                                out )
                      .ok() );
        CHECK_EQ( t, out.top_node, 7u );
        CHECK_EQ( t, out.top_intent_class, 7u );
        CHECK( t, out.confidence > 0.5f );
        CHECK( t, out.speech_ready );

        // When STN brake fires, speech_ready must be false.
        biocore::IntentReadoutOutput brk_out {};
        CHECK( t, biocore::intent_readout_step( state, spk.data(), spk.size(), 16384u, t0_slice, true, true, 0.8f,
                                                brk_out )
                      .ok() );
        CHECK( t, !brk_out.speech_ready );

        // Tie-breaking: lowest node index wins deterministically.
        biocore::IntentReadoutHotState tie_st {};
        biocore::intent_readout_reset( tie_st );
        const std::array<uint32_t, 2> tie_spk = { 12u, 4u };
        const std::array<float, 4> zero_slice = { 0.0f, 0.0f, 0.0f, 0.0f };
        biocore::IntentReadoutOutput tie_out {};
        CHECK( t, biocore::intent_readout_step( tie_st, tie_spk.data(), tie_spk.size(), 16384u, zero_slice, true, false,
                                                0.8f, tie_out )
                      .ok() );
        CHECK_EQ( t, tie_out.top_node, 4u );

        // Fail-closed on nullptr spikes with count > 0, invalid decay, and negative state.activity.
        const float saved_act7 = state.activity[7];
        biocore::IntentReadoutOutput sentinel {};
        sentinel.top_node = 42u;
        CHECK( t, !biocore::intent_readout_step( state, nullptr, 1u, 16384u, t0_slice, true, false, 0.8f, sentinel )
                      .ok() );
        CHECK( t, !biocore::intent_readout_step( state, spk.data(), spk.size(), 16384u, t0_slice, true, false, 1.5f,
                                                 sentinel )
                      .ok() );
        biocore::IntentReadoutHotState neg_st = state;
        neg_st.activity[3] = -0.1f;
        CHECK( t, !biocore::intent_readout_step( neg_st, spk.data(), spk.size(), 16384u, t0_slice, true, false, 0.8f,
                                                 sentinel )
                      .ok() );
        CHECK_NEAR( t, state.activity[7], saved_act7, 1e-6 );
        CHECK_EQ( t, sentinel.top_node, 42u );
    }

    void test_bg_starvation_telemetry_and_abi_preserved( TestRun& t )
    {
        static_assert( sizeof( biocore::BgState ) == 208u, "BgState ABI must remain 208 bytes" );
        static_assert( std::is_trivially_copyable_v<biocore::BgStarvationTelemetry>,
                       "BgStarvationTelemetry must be trivially copyable" );

        biocore::BgStarvationTelemetry telem {};
        biocore::BgState st {};
        st.go = { 0.72, 0.20, 0.15, 0.10, 0.10 };
        st.no_go = { 0.05, 0.10, 0.10, 0.10, 0.10 };
        biocore::SbfTimingState sbf {};
        const biocore::BgArbiterConfig cfg {};
        biocore::BgArbiterInput in {};
        in.eligibility = { 1.0, 0.0, 0.0, 0.0, 0.0 };
        in.rpe = 0.20;
        in.dt_ms = 0.5;
        biocore::BgArbiterStepResult out {};

        // Step 1 & 2: Ch 0 wins -> Ch 0 stays 0, Ch 1..4 increment to 2.
        CHECK( t, biocore::bg_cognitive_arbiter_step( cfg, in, st, sbf, out, &telem ).ok() );
        CHECK( t, out.directive == core::BgActionDirective::kChannel0 );
        CHECK( t, biocore::bg_cognitive_arbiter_step( cfg, in, st, sbf, out, &telem ).ok() );
        CHECK_EQ( t, telem.starvation_ticks[0], 0u );
        CHECK_EQ( t, telem.max_starvation_ticks[0], 0u );
        for ( std::size_t ch = 1u; ch < biocore::kBgChannelCount; ++ch )
        {
            CHECK_EQ( t, telem.starvation_ticks[ch], 2u );
            CHECK_EQ( t, telem.max_starvation_ticks[ch], 2u );
        }

        // Step 3: Ch 2 wins -> Ch 2 resets to 0 while preserving max == 2; Ch 0 increments to 1; Ch 1,3,4 -> 3.
        st.go = { 0.10, 0.10, 0.75, 0.10, 0.10 };
        st.no_go = { 0.10, 0.10, 0.05, 0.10, 0.10 };
        in.eligibility = { 0.0, 0.0, 1.0, 0.0, 0.0 };
        CHECK( t, biocore::bg_cognitive_arbiter_step( cfg, in, st, sbf, out, &telem ).ok() );
        CHECK( t, out.directive == core::BgActionDirective::kChannel2 );
        CHECK_EQ( t, telem.starvation_ticks[2], 0u );
        CHECK_EQ( t, telem.max_starvation_ticks[2], 2u );
        CHECK_EQ( t, telem.starvation_ticks[0], 1u );
        CHECK_EQ( t, telem.max_starvation_ticks[0], 1u );
        CHECK_EQ( t, telem.starvation_ticks[1], 3u );
        CHECK_EQ( t, telem.max_starvation_ticks[1], 3u );

        // Step 4: ACC brake forces kQuietWatch -> all 5 channels increment.
        in.acc_conflict = 0.90;
        CHECK( t, biocore::bg_cognitive_arbiter_step( cfg, in, st, sbf, out, &telem ).ok() );
        CHECK( t, out.directive == core::BgActionDirective::kQuietWatch );
        CHECK_EQ( t, telem.starvation_ticks[2], 1u );
        CHECK_EQ( t, telem.max_starvation_ticks[2], 2u );
        CHECK_EQ( t, telem.starvation_ticks[0], 2u );
        CHECK_EQ( t, telem.starvation_ticks[1], 4u );

        // Fail-closed: invalid input (NaN rpe) must not mutate telemetry.
        const biocore::BgStarvationTelemetry saved = telem;
        in.rpe = std::numeric_limits<double>::quiet_NaN();
        CHECK( t, !biocore::bg_cognitive_arbiter_step( cfg, in, st, sbf, out, &telem ).ok() );
        for ( std::size_t ch = 0u; ch < biocore::kBgChannelCount; ++ch )
        {
            CHECK_EQ( t, telem.starvation_ticks[ch], saved.starvation_ticks[ch] );
            CHECK_EQ( t, telem.max_starvation_ticks[ch], saved.max_starvation_ticks[ch] );
        }

        // Saturation at UINT32_MAX and explicit reset.
        constexpr uint32_t kMaxU32 = std::numeric_limits<uint32_t>::max();
        telem.starvation_ticks[4] = kMaxU32;
        telem.max_starvation_ticks[4] = kMaxU32;
        biocore::BgArbiterStepResult quiet_res {};
        quiet_res.directive = core::BgActionDirective::kQuietWatch;
        biocore::bg_starvation_telemetry_update( quiet_res, telem );
        CHECK_EQ( t, telem.starvation_ticks[4], kMaxU32 );
        CHECK_EQ( t, telem.max_starvation_ticks[4], kMaxU32 );

        biocore::bg_starvation_telemetry_reset( telem );
        for ( std::size_t ch = 0u; ch < biocore::kBgChannelCount; ++ch )
        {
            CHECK_EQ( t, telem.starvation_ticks[ch], 0u );
            CHECK_EQ( t, telem.max_starvation_ticks[ch], 0u );
        }
    }
}  // namespace

void test_bg_arbiter_stn_sbf( TestRun& t )
{
    test_five_channels_and_speech_gate_fail_closed( t );
    test_pace_da_isolation_positive_negative_and_coactive( t );
    test_stn_brake_acc_conflict_and_speech_inhibit( t );
    test_sbf_zero_cerebellum_timing_and_fail_closed( t );
    test_intent_readout_64n_and_col14_hot_budget( t );
    test_bg_starvation_telemetry_and_abi_preserved( t );
}
