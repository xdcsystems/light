// SPDX-License-Identifier: MIT
// Unit tests for externals/biocore/include/biocore/basal_ganglia.hpp:
// RPE sanitize, select_action lowest-index tie-break and theta_go gate, global and per-channel credit assignment,
// reversal learning, STN-GPe conflict brake, structural-lock bit marking, and fail-closed zero-mutation guards.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "biocore/basal_ganglia.hpp"
#include "check.hpp"
#include "core/bg_action_directive.hpp"
#include "suites.hpp"

namespace
{
    void check_compute_rpe( TestRun& t )
    {
        CHECK_NEAR( t, biocore::compute_rpe( 0.3, 0.8 ), 0.5, 1e-15 );
        CHECK_NEAR( t, biocore::compute_rpe( 0.8, 0.3 ), -0.5, 1e-15 );

        // Non-finite inputs collapse to 0
        CHECK_EQ( t, biocore::compute_rpe( std::nan( "" ), 0.3 ), 0.0 );
        CHECK_EQ( t, biocore::compute_rpe( 0.3, std::numeric_limits<double>::infinity() ), 0.0 );
        CHECK_EQ( t, biocore::compute_rpe( -std::numeric_limits<double>::infinity(), 0.3 ), 0.0 );

        // Clamped to [-1, 1]
        CHECK_NEAR( t, biocore::compute_rpe( -5.0, 10.0 ), 1.0, 1e-15 );
        CHECK_NEAR( t, biocore::compute_rpe( 5.0, -10.0 ), -1.0, 1e-15 );
    }

    void check_select_action_tie_break_and_gate( TestRun& t )
    {
        biocore::BgState st {};
        st.theta_go = 0.5;
        // GPi must be disinhibited (> 0) for action selection to proceed.
        for ( std::size_t i = 0u; i < biocore::kBgChannelCount; ++i )
        {
            st.gpi[i] = 1.0;
        }

        // Below theta: quiet
        for ( std::size_t i = 0u; i < biocore::kBgChannelCount; ++i )
        {
            st.go[i] = 0.4;
        }
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ) );

        // Single channel over theta -> that channel wins (gpi[2] > 0)
        st.go[2] = 0.9;
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kChannel2 ) );

        // Tie: lowest index wins
        st.go[0] = 0.95;
        st.go[1] = 0.95;
        st.go[2] = 0.95;
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kChannel0 ) );

        // Non-finite entries do not shadow a real winner
        st.go = {};
        st.go[0] = std::nan( "" );
        st.go[3] = 0.9;
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kChannel3 ) );

        // GPi zero on the best channel -> kQuietWatch even when go > theta_go.
        st.go = {};
        st.go[1] = 0.9;
        st.gpi[1] = 0.0;  // GPi not disinhibited
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ) );

        // Inhibited best channel does not short-circuit: the next disinhibited channel over theta wins.
        st.go[4] = 0.7;
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kChannel4 ) );
        // Non-finite control inputs: kQuietWatch.
        st.rpe = std::nan( "" );
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ) );
        st.rpe = 0.0;
        st.theta_go = std::numeric_limits<double>::infinity();
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ) );
    }

    void check_bg_update_dynamics( TestRun& t )
    {
        biocore::BgState st {};
        st.theta_go = 0.5;
        st.go.fill( 0.5 );
        st.no_go.fill( 0.3 );
        st.no_go[1] = std::nan( "" );
        biocore::bg_update( st, 1.0 );
        CHECK_EQ( t, st.rpe, 1.0 );
        CHECK_NEAR( t, st.go[0], 0.5 + biocore::kBgRpeLearnRate, 1e-15 );
        CHECK_NEAR( t, st.no_go[0], 0.3 - biocore::kBgRpeLearnRate, 1e-15 );
        CHECK_EQ( t, st.no_go[1], 0.0 );
        CHECK_EQ( t, st.stn_gpe[0], st.no_go[0] );
        CHECK( t, st.stn_gpe[biocore::kBgStnGlobalSlot] > 0.0 );
        CHECK_NEAR( t, st.gpi[0], st.go[0] - st.stn_gpe[0] - st.stn_gpe[biocore::kBgStnGlobalSlot], 1e-15 );
        // Channel 1 lost its NoGo (NaN reset to 0): least GPe inhibition, highest GPi, but all go[] tie: lowest index.
        CHECK( t, st.gpi[1] > st.gpi[0] );
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kChannel0 ) );
        // Negative RPE strengthens NoGo and closes the gate: GPi drops below 0 -> kQuietWatch.
        for ( int i = 0; i < 10; ++i )
        {
            biocore::bg_update( st, -1.0 );
        }
        CHECK( t, !( st.gpi[0] > 0.0 ) );
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ) );
        biocore::bg_update( st, std::nan( "" ) );
        CHECK_EQ( t, st.rpe, 0.0 );
        // Slice constants: [208, 256) inside the 256N connectome.
        CHECK_EQ( t, biocore::kBgMotorSliceBegin, 208u );
        CHECK_EQ( t, biocore::kBgMotorSliceEnd, 256u );
    }

    void check_stn_gpe_brake( TestRun& t )
    {
        biocore::BgState st {};
        st.conflict_threshold = 0.5;
        for ( std::size_t i = 0u; i < biocore::kBgChannelCount; ++i )
        {
            st.gpi[i] = 0.3;
            st.go[i] = 0.1;
        }
        // One channel over: no brake
        st.go[1] = 0.9;
        biocore::apply_stn_gpe_conflict_brake( st );
        CHECK( t, st.gpi[0] > 0.0 );

        // Two channels over: brake zeroes every gpi slot
        st.go[2] = 0.9;
        biocore::apply_stn_gpe_conflict_brake( st );
        for ( std::size_t i = 0u; i < biocore::kBgChannelCount; ++i )
        {
            CHECK_EQ( t, st.gpi[i], 0.0 );
        }

        // After brake: select_action() must return kQuietWatch even when go >> theta_go (integration test).
        st.theta_go = 0.1;
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ) );

        // NaN conflict_threshold: fail-safe -- brake fires immediately.
        biocore::BgState st2 {};
        st2.conflict_threshold = std::numeric_limits<double>::quiet_NaN();
        for ( std::size_t i = 0u; i < biocore::kBgChannelCount; ++i )
        {
            st2.gpi[i] = 1.0;
        }
        biocore::apply_stn_gpe_conflict_brake( st2 );
        for ( std::size_t i = 0u; i < biocore::kBgChannelCount; ++i )
        {
            CHECK_EQ( t, st2.gpi[i], 0.0 );
        }
    }

    void check_structural_lock_marking( TestRun& t )
    {
        std::array<uint64_t, 256> lock {};
        const uint16_t indices[4] = { 0u, 63u, 64u, 16000u };
        biocore::mark_structural_lock( lock, indices, 4u );

        // Bit 0 of word 0
        CHECK( t, ( lock[0] & 1uLL ) != 0uLL );
        // Bit 63 of word 0
        CHECK( t, ( lock[0] & ( 1uLL << 63u ) ) != 0uLL );
        // Bit 0 of word 1
        CHECK( t, ( lock[1] & 1uLL ) != 0uLL );
        // 16000 -> word 250, slot 0
        CHECK( t, ( lock[250] & 1uLL ) != 0uLL );

        // nullptr is tolerated
        biocore::mark_structural_lock( lock, nullptr, 0u );

        // Static assert sanity: the slice stays inside the 256N production connectome
        static_assert( biocore::kBgBaseNeuron + 48u <= biocore::kMinProductionConnectomeNeurons,
                       "BG 48N slice must lie inside 256N" );
    }

    void check_per_channel_credit_assignment( TestRun& t )
    {
        CHECK_EQ( t, sizeof( biocore::BgState ), 208u );
        CHECK_EQ( t, alignof( biocore::BgState ), 8u );
        CHECK( t, std::is_trivially_copyable_v<biocore::BgState> );

        biocore::BgState st {};
        st.theta_go = 0.5;
        st.go.fill( 0.5 );
        st.no_go.fill( 0.3 );

        // One-hot credit assignment on channel 2: only channel 2 changes; non-selected channels stay bit-exact.
        biocore::bg_update_channel( st, 2u, 1.0 );
        CHECK_EQ( t, st.rpe, 1.0 );
        CHECK_NEAR( t, st.go[2], 0.6, 1e-15 );
        CHECK_NEAR( t, st.no_go[2], 0.2, 1e-15 );
        CHECK_NEAR( t, st.stn_gpe[biocore::kBgStnGlobalSlot], biocore::kBgStnGain * 0.28, 1e-15 );
        CHECK_NEAR( t, st.gpi[2], st.go[2] - st.no_go[2] - st.stn_gpe[biocore::kBgStnGlobalSlot], 1e-15 );
        for ( std::size_t i = 0u; i < biocore::kBgChannelCount; ++i )
        {
            if ( i != 2u )
            {
                CHECK_EQ( t, st.go[i], 0.5 );
                CHECK_EQ( t, st.no_go[i], 0.3 );
            }
        }
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kChannel2 ) );

        // Graded eligibility (and > 1.0 clamping): only eligible channels scale proportionally.
        biocore::BgState st2 {};
        st2.go.fill( 0.5 );
        st2.no_go.fill( 0.3 );
        const std::array<double, biocore::kBgChannelCount> elig = { 0.0, 0.25, 0.0, 2.5, 0.0 };
        biocore::bg_update_eligible( st2, elig, 1.0 );
        CHECK_EQ( t, st2.go[0], 0.5 );
        CHECK_EQ( t, st2.no_go[0], 0.3 );
        CHECK_NEAR( t, st2.go[1], 0.5 + ( 0.25 * biocore::kBgRpeLearnRate ), 1e-15 );
        CHECK_NEAR( t, st2.no_go[1], 0.3 - ( 0.25 * biocore::kBgRpeLearnRate ), 1e-15 );
        CHECK_EQ( t, st2.go[2], 0.5 );
        CHECK_EQ( t, st2.no_go[2], 0.3 );
        CHECK_NEAR( t, st2.go[3], 0.5 + biocore::kBgRpeLearnRate, 1e-15 );
        CHECK_NEAR( t, st2.no_go[3], 0.3 - biocore::kBgRpeLearnRate, 1e-15 );
        CHECK_EQ( t, st2.go[4], 0.5 );
        CHECK_EQ( t, st2.no_go[4], 0.3 );
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st2 ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kChannel3 ) );
    }

    void check_per_channel_equivalence_and_zero_elig( TestRun& t )
    {
        // All-ones eligibility matches legacy bg_update() bit-for-bit on finite state (including RPE clamping).
        biocore::BgState st_global {};
        st_global.go = { 0.2, 0.4, 0.6, 0.8, 0.95 };
        st_global.no_go = { 0.7, 0.5, 0.3, 0.1, 0.05 };
        biocore::BgState st_elig = st_global;
        const std::array<double, biocore::kBgChannelCount> all_ones = { 1.0, 1.0, 1.0, 1.0, 1.0 };
        biocore::bg_update( st_global, -2.5 );
        biocore::bg_update_eligible( st_elig, all_ones, -2.5 );
        CHECK_EQ( t, std::memcmp( &st_global, &st_elig, sizeof( biocore::BgState ) ), 0 );

        // All-zero eligibility updates rpe and recomputes outputs while preserving go[] and no_go[].
        const std::array<double, biocore::kBgChannelCount> zeros {};
        const auto go_before = st_elig.go;
        const auto nogo_before = st_elig.no_go;
        biocore::bg_update_eligible( st_elig, zeros, 0.75 );
        CHECK_EQ( t, st_elig.rpe, 0.75 );
        CHECK( t, st_elig.go == go_before );
        CHECK( t, st_elig.no_go == nogo_before );
    }

    void check_reversal_learning_and_conflict_brake( TestRun& t )
    {
        biocore::BgState st {};
        st.theta_go = 0.55;
        st.conflict_threshold = 0.80;
        st.go.fill( 0.5 );
        st.no_go.fill( 0.3 );

        // Phase 1: reward channel 1 repeatedly -> channel 1 wins cleanly (no lock-in to channel 0).
        for ( int step = 0; step < 3; ++step )
        {
            biocore::bg_update_channel( st, 1u, 1.0 );
        }
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kChannel1 ) );
        CHECK_EQ( t, st.go[0], 0.5 );
        CHECK_EQ( t, st.go[3], 0.5 );

        // Phase 2: contingency reversal -- punish channel 1 and reward channel 3 -> clean switch to channel 3.
        for ( int step = 0; step < 4; ++step )
        {
            biocore::bg_update_channel( st, 1u, -1.0 );
            biocore::bg_update_channel( st, 3u, 1.0 );
        }
        CHECK( t, st.go[3] > st.go[1] );
        CHECK( t, st.no_go[1] > st.no_go[3] );
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kChannel3 ) );

        // Phase 3: potentiating channel 1 back above conflict_threshold while channel 3 is > 0.80 triggers brake.
        for ( int step = 0; step < 5; ++step )
        {
            biocore::bg_update_channel( st, 1u, 1.0 );
        }
        CHECK( t, st.go[1] > st.conflict_threshold );
        CHECK( t, st.go[3] > st.conflict_threshold );
        biocore::apply_stn_gpe_conflict_brake( st );
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ),
                  static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ) );
    }

    void check_per_channel_fail_closed_zero_mutation( TestRun& t )
    {
        biocore::BgState st {};
        st.rpe = 0.25;
        st.go = { 0.4, 0.6, 0.5, 0.3, 0.2 };
        st.no_go = { 0.2, 0.1, 0.3, 0.4, 0.5 };
        st.gpi = { 0.1, 0.35, 0.05, -0.25, -0.45 };
        st.stn_gpe = { 0.2, 0.1, 0.3, 0.4, 0.5, 0.15, 0.4, 0.0 };
        const biocore::BgState baseline = st;
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double pinf = std::numeric_limits<double>::infinity();

        // Out-of-range channel index -> zero mutation.
        biocore::bg_update_channel( st, biocore::kBgChannelCount, 1.0 );
        CHECK_EQ( t, std::memcmp( &st, &baseline, sizeof( biocore::BgState ) ), 0 );
        biocore::bg_update_channel( st, std::numeric_limits<std::size_t>::max(), 1.0 );
        CHECK_EQ( t, std::memcmp( &st, &baseline, sizeof( biocore::BgState ) ), 0 );

        // Non-finite RPE -> zero mutation.
        biocore::bg_update_channel( st, 1u, qnan );
        CHECK_EQ( t, std::memcmp( &st, &baseline, sizeof( biocore::BgState ) ), 0 );
        biocore::bg_update_channel( st, 1u, pinf );
        CHECK_EQ( t, std::memcmp( &st, &baseline, sizeof( biocore::BgState ) ), 0 );
        biocore::bg_update_channel( st, 1u, -pinf );
        CHECK_EQ( t, std::memcmp( &st, &baseline, sizeof( biocore::BgState ) ), 0 );

        // Invalid eligibility entries (NaN, +Inf, -Inf, negative) -> zero mutation.
        const std::array<double, biocore::kBgChannelCount> nan_e = { 0.0, qnan, 0.0, 0.0, 0.0 };
        biocore::bg_update_eligible( st, nan_e, 1.0 );
        CHECK_EQ( t, std::memcmp( &st, &baseline, sizeof( biocore::BgState ) ), 0 );

        const std::array<double, biocore::kBgChannelCount> inf_e = { 0.0, 0.0, pinf, 0.0, 0.0 };
        biocore::bg_update_eligible( st, inf_e, 1.0 );
        CHECK_EQ( t, std::memcmp( &st, &baseline, sizeof( biocore::BgState ) ), 0 );

        const std::array<double, biocore::kBgChannelCount> ninf_e = { 0.0, 0.0, -pinf, 0.0, 0.0 };
        biocore::bg_update_eligible( st, ninf_e, 1.0 );
        CHECK_EQ( t, std::memcmp( &st, &baseline, sizeof( biocore::BgState ) ), 0 );

        const std::array<double, biocore::kBgChannelCount> neg_e = { 0.0, 0.0, 0.0, -0.01, 0.0 };
        biocore::bg_update_eligible( st, neg_e, 1.0 );
        CHECK_EQ( t, std::memcmp( &st, &baseline, sizeof( biocore::BgState ) ), 0 );

        // Pre-existing non-finite st.go or st.no_go -> fail-closed zero mutation.
        biocore::BgState bad_go = baseline;
        bad_go.go[4] = qnan;
        std::array<unsigned char, sizeof( biocore::BgState )> bad_go_before {};
        std::memcpy( bad_go_before.data(), &bad_go, sizeof( biocore::BgState ) );
        biocore::bg_update_channel( bad_go, 1u, 1.0 );
        CHECK_EQ( t, std::memcmp( &bad_go, bad_go_before.data(), sizeof( biocore::BgState ) ), 0 );

        biocore::BgState bad_nogo = baseline;
        bad_nogo.no_go[3] = pinf;
        std::array<unsigned char, sizeof( biocore::BgState )> bad_nogo_before {};
        std::memcpy( bad_nogo_before.data(), &bad_nogo, sizeof( biocore::BgState ) );
        biocore::bg_update_channel( bad_nogo, 1u, 1.0 );
        CHECK_EQ( t, std::memcmp( &bad_nogo, bad_nogo_before.data(), sizeof( biocore::BgState ) ), 0 );
    }
}  // namespace

void test_basal_ganglia( TestRun& t )
{
    check_compute_rpe( t );
    check_select_action_tie_break_and_gate( t );
    check_bg_update_dynamics( t );
    check_stn_gpe_brake( t );
    check_structural_lock_marking( t );
    check_per_channel_credit_assignment( t );
    check_per_channel_equivalence_and_zero_elig( t );
    check_reversal_learning_and_conflict_brake( t );
    check_per_channel_fail_closed_zero_mutation( t );
}
