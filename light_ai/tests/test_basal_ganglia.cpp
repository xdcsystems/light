// SPDX-License-Identifier: MIT
// Unit tests for externals/biocore/include/biocore/basal_ganglia.hpp:
// RPE sanitize, select_action lowest-index tie-break and theta_go gate, STN-GPe conflict brake, structural-lock
// bit marking.

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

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
}  // namespace

void test_basal_ganglia( TestRun& t )
{
    check_compute_rpe( t );
    check_select_action_tie_break_and_gate( t );
    check_bg_update_dynamics( t );
    check_stn_gpe_brake( t );
    check_structural_lock_marking( t );
}
