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

        // Below theta: quiet
        for ( std::size_t i = 0u; i < biocore::kBgChannelCount; ++i )
        {
            st.go[i] = 0.4;
        }
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ), static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ) );

        // Single channel over theta -> that channel wins
        st.go[2] = 0.9;
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ), static_cast<uint8_t>( core::BgActionDirective::kChannel2 ) );

        // Tie: lowest index wins
        st.go[0] = 0.95;
        st.go[1] = 0.95;
        st.go[2] = 0.95;
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ), static_cast<uint8_t>( core::BgActionDirective::kChannel0 ) );

        // Non-finite entries do not shadow a real winner
        st.go = {};
        st.go[0] = std::nan( "" );
        st.go[3] = 0.9;
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_action( st ) ), static_cast<uint8_t>( core::BgActionDirective::kChannel3 ) );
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
        static_assert( biocore::kBgBaseNeuron + 48u <= biocore::kMinProductionConnectomeNeurons, "BG 48N slice must lie inside 256N" );
    }
}  // namespace

void test_basal_ganglia( TestRun& t )
{
    check_compute_rpe( t );
    check_select_action_tie_break_and_gate( t );
    check_stn_gpe_brake( t );
    check_structural_lock_marking( t );
}
