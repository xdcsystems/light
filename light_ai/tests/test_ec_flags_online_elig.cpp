// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "biocore/adex_tier1_event_qos.hpp"
#include "biocore/da_stdp_math.hpp"
#include "biocore/modular_cortex_scale.hpp"
#include "biocore/sparse_elig_table.hpp"
#include "check.hpp"
#include "suite_runner.hpp"
#include "suites.hpp"

namespace
{
    uint32_t xorshift32_next( uint32_t& state ) noexcept
    {
        state ^= ( state << 13u );
        state ^= ( state >> 17u );
        state ^= ( state << 5u );
        return state;
    }

    void check_ec_route_flags_and_8b_abi( TestRun& t )
    {
        static_assert( sizeof( biocore::EcRouteFields ) == 8u, "EcRouteFields must be 8 bytes" );
        CHECK_EQ( t, sizeof( biocore::EcRouteFields ), 8u );

        const uint8_t flags = biocore::make_ec_tag_flags(
            true, true, true, biocore::EcRouteDirection::Feedback,
            biocore::EcRouteTractClass::RichClub );
        CHECK( t, ( flags & biocore::kEcRouteFlagActive ) != 0u );
        CHECK( t, ( flags & biocore::kEcRouteFlagLearnable ) != 0u );
        CHECK( t, biocore::ec_plasticity_gate_open( flags ) );
        CHECK( t, biocore::unpack_ec_direction( flags ) == biocore::EcRouteDirection::Feedback );
        CHECK( t, biocore::unpack_ec_tract_class( flags ) == biocore::EcRouteTractClass::RichClub );

        biocore::EcRouteFields in{};
        in.local_post = 24575u;
        in.column_id = 14u;
        in.delay_ticks = 15u;
        in.tag_flags = flags;
        in.weight_q = -321;
        in.src_module = 29999u;

        const uint64_t packed = biocore::pack_ec_route64( in );
        const biocore::EcRouteFields out = biocore::unpack_ec_route64( packed );
        CHECK_EQ( t, out.local_post, in.local_post );
        CHECK_EQ( t, static_cast<uint32_t>( out.column_id ), 14u );
        CHECK_EQ( t, static_cast<uint32_t>( out.delay_ticks ), 15u );
        CHECK_EQ( t, static_cast<uint32_t>( out.tag_flags ), static_cast<uint32_t>( flags ) );
        CHECK_EQ( t, out.weight_q, in.weight_q );
        CHECK_EQ( t, out.src_module, in.src_module );

        const uint8_t closed_flags = biocore::make_ec_tag_flags(
            true, false, false, biocore::EcRouteDirection::Lateral,
            biocore::EcRouteTractClass::Hippocampal );
        CHECK( t, !biocore::ec_plasticity_gate_open( closed_flags ) );
        CHECK( t, biocore::unpack_ec_direction( closed_flags ) == biocore::EcRouteDirection::Lateral );
        CHECK( t, biocore::unpack_ec_tract_class( closed_flags ) ==
                      biocore::EcRouteTractClass::Hippocampal );
    }

    void check_sht_gamma_coupling( TestRun& t )
    {
        const double base_g = 0.990;
        const double min_g = 0.950;
        const double max_g = 0.999;

        // Exact 0-ULP match at neutral 5-HT = 0.5.
        CHECK( t, biocore::compute_sht_eligibility_gamma( 0.5, base_g, min_g, max_g ) == base_g );
        CHECK( t, biocore::compute_sht_eligibility_gamma( 0.0, base_g, min_g, max_g ) == min_g );
        CHECK( t, biocore::compute_sht_eligibility_gamma( 1.0, base_g, min_g, max_g ) == max_g );

        // Monotonicity across [0.0, 1.0].
        double prev = biocore::compute_sht_eligibility_gamma( 0.0, base_g, min_g, max_g );
        for ( uint32_t step = 1u; step <= 20u; ++step )
        {
            const double sht = static_cast<double>( step ) * 0.05;
            const double cur = biocore::compute_sht_eligibility_gamma( sht, base_g, min_g, max_g );
            CHECK( t, cur >= prev );
            CHECK( t, cur > 0.0 && cur < 1.0 );
            prev = cur;
        }

        // Fail-closed on NaN/Inf sht and inverted bounds.
        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        const double inf_v = std::numeric_limits<double>::infinity();
        CHECK( t, biocore::compute_sht_eligibility_gamma( nan_v, base_g, min_g, max_g ) == base_g );
        CHECK( t, biocore::compute_sht_eligibility_gamma( inf_v, base_g, min_g, max_g ) == base_g );
        const double bad_bounds = biocore::compute_sht_eligibility_gamma( 0.8, base_g, max_g, min_g );
        CHECK( t, std::isfinite( bad_bounds ) && bad_bounds > 0.0 && bad_bounds < 1.0 );
    }

    void check_sparse_elig_table_and_100k_fuzzer( TestRun& t )
    {
        static_assert( sizeof( biocore::SparseEligEntry ) == 8u, "SparseEligEntry must be 8 B" );
        biocore::SparseEligibilityTable tbl{};
        CHECK( t, !tbl.initialized() );
        CHECK( t, tbl.init().ok() );
        CHECK( t, tbl.initialized() );
        CHECK_EQ( t, tbl.capacity(), 524288u );
        CHECK_EQ( t, tbl.load_threshold(), 393216u );
        CHECK_EQ( t, tbl.memory_bytes(), 4194304uLL );

        const biocore::SparseEligEntry* ptr_before = tbl.slots_data();
        CHECK( t, ptr_before != nullptr );

        // 100,000-step deterministic fast fuzzer with zero post-init heap allocs.
        uint32_t rng = 0xA5A51234u;
        for ( uint32_t step = 0u; step < 100000u; ++step )
        {
            const uint32_t r = xorshift32_next( rng );
            const uint32_t key = r % 600000u;
            const int16_t delta = static_cast<int16_t>( static_cast<int32_t>( r % 401u ) - 200 );
            const uint8_t epoch = static_cast<uint8_t>( ( step >> 10u ) & 0xFFu );
            CHECK( t, tbl.update( key, delta, epoch ) );
            CHECK( t, tbl.active_count() <= tbl.load_threshold() );
            if ( ( step & 0x3FFFu ) == 0x3FFFu )
            {
                static_cast<void>( tbl.decay_all_with_sht( 0.75, 0.98, 0.90, 0.995 ) );
            }
        }
        // Verify zero post-init reallocation.
        CHECK( t, tbl.slots_data() == ptr_before );
        CHECK_EQ( t, tbl.capacity(), 524288u );
        const uint32_t final_active = tbl.active_count();
        CHECK( t, final_active > 0u );

        // NaN gamma must fail closed with zero mutation.
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        CHECK_EQ( t, tbl.decay_all( nan_f ), 0u );
        CHECK_EQ( t, tbl.active_count(), final_active );

        // Explicit update -> lookup round-trip & zero-delta no-op check.
        CHECK( t, tbl.update( 999999u, 0, 2u ) );
        int16_t found_q = 0;
        CHECK( t, !tbl.lookup( 999999u, found_q ) );
        CHECK( t, tbl.update( 999999u, 1234, 2u ) );
        CHECK( t, tbl.lookup( 999999u, found_q ) );
        CHECK_EQ( t, found_q, 1234 );

        // Full decay (gamma = 0.0f) prunes all active slots and resets tombstones.
        const uint32_t before_full = tbl.active_count();
        const uint32_t pruned = tbl.decay_all( 0.0f );
        CHECK_EQ( t, pruned, before_full );
        CHECK_EQ( t, tbl.active_count(), 0u );
        CHECK( t, !tbl.lookup( 999999u, found_q ) );

        // DA modulation respects kEcRouteFlagPlasticityGate and fails closed on NaN.
        std::vector<uint64_t> ec_entries( 2u, 0uLL );
        biocore::EcRouteFields gated_open{};
        gated_open.local_post = 1u;
        gated_open.column_id = 0u;
        gated_open.delay_ticks = 1u;
        gated_open.tag_flags = biocore::make_ec_tag_flags(
            true, true, true, biocore::EcRouteDirection::Feedforward,
            biocore::EcRouteTractClass::RichClub );
        gated_open.weight_q = 128;
        ec_entries[ 0u ] = biocore::pack_ec_route64( gated_open );

        biocore::EcRouteFields gated_closed = gated_open;
        gated_closed.tag_flags = biocore::make_ec_tag_flags(
            true, true, false, biocore::EcRouteDirection::Feedforward,
            biocore::EcRouteTractClass::RichClub );
        ec_entries[ 1u ] = biocore::pack_ec_route64( gated_closed );

        CHECK( t, tbl.update( 0u, 8192, 1u ) );
        CHECK( t, tbl.update( 1u, 8192, 1u ) );
        uint32_t updated = 99u;
        CHECK( t, tbl.apply_da_modulation( nan_f, 0.1f, ec_entries, updated ).code() ==
                      Errc::Invalid );
        CHECK_EQ( t, updated, 99u );
        CHECK( t, tbl.apply_da_modulation( 0.25f, 1.0f, ec_entries, updated ).ok() );
        CHECK_EQ( t, updated, 1u );
        CHECK( t, biocore::unpack_ec_route64( ec_entries[ 0u ] ).weight_q > 128 );
        CHECK_EQ( t, biocore::unpack_ec_route64( ec_entries[ 1u ] ).weight_q, 128 );
    }

    void check_spectral_gate_compact_csr( TestRun& t )
    {
        const uint32_t n = 16u;
        biocore::AdexTier1Topology stable_topo{};
        stable_topo.n_neurons = n;
        // Rank-1-like hub+ring graph: large spectral gap, unique Perron eigenvalue rho = 0.5 < 1.0.
        stable_topo.csr_row_ptr.assign( n + 1u, 0u );
        for ( uint32_t i = 0u; i < n; ++i )
        {
            stable_topo.csr_row_ptr[ i ] = i * 2u;
            const uint16_t hub_dst = 0u;
            const uint16_t next_dst = static_cast<uint16_t>( ( i + 1u ) % n );
            stable_topo.csr_syn_packed.push_back(
                biocore::pack_adex_synapse( hub_dst, 0.25f, false, 1.0f ) );
            stable_topo.csr_syn_packed.push_back(
                biocore::pack_adex_synapse( next_dst, 0.25f, false, 1.0f ) );
        }
        stable_topo.csr_row_ptr[ n ] = n * 2u;

        biocore::CompactInt4Csr int4_csr{};
        CHECK( t, int4_csr.init_from_topology( stable_topo, 0.25f ).ok() );
        biocore::CompactBin1bCsr bin1b_csr{};
        CHECK( t, bin1b_csr.init_from_topology( stable_topo, 0.25f ).ok() );

        biocore::SpectralRadiusGate gate{};
        CHECK( t, gate.init( n ).ok() );

        biocore::SpectralGateConfig cfg{};
        cfg.sigma_max_threshold = 0.99;
        cfg.max_iters = 64u;
        cfg.residual_tol = 1.0e-5;
        cfg.weight_scale = 1.0;
        cfg.homeo_scale = 1.0;
        cfg.freeze_streak_threshold = 2u;

        // Stable Int4 ring (rho < 1.0) MUST pass with violated == false.
        biocore::CompactCsrView view_int4{};
        view_int4.format = biocore::CompactCsrFormat::Int4U16Col;
        view_int4.n_neurons = n;
        view_int4.scale_pa = int4_csr.scale_pa();
        view_int4.row_ptr = int4_csr.row_ptr_data();
        view_int4.dst_local = int4_csr.dst_local_data();
        view_int4.weights_packed = int4_csr.weight_nibbles_data();

        biocore::SpectralGateResult res_ok{};
        CHECK( t, gate.evaluate_compact_csr( view_int4, cfg, res_ok ).ok() );
        CHECK( t, !res_ok.violated );
        CHECK( t, std::fabs( res_ok.rho_est - 0.5 ) < 1.0e-3 );

        // Amplified Int4 (scale 1.0 -> rho == 2.0 > 0.99) MUST flag violation (catches 7x scale bug).
        biocore::CompactCsrView view_int4_viol = view_int4;
        view_int4_viol.scale_pa = 1.0f;
        biocore::SpectralGateResult res_int4_viol{};
        CHECK( t, gate.evaluate_compact_csr( view_int4_viol, cfg, res_int4_viol ).ok() );
        CHECK( t, res_int4_viol.violated );
        CHECK( t, std::fabs( res_int4_viol.rho_est - 2.0 ) < 1.0e-2 );
        gate.reset_freeze();

        // Stable Bin1b ring (scale 0.25 -> rho == 0.5 < 1.0) MUST pass.
        biocore::CompactCsrView view_bin1b{};
        view_bin1b.format = biocore::CompactCsrFormat::Bin1bU16Col;
        view_bin1b.n_neurons = n;
        view_bin1b.scale_pa = bin1b_csr.scale_pa();
        view_bin1b.row_ptr = bin1b_csr.row_ptr_data();
        view_bin1b.dst_local = bin1b_csr.dst_local_data();
        view_bin1b.weights_packed = bin1b_csr.weight_bits_data();

        biocore::SpectralGateResult res_bin{};
        CHECK( t, gate.evaluate_compact_csr( view_bin1b, cfg, res_bin ).ok() );
        CHECK( t, !res_bin.violated );
        CHECK( t, res_bin.rho_est < 0.6 );

        // Amplified scale (2.0 -> rho == 2.0 > 0.99) MUST flag violation.
        view_bin1b.scale_pa = 2.0f;
        biocore::SpectralGateResult res_viol{};
        CHECK( t, gate.evaluate_compact_csr( view_bin1b, cfg, res_viol ).ok() );
        CHECK( t, res_viol.violated );
        CHECK( t, res_viol.rho_est > 1.5 );

        // Fail-closed on invalid view (null row_ptr) and EC offset overflow without mutating state.
        const uint32_t prev_streak = gate.consecutive_violations();
        biocore::CompactCsrView bad_view = view_int4;
        bad_view.row_ptr = nullptr;
        CHECK( t, gate.evaluate_compact_csr( bad_view, cfg, res_viol ).code() == Errc::Invalid );
        CHECK_EQ( t, gate.consecutive_violations(), prev_streak );

        std::vector<uint32_t> ec_row_ptr( n + 1u, 0u );
        std::vector<uint64_t> ec_entries( 1u, 0uLL );
        biocore::CompactCsrView bad_ec = view_int4;
        bad_ec.ec_row_ptr = ec_row_ptr.data();
        bad_ec.ec_entries = ec_entries.data();
        bad_ec.ec_row_ptr_count = static_cast<uint32_t>( ec_row_ptr.size() );
        bad_ec.ec_entries_count = static_cast<uint32_t>( ec_entries.size() );
        bad_ec.ec_col_offset = 0xFFFFFFF8u;
        CHECK( t, gate.evaluate_compact_csr( bad_ec, cfg, res_viol ).code() == Errc::Invalid );
        CHECK_EQ( t, gate.consecutive_violations(), prev_streak );
    }

}  // namespace

void test_ec_flags_online_elig( TestRun& t )
{
    check_ec_route_flags_and_8b_abi( t );
    check_sht_gamma_coupling( t );
    check_sparse_elig_table_and_100k_fuzzer( t );
    check_spectral_gate_compact_csr( t );
}
