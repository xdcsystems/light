// SPDX-License-Identifier: MIT
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include "biocore/area_registry.hpp"
#include "biocore/ec_gini_allocator.hpp"
#include "biocore/modular_cortex_scale.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    void check_gini_computation( TestRun& t )
    {
        std::array<uint32_t, biocore::kAreaRegistryCount> uniform{};
        uniform.fill( 750000u );
        CHECK_NEAR( t, biocore::compute_ec_area_gini( uniform ), 0.0, 1.0e-12 );

        const std::array<uint32_t, biocore::kAreaRegistryCount> zeros{};
        CHECK_EQ( t, biocore::compute_ec_area_gini( zeros ), 0.0 );

        std::array<uint32_t, biocore::kAreaRegistryCount> concentrated{};
        concentrated[ 0u ] = 1000000u;
        const double g_conc = biocore::compute_ec_area_gini( concentrated );
        CHECK( t, g_conc > 0.0 && g_conc < 1.0 );
        CHECK_NEAR( t, g_conc, 15.0 / 16.0, 1.0e-12 );

        const std::array<uint32_t, biocore::kAreaRegistryCount> skewed = { {
            100u, 150u, 200u, 250u, 300u, 400u, 500u, 600u,
            750u, 900u, 1100u, 1300u, 1600u, 2000u, 2500u, 3200u
        } };
        const double g_skewed = biocore::compute_ec_area_gini( skewed );
        CHECK( t, g_skewed > 0.0 && g_skewed < 1.0 );
    }

    void check_profile_a1_calibration_and_determinism( TestRun& t )
    {
        biocore::AreaRegistry reg{};
        CHECK( t, reg.init_profile_a1().ok() );

        const biocore::EcCalibSearchSpec spec{};
        biocore::EcCalibResult res1{};
        const Status st1 = biocore::calibrate_ec_gini_params( reg, spec, res1 );
        CHECK( t, st1.ok() );
        CHECK( t, res1.converged );
        CHECK_EQ( t, res1.allocation.total_edges_assigned, biocore::kEcGiniTotalEdgesDefault );
        CHECK_EQ( t, res1.allocation.total_edges_assigned, 12000000uLL );

        uint64_t edge_sum = 0uLL;
        for ( const uint32_t count : res1.allocation.area_edges )
        {
            CHECK( t, count >= 65536u );
            edge_sum += static_cast<uint64_t>( count );
        }
        CHECK_EQ( t, edge_sum, 12000000uLL );
        CHECK( t, res1.allocation.gini_in_corridor );
        CHECK( t, res1.allocation.gini >= biocore::kEcGiniCorridorMin );
        CHECK( t, res1.allocation.gini <= biocore::kEcGiniCorridorMax );
        CHECK( t, res1.allocation.rich_club_share > 0.3891 );

        CHECK( t, res1.recall.pass );
        CHECK( t, std::isfinite( res1.recall.rho_eff ) );
        CHECK( t, res1.recall.rho_eff > 0.0 && res1.recall.rho_eff < 1.0 );
        CHECK( t, res1.recall.cascade_steps >= 1u );
        CHECK( t, res1.recall.cascade_steps <= biocore::kEcRecallMaxCascadeSteps );
        CHECK( t, res1.recall.rivalry_resolved );
        CHECK_EQ( t, res1.recall.async_recall_period_ms, biocore::kEcRecallAsyncPeriodMs );

        biocore::EcCalibResult res2{};
        const Status st2 = biocore::calibrate_ec_gini_params( reg, spec, res2 );
        CHECK( t, st2.ok() );
        CHECK_EQ( t, res1.calibrated_lambda, res2.calibrated_lambda );
        CHECK_EQ( t, res1.calibrated_c_rc, res2.calibrated_c_rc );
        CHECK( t, res1.allocation.area_edges == res2.allocation.area_edges );
        CHECK_EQ( t, res1.allocation.gini, res2.allocation.gini );
        CHECK_EQ( t, res1.recall.rho_eff, res2.recall.rho_eff );
    }

    void check_stratified_route_packing( TestRun& t )
    {
        const uint64_t packed = biocore::make_stratified_ec_route(
            12345u, 8u, 6u, true, biocore::EcRouteDirection::Feedback, -512, 29999u );
        const biocore::EcRouteFields f = biocore::unpack_ec_route64( packed );
        CHECK_EQ( t, f.local_post, static_cast<uint16_t>( 12345u ) );
        CHECK_EQ( t, static_cast<uint32_t>( f.column_id ), 8u );
        CHECK_EQ( t, static_cast<uint32_t>( f.delay_ticks ), 6u );
        CHECK_EQ( t, f.weight_q, static_cast<int16_t>( -512 ) );
        CHECK_EQ( t, f.src_module, static_cast<uint16_t>( 29999u ) );
        CHECK( t, ( f.tag_flags & biocore::kEcRouteFlagActive ) != 0u );
        CHECK( t, ( f.tag_flags & biocore::kEcRouteFlagLearnable ) != 0u );
        CHECK( t, biocore::ec_plasticity_gate_open( f.tag_flags ) );
        CHECK( t, biocore::unpack_ec_direction( f.tag_flags ) == biocore::EcRouteDirection::Feedback );
        CHECK( t, biocore::unpack_ec_tract_class( f.tag_flags ) == biocore::EcRouteTractClass::RichClub );

        const uint64_t clamped_lo = biocore::make_stratified_ec_route(
            7u, 250u, 0u, false, biocore::EcRouteDirection::Feedforward, 64, 11u );
        const biocore::EcRouteFields flo = biocore::unpack_ec_route64( clamped_lo );
        CHECK_EQ( t, static_cast<uint32_t>( flo.column_id ), biocore::kAreaRegistryCount - 1u );
        CHECK_EQ( t, static_cast<uint32_t>( flo.delay_ticks ), 1u );
        CHECK( t, biocore::unpack_ec_tract_class( flo.tag_flags ) == biocore::EcRouteTractClass::Standard );

        const uint64_t clamped_hi = biocore::make_stratified_ec_route(
            9u, 3u, 99u, false, biocore::EcRouteDirection::Lateral, 128, 17u );
        const biocore::EcRouteFields fhi = biocore::unpack_ec_route64( clamped_hi );
        CHECK_EQ( t, static_cast<uint32_t>( fhi.column_id ), 3u );
        CHECK_EQ( t, static_cast<uint32_t>( fhi.delay_ticks ), biocore::kEcMaxDelayTicks );
        CHECK( t, biocore::unpack_ec_direction( fhi.tag_flags ) == biocore::EcRouteDirection::Lateral );
    }

    void check_fail_closed_zero_mutation( TestRun& t )
    {
        const biocore::AreaRegistry uninit_reg{};
        biocore::EcGiniAllocation alloc_sentinel{};
        alloc_sentinel.total_edges_assigned = 777uLL;
        CHECK( t, biocore::allocate_ec_edges_gini(
                      uninit_reg, biocore::EcGiniConfig{}, alloc_sentinel )
                          .code() == Errc::Invalid );
        CHECK_EQ( t, alloc_sentinel.total_edges_assigned, 777uLL );

        biocore::AreaRegistry reg{};
        CHECK( t, reg.init_profile_a1().ok() );

        biocore::EcGiniConfig bad_total{};
        bad_total.total_ec_edges = 1000uLL;
        CHECK( t, biocore::allocate_ec_edges_gini( reg, bad_total, alloc_sentinel ).code() ==
                      Errc::Invalid );
        CHECK_EQ( t, alloc_sentinel.total_edges_assigned, 777uLL );

        biocore::EcGiniConfig bad_corridor{};
        bad_corridor.gini_min = 0.40;
        bad_corridor.gini_max = 0.20;
        CHECK( t, biocore::allocate_ec_edges_gini( reg, bad_corridor, alloc_sentinel ).code() ==
                      Errc::Invalid );
        CHECK_EQ( t, alloc_sentinel.total_edges_assigned, 777uLL );

        biocore::EcGiniAllocation valid_alloc{};
        CHECK( t, biocore::allocate_ec_edges_gini( reg, biocore::EcGiniConfig{}, valid_alloc ).ok() );

        biocore::EcMacroRecallMetrics recall_sentinel{};
        recall_sentinel.cascade_steps = 9u;
        CHECK( t, biocore::evaluate_ec_macro_recall( uninit_reg, valid_alloc, 0.04, recall_sentinel )
                          .code() == Errc::Invalid );
        CHECK_EQ( t, recall_sentinel.cascade_steps, 9u );

        biocore::EcGiniAllocation nan_alloc = valid_alloc;
        nan_alloc.gini = std::numeric_limits<double>::quiet_NaN();
        CHECK( t, biocore::evaluate_ec_macro_recall( reg, nan_alloc, 0.04, recall_sentinel )
                          .code() == Errc::Invalid );
        CHECK_EQ( t, recall_sentinel.cascade_steps, 9u );

        const double inf_w = std::numeric_limits<double>::infinity();
        CHECK( t, biocore::evaluate_ec_macro_recall( reg, valid_alloc, inf_w, recall_sentinel )
                          .code() == Errc::Invalid );
        CHECK_EQ( t, recall_sentinel.cascade_steps, 9u );

        biocore::EcCalibSearchSpec impossible{};
        impossible.gini_min = 0.96;
        impossible.gini_max = 0.98;
        impossible.target_gini = 0.97;
        biocore::EcCalibResult res_sentinel{};
        res_sentinel.calibrated_lambda = 0.77;
        CHECK( t, biocore::calibrate_ec_gini_params(
                      uninit_reg, biocore::EcCalibSearchSpec{}, res_sentinel )
                          .code() == Errc::Invalid );
        CHECK_EQ( t, res_sentinel.calibrated_lambda, 0.77 );
        const Status fail_st = biocore::calibrate_ec_gini_params( reg, impossible, res_sentinel );
        CHECK( t, !fail_st.ok() );
        CHECK( t, fail_st.code() == Errc::Failed );
        CHECK_EQ( t, res_sentinel.calibrated_lambda, 0.77 );
        CHECK( t, !res_sentinel.converged );
    }

}  // namespace

void test_ec_gini_allocator( TestRun& t )
{
    check_gini_computation( t );
    check_profile_a1_calibration_and_determinism( t );
    check_stratified_route_packing( t );
    check_fail_closed_zero_mutation( t );
}
