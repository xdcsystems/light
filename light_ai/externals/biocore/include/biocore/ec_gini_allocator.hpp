// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstdint>

#include "biocore/area_registry.hpp"
#include "biocore/flavour.hpp"
#include "biocore/modular_cortex_scale.hpp"
#include "core/status.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    // Gini-stratified 12M EC allocator & macro-recall calibration constants (PR-W7-02c).
    inline constexpr uint64_t kEcGiniTotalEdgesDefault =
        static_cast<uint64_t>( kEcScaleDefaultModules ) *
        static_cast<uint64_t>( kEcScaleDefaultFanout );
    static_assert( kEcGiniTotalEdgesDefault == 12000000uLL,
                   "default EC edge budget must equal 12,000,000" );

    inline constexpr double kEcGiniCorridorMin = 0.22;
    inline constexpr double kEcGiniCorridorMax = 0.38;
    inline constexpr uint32_t kEcRecallMaxCascadeSteps = 5u;
    inline constexpr uint32_t kEcRecallAsyncHz = 10u;
    inline constexpr double kEcRecallAsyncPeriodMs = 100.0;
    static_assert( kEcRecallAsyncPeriodMs == ( 1000.0 / static_cast<double>( kEcRecallAsyncHz ) ),
                   "kEcRecallAsyncPeriodMs must equal 1000.0 / kEcRecallAsyncHz" );

    struct EcGiniConfig
    {
        uint64_t total_ec_edges = kEcGiniTotalEdgesDefault;
        uint32_t min_edges_per_area = 65536u;
        double lambda = 0.12;
        double rich_club_boost = 2.0;
        double gini_min = kEcGiniCorridorMin;
        double gini_max = kEcGiniCorridorMax;
        double max_macro_weight = 0.04;
    };

    struct EcGiniAllocation
    {
        std::array<uint32_t, kAreaRegistryCount> area_edges{};
        uint64_t total_edges_assigned = 0uLL;
        uint64_t rich_club_edges = 0uLL;
        double rich_club_share = 0.0;
        double gini = 0.0;
        bool gini_in_corridor = false;
    };

    struct EcMacroRecallMetrics
    {
        double rho_eff = 0.0;
        uint32_t cascade_steps = 0u;
        bool rivalry_resolved = false;
        double async_recall_period_ms = kEcRecallAsyncPeriodMs;
        bool pass = false;
    };

    struct EcCalibSearchSpec
    {
        uint64_t total_ec_edges = kEcGiniTotalEdgesDefault;
        double lambda_min = 0.02;
        double lambda_max = 0.35;
        uint32_t lambda_steps = 12u;
        double rc_boost_min = 1.25;
        double rc_boost_max = 3.50;
        uint32_t rc_boost_steps = 10u;
        double gini_min = kEcGiniCorridorMin;
        double gini_max = kEcGiniCorridorMax;
        double target_gini = 0.30;
        double max_macro_weight = 0.04;
    };

    struct EcCalibResult
    {
        double calibrated_lambda = 0.0;
        double calibrated_c_rc = 0.0;
        EcGiniAllocation allocation{};
        EcMacroRecallMetrics recall{};
        bool converged = false;
    };

    double compute_ec_area_gini(
        const std::array<uint32_t, kAreaRegistryCount>& counts ) noexcept;

    Status allocate_ec_edges_gini( const AreaRegistry& reg, const EcGiniConfig& cfg,
                                   EcGiniAllocation& out_alloc ) noexcept;

    Status evaluate_ec_macro_recall( const AreaRegistry& reg, const EcGiniAllocation& alloc,
                                     double max_macro_weight,
                                     EcMacroRecallMetrics& out_metrics ) noexcept;

    Status calibrate_ec_gini_params( const AreaRegistry& reg, const EcCalibSearchSpec& spec,
                                     EcCalibResult& out_res ) noexcept;

    uint64_t make_stratified_ec_route( uint16_t local_post, uint8_t col_id, uint8_t delay_ticks,
                                       bool is_rich_club, EcRouteDirection dir, int16_t weight_q,
                                       uint16_t src_module ) noexcept;

}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
