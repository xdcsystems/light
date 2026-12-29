// SPDX-License-Identifier: MIT

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include "app/ps01_dg_ca3_bench.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
  using light_ai::app::Ps01ArmId;
  using light_ai::app::Ps01ArmMetrics;
  using light_ai::app::Ps01BenchConfig;
  using light_ai::app::Ps01BudgetReport;

  constexpr std::array<Ps01ArmId, 3u> kPs01Arms = {
    Ps01ArmId::ArmA, Ps01ArmId::ArmC, Ps01ArmId::ArmB
  };

  void check_ps01_col9_alignment_and_budget( TestRun& t )
  {
    CHECK_EQ( t, light_ai::app::compute_ps01_mossy_edge_bytes( 154000uLL ), 385000uLL );
    CHECK( t, light_ai::app::compute_ps01_mossy_edge_bytes( 154000uLL ) <= light_ai::app::kPs01MossyMaxBytes );

    for ( const Ps01ArmId arm : kPs01Arms )
    {
      Ps01BudgetReport rep {};
      CHECK( t, light_ai::app::verify_ps01_col9_budget( arm, rep ).ok() );
      CHECK( t, rep.alignment_ok );
      CHECK( t, rep.mossy_budget_ok );
      CHECK( t, rep.registry_budget_ok );
      CHECK_EQ( t, rep.col9_total_neurons, light_ai::app::kPs01Col9TotalNeurons );
      CHECK( t, rep.hot_dual_sdr_bytes <= biocore::kAreaRegistryMaxHotDualSdrBytes );
      CHECK( t, rep.cold_with_ec_bytes <= biocore::kCoolPiConservativeCortexCapBytes );
    }

    const auto default_specs = biocore::make_profile_a1_specs();
    CHECK_EQ( t, default_specs[light_ai::app::kPs01Col9Index].n_neurons, 20480u );
    CHECK_EQ( t, default_specs[light_ai::app::kPs01Col9Index].n_exc, 17408u );
    CHECK_EQ( t, default_specs[light_ai::app::kPs01Col9Index].n_inh, 3072u );
  }

  void check_ps01_pattern_separation_and_determinism( TestRun& t )
  {
    double baseline_r_in = 0.0;
    for ( std::size_t i = 0u; i < kPs01Arms.size(); ++i )
    {
      Ps01BenchConfig cfg {};
      cfg.arm = kPs01Arms[i];
      cfg.scale_divisor = 16u;
      cfg.num_pairs = 48u;
      Ps01ArmMetrics m1 {};
      Ps01ArmMetrics m2 {};
      CHECK( t, light_ai::app::run_ps01_arm_eval( cfg, m1 ).ok() );
      CHECK( t, light_ai::app::run_ps01_arm_eval( cfg, m2 ).ok() );

      CHECK_NEAR( t, m1.mean_r_in, m2.mean_r_in, 0.0 );
      CHECK_NEAR( t, m1.mean_r_out, m2.mean_r_out, 0.0 );
      CHECK_EQ( t, m1.close_pairs_separated, m2.close_pairs_separated );
      CHECK_EQ( t, m1.min_ca3_active_count, m2.min_ca3_active_count );

      if ( i == 0u )
      {
        baseline_r_in = m1.mean_r_in;
      }
      CHECK_NEAR( t, m1.mean_r_in, baseline_r_in, 0.0 );

      CHECK_EQ( t, m1.nan_inf_count, 0u );
      CHECK( t, !m1.activity_collapsed );
      CHECK( t, !m1.seizure_detected );
      CHECK( t, m1.min_ca3_active_count > 0u );
      CHECK( t, m1.mean_r_out < m1.mean_r_in );
      CHECK( t, m1.separation_delta > 0.15 );
      CHECK( t, m1.close_sdr_separable_rate >= light_ai::app::kPs01MinSeparableRate );
      CHECK( t, m1.passed_criteria );
    }
  }

  void check_ps01_fail_closed_invalid_configs( TestRun& t )
  {
    Ps01ArmMetrics untouched {};
    untouched.pairs_evaluated = 777u;

    Ps01BenchConfig bad_div {};
    bad_div.scale_divisor = 0u;
    CHECK_EQ( t, light_ai::app::run_ps01_arm_eval( bad_div, untouched ).code(), Errc::Invalid );
    CHECK_EQ( t, untouched.pairs_evaluated, 777u );

    Ps01BenchConfig bad_pairs {};
    bad_pairs.num_pairs = 0u;
    CHECK_EQ( t, light_ai::app::run_ps01_arm_eval( bad_pairs, untouched ).code(), Errc::Invalid );

    Ps01BenchConfig bad_nan {};
    bad_nan.target_r_in_min = std::numeric_limits<double>::quiet_NaN();
    CHECK_EQ( t, light_ai::app::run_ps01_arm_eval( bad_nan, untouched ).code(), Errc::Invalid );

    Ps01BenchConfig bad_range {};
    bad_range.target_r_in_min = 0.90;
    bad_range.target_r_in_max = 0.70;
    CHECK_EQ( t, light_ai::app::run_ps01_arm_eval( bad_range, untouched ).code(), Errc::Invalid );

    Ps01BenchConfig bad_arm {};
    bad_arm.arm = static_cast<Ps01ArmId>( 99u );
    CHECK_EQ( t, light_ai::app::run_ps01_arm_eval( bad_arm, untouched ).code(), Errc::Invalid );
    CHECK_EQ( t, untouched.pairs_evaluated, 777u );
  }
}  // namespace

void test_ps01_dg_ca3( TestRun& t )
{
  check_ps01_col9_alignment_and_budget( t );
  check_ps01_pattern_separation_and_determinism( t );
  check_ps01_fail_closed_invalid_configs( t );
}
