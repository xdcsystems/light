// SPDX-License-Identifier: MIT

#include <array>
#include <charconv>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

#include "app/ps01_dg_ca3_bench.hpp"

namespace
{
  using light_ai::app::Ps01ArmId;
  using light_ai::app::Ps01ArmMetrics;
  using light_ai::app::Ps01BenchConfig;
  using light_ai::app::Ps01BudgetReport;

  constexpr std::array<Ps01ArmId, 3u> kPs01Arms = {
    Ps01ArmId::ArmA, Ps01ArmId::ArmC, Ps01ArmId::ArmB
  };

  bool parse_u32_arg( const std::string_view raw, uint32_t& out_val ) noexcept
  {
    if ( raw.empty() )
    {
      return false;
    }
    uint32_t parsed = 0u;
    const char* const begin = raw.data();
    const char* const end = begin + raw.size();
    const auto res = std::from_chars( begin, end, parsed );
    if ( ( res.ec != std::errc {} ) || ( res.ptr != end ) )
    {
      return false;
    }
    out_val = parsed;
    return true;
  }

  void print_arm_summary( const char* const name, const Ps01ArmMetrics& m )
  {
    std::cout << std::fixed << std::setprecision( 4 )
         << name << ": pairs=" << m.pairs_evaluated
         << " r_in=" << m.mean_r_in
         << " r_out=" << m.mean_r_out
         << " delta=" << m.separation_delta
         << " sep_rate=" << m.close_sdr_separable_rate
         << " min_ca3=" << m.min_ca3_active_count
         << " max_ca3_frac=" << m.max_ca3_active_frac
         << " nan_inf=" << m.nan_inf_count
         << " pass=" << ( m.passed_criteria ? 1 : 0 ) << "\n";
  }

  int run_self_test()
  {
    for ( const Ps01ArmId arm : kPs01Arms )
    {
      Ps01BudgetReport rep {};
      const Status bst = light_ai::app::verify_ps01_col9_budget( arm, rep );
      if ( !bst.ok() || !rep.alignment_ok || !rep.mossy_budget_ok || !rep.registry_budget_ok )
      {
        std::cerr << "FAIL: budget check failed for arm " << static_cast<unsigned>( arm ) << "\n";
        return 1;
      }
      Ps01BenchConfig cfg {};
      cfg.arm = arm;
      cfg.scale_divisor = 16u;
      cfg.num_pairs = 32u;
      Ps01ArmMetrics m1 {};
      Ps01ArmMetrics m2 {};
      const Status st1 = light_ai::app::run_ps01_arm_eval( cfg, m1 );
      const Status st2 = light_ai::app::run_ps01_arm_eval( cfg, m2 );
      if ( !st1.ok() || !st2.ok() || !m1.passed_criteria )
      {
        std::cerr << "FAIL: arm eval failed for arm " << static_cast<unsigned>( arm ) << "\n";
        return 1;
      }
      if ( ( m1.mean_r_in != m2.mean_r_in ) || ( m1.mean_r_out != m2.mean_r_out ) ||
        ( m1.min_ca3_active_count != m2.min_ca3_active_count ) )
      {
        std::cerr << "FAIL: non-deterministic replay for arm " << static_cast<unsigned>( arm ) << "\n";
        return 1;
      }
      const auto spec = light_ai::app::make_ps01_arm_spec( arm );
      print_arm_summary( spec.name, m1 );
    }
    std::cout << "ps01_calib_bench --self-test: PASS\n";
    return 0;
  }
}  // namespace

int main( int argc, char** argv )
{
  bool self_test = false;
  uint32_t pairs = 64u;
  uint32_t scale_divisor = 16u;
  for ( int i = 1; i < argc; ++i )
  {
    const std::string_view arg = argv[i];
    if ( arg == "--self-test" )
    {
      self_test = true;
      continue;
    }
    if ( arg == "--pairs" )
    {
      if ( ( ( i + 1 ) >= argc ) || !parse_u32_arg( argv[i + 1], pairs ) )
      {
        std::cerr << "ERROR: invalid or missing value for --pairs\n";
        return 2;
      }
      ++i;
      continue;
    }
    if ( arg == "--scale-divisor" )
    {
      if ( ( ( i + 1 ) >= argc ) || !parse_u32_arg( argv[i + 1], scale_divisor ) )
      {
        std::cerr << "ERROR: invalid or missing value for --scale-divisor\n";
        return 2;
      }
      ++i;
      continue;
    }
    std::cerr << "ERROR: unknown argument: " << arg << "\n";
    return 2;
  }
  if ( self_test )
  {
    return run_self_test();
  }
  bool all_passed = true;
  for ( const Ps01ArmId arm : kPs01Arms )
  {
    Ps01BenchConfig cfg {};
    cfg.arm = arm;
    cfg.scale_divisor = scale_divisor;
    cfg.num_pairs = pairs;
    Ps01ArmMetrics m {};
    const Status st = light_ai::app::run_ps01_arm_eval( cfg, m );
    if ( !st.ok() )
    {
      std::cerr << "ERROR: " << st.what() << "\n";
      return 2;
    }
    if ( !m.passed_criteria )
    {
      all_passed = false;
    }
    print_arm_summary( light_ai::app::make_ps01_arm_spec( arm ).name, m );
  }
  return all_passed ? 0 : 1;
}
