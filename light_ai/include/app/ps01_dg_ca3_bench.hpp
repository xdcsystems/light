// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "biocore/area_registry.hpp"
#include "core/status.hpp"

namespace light_ai::app
{
  inline constexpr uint32_t kPs01Col9Index = 9u;
  inline constexpr uint32_t kPs01Col9TotalNeurons = 20480u;
  inline constexpr uint64_t kPs01MossyEdgeCount = 154000uLL;
  inline constexpr uint64_t kPs01MossyMaxBytes = 376uLL * 1024uLL;
  inline constexpr double kPs01CloseSdrMinRin = 0.70;
  inline constexpr double kPs01MinSeparationMargin = 0.15;
  inline constexpr double kPs01MinSeparableRate = 0.80;
  inline constexpr double kPs01MaxCa3ActiveFrac = 0.25;
  inline constexpr uint64_t kPs01DefaultSeed = 0x5053303144474341uLL;

  enum class Ps01ArmId : uint8_t
  {
    ArmA = 0u,  // Baseline: DG=5120, CA3=8192, CA1=4096, Inh=3072 (85/15)
    ArmC = 1u,  // Compromise: DG=8192, CA3=5120, CA1=4096, Inh=3072 (85/15)
    ArmB = 2u,  // Large-DG: DG=10240, CA3=4096, CA1=4096, Inh=2048 (90/10)
  };

  struct Ps01ArmSpec
  {
    Ps01ArmId id = Ps01ArmId::ArmA;
    const char* name = "ArmA";
    uint32_t n_dg = 0u;
    uint32_t n_ca3 = 0u;
    uint32_t n_ca1 = 0u;
    uint32_t n_inh = 0u;
  };

  struct Ps01BudgetReport
  {
    uint32_t col9_total_neurons = 0u;
    uint32_t col9_exc_neurons = 0u;
    uint32_t col9_inh_neurons = 0u;
    uint64_t mossy_edge_bytes = 0uLL;
    uint64_t hot_dual_sdr_bytes = 0uLL;
    uint64_t cold_with_ec_bytes = 0uLL;
    bool alignment_ok = false;
    bool mossy_budget_ok = false;
    bool registry_budget_ok = false;
  };

  struct Ps01BenchConfig
  {
    Ps01ArmId arm = Ps01ArmId::ArmA;
    uint32_t scale_divisor = 16u;  // 1 = full 20,480 N Col 9; 16 = fast 1,280 N unit scale
    uint32_t num_pairs = 64u;
    uint32_t input_dim = 256u;
    uint32_t input_active_k = 24u;
    uint32_t ec_to_dg_fanin = 12u;
    uint32_t dg_to_ca3_fanin = 8u;
    double target_r_in_min = 0.70;
    double target_r_in_max = 0.88;
    double dg_sparsity_frac = 0.04;
    double ca3_sparsity_frac = 0.05;
    uint64_t seed = kPs01DefaultSeed;
  };

  struct Ps01ArmMetrics
  {
    Ps01ArmId arm = Ps01ArmId::ArmA;
    uint32_t pairs_evaluated = 0u;
    uint32_t close_pairs_count = 0u;
    uint32_t close_pairs_separated = 0u;
    double mean_r_in = 0.0;
    double mean_r_out = 0.0;
    double separation_delta = 0.0;
    double separation_ratio = 1.0;
    double close_sdr_separable_rate = 0.0;
    double mean_dg_active_frac = 0.0;
    double mean_ca3_active_frac = 0.0;
    uint32_t min_ca3_active_count = 0u;
    double max_ca3_active_frac = 0.0;
    uint32_t nan_inf_count = 0u;
    bool activity_collapsed = false;
    bool seizure_detected = false;
    bool passed_criteria = false;
  };

  namespace detail
  {
    struct Ps01ScaledArmDims
    {
      uint32_t n_dg = 0u;
      uint32_t n_ca3 = 0u;
      uint32_t n_inh = 0u;
      uint32_t k_dg = 0u;
      uint32_t k_ca3 = 0u;
    };

    struct Ps01SynapticEntry
    {
      uint32_t src = 0u;
      int8_t weight_q4 = 0;  // INT4 [-7, +7] matching CompactInt4Csr quantization
    };

    struct Ps01EvalWorkspace
    {
      std::vector<Ps01SynapticEntry> ec_to_dg;
      std::vector<Ps01SynapticEntry> dg_to_ca3;
      std::vector<uint8_t> in_a;
      std::vector<uint8_t> in_b;
      std::vector<uint32_t> perm_buf;
      std::vector<double> pot_buf;
      std::vector<uint32_t> idx_buf;
      std::vector<uint8_t> dg_a;
      std::vector<uint8_t> dg_b;
      std::vector<uint8_t> ca3_a;
      std::vector<uint8_t> ca3_b;
      double inh_bias_dg = 0.5;
      double inh_bias_ca3 = 0.0;
    };

    struct Ps01EvalAccum
    {
      double sum_r_in = 0.0;
      double sum_r_out = 0.0;
      double sum_dg_frac = 0.0;
      double sum_ca3_frac = 0.0;
      uint32_t min_ca3 = std::numeric_limits<uint32_t>::max();
      double max_ca3_frac = 0.0;
      uint32_t close_cnt = 0u;
      uint32_t close_sep = 0u;
      uint32_t nan_inf = 0u;
    };
  }  // namespace detail

  Ps01ArmSpec make_ps01_arm_spec( Ps01ArmId arm ) noexcept;

  uint64_t compute_ps01_mossy_edge_bytes( uint64_t edge_count ) noexcept;

  Status verify_ps01_col9_budget( Ps01ArmId arm, Ps01BudgetReport& out_report ) noexcept;

  Status run_ps01_arm_eval( const Ps01BenchConfig& cfg, Ps01ArmMetrics& out_metrics ) noexcept;
}  // namespace light_ai::app
