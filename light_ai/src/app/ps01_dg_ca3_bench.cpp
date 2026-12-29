// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <new>
#include <vector>

#include "app/ps01_dg_ca3_bench.hpp"
#include "biocore/kls_coverage.hpp"
#include "biocore/modular_cortex_scale.hpp"

namespace light_ai::app
{
  namespace
  {
    using detail::Ps01EvalAccum;
    using detail::Ps01EvalWorkspace;
    using detail::Ps01ScaledArmDims;
    using detail::Ps01SynapticEntry;

    bool is_valid_arm( const Ps01ArmId arm ) noexcept
    {
      return ( arm == Ps01ArmId::ArmA ) || ( arm == Ps01ArmId::ArmC ) || ( arm == Ps01ArmId::ArmB );
    }

    Status validate_bench_config( const Ps01BenchConfig& cfg, Ps01ScaledArmDims& out_dims ) noexcept
    {
      if ( !is_valid_arm( cfg.arm ) )
      {
        return make_status( Errc::Invalid, "ps01: invalid arm id" );
      }
      if ( ( cfg.scale_divisor == 0u ) || ( cfg.num_pairs == 0u ) || ( cfg.input_dim < 16u ) )
      {
        return make_status( Errc::Invalid, "ps01: invalid scale_divisor, num_pairs, or input_dim" );
      }
      if ( ( cfg.input_active_k == 0u ) || ( cfg.input_active_k >= cfg.input_dim ) )
      {
        return make_status( Errc::Invalid, "ps01: input_active_k out of range" );
      }
      if ( ( cfg.ec_to_dg_fanin == 0u ) || ( cfg.dg_to_ca3_fanin == 0u ) )
      {
        return make_status( Errc::Invalid, "ps01: fanin must be >= 1" );
      }
      if ( !std::isfinite( cfg.target_r_in_min ) || !std::isfinite( cfg.target_r_in_max ) ||
        ( cfg.target_r_in_min <= 0.0 ) || ( cfg.target_r_in_max > 1.0 ) ||
        ( cfg.target_r_in_min > cfg.target_r_in_max ) )
      {
        return make_status( Errc::Invalid, "ps01: invalid target_r_in range" );
      }
      if ( !std::isfinite( cfg.dg_sparsity_frac ) || !std::isfinite( cfg.ca3_sparsity_frac ) ||
        ( cfg.dg_sparsity_frac <= 0.0 ) || ( cfg.dg_sparsity_frac >= 0.5 ) ||
        ( cfg.ca3_sparsity_frac <= 0.0 ) || ( cfg.ca3_sparsity_frac >= 0.5 ) )
      {
        return make_status( Errc::Invalid, "ps01: invalid sparsity fraction" );
      }
      const Ps01ArmSpec full = make_ps01_arm_spec( cfg.arm );
      const uint32_t n_dg = std::max<uint32_t>( 16u, ( ( full.n_dg / cfg.scale_divisor ) / 16u ) * 16u );
      const uint32_t n_ca3 = std::max<uint32_t>( 16u, ( ( full.n_ca3 / cfg.scale_divisor ) / 16u ) * 16u );
      const uint32_t n_inh = std::max<uint32_t>( 16u, ( ( full.n_inh / cfg.scale_divisor ) / 16u ) * 16u );
      const uint32_t k_dg =
        std::max<uint32_t>( 4u, static_cast<uint32_t>( std::llround( static_cast<double>( n_dg ) * cfg.dg_sparsity_frac ) ) );
      const uint32_t k_ca3 =
        std::max<uint32_t>( 4u, static_cast<uint32_t>( std::llround( static_cast<double>( n_ca3 ) * cfg.ca3_sparsity_frac ) ) );
      out_dims.n_dg = n_dg;
      out_dims.n_ca3 = n_ca3;
      out_dims.n_inh = n_inh;
      out_dims.k_dg = std::min<uint32_t>( k_dg, n_dg / 2u );
      out_dims.k_ca3 = std::min<uint32_t>( k_ca3, n_ca3 / 2u );
      return {};
    }

    void build_random_projection( const uint32_t n_dst,
                   const uint32_t n_src,
                   const uint32_t fanin,
                   const bool signed_weights,
                   biocore::KlsSplitMix64& rng,
                   std::vector<Ps01SynapticEntry>& out_entries )
    {
      const std::size_t total = static_cast<std::size_t>( n_dst ) * static_cast<std::size_t>( fanin );
      out_entries.resize( total );
      for ( std::size_t i = 0u; i < total; ++i )
      {
        const uint64_t r = rng.next_u64();
        const uint32_t src = static_cast<uint32_t>( r % static_cast<uint64_t>( n_src ) );
        const int mag = 1 + static_cast<int>( ( r >> 32u ) % 7uLL );
        const int sign = ( signed_weights && ( ( ( r >> 40u ) & 1uLL ) != 0uLL ) ) ? -1 : 1;
        out_entries[i].src = src;
        out_entries[i].weight_q4 = static_cast<int8_t>( sign * mag );
      }
    }

    void generate_overlapping_sdr_pair( const uint32_t dim,
                      const uint32_t active_k,
                      const double target_overlap,
                      biocore::KlsSplitMix64& rng,
                      std::vector<uint8_t>& out_a,
                      std::vector<uint8_t>& out_b,
                      std::vector<uint32_t>& perm_buf )
    {
      out_a.assign( dim, 0u );
      out_b.assign( dim, 0u );
      perm_buf.resize( dim );
      for ( uint32_t i = 0u; i < dim; ++i )
      {
        perm_buf[i] = i;
      }
      for ( uint32_t i = 0u; i < ( active_k * 2u ) && ( i < dim ); ++i )
      {
        const uint32_t span = dim - i;
        const uint32_t j = i + static_cast<uint32_t>( rng.next_u64() % static_cast<uint64_t>( span ) );
        std::swap( perm_buf[i], perm_buf[j] );
      }
      const uint32_t shared = std::clamp<uint32_t>(
        static_cast<uint32_t>( std::llround( static_cast<double>( active_k ) * target_overlap ) ),
        1u,
        active_k );
      for ( uint32_t i = 0u; i < active_k; ++i )
      {
        out_a[perm_buf[i]] = 1u;
      }
      for ( uint32_t i = 0u; i < shared; ++i )
      {
        out_b[perm_buf[i]] = 1u;
      }
      const uint32_t unique_b = active_k - shared;
      for ( uint32_t i = 0u; ( i < unique_b ) && ( ( active_k + i ) < dim ); ++i )
      {
        out_b[perm_buf[active_k + i]] = 1u;
      }
    }

    double binary_sdr_cosine( const std::vector<uint8_t>& a, const std::vector<uint8_t>& b ) noexcept
    {
      uint32_t dot = 0u;
      uint32_t norm_a = 0u;
      uint32_t norm_b = 0u;
      const std::size_t n = std::min( a.size(), b.size() );
      for ( std::size_t i = 0u; i < n; ++i )
      {
        const uint32_t va = ( a[i] != 0u ) ? 1u : 0u;
        const uint32_t vb = ( b[i] != 0u ) ? 1u : 0u;
        dot += va * vb;
        norm_a += va;
        norm_b += vb;
      }
      if ( ( norm_a == 0u ) || ( norm_b == 0u ) )
      {
        return 0.0;
      }
      return static_cast<double>( dot ) / std::sqrt( static_cast<double>( norm_a ) * static_cast<double>( norm_b ) );
    }

    uint32_t project_and_kwta( const std::vector<uint8_t>& src_sdr,
                 const std::vector<Ps01SynapticEntry>& proj,
                 const uint32_t n_dst,
                 const uint32_t fanin,
                 const uint32_t k_winners,
                 const double inh_bias,
                 std::vector<double>& pot_buf,
                 std::vector<uint32_t>& idx_buf,
                 std::vector<uint8_t>& out_sdr,
                 uint32_t& io_nan_inf_count )
    {
      pot_buf.assign( n_dst, 0.0 );
      idx_buf.resize( n_dst );
      out_sdr.assign( n_dst, 0u );
      for ( uint32_t d = 0u; d < n_dst; ++d )
      {
        double acc = -inh_bias;
        const std::size_t base = static_cast<std::size_t>( d ) * static_cast<std::size_t>( fanin );
        for ( uint32_t f = 0u; f < fanin; ++f )
        {
          const Ps01SynapticEntry& e = proj[base + f];
          if ( src_sdr[e.src] != 0u )
          {
            acc += static_cast<double>( e.weight_q4 );
          }
        }
        if ( !std::isfinite( acc ) )
        {
          ++io_nan_inf_count;
          acc = 0.0;
        }
        pot_buf[d] = acc;
        idx_buf[d] = d;
      }
      const uint32_t k_eff = std::min<uint32_t>( k_winners, n_dst );
      const auto cmp = [&pot_buf]( const uint32_t lhs, const uint32_t rhs ) noexcept
      {
        if ( pot_buf[lhs] != pot_buf[rhs] )
        {
          return pot_buf[lhs] > pot_buf[rhs];
        }
        return lhs < rhs;
      };
      std::nth_element( idx_buf.begin(), idx_buf.begin() + static_cast<std::ptrdiff_t>( k_eff ), idx_buf.end(), cmp );
      uint32_t active_cnt = 0u;
      for ( uint32_t i = 0u; i < k_eff; ++i )
      {
        const uint32_t winner = idx_buf[i];
        if ( pot_buf[winner] > 0.0 )
        {
          out_sdr[winner] = 1u;
          ++active_cnt;
        }
      }
      return active_cnt;
    }

    void init_eval_workspace( const Ps01BenchConfig& cfg,
                 const Ps01ScaledArmDims& dims,
                 Ps01EvalWorkspace& ws )
    {
      biocore::KlsSplitMix64 proj_rng {
        cfg.seed ^ ( static_cast<uint64_t>( cfg.arm ) + 1uLL ) * 0x9E3779B97F4A7C15uLL
      };
      build_random_projection( dims.n_dg, cfg.input_dim, cfg.ec_to_dg_fanin, true, proj_rng, ws.ec_to_dg );
      build_random_projection( dims.n_ca3, dims.n_dg, cfg.dg_to_ca3_fanin, false, proj_rng, ws.dg_to_ca3 );
      ws.inh_bias_dg = 0.5;
      ws.inh_bias_ca3 = 0.25 * ( static_cast<double>( dims.n_inh ) / static_cast<double>( dims.n_ca3 ) );
    }

    void evaluate_single_pair( const Ps01BenchConfig& cfg,
                 const Ps01ScaledArmDims& dims,
                 biocore::KlsSplitMix64& stim_rng,
                 Ps01EvalWorkspace& ws,
                 Ps01EvalAccum& acc )
    {
      const double u = stim_rng.next_unit_closed_open();
      const double target_ov = cfg.target_r_in_min + ( u * ( cfg.target_r_in_max - cfg.target_r_in_min ) );
      generate_overlapping_sdr_pair(
        cfg.input_dim, cfg.input_active_k, target_ov, stim_rng, ws.in_a, ws.in_b, ws.perm_buf );

      const double r_in = binary_sdr_cosine( ws.in_a, ws.in_b );
      const uint32_t dg_act_a = project_and_kwta(
        ws.in_a, ws.ec_to_dg, dims.n_dg, cfg.ec_to_dg_fanin, dims.k_dg,
        ws.inh_bias_dg, ws.pot_buf, ws.idx_buf, ws.dg_a, acc.nan_inf );
      const uint32_t dg_act_b = project_and_kwta(
        ws.in_b, ws.ec_to_dg, dims.n_dg, cfg.ec_to_dg_fanin, dims.k_dg,
        ws.inh_bias_dg, ws.pot_buf, ws.idx_buf, ws.dg_b, acc.nan_inf );
      const uint32_t ca3_act_a = project_and_kwta(
        ws.dg_a, ws.dg_to_ca3, dims.n_ca3, cfg.dg_to_ca3_fanin, dims.k_ca3,
        ws.inh_bias_ca3, ws.pot_buf, ws.idx_buf, ws.ca3_a, acc.nan_inf );
      const uint32_t ca3_act_b = project_and_kwta(
        ws.dg_b, ws.dg_to_ca3, dims.n_ca3, cfg.dg_to_ca3_fanin, dims.k_ca3,
        ws.inh_bias_ca3, ws.pot_buf, ws.idx_buf, ws.ca3_b, acc.nan_inf );

      const double r_out = binary_sdr_cosine( ws.ca3_a, ws.ca3_b );
      if ( !std::isfinite( r_in ) || !std::isfinite( r_out ) )
      {
        ++acc.nan_inf;
      }
      acc.sum_r_in += r_in;
      acc.sum_r_out += r_out;
      acc.sum_dg_frac += static_cast<double>( dg_act_a + dg_act_b ) / ( 2.0 * static_cast<double>( dims.n_dg ) );
      const double ca3_frac_a = static_cast<double>( ca3_act_a ) / static_cast<double>( dims.n_ca3 );
      const double ca3_frac_b = static_cast<double>( ca3_act_b ) / static_cast<double>( dims.n_ca3 );
      acc.sum_ca3_frac += 0.5 * ( ca3_frac_a + ca3_frac_b );
      acc.min_ca3 = std::min<uint32_t>( acc.min_ca3, std::min<uint32_t>( ca3_act_a, ca3_act_b ) );
      acc.max_ca3_frac = std::max<double>( acc.max_ca3_frac, std::max<double>( ca3_frac_a, ca3_frac_b ) );
      if ( r_in >= kPs01CloseSdrMinRin )
      {
        ++acc.close_cnt;
        if ( r_out < ( r_in - kPs01MinSeparationMargin ) )
        {
          ++acc.close_sep;
        }
      }
    }

    Ps01ArmMetrics finalize_arm_metrics( const Ps01BenchConfig& cfg, const Ps01EvalAccum& acc ) noexcept
    {
      const double inv_n = 1.0 / static_cast<double>( cfg.num_pairs );
      Ps01ArmMetrics m {};
      m.arm = cfg.arm;
      m.pairs_evaluated = cfg.num_pairs;
      m.close_pairs_count = acc.close_cnt;
      m.close_pairs_separated = acc.close_sep;
      m.mean_r_in = acc.sum_r_in * inv_n;
      m.mean_r_out = acc.sum_r_out * inv_n;
      m.separation_delta = m.mean_r_in - m.mean_r_out;
      m.separation_ratio = ( m.mean_r_in > 0.0 ) ? ( m.mean_r_out / m.mean_r_in ) : 1.0;
      m.close_sdr_separable_rate =
        ( acc.close_cnt > 0u ) ? ( static_cast<double>( acc.close_sep ) / static_cast<double>( acc.close_cnt ) ) : 0.0;
      m.mean_dg_active_frac = acc.sum_dg_frac * inv_n;
      m.mean_ca3_active_frac = acc.sum_ca3_frac * inv_n;
      m.min_ca3_active_count = acc.min_ca3;
      m.max_ca3_active_frac = acc.max_ca3_frac;
      m.nan_inf_count = acc.nan_inf;
      m.activity_collapsed = ( acc.min_ca3 == 0u );
      m.seizure_detected = ( acc.max_ca3_frac > kPs01MaxCa3ActiveFrac );
      m.passed_criteria = ( m.nan_inf_count == 0u ) && !m.activity_collapsed && !m.seizure_detected &&
                ( m.mean_r_out < m.mean_r_in ) &&
                ( m.close_sdr_separable_rate >= kPs01MinSeparableRate );
      return m;
    }
  }  // namespace

  Ps01ArmSpec make_ps01_arm_spec( const Ps01ArmId arm ) noexcept
  {
    switch ( arm )
    {
      case Ps01ArmId::ArmA:
        return Ps01ArmSpec { Ps01ArmId::ArmA, "ArmA", 5120u, 8192u, 4096u, 3072u };
      case Ps01ArmId::ArmC:
        return Ps01ArmSpec { Ps01ArmId::ArmC, "ArmC", 8192u, 5120u, 4096u, 3072u };
      case Ps01ArmId::ArmB:
        return Ps01ArmSpec { Ps01ArmId::ArmB, "ArmB", 10240u, 4096u, 4096u, 2048u };
    }
    return Ps01ArmSpec { Ps01ArmId::ArmA, "ArmA", 5120u, 8192u, 4096u, 3072u };
  }

  uint64_t compute_ps01_mossy_edge_bytes( const uint64_t edge_count ) noexcept
  {
    const uint64_t dst_bytes = edge_count * sizeof( uint16_t );
    const uint64_t nibble_bytes = ( edge_count + 1uLL ) / 2uLL;
    return dst_bytes + nibble_bytes;
  }

  Status verify_ps01_col9_budget( const Ps01ArmId arm, Ps01BudgetReport& out_report ) noexcept
  {
    if ( !is_valid_arm( arm ) )
    {
      return make_status( Errc::Invalid, "ps01: invalid arm id" );
    }
    const Ps01ArmSpec sp = make_ps01_arm_spec( arm );
    const uint32_t n_exc = sp.n_dg + sp.n_ca3 + sp.n_ca1;
    const uint32_t total = n_exc + sp.n_inh;
    const bool aligned = ( ( sp.n_dg % 16u ) == 0u ) && ( ( sp.n_ca3 % 16u ) == 0u ) &&
              ( ( sp.n_ca1 % 16u ) == 0u ) && ( ( sp.n_inh % 16u ) == 0u ) &&
              ( total == kPs01Col9TotalNeurons );
    if ( !aligned )
    {
      return make_status( Errc::Invalid, "ps01: Col 9 partition violates N % 16 == 0 or 20480 total" );
    }
    const uint64_t mossy_b = compute_ps01_mossy_edge_bytes( kPs01MossyEdgeCount );
    if ( mossy_b > kPs01MossyMaxBytes )
    {
      return make_status( Errc::NoMemory, "ps01: mossy edge budget exceeds 376 KiB" );
    }
    auto specs = biocore::make_profile_a1_specs();
    specs[kPs01Col9Index].n_neurons = total;
    specs[kPs01Col9Index].n_exc = n_exc;
    specs[kPs01Col9Index].n_inh = sp.n_inh;
    biocore::AreaRegistry reg {};
    const Status reg_st = reg.init_custom(
      specs, biocore::kModularDefaultFanout, biocore::kEcScaleDefaultModules, biocore::kEcScaleDefaultFanout );
    if ( !reg_st.ok() )
    {
      return reg_st;
    }
    const biocore::DerivedAreaBudgets& db = reg.budgets();
    if ( db.max_col_hot_sdr2_bytes > biocore::kAreaRegistryMaxHotDualSdrBytes )
    {
      return make_status( Errc::NoMemory, "ps01: W_hot exceeds 768 KiB cap" );
    }
    if ( db.cold_budget.total_with_ec_bytes > biocore::kCoolPiConservativeCortexCapBytes )
    {
      return make_status( Errc::NoMemory, "ps01: cold cortex budget exceeds 890 MiB cap" );
    }
    Ps01BudgetReport rep {};
    rep.col9_total_neurons = total;
    rep.col9_exc_neurons = n_exc;
    rep.col9_inh_neurons = sp.n_inh;
    rep.mossy_edge_bytes = mossy_b;
    rep.hot_dual_sdr_bytes = db.max_col_hot_sdr2_bytes;
    rep.cold_with_ec_bytes = db.cold_budget.total_with_ec_bytes;
    rep.alignment_ok = true;
    rep.mossy_budget_ok = true;
    rep.registry_budget_ok = true;
    out_report = rep;
    return {};
  }

  Status run_ps01_arm_eval( const Ps01BenchConfig& cfg, Ps01ArmMetrics& out_metrics ) noexcept
  {
    Ps01ScaledArmDims dims {};
    const Status cfg_st = validate_bench_config( cfg, dims );
    if ( !cfg_st.ok() )
    {
      return cfg_st;
    }
    try
    {
      biocore::KlsSplitMix64 stim_rng { cfg.seed ^ 0xA5A5A5A5A5A5A5A5uLL };
      Ps01EvalWorkspace ws {};
      Ps01EvalAccum acc {};
      init_eval_workspace( cfg, dims, ws );
      for ( uint32_t p = 0u; p < cfg.num_pairs; ++p )
      {
        evaluate_single_pair( cfg, dims, stim_rng, ws, acc );
      }
      out_metrics = finalize_arm_metrics( cfg, acc );
      return {};
    }
    catch ( const std::bad_alloc& )
    {
      return make_status( Errc::NoMemory, "ps01: OOM allocating benchmark buffers" );
    }
  }
}  // namespace light_ai::app
