// SPDX-License-Identifier: MIT
// tools/learnability_probe_lib.hpp
// Honest read-only diagnostic probe for H23 (synaptic weight sensitivity P1-P3) and H24 (BG selection P4).
// Runs strictly on an in-memory copy of gen-0 with da_stdp_gate = 0 and never touches A/B slots.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "biocore/basal_ganglia.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/gen0_seed.hpp"
#include "core/status.hpp"

namespace learnability_probe
{

inline constexpr int kExitBadCli = 2;
inline constexpr uint32_t kDefaultTrials = 100u;
inline constexpr uint32_t kDefaultWarmupTicks = 1000u;
inline constexpr uint32_t kDefaultTicksPerTrial = 400u;
inline constexpr uint32_t kDefaultFusedK = 10u;
inline constexpr double kDefaultDtMs = 0.05;
inline constexpr double kDefaultInputCurrentNa = 15.0;
inline constexpr double kDefaultJitterFrac = 0.15;
inline constexpr double kDefaultP2BiasNa = 6.0;
inline constexpr double kDefaultTauSynMs = 0.0;
inline constexpr double kDefaultAxialConductance = 0.25;
inline constexpr double kDefaultAsyncCurrentSpread = 0.30;
inline constexpr double kDefaultAsyncMaxDelayMs = 5.0;
inline constexpr double kDefaultNoiseSigmaNa = 0.5;
inline constexpr double kDefaultNoiseTauCorrMs = 5.0;
inline constexpr uint32_t kDefaultNoiseUpdateTicks = 10u;
inline constexpr uint32_t kDefaultNoisePreTicks = 200u;
inline constexpr uint64_t kDefaultAsyncSeed = 0xB1C2D3E4F5061728uLL;
inline constexpr uint64_t kDefaultNoiseSeed = 0xC2D3E4F506172839uLL;
inline constexpr uint64_t kExtraAsyncSeedSalt = 0x517CC1B727220A95uLL;
inline constexpr uint64_t kExtraRngSeedSalt = 0x9E3779B97F4A7C15uLL;
inline constexpr uint32_t kRunawayPostStimTicks = 1000u;
inline constexpr uint32_t kRunawayTailTicks = 200u;
inline constexpr double kTwoPi = 6.283185307179586476925286766559;
inline constexpr std::array<double, 3> kRunawayBiasGridNa = { 0.0, 6.0, 7.5 };
inline constexpr const char* kDegenerateCiNote =
    "zero-variance trials (sd == 0.0); 95% CI collapses to a single point and is degenerate";
inline constexpr double kP3MaxPassingBiasNa = 8.0;
inline constexpr uint32_t kP4UpdateCount = 500u;
inline constexpr double kP4UpdateRpe = 0.25;
inline constexpr double kP4PassThreshold = 0.90;
inline constexpr std::size_t kBgActionDirectiveCount =
    static_cast<std::size_t>( core::BgActionDirective::kQuietWatch ) + 1u;
inline constexpr double kT975Df99 = 1.984216951584768;
inline constexpr double kZ975 = 1.959963984540054;
inline constexpr std::array<double, 5> kP1Weights = { 0.02, 0.45, 1.0, 2.0, 3.8 };
// Plan sec. 6.5 Gate 0: only bias_na < 8.0 nA counts for PASS; 8.0 and 8.5 are informational only.
inline constexpr std::array<double, 10> kP3BiasGridNa = {
    0.0, 2.0, 4.0, 5.0, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5
};

struct ProbeConfig
{
    uint64_t rng_seed { 0xA0B1C2D3E4F50617uLL };
    uint32_t trials { kDefaultTrials };
    uint32_t warmup_ticks { kDefaultWarmupTicks };
    uint32_t ticks_per_trial { kDefaultTicksPerTrial };
    uint32_t fused_k { kDefaultFusedK };
    double dt_ms { kDefaultDtMs };
    double input_current_na { kDefaultInputCurrentNa };
    double jitter_frac { kDefaultJitterFrac };
    double p2_bias_na { kDefaultP2BiasNa };
    double tau_syn_ms { kDefaultTauSynMs };
    double axial_conductance { kDefaultAxialConductance };
    bool async_input_enabled { false };
    double async_current_spread { kDefaultAsyncCurrentSpread };
    double async_max_delay_ms { kDefaultAsyncMaxDelayMs };
    uint64_t async_seed { kDefaultAsyncSeed };
    bool noise_enabled { false };
    double noise_sigma_na { kDefaultNoiseSigmaNa };
    double noise_tau_corr_ms { kDefaultNoiseTauCorrMs };
    uint32_t noise_update_ticks { kDefaultNoiseUpdateTicks };
    uint32_t noise_pre_ticks { kDefaultNoisePreTicks };
    uint64_t noise_seed { kDefaultNoiseSeed };
    std::vector<uint64_t> extra_seeds {};
    bool skip_p3 { false };
    bool skip_p4 { false };
};

struct SampleStats
{
    uint32_t n { 0u };
    double mean { 0.0 };
    double stddev { 0.0 };
    double ci95_low { 0.0 };
    double ci95_high { 0.0 };
};

struct P1WeightPoint
{
    double weight { 0.0 };
    SampleStats stats {};
    SampleStats input_stats {};
};

struct P1Report
{
    std::array<P1WeightPoint, 5> points {};
    bool strictly_monotonic { false };
    bool non_decreasing { false };
    bool pass { false };
};

struct P2Report
{
    double bias_na { 0.0 };
    SampleStats stats_045 {};
    SampleStats stats_049 {};
    SampleStats input_stats_045 {};
    SampleStats input_stats_049 {};
    bool ci_disjoint { false };
    bool mean_increased { false };
    bool pass { false };
};

struct P3BiasPoint
{
    double bias_na { 0.0 };
    bool informational_only { false };
    uint64_t no_stim_spikes { 0uLL };
    uint64_t no_stim_input_spikes { 0uLL };
    uint64_t no_stim_pre_window_spikes { 0uLL };
    bool silent_without_stim { false };
    P1Report p1 {};
    P2Report p2 {};
};

struct TrialSpikes
{
    uint64_t readout { 0uLL };
    uint64_t input { 0uLL };
};

struct P3Report
{
    std::vector<P3BiasPoint> sweep;
    bool pass { false };
    double best_bias_na { 0.0 };
    P2Report best_p2 {};
    bool all_criteria_pass { false };
    double best_all_criteria_bias_na { 0.0 };
    P2Report best_all_criteria_p2 {};
};

struct P4SituationStats
{
    uint32_t hits { 0u };
    uint32_t trials { 0u };
    double rate { 0.0 };
    double wilson_low { 0.0 };
    double wilson_high { 0.0 };
    core::BgActionDirective mode_action { core::BgActionDirective::kQuietWatch };
};

struct P4Report
{
    uint32_t updates_performed { 0u };
    double final_go0 { 0.0 };
    double final_go1 { 0.0 };
    double final_gpi0 { 0.0 };
    double final_gpi1 { 0.0 };
    bool final_stn_brake_fired { false };
    P4SituationStats sit0 {};
    P4SituationStats sit1 {};
    bool direct_arbiter_sanity_ok { false };
    bool pass { false };
};

struct RunawayRegimeReport
{
    double bias_na { 0.0 };
    double weight { 0.0 };
    uint32_t stim_ticks { 0u };
    uint32_t post_stim_ticks { 0u };
    uint32_t tail_ticks { 0u };
    uint64_t stim_spikes { 0uLL };
    uint64_t post_spikes { 0uLL };
    uint64_t tail_spikes { 0uLL };
    double peak_rate_hz_stim { 0.0 };
    double peak_rate_hz_post { 0.0 };
    uint32_t invariant_flags { 0u };
    double max_abs_vm_mv { 0.0 };
    bool runaway { false };
};

struct RunawayCheckReport
{
    double tau_syn_ms { 0.0 };
    double charge_scale_factor { 1.0 };
    RunawayRegimeReport default_weight {};
    RunawayRegimeReport high_weight {};
    std::vector<RunawayRegimeReport> regimes {};
    bool any_runaway { false };
};

struct ExtraSeedRun
{
    uint64_t seed { 0uLL };
    uint64_t rng_seed { 0uLL };
    uint64_t async_seed { 0uLL };
    uint64_t noise_seed { 0uLL };
    P1Report p1 {};
    P2Report p2 {};
};

struct ProbeReport
{
    uint16_t active_neurons { 0u };
    uint32_t active_synapses { 0u };
    uint32_t target_exc_synapses { 0u };
    P1Report p1 {};
    P2Report p2 {};
    P3Report p3 {};
    P4Report p4 {};
    std::vector<ExtraSeedRun> extra_seed_runs {};
    RunawayCheckReport runaway {};
};

struct GroupLayout
{
    std::vector<uint32_t> input_neurons;
    std::vector<uint32_t> readout_neurons;
    std::vector<uint32_t> target_exc_synapses;
};

inline bool is_forbidden_ab_slot_path( const std::string_view path ) noexcept
{
    if ( path == "slot_A.bion" || path == "slot_B.bion" )
    {
        return true;
    }
    return ( path.find( "/slot_A.bion" ) != std::string_view::npos ) ||
           ( path.find( "/slot_B.bion" ) != std::string_view::npos ) ||
           ( path.find( "\\slot_A.bion" ) != std::string_view::npos ) ||
           ( path.find( "\\slot_B.bion" ) != std::string_view::npos );
}

inline uint64_t splitmix64_next( uint64_t& state ) noexcept
{
    state += 0x9E3779B97F4A7C15uLL;
    uint64_t z = state;
    z = ( z ^ ( z >> 30u ) ) * 0xBF58476D1CE4E5B9uLL;
    z = ( z ^ ( z >> 27u ) ) * 0x94D049BB133111EBuLL;
    return z ^ ( z >> 31u );
}

inline double splitmix64_unit_signed( uint64_t& state ) noexcept
{
    const uint64_t bits = splitmix64_next( state ) >> 11u;
    const double u01 = static_cast<double>( bits ) * ( 1.0 / 9007199254740992.0 );
    return ( 2.0 * u01 ) - 1.0;
}

inline double splitmix64_unit_open01( uint64_t& state ) noexcept
{
    const uint64_t bits = splitmix64_next( state ) >> 11u;
    return ( static_cast<double>( bits ) + 0.5 ) * ( 1.0 / 9007199254740992.0 );
}

inline double splitmix64_standard_normal( uint64_t& state ) noexcept
{
    const double u1 = splitmix64_unit_open01( state );
    const double u2 = splitmix64_unit_open01( state );
    return std::sqrt( -2.0 * std::log( u1 ) ) * std::cos( kTwoPi * u2 );
}

inline SampleStats compute_sample_stats( const std::vector<double>& samples ) noexcept
{
    SampleStats out {};
    if ( samples.empty() )
    {
        return out;
    }
    out.n = static_cast<uint32_t>( samples.size() );
    double sum = 0.0;
    for ( const double x : samples )
    {
        sum += x;
    }
    out.mean = sum / static_cast<double>( out.n );
    if ( out.n < 2u )
    {
        out.ci95_low = out.mean;
        out.ci95_high = out.mean;
        return out;
    }
    double sq_sum = 0.0;
    for ( const double x : samples )
    {
        const double d = x - out.mean;
        sq_sum += d * d;
    }
    out.stddev = std::sqrt( sq_sum / static_cast<double>( out.n - 1u ) );
    const double t_crit = ( out.n == 100u ) ? kT975Df99 : kZ975;
    const double half_w = t_crit * ( out.stddev / std::sqrt( static_cast<double>( out.n ) ) );
    out.ci95_low = out.mean - half_w;
    out.ci95_high = out.mean + half_w;
    return out;
}

inline void compute_wilson_95( const uint32_t hits,
                               const uint32_t trials,
                               double& out_low,
                               double& out_high ) noexcept
{
    out_low = 0.0;
    out_high = 0.0;
    if ( trials == 0u || hits > trials )
    {
        return;
    }
    const double n = static_cast<double>( trials );
    const double p = static_cast<double>( hits ) / n;
    const double z2 = kZ975 * kZ975;
    const double denom = 1.0 + ( z2 / n );
    const double center = ( p + ( z2 / ( 2.0 * n ) ) ) / denom;
    const double rad = ( kZ975 / denom ) * std::sqrt( ( ( p * ( 1.0 - p ) ) / n ) + ( z2 / ( 4.0 * n * n ) ) );
    out_low = std::max( 0.0, center - rad );
    out_high = std::min( 1.0, center + rad );
}

inline GroupLayout build_canonical_group_layout( const uint16_t active_neurons,
                                                 const uint32_t active_synapses )
{
    GroupLayout layout {};
    const uint32_t cortical_limit = std::min<uint32_t>( active_neurons, biocore::kBgMotorSliceBegin );
    for ( uint32_t n = 0u; n < cortical_limit; ++n )
    {
        const uint32_t lane = n % 8u;
        if ( lane < 4u && ( n + ( 4u - lane ) ) < cortical_limit )
        {
            layout.input_neurons.push_back( n );
        }
        if ( lane == 4u )
        {
            layout.readout_neurons.push_back( n );
        }
    }
    if ( active_neurons == 0u )
    {
        return layout;
    }
    for ( uint32_t s = 0u; s < active_synapses; ++s )
    {
        if ( ( s % 5u ) == 4u )
        {
            continue;
        }
        const uint32_t pre = s % active_neurons;
        const uint32_t post = ( pre + 1u + ( s / active_neurons ) ) % active_neurons;
        if ( pre < cortical_limit && post < cortical_limit && ( pre % 8u ) < 4u && ( post % 8u ) == 4u )
        {
            layout.target_exc_synapses.push_back( s );
        }
    }
    return layout;
}

inline uint64_t count_group_spikes_in_window( const biocore::CpuNeonFp64Backend& backend,
                                              const std::vector<uint32_t>& group,
                                              const uint32_t ticks_advanced ) noexcept
{
    const uint64_t* const ring = backend.delay_ring_data();
    const uint32_t depth = backend.delay_ring_depth();
    if ( ring == nullptr || depth == 0u || ( depth & ( depth - 1u ) ) != 0u ||
         ticks_advanced == 0u || ticks_advanced > depth )
    {
        return 0uLL;
    }
    const uint32_t mask = depth - 1u;
    const uint32_t cursor = backend.delay_ring_cursor();
    const uint32_t start_slot = ( cursor - ticks_advanced ) & mask;
    uint64_t spikes = 0uLL;
    for ( uint32_t t = 0u; t < ticks_advanced; ++t )
    {
        const uint32_t slot = ( start_slot + t ) & mask;
        const std::size_t base = static_cast<std::size_t>( slot ) * 6u;
        for ( const uint32_t n : group )
        {
            if ( n >= 384u )
            {
                continue;
            }
            const std::size_t word_idx = base + static_cast<std::size_t>( n / 64u );
            const uint64_t bit_mask = 1uLL << ( n % 64u );
            if ( ( ring[word_idx] & bit_mask ) != 0uLL )
            {
                ++spikes;
            }
        }
    }
    return spikes;
}

inline Status step_ticks_window( biocore::CpuNeonFp64Backend& backend,
                                 const biocore::SensorySpikeBatch& batch,
                                 biocore::FastStepConfig& fcfg,
                                 const uint32_t fused_k,
                                 const uint32_t total_ticks,
                                 const GroupLayout& layout,
                                 const bool count_spikes,
                                 TrialSpikes& out_spikes )
{
    if ( fused_k == 0u )
    {
        return make_status( Errc::Invalid, "learnability_probe_invalid_fused_k" );
    }
    TrialSpikes spikes {};
    uint32_t done = 0u;
    while ( done < total_ticks )
    {
        const uint32_t step_k = std::min( fused_k, total_ticks - done );
        fcfg.fused_k = step_k;
        biocore::FastStepMetrics metrics {};
        const Status st = backend.step_fused( fcfg, batch, -1, -1, metrics );
        if ( !st.ok() )
        {
            return st;
        }
        if ( count_spikes )
        {
            spikes.readout += count_group_spikes_in_window( backend, layout.readout_neurons, step_k );
            spikes.input += count_group_spikes_in_window( backend, layout.input_neurons, step_k );
        }
        done += step_k;
    }
    out_spikes = spikes;
    return {};
}

inline biocore::FastStepConfig make_readonly_step_config( const ProbeConfig& cfg ) noexcept
{
    biocore::FastStepConfig fcfg {};
    fcfg.dt_ms = cfg.dt_ms;
    fcfg.fused_k = cfg.fused_k;
    fcfg.da_stdp_gate = 0u;
    fcfg.run_slow_stdp = 0u;
    fcfg.da_delta = 0.0f;
    return fcfg;
}

inline void build_stim_buffers( const GroupLayout& layout,
                                const bool include_input,
                                const double input_na,
                                const double bias_na,
                                std::vector<uint16_t>& stim_idx,
                                std::vector<float>& stim_cur )
{
    stim_idx.clear();
    stim_cur.clear();
    const std::size_t cap = ( include_input ? layout.input_neurons.size() : 0u ) +
                            ( ( bias_na != 0.0 ) ? layout.readout_neurons.size() : 0u );
    stim_idx.reserve( cap );
    stim_cur.reserve( cap );
    if ( include_input )
    {
        for ( const uint32_t n : layout.input_neurons )
        {
            stim_idx.push_back( static_cast<uint16_t>( n ) );
            stim_cur.push_back( static_cast<float>( input_na ) );
        }
    }
    if ( bias_na != 0.0 )
    {
        for ( const uint32_t n : layout.readout_neurons )
        {
            stim_idx.push_back( static_cast<uint16_t>( n ) );
            stim_cur.push_back( static_cast<float>( bias_na ) );
        }
    }
}

struct OuNoiseState
{
    std::vector<double> values {};
    double alpha { 0.0 };
    double innovation_scale { 0.0 };
};

struct TrialAsyncProfile
{
    std::vector<float> input_cur_na {};
    std::vector<uint32_t> onset_tick {};
};

inline OuNoiseState make_ou_noise_state( const ProbeConfig& cfg, const std::size_t n_readout )
{
    OuNoiseState ou {};
    ou.values.assign( n_readout, 0.0 );
    const double dt_upd_ms = static_cast<double>( cfg.noise_update_ticks ) * cfg.dt_ms;
    ou.alpha = std::exp( -dt_upd_ms / cfg.noise_tau_corr_ms );
    ou.innovation_scale = cfg.noise_sigma_na * std::sqrt( std::max( 0.0, 1.0 - ( ou.alpha * ou.alpha ) ) );
    return ou;
}

inline void advance_ou_noise( OuNoiseState& ou, uint64_t& noise_rng ) noexcept
{
    for ( double& val : ou.values )
    {
        val = ( ou.alpha * val ) + ( ou.innovation_scale * splitmix64_standard_normal( noise_rng ) );
    }
}

inline TrialAsyncProfile build_trial_async_profile( const GroupLayout& layout,
                                                    const ProbeConfig& cfg,
                                                    const double base_input_na,
                                                    uint64_t& async_rng )
{
    TrialAsyncProfile prof {};
    const std::size_t n_in = layout.input_neurons.size();
    prof.input_cur_na.resize( n_in );
    prof.onset_tick.resize( n_in );
    for ( std::size_t i = 0u; i < n_in; ++i )
    {
        const double mult = 1.0 + ( splitmix64_unit_signed( async_rng ) * cfg.async_current_spread );
        prof.input_cur_na[i] = static_cast<float>( std::max( 0.0, base_input_na * mult ) );
        const double delay_ms = splitmix64_unit_open01( async_rng ) * cfg.async_max_delay_ms;
        const double raw_ticks_f = delay_ms / cfg.dt_ms;
        if ( !( raw_ticks_f > 0.0 ) )
        {
            prof.onset_tick[i] = 0u;
            continue;
        }
        const double max_ticks_f = static_cast<double>( cfg.ticks_per_trial );
        if ( raw_ticks_f >= max_ticks_f )
        {
            prof.onset_tick[i] = cfg.ticks_per_trial;
            continue;
        }
        prof.onset_tick[i] = std::min( static_cast<uint32_t>( std::llround( raw_ticks_f ) ), cfg.ticks_per_trial );
    }
    return prof;
}

inline void build_dynamic_stim_buffers( const GroupLayout& layout,
                                        const bool include_input,
                                        const bool include_readout,
                                        const double bias_na,
                                        std::vector<uint16_t>& stim_idx,
                                        std::vector<float>& stim_cur )
{
    stim_idx.clear();
    stim_cur.clear();
    if ( include_input )
    {
        for ( const uint32_t n : layout.input_neurons )
        {
            stim_idx.push_back( static_cast<uint16_t>( n ) );
            stim_cur.push_back( 0.0f );
        }
    }
    if ( include_readout )
    {
        for ( const uint32_t n : layout.readout_neurons )
        {
            stim_idx.push_back( static_cast<uint16_t>( n ) );
            stim_cur.push_back( static_cast<float>( bias_na ) );
        }
    }
}

inline void apply_readout_noise_currents( const OuNoiseState& ou,
                                          const double bias_na,
                                          const std::size_t readout_offset,
                                          std::vector<float>& stim_cur ) noexcept
{
    for ( std::size_t i = 0u; i < ou.values.size(); ++i )
    {
        stim_cur[readout_offset + i] = static_cast<float>( bias_na + ou.values[i] );
    }
}

inline uint32_t next_async_onset_tick( const TrialAsyncProfile& prof,
                                       const uint32_t done,
                                       const uint32_t total_ticks ) noexcept
{
    uint32_t next_t = total_ticks;
    for ( const uint32_t onset : prof.onset_tick )
    {
        if ( onset > done && onset < next_t )
        {
            next_t = onset;
        }
    }
    return next_t;
}

inline void fill_active_input_currents( const TrialAsyncProfile& prof,
                                        const uint32_t done,
                                        std::vector<float>& stim_cur ) noexcept
{
    for ( std::size_t i = 0u; i < prof.input_cur_na.size(); ++i )
    {
        stim_cur[i] = ( done >= prof.onset_tick[i] ) ? prof.input_cur_na[i] : 0.0f;
    }
}

inline Status step_ou_pre_window( biocore::CpuNeonFp64Backend& backend,
                                  const GroupLayout& layout,
                                  const ProbeConfig& cfg,
                                  const double bias_na,
                                  biocore::FastStepConfig& fcfg,
                                  OuNoiseState& ou,
                                  uint64_t& noise_rng,
                                  uint64_t* const out_readout_spikes = nullptr )
{
    if ( !cfg.noise_enabled || cfg.noise_pre_ticks == 0u )
    {
        return {};
    }
    if ( cfg.noise_update_ticks == 0u )
    {
        return make_status( Errc::Invalid, "learnability_probe_invalid_noise_update_ticks" );
    }
    std::vector<uint16_t> pre_idx;
    std::vector<float> pre_cur;
    build_dynamic_stim_buffers( layout, false, true, bias_na, pre_idx, pre_cur );
    const biocore::SensorySpikeBatch pre_batch {
        pre_idx.empty() ? nullptr : pre_idx.data(),
        pre_idx.size(),
        pre_cur.empty() ? nullptr : pre_cur.data(),
        pre_cur.size()
    };
    uint32_t done = 0u;
    while ( done < cfg.noise_pre_ticks )
    {
        if ( ( done % cfg.noise_update_ticks ) == 0u )
        {
            advance_ou_noise( ou, noise_rng );
            apply_readout_noise_currents( ou, bias_na, 0u, pre_cur );
        }
        const uint32_t rem_ou = cfg.noise_update_ticks - ( done % cfg.noise_update_ticks );
        const uint32_t step_k = std::min( cfg.fused_k, std::min( rem_ou, cfg.noise_pre_ticks - done ) );
        fcfg.fused_k = step_k;
        biocore::FastStepMetrics metrics {};
        const Status st = backend.step_fused( fcfg, pre_batch, -1, -1, metrics );
        if ( !st.ok() )
        {
            return st;
        }
        if ( out_readout_spikes != nullptr )
        {
            *out_readout_spikes += count_group_spikes_in_window( backend, layout.readout_neurons, step_k );
        }
        done += step_k;
    }
    return {};
}

inline uint32_t compute_dynamic_step_k( const ProbeConfig& cfg,
                                        const bool has_async,
                                        const TrialAsyncProfile* const async_prof,
                                        const uint32_t done ) noexcept
{
    uint32_t limit = cfg.ticks_per_trial - done;
    if ( cfg.noise_enabled )
    {
        limit = std::min( limit, cfg.noise_update_ticks - ( done % cfg.noise_update_ticks ) );
    }
    if ( has_async )
    {
        limit = std::min( limit, next_async_onset_tick( *async_prof, done, cfg.ticks_per_trial ) - done );
    }
    return std::min( cfg.fused_k, limit );
}

inline Status step_dynamic_meas_window( biocore::CpuNeonFp64Backend& backend,
                                        const GroupLayout& layout,
                                        const ProbeConfig& cfg,
                                        const bool include_input,
                                        const double base_input_na,
                                        const double bias_na,
                                        const TrialAsyncProfile* const async_prof,
                                        OuNoiseState* const ou,
                                        uint64_t* const noise_rng,
                                        biocore::FastStepConfig& fcfg,
                                        TrialSpikes& out_spikes )
{
    if ( cfg.noise_enabled && cfg.noise_update_ticks == 0u )
    {
        return make_status( Errc::Invalid, "learnability_probe_invalid_noise_update_ticks" );
    }
    const bool has_async = include_input && ( async_prof != nullptr );
    const bool has_noise = cfg.noise_enabled && ( ou != nullptr ) && ( noise_rng != nullptr );
    const bool include_readout = ( bias_na != 0.0 ) || cfg.noise_enabled;
    const std::size_t readout_offset = include_input ? layout.input_neurons.size() : 0u;
    std::vector<uint16_t> stim_idx;
    std::vector<float> stim_cur;
    build_dynamic_stim_buffers( layout, include_input, include_readout, bias_na, stim_idx, stim_cur );
    if ( include_input && !has_async )
    {
        std::fill_n( stim_cur.begin(), layout.input_neurons.size(), static_cast<float>( base_input_na ) );
    }
    const biocore::SensorySpikeBatch meas_batch {
        stim_idx.empty() ? nullptr : stim_idx.data(),
        stim_idx.size(),
        stim_cur.empty() ? nullptr : stim_cur.data(),
        stim_cur.size()
    };
    out_spikes = TrialSpikes {};
    uint32_t done = 0u;
    while ( done < cfg.ticks_per_trial )
    {
        if ( has_noise && ( done % cfg.noise_update_ticks ) == 0u )
        {
            advance_ou_noise( *ou, *noise_rng );
            apply_readout_noise_currents( *ou, bias_na, readout_offset, stim_cur );
        }
        if ( has_async )
        {
            fill_active_input_currents( *async_prof, done, stim_cur );
        }
        const uint32_t step_k = compute_dynamic_step_k( cfg, has_async, async_prof, done );
        fcfg.fused_k = step_k;
        biocore::FastStepMetrics metrics {};
        const Status st = backend.step_fused( fcfg, meas_batch, -1, -1, metrics );
        if ( !st.ok() )
        {
            return st;
        }
        out_spikes.readout += count_group_spikes_in_window( backend, layout.readout_neurons, step_k );
        out_spikes.input += count_group_spikes_in_window( backend, layout.input_neurons, step_k );
        done += step_k;
    }
    return {};
}

inline Status prepare_warmed_backend( const std::vector<uint8_t>& gen0_bytes,
                                      const GroupLayout& layout,
                                      const ProbeConfig& cfg,
                                      const double weight,
                                      const double bias_na,
                                      biocore::CpuNeonFp64Backend& backend )
{
    const Status imp = backend.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() );
    if ( !imp.ok() )
    {
        return imp;
    }
    const Status tau_st = backend.set_synaptic_decay_tau_ms( cfg.tau_syn_ms );
    if ( !tau_st.ok() )
    {
        return tau_st;
    }
    if ( cfg.axial_conductance != kDefaultAxialConductance )
    {
        const Status gax_st = backend.set_axial_conductance( cfg.axial_conductance );
        if ( !gax_st.ok() )
        {
            return gax_st;
        }
    }
    for ( const uint32_t syn_idx : layout.target_exc_synapses )
    {
        backend.debug_set_synapse_weight_raw( syn_idx, weight );
    }
    if ( cfg.warmup_ticks == 0u )
    {
        return {};
    }
    std::vector<uint16_t> bias_idx;
    std::vector<float> bias_cur;
    build_stim_buffers( layout, false, 0.0, bias_na, bias_idx, bias_cur );
    const biocore::SensorySpikeBatch warmup_batch {
        bias_idx.empty() ? nullptr : bias_idx.data(),
        bias_idx.size(),
        bias_cur.empty() ? nullptr : bias_cur.data(),
        bias_cur.size()
    };
    biocore::FastStepConfig fcfg = make_readonly_step_config( cfg );
    TrialSpikes ignored {};
    return step_ticks_window(
        backend, warmup_batch, fcfg, cfg.fused_k, cfg.warmup_ticks,
        layout, false, ignored );
}

inline Status run_single_readout_trial( const std::vector<uint8_t>& gen0_bytes,
                                        const GroupLayout& layout,
                                        const ProbeConfig& cfg,
                                        const double weight,
                                        const double input_na,
                                        const double bias_na,
                                        uint64_t& out_spikes,
                                        uint64_t& out_input_spikes )
{
    biocore::CpuNeonFp64Backend backend;
    const Status wst = prepare_warmed_backend( gen0_bytes, layout, cfg, weight, bias_na, backend );
    if ( !wst.ok() )
    {
        return wst;
    }
    std::vector<uint16_t> stim_idx;
    std::vector<float> stim_cur;
    build_stim_buffers( layout, input_na != 0.0, input_na, bias_na, stim_idx, stim_cur );
    const biocore::SensorySpikeBatch meas_batch {
        stim_idx.empty() ? nullptr : stim_idx.data(),
        stim_idx.size(),
        stim_cur.empty() ? nullptr : stim_cur.data(),
        stim_cur.size()
    };
    biocore::FastStepConfig fcfg = make_readonly_step_config( cfg );
    TrialSpikes total {};
    const Status mst = step_ticks_window(
        backend, meas_batch, fcfg, cfg.fused_k, cfg.ticks_per_trial,
        layout, true, total );
    if ( !mst.ok() )
    {
        return mst;
    }
    out_spikes = total.readout;
    out_input_spikes = total.input;
    return {};
}

inline Status run_one_weight_trial( biocore::CpuNeonFp64Backend& backend,
                                    const biocore::CpuRollbackState& warmed_snap,
                                    const GroupLayout& layout,
                                    const ProbeConfig& cfg,
                                    const double bias_na,
                                    const double base_cur_na,
                                    const bool use_dynamic,
                                    const std::vector<uint16_t>& stim_idx,
                                    std::vector<float>& stim_cur,
                                    biocore::FastStepConfig& fcfg,
                                    OuNoiseState& ou,
                                    uint64_t& async_rng,
                                    uint64_t& noise_rng,
                                    TrialSpikes& out_sp )
{
    const Status rst = backend.restore_rollback_state( warmed_snap );
    if ( !rst.ok() )
    {
        return rst;
    }
    if ( !use_dynamic )
    {
        std::fill_n( stim_cur.begin(), layout.input_neurons.size(), static_cast<float>( base_cur_na ) );
        const biocore::SensorySpikeBatch meas_batch {
            stim_idx.empty() ? nullptr : stim_idx.data(),
            stim_idx.size(),
            stim_cur.empty() ? nullptr : stim_cur.data(),
            stim_cur.size()
        };
        return step_ticks_window(
            backend, meas_batch, fcfg, cfg.fused_k, cfg.ticks_per_trial,
            layout, true, out_sp );
    }
    if ( cfg.noise_enabled )
    {
        std::fill( ou.values.begin(), ou.values.end(), 0.0 );
        const Status pst = step_ou_pre_window( backend, layout, cfg, bias_na, fcfg, ou, noise_rng );
        if ( !pst.ok() )
        {
            return pst;
        }
    }
    const TrialAsyncProfile prof =
        cfg.async_input_enabled ? build_trial_async_profile( layout, cfg, base_cur_na, async_rng )
                                : TrialAsyncProfile {};
    return step_dynamic_meas_window(
        backend, layout, cfg, true, base_cur_na, bias_na,
        cfg.async_input_enabled ? &prof : nullptr,
        cfg.noise_enabled ? &ou : nullptr,
        cfg.noise_enabled ? &noise_rng : nullptr,
        fcfg, out_sp );
}

inline Status measure_weight_point( const std::vector<uint8_t>& gen0_bytes,
                                    const GroupLayout& layout,
                                    const ProbeConfig& cfg,
                                    const double weight,
                                    const double bias_na,
                                    SampleStats& out_stats,
                                    SampleStats& out_input_stats )
{
    // Warmup depends only on (gen0, weight, bias_na, warmup_ticks) with da_stdp_gate=0 and zero input.
    // Capture the exact post-warmup state once and restore it before each trial (bit-exact speedup).
    biocore::CpuNeonFp64Backend backend;
    const Status wst = prepare_warmed_backend( gen0_bytes, layout, cfg, weight, bias_na, backend );
    if ( !wst.ok() )
    {
        return wst;
    }
    biocore::CpuRollbackState warmed_snap {};
    const Status ist = backend.init_rollback_state( warmed_snap );
    if ( !ist.ok() )
    {
        return ist;
    }
    backend.capture_rollback_state( warmed_snap );

    std::vector<uint16_t> stim_idx;
    std::vector<float> stim_cur;
    build_stim_buffers( layout, true, 0.0, bias_na, stim_idx, stim_cur );
    biocore::FastStepConfig fcfg = make_readonly_step_config( cfg );
    std::vector<double> counts;
    std::vector<double> in_counts;
    counts.reserve( cfg.trials );
    in_counts.reserve( cfg.trials );
    const bool use_dynamic = cfg.async_input_enabled || cfg.noise_enabled;
    uint64_t rng = cfg.rng_seed;
    uint64_t async_rng = cfg.async_seed;
    uint64_t noise_rng = cfg.noise_seed;
    OuNoiseState ou = cfg.noise_enabled ? make_ou_noise_state( cfg, layout.readout_neurons.size() ) : OuNoiseState {};
    for ( uint32_t tr = 0u; tr < cfg.trials; ++tr )
    {
        const double jitter = splitmix64_unit_signed( rng ) * cfg.jitter_frac;
        const double base_cur_na = std::max( 0.0, cfg.input_current_na * ( 1.0 + jitter ) );
        TrialSpikes sp {};
        const Status tst = run_one_weight_trial(
            backend, warmed_snap, layout, cfg, bias_na, base_cur_na, use_dynamic,
            stim_idx, stim_cur, fcfg, ou, async_rng, noise_rng, sp );
        if ( !tst.ok() )
        {
            return tst;
        }
        counts.push_back( static_cast<double>( sp.readout ) );
        in_counts.push_back( static_cast<double>( sp.input ) );
    }
    out_stats = compute_sample_stats( counts );
    out_input_stats = compute_sample_stats( in_counts );
    return {};
}

inline Status run_p1_probe( const std::vector<uint8_t>& gen0_bytes,
                            const GroupLayout& layout,
                            const ProbeConfig& cfg,
                            const double bias_na,
                            P1Report& out )
{
    P1Report rep {};
    for ( std::size_t i = 0u; i < kP1Weights.size(); ++i )
    {
        rep.points[i].weight = kP1Weights[i];
        const Status st =
            measure_weight_point( gen0_bytes, layout, cfg, kP1Weights[i], bias_na, rep.points[i].stats, rep.points[i].input_stats );
        if ( !st.ok() )
        {
            return st;
        }
    }
    rep.strictly_monotonic = true;
    rep.non_decreasing = true;
    for ( std::size_t i = 0u; i + 1u < rep.points.size(); ++i )
    {
        if ( rep.points[i + 1u].stats.mean <= rep.points[i].stats.mean )
        {
            rep.strictly_monotonic = false;
        }
        if ( rep.points[i + 1u].stats.mean < rep.points[i].stats.mean )
        {
            rep.non_decreasing = false;
        }
    }
    rep.pass = rep.strictly_monotonic;
    out = rep;
    return {};
}

inline Status run_p2_probe( const std::vector<uint8_t>& gen0_bytes,
                            const GroupLayout& layout,
                            const ProbeConfig& cfg,
                            const double bias_na,
                            P2Report& out )
{
    P2Report rep {};
    rep.bias_na = bias_na;
    const Status st0 = measure_weight_point( gen0_bytes, layout, cfg, 0.45, bias_na, rep.stats_045, rep.input_stats_045 );
    if ( !st0.ok() )
    {
        return st0;
    }
    const Status st1 = measure_weight_point( gen0_bytes, layout, cfg, 0.49, bias_na, rep.stats_049, rep.input_stats_049 );
    if ( !st1.ok() )
    {
        return st1;
    }
    rep.mean_increased = ( rep.stats_049.mean > rep.stats_045.mean );
    rep.ci_disjoint = ( rep.stats_045.ci95_high < rep.stats_049.ci95_low ) ||
                      ( rep.stats_049.ci95_high < rep.stats_045.ci95_low );
    rep.pass = rep.ci_disjoint && rep.mean_increased;
    out = rep;
    return {};
}

inline Status measure_p3_silence_check( const std::vector<uint8_t>& gen0_bytes,
                                        const GroupLayout& layout,
                                        const ProbeConfig& cfg,
                                        const double bias_na,
                                        uint64_t& out_spikes,
                                        uint64_t& out_in_spikes,
                                        uint64_t& out_pre_window_spikes )
{
    if ( !cfg.noise_enabled )
    {
        const Status st = run_single_readout_trial(
            gen0_bytes, layout, cfg, 0.45, 0.0, bias_na, out_spikes, out_in_spikes );
        if ( st.ok() )
        {
            out_pre_window_spikes = 0uLL;
        }
        return st;
    }
    biocore::CpuNeonFp64Backend backend;
    const Status wst = prepare_warmed_backend( gen0_bytes, layout, cfg, 0.45, bias_na, backend );
    if ( !wst.ok() )
    {
        return wst;
    }
    biocore::CpuRollbackState warmed_snap {};
    const Status ist = backend.init_rollback_state( warmed_snap );
    if ( !ist.ok() )
    {
        return ist;
    }
    backend.capture_rollback_state( warmed_snap );
    biocore::FastStepConfig fcfg = make_readonly_step_config( cfg );
    OuNoiseState ou = make_ou_noise_state( cfg, layout.readout_neurons.size() );
    uint64_t noise_rng = cfg.noise_seed;
    uint64_t total_ro = 0uLL;
    uint64_t total_in = 0uLL;
    uint64_t total_pre = 0uLL;
    for ( uint32_t tr = 0u; tr < cfg.trials; ++tr )
    {
        const Status rst = backend.restore_rollback_state( warmed_snap );
        if ( !rst.ok() )
        {
            return rst;
        }
        std::fill( ou.values.begin(), ou.values.end(), 0.0 );
        const Status pst = step_ou_pre_window(
            backend, layout, cfg, bias_na, fcfg, ou, noise_rng, &total_pre );
        if ( !pst.ok() )
        {
            return pst;
        }
        TrialSpikes sp {};
        const Status mst = step_dynamic_meas_window(
            backend, layout, cfg, false, 0.0, bias_na, nullptr, &ou, &noise_rng, fcfg, sp );
        if ( !mst.ok() )
        {
            return mst;
        }
        total_ro += sp.readout;
        total_in += sp.input;
    }
    out_spikes = total_ro;
    out_in_spikes = total_in;
    out_pre_window_spikes = total_pre;
    return {};
}

inline Status run_p3_probe( const std::vector<uint8_t>& gen0_bytes,
                            const GroupLayout& layout,
                            const ProbeConfig& cfg,
                            P3Report& out )
{
    P3Report rep {};
    rep.sweep.reserve( kP3BiasGridNa.size() );
    for ( const double bias_na : kP3BiasGridNa )
    {
        P3BiasPoint pt {};
        pt.bias_na = bias_na;
        pt.informational_only = ( bias_na >= kP3MaxPassingBiasNa );
        const Status st_no = measure_p3_silence_check(
            gen0_bytes,
            layout,
            cfg,
            bias_na,
            pt.no_stim_spikes,
            pt.no_stim_input_spikes,
            pt.no_stim_pre_window_spikes );
        if ( !st_no.ok() )
        {
            return st_no;
        }
        pt.silent_without_stim = ( pt.no_stim_spikes == 0uLL );
        const Status st_p1 = run_p1_probe( gen0_bytes, layout, cfg, bias_na, pt.p1 );
        if ( !st_p1.ok() )
        {
            return st_p1;
        }
        const Status st_p2 = run_p2_probe( gen0_bytes, layout, cfg, bias_na, pt.p2 );
        if ( !st_p2.ok() )
        {
            return st_p2;
        }
        if ( !pt.informational_only && pt.silent_without_stim && pt.p2.pass && !rep.pass )
        {
            rep.pass = true;
            rep.best_bias_na = bias_na;
            rep.best_p2 = pt.p2;
        }
        if ( !pt.informational_only && pt.silent_without_stim && pt.p1.pass && pt.p2.pass &&
             !rep.all_criteria_pass )
        {
            rep.all_criteria_pass = true;
            rep.best_all_criteria_bias_na = bias_na;
            rep.best_all_criteria_p2 = pt.p2;
        }
        rep.sweep.push_back( pt );
    }
    out = std::move( rep );
    return {};
}

inline bool check_direct_bg_arbiter_sanity() noexcept
{
    biocore::BgState s0 {};
    biocore::BgState s1 {};
    const std::array<double, biocore::kBgChannelCount> e0 = { 1.0, 0.0, 0.0, 0.0, 0.0 };
    const std::array<double, biocore::kBgChannelCount> e1 = { 0.0, 1.0, 0.0, 0.0, 0.0 };
    for ( int i = 0; i < 12; ++i )
    {
        biocore::bg_update_eligible( s0, e0, 0.5 );
        biocore::bg_update_eligible( s1, e1, 0.5 );
    }
    return ( biocore::select_action( s0 ) == core::BgActionDirective::kChannel0 ) &&
           ( biocore::select_action( s1 ) == core::BgActionDirective::kChannel1 );
}

inline Status eval_p4_without_updates( const biocore::BgState& st,
                                       const uint32_t trials,
                                       const core::BgActionDirective expected_action,
                                       P4SituationStats& out ) noexcept
{
    P4SituationStats res {};
    res.trials = trials;
    std::array<uint32_t, kBgActionDirectiveCount> action_counts {};
    for ( uint32_t tr = 0u; tr < trials; ++tr )
    {
        const core::BgActionDirective act = biocore::select_action( st );
        if ( act == expected_action )
        {
            ++res.hits;
        }
        const std::size_t act_idx = static_cast<std::size_t>( act );
        if ( act_idx >= action_counts.size() )
        {
            return make_status( Errc::Invalid, "learnability_probe_p4_action_out_of_range" );
        }
        ++action_counts[act_idx];
    }
    res.rate = ( res.trials > 0u ) ? ( static_cast<double>( res.hits ) / static_cast<double>( res.trials ) ) : 0.0;
    compute_wilson_95( res.hits, res.trials, res.wilson_low, res.wilson_high );
    const std::array<uint32_t, kBgActionDirectiveCount>::const_iterator best_it =
        std::max_element( action_counts.cbegin(), action_counts.cend() );
    res.mode_action = static_cast<core::BgActionDirective>( best_it - action_counts.cbegin() );
    out = res;
    return {};
}

inline Status run_p4_probe( const std::vector<uint8_t>& /*gen0_bytes*/,
                            const ProbeConfig& cfg,
                            P4Report& out )
{
    biocore::BgState st {};
    biocore::SbfTimingState sbf {};
    const biocore::BgArbiterConfig acfg {};
    biocore::BgArbiterStepResult last_res {};

    // 500 alternating updates via bg_cognitive_arbiter_step rewarding the correct channel.
    // Do NOT hint the situation via speech_inhibit, task_switch_requested, acc_conflict, or pace_curiosity_drive.
    for ( uint32_t u = 0u; u < kP4UpdateCount; ++u )
    {
        biocore::BgArbiterInput in {};
        in.dt_ms = cfg.dt_ms;
        in.rpe = kP4UpdateRpe;
        in.acc_conflict = 0.0;
        in.pace_curiosity_drive = 0.0;
        in.speech_inhibit = false;
        in.task_switch_requested = false;
        const std::size_t target_ch = ( ( u % 2u ) == 0u ) ? biocore::kBgChPbwmWm : biocore::kBgChAttentionShift;
        in.eligibility[target_ch] = 1.0;

        const Status step_st = biocore::bg_cognitive_arbiter_step( acfg, in, st, sbf, last_res );
        if ( !step_st.ok() )
        {
            return step_st;
        }
    }

    P4Report rep {};
    rep.updates_performed = kP4UpdateCount;
    rep.final_go0 = st.go[biocore::kBgChPbwmWm];
    rep.final_go1 = st.go[biocore::kBgChAttentionShift];
    rep.final_gpi0 = st.gpi[biocore::kBgChPbwmWm];
    rep.final_gpi1 = st.gpi[biocore::kBgChAttentionShift];
    rep.final_stn_brake_fired = last_res.stn_brake_fired;

    // Evaluation strictly without further updates, separately per situation.
    const Status es0 = eval_p4_without_updates( st, cfg.trials, core::BgActionDirective::kChannel0, rep.sit0 );
    if ( !es0.ok() )
    {
        return es0;
    }
    const Status es1 = eval_p4_without_updates( st, cfg.trials, core::BgActionDirective::kChannel1, rep.sit1 );
    if ( !es1.ok() )
    {
        return es1;
    }
    rep.direct_arbiter_sanity_ok = check_direct_bg_arbiter_sanity();
    rep.pass = ( rep.sit0.rate >= kP4PassThreshold ) && ( rep.sit1.rate >= kP4PassThreshold );
    out = rep;
    return {};
}

inline Status step_all_network_window( biocore::CpuNeonFp64Backend& backend,
                                       const biocore::SensorySpikeBatch& batch,
                                       biocore::FastStepConfig& fcfg,
                                       const uint32_t fused_k,
                                       const uint32_t total_ticks,
                                       const uint32_t tail_ticks,
                                       const std::vector<uint32_t>& all_neurons,
                                       uint64_t& out_total_spikes,
                                       uint64_t& out_tail_spikes,
                                       double& out_peak_rate_hz,
                                       uint32_t& out_flags,
                                       double& out_max_abs_vm )
{
    if ( fused_k == 0u )
    {
        return make_status( Errc::Invalid, "learnability_probe_invalid_fused_k" );
    }
    out_total_spikes = 0uLL;
    out_tail_spikes = 0uLL;
    out_peak_rate_hz = 0.0;
    const uint32_t tail_start = ( total_ticks > tail_ticks ) ? ( total_ticks - tail_ticks ) : 0u;
    uint32_t done = 0u;
    while ( done < total_ticks )
    {
        const uint32_t limit =
            ( done < tail_start ) ? std::min( total_ticks - done, tail_start - done ) : ( total_ticks - done );
        const uint32_t step_k = std::min( fused_k, limit );
        fcfg.fused_k = step_k;
        biocore::FastStepMetrics metrics {};
        const Status st = backend.step_fused( fcfg, batch, -1, -1, metrics );
        if ( !st.ok() )
        {
            return st;
        }
        const uint64_t step_spikes = count_group_spikes_in_window( backend, all_neurons, step_k );
        out_total_spikes += step_spikes;
        if ( done + step_k > tail_start )
        {
            out_tail_spikes += step_spikes;
        }
        const double window_sec = static_cast<double>( step_k ) * fcfg.dt_ms * 1e-3;
        const double rate_hz =
            ( !all_neurons.empty() && window_sec > 0.0 )
                ? ( static_cast<double>( step_spikes ) / ( static_cast<double>( all_neurons.size() ) * window_sec ) )
                : 0.0;
        if ( rate_hz > out_peak_rate_hz )
        {
            out_peak_rate_hz = rate_hz;
        }
        const biocore::BioInvariantTelemetry& tel = backend.last_invariant_telemetry();
        out_flags |= tel.flags;
        if ( !std::isfinite( tel.max_abs_vm ) || tel.max_abs_vm > out_max_abs_vm )
        {
            out_max_abs_vm = tel.max_abs_vm;
        }
        done += step_k;
    }
    return {};
}

inline Status run_runaway_regime( const std::vector<uint8_t>& gen0_bytes,
                                  const GroupLayout& layout,
                                  const ProbeConfig& cfg,
                                  const double bias_na,
                                  const double weight,
                                  const std::vector<uint32_t>& all_neurons,
                                  RunawayRegimeReport& out )
{
    biocore::CpuNeonFp64Backend backend;
    const Status wst = prepare_warmed_backend( gen0_bytes, layout, cfg, weight, bias_na, backend );
    if ( !wst.ok() )
    {
        return wst;
    }
    std::vector<uint16_t> stim_idx;
    std::vector<float> stim_cur;
    build_stim_buffers( layout, true, cfg.input_current_na, bias_na, stim_idx, stim_cur );
    const biocore::SensorySpikeBatch stim_batch {
        stim_idx.empty() ? nullptr : stim_idx.data(),
        stim_idx.size(),
        stim_cur.empty() ? nullptr : stim_cur.data(),
        stim_cur.size()
    };
    std::vector<uint16_t> post_idx;
    std::vector<float> post_cur;
    build_stim_buffers( layout, false, 0.0, bias_na, post_idx, post_cur );
    const biocore::SensorySpikeBatch post_batch {
        post_idx.empty() ? nullptr : post_idx.data(),
        post_idx.size(),
        post_cur.empty() ? nullptr : post_cur.data(),
        post_cur.size()
    };
    biocore::FastStepConfig fcfg = make_readonly_step_config( cfg );

    RunawayRegimeReport rep {};
    rep.bias_na = bias_na;
    rep.weight = weight;
    rep.stim_ticks = cfg.ticks_per_trial;
    rep.post_stim_ticks = kRunawayPostStimTicks;
    rep.tail_ticks = kRunawayTailTicks;

    uint64_t ignored_tail = 0uLL;
    const Status st1 = step_all_network_window(
        backend, stim_batch, fcfg, cfg.fused_k, rep.stim_ticks, 0u, all_neurons,
        rep.stim_spikes, ignored_tail, rep.peak_rate_hz_stim, rep.invariant_flags, rep.max_abs_vm_mv );
    if ( !st1.ok() )
    {
        return st1;
    }
    const Status st2 = step_all_network_window(
        backend, post_batch, fcfg, cfg.fused_k, rep.post_stim_ticks, rep.tail_ticks, all_neurons,
        rep.post_spikes, rep.tail_spikes, rep.peak_rate_hz_post, rep.invariant_flags, rep.max_abs_vm_mv );
    if ( !st2.ok() )
    {
        return st2;
    }
    rep.runaway = ( rep.invariant_flags != 0u ) ||
                  ( rep.tail_spikes > 0uLL ) ||
                  !std::isfinite( rep.max_abs_vm_mv );
    out = rep;
    return {};
}

inline Status run_runaway_check( const std::vector<uint8_t>& gen0_bytes,
                                 const GroupLayout& layout,
                                 const ProbeConfig& cfg,
                                 const uint16_t active_neurons,
                                 RunawayCheckReport& out )
{
    std::vector<uint32_t> all_neurons;
    all_neurons.reserve( active_neurons );
    for ( uint16_t n = 0u; n < active_neurons; ++n )
    {
        all_neurons.push_back( n );
    }
    RunawayCheckReport rep {};
    rep.tau_syn_ms = cfg.tau_syn_ms;
    rep.charge_scale_factor =
        ( cfg.tau_syn_ms == 0.0 ) ? 1.0 : ( 1.0 / -std::expm1( -cfg.dt_ms / cfg.tau_syn_ms ) );
    rep.regimes.reserve( kRunawayBiasGridNa.size() * 2u );
    const std::array<double, 2> weights = { kP1Weights[1], kP1Weights[4] };
    for ( const double bias_na : kRunawayBiasGridNa )
    {
        for ( const double weight : weights )
        {
            RunawayRegimeReport reg {};
            const Status st = run_runaway_regime( gen0_bytes, layout, cfg, bias_na, weight, all_neurons, reg );
            if ( !st.ok() )
            {
                return st;
            }
            rep.any_runaway = rep.any_runaway || reg.runaway;
            rep.regimes.push_back( reg );
        }
    }
    rep.default_weight = rep.regimes[0];
    rep.high_weight = rep.regimes[1];
    out = std::move( rep );
    return {};
}

inline bool p1_has_degenerate_ci( const P1Report& p1 ) noexcept
{
    return std::any_of( p1.points.begin(), p1.points.end(), []( const P1WeightPoint& pt ) noexcept {
        return pt.stats.stddev == 0.0;
    } );
}

inline bool p2_has_degenerate_ci( const P2Report& p2 ) noexcept
{
    return ( p2.stats_045.stddev == 0.0 ) || ( p2.stats_049.stddev == 0.0 );
}

inline Status validate_probe_config( const ProbeConfig& cfg ) noexcept
{
    const bool core_ok = ( cfg.trials > 0u ) && ( cfg.ticks_per_trial > 0u ) && ( cfg.fused_k > 0u ) &&
                         std::isfinite( cfg.dt_ms ) && ( cfg.dt_ms > 0.0 ) &&
                         std::isfinite( cfg.input_current_na ) && ( cfg.input_current_na > 0.0 ) &&
                         std::isfinite( cfg.jitter_frac ) && ( cfg.jitter_frac >= 0.0 ) &&
                         std::isfinite( cfg.p2_bias_na ) &&
                         std::isfinite( cfg.tau_syn_ms ) && ( cfg.tau_syn_ms >= 0.0 );
    const bool mode_ok = std::isfinite( cfg.axial_conductance ) && ( cfg.axial_conductance > 0.0 ) &&
                         std::isfinite( cfg.async_current_spread ) && ( cfg.async_current_spread >= 0.0 ) &&
                         ( cfg.async_current_spread < 1.0 ) &&
                         std::isfinite( cfg.async_max_delay_ms ) && ( cfg.async_max_delay_ms >= 0.0 );
    const bool noise_ok = !cfg.noise_enabled ||
                          ( std::isfinite( cfg.noise_sigma_na ) && ( cfg.noise_sigma_na >= 0.0 ) &&
                            std::isfinite( cfg.noise_tau_corr_ms ) && ( cfg.noise_tau_corr_ms > 0.0 ) &&
                            ( cfg.noise_update_ticks > 0u ) );
    if ( !core_ok || !mode_ok || !noise_ok )
    {
        return make_status( Errc::Invalid, "learnability_probe_invalid_cfg" );
    }
    return {};
}

inline Status run_extra_seed_repeats( const std::vector<uint8_t>& gen0_bytes,
                                      const GroupLayout& layout,
                                      const ProbeConfig& cfg,
                                      std::vector<ExtraSeedRun>& out )
{
    std::vector<ExtraSeedRun> runs;
    runs.reserve( cfg.extra_seeds.size() );
    for ( const uint64_t seed : cfg.extra_seeds )
    {
        uint64_t rng_state = seed ^ kExtraRngSeedSalt;
        const uint64_t derived_rng = splitmix64_next( rng_state );
        uint64_t async_state = seed ^ kExtraAsyncSeedSalt;
        const uint64_t derived_async = splitmix64_next( async_state );
        ProbeConfig scfg = cfg;
        scfg.rng_seed = derived_rng;
        scfg.noise_seed = seed;
        scfg.async_seed = derived_async;
        scfg.extra_seeds.clear();
        ExtraSeedRun run {};
        run.seed = seed;
        run.rng_seed = derived_rng;
        run.async_seed = derived_async;
        run.noise_seed = seed;
        const Status s1 = run_p1_probe( gen0_bytes, layout, scfg, cfg.p2_bias_na, run.p1 );
        if ( !s1.ok() )
        {
            return s1;
        }
        const Status s2 = run_p2_probe( gen0_bytes, layout, scfg, cfg.p2_bias_na, run.p2 );
        if ( !s2.ok() )
        {
            return s2;
        }
        runs.push_back( std::move( run ) );
    }
    out = std::move( runs );
    return {};
}

inline Status run_full_learnability_probe( const std::vector<uint8_t>& gen0_bytes,
                                           const ProbeConfig& cfg,
                                           ProbeReport& out )
{
    const Status vst = validate_probe_config( cfg );
    if ( !vst.ok() )
    {
        return vst;
    }
    biocore::CpuNeonFp64Backend inspect_be;
    const Status imp = inspect_be.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() );
    if ( !imp.ok() )
    {
        return imp;
    }
    const GroupLayout layout = build_canonical_group_layout(
        inspect_be.active_neurons(), inspect_be.active_synapses() );
    if ( layout.input_neurons.empty() || layout.readout_neurons.empty() || layout.target_exc_synapses.empty() )
    {
        return make_status( Errc::Invalid, "learnability_probe_empty_groups" );
    }
    ProbeReport rep {};
    rep.active_neurons = inspect_be.active_neurons();
    rep.active_synapses = inspect_be.active_synapses();
    rep.target_exc_synapses = static_cast<uint32_t>( layout.target_exc_synapses.size() );

    const Status s1 = run_p1_probe( gen0_bytes, layout, cfg, cfg.p2_bias_na, rep.p1 );
    if ( !s1.ok() )
    {
        return s1;
    }
    const Status s2 = run_p2_probe( gen0_bytes, layout, cfg, cfg.p2_bias_na, rep.p2 );
    if ( !s2.ok() )
    {
        return s2;
    }
    if ( !cfg.skip_p3 )
    {
        const Status s3 = run_p3_probe( gen0_bytes, layout, cfg, rep.p3 );
        if ( !s3.ok() )
        {
            return s3;
        }
    }
    if ( !cfg.skip_p4 )
    {
        const Status s4 = run_p4_probe( gen0_bytes, cfg, rep.p4 );
        if ( !s4.ok() )
        {
            return s4;
        }
    }
    const Status se = run_extra_seed_repeats( gen0_bytes, layout, cfg, rep.extra_seed_runs );
    if ( !se.ok() )
    {
        return se;
    }
    const Status sr = run_runaway_check( gen0_bytes, layout, cfg, rep.active_neurons, rep.runaway );
    if ( !sr.ok() )
    {
        return sr;
    }
    out = std::move( rep );
    return {};
}

inline std::string format_seed_hex( const uint64_t seed )
{
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setfill( '0' ) << std::setw( 16 ) << seed;
    return oss.str();
}

inline constexpr std::array<uint32_t, 64> kSha256K = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline constexpr std::array<uint32_t, 8> kSha256InitH = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

inline uint32_t sha256_rotr( const uint32_t x, const uint32_t n ) noexcept
{
    return ( x >> n ) | ( x << ( 32u - n ) );
}

inline void sha256_expand_schedule( const uint8_t* const block,
                                    std::array<uint32_t, 64>& w ) noexcept
{
    for ( std::size_t i = 0u; i < 16u; ++i )
    {
        const std::size_t off = i * 4u;
        w[i] = ( static_cast<uint32_t>( block[off] ) << 24u ) |
               ( static_cast<uint32_t>( block[off + 1u] ) << 16u ) |
               ( static_cast<uint32_t>( block[off + 2u] ) << 8u ) |
               static_cast<uint32_t>( block[off + 3u] );
    }
    for ( std::size_t i = 16u; i < 64u; ++i )
    {
        const uint32_t s0 = sha256_rotr( w[i - 15u], 7u ) ^ sha256_rotr( w[i - 15u], 18u ) ^ ( w[i - 15u] >> 3u );
        const uint32_t s1 = sha256_rotr( w[i - 2u], 17u ) ^ sha256_rotr( w[i - 2u], 19u ) ^ ( w[i - 2u] >> 10u );
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
}

inline void sha256_compress( std::array<uint32_t, 8>& h, const uint8_t* const block ) noexcept
{
    std::array<uint32_t, 64> w {};
    sha256_expand_schedule( block, w );
    uint32_t a = h[0];
    uint32_t b = h[1];
    uint32_t c = h[2];
    uint32_t d = h[3];
    uint32_t e = h[4];
    uint32_t f = h[5];
    uint32_t g = h[6];
    uint32_t hh = h[7];
    for ( std::size_t i = 0u; i < 64u; ++i )
    {
        const uint32_t s1 = sha256_rotr( e, 6u ) ^ sha256_rotr( e, 11u ) ^ sha256_rotr( e, 25u );
        const uint32_t ch = ( e & f ) ^ ( ( ~e ) & g );
        const uint32_t t1 = hh + s1 + ch + kSha256K[i] + w[i];
        const uint32_t s0 = sha256_rotr( a, 2u ) ^ sha256_rotr( a, 13u ) ^ sha256_rotr( a, 22u );
        const uint32_t maj = ( a & b ) ^ ( a & c ) ^ ( b & c );
        const uint32_t t2 = s0 + maj;
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

inline std::string sha256_hex( const uint8_t* const data, const std::size_t len )
{
    std::array<uint32_t, 8> h = kSha256InitH;
    std::size_t pos = 0u;
    while ( ( len - pos ) >= 64u )
    {
        sha256_compress( h, data + pos );
        pos += 64u;
    }
    std::array<uint8_t, 64> tail {};
    const std::size_t rem = len - pos;
    if ( rem > 0u )
    {
        std::copy_n( data + pos, rem, tail.begin() );
    }
    tail[rem] = 0x80u;
    if ( rem >= 56u )
    {
        sha256_compress( h, tail.data() );
        tail.fill( 0u );
    }
    const uint64_t bit_len = static_cast<uint64_t>( len ) * 8uLL;
    for ( std::size_t i = 0u; i < 8u; ++i )
    {
        tail[56u + i] = static_cast<uint8_t>( ( bit_len >> ( ( 7u - i ) * 8u ) ) & 0xFFuLL );
    }
    sha256_compress( h, tail.data() );

    constexpr std::array<char, 16> hex_digits = {
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
    };
    std::string out( 64u, '0' );
    for ( std::size_t i = 0u; i < 8u; ++i )
    {
        for ( std::size_t nib = 0u; nib < 8u; ++nib )
        {
            const uint32_t shift = static_cast<uint32_t>( ( 7u - nib ) * 4u );
            out[( i * 8u ) + nib] = hex_digits[( h[i] >> shift ) & 0xFu];
        }
    }
    return out;
}

struct ProbeJsonMeta
{
    std::string commit { "unknown" };
    std::string gen0_sha256;
    std::string seed;
    double duration_sec { 0.0 };
    double duration_ms { 0.0 };
};

inline const char* json_bool( const bool v ) noexcept
{
    return v ? "true" : "false";
}

inline void write_json_escaped( std::ostream& os, const std::string_view sv )
{
    constexpr std::array<char, 16> hex_digits = {
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
    };
    os << '"';
    for ( const char ch : sv )
    {
        const unsigned char uc = static_cast<unsigned char>( ch );
        switch ( ch )
        {
            case '"': os << "\\\""; break;
            case '\\': os << "\\\\"; break;
            case '\n': os << "\\n"; break;
            case '\r': os << "\\r"; break;
            case '\t': os << "\\t"; break;
            default:
                if ( uc < 0x20u )
                {
                    os << "\\u00" << hex_digits[( uc >> 4u ) & 0xFu] << hex_digits[uc & 0xFu];
                }
                else
                {
                    os << ch;
                }
                break;
        }
    }
    os << '"';
}

inline void write_json_number( std::ostream& os, const double v )
{
    if ( !std::isfinite( v ) )
    {
        os << "null";
        return;
    }
    os << v;
}

inline void write_stats_json( std::ostream& os, const SampleStats& st )
{
    os << R"({"n":)" << st.n << R"(,"mean":)";
    write_json_number( os, st.mean );
    os << R"(,"stddev":)";
    write_json_number( os, st.stddev );
    os << R"(,"ci95_low":)";
    write_json_number( os, st.ci95_low );
    os << R"(,"ci95_high":)";
    write_json_number( os, st.ci95_high );
    os << "}";
}

inline void write_p1_points_json( std::ostream& os, const P1Report& p1 )
{
    os << "[";
    for ( std::size_t i = 0u; i < p1.points.size(); ++i )
    {
        if ( i > 0u )
        {
            os << ",";
        }
        os << R"({"weight":)";
        write_json_number( os, p1.points[i].weight );
        os << R"(,"stats":)";
        write_stats_json( os, p1.points[i].stats );
        os << R"(,"input_stats":)";
        write_stats_json( os, p1.points[i].input_stats );
        os << "}";
    }
    os << "]";
}

inline void write_p1_json( std::ostream& os, const P1Report& p1 )
{
    const bool degen = p1_has_degenerate_ci( p1 );
    os << "  \"p1\": {\n"
       << "    \"measured\": {\n"
       << "      \"strictly_monotonic\": " << json_bool( p1.strictly_monotonic ) << ",\n"
       << "      \"non_decreasing\": " << json_bool( p1.non_decreasing ) << ",\n"
       << "      \"points\": ";
    write_p1_points_json( os, p1 );
    os << "\n    },\n"
       << R"(    "threshold": "strictly_monotonic == true",)" << "\n"
       << "    \"passed\": " << json_bool( p1.pass ) << ",\n"
       << "    \"degenerate_ci\": " << json_bool( degen );
    if ( degen )
    {
        os << ",\n    \"ci_note\": ";
        write_json_escaped( os, kDegenerateCiNote );
    }
    os << "\n  },\n";
}

inline void write_p2_json( std::ostream& os, const P2Report& p2 )
{
    const bool degen = p2_has_degenerate_ci( p2 );
    os << "  \"p2\": {\n"
       << "    \"measured\": {\n"
       << "      \"bias_na\": ";
    write_json_number( os, p2.bias_na );
    os << ",\n"
       << "      \"ci_disjoint\": " << json_bool( p2.ci_disjoint ) << ",\n"
       << "      \"mean_increased\": " << json_bool( p2.mean_increased ) << ",\n"
       << "      \"stats_045\": ";
    write_stats_json( os, p2.stats_045 );
    os << ",\n      \"stats_049\": ";
    write_stats_json( os, p2.stats_049 );
    os << ",\n      \"input_stats_045\": ";
    write_stats_json( os, p2.input_stats_045 );
    os << ",\n      \"input_stats_049\": ";
    write_stats_json( os, p2.input_stats_049 );
    os << "\n    },\n"
       << R"(    "threshold": "ci_disjoint && mean_increased",)" << "\n"
       << "    \"passed\": " << json_bool( p2.pass ) << ",\n"
       << "    \"degenerate_ci\": " << json_bool( degen );
    if ( degen )
    {
        os << ",\n    \"ci_note\": ";
        write_json_escaped( os, kDegenerateCiNote );
    }
    os << "\n  },\n";
}

inline void write_p3_point_json( std::ostream& os, const P3BiasPoint& pt )
{
    os << R"({"bias_na":)";
    write_json_number( os, pt.bias_na );
    os << R"(,"informational_only":)" << json_bool( pt.informational_only )
       << R"(,"no_stim_spikes":)" << pt.no_stim_spikes
       << R"(,"no_stim_input_spikes":)" << pt.no_stim_input_spikes
       << R"(,"no_stim_pre_window_spikes":)" << pt.no_stim_pre_window_spikes
       << R"(,"silent_without_stim":)" << json_bool( pt.silent_without_stim )
       << R"(,"silent_without_stim_note":"measurement_window_only; excludes no_stim_pre_window_spikes")"
       << R"(,"p1_pass":)" << json_bool( pt.p1.pass )
       << R"(,"p1_non_decreasing":)" << json_bool( pt.p1.non_decreasing )
       << R"(,"p2_pass":)" << json_bool( pt.p2.pass )
       << R"(,"mean_045":)";
    write_json_number( os, pt.p2.stats_045.mean );
    os << R"(,"mean_049":)";
    write_json_number( os, pt.p2.stats_049.mean );
    os << R"(,"input_mean_045":)";
    write_json_number( os, pt.p2.input_stats_045.mean );
    os << R"(,"input_mean_049":)";
    write_json_number( os, pt.p2.input_stats_049.mean );
    os << R"(,"p1_points":)";
    write_p1_points_json( os, pt.p1 );
    os << "}";
}

inline void write_p3_json( std::ostream& os, const P3Report& p3, const bool skipped )
{
    if ( skipped )
    {
        os << R"(  "p3": {)" << "\n"
           << R"(    "skipped": true,)" << "\n"
           << R"(    "measured": null,)" << "\n"
           << R"(    "threshold": "exists bias_na < 8.0 nA with silent_without_stim && p2.pass",)" << "\n"
           << R"(    "passed": null)" << "\n"
           << "  },\n";
        return;
    }
    os << "  \"p3\": {\n"
       << "    \"skipped\": " << json_bool( skipped ) << ",\n"
       << "    \"measured\": {\n"
       << "      \"best_bias_na\": ";
    write_json_number( os, p3.best_bias_na );
    os << ",\n      \"all_criteria_pass\": " << json_bool( p3.all_criteria_pass )
       << ",\n      \"best_all_criteria_bias_na\": ";
    write_json_number( os, p3.best_all_criteria_bias_na );
    os << ",\n      \"sweep\": [";
    for ( std::size_t i = 0u; i < p3.sweep.size(); ++i )
    {
        if ( i > 0u )
        {
            os << ",";
        }
        write_p3_point_json( os, p3.sweep[i] );
    }
    os << "]\n    },\n"
       << R"(    "threshold": "exists bias_na < 8.0 nA with silent_without_stim && p2.pass",)" << "\n"
       << "    \"passed\": " << json_bool( p3.pass ) << "\n"
       << "  },\n";
}

inline void write_p4_sit_json( std::ostream& os, const P4SituationStats& sit )
{
    os << R"({"hits":)" << sit.hits << R"(,"trials":)" << sit.trials << R"(,"rate":)";
    write_json_number( os, sit.rate );
    os << R"(,"wilson_low":)";
    write_json_number( os, sit.wilson_low );
    os << R"(,"wilson_high":)";
    write_json_number( os, sit.wilson_high );
    os << R"(,"mode_action":)" << static_cast<int>( sit.mode_action ) << "}";
}

inline void write_p4_json( std::ostream& os, const P4Report& p4, const bool skipped )
{
    if ( skipped )
    {
        os << R"(  "p4": {)" << "\n"
           << R"(    "skipped": true,)" << "\n"
           << R"(    "measured": null,)" << "\n"
           << R"(    "threshold": )";
        write_json_number( os, kP4PassThreshold );
        os << ",\n"
           << R"(    "passed": null)" << "\n"
           << "  },\n";
        return;
    }
    os << "  \"p4\": {\n"
       << "    \"skipped\": " << json_bool( skipped ) << ",\n"
       << "    \"measured\": {\n"
       << "      \"updates_performed\": " << p4.updates_performed << ",\n"
       << "      \"final_go0\": ";
    write_json_number( os, p4.final_go0 );
    os << ",\n      \"final_go1\": ";
    write_json_number( os, p4.final_go1 );
    os << ",\n      \"final_gpi0\": ";
    write_json_number( os, p4.final_gpi0 );
    os << ",\n      \"final_gpi1\": ";
    write_json_number( os, p4.final_gpi1 );
    os << ",\n      \"final_stn_brake_fired\": " << json_bool( p4.final_stn_brake_fired ) << ",\n"
       << "      \"direct_arbiter_sanity_ok\": " << json_bool( p4.direct_arbiter_sanity_ok ) << ",\n"
       << "      \"sit0\": ";
    write_p4_sit_json( os, p4.sit0 );
    os << ",\n      \"sit1\": ";
    write_p4_sit_json( os, p4.sit1 );
    os << "\n    },\n"
       << "    \"threshold\": ";
    write_json_number( os, kP4PassThreshold );
    os << ",\n    \"passed\": " << json_bool( p4.pass ) << ",\n"
       << R"(    "wilson_note": "deterministic repeated evaluation (identical calls); )"
       << "Wilson 95% CI is degenerate and not a stochastic sampling interval\"\n"
       << "  },\n";
}

inline void write_extra_seeds_json( std::ostream& os, const std::vector<ExtraSeedRun>& runs )
{
    os << "  \"extra_seed_runs\": [";
    for ( std::size_t i = 0u; i < runs.size(); ++i )
    {
        const ExtraSeedRun& r = runs[i];
        if ( i > 0u )
        {
            os << ",";
        }
        os << R"({"seed":)";
        write_json_escaped( os, format_seed_hex( r.seed ) );
        os << R"(,"rng_seed":)";
        write_json_escaped( os, format_seed_hex( r.rng_seed ) );
        os << R"(,"async_seed":)";
        write_json_escaped( os, format_seed_hex( r.async_seed ) );
        os << R"(,"noise_seed":)";
        write_json_escaped( os, format_seed_hex( r.noise_seed ) );
        os << R"(,"p1_pass":)" << json_bool( r.p1.pass )
           << R"(,"p1_non_decreasing":)" << json_bool( r.p1.non_decreasing )
           << R"(,"p1_points":)";
        write_p1_points_json( os, r.p1 );
        os << R"(,"p2_pass":)" << json_bool( r.p2.pass )
           << R"(,"p2_ci_disjoint":)" << json_bool( r.p2.ci_disjoint )
           << R"(,"p2_stats_045":)";
        write_stats_json( os, r.p2.stats_045 );
        os << R"(,"p2_stats_049":)";
        write_stats_json( os, r.p2.stats_049 );
        os << "}";
    }
    os << "],\n";
}

inline void write_runaway_regime_json( std::ostream& os, const RunawayRegimeReport& r )
{
    os << R"({"bias_na":)";
    write_json_number( os, r.bias_na );
    os << R"(,"weight":)";
    write_json_number( os, r.weight );
    os << R"(,"stim_ticks":)" << r.stim_ticks
       << R"(,"post_stim_ticks":)" << r.post_stim_ticks
       << R"(,"tail_ticks":)" << r.tail_ticks
       << R"(,"stim_spikes":)" << r.stim_spikes
       << R"(,"post_spikes":)" << r.post_spikes
       << R"(,"tail_spikes":)" << r.tail_spikes
       << R"(,"peak_rate_hz_stim":)";
    write_json_number( os, r.peak_rate_hz_stim );
    os << R"(,"peak_rate_hz_post":)";
    write_json_number( os, r.peak_rate_hz_post );
    os << R"(,"invariant_flags":)" << r.invariant_flags
       << R"(,"max_abs_vm_mv":)";
    write_json_number( os, r.max_abs_vm_mv );
    os << R"(,"runaway":)" << json_bool( r.runaway ) << "}";
}

inline void write_runaway_json( std::ostream& os, const RunawayCheckReport& r )
{
    os << "  \"runaway_check\": {\n"
       << "    \"async_input_enabled\": false,\n"
       << "    \"noise_enabled\": false,\n"
       << R"(    "mode_note": "synchronous input only; OU noise OFF",)" << "\n"
       << "    \"tau_syn_ms\": ";
    write_json_number( os, r.tau_syn_ms );
    os << ",\n    \"charge_scale_factor\": ";
    write_json_number( os, r.charge_scale_factor );
    os << ",\n    \"default_weight\": ";
    write_runaway_regime_json( os, r.default_weight );
    os << ",\n    \"high_weight\": ";
    write_runaway_regime_json( os, r.high_weight );
    os << ",\n    \"regimes\": [";
    for ( std::size_t i = 0u; i < r.regimes.size(); ++i )
    {
        if ( i > 0u )
        {
            os << ",";
        }
        write_runaway_regime_json( os, r.regimes[i] );
    }
    os << "],\n    \"any_runaway\": " << json_bool( r.any_runaway ) << "\n"
       << "  }\n";
}

inline void write_mode_config_json( std::ostream& os, const ProbeConfig& cfg )
{
    os << ",\n  \"axial_conductance\": ";
    write_json_number( os, cfg.axial_conductance );
    os << ",\n  \"async_input_enabled\": " << json_bool( cfg.async_input_enabled )
       << ",\n  \"async_current_spread\": ";
    write_json_number( os, cfg.async_current_spread );
    os << ",\n  \"async_max_delay_ms\": ";
    write_json_number( os, cfg.async_max_delay_ms );
    os << ",\n  \"async_seed\": ";
    write_json_escaped( os, format_seed_hex( cfg.async_seed ) );
    os << ",\n  \"noise_enabled\": " << json_bool( cfg.noise_enabled )
       << ",\n  \"noise_sigma_na\": ";
    write_json_number( os, cfg.noise_sigma_na );
    os << ",\n  \"noise_tau_corr_ms\": ";
    write_json_number( os, cfg.noise_tau_corr_ms );
    os << ",\n  \"noise_update_ticks\": " << cfg.noise_update_ticks
       << ",\n  \"noise_pre_ticks\": " << cfg.noise_pre_ticks
       << ",\n  \"noise_seed\": ";
    write_json_escaped( os, format_seed_hex( cfg.noise_seed ) );
    os << ",\n  \"skip_p3\": " << json_bool( cfg.skip_p3 )
       << ",\n  \"skip_p4\": " << json_bool( cfg.skip_p4 );
}

inline void format_learnability_json( const ProbeReport& rep,
                                      const ProbeConfig& cfg,
                                      const ProbeJsonMeta& meta,
                                      std::ostream& os )
{
    os << std::fixed << std::setprecision( 6 );
    os << "{\n";
    os << "  \"commit\": ";
    write_json_escaped( os, meta.commit );
    os << ",\n  \"gen0_sha256\": ";
    write_json_escaped( os, meta.gen0_sha256 );
    os << ",\n  \"seed\": ";
    write_json_escaped( os, meta.seed );
    os << ",\n" << R"(  "rng_seed": )";
    write_json_escaped( os, format_seed_hex( cfg.rng_seed ) );
    os << ",\n  \"duration_sec\": ";
    write_json_number( os, meta.duration_sec );
    os << ",\n  \"duration_ms\": ";
    write_json_number( os, meta.duration_ms );
    os << ",\n  \"warmup_ticks\": " << cfg.warmup_ticks
       << ",\n  \"ticks_per_trial\": " << cfg.ticks_per_trial
       << ",\n  \"trials\": " << cfg.trials
       << ",\n  \"fused_k\": " << cfg.fused_k
       << ",\n  \"dt_ms\": ";
    write_json_number( os, cfg.dt_ms );
    os << ",\n  \"tau_syn_ms\": ";
    write_json_number( os, cfg.tau_syn_ms );
    os << ",\n  \"input_current_na\": ";
    write_json_number( os, cfg.input_current_na );
    os << ",\n  \"jitter_frac\": ";
    write_json_number( os, cfg.jitter_frac );
    os << ",\n  \"p2_bias_na\": ";
    write_json_number( os, cfg.p2_bias_na );
    write_mode_config_json( os, cfg );
    os << ",\n  \"da_stdp_gate\": 0"
       << ",\n  \"active_neurons\": " << rep.active_neurons
       << ",\n  \"active_synapses\": " << rep.active_synapses
       << ",\n  \"target_exc_synapses\": " << rep.target_exc_synapses << ",\n";
    write_p1_json( os, rep.p1 );
    write_p2_json( os, rep.p2 );
    write_p3_json( os, rep.p3, cfg.skip_p3 );
    write_p4_json( os, rep.p4, cfg.skip_p4 );
    write_extra_seeds_json( os, rep.extra_seed_runs );
    write_runaway_json( os, rep.runaway );
    os << "}\n";
}

}  // namespace learnability_probe
