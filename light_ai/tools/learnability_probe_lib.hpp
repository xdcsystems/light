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
#include <string_view>
#include <vector>

#include "biocore/basal_ganglia.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/gen0_seed.hpp"
#include "core/status.hpp"

namespace learnability_probe
{

inline constexpr uint32_t kDefaultTrials = 100u;
inline constexpr uint32_t kDefaultTicksPerTrial = 400u;
inline constexpr uint32_t kDefaultFusedK = 10u;
inline constexpr double kDefaultDtMs = 0.05;
inline constexpr double kDefaultInputCurrentNa = 15.0;
inline constexpr double kDefaultJitterFrac = 0.15;
inline constexpr double kDefaultP2BiasNa = 6.0;
inline constexpr double kP3MaxPassingBiasNa = 8.0;
inline constexpr uint32_t kP4UpdateCount = 500u;
inline constexpr double kP4UpdateRpe = 0.25;
inline constexpr double kP4PassThreshold = 0.90;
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
    uint32_t ticks_per_trial { kDefaultTicksPerTrial };
    uint32_t fused_k { kDefaultFusedK };
    double dt_ms { kDefaultDtMs };
    double input_current_na { kDefaultInputCurrentNa };
    double jitter_frac { kDefaultJitterFrac };
    double p2_bias_na { kDefaultP2BiasNa };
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
    bool ci_disjoint { false };
    bool mean_increased { false };
    bool pass { false };
};

struct P3BiasPoint
{
    double bias_na { 0.0 };
    bool informational_only { false };
    uint64_t no_stim_spikes { 0uLL };
    bool silent_without_stim { false };
    P1Report p1 {};
    P2Report p2 {};
};

struct P3Report
{
    std::vector<P3BiasPoint> sweep;
    bool pass { false };
    double best_bias_na { 0.0 };
    P2Report best_p2 {};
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

struct ProbeReport
{
    uint16_t active_neurons { 0u };
    uint32_t active_synapses { 0u };
    uint32_t target_exc_synapses { 0u };
    P1Report p1 {};
    P2Report p2 {};
    P3Report p3 {};
    P4Report p4 {};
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
    if ( ring == nullptr || depth == 0u || ( depth & ( depth - 1u ) ) != 0u )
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

inline Status run_single_readout_trial( const std::vector<uint8_t>& gen0_bytes,
                                        const GroupLayout& layout,
                                        const ProbeConfig& cfg,
                                        const double weight,
                                        const double input_na,
                                        const double bias_na,
                                        uint64_t& out_spikes )
{
    biocore::CpuNeonFp64Backend backend;
    const Status imp = backend.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() );
    if ( !imp.ok() )
    {
        return imp;
    }
    for ( const uint32_t syn_idx : layout.target_exc_synapses )
    {
        backend.debug_set_synapse_weight_raw( syn_idx, weight );
    }
    std::vector<uint16_t> stim_idx;
    std::vector<float> stim_cur;
    stim_idx.reserve( layout.input_neurons.size() + layout.readout_neurons.size() );
    stim_cur.reserve( layout.input_neurons.size() + layout.readout_neurons.size() );
    if ( input_na != 0.0 )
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
    const biocore::SensorySpikeBatch batch {
        stim_idx.empty() ? nullptr : stim_idx.data(),
        stim_idx.size(),
        stim_cur.empty() ? nullptr : stim_cur.data(),
        stim_cur.size()
    };
    biocore::FastStepConfig fcfg {};
    fcfg.dt_ms = cfg.dt_ms;
    fcfg.fused_k = cfg.fused_k;
    fcfg.da_stdp_gate = 0u;
    fcfg.run_slow_stdp = 0u;
    fcfg.da_delta = 0.0f;

    uint64_t total_spikes = 0uLL;
    uint32_t done = 0u;
    while ( done < cfg.ticks_per_trial )
    {
        const uint32_t step_k = std::min( cfg.fused_k, cfg.ticks_per_trial - done );
        fcfg.fused_k = step_k;
        biocore::FastStepMetrics metrics {};
        const Status st = backend.step_fused( fcfg, batch, -1, -1, metrics );
        if ( !st.ok() )
        {
            return st;
        }
        total_spikes += count_group_spikes_in_window( backend, layout.readout_neurons, step_k );
        done += step_k;
    }
    out_spikes = total_spikes;
    return {};
}

inline Status measure_weight_point( const std::vector<uint8_t>& gen0_bytes,
                                    const GroupLayout& layout,
                                    const ProbeConfig& cfg,
                                    const double weight,
                                    const double bias_na,
                                    SampleStats& out_stats )
{
    std::vector<double> counts;
    counts.reserve( cfg.trials );
    uint64_t rng = cfg.rng_seed;
    for ( uint32_t tr = 0u; tr < cfg.trials; ++tr )
    {
        const double jitter = splitmix64_unit_signed( rng ) * cfg.jitter_frac;
        const double cur_na = std::max( 0.0, cfg.input_current_na * ( 1.0 + jitter ) );
        uint64_t sp = 0uLL;
        const Status st = run_single_readout_trial( gen0_bytes, layout, cfg, weight, cur_na, bias_na, sp );
        if ( !st.ok() )
        {
            return st;
        }
        counts.push_back( static_cast<double>( sp ) );
    }
    out_stats = compute_sample_stats( counts );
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
            measure_weight_point( gen0_bytes, layout, cfg, kP1Weights[i], bias_na, rep.points[i].stats );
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
    const Status st0 = measure_weight_point( gen0_bytes, layout, cfg, 0.45, bias_na, rep.stats_045 );
    if ( !st0.ok() )
    {
        return st0;
    }
    const Status st1 = measure_weight_point( gen0_bytes, layout, cfg, 0.49, bias_na, rep.stats_049 );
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
        const Status st_no = run_single_readout_trial(
            gen0_bytes, layout, cfg, 0.45, 0.0, bias_na, pt.no_stim_spikes );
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

inline P4SituationStats eval_p4_without_updates( const biocore::BgState& st,
                                                   const uint32_t trials,
                                                   const core::BgActionDirective expected_action ) noexcept
{
    P4SituationStats res {};
    res.trials = trials;
    std::array<uint32_t, 6> action_counts {};
    for ( uint32_t tr = 0u; tr < trials; ++tr )
    {
        const core::BgActionDirective act = biocore::select_action( st );
        if ( act == expected_action )
        {
            ++res.hits;
        }
        const auto act_u8 = static_cast<uint8_t>( act );
        if ( act_u8 < action_counts.size() )
        {
            ++action_counts[act_u8];
        }
    }
    res.rate = ( res.trials > 0u ) ? ( static_cast<double>( res.hits ) / static_cast<double>( res.trials ) ) : 0.0;
    compute_wilson_95( res.hits, res.trials, res.wilson_low, res.wilson_high );
    const std::array<uint32_t, 6>::const_iterator best_it =
        std::max_element( action_counts.cbegin(), action_counts.cend() );
    res.mode_action = static_cast<core::BgActionDirective>( best_it - action_counts.cbegin() );
    return res;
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
    rep.sit0 = eval_p4_without_updates( st, cfg.trials, core::BgActionDirective::kChannel0 );
    rep.sit1 = eval_p4_without_updates( st, cfg.trials, core::BgActionDirective::kChannel1 );
    rep.direct_arbiter_sanity_ok = check_direct_bg_arbiter_sanity();
    rep.pass = ( rep.sit0.rate >= kP4PassThreshold ) && ( rep.sit1.rate >= kP4PassThreshold );
    out = rep;
    return {};
}

inline Status run_full_learnability_probe( const std::vector<uint8_t>& gen0_bytes,
                                           const ProbeConfig& cfg,
                                           ProbeReport& out )
{
    if ( cfg.trials == 0u || cfg.ticks_per_trial == 0u || cfg.fused_k == 0u ||
         !std::isfinite( cfg.dt_ms ) || cfg.dt_ms <= 0.0 ||
         !std::isfinite( cfg.input_current_na ) || cfg.input_current_na <= 0.0 ||
         !std::isfinite( cfg.jitter_frac ) || cfg.jitter_frac < 0.0 ||
         !std::isfinite( cfg.p2_bias_na ) )
    {
        return make_status( Errc::Invalid, "learnability_probe_invalid_cfg" );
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
    const Status s3 = run_p3_probe( gen0_bytes, layout, cfg, rep.p3 );
    if ( !s3.ok() )
    {
        return s3;
    }
    const Status s4 = run_p4_probe( gen0_bytes, cfg, rep.p4 );
    if ( !s4.ok() )
    {
        return s4;
    }
    out = std::move( rep );
    return {};
}

}  // namespace learnability_probe
