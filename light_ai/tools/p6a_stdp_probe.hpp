// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "core/bit_cast.hpp"
#include "core/perf_clock.hpp"
#include "core/status.hpp"
#include "learnability_probe_lib.hpp"

namespace p6a_stdp_probe
{

inline constexpr double kInitTargetWeight = 0.86;
inline constexpr double kDaPos = 0.25;
inline constexpr double kDaNeg = -0.25;
inline constexpr double kDaLearnRate = 0.02;
inline constexpr double kWeightMinBound = 0.01;
inline constexpr double kWeightMaxBound = 4.0;
inline constexpr double kExpectedGapMin = 0.0035;
inline constexpr double kExpectedGapMax = 0.015;
inline constexpr double kMaxInputSpikeDriftFrac = 0.05;
inline constexpr double kDefaultTimeoutSec = 3300.0;
inline constexpr uint32_t kDefaultTrainPairs = 1000u;
inline constexpr uint32_t kDefaultControlPairs = 200u;
inline constexpr uint32_t kDefaultEvalTrialsPerSit = 200u;
inline constexpr uint32_t kExpectedExcReadoutCount = 21u;
inline constexpr uint32_t kExpectedSynapsesPerSit = 42u;
inline constexpr uint32_t kExpectedOtherSynapses = 940u;
inline constexpr uint32_t kDefaultP6bTrainPairs = 8000u;
inline constexpr double kP6bMinWeightGap = 0.03;
inline constexpr double kP6bMinRespDiffChange = 0.08;
inline constexpr double kZ95 = 1.96;
inline constexpr uint64_t kDefaultGen0Seed = 0x2026122400000001uLL;
inline constexpr uint64_t kDefaultMasterSeed = 0xA0B1C2D3E4F50617uLL;
inline constexpr uint64_t kP6cSeed2MasterSeed = 0x1111111111111111uLL;
inline constexpr uint32_t kRef1000Pair = 1000u;
inline constexpr double kRef1000FwdGap = 0.00685623;
inline constexpr double kRef1000RevGap = -0.00693598;
inline constexpr double kRef1000GapTol = 1e-7;
inline constexpr uint64_t kRef1000FwdHash = 0x34F0B658BA9EF5BBuLL;
inline constexpr uint64_t kRef1000RevHash = 0x8FBB2EFB819A250FuLL;

inline constexpr uint64_t kSaltEvalARng = 0x1029384756AFBECDULL;
inline constexpr uint64_t kSaltEvalAAsync = 0x213A495867BCDE01ULL;
inline constexpr uint64_t kSaltEvalBRng = 0x324B5A6978CDEF12ULL;
inline constexpr uint64_t kSaltEvalBAsync = 0x435C6B7A89DEF023ULL;
inline constexpr uint64_t kSaltFwdRng = 0x546D7C8B9AEF0134ULL;
inline constexpr uint64_t kSaltFwdAsync = 0x657E8D9CABF01245ULL;
inline constexpr uint64_t kSaltRevRng = 0x768F9EADBC012356ULL;
inline constexpr uint64_t kSaltRevAsync = 0x8790AFBECDF12467ULL;
inline constexpr uint64_t kSaltCtrlDaRng = 0x98A1B0CFDE023578ULL;
inline constexpr uint64_t kSaltCtrlDaAsync = 0xA9B2C1D0EF134689ULL;
inline constexpr uint64_t kSaltCtrlGateRng = 0xBAC3D2E1F024579AULL;
inline constexpr uint64_t kSaltCtrlGateAsync = 0xCBD4E3F2013568ABULL;

enum class Situation : uint8_t
{
    kA = 0u,
    kB = 1u
};

struct P6aSeeds
{
    uint64_t gen0_seed { 0x2026122400000001uLL };
    uint64_t master_seed { 0xA0B1C2D3E4F50617uLL };
    uint64_t eval_a_rng { 0u };
    uint64_t eval_a_async { 0u };
    uint64_t eval_b_rng { 0u };
    uint64_t eval_b_async { 0u };
    uint64_t fwd_rng { 0u };
    uint64_t fwd_async { 0u };
    uint64_t rev_rng { 0u };
    uint64_t rev_async { 0u };
    uint64_t ctrl_da_rng { 0u };
    uint64_t ctrl_da_async { 0u };
    uint64_t ctrl_gate_rng { 0u };
    uint64_t ctrl_gate_async { 0u };
};

struct P6aConfig
{
    learnability_probe::ProbeConfig base {};
    uint32_t train_pairs { kDefaultTrainPairs };
    uint32_t control_pairs { kDefaultControlPairs };
    uint32_t eval_trials_per_sit { kDefaultEvalTrialsPerSit };
    double init_target_weight { kInitTargetWeight };
    double da_magnitude { kDaPos };
    double timeout_sec { kDefaultTimeoutSec };
    bool is_p6b_mode { false };
    std::vector<uint32_t> eval_checkpoints {};
    bool check_ref_1000 { false };
    uint64_t ref_1000_fwd_hash { kRef1000FwdHash };
    uint64_t ref_1000_rev_hash { kRef1000RevHash };
    double ref_1000_fwd_gap { kRef1000FwdGap };
    double ref_1000_rev_gap { kRef1000RevGap };
    double ref_1000_gap_tol { kRef1000GapTol };
    uint32_t ref_check_pair { kRef1000Pair };
};

struct P6aLayout
{
    learnability_probe::GroupLayout base {};
    std::vector<uint32_t> exc_readout_neurons {};
    std::vector<uint32_t> synapses_a {};
    std::vector<uint32_t> synapses_b {};
    std::vector<uint32_t> other_synapses {};
    std::vector<uint32_t> inputs_a {};
    std::vector<uint32_t> inputs_b {};
};

struct WeightSummary
{
    double mean { 0.0 };
    double min_val { 0.0 };
    double max_val { 0.0 };
};

struct PairedDiffStats
{
    double change { 0.0 };
    double se { 0.0 };
    double ci95_low { 0.0 };
    double ci95_high { 0.0 };
    bool excludes_zero { false };
};

struct EvalPointReport
{
    uint32_t pair_index { 0u };
    WeightSummary w_a {};
    WeightSummary w_b {};
    double weight_gap_a_minus_b { 0.0 };
    learnability_probe::SampleStats resp_frac_a {};
    learnability_probe::SampleStats resp_frac_b {};
    double resp_diff_a_minus_b { 0.0 };
    PairedDiffStats paired_diff_change {};
    double max_other_synapse_delta { 0.0 };
    double mean_other_synapse_delta { 0.0 };
    uint64_t weights_hash { 0u };
    learnability_probe::SampleStats input_spikes_a {};
    learnability_probe::SampleStats input_spikes_b {};
    uint32_t nonzero_flags { 0u };
    bool any_non_finite { false };
};

struct LearningRunReport
{
    std::string name {};
    double da_a { 0.0 };
    double da_b { 0.0 };
    uint32_t requested_pairs { 0u };
    uint32_t completed_pairs { 0u };
    EvalPointReport eval_0 {};
    EvalPointReport eval_end {};
    std::vector<EvalPointReport> checkpoints {};
    double max_other_synapse_delta { 0.0 };
    double mean_other_synapse_delta { 0.0 };
    double mean_e_ij_per_trial { 0.0 };
    double mean_delta_w_per_trial { 0.0 };
    double input_spike_drift_a_frac { 0.0 };
    double input_spike_drift_b_frac { 0.0 };
    double mean_trial_ms { 0.0 };
    uint32_t nonzero_flags { 0u };
    bool any_non_finite { false };
    bool weight_out_of_bounds { false };
    bool ref_1000_checked { false };
    bool ref_1000_matched { true };
    bool aborted_early { false };
    bool completed { false };
    uint64_t final_weights_hash { 0u };
};

struct ControlRunReport
{
    std::string name {};
    bool gate_enabled { false };
    double da_a { 0.0 };
    double da_b { 0.0 };
    uint32_t requested_pairs { 0u };
    uint32_t completed_pairs { 0u };
    double max_abs_delta_all { 0.0 };
    uint32_t changed_synapses { 0u };
    double mean_trial_ms { 0.0 };
    uint32_t nonzero_flags { 0u };
    bool any_non_finite { false };
    bool weight_out_of_bounds { false };
    bool bit_exact_unchanged { false };
    bool completed { false };
};

struct PostLearnSilenceReport
{
    double bias_na { 6.0 };
    uint64_t all_neuron_spikes { 0uLL };
    uint32_t exc_readout_spikes { 0u };
    uint32_t flags { 0u };
    bool any_non_finite { false };
    bool passed { false };
    bool completed { false };
};

struct P6aStopFlags
{
    bool flags_nonzero { false };
    bool non_finite { false };
    bool weight_out_of_bounds { false };
    bool silence_spikes_nonzero { false };
    bool runaway_not_stable { false };
    bool control_weights_changed { false };
    bool weight_direction_wrong { false };
    bool weight_gap_out_of_range { false };
    bool resp_diff_change_below_threshold { false };
    bool ref_1000_mismatch { false };
    bool input_spikes_drift_gt_5pct { false };
    bool timeout_exceeded { false };
};

struct P6bCriteriaReport
{
    std::string o1_weight_direction { "NOT_RUN" };
    std::string o2_weight_gap { "NOT_RUN" };
    std::string o3_resp_diff_change { "NOT_RUN" };
    std::string o4_6d_dual_seed { "NOT_RUN" };
    std::string o5_controls { "NOT_RUN" };
    std::string o6_safety { "NOT_RUN" };
};

struct P6aReport
{
    bool is_p6b_mode { false };
    std::string gen0_sha256 {};
    P6aSeeds seeds {};
    uint32_t exc_readout_count { 0u };
    uint32_t synapses_a_count { 0u };
    uint32_t synapses_b_count { 0u };
    uint32_t other_synapses_count { 0u };
    LearningRunReport forward {};
    LearningRunReport reverse {};
    ControlRunReport control_da_zero {};
    ControlRunReport control_gate_zero {};
    PostLearnSilenceReport silence {};
    learnability_probe::RunawayCheckReport runaway {};
    bool runaway_completed { false };
    PostLearnSilenceReport silence_rev {};
    learnability_probe::RunawayCheckReport runaway_rev {};
    bool runaway_rev_completed { false };
    P6aStopFlags stop_flags {};
    P6bCriteriaReport criteria {};
    double mean_trial_ms { 0.0 };
    bool incomplete { false };
    bool overall_pass { false };
    std::string verdict { "FAIL" };
};

struct P6aJsonMeta
{
    std::string commit { "unknown" };
    std::string probe_name {};
    double duration_ms { 0.0 };
    double duration_sec { 0.0 };
};

inline bool should_check_ref_1000( const bool use_bion_file,
                                   const uint64_t gen0_seed,
                                   const uint64_t master_seed,
                                   const uint32_t warmup_ticks,
                                   const uint32_t ticks_per_trial,
                                   const uint32_t train_pairs ) noexcept
{
    return !use_bion_file &&
           ( gen0_seed == kDefaultGen0Seed ) &&
           ( master_seed == kDefaultMasterSeed ) &&
           ( warmup_ticks == learnability_probe::kDefaultWarmupTicks ) &&
           ( ticks_per_trial == learnability_probe::kDefaultTicksPerTrial ) &&
           ( train_pairs >= kRef1000Pair );
}

inline uint32_t count_exclusive_mode_flags( const bool p4_only,
                                            const bool p6a_only,
                                            const bool p6b_only ) noexcept
{
    return ( p4_only ? 1u : 0u ) + ( p6a_only ? 1u : 0u ) + ( p6b_only ? 1u : 0u );
}

inline int validate_exclusive_mode_flags_rc( const bool p4_only,
                                             const bool p6a_only,
                                             const bool p6b_only ) noexcept
{
    return ( count_exclusive_mode_flags( p4_only, p6a_only, p6b_only ) > 1u ) ? learnability_probe::kExitBadCli : 0;
}

inline std::string_view resolve_probe_name( const P6aReport& rep,
                                            const P6aJsonMeta& meta ) noexcept
{
    if ( !meta.probe_name.empty() )
    {
        return meta.probe_name;
    }
    return rep.is_p6b_mode ? std::string_view( "PR-PROBE-06b" )
                           : std::string_view( "PR-PROBE-06a" );
}

struct SingleTrialResult
{
    uint32_t responded_exc_readout { 0u };
    uint32_t exc_readout_spikes { 0u };
    uint64_t active_input_spikes { 0uLL };
    uint32_t nonzero_flags { 0u };
    bool any_non_finite { false };
    double elapsed_ms { 0.0 };
};

struct TrialAccum
{
    double sum_e_ij { 0.0 };
    double sum_dw { 0.0 };
    double sum_trial_ms { 0.0 };
    uint64_t e_ij_trials { 0uLL };
    uint64_t timed_trials { 0uLL };
};

inline uint64_t mix_seed( const uint64_t master_seed, const uint64_t salt ) noexcept
{
    uint64_t state = master_seed ^ salt;
    return learnability_probe::splitmix64_next( state );
}

inline P6aConfig make_default_p6a_config()
{
    P6aConfig cfg {};
    cfg.base.tau_syn_ms = 5.0;
    cfg.base.axial_conductance = 1.0;
    cfg.base.async_input_enabled = true;
    cfg.base.async_current_spread = 0.30;
    cfg.base.async_max_delay_ms = 5.0;
    cfg.base.p2_bias_na = 6.0;
    cfg.base.noise_enabled = false;
    cfg.base.warmup_ticks = learnability_probe::kDefaultWarmupTicks;
    cfg.base.ticks_per_trial = learnability_probe::kDefaultTicksPerTrial;
    cfg.base.fused_k = learnability_probe::kDefaultFusedK;
    cfg.base.dt_ms = learnability_probe::kDefaultDtMs;
    cfg.base.input_current_na = learnability_probe::kDefaultInputCurrentNa;
    cfg.base.jitter_frac = learnability_probe::kDefaultJitterFrac;
    return cfg;
}

inline P6aConfig make_default_p6b_config()
{
    P6aConfig cfg = make_default_p6a_config();
    cfg.is_p6b_mode = true;
    cfg.train_pairs = kDefaultP6bTrainPairs;
    cfg.eval_checkpoints = { 0u, 1000u, 2000u, 4000u, 8000u };
    cfg.check_ref_1000 = true;
    return cfg;
}

inline P6aSeeds derive_p6a_seeds( const uint64_t gen0_seed, const uint64_t master_seed ) noexcept
{
    P6aSeeds s {};
    s.gen0_seed = gen0_seed;
    s.master_seed = master_seed;
    s.eval_a_rng = mix_seed( master_seed, kSaltEvalARng );
    s.eval_a_async = mix_seed( master_seed, kSaltEvalAAsync );
    s.eval_b_rng = mix_seed( master_seed, kSaltEvalBRng );
    s.eval_b_async = mix_seed( master_seed, kSaltEvalBAsync );
    s.fwd_rng = mix_seed( master_seed, kSaltFwdRng );
    s.fwd_async = mix_seed( master_seed, kSaltFwdAsync );
    s.rev_rng = mix_seed( master_seed, kSaltRevRng );
    s.rev_async = mix_seed( master_seed, kSaltRevAsync );
    s.ctrl_da_rng = mix_seed( master_seed, kSaltCtrlDaRng );
    s.ctrl_da_async = mix_seed( master_seed, kSaltCtrlDaAsync );
    s.ctrl_gate_rng = mix_seed( master_seed, kSaltCtrlGateRng );
    s.ctrl_gate_async = mix_seed( master_seed, kSaltCtrlGateAsync );
    return s;
}

inline uint64_t hash_weights_fnv1a( const std::vector<double>& weights ) noexcept
{
    const uint64_t fnv_offset = 14695981039346656037uLL;
    const uint64_t fnv_prime = 1099511628211uLL;
    uint64_t h = fnv_offset;
    for ( const double w : weights )
    {
        const uint64_t bits = core::bit_cast<uint64_t>( w );
        for ( unsigned shift = 0u; shift < 64u; shift += 8u )
        {
            h ^= ( bits >> shift ) & 0xFFuLL;
            h *= fnv_prime;
        }
    }
    return h;
}

inline Status validate_p6a_config( const P6aConfig& cfg )
{
    const Status bst = learnability_probe::validate_probe_config( cfg.base );
    if ( !bst.ok() )
    {
        return bst;
    }
    if ( cfg.train_pairs == 0u || cfg.control_pairs == 0u || cfg.eval_trials_per_sit == 0u )
    {
        return make_status( Errc::Invalid, "p6a_zero_count_config" );
    }
    if ( !std::isfinite( cfg.init_target_weight ) || cfg.init_target_weight < kWeightMinBound ||
         cfg.init_target_weight > kWeightMaxBound )
    {
        return make_status( Errc::Invalid, "p6a_invalid_init_weight" );
    }
    if ( !std::isfinite( cfg.da_magnitude ) || cfg.da_magnitude < 0.0 || cfg.da_magnitude > kDaPos )
    {
        return make_status( Errc::Invalid, "p6a_invalid_da_magnitude" );
    }
    if ( !std::isfinite( cfg.timeout_sec ) || cfg.timeout_sec < 0.0 )
    {
        return make_status( Errc::Invalid, "p6a_invalid_timeout" );
    }
    return {};
}

inline Status build_p6a_layout( const uint32_t active_neurons, const uint32_t active_synapses, P6aLayout& out )
{
    if ( active_neurons != 256u || active_synapses != 1024u )
    {
        return make_status( Errc::Invalid, "p6a_unexpected_gen0_dimensions" );
    }
    P6aLayout lay {};
    lay.base = learnability_probe::build_canonical_group_layout( active_neurons, active_synapses );
    std::vector<uint8_t> is_target( active_synapses, 0u );
    std::vector<uint8_t> has_exc_in( active_neurons, 0u );
    for ( const uint32_t s : lay.base.target_exc_synapses )
    {
        is_target[s] = 1u;
        const uint32_t dend = s / active_neurons;
        const uint32_t pre = s % active_neurons;
        const uint32_t post = ( pre + 1u + dend ) % active_neurons;
        has_exc_in[post] = 1u;
        if ( dend < 2u )
        {
            lay.synapses_a.push_back( s );
        }
        else
        {
            lay.synapses_b.push_back( s );
        }
    }
    for ( uint32_t s = 0u; s < active_synapses; ++s )
    {
        if ( is_target[s] == 0u )
        {
            lay.other_synapses.push_back( s );
        }
    }
    for ( const uint32_t r : lay.base.readout_neurons )
    {
        if ( has_exc_in[r] != 0u )
        {
            lay.exc_readout_neurons.push_back( r );
        }
    }
    for ( const uint32_t n : lay.base.input_neurons )
    {
        const uint32_t dend = 3u - ( n % 8u );
        if ( dend < 2u )
        {
            lay.inputs_a.push_back( n );
        }
        else
        {
            lay.inputs_b.push_back( n );
        }
    }
    if ( lay.exc_readout_neurons.size() != kExpectedExcReadoutCount ||
         lay.synapses_a.size() != kExpectedSynapsesPerSit ||
         lay.synapses_b.size() != kExpectedSynapsesPerSit ||
         lay.other_synapses.size() != kExpectedOtherSynapses )
    {
        return make_status( Errc::Invalid, "p6a_layout_count_mismatch" );
    }
    out = std::move( lay );
    return {};
}

inline WeightSummary summarize_synapse_weights( const std::vector<double>& all_weights,
                                                const std::vector<uint32_t>& indices ) noexcept
{
    WeightSummary ws {};
    if ( indices.empty() )
    {
        return ws;
    }
    double sum = 0.0;
    double mn = all_weights[indices[0]];
    double mx = all_weights[indices[0]];
    for ( const uint32_t idx : indices )
    {
        const double w = all_weights[idx];
        sum += w;
        mn = std::min( mn, w );
        mx = std::max( mx, w );
    }
    ws.mean = sum / static_cast<double>( indices.size() );
    ws.min_val = mn;
    ws.max_val = mx;
    return ws;
}

inline void audit_all_weights( const std::vector<double>& weights,
                               bool& out_non_finite,
                               bool& out_oob ) noexcept
{
    for ( const double w : weights )
    {
        if ( !std::isfinite( w ) )
        {
            out_non_finite = true;
            continue;
        }
        if ( w < kWeightMinBound || w > kWeightMaxBound )
        {
            out_oob = true;
        }
    }
}

inline bool is_deadline_reached( const PerfClock::time_point t_start, const double timeout_sec ) noexcept
{
    return ms_since( t_start ) >= ( timeout_sec * 1000.0 );
}

inline learnability_probe::TrialAsyncProfile build_sit_async_profile(
    const std::vector<uint32_t>& active_inputs,
    const learnability_probe::ProbeConfig& cfg,
    const double base_input_na,
    uint64_t& async_rng )
{
    learnability_probe::TrialAsyncProfile prof {};
    const std::size_t n_in = active_inputs.size();
    prof.input_cur_na.resize( n_in );
    prof.onset_tick.resize( n_in );
    for ( std::size_t i = 0u; i < n_in; ++i )
    {
        const double mult = 1.0 + ( learnability_probe::splitmix64_unit_signed( async_rng ) * cfg.async_current_spread );
        prof.input_cur_na[i] = static_cast<float>( std::max( 0.0, base_input_na * mult ) );
        const double delay_ms = learnability_probe::splitmix64_unit_open01( async_rng ) * cfg.async_max_delay_ms;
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

inline uint32_t mark_exc_readout_spikes_in_window( const biocore::CpuNeonFp64Backend& backend,
                                                   const std::vector<uint32_t>& exc_readouts,
                                                   const uint32_t ticks_advanced,
                                                   std::vector<uint8_t>& fired_mask ) noexcept
{
    const uint64_t* const ring = backend.delay_ring_data();
    const uint32_t depth = backend.delay_ring_depth();
    if ( ring == nullptr || depth == 0u || ( depth & ( depth - 1u ) ) != 0u ||
         ticks_advanced == 0u || ticks_advanced > depth || exc_readouts.size() > fired_mask.size() )
    {
        return 0u;
    }
    const uint32_t mask = depth - 1u;
    const uint32_t cursor = backend.delay_ring_cursor();
    const uint32_t start_slot = ( cursor - ticks_advanced ) & mask;
    uint32_t total = 0u;
    for ( uint32_t t = 0u; t < ticks_advanced; ++t )
    {
        const uint32_t slot = ( start_slot + t ) & mask;
        const std::size_t base = static_cast<std::size_t>( slot ) * 6u;
        for ( std::size_t i = 0u; i < exc_readouts.size(); ++i )
        {
            const uint32_t n = exc_readouts[i];
            if ( n >= 384u )
            {
                continue;
            }
            const std::size_t word_idx = base + static_cast<std::size_t>( n / 64u );
            const uint64_t bit_mask = 1uLL << ( n % 64u );
            if ( ( ring[word_idx] & bit_mask ) != 0uLL )
            {
                fired_mask[i] = 1u;
                ++total;
            }
        }
    }
    return total;
}

inline void build_sit_stim_buffers( const std::vector<uint32_t>& active_inputs,
                                    const std::vector<uint32_t>& all_readouts,
                                    const double bias_na,
                                    std::vector<uint16_t>& stim_idx,
                                    std::vector<float>& stim_cur )
{
    stim_idx.clear();
    stim_cur.clear();
    stim_idx.reserve( active_inputs.size() + all_readouts.size() );
    stim_cur.reserve( active_inputs.size() + all_readouts.size() );
    for ( const uint32_t n : active_inputs )
    {
        stim_idx.push_back( static_cast<uint16_t>( n ) );
        stim_cur.push_back( 0.0f );
    }
    for ( const uint32_t n : all_readouts )
    {
        stim_idx.push_back( static_cast<uint16_t>( n ) );
        stim_cur.push_back( static_cast<float>( bias_na ) );
    }
}

inline Status restore_trial_state( biocore::CpuNeonFp64Backend& backend,
                                   biocore::CpuRollbackState& work_snap,
                                   const std::vector<double>& current_w_curr ) noexcept
{
    if ( work_snap.w_curr.size() != current_w_curr.size() )
    {
        return make_status( Errc::Invalid, "p6a_w_curr_size_mismatch" );
    }
    std::copy( current_w_curr.begin(), current_w_curr.end(), work_snap.w_curr.begin() );
    std::fill( work_snap.e_ij.begin(), work_snap.e_ij.end(), 0.0 );
    return backend.restore_rollback_state( work_snap );
}

inline void read_all_w_curr( const biocore::CpuNeonFp64Backend& backend,
                             std::vector<double>& out_w_curr )
{
    const std::size_t n_syn = backend.active_synapses();
    out_w_curr.resize( n_syn );
    for ( std::size_t s = 0u; s < n_syn; ++s )
    {
        out_w_curr[s] = backend.synapse_weight( s );
    }
}

inline Status run_single_p6a_trial( biocore::CpuNeonFp64Backend& backend,
                                    biocore::CpuRollbackState& work_snap,
                                    const std::vector<double>& current_w_curr,
                                    const P6aLayout& layout,
                                    const learnability_probe::ProbeConfig& cfg,
                                    const Situation sit,
                                    const bool da_stdp_gate,
                                    const bool run_last_window_stdp,
                                    const double da_delta,
                                    uint64_t& trial_rng,
                                    uint64_t& async_rng,
                                    SingleTrialResult& out )
{
    const PerfClock::time_point t0 = PerfClock::now();
    const Status rst = restore_trial_state( backend, work_snap, current_w_curr );
    if ( !rst.ok() )
    {
        return rst;
    }
    const std::vector<uint32_t>& active_inputs = ( sit == Situation::kA ) ? layout.inputs_a : layout.inputs_b;
    const double jitter = learnability_probe::splitmix64_unit_signed( trial_rng ) * cfg.jitter_frac;
    const double base_cur_na = std::max( 0.0, cfg.input_current_na * ( 1.0 + jitter ) );
    const learnability_probe::TrialAsyncProfile prof = build_sit_async_profile( active_inputs, cfg, base_cur_na, async_rng );

    std::vector<uint16_t> stim_idx;
    std::vector<float> stim_cur;
    build_sit_stim_buffers( active_inputs, layout.base.readout_neurons, cfg.p2_bias_na, stim_idx, stim_cur );
    const biocore::SensorySpikeBatch batch {
        stim_idx.empty() ? nullptr : stim_idx.data(),
        stim_idx.size(),
        stim_cur.empty() ? nullptr : stim_cur.data(),
        stim_cur.size()
    };

    std::vector<uint8_t> fired_mask( layout.exc_readout_neurons.size(), 0u );
    SingleTrialResult res {};
    uint32_t done = 0u;
    while ( done < cfg.ticks_per_trial )
    {
        learnability_probe::fill_active_input_currents( prof, done, stim_cur );
        const uint32_t step_k = learnability_probe::compute_dynamic_step_k( cfg, true, &prof, done );
        const bool is_last_window = ( done + step_k ) >= cfg.ticks_per_trial;
        biocore::FastStepConfig fcfg = learnability_probe::make_readonly_step_config( cfg );
        fcfg.fused_k = step_k;
        fcfg.da_stdp_gate = da_stdp_gate ? 1u : 0u;
        fcfg.run_slow_stdp = ( run_last_window_stdp && is_last_window ) ? 1u : 0u;
        fcfg.da_delta = ( run_last_window_stdp && is_last_window ) ? static_cast<float>( da_delta ) : 0.0f;

        biocore::FastStepMetrics metrics {};
        const Status st = backend.step_fused( fcfg, batch, -1, -1, metrics );
        if ( !st.ok() )
        {
            return st;
        }
        const biocore::BioInvariantTelemetry& tel = backend.last_invariant_telemetry();
        if ( tel.flags != 0u )
        {
            ++res.nonzero_flags;
        }
        if ( !std::isfinite( tel.max_abs_vm ) )
        {
            res.any_non_finite = true;
        }
        res.exc_readout_spikes += mark_exc_readout_spikes_in_window(
            backend, layout.exc_readout_neurons, step_k, fired_mask );
        res.active_input_spikes += learnability_probe::count_group_spikes_in_window( backend, active_inputs, step_k );
        done += step_k;
    }
    for ( const uint8_t f : fired_mask )
    {
        res.responded_exc_readout += static_cast<uint32_t>( f );
    }
    res.elapsed_ms = ms_since( t0 );
    out = res;
    return {};
}

inline Status prepare_p6a_warmed_snapshot( const std::vector<uint8_t>& gen0_bytes,
                                           const P6aLayout& layout,
                                           const P6aConfig& cfg,
                                           biocore::CpuNeonFp64Backend& backend,
                                           biocore::CpuRollbackState& out_snap,
                                           std::vector<double>& out_init_w_curr )
{
    const Status wst = learnability_probe::prepare_warmed_backend(
        gen0_bytes, layout.base, cfg.base, cfg.init_target_weight, cfg.base.p2_bias_na, backend );
    if ( !wst.ok() )
    {
        return wst;
    }
    const Status ist = backend.init_rollback_state( out_snap );
    if ( !ist.ok() )
    {
        return ist;
    }
    backend.capture_rollback_state( out_snap );
    std::fill( out_snap.e_ij.begin(), out_snap.e_ij.end(), 0.0 );
    read_all_w_curr( backend, out_init_w_curr );
    return {};
}

inline PairedDiffStats compute_paired_diff_stats( const std::vector<double>& base_a,
                                                  const std::vector<double>& base_b,
                                                  const std::vector<double>& cur_a,
                                                  const std::vector<double>& cur_b )
{
    PairedDiffStats st {};
    const std::size_t n = std::min( std::min( base_a.size(), cur_a.size() ),
                                    std::min( base_b.size(), cur_b.size() ) );
    if ( n == 0u )
    {
        return st;
    }
    std::vector<double> da( n, 0.0 );
    std::vector<double> db( n, 0.0 );
    for ( std::size_t i = 0u; i < n; ++i )
    {
        da[i] = cur_a[i] - base_a[i];
        db[i] = cur_b[i] - base_b[i];
    }
    const learnability_probe::SampleStats sa = learnability_probe::compute_sample_stats( da );
    const learnability_probe::SampleStats sb = learnability_probe::compute_sample_stats( db );
    const double n_d = static_cast<double>( n );
    const double var_a = sa.stddev * sa.stddev;
    const double var_b = sb.stddev * sb.stddev;
    st.change = sa.mean - sb.mean;
    st.se = std::sqrt( ( var_a / n_d ) + ( var_b / n_d ) );
    st.ci95_low = st.change - ( kZ95 * st.se );
    st.ci95_high = st.change + ( kZ95 * st.se );
    st.excludes_zero = ( st.ci95_low > 0.0 ) || ( st.ci95_high < 0.0 );
    return st;
}

inline void compute_other_synapse_deltas( const std::vector<double>& init_w,
                                          const std::vector<double>& cur_w,
                                          const std::vector<uint32_t>& other_syns,
                                          double& out_max,
                                          double& out_mean ) noexcept
{
    double mx = 0.0;
    double sum = 0.0;
    for ( const uint32_t s : other_syns )
    {
        const double d = std::abs( cur_w[s] - init_w[s] );
        mx = std::max( mx, d );
        sum += d;
    }
    out_max = mx;
    out_mean = other_syns.empty() ? 0.0 : ( sum / static_cast<double>( other_syns.size() ) );
}

inline bool is_eval_checkpoint( const std::vector<uint32_t>& checkpoints, const uint32_t pair_idx ) noexcept
{
    return std::find( checkpoints.begin(), checkpoints.end(), pair_idx ) != checkpoints.end();
}

inline bool has_runtime_safety_breach( const uint32_t nonzero_flags,
                                       const bool any_non_finite,
                                       const bool weight_oob ) noexcept
{
    return ( nonzero_flags != 0u ) || any_non_finite || weight_oob;
}

inline bool verify_ref_1000_point( const P6aConfig& cfg,
                                   const bool is_reverse,
                                   const EvalPointReport& ep ) noexcept
{
    const uint64_t expected_hash = is_reverse ? cfg.ref_1000_rev_hash : cfg.ref_1000_fwd_hash;
    const double expected_gap = is_reverse ? cfg.ref_1000_rev_gap : cfg.ref_1000_fwd_gap;
    const bool hash_ok = ( ep.weights_hash == expected_hash );
    const bool gap_ok = std::abs( ep.weight_gap_a_minus_b - expected_gap ) <= cfg.ref_1000_gap_tol;
    return hash_ok && gap_ok;
}

inline Status run_eval_one_sit( biocore::CpuNeonFp64Backend& backend,
                                biocore::CpuRollbackState& work_snap,
                                const std::vector<double>& current_w_curr,
                                const P6aLayout& layout,
                                const learnability_probe::ProbeConfig& cfg,
                                const Situation sit,
                                const double n_exc,
                                uint64_t& rng,
                                uint64_t& async_rng,
                                std::vector<double>& frac_out,
                                std::vector<double>& in_out,
                                EvalPointReport& rep )
{
    SingleTrialResult tr {};
    const Status st = run_single_p6a_trial(
        backend, work_snap, current_w_curr, layout, cfg, sit,
        false, false, 0.0, rng, async_rng, tr );
    if ( !st.ok() )
    {
        return st;
    }
    frac_out.push_back( static_cast<double>( tr.responded_exc_readout ) / n_exc );
    in_out.push_back( static_cast<double>( tr.active_input_spikes ) );
    rep.nonzero_flags += tr.nonzero_flags;
    rep.any_non_finite = rep.any_non_finite || tr.any_non_finite;
    return {};
}

inline Status run_p6a_eval_point_raw( biocore::CpuNeonFp64Backend& backend,
                                      biocore::CpuRollbackState& work_snap,
                                      const std::vector<double>& init_w_curr,
                                      const std::vector<double>& current_w_curr,
                                      const P6aLayout& layout,
                                      const P6aConfig& cfg,
                                      const P6aSeeds& seeds,
                                      const uint32_t pair_index,
                                      const PerfClock::time_point t_start,
                                      bool& out_timed_out,
                                      std::vector<double>* const out_frac_a,
                                      std::vector<double>* const out_frac_b,
                                      EvalPointReport& out )
{
    EvalPointReport rep {};
    rep.pair_index = pair_index;
    rep.w_a = summarize_synapse_weights( current_w_curr, layout.synapses_a );
    rep.w_b = summarize_synapse_weights( current_w_curr, layout.synapses_b );
    rep.weight_gap_a_minus_b = rep.w_a.mean - rep.w_b.mean;
    rep.weights_hash = hash_weights_fnv1a( current_w_curr );
    compute_other_synapse_deltas(
        init_w_curr, current_w_curr, layout.other_synapses,
        rep.max_other_synapse_delta, rep.mean_other_synapse_delta );

    std::vector<double> frac_a;
    std::vector<double> frac_b;
    std::vector<double> in_a;
    std::vector<double> in_b;
    frac_a.reserve( cfg.eval_trials_per_sit );
    frac_b.reserve( cfg.eval_trials_per_sit );
    in_a.reserve( cfg.eval_trials_per_sit );
    in_b.reserve( cfg.eval_trials_per_sit );

    uint64_t rng_a = seeds.eval_a_rng;
    uint64_t async_a = seeds.eval_a_async;
    uint64_t rng_b = seeds.eval_b_rng;
    uint64_t async_b = seeds.eval_b_async;
    const double n_exc = static_cast<double>( layout.exc_readout_neurons.size() );

    for ( uint32_t tr = 0u; tr < cfg.eval_trials_per_sit; ++tr )
    {
        if ( is_deadline_reached( t_start, cfg.timeout_sec ) )
        {
            out_timed_out = true;
            out = rep;
            return {};
        }
        const Status sta = run_eval_one_sit(
            backend, work_snap, current_w_curr, layout, cfg.base, Situation::kA,
            n_exc, rng_a, async_a, frac_a, in_a, rep );
        if ( !sta.ok() )
        {
            return sta;
        }
        if ( has_runtime_safety_breach( rep.nonzero_flags, rep.any_non_finite, false ) )
        {
            out = rep;
            return {};
        }
        const Status stb = run_eval_one_sit(
            backend, work_snap, current_w_curr, layout, cfg.base, Situation::kB,
            n_exc, rng_b, async_b, frac_b, in_b, rep );
        if ( !stb.ok() )
        {
            return stb;
        }
        if ( has_runtime_safety_breach( rep.nonzero_flags, rep.any_non_finite, false ) )
        {
            out = rep;
            return {};
        }
    }

    rep.resp_frac_a = learnability_probe::compute_sample_stats( frac_a );
    rep.resp_frac_b = learnability_probe::compute_sample_stats( frac_b );
    rep.resp_diff_a_minus_b = rep.resp_frac_a.mean - rep.resp_frac_b.mean;
    rep.input_spikes_a = learnability_probe::compute_sample_stats( in_a );
    rep.input_spikes_b = learnability_probe::compute_sample_stats( in_b );
    if ( out_frac_a != nullptr )
    {
        *out_frac_a = std::move( frac_a );
    }
    if ( out_frac_b != nullptr )
    {
        *out_frac_b = std::move( frac_b );
    }
    out = rep;
    return {};
}

inline void accumulate_trial_e_ij( const std::vector<double>& w_before,
                                   const std::vector<double>& w_after,
                                   const std::vector<uint32_t>& active_syns,
                                   const double da_delta,
                                   TrialAccum& acc ) noexcept
{
    const double denom = kDaLearnRate * da_delta;
    if ( active_syns.empty() || !( std::abs( denom ) > 0.0 ) )
    {
        return;
    }
    double trial_dw = 0.0;
    for ( const uint32_t s : active_syns )
    {
        trial_dw += ( w_after[s] - w_before[s] );
    }
    const double mean_dw = trial_dw / static_cast<double>( active_syns.size() );
    acc.sum_dw += std::abs( mean_dw );
    acc.sum_e_ij += ( mean_dw / denom );
    ++acc.e_ij_trials;
}

inline double compute_rel_drift( const double before_val, const double after_val ) noexcept
{
    if ( !( before_val > 0.0 ) )
    {
        return ( after_val == before_val ) ? 0.0 : 1.0;
    }
    return std::abs( after_val - before_val ) / before_val;
}

inline Status run_one_train_step( biocore::CpuNeonFp64Backend& backend,
                                  biocore::CpuRollbackState& work_snap,
                                  std::vector<double>& current_w,
                                  std::vector<double>& prev_w,
                                  const P6aLayout& layout,
                                  const learnability_probe::ProbeConfig& cfg,
                                  const Situation sit,
                                  const double da_delta,
                                  uint64_t& rng,
                                  uint64_t& async_rng,
                                  TrialAccum& acc,
                                  LearningRunReport& rep )
{
    prev_w = current_w;
    SingleTrialResult tr {};
    const Status st = run_single_p6a_trial(
        backend, work_snap, current_w, layout, cfg, sit,
        true, true, da_delta, rng, async_rng, tr );
    if ( !st.ok() )
    {
        return st;
    }
    read_all_w_curr( backend, current_w );
    audit_all_weights( current_w, rep.any_non_finite, rep.weight_out_of_bounds );
    const std::vector<uint32_t>& active_syns = ( sit == Situation::kA ) ? layout.synapses_a : layout.synapses_b;
    accumulate_trial_e_ij( prev_w, current_w, active_syns, da_delta, acc );
    rep.nonzero_flags += tr.nonzero_flags;
    rep.any_non_finite = rep.any_non_finite || tr.any_non_finite;
    acc.sum_trial_ms += tr.elapsed_ms;
    ++acc.timed_trials;
    return {};
}

struct CheckpointEvalCtx
{
    const std::vector<double>& init_w_curr;
    const std::vector<double>& eval0_frac_a;
    const std::vector<double>& eval0_frac_b;
    const P6aLayout& layout;
    const P6aConfig& cfg;
    const P6aSeeds& seeds;
    bool is_reverse { false };
    PerfClock::time_point t_start {};
};

inline Status run_intermediate_checkpoint( biocore::CpuNeonFp64Backend& backend,
                                           biocore::CpuRollbackState& work_snap,
                                           const std::vector<double>& current_w,
                                           const CheckpointEvalCtx& ctx,
                                           const uint32_t pair_idx,
                                           bool& out_timed_out,
                                           bool& out_aborted,
                                           LearningRunReport& rep )
{
    std::vector<double> cp_fa;
    std::vector<double> cp_fb;
    EvalPointReport ep {};
    const Status st = run_p6a_eval_point_raw(
        backend, work_snap, ctx.init_w_curr, current_w, ctx.layout, ctx.cfg, ctx.seeds,
        pair_idx, ctx.t_start, out_timed_out, &cp_fa, &cp_fb, ep );
    if ( !st.ok() )
    {
        return st;
    }
    rep.nonzero_flags += ep.nonzero_flags;
    rep.any_non_finite = rep.any_non_finite || ep.any_non_finite;
    if ( has_runtime_safety_breach( rep.nonzero_flags, rep.any_non_finite, rep.weight_out_of_bounds ) )
    {
        rep.checkpoints.push_back( ep );
        rep.aborted_early = true;
        out_aborted = true;
        return {};
    }
    if ( out_timed_out )
    {
        return {};
    }
    ep.paired_diff_change = compute_paired_diff_stats( ctx.eval0_frac_a, ctx.eval0_frac_b, cp_fa, cp_fb );
    rep.checkpoints.push_back( ep );
    if ( ctx.cfg.check_ref_1000 && pair_idx == ctx.cfg.ref_check_pair )
    {
        rep.ref_1000_checked = true;
        rep.ref_1000_matched = verify_ref_1000_point( ctx.cfg, ctx.is_reverse, ep );
        if ( !rep.ref_1000_matched )
        {
            rep.aborted_early = true;
            out_aborted = true;
        }
    }
    return {};
}

inline Status run_learning_pair_step( biocore::CpuNeonFp64Backend& backend,
                                      biocore::CpuRollbackState& work_snap,
                                      std::vector<double>& current_w,
                                      std::vector<double>& prev_w,
                                      const CheckpointEvalCtx& ctx,
                                      const double da_a,
                                      const double da_b,
                                      const uint32_t pair_idx,
                                      uint64_t& rng,
                                      uint64_t& async_rng,
                                      TrialAccum& acc,
                                      bool& out_timed_out,
                                      bool& out_aborted,
                                      LearningRunReport& rep )
{
    const Status sta = run_one_train_step(
        backend, work_snap, current_w, prev_w, ctx.layout, ctx.cfg.base, Situation::kA, da_a, rng, async_rng, acc, rep );
    if ( !sta.ok() )
    {
        return sta;
    }
    if ( has_runtime_safety_breach( rep.nonzero_flags, rep.any_non_finite, rep.weight_out_of_bounds ) )
    {
        rep.aborted_early = true;
        out_aborted = true;
        return {};
    }
    const Status stb = run_one_train_step(
        backend, work_snap, current_w, prev_w, ctx.layout, ctx.cfg.base, Situation::kB, da_b, rng, async_rng, acc, rep );
    if ( !stb.ok() )
    {
        return stb;
    }
    rep.completed_pairs = pair_idx;
    if ( has_runtime_safety_breach( rep.nonzero_flags, rep.any_non_finite, rep.weight_out_of_bounds ) )
    {
        rep.aborted_early = true;
        out_aborted = true;
        return {};
    }
    if ( rep.completed_pairs < ctx.cfg.train_pairs &&
         is_eval_checkpoint( ctx.cfg.eval_checkpoints, rep.completed_pairs ) )
    {
        return run_intermediate_checkpoint(
            backend, work_snap, current_w, ctx, rep.completed_pairs, out_timed_out, out_aborted, rep );
    }
    return {};
}

inline Status run_learning_pairs_loop( biocore::CpuNeonFp64Backend& backend,
                                       biocore::CpuRollbackState& work_snap,
                                       std::vector<double>& current_w,
                                       const CheckpointEvalCtx& ctx,
                                       const double da_a,
                                       const double da_b,
                                       const uint64_t train_rng_seed,
                                       const uint64_t train_async_seed,
                                       bool& out_timed_out,
                                       bool& out_aborted,
                                       LearningRunReport& rep,
                                       const uint32_t test_timeout_after_pairs = 0u )
{
    std::vector<double> prev_w = current_w;
    uint64_t rng = train_rng_seed;
    uint64_t async_rng = train_async_seed;
    TrialAccum acc {};
    for ( uint32_t p = 0u; p < ctx.cfg.train_pairs; ++p )
    {
        const bool test_pair_timeout = ( test_timeout_after_pairs > 0u ) &&
                                       ( rep.completed_pairs >= test_timeout_after_pairs );
        if ( is_deadline_reached( ctx.t_start, ctx.cfg.timeout_sec ) || test_pair_timeout )
        {
            out_timed_out = true;
            break;
        }
        const Status pst = run_learning_pair_step(
            backend, work_snap, current_w, prev_w, ctx, da_a, da_b, p + 1u,
            rng, async_rng, acc, out_timed_out, out_aborted, rep );
        if ( !pst.ok() )
        {
            return pst;
        }
        if ( out_timed_out || out_aborted )
        {
            break;
        }
    }
    compute_other_synapse_deltas(
        ctx.init_w_curr, current_w, ctx.layout.other_synapses,
        rep.max_other_synapse_delta, rep.mean_other_synapse_delta );
    if ( acc.e_ij_trials > 0uLL )
    {
        rep.mean_e_ij_per_trial = acc.sum_e_ij / static_cast<double>( acc.e_ij_trials );
        rep.mean_delta_w_per_trial = acc.sum_dw / static_cast<double>( acc.e_ij_trials );
    }
    if ( acc.timed_trials > 0uLL )
    {
        rep.mean_trial_ms = acc.sum_trial_ms / static_cast<double>( acc.timed_trials );
    }
    return {};
}

inline Status finalize_learning_branch_eval_end( biocore::CpuNeonFp64Backend& backend,
                                                 biocore::CpuRollbackState& work_snap,
                                                 const std::vector<double>& current_w,
                                                 const CheckpointEvalCtx& ctx,
                                                 bool& out_timed_out,
                                                 bool& out_aborted,
                                                 LearningRunReport& rep )
{
    std::vector<double> end_fa;
    std::vector<double> end_fb;
    const Status e1st = run_p6a_eval_point_raw(
        backend, work_snap, ctx.init_w_curr, current_w, ctx.layout, ctx.cfg, ctx.seeds,
        rep.completed_pairs, ctx.t_start, out_timed_out, &end_fa, &end_fb, rep.eval_end );
    if ( !e1st.ok() )
    {
        return e1st;
    }
    rep.nonzero_flags += rep.eval_end.nonzero_flags;
    rep.any_non_finite = rep.any_non_finite || rep.eval_end.any_non_finite;
    if ( has_runtime_safety_breach( rep.nonzero_flags, rep.any_non_finite, rep.weight_out_of_bounds ) )
    {
        rep.checkpoints.push_back( rep.eval_end );
        rep.aborted_early = true;
        out_aborted = true;
        return {};
    }
    if ( out_timed_out )
    {
        return {};
    }
    rep.eval_end.paired_diff_change = compute_paired_diff_stats( ctx.eval0_frac_a, ctx.eval0_frac_b, end_fa, end_fb );
    rep.checkpoints.push_back( rep.eval_end );
    if ( ctx.cfg.check_ref_1000 && rep.completed_pairs == ctx.cfg.ref_check_pair && !rep.ref_1000_checked )
    {
        rep.ref_1000_checked = true;
        rep.ref_1000_matched = verify_ref_1000_point( ctx.cfg, ctx.is_reverse, rep.eval_end );
        if ( !rep.ref_1000_matched )
        {
            rep.aborted_early = true;
            out_aborted = true;
            return {};
        }
    }
    rep.input_spike_drift_a_frac = compute_rel_drift( rep.eval_0.input_spikes_a.mean, rep.eval_end.input_spikes_a.mean );
    rep.input_spike_drift_b_frac = compute_rel_drift( rep.eval_0.input_spikes_b.mean, rep.eval_end.input_spikes_b.mean );
    rep.completed = true;
    return {};
}

inline Status run_learning_branch_eval0( biocore::CpuNeonFp64Backend& backend,
                                         biocore::CpuRollbackState& work_snap,
                                         const std::vector<double>& init_w_curr,
                                         const std::vector<double>& current_w,
                                         const P6aLayout& layout,
                                         const P6aConfig& cfg,
                                         const P6aSeeds& seeds,
                                         const PerfClock::time_point t_start,
                                         std::vector<double>& out_eval0_fa,
                                         std::vector<double>& out_eval0_fb,
                                         bool& out_timed_out,
                                         bool& out_aborted,
                                         LearningRunReport& rep )
{
    audit_all_weights( current_w, rep.any_non_finite, rep.weight_out_of_bounds );
    if ( has_runtime_safety_breach( rep.nonzero_flags, rep.any_non_finite, rep.weight_out_of_bounds ) )
    {
        rep.aborted_early = true;
        out_aborted = true;
        rep.final_weights_hash = hash_weights_fnv1a( current_w );
        return {};
    }

    const Status e0st = run_p6a_eval_point_raw(
        backend, work_snap, init_w_curr, current_w, layout, cfg, seeds, 0u,
        t_start, out_timed_out, &out_eval0_fa, &out_eval0_fb, rep.eval_0 );
    if ( !e0st.ok() )
    {
        return e0st;
    }
    rep.nonzero_flags += rep.eval_0.nonzero_flags;
    rep.any_non_finite = rep.any_non_finite || rep.eval_0.any_non_finite;
    if ( has_runtime_safety_breach( rep.nonzero_flags, rep.any_non_finite, rep.weight_out_of_bounds ) )
    {
        rep.aborted_early = true;
        out_aborted = true;
        rep.final_weights_hash = hash_weights_fnv1a( current_w );
        return {};
    }
    if ( out_timed_out )
    {
        rep.final_weights_hash = hash_weights_fnv1a( current_w );
        return {};
    }
    rep.checkpoints.push_back( rep.eval_0 );
    return {};
}

inline Status run_learning_branch( const std::vector<uint8_t>& gen0_bytes,
                                   const P6aLayout& layout,
                                   const P6aConfig& cfg,
                                   const P6aSeeds& seeds,
                                   const std::string& name,
                                   const double da_a,
                                   const double da_b,
                                   const uint64_t train_rng_seed,
                                   const uint64_t train_async_seed,
                                   const PerfClock::time_point t_start,
                                   bool& out_timed_out,
                                   bool& out_aborted,
                                   std::vector<double>* const out_final_weights,
                                   LearningRunReport& out )
{
    LearningRunReport rep {};
    rep.name = name;
    rep.da_a = da_a;
    rep.da_b = da_b;
    rep.requested_pairs = cfg.train_pairs;

    biocore::CpuNeonFp64Backend backend;
    biocore::CpuRollbackState work_snap {};
    std::vector<double> init_w_curr;
    const Status pst = prepare_p6a_warmed_snapshot( gen0_bytes, layout, cfg, backend, work_snap, init_w_curr );
    if ( !pst.ok() )
    {
        return pst;
    }
    std::vector<double> current_w = init_w_curr;
    std::vector<double> eval0_fa;
    std::vector<double> eval0_fb;
    const Status e0st = run_learning_branch_eval0(
        backend, work_snap, init_w_curr, current_w, layout, cfg, seeds,
        t_start, eval0_fa, eval0_fb, out_timed_out, out_aborted, rep );
    if ( !e0st.ok() )
    {
        return e0st;
    }
    if ( out_timed_out || out_aborted )
    {
        out = rep;
        return {};
    }

    const CheckpointEvalCtx ctx {
        init_w_curr, eval0_fa, eval0_fb, layout, cfg, seeds, ( da_a < da_b ), t_start
    };
    const Status lst = run_learning_pairs_loop(
        backend, work_snap, current_w, ctx, da_a, da_b,
        train_rng_seed, train_async_seed, out_timed_out, out_aborted, rep );
    if ( !lst.ok() )
    {
        return lst;
    }
    rep.final_weights_hash = hash_weights_fnv1a( current_w );
    if ( out_final_weights != nullptr )
    {
        *out_final_weights = current_w;
    }
    if ( out_timed_out || out_aborted )
    {
        out = rep;
        return {};
    }
    const Status fend_st = finalize_learning_branch_eval_end(
        backend, work_snap, current_w, ctx, out_timed_out, out_aborted, rep );
    if ( !fend_st.ok() )
    {
        return fend_st;
    }
    out = rep;
    return {};
}

inline Status run_one_control_step( biocore::CpuNeonFp64Backend& backend,
                                    biocore::CpuRollbackState& work_snap,
                                    std::vector<double>& current_w,
                                    const P6aLayout& layout,
                                    const learnability_probe::ProbeConfig& cfg,
                                    const Situation sit,
                                    const bool gate_enabled,
                                    const double da_delta,
                                    uint64_t& rng,
                                    uint64_t& async_rng,
                                    double& sum_trial_ms,
                                    uint64_t& timed_trials,
                                    ControlRunReport& rep )
{
    SingleTrialResult tr {};
    const Status st = run_single_p6a_trial(
        backend, work_snap, current_w, layout, cfg, sit,
        gate_enabled, true, da_delta, rng, async_rng, tr );
    if ( !st.ok() )
    {
        return st;
    }
    read_all_w_curr( backend, current_w );
    audit_all_weights( current_w, rep.any_non_finite, rep.weight_out_of_bounds );
    rep.nonzero_flags += tr.nonzero_flags;
    rep.any_non_finite = rep.any_non_finite || tr.any_non_finite;
    sum_trial_ms += tr.elapsed_ms;
    ++timed_trials;
    return {};
}

inline Status run_control_pairs_loop( biocore::CpuNeonFp64Backend& backend,
                                      biocore::CpuRollbackState& work_snap,
                                      std::vector<double>& current_w,
                                      const P6aLayout& layout,
                                      const P6aConfig& cfg,
                                      const bool gate_enabled,
                                      const double da_a,
                                      const double da_b,
                                      const uint64_t train_rng_seed,
                                      const uint64_t train_async_seed,
                                      const PerfClock::time_point t_start,
                                      bool& out_timed_out,
                                      bool& out_aborted,
                                      ControlRunReport& rep )
{
    uint64_t rng = train_rng_seed;
    uint64_t async_rng = train_async_seed;
    double sum_trial_ms = 0.0;
    uint64_t timed_trials = 0uLL;

    for ( uint32_t p = 0u; p < cfg.control_pairs; ++p )
    {
        if ( is_deadline_reached( t_start, cfg.timeout_sec ) )
        {
            out_timed_out = true;
            break;
        }
        const Status sta = run_one_control_step(
            backend, work_snap, current_w, layout, cfg.base, Situation::kA,
            gate_enabled, da_a, rng, async_rng, sum_trial_ms, timed_trials, rep );
        if ( !sta.ok() )
        {
            return sta;
        }
        if ( has_runtime_safety_breach( rep.nonzero_flags, rep.any_non_finite, rep.weight_out_of_bounds ) )
        {
            out_aborted = true;
            break;
        }
        const Status stb = run_one_control_step(
            backend, work_snap, current_w, layout, cfg.base, Situation::kB,
            gate_enabled, da_b, rng, async_rng, sum_trial_ms, timed_trials, rep );
        if ( !stb.ok() )
        {
            return stb;
        }
        rep.completed_pairs = p + 1u;
        if ( has_runtime_safety_breach( rep.nonzero_flags, rep.any_non_finite, rep.weight_out_of_bounds ) )
        {
            out_aborted = true;
            break;
        }
    }
    if ( timed_trials > 0uLL )
    {
        rep.mean_trial_ms = sum_trial_ms / static_cast<double>( timed_trials );
    }
    return {};
}

inline void summarize_control_weight_deltas( const std::vector<double>& init_w_curr,
                                             const std::vector<double>& current_w,
                                             uint32_t& out_changed_synapses,
                                             double& out_max_abs_delta ) noexcept
{
    uint32_t changed = 0u;
    double max_abs = 0.0;
    for ( std::size_t s = 0u; s < init_w_curr.size(); ++s )
    {
        const uint64_t b0 = core::bit_cast<uint64_t>( init_w_curr[s] );
        const uint64_t b1 = core::bit_cast<uint64_t>( current_w[s] );
        if ( b0 != b1 )
        {
            ++changed;
        }
        const double d = std::abs( current_w[s] - init_w_curr[s] );
        max_abs = std::max( max_abs, d );
    }
    out_changed_synapses = changed;
    out_max_abs_delta = max_abs;
}

inline Status run_control_branch( const std::vector<uint8_t>& gen0_bytes,
                                  const P6aLayout& layout,
                                  const P6aConfig& cfg,
                                  const std::string& name,
                                  const bool gate_enabled,
                                  const double da_a,
                                  const double da_b,
                                  const uint64_t train_rng_seed,
                                  const uint64_t train_async_seed,
                                  const PerfClock::time_point t_start,
                                  bool& out_timed_out,
                                  bool& out_aborted,
                                  ControlRunReport& out )
{
    ControlRunReport rep {};
    rep.name = name;
    rep.gate_enabled = gate_enabled;
    rep.da_a = da_a;
    rep.da_b = da_b;
    rep.requested_pairs = cfg.control_pairs;

    biocore::CpuNeonFp64Backend backend;
    biocore::CpuRollbackState work_snap {};
    std::vector<double> init_w_curr;
    const Status pst = prepare_p6a_warmed_snapshot( gen0_bytes, layout, cfg, backend, work_snap, init_w_curr );
    if ( !pst.ok() )
    {
        return pst;
    }
    std::vector<double> current_w = init_w_curr;
    const Status lst = run_control_pairs_loop(
        backend, work_snap, current_w, layout, cfg, gate_enabled,
        da_a, da_b, train_rng_seed, train_async_seed, t_start,
        out_timed_out, out_aborted, rep );
    if ( !lst.ok() )
    {
        return lst;
    }
    summarize_control_weight_deltas( init_w_curr, current_w, rep.changed_synapses, rep.max_abs_delta_all );
    rep.bit_exact_unchanged = ( rep.changed_synapses == 0u );
    rep.completed = !out_timed_out && !out_aborted;
    out = rep;
    return {};
}

inline Status prepare_learned_backend( const std::vector<uint8_t>& gen0_bytes,
                                       const P6aLayout& layout,
                                       const learnability_probe::ProbeConfig& cfg,
                                       const std::vector<double>& learned_w_curr,
                                       const double bias_na,
                                       biocore::CpuNeonFp64Backend& backend )
{
    const Status ist = backend.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() );
    if ( !ist.ok() )
    {
        return ist;
    }
    const Status tst = backend.set_synaptic_decay_tau_ms( cfg.tau_syn_ms );
    if ( !tst.ok() )
    {
        return tst;
    }
    const Status gst = backend.set_axial_conductance( cfg.axial_conductance );
    if ( !gst.ok() )
    {
        return gst;
    }
    if ( learned_w_curr.size() != backend.active_synapses() )
    {
        return make_status( Errc::Invalid, "p6a_learned_weights_size_mismatch" );
    }
    for ( std::size_t s = 0u; s < learned_w_curr.size(); ++s )
    {
        backend.debug_set_synapse_weight_raw( s, learned_w_curr[s] );
    }
    std::vector<uint16_t> stim_idx;
    std::vector<float> stim_cur;
    learnability_probe::build_stim_buffers( layout.base, false, 0.0, bias_na, stim_idx, stim_cur );
    const biocore::SensorySpikeBatch warm_batch {
        stim_idx.empty() ? nullptr : stim_idx.data(),
        stim_idx.size(),
        stim_cur.empty() ? nullptr : stim_cur.data(),
        stim_cur.size()
    };
    biocore::FastStepConfig fcfg = learnability_probe::make_readonly_step_config( cfg );
    learnability_probe::TrialSpikes warm_sp {};
    return learnability_probe::step_ticks_window(
        backend, warm_batch, fcfg, cfg.fused_k, cfg.warmup_ticks, layout.base, false, warm_sp );
}

inline Status run_post_learn_silence( const std::vector<uint8_t>& gen0_bytes,
                                      const P6aLayout& layout,
                                      const learnability_probe::ProbeConfig& cfg,
                                      const std::vector<double>& learned_w_curr,
                                      PostLearnSilenceReport& out )
{
    PostLearnSilenceReport rep {};
    rep.bias_na = cfg.p2_bias_na;
    biocore::CpuNeonFp64Backend backend;
    const Status pst = prepare_learned_backend( gen0_bytes, layout, cfg, learned_w_curr, cfg.p2_bias_na, backend );
    if ( !pst.ok() )
    {
        return pst;
    }
    std::vector<uint16_t> stim_idx;
    std::vector<float> stim_cur;
    learnability_probe::build_stim_buffers( layout.base, false, 0.0, cfg.p2_bias_na, stim_idx, stim_cur );
    const biocore::SensorySpikeBatch batch {
        stim_idx.empty() ? nullptr : stim_idx.data(),
        stim_idx.size(),
        stim_cur.empty() ? nullptr : stim_cur.data(),
        stim_cur.size()
    };
    biocore::FastStepConfig fcfg = learnability_probe::make_readonly_step_config( cfg );
    std::vector<uint8_t> fired_mask( layout.exc_readout_neurons.size(), 0u );
    std::vector<uint32_t> all_neurons( backend.active_neurons() );
    for ( uint32_t n = 0u; n < backend.active_neurons(); ++n )
    {
        all_neurons[n] = n;
    }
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
        const biocore::BioInvariantTelemetry& tel = backend.last_invariant_telemetry();
        rep.flags |= tel.flags;
        if ( !std::isfinite( tel.max_abs_vm ) )
        {
            rep.any_non_finite = true;
        }
        rep.all_neuron_spikes += learnability_probe::count_group_spikes_in_window( backend, all_neurons, step_k );
        rep.exc_readout_spikes += mark_exc_readout_spikes_in_window(
            backend, layout.exc_readout_neurons, step_k, fired_mask );
        done += step_k;
    }
    rep.completed = true;
    rep.passed = ( rep.all_neuron_spikes == 0uLL ) && ( rep.flags == 0u ) && !rep.any_non_finite;
    out = rep;
    return {};
}

inline Status run_post_learn_runaway_regime( const std::vector<uint8_t>& gen0_bytes,
                                             const P6aLayout& layout,
                                             const learnability_probe::ProbeConfig& cfg,
                                             const std::vector<double>& learned_w_curr,
                                             const double bias_na,
                                             const std::vector<uint32_t>& all_neurons,
                                             learnability_probe::RunawayRegimeReport& out )
{
    biocore::CpuNeonFp64Backend backend;
    const Status pst = prepare_learned_backend( gen0_bytes, layout, cfg, learned_w_curr, bias_na, backend );
    if ( !pst.ok() )
    {
        return pst;
    }
    std::vector<uint16_t> stim_idx;
    std::vector<float> stim_cur;
    learnability_probe::build_stim_buffers( layout.base, true, cfg.input_current_na, bias_na, stim_idx, stim_cur );
    const biocore::SensorySpikeBatch stim_batch {
        stim_idx.empty() ? nullptr : stim_idx.data(),
        stim_idx.size(),
        stim_cur.empty() ? nullptr : stim_cur.data(),
        stim_cur.size()
    };
    std::vector<uint16_t> post_idx;
    std::vector<float> post_cur;
    learnability_probe::build_stim_buffers( layout.base, false, 0.0, bias_na, post_idx, post_cur );
    const biocore::SensorySpikeBatch post_batch {
        post_idx.empty() ? nullptr : post_idx.data(),
        post_idx.size(),
        post_cur.empty() ? nullptr : post_cur.data(),
        post_cur.size()
    };
    biocore::FastStepConfig fcfg = learnability_probe::make_readonly_step_config( cfg );

    learnability_probe::RunawayRegimeReport rep {};
    rep.bias_na = bias_na;
    rep.weight = summarize_synapse_weights( learned_w_curr, layout.base.target_exc_synapses ).mean;
    rep.stim_ticks = cfg.ticks_per_trial;
    rep.post_stim_ticks = learnability_probe::kRunawayPostStimTicks;
    rep.tail_ticks = learnability_probe::kRunawayTailTicks;

    uint64_t ignored_tail = 0uLL;
    const Status st1 = learnability_probe::step_all_network_window(
        backend, stim_batch, fcfg, cfg.fused_k, rep.stim_ticks, 0u, all_neurons,
        rep.stim_spikes, ignored_tail, rep.peak_rate_hz_stim, rep.invariant_flags, rep.max_abs_vm_mv );
    if ( !st1.ok() )
    {
        return st1;
    }
    const Status st2 = learnability_probe::step_all_network_window(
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

inline Status run_post_learn_runaway( const std::vector<uint8_t>& gen0_bytes,
                                      const P6aLayout& layout,
                                      const learnability_probe::ProbeConfig& cfg,
                                      const std::vector<double>& learned_w_curr,
                                      learnability_probe::RunawayCheckReport& out )
{
    learnability_probe::RunawayCheckReport rep {};
    rep.tau_syn_ms = cfg.tau_syn_ms;
    rep.charge_scale_factor = ( cfg.tau_syn_ms > 0.0 )
                                  ? ( 1.0 / ( 1.0 - std::exp( -cfg.dt_ms / cfg.tau_syn_ms ) ) )
                                  : 1.0;
    std::vector<uint32_t> all_neurons( 256u );
    for ( uint32_t n = 0u; n < 256u; ++n )
    {
        all_neurons[n] = n;
    }
    for ( const double bias : learnability_probe::kRunawayBiasGridNa )
    {
        learnability_probe::RunawayRegimeReport reg {};
        const Status st = run_post_learn_runaway_regime(
            gen0_bytes, layout, cfg, learned_w_curr, bias, all_neurons, reg );
        if ( !st.ok() )
        {
            return st;
        }
        if ( reg.runaway )
        {
            rep.any_runaway = true;
        }
        rep.regimes.push_back( reg );
    }
    if ( !rep.regimes.empty() )
    {
        rep.default_weight = rep.regimes.front();
        rep.high_weight = rep.regimes.back();
    }
    out = rep;
    return {};
}

inline void check_learning_run_stop_flags( const LearningRunReport& run,
                                           const bool reverse_direction,
                                           const bool is_p6b_mode,
                                           P6aStopFlags& sf ) noexcept
{
    if ( run.ref_1000_checked && !run.ref_1000_matched )
    {
        sf.ref_1000_mismatch = true;
    }
    if ( !run.completed )
    {
        return;
    }
    const bool dir_ok = reverse_direction
                            ? ( ( run.eval_end.w_b.mean > run.eval_0.w_b.mean ) &&
                                ( run.eval_end.w_a.mean < run.eval_0.w_a.mean ) )
                            : ( ( run.eval_end.w_a.mean > run.eval_0.w_a.mean ) &&
                                ( run.eval_end.w_b.mean < run.eval_0.w_b.mean ) );
    const double signed_gap = reverse_direction
                                  ? ( run.eval_end.w_b.mean - run.eval_end.w_a.mean )
                                  : run.eval_end.weight_gap_a_minus_b;
    const bool gap_ok = is_p6b_mode
                            ? ( signed_gap >= kP6bMinWeightGap )
                            : ( ( signed_gap >= kExpectedGapMin ) && ( signed_gap <= kExpectedGapMax ) );
    sf.weight_direction_wrong = sf.weight_direction_wrong || !dir_ok;
    sf.weight_gap_out_of_range = sf.weight_gap_out_of_range || !gap_ok;
    if ( is_p6b_mode )
    {
        const PairedDiffStats& pd = run.eval_end.paired_diff_change;
        const bool o3_ok = reverse_direction
                               ? ( ( pd.change <= -kP6bMinRespDiffChange ) && ( pd.ci95_high < 0.0 ) )
                               : ( ( pd.change >= kP6bMinRespDiffChange ) && ( pd.ci95_low > 0.0 ) );
        sf.resp_diff_change_below_threshold = sf.resp_diff_change_below_threshold || !o3_ok;
    }
    sf.input_spikes_drift_gt_5pct = sf.input_spikes_drift_gt_5pct ||
                                    !( run.input_spike_drift_a_frac <= kMaxInputSpikeDriftFrac ) ||
                                    !( run.input_spike_drift_b_frac <= kMaxInputSpikeDriftFrac );
}

inline std::string criterion_status_str( const bool ran, const bool passed )
{
    if ( !ran )
    {
        return "NOT_RUN";
    }
    return passed ? "PASS" : "FAIL";
}

inline void populate_p6b_criteria( P6aReport& rep )
{
    const P6aStopFlags& sf = rep.stop_flags;
    const bool both_lr = rep.forward.completed && rep.reverse.completed;
    const bool both_ctrl = rep.control_da_zero.completed && rep.control_gate_zero.completed;
    const bool safety_done = rep.silence.completed && rep.runaway_completed &&
                             rep.silence_rev.completed && rep.runaway_rev_completed && both_lr;
    const bool safety_ok = !sf.flags_nonzero && !sf.non_finite && !sf.weight_out_of_bounds &&
                           !sf.silence_spikes_nonzero && !sf.runaway_not_stable &&
                           !sf.input_spikes_drift_gt_5pct;
    const bool safety_failed = sf.flags_nonzero || sf.non_finite || sf.weight_out_of_bounds ||
                               sf.silence_spikes_nonzero || sf.runaway_not_stable ||
                               sf.input_spikes_drift_gt_5pct;
    rep.criteria.o1_weight_direction =
        criterion_status_str( both_lr || sf.weight_direction_wrong, !sf.weight_direction_wrong );
    rep.criteria.o2_weight_gap =
        criterion_status_str( both_lr || sf.weight_gap_out_of_range, !sf.weight_gap_out_of_range );
    rep.criteria.o3_resp_diff_change =
        criterion_status_str( both_lr || sf.resp_diff_change_below_threshold, !sf.resp_diff_change_below_threshold );
    rep.criteria.o4_6d_dual_seed = "NOT_RUN";
    rep.criteria.o5_controls = criterion_status_str( both_ctrl || sf.control_weights_changed, !sf.control_weights_changed );
    rep.criteria.o6_safety = criterion_status_str( safety_done || safety_failed, safety_ok );
}

inline void finalize_p6a_verdict( P6aReport& rep )
{
    P6aStopFlags& sf = rep.stop_flags;
    sf.flags_nonzero = ( rep.forward.nonzero_flags != 0u ) || ( rep.reverse.nonzero_flags != 0u ) ||
                       ( rep.control_da_zero.nonzero_flags != 0u ) || ( rep.control_gate_zero.nonzero_flags != 0u ) ||
                       ( rep.silence.flags != 0u ) || ( rep.silence_rev.flags != 0u );
    sf.non_finite = rep.forward.any_non_finite || rep.reverse.any_non_finite ||
                    rep.control_da_zero.any_non_finite || rep.control_gate_zero.any_non_finite ||
                    rep.silence.any_non_finite || rep.silence_rev.any_non_finite;
    // Weight bounds [0.01, 4.0] cover all 1024 synapses (non-target 940 synapses may legitimately
    // plasticize under global DA x STDP; max/mean_other_synapse_delta are reported diagnostics).
    sf.weight_out_of_bounds = rep.forward.weight_out_of_bounds || rep.reverse.weight_out_of_bounds ||
                              rep.control_da_zero.weight_out_of_bounds || rep.control_gate_zero.weight_out_of_bounds;
    sf.silence_spikes_nonzero = ( rep.silence.completed && !rep.silence.passed ) ||
                                ( rep.silence_rev.completed && !rep.silence_rev.passed );
    sf.runaway_not_stable = ( rep.runaway_completed && rep.runaway.any_runaway ) ||
                            ( rep.runaway_rev_completed && rep.runaway_rev.any_runaway );
    sf.control_weights_changed = ( rep.control_da_zero.completed && !rep.control_da_zero.bit_exact_unchanged ) ||
                                 ( rep.control_gate_zero.completed && !rep.control_gate_zero.bit_exact_unchanged );

    check_learning_run_stop_flags( rep.forward, false, rep.is_p6b_mode, sf );
    check_learning_run_stop_flags( rep.reverse, true, rep.is_p6b_mode, sf );
    populate_p6b_criteria( rep );

    const bool any_stop = sf.flags_nonzero || sf.non_finite || sf.weight_out_of_bounds ||
                          sf.silence_spikes_nonzero || sf.runaway_not_stable ||
                          sf.control_weights_changed || sf.weight_direction_wrong ||
                          sf.weight_gap_out_of_range || sf.resp_diff_change_below_threshold ||
                          sf.ref_1000_mismatch || sf.input_spikes_drift_gt_5pct;
    const bool all_done = rep.forward.completed && rep.reverse.completed &&
                          rep.control_da_zero.completed && rep.control_gate_zero.completed &&
                          rep.silence.completed && rep.runaway_completed &&
                          rep.silence_rev.completed && rep.runaway_rev_completed;
    rep.incomplete = sf.timeout_exceeded || !all_done;
    // N4: A triggered stop condition MUST produce FAIL and never be masked by INCOMPLETE.
    if ( any_stop )
    {
        rep.overall_pass = false;
        rep.verdict = "FAIL";
        return;
    }
    if ( rep.incomplete )
    {
        rep.overall_pass = false;
        rep.verdict = "INCOMPLETE";
        return;
    }
    rep.overall_pass = true;
    rep.verdict = "PASS";
}

inline Status run_post_learn_safety_one( const std::vector<uint8_t>& gen0_bytes,
                                         const P6aLayout& layout,
                                         const P6aConfig& cfg,
                                         const std::vector<double>& learned_w,
                                         const PerfClock::time_point t_start,
                                         bool& timed_out,
                                         PostLearnSilenceReport& out_silence,
                                         learnability_probe::RunawayCheckReport& out_runaway,
                                         bool& out_runaway_completed )
{
    if ( timed_out || learned_w.empty() )
    {
        return {};
    }
    if ( is_deadline_reached( t_start, cfg.timeout_sec ) )
    {
        timed_out = true;
        return {};
    }
    const Status sst = run_post_learn_silence( gen0_bytes, layout, cfg.base, learned_w, out_silence );
    if ( !sst.ok() )
    {
        return sst;
    }
    if ( is_deadline_reached( t_start, cfg.timeout_sec ) )
    {
        timed_out = true;
        return {};
    }
    const Status rw_st = run_post_learn_runaway( gen0_bytes, layout, cfg.base, learned_w, out_runaway );
    if ( !rw_st.ok() )
    {
        return rw_st;
    }
    out_runaway_completed = true;
    return {};
}

inline Status run_p6a_controls_and_safety( const std::vector<uint8_t>& gen0_bytes,
                                           const P6aLayout& layout,
                                           const P6aConfig& cfg,
                                           const std::vector<double>& learned_fwd_weights,
                                           const std::vector<double>& learned_rev_weights,
                                           const PerfClock::time_point t_start,
                                           bool& timed_out,
                                           bool& aborted,
                                           P6aReport& rep )
{
    if ( !timed_out && !aborted )
    {
        const Status c1st = run_control_branch(
            gen0_bytes, layout, cfg, "control_da_zero", true, 0.0, 0.0,
            rep.seeds.ctrl_da_rng, rep.seeds.ctrl_da_async, t_start, timed_out, aborted, rep.control_da_zero );
        if ( !c1st.ok() )
        {
            return c1st;
        }
    }
    if ( !timed_out && !aborted )
    {
        const Status c2st = run_control_branch(
            gen0_bytes, layout, cfg, "control_gate_zero", false, cfg.da_magnitude, -cfg.da_magnitude,
            rep.seeds.ctrl_gate_rng, rep.seeds.ctrl_gate_async, t_start, timed_out, aborted, rep.control_gate_zero );
        if ( !c2st.ok() )
        {
            return c2st;
        }
    }
    if ( !aborted )
    {
        const Status sf_fwd = run_post_learn_safety_one(
            gen0_bytes, layout, cfg, learned_fwd_weights, t_start, timed_out,
            rep.silence, rep.runaway, rep.runaway_completed );
        if ( !sf_fwd.ok() )
        {
            return sf_fwd;
        }
        const Status sf_rev = run_post_learn_safety_one(
            gen0_bytes, layout, cfg, learned_rev_weights, t_start, timed_out,
            rep.silence_rev, rep.runaway_rev, rep.runaway_rev_completed );
        if ( !sf_rev.ok() )
        {
            return sf_rev;
        }
    }
    rep.stop_flags.timeout_exceeded = timed_out;
    const double f_ms = rep.forward.mean_trial_ms;
    const double r_ms = rep.reverse.mean_trial_ms;
    const uint32_t cnt = ( ( f_ms > 0.0 ) ? 1u : 0u ) + ( ( r_ms > 0.0 ) ? 1u : 0u );
    rep.mean_trial_ms = ( cnt > 0u ) ? ( ( f_ms + r_ms ) / static_cast<double>( cnt ) ) : 0.0;
    return {};
}

inline Status run_p6a_stdp_probe( const std::vector<uint8_t>& gen0_bytes,
                                  const uint64_t gen0_seed,
                                  const P6aConfig& cfg,
                                  P6aReport& out )
{
    const Status vst = validate_p6a_config( cfg );
    if ( !vst.ok() )
    {
        return vst;
    }
    const PerfClock::time_point t_start = PerfClock::now();

    biocore::CpuNeonFp64Backend probe_backend;
    const Status ist = probe_backend.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() );
    if ( !ist.ok() )
    {
        return ist;
    }
    P6aLayout layout {};
    const Status lst = build_p6a_layout( probe_backend.active_neurons(), probe_backend.active_synapses(), layout );
    if ( !lst.ok() )
    {
        return lst;
    }

    P6aReport rep {};
    rep.is_p6b_mode = cfg.is_p6b_mode;
    rep.gen0_sha256 = learnability_probe::sha256_hex( gen0_bytes.data(), gen0_bytes.size() );
    rep.seeds = derive_p6a_seeds( gen0_seed, cfg.base.rng_seed );
    rep.exc_readout_count = static_cast<uint32_t>( layout.exc_readout_neurons.size() );
    rep.synapses_a_count = static_cast<uint32_t>( layout.synapses_a.size() );
    rep.synapses_b_count = static_cast<uint32_t>( layout.synapses_b.size() );
    rep.other_synapses_count = static_cast<uint32_t>( layout.other_synapses.size() );

    bool timed_out = false;
    bool aborted = false;
    std::vector<double> learned_fwd_weights;
    std::vector<double> learned_rev_weights;

    const Status fst = run_learning_branch(
        gen0_bytes, layout, cfg, rep.seeds, "forward", cfg.da_magnitude, -cfg.da_magnitude,
        rep.seeds.fwd_rng, rep.seeds.fwd_async, t_start, timed_out, aborted, &learned_fwd_weights, rep.forward );
    if ( !fst.ok() )
    {
        return fst;
    }
    if ( !timed_out && !aborted )
    {
        const Status rst = run_learning_branch(
            gen0_bytes, layout, cfg, rep.seeds, "reverse", -cfg.da_magnitude, cfg.da_magnitude,
            rep.seeds.rev_rng, rep.seeds.rev_async, t_start, timed_out, aborted, &learned_rev_weights, rep.reverse );
        if ( !rst.ok() )
        {
            return rst;
        }
    }
    const Status cs_st = run_p6a_controls_and_safety(
        gen0_bytes, layout, cfg, learned_fwd_weights, learned_rev_weights, t_start, timed_out, aborted, rep );
    if ( !cs_st.ok() )
    {
        return cs_st;
    }
    finalize_p6a_verdict( rep );
    out = rep;
    return {};
}

inline void write_json_num_prec( std::ostream& os, const double v, const int prec )
{
    if ( !std::isfinite( v ) )
    {
        os << "null";
        return;
    }
    os << std::fixed << std::setprecision( prec ) << v;
}

inline void write_weight_summary_json( std::ostream& os, const WeightSummary& ws )
{
    os << "{\"mean\":";
    write_json_num_prec( os, ws.mean, 8 );
    os << ",\"min\":";
    write_json_num_prec( os, ws.min_val, 8 );
    os << ",\"max\":";
    write_json_num_prec( os, ws.max_val, 8 );
    os << "}";
}

inline void write_paired_diff_json( std::ostream& os, const PairedDiffStats& pd )
{
    os << R"({"change":)";
    write_json_num_prec( os, pd.change, 6 );
    os << R"(,"se":)";
    write_json_num_prec( os, pd.se, 6 );
    os << R"(,"ci95_low":)";
    write_json_num_prec( os, pd.ci95_low, 6 );
    os << R"(,"ci95_high":)";
    write_json_num_prec( os, pd.ci95_high, 6 );
    os << R"(,"excludes_zero":)" << learnability_probe::json_bool( pd.excludes_zero ) << "}";
}

inline void write_eval_point_json( std::ostream& os, const EvalPointReport& ep )
{
    os << R"({"pair_index":)" << ep.pair_index << R"(,"w_a":)";
    write_weight_summary_json( os, ep.w_a );
    os << R"(,"w_b":)";
    write_weight_summary_json( os, ep.w_b );
    os << R"(,"weight_gap_a_minus_b":)";
    write_json_num_prec( os, ep.weight_gap_a_minus_b, 8 );
    os << R"(,"resp_frac_a":)";
    learnability_probe::write_stats_json( os, ep.resp_frac_a );
    os << R"(,"resp_frac_b":)";
    learnability_probe::write_stats_json( os, ep.resp_frac_b );
    os << R"(,"resp_diff_a_minus_b":)";
    write_json_num_prec( os, ep.resp_diff_a_minus_b, 6 );
    os << R"(,"paired_diff_change":)";
    write_paired_diff_json( os, ep.paired_diff_change );
    os << R"(,"max_other_synapse_delta":)";
    write_json_num_prec( os, ep.max_other_synapse_delta, 9 );
    os << R"(,"mean_other_synapse_delta":)";
    write_json_num_prec( os, ep.mean_other_synapse_delta, 9 );
    os << R"(,"weights_hash":")" << learnability_probe::format_seed_hex( ep.weights_hash ) << R"(",)"
       << R"("input_spikes_a":)";
    learnability_probe::write_stats_json( os, ep.input_spikes_a );
    os << R"(,"input_spikes_b":)";
    learnability_probe::write_stats_json( os, ep.input_spikes_b );
    os << R"(,"nonzero_flags":)" << ep.nonzero_flags
       << R"(,"any_non_finite":)" << learnability_probe::json_bool( ep.any_non_finite ) << "}";
}

inline void write_learning_run_json( std::ostream& os, const LearningRunReport& lr )
{
    os << R"({"name":)";
    learnability_probe::write_json_escaped( os, lr.name );
    os << R"(,"da_a":)";
    write_json_num_prec( os, lr.da_a, 4 );
    os << R"(,"da_b":)";
    write_json_num_prec( os, lr.da_b, 4 );
    os << R"(,"requested_pairs":)" << lr.requested_pairs
       << R"(,"completed_pairs":)" << lr.completed_pairs
       << R"(,"completed":)" << learnability_probe::json_bool( lr.completed )
       << R"(,"aborted_early":)" << learnability_probe::json_bool( lr.aborted_early )
       << R"(,"ref_1000_checked":)" << learnability_probe::json_bool( lr.ref_1000_checked )
       << R"(,"ref_1000_matched":)"
       << ( lr.ref_1000_checked ? learnability_probe::json_bool( lr.ref_1000_matched ) : R"("NOT_RUN")" )
       << R"(,"eval_0":)";
    write_eval_point_json( os, lr.eval_0 );
    os << R"(,"eval_end":)";
    write_eval_point_json( os, lr.eval_end );
    os << R"(,"checkpoints":[)";
    for ( std::size_t i = 0u; i < lr.checkpoints.size(); ++i )
    {
        if ( i > 0u )
        {
            os << ",";
        }
        write_eval_point_json( os, lr.checkpoints[i] );
    }
    os << R"(],"max_other_synapse_delta":)";
    write_json_num_prec( os, lr.max_other_synapse_delta, 9 );
    os << R"(,"mean_other_synapse_delta":)";
    write_json_num_prec( os, lr.mean_other_synapse_delta, 9 );
    os << R"(,"mean_e_ij_per_trial":)";
    write_json_num_prec( os, lr.mean_e_ij_per_trial, 9 );
    os << R"json(,"mean_e_ij_note":"derived_from_delta_w: delta_w / (lr * da)")json"
       << R"(,"mean_delta_w_per_trial":)";
    write_json_num_prec( os, lr.mean_delta_w_per_trial, 9 );
    os << R"(,"input_spike_drift_a_frac":)";
    write_json_num_prec( os, lr.input_spike_drift_a_frac, 6 );
    os << R"(,"input_spike_drift_b_frac":)";
    write_json_num_prec( os, lr.input_spike_drift_b_frac, 6 );
    os << R"(,"mean_trial_ms":)";
    write_json_num_prec( os, lr.mean_trial_ms, 4 );
    os << R"(,"nonzero_flags":)" << lr.nonzero_flags
       << R"(,"any_non_finite":)" << learnability_probe::json_bool( lr.any_non_finite )
       << R"(,"weight_out_of_bounds":)" << learnability_probe::json_bool( lr.weight_out_of_bounds )
       << R"(,"final_weights_hash":")" << learnability_probe::format_seed_hex( lr.final_weights_hash ) << "\"}";
}

inline void write_control_run_json( std::ostream& os, const ControlRunReport& cr )
{
    os << R"({"name":)";
    learnability_probe::write_json_escaped( os, cr.name );
    os << R"(,"gate_enabled":)" << learnability_probe::json_bool( cr.gate_enabled )
       << R"(,"da_a":)";
    write_json_num_prec( os, cr.da_a, 4 );
    os << R"(,"da_b":)";
    write_json_num_prec( os, cr.da_b, 4 );
    os << R"(,"requested_pairs":)" << cr.requested_pairs
       << R"(,"completed_pairs":)" << cr.completed_pairs
       << R"(,"completed":)" << learnability_probe::json_bool( cr.completed )
       << R"(,"max_abs_delta_all":)";
    write_json_num_prec( os, cr.max_abs_delta_all, 12 );
    os << R"(,"changed_synapses":)" << cr.changed_synapses
       << R"(,"bit_exact_unchanged":)" << learnability_probe::json_bool( cr.bit_exact_unchanged )
       << R"(,"mean_trial_ms":)";
    write_json_num_prec( os, cr.mean_trial_ms, 4 );
    os << R"(,"nonzero_flags":)" << cr.nonzero_flags
       << R"(,"any_non_finite":)" << learnability_probe::json_bool( cr.any_non_finite )
       << R"(,"weight_out_of_bounds":)" << learnability_probe::json_bool( cr.weight_out_of_bounds ) << "}";
}

inline void write_p6a_seeds_json( std::ostream& os, const P6aSeeds& s )
{
    os << R"({"gen0_seed":")" << learnability_probe::format_seed_hex( s.gen0_seed )
       << R"(","master_seed":")" << learnability_probe::format_seed_hex( s.master_seed )
       << R"(","eval_a_rng":")" << learnability_probe::format_seed_hex( s.eval_a_rng )
       << R"(","eval_a_async":")" << learnability_probe::format_seed_hex( s.eval_a_async )
       << R"(","eval_b_rng":")" << learnability_probe::format_seed_hex( s.eval_b_rng )
       << R"(","eval_b_async":")" << learnability_probe::format_seed_hex( s.eval_b_async )
       << R"(","fwd_rng":")" << learnability_probe::format_seed_hex( s.fwd_rng )
       << R"(","fwd_async":")" << learnability_probe::format_seed_hex( s.fwd_async )
       << R"(","rev_rng":")" << learnability_probe::format_seed_hex( s.rev_rng )
       << R"(","rev_async":")" << learnability_probe::format_seed_hex( s.rev_async )
       << R"(","ctrl_da_rng":")" << learnability_probe::format_seed_hex( s.ctrl_da_rng )
       << R"(","ctrl_da_async":")" << learnability_probe::format_seed_hex( s.ctrl_da_async )
       << R"(","ctrl_gate_rng":")" << learnability_probe::format_seed_hex( s.ctrl_gate_rng )
       << R"(","ctrl_gate_async":")" << learnability_probe::format_seed_hex( s.ctrl_gate_async ) << "\"}";
}

inline void write_stop_flags_json( std::ostream& os, const P6aStopFlags& sf )
{
    os << R"({"flags_nonzero":)" << learnability_probe::json_bool( sf.flags_nonzero )
       << R"(,"non_finite":)" << learnability_probe::json_bool( sf.non_finite )
       << R"(,"weight_out_of_bounds":)" << learnability_probe::json_bool( sf.weight_out_of_bounds )
       << R"(,"silence_spikes_nonzero":)" << learnability_probe::json_bool( sf.silence_spikes_nonzero )
       << R"(,"runaway_not_stable":)" << learnability_probe::json_bool( sf.runaway_not_stable )
       << R"(,"control_weights_changed":)" << learnability_probe::json_bool( sf.control_weights_changed )
       << R"(,"weight_direction_wrong":)" << learnability_probe::json_bool( sf.weight_direction_wrong )
       << R"(,"weight_gap_out_of_range":)" << learnability_probe::json_bool( sf.weight_gap_out_of_range )
       << R"(,"resp_diff_change_below_threshold":)" << learnability_probe::json_bool( sf.resp_diff_change_below_threshold )
       << R"(,"ref_1000_mismatch":)" << learnability_probe::json_bool( sf.ref_1000_mismatch )
       << R"(,"input_spikes_drift_gt_5pct":)" << learnability_probe::json_bool( sf.input_spikes_drift_gt_5pct )
       << R"(,"timeout_exceeded":)" << learnability_probe::json_bool( sf.timeout_exceeded ) << "}";
}

inline void write_criteria_json( std::ostream& os, const P6bCriteriaReport& c )
{
    os << R"({"O1":")" << c.o1_weight_direction
       << R"(","O2":")" << c.o2_weight_gap
       << R"(","O3":")" << c.o3_resp_diff_change
       << R"(","O4":")" << c.o4_6d_dual_seed
       << R"(","O5":")" << c.o5_controls
       << R"(","O6":")" << c.o6_safety << R"("})";
}

inline void write_silence_json( std::ostream& os, const PostLearnSilenceReport& sil )
{
    os << R"({ "bias_na": )";
    write_json_num_prec( os, sil.bias_na, 4 );
    os << R"(, "all_neuron_spikes": )" << sil.all_neuron_spikes
       << R"(, "exc_readout_spikes": )" << sil.exc_readout_spikes
       << R"(, "flags": )" << sil.flags
       << R"(, "any_non_finite": )" << learnability_probe::json_bool( sil.any_non_finite )
       << R"(, "passed": )" << learnability_probe::json_bool( sil.passed )
       << R"(, "completed": )" << learnability_probe::json_bool( sil.completed ) << " }";
}

inline void write_runaway_obj_json( std::ostream& os, const learnability_probe::RunawayCheckReport& rw )
{
    os << R"({ "any_runaway": )" << learnability_probe::json_bool( rw.any_runaway )
       << R"(, "verdict": ")" << ( rw.any_runaway ? "RUNAWAY_DETECTED" : "STABLE" ) << R"(", "regimes": [)";
    for ( std::size_t i = 0u; i < rw.regimes.size(); ++i )
    {
        if ( i > 0u )
        {
            os << ",";
        }
        const learnability_probe::RunawayRegimeReport& reg = rw.regimes[i];
        os << R"({"bias_na":)";
        write_json_num_prec( os, reg.bias_na, 2 );
        os << R"(,"w_mean":)";
        write_json_num_prec( os, reg.weight, 6 );
        os << R"(,"stim_spikes":)" << reg.stim_spikes
           << R"(,"post_spikes":)" << reg.post_spikes
           << R"(,"tail_spikes":)" << reg.tail_spikes
           << R"(,"flags":)" << reg.invariant_flags
           << R"(,"runaway":)" << learnability_probe::json_bool( reg.runaway ) << "}";
    }
    os << "] }";
}

inline void write_p6a_config_json( std::ostream& os, const P6aConfig& cfg )
{
    os << R"({"g_axial":)";
    write_json_num_prec( os, cfg.base.axial_conductance, 4 );
    os << R"(,"tau_syn_ms":)";
    write_json_num_prec( os, cfg.base.tau_syn_ms, 4 );
    os << R"(,"bias_na":)";
    write_json_num_prec( os, cfg.base.p2_bias_na, 4 );
    os << R"(,"input_current_na":)";
    write_json_num_prec( os, cfg.base.input_current_na, 4 );
    os << R"(,"async_spread":)";
    write_json_num_prec( os, cfg.base.async_current_spread, 4 );
    os << R"(,"async_max_delay_ms":)";
    write_json_num_prec( os, cfg.base.async_max_delay_ms, 4 );
    os << R"(,"noise_enabled":)" << learnability_probe::json_bool( cfg.base.noise_enabled )
       << R"(,"init_target_weight":)";
    write_json_num_prec( os, cfg.init_target_weight, 4 );
    os << R"(,"warmup_ticks":)" << cfg.base.warmup_ticks
       << R"(,"ticks_per_trial":)" << cfg.base.ticks_per_trial
       << R"(,"train_pairs":)" << cfg.train_pairs
       << R"(,"control_pairs":)" << cfg.control_pairs
       << R"(,"eval_trials_per_sit":)" << cfg.eval_trials_per_sit
       << R"(,"timeout_sec":)";
    write_json_num_prec( os, cfg.timeout_sec, 2 );
    os << R"(,"is_p6b_mode":)" << learnability_probe::json_bool( cfg.is_p6b_mode ) << "}";
}

inline void format_p6a_json( const P6aReport& rep,
                             const P6aConfig& cfg,
                             const P6aJsonMeta& meta,
                             std::ostream& os )
{
    const std::string_view probe_name = resolve_probe_name( rep, meta );
    os << "{\n"
       << R"(  "schema_version": 1,)" << "\n"
       << R"(  "probe": )";
    learnability_probe::write_json_escaped( os, probe_name );
    os << ",\n" << R"(  "commit": )";
    learnability_probe::write_json_escaped( os, meta.commit );
    os << ",\n" << R"(  "gen0_sha256": )";
    learnability_probe::write_json_escaped( os, rep.gen0_sha256 );
    os << ",\n" << R"(  "verdict": )";
    learnability_probe::write_json_escaped( os, rep.verdict );
    os << ",\n" << R"(  "overall_pass": )" << learnability_probe::json_bool( rep.overall_pass ) << ",\n"
       << R"(  "incomplete": )" << learnability_probe::json_bool( rep.incomplete ) << ",\n"
       << R"(  "duration_ms": )";
    write_json_num_prec( os, meta.duration_ms, 3 );
    os << ",\n" << R"(  "duration_sec": )";
    write_json_num_prec( os, meta.duration_sec, 4 );
    os << ",\n" << R"(  "mean_trial_ms": )";
    write_json_num_prec( os, rep.mean_trial_ms, 4 );
    os << ",\n" << R"(  "config": )";
    write_p6a_config_json( os, cfg );
    os << ",\n" << R"(  "layout": { "exc_readout": )" << rep.exc_readout_count
       << R"(, "synapses_a": )" << rep.synapses_a_count
       << R"(, "synapses_b": )" << rep.synapses_b_count
       << R"(, "other_synapses": )" << rep.other_synapses_count << " },\n"
       << R"(  "seeds": )";
    write_p6a_seeds_json( os, rep.seeds );
    os << ",\n" << R"(  "criteria": )";
    write_criteria_json( os, rep.criteria );
    os << ",\n" << R"(  "forward": )";
    write_learning_run_json( os, rep.forward );
    os << ",\n" << R"(  "reverse": )";
    write_learning_run_json( os, rep.reverse );
    os << ",\n" << R"(  "control_da_zero": )";
    write_control_run_json( os, rep.control_da_zero );
    os << ",\n" << R"(  "control_gate_zero": )";
    write_control_run_json( os, rep.control_gate_zero );
    os << ",\n" << R"(  "silence": )";
    write_silence_json( os, rep.silence );
    os << ",\n" << R"(  "silence_reverse": )";
    write_silence_json( os, rep.silence_rev );
    os << ",\n";
    learnability_probe::write_runaway_json( os, rep.runaway );
    os << ",\n" << R"(  "runaway_reverse": )";
    write_runaway_obj_json( os, rep.runaway_rev );
    os << ",\n" << R"(  "stop_flags": )";
    write_stop_flags_json( os, rep.stop_flags );
    os << "\n}\n";
}

inline void format_eval_point_text( std::ostream& os, const EvalPointReport& ep )
{
    os << "  pair=" << ep.pair_index
       << " w_A=" << std::setprecision( 6 ) << ep.w_a.mean
       << " [" << ep.w_a.min_val << ", " << ep.w_a.max_val << "]"
       << " w_B=" << ep.w_b.mean
       << " [" << ep.w_b.min_val << ", " << ep.w_b.max_val << "]"
       << " gap=" << ep.weight_gap_a_minus_b
       << " hash=" << learnability_probe::format_seed_hex( ep.weights_hash ) << "\n";
    os << "    resp_A=" << std::setprecision( 4 ) << ep.resp_frac_a.mean
       << " [" << ep.resp_frac_a.ci95_low << ", " << ep.resp_frac_a.ci95_high << "]"
       << " resp_B=" << ep.resp_frac_b.mean
       << " [" << ep.resp_frac_b.ci95_low << ", " << ep.resp_frac_b.ci95_high << "]"
       << " diff=" << ep.resp_diff_a_minus_b
       << " paired_d=" << ep.paired_diff_change.change
       << " [" << ep.paired_diff_change.ci95_low << ", " << ep.paired_diff_change.ci95_high << "]"
       << " excl0=" << ( ep.paired_diff_change.excludes_zero ? 1 : 0 ) << "\n";
    os << "    other940_max_delta=" << std::setprecision( 8 ) << ep.max_other_synapse_delta
       << " other940_mean_delta=" << ep.mean_other_synapse_delta << "\n";
}

inline void format_learning_run_text( std::ostream& os, const LearningRunReport& lr )
{
    os << "\n[" << lr.name << "] da_a=" << std::fixed << std::setprecision( 2 ) << lr.da_a
       << " da_b=" << lr.da_b << " pairs=" << lr.completed_pairs << "/" << lr.requested_pairs
       << " completed=" << ( lr.completed ? 1 : 0 )
       << " aborted=" << ( lr.aborted_early ? 1 : 0 )
       << " final_hash=" << learnability_probe::format_seed_hex( lr.final_weights_hash ) << "\n";
    if ( lr.ref_1000_checked )
    {
        os << "  ref_1000_check=" << ( lr.ref_1000_matched ? "MATCH" : "MISMATCH" ) << "\n";
    }
    if ( !lr.checkpoints.empty() )
    {
        for ( const EvalPointReport& ep : lr.checkpoints )
        {
            format_eval_point_text( os, ep );
        }
    }
    else
    {
        format_eval_point_text( os, lr.eval_0 );
        format_eval_point_text( os, lr.eval_end );
    }
    os << "  max_other_delta=" << std::setprecision( 8 ) << lr.max_other_synapse_delta
       << " mean_other_delta=" << lr.mean_other_synapse_delta
       << " mean_e_ij=" << lr.mean_e_ij_per_trial << " (derived: delta_w/(lr*da))"
       << " mean_dw=" << lr.mean_delta_w_per_trial
       << " in_drift_A=" << std::setprecision( 4 ) << ( lr.input_spike_drift_a_frac * 100.0 ) << "%"
       << " in_drift_B=" << ( lr.input_spike_drift_b_frac * 100.0 ) << "%"
       << " trial_ms=" << std::setprecision( 3 ) << lr.mean_trial_ms << "\n";
}

inline void format_safety_text( std::ostream& os,
                                const char* const label,
                                const PostLearnSilenceReport& sil,
                                const learnability_probe::RunawayCheckReport& rw )
{
    os << "[post_learn_silence_" << label << "] bias_na=" << std::setprecision( 2 ) << sil.bias_na
       << " all_spikes=" << sil.all_neuron_spikes
       << " exc_readout_spikes=" << sil.exc_readout_spikes
       << " flags=" << sil.flags
       << " passed=" << ( sil.passed ? 1 : 0 ) << "\n";
    os << "[post_learn_runaway_" << label << "] " << ( rw.any_runaway ? "UNSTABLE" : "STABLE" )
       << " regimes=" << rw.regimes.size() << "\n";
    for ( const learnability_probe::RunawayRegimeReport& reg : rw.regimes )
    {
        os << "  bias=" << std::setprecision( 2 ) << reg.bias_na
           << " w_mean=" << std::setprecision( 4 ) << reg.weight
           << " stim=" << reg.stim_spikes << " post=" << reg.post_spikes
           << " tail10ms=" << reg.tail_spikes
           << " max_vm=" << std::setprecision( 2 ) << reg.max_abs_vm_mv
           << " flags=" << reg.invariant_flags << " " << ( reg.runaway ? "UNSTABLE" : "STABLE" ) << "\n";
    }
}

inline void format_p6a_text( std::ostream& os,
                             const P6aReport& rep,
                             const P6aConfig& cfg,
                             const P6aJsonMeta& meta )
{
    const std::string_view title = resolve_probe_name( rep, meta );
    os << title << " CPU STDP x Dopamine Probe (Variant V, in-memory gen-0 copy)\n";
    os << "verdict=" << rep.verdict << " overall_pass=" << ( rep.overall_pass ? 1 : 0 )
       << " incomplete=" << ( rep.incomplete ? 1 : 0 )
       << " duration_sec=" << std::fixed << std::setprecision( 3 ) << meta.duration_sec
       << " mean_trial_ms=" << rep.mean_trial_ms << "\n";
    os << "commit=" << meta.commit << " gen0_sha256=" << rep.gen0_sha256 << "\n";
    os << "config: g_axial=" << std::setprecision( 2 ) << cfg.base.axial_conductance
       << " tau_syn_ms=" << cfg.base.tau_syn_ms
       << " bias_na=" << cfg.base.p2_bias_na
       << " init_w=" << cfg.init_target_weight
       << " train_pairs=" << cfg.train_pairs
       << " ctrl_pairs=" << cfg.control_pairs
       << " eval_trials=" << cfg.eval_trials_per_sit
       << " timeout_sec=" << cfg.timeout_sec << "\n";
    os << "seeds: gen0=" << learnability_probe::format_seed_hex( rep.seeds.gen0_seed )
       << " master=" << learnability_probe::format_seed_hex( rep.seeds.master_seed )
       << " eval_a=(" << learnability_probe::format_seed_hex( rep.seeds.eval_a_rng ) << ","
       << learnability_probe::format_seed_hex( rep.seeds.eval_a_async ) << ")"
       << " eval_b=(" << learnability_probe::format_seed_hex( rep.seeds.eval_b_rng ) << ","
       << learnability_probe::format_seed_hex( rep.seeds.eval_b_async ) << ")\n";
    os << "       fwd=(" << learnability_probe::format_seed_hex( rep.seeds.fwd_rng ) << ","
       << learnability_probe::format_seed_hex( rep.seeds.fwd_async ) << ")"
       << " rev=(" << learnability_probe::format_seed_hex( rep.seeds.rev_rng ) << ","
       << learnability_probe::format_seed_hex( rep.seeds.rev_async ) << ")\n";
    os << "       ctrl_da=(" << learnability_probe::format_seed_hex( rep.seeds.ctrl_da_rng ) << ","
       << learnability_probe::format_seed_hex( rep.seeds.ctrl_da_async ) << ")"
       << " ctrl_gate=(" << learnability_probe::format_seed_hex( rep.seeds.ctrl_gate_rng ) << ","
       << learnability_probe::format_seed_hex( rep.seeds.ctrl_gate_async ) << ")\n";
    os << "\n[criteria]\n"
       << "O1 (weight direction: fwd w_A up/w_B down, rev opposite): " << rep.criteria.o1_weight_direction << "\n"
       << "O2 (weight gap threshold with rule sign): " << rep.criteria.o2_weight_gap << "\n"
       << "O3 (paired delta(resp_A-resp_B) >= +0.08 fwd, <= -0.08 rev, 95% CI excl 0): " << rep.criteria.o3_resp_diff_change << "\n"
       << "O4 (6d cross-seed criterion): " << rep.criteria.o4_6d_dual_seed << "\n"
       << "O5 (controls da=0 and gate=0 bit-exact unchanged): " << rep.criteria.o5_controls << "\n"
       << "O6 (silence=0, RUNAWAY STABLE fwd+rev, flags=0, w in [0.01,4.0], finite, drift<=5%): " << rep.criteria.o6_safety << "\n";
    format_learning_run_text( os, rep.forward );
    format_learning_run_text( os, rep.reverse );
    os << "\n[control_da_zero] pairs=" << rep.control_da_zero.completed_pairs << "/"
       << rep.control_da_zero.requested_pairs
       << " changed=" << rep.control_da_zero.changed_synapses
       << " max_delta=" << std::setprecision( 12 ) << rep.control_da_zero.max_abs_delta_all
       << " bit_exact=" << ( rep.control_da_zero.bit_exact_unchanged ? 1 : 0 ) << "\n";
    os << "[control_gate_zero] pairs=" << rep.control_gate_zero.completed_pairs << "/"
       << rep.control_gate_zero.requested_pairs
       << " changed=" << rep.control_gate_zero.changed_synapses
       << " max_delta=" << std::setprecision( 12 ) << rep.control_gate_zero.max_abs_delta_all
       << " bit_exact=" << ( rep.control_gate_zero.bit_exact_unchanged ? 1 : 0 ) << "\n";
    format_safety_text( os, "fwd", rep.silence, rep.runaway );
    format_safety_text( os, "rev", rep.silence_rev, rep.runaway_rev );
}

}  // namespace p6a_stdp_probe
