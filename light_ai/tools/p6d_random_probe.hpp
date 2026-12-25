// SPDX-License-Identifier: MIT
// tools/p6d_random_probe.hpp
// PR-PROBE-06 part 6d: random-dopamine negative control (criterion O4) across
// seed 1 and seed 2 using an isolated deterministic DA sign stream.
#pragma once

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#include "p6a_stdp_probe.hpp"

namespace p6d_random_probe
{

inline constexpr uint64_t kSaltRandDaSign = 0xDCE5F403124679BCuLL;
inline constexpr double kP6dMaxAbsWeightGap = 0.006;
inline constexpr double kP6dMaxAbsRespDiffChange = 0.04;
inline constexpr double kP6dDefaultDaMagnitude = p6a_stdp_probe::kDaPos;

struct RandomDaCounts
{
    uint32_t a_pos { 0u };
    uint32_t a_neg { 0u };
    uint32_t b_pos { 0u };
    uint32_t b_neg { 0u };
};

struct P6dConfig
{
    p6a_stdp_probe::P6aConfig base {};
    uint64_t master_seed_1 { p6a_stdp_probe::kDefaultMasterSeed };
    uint64_t master_seed_2 { p6a_stdp_probe::kP6cSeed2MasterSeed };
    double da_magnitude { kP6dDefaultDaMagnitude };
};

struct P6dSeedReport
{
    std::string label;
    uint64_t master_seed { 0uLL };
    uint64_t da_rng_seed { 0uLL };
    p6a_stdp_probe::P6aSeeds seeds {};
    RandomDaCounts da_counts {};
    p6a_stdp_probe::LearningRunReport run {};
    std::vector<std::string> checkpoint_weights_sha256;
    p6a_stdp_probe::PostLearnSilenceReport silence {};
    learnability_probe::RunawayCheckReport runaway {};
    bool runaway_completed { false };
    bool timed_out { false };
    bool o4_gap_ok { false };
    bool o4_resp_ok { false };
    bool o4_pass { false };
    bool safety_done { false };
    bool o6_failed { false };
    bool o6_pass { false };
    std::string o4_verdict { "NOT_RUN" };
    std::string o6_verdict { "NOT_RUN" };
};

struct P6dStopFlags
{
    bool flags_nonzero { false };
    bool non_finite { false };
    bool weight_out_of_bounds { false };
    bool silence_spikes_nonzero { false };
    bool runaway_not_stable { false };
    bool o4_gap_exceeded { false };
    bool o4_resp_diff_exceeded { false };
    bool input_spikes_drift_gt_5pct { false };
    bool timeout_exceeded { false };
};

struct P6dReport
{
    std::string gen0_sha256;
    uint32_t exc_readout_count { 0u };
    uint32_t synapses_a_count { 0u };
    uint32_t synapses_b_count { 0u };
    uint32_t other_synapses_count { 0u };
    P6dSeedReport seed1 {};
    P6dSeedReport seed2 {};
    p6a_stdp_probe::P6bCriteriaReport criteria {};
    P6dStopFlags stop_flags {};
    bool incomplete { false };
    bool overall_pass { false };
    std::string verdict { "FAIL" };
};

inline P6dConfig make_default_p6d_config()
{
    P6dConfig cfg {};
    cfg.base = p6a_stdp_probe::make_default_p6b_config();
    cfg.base.check_ref_1000 = false;
    cfg.base.eval_checkpoints = { 0u, 1000u, 2000u, 4000u, 8000u };
    cfg.master_seed_1 = p6a_stdp_probe::kDefaultMasterSeed;
    cfg.master_seed_2 = p6a_stdp_probe::kP6cSeed2MasterSeed;
    cfg.da_magnitude = kP6dDefaultDaMagnitude;
    return cfg;
}

inline uint64_t derive_p6d_da_sign_seed( const uint64_t master_seed ) noexcept
{
    return p6a_stdp_probe::mix_seed( master_seed, kSaltRandDaSign );
}

inline double draw_random_da( uint64_t& da_sign_rng,
                              const double da_magnitude,
                              uint32_t& pos_cnt,
                              uint32_t& neg_cnt ) noexcept
{
    const bool is_pos = ( learnability_probe::splitmix64_next( da_sign_rng ) >> 63u ) != 0uLL;
    if ( is_pos )
    {
        ++pos_cnt;
        return da_magnitude;
    }
    ++neg_cnt;
    return -da_magnitude;
}

inline int validate_exclusive_mode_flags_4_rc( const bool p4_only,
                                               const bool p6a_only,
                                               const bool p6b_only,
                                               const bool p6d_only ) noexcept
{
    const uint32_t count = p6a_stdp_probe::count_exclusive_mode_flags( p4_only, p6a_only, p6b_only ) +
                           ( p6d_only ? 1u : 0u );
    return ( count > 1u ) ? learnability_probe::kExitBadCli : 0;
}

inline std::string hash_weights_sha256( const std::vector<double>& weights )
{
    std::vector<uint8_t> buf( weights.size() * 8u, 0u );
    for ( std::size_t i = 0u; i < weights.size(); ++i )
    {
        const uint64_t bits = core::bit_cast<uint64_t>( weights[i] );
        const std::size_t off = i * 8u;
        for ( std::size_t b = 0u; b < 8u; ++b )
        {
            buf[off + b] = static_cast<uint8_t>( ( bits >> ( b * 8u ) ) & 0xFFuLL );
        }
    }
    return learnability_probe::sha256_hex( buf.data(), buf.size() );
}

inline bool runaway_has_nonzero_flags( const learnability_probe::RunawayCheckReport& rw ) noexcept
{
    for ( const learnability_probe::RunawayRegimeReport& reg : rw.regimes )
    {
        if ( reg.invariant_flags != 0u )
        {
            return true;
        }
    }
    return false;
}

inline Status run_random_pair_step( biocore::CpuNeonFp64Backend& backend,
                                    biocore::CpuRollbackState& work_snap,
                                    std::vector<double>& current_w,
                                    std::vector<double>& prev_w,
                                    const p6a_stdp_probe::CheckpointEvalCtx& ctx,
                                    const double da_magnitude,
                                    const uint32_t pair_idx,
                                    uint64_t& da_sign_rng,
                                    uint64_t& rng,
                                    uint64_t& async_rng,
                                    p6a_stdp_probe::TrialAccum& acc,
                                    RandomDaCounts& da_counts,
                                    std::vector<std::string>& cp_sha256,
                                    bool& out_timed_out,
                                    bool& out_aborted,
                                    p6a_stdp_probe::LearningRunReport& rep )
{
    const double da_a = draw_random_da( da_sign_rng, da_magnitude, da_counts.a_pos, da_counts.a_neg );
    const Status sta = p6a_stdp_probe::run_one_train_step(
        backend, work_snap, current_w, prev_w, ctx.layout, ctx.cfg.base,
        p6a_stdp_probe::Situation::kA, da_a, rng, async_rng, acc, rep );
    if ( !sta.ok() )
    {
        return sta;
    }
    if ( p6a_stdp_probe::has_runtime_safety_breach( rep.nonzero_flags, rep.any_non_finite, rep.weight_out_of_bounds ) )
    {
        rep.aborted_early = true;
        out_aborted = true;
        return {};
    }
    const double da_b = draw_random_da( da_sign_rng, da_magnitude, da_counts.b_pos, da_counts.b_neg );
    const Status stb = p6a_stdp_probe::run_one_train_step(
        backend, work_snap, current_w, prev_w, ctx.layout, ctx.cfg.base,
        p6a_stdp_probe::Situation::kB, da_b, rng, async_rng, acc, rep );
    if ( !stb.ok() )
    {
        return stb;
    }
    rep.completed_pairs = pair_idx;
    if ( p6a_stdp_probe::has_runtime_safety_breach( rep.nonzero_flags, rep.any_non_finite, rep.weight_out_of_bounds ) )
    {
        rep.aborted_early = true;
        out_aborted = true;
        return {};
    }
    if ( rep.completed_pairs < ctx.cfg.train_pairs &&
         p6a_stdp_probe::is_eval_checkpoint( ctx.cfg.eval_checkpoints, rep.completed_pairs ) )
    {
        const std::size_t before_n = rep.checkpoints.size();
        const Status cst = p6a_stdp_probe::run_intermediate_checkpoint(
            backend, work_snap, current_w, ctx, rep.completed_pairs, out_timed_out, out_aborted, rep );
        if ( !cst.ok() )
        {
            return cst;
        }
        if ( rep.checkpoints.size() > before_n )
        {
            cp_sha256.push_back( hash_weights_sha256( current_w ) );
        }
    }
    return {};
}

inline Status run_random_pairs_loop( biocore::CpuNeonFp64Backend& backend,
                                     biocore::CpuRollbackState& work_snap,
                                     std::vector<double>& current_w,
                                     const p6a_stdp_probe::CheckpointEvalCtx& ctx,
                                     const double da_magnitude,
                                     const uint64_t da_sign_seed,
                                     const uint64_t train_rng_seed,
                                     const uint64_t train_async_seed,
                                     RandomDaCounts& da_counts,
                                     std::vector<std::string>& cp_sha256,
                                     bool& out_timed_out,
                                     bool& out_aborted,
                                     p6a_stdp_probe::LearningRunReport& rep,
                                     const uint32_t test_timeout_after_pairs = 0u )
{
    std::vector<double> prev_w = current_w;
    uint64_t da_sign_rng = da_sign_seed;
    uint64_t rng = train_rng_seed;
    uint64_t async_rng = train_async_seed;
    p6a_stdp_probe::TrialAccum acc {};
    for ( uint32_t p = 0u; p < ctx.cfg.train_pairs; ++p )
    {
        const bool test_pair_timeout = ( test_timeout_after_pairs > 0u ) &&
                                       ( rep.completed_pairs >= test_timeout_after_pairs );
        if ( p6a_stdp_probe::is_deadline_reached( ctx.t_start, ctx.cfg.timeout_sec ) || test_pair_timeout )
        {
            out_timed_out = true;
            break;
        }
        const Status pst = run_random_pair_step(
            backend, work_snap, current_w, prev_w, ctx, da_magnitude, p + 1u,
            da_sign_rng, rng, async_rng, acc, da_counts, cp_sha256, out_timed_out, out_aborted, rep );
        if ( !pst.ok() )
        {
            return pst;
        }
        if ( out_timed_out || out_aborted )
        {
            break;
        }
    }
    p6a_stdp_probe::compute_other_synapse_deltas(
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

inline bool p6d_seed_has_input_drift_breach( const P6dSeedReport& s ) noexcept
{
    if ( !s.run.completed )
    {
        return false;
    }
    return !( s.run.input_spike_drift_a_frac <= p6a_stdp_probe::kMaxInputSpikeDriftFrac ) ||
           !( s.run.input_spike_drift_b_frac <= p6a_stdp_probe::kMaxInputSpikeDriftFrac );
}

inline void evaluate_p6d_seed_criteria( P6dSeedReport& s ) noexcept
{
    const bool drift_breach = p6d_seed_has_input_drift_breach( s );
    const bool silence_breach =
        s.silence.completed &&
        ( !s.silence.passed || s.silence.flags != 0u || s.silence.any_non_finite );
    const bool runaway_breach =
        s.runaway_completed && ( s.runaway.any_runaway || runaway_has_nonzero_flags( s.runaway ) );
    const bool safety_breach =
        ( s.run.nonzero_flags > 0u ) || s.run.any_non_finite || s.run.weight_out_of_bounds ||
        drift_breach || silence_breach || runaway_breach;
    s.safety_done = s.silence.completed && s.runaway_completed;
    s.o6_failed = safety_breach;
    s.o6_pass = s.safety_done && !safety_breach;
    s.o6_verdict = s.o6_failed ? "FAIL" : ( s.o6_pass ? "PASS" : "INCOMPLETE" );

    if ( !s.run.completed )
    {
        s.o4_gap_ok = false;
        s.o4_resp_ok = false;
        s.o4_pass = false;
        s.o4_verdict = s.run.aborted_early ? "FAIL" : "INCOMPLETE";
        return;
    }
    const double gap = s.run.eval_end.weight_gap_a_minus_b;
    const double resp = s.run.eval_end.paired_diff_change.change;
    s.o4_gap_ok = std::isfinite( gap ) && ( std::fabs( gap ) <= kP6dMaxAbsWeightGap );
    s.o4_resp_ok = std::isfinite( resp ) && ( std::fabs( resp ) <= kP6dMaxAbsRespDiffChange );
    s.o4_pass = s.o4_gap_ok && s.o4_resp_ok;
    s.o4_verdict = s.o4_pass ? "PASS" : "FAIL";
}

inline Status run_p6d_seed_eval0( biocore::CpuNeonFp64Backend& backend,
                                  biocore::CpuRollbackState& work_snap,
                                  const std::vector<double>& init_w_curr,
                                  const std::vector<double>& current_w,
                                  const p6a_stdp_probe::P6aLayout& layout,
                                  const P6dConfig& cfg,
                                  const PerfClock::time_point t_start,
                                  bool& shared_timed_out,
                                  std::vector<double>& eval0_fa,
                                  std::vector<double>& eval0_fb,
                                  bool& out_ready,
                                  P6dSeedReport& s )
{
    out_ready = false;
    p6a_stdp_probe::audit_all_weights( current_w, s.run.any_non_finite, s.run.weight_out_of_bounds );
    if ( p6a_stdp_probe::has_runtime_safety_breach(
             s.run.nonzero_flags, s.run.any_non_finite, s.run.weight_out_of_bounds ) )
    {
        s.run.aborted_early = true;
        s.run.final_weights_hash = p6a_stdp_probe::hash_weights_fnv1a( current_w );
        return {};
    }
    const Status e0st = p6a_stdp_probe::run_p6a_eval_point_raw(
        backend, work_snap, init_w_curr, current_w, layout, cfg.base, s.seeds, 0u,
        t_start, shared_timed_out, &eval0_fa, &eval0_fb, s.run.eval_0 );
    if ( !e0st.ok() )
    {
        return e0st;
    }
    s.run.nonzero_flags += s.run.eval_0.nonzero_flags;
    s.run.any_non_finite = s.run.any_non_finite || s.run.eval_0.any_non_finite;
    if ( p6a_stdp_probe::has_runtime_safety_breach(
             s.run.nonzero_flags, s.run.any_non_finite, s.run.weight_out_of_bounds ) )
    {
        s.run.aborted_early = true;
        s.run.final_weights_hash = p6a_stdp_probe::hash_weights_fnv1a( current_w );
        return {};
    }
    if ( shared_timed_out )
    {
        s.timed_out = true;
        s.run.final_weights_hash = p6a_stdp_probe::hash_weights_fnv1a( current_w );
        return {};
    }
    s.run.checkpoints.push_back( s.run.eval_0 );
    s.checkpoint_weights_sha256.push_back( hash_weights_sha256( current_w ) );
    out_ready = true;
    return {};
}

inline Status run_p6d_seed_branch( const std::vector<uint8_t>& gen0_bytes,
                                   const uint64_t gen0_seed,
                                   const p6a_stdp_probe::P6aLayout& layout,
                                   const P6dConfig& cfg,
                                   const std::string& label,
                                   const uint64_t master_seed,
                                   const PerfClock::time_point t_start,
                                   bool& shared_timed_out,
                                   P6dSeedReport& out )
{
    P6dSeedReport s {};
    s.label = label;
    s.master_seed = master_seed;
    s.da_rng_seed = derive_p6d_da_sign_seed( master_seed );
    s.seeds = p6a_stdp_probe::derive_p6a_seeds( gen0_seed, master_seed );
    s.run.name = label + "_random";
    s.run.requested_pairs = cfg.base.train_pairs;
    if ( shared_timed_out )
    {
        s.timed_out = true;
        evaluate_p6d_seed_criteria( s );
        out = s;
        return {};
    }

    biocore::CpuNeonFp64Backend backend;
    biocore::CpuRollbackState work_snap {};
    std::vector<double> init_w_curr;
    const Status pst = p6a_stdp_probe::prepare_p6a_warmed_snapshot(
        gen0_bytes, layout, cfg.base, backend, work_snap, init_w_curr );
    if ( !pst.ok() )
    {
        return pst;
    }
    std::vector<double> current_w = init_w_curr;
    std::vector<double> eval0_fa;
    std::vector<double> eval0_fb;
    bool eval0_ready = false;
    const Status e0st = run_p6d_seed_eval0(
        backend, work_snap, init_w_curr, current_w, layout, cfg, t_start,
        shared_timed_out, eval0_fa, eval0_fb, eval0_ready, s );
    if ( !e0st.ok() )
    {
        return e0st;
    }
    if ( !eval0_ready )
    {
        evaluate_p6d_seed_criteria( s );
        out = s;
        return {};
    }

    bool aborted = false;
    const p6a_stdp_probe::CheckpointEvalCtx ctx {
        init_w_curr, eval0_fa, eval0_fb, layout, cfg.base, s.seeds, false, t_start
    };
    const Status lst = run_random_pairs_loop(
        backend, work_snap, current_w, ctx, cfg.da_magnitude, s.da_rng_seed,
        s.seeds.fwd_rng, s.seeds.fwd_async, s.da_counts, s.checkpoint_weights_sha256,
        shared_timed_out, aborted, s.run );
    if ( !lst.ok() )
    {
        return lst;
    }
    s.run.final_weights_hash = p6a_stdp_probe::hash_weights_fnv1a( current_w );
    if ( !shared_timed_out && !aborted )
    {
        const std::size_t before_n = s.run.checkpoints.size();
        const Status fend_st = p6a_stdp_probe::finalize_learning_branch_eval_end(
            backend, work_snap, current_w, ctx, shared_timed_out, aborted, s.run );
        if ( !fend_st.ok() )
        {
            return fend_st;
        }
        if ( s.run.checkpoints.size() > before_n )
        {
            s.checkpoint_weights_sha256.push_back( hash_weights_sha256( current_w ) );
        }
    }
    if ( !shared_timed_out && !aborted )
    {
        const Status sf_st = p6a_stdp_probe::run_post_learn_safety_one(
            gen0_bytes, layout, cfg.base, current_w, t_start,
            shared_timed_out, s.silence, s.runaway, s.runaway_completed );
        if ( !sf_st.ok() )
        {
            return sf_st;
        }
    }
    s.timed_out = shared_timed_out;
    evaluate_p6d_seed_criteria( s );
    out = s;
    return {};
}

inline void accumulate_p6d_seed_stop_flags( const P6dSeedReport& s, P6dStopFlags& sf ) noexcept
{
    const bool runaway_flags = s.runaway_completed && runaway_has_nonzero_flags( s.runaway );
    sf.flags_nonzero = sf.flags_nonzero || ( s.run.nonzero_flags > 0u ) ||
                       ( s.silence.flags != 0u ) || runaway_flags;
    sf.non_finite = sf.non_finite || s.run.any_non_finite || s.silence.any_non_finite;
    sf.weight_out_of_bounds = sf.weight_out_of_bounds || s.run.weight_out_of_bounds;
    sf.timeout_exceeded = sf.timeout_exceeded || s.timed_out;
    if ( s.silence.completed && !s.silence.passed )
    {
        sf.silence_spikes_nonzero = true;
    }
    if ( s.runaway_completed && s.runaway.any_runaway )
    {
        sf.runaway_not_stable = true;
    }
    if ( s.run.completed )
    {
        sf.input_spikes_drift_gt_5pct = sf.input_spikes_drift_gt_5pct || p6d_seed_has_input_drift_breach( s );
        sf.o4_gap_exceeded = sf.o4_gap_exceeded || !s.o4_gap_ok;
        sf.o4_resp_diff_exceeded = sf.o4_resp_diff_exceeded || !s.o4_resp_ok;
    }
}

inline std::string p6d_tri_verdict( const bool failed, const bool passed )
{
    if ( failed )
    {
        return "FAIL";
    }
    return passed ? "PASS" : "INCOMPLETE";
}

inline void finalize_p6d_verdict( P6dReport& rep )
{
    evaluate_p6d_seed_criteria( rep.seed1 );
    evaluate_p6d_seed_criteria( rep.seed2 );

    rep.stop_flags = P6dStopFlags {};
    accumulate_p6d_seed_stop_flags( rep.seed1, rep.stop_flags );
    accumulate_p6d_seed_stop_flags( rep.seed2, rep.stop_flags );

    rep.criteria.o1_weight_direction = "NOT_RUN";
    rep.criteria.o2_weight_gap = "NOT_RUN";
    rep.criteria.o3_resp_diff_change = "NOT_RUN";
    rep.criteria.o5_controls = "NOT_RUN";

    const bool o4_failed = ( rep.seed1.o4_verdict == "FAIL" ) || ( rep.seed2.o4_verdict == "FAIL" );
    const bool o4_passed = rep.seed1.o4_pass && rep.seed2.o4_pass;
    rep.criteria.o4_6d_dual_seed = p6d_tri_verdict( o4_failed, o4_passed );

    const bool o6_failed = rep.seed1.o6_failed || rep.seed2.o6_failed;
    const bool o6_passed = rep.seed1.o6_pass && rep.seed2.o6_pass;
    rep.criteria.o6_safety = p6d_tri_verdict( o6_failed, o6_passed );

    const bool any_fail = o4_failed || o6_failed;
    const bool any_incomplete =
        ( rep.criteria.o4_6d_dual_seed == "INCOMPLETE" ) || ( rep.criteria.o6_safety == "INCOMPLETE" );
    rep.incomplete = !any_fail && any_incomplete;
    rep.overall_pass = !any_fail && !rep.incomplete && o4_passed && o6_passed;
    rep.verdict = p6d_tri_verdict( any_fail, !rep.incomplete );
}

inline Status run_p6d_random_probe( const std::vector<uint8_t>& gen0_bytes,
                                    const uint64_t gen0_seed,
                                    const P6dConfig& cfg,
                                    P6dReport& out )
{
    const Status vst = p6a_stdp_probe::validate_p6a_config( cfg.base );
    if ( !vst.ok() )
    {
        return vst;
    }
    if ( gen0_bytes.empty() || !std::isfinite( cfg.da_magnitude ) ||
         cfg.da_magnitude <= 0.0 || cfg.da_magnitude > p6a_stdp_probe::kDaPos )
    {
        return make_status( Errc::Invalid, "p6d_random_probe_invalid_config" );
    }
    biocore::CpuNeonFp64Backend probe_backend;
    const Status ist = probe_backend.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() );
    if ( !ist.ok() )
    {
        return ist;
    }
    p6a_stdp_probe::P6aLayout layout {};
    const Status lst = p6a_stdp_probe::build_p6a_layout(
        probe_backend.active_neurons(), probe_backend.active_synapses(), layout );
    if ( !lst.ok() )
    {
        return lst;
    }

    P6dReport rep {};
    rep.gen0_sha256 = learnability_probe::sha256_hex( gen0_bytes.data(), gen0_bytes.size() );
    rep.exc_readout_count = static_cast<uint32_t>( layout.exc_readout_neurons.size() );
    rep.synapses_a_count = static_cast<uint32_t>( layout.synapses_a.size() );
    rep.synapses_b_count = static_cast<uint32_t>( layout.synapses_b.size() );
    rep.other_synapses_count = static_cast<uint32_t>( layout.other_synapses.size() );

    const PerfClock::time_point t_start = PerfClock::now();
    bool shared_timed_out = false;
    const Status s1 = run_p6d_seed_branch(
        gen0_bytes, gen0_seed, layout, cfg, "seed1", cfg.master_seed_1, t_start, shared_timed_out, rep.seed1 );
    if ( !s1.ok() )
    {
        return s1;
    }
    const Status s2 = run_p6d_seed_branch(
        gen0_bytes, gen0_seed, layout, cfg, "seed2", cfg.master_seed_2, t_start, shared_timed_out, rep.seed2 );
    if ( !s2.ok() )
    {
        return s2;
    }
    finalize_p6d_verdict( rep );
    out = rep;
    return {};
}

inline void write_p6d_checkpoints_json( std::ostream& os, const P6dSeedReport& s )
{
    os << "\"checkpoints\":[";
    for ( std::size_t i = 0u; i < s.run.checkpoints.size(); ++i )
    {
        if ( i > 0u )
        {
            os << ",";
        }
        os << "{\"eval\":";
        p6a_stdp_probe::write_eval_point_json( os, s.run.checkpoints[i] );
        os << ",\"weights_sha256\":";
        const std::string sha = ( i < s.checkpoint_weights_sha256.size() ) ? s.checkpoint_weights_sha256[i] : "";
        learnability_probe::write_json_escaped( os, sha );
        os << "}";
    }
    os << "]";
}

inline void write_p6d_o4_json( std::ostream& os, const P6dSeedReport& s )
{
    if ( !s.run.completed )
    {
        os << R"(,"o4":{"abs_weight_gap":null,"weight_gap_pass":null,"resp_diff_change":null)"
           << R"(,"ci95_low":null,"ci95_high":null,"abs_resp_diff_change":null,"resp_diff_pass":null)"
           << R"(,"seed_verdict":)";
        learnability_probe::write_json_escaped( os, s.o4_verdict );
        os << "}";
        return;
    }
    os << R"(,"o4":{"abs_weight_gap":)";
    p6a_stdp_probe::write_json_num_prec( os, std::fabs( s.run.eval_end.weight_gap_a_minus_b ), 8 );
    os << R"(,"weight_gap_pass":)" << learnability_probe::json_bool( s.o4_gap_ok )
       << R"(,"resp_diff_change":)";
    p6a_stdp_probe::write_json_num_prec( os, s.run.eval_end.paired_diff_change.change, 6 );
    os << R"(,"ci95_low":)";
    p6a_stdp_probe::write_json_num_prec( os, s.run.eval_end.paired_diff_change.ci95_low, 6 );
    os << R"(,"ci95_high":)";
    p6a_stdp_probe::write_json_num_prec( os, s.run.eval_end.paired_diff_change.ci95_high, 6 );
    os << R"(,"abs_resp_diff_change":)";
    p6a_stdp_probe::write_json_num_prec( os, std::fabs( s.run.eval_end.paired_diff_change.change ), 6 );
    os << R"(,"resp_diff_pass":)" << learnability_probe::json_bool( s.o4_resp_ok )
       << R"(,"seed_verdict":)";
    learnability_probe::write_json_escaped( os, s.o4_verdict );
    os << "}";
}

inline void write_p6d_seed_json( std::ostream& os, const P6dSeedReport& s )
{
    os << "{\"label\":";
    learnability_probe::write_json_escaped( os, s.label );
    os << R"(,"gen0_seed":")" << learnability_probe::format_seed_hex( s.seeds.gen0_seed ) << "\""
       << R"(,"master_seed":")" << learnability_probe::format_seed_hex( s.master_seed ) << "\""
       << R"(,"da_rng_seed":")" << learnability_probe::format_seed_hex( s.da_rng_seed ) << "\""
       << R"(,"fwd_rng":")" << learnability_probe::format_seed_hex( s.seeds.fwd_rng ) << "\""
       << R"(,"fwd_async":")" << learnability_probe::format_seed_hex( s.seeds.fwd_async ) << "\""
       << ",\"requested_pairs\":" << s.run.requested_pairs
       << ",\"completed_pairs\":" << s.run.completed_pairs
       << ",\"completed\":" << learnability_probe::json_bool( s.run.completed )
       << ",\"aborted_early\":" << learnability_probe::json_bool( s.run.aborted_early )
       << ",\"timed_out\":" << learnability_probe::json_bool( s.timed_out )
       << R"(,"da_counts":{"a_pos":)" << s.da_counts.a_pos
       << ",\"a_neg\":" << s.da_counts.a_neg
       << ",\"b_pos\":" << s.da_counts.b_pos
       << ",\"b_neg\":" << s.da_counts.b_neg << "}"
       << ",\"eval_0\":";
    p6a_stdp_probe::write_eval_point_json( os, s.run.eval_0 );
    os << ",\"eval_end\":";
    p6a_stdp_probe::write_eval_point_json( os, s.run.eval_end );
    os << ",";
    write_p6d_checkpoints_json( os, s );
    write_p6d_o4_json( os, s );
    os << R"(,"silence":)";
    p6a_stdp_probe::write_silence_json( os, s.silence );
    os << ",\"runaway\":";
    p6a_stdp_probe::write_runaway_obj_json( os, s.runaway );
    os << ",\"runaway_completed\":" << learnability_probe::json_bool( s.runaway_completed )
       << ",\"o6_verdict\":";
    learnability_probe::write_json_escaped( os, s.o6_verdict );
    os << ",\"nonzero_flags\":" << s.run.nonzero_flags
       << ",\"any_non_finite\":" << learnability_probe::json_bool( s.run.any_non_finite )
       << ",\"weight_out_of_bounds\":" << learnability_probe::json_bool( s.run.weight_out_of_bounds )
       << ",\"input_spike_drift_a_frac\":";
    p6a_stdp_probe::write_json_num_prec( os, s.run.input_spike_drift_a_frac, 6 );
    os << ",\"input_spike_drift_b_frac\":";
    p6a_stdp_probe::write_json_num_prec( os, s.run.input_spike_drift_b_frac, 6 );
    os << ",\"mean_trial_ms\":";
    p6a_stdp_probe::write_json_num_prec( os, s.run.mean_trial_ms, 4 );
    os << R"(,"final_weights_hash":")" << learnability_probe::format_seed_hex( s.run.final_weights_hash ) << "\"}";
}

inline std::string format_p6d_json( const P6dReport& rep,
                                    const P6dConfig& cfg,
                                    const p6a_stdp_probe::P6aJsonMeta& meta )
{
    std::ostringstream os;
    const std::string probe_name = meta.probe_name.empty() ? std::string( "PR-PROBE-06d" ) : meta.probe_name;
    os << R"({"schema_version":1,"probe":)";
    learnability_probe::write_json_escaped( os, probe_name );
    os << ",\"commit\":";
    learnability_probe::write_json_escaped( os, meta.commit );
    os << ",\"gen0_sha256\":";
    learnability_probe::write_json_escaped( os, rep.gen0_sha256 );
    os << ",\"verdict\":";
    learnability_probe::write_json_escaped( os, rep.verdict );
    os << ",\"overall_pass\":" << learnability_probe::json_bool( rep.overall_pass )
       << ",\"incomplete\":" << learnability_probe::json_bool( rep.incomplete )
       << ",\"duration_ms\":";
    p6a_stdp_probe::write_json_num_prec( os, meta.duration_ms, 3 );
    os << ",\"duration_sec\":";
    p6a_stdp_probe::write_json_num_prec( os, meta.duration_sec, 4 );
    os << R"(,"config":{"g_axial":)";
    p6a_stdp_probe::write_json_num_prec( os, cfg.base.base.axial_conductance, 4 );
    os << ",\"tau_syn_ms\":";
    p6a_stdp_probe::write_json_num_prec( os, cfg.base.base.tau_syn_ms, 4 );
    os << R"(,"warmup_ticks":)" << cfg.base.base.warmup_ticks
       << R"(,"ticks_per_trial":)" << cfg.base.base.ticks_per_trial
       << ",\"train_pairs\":" << cfg.base.train_pairs
       << ",\"eval_trials_per_sit\":" << cfg.base.eval_trials_per_sit
       << ",\"timeout_sec\":";
    p6a_stdp_probe::write_json_num_prec( os, cfg.base.timeout_sec, 2 );
    os << ",\"da_magnitude\":";
    p6a_stdp_probe::write_json_num_prec( os, cfg.da_magnitude, 4 );
    os << ",\"o4_max_abs_weight_gap\":";
    p6a_stdp_probe::write_json_num_prec( os, kP6dMaxAbsWeightGap, 6 );
    os << ",\"o4_max_abs_resp_diff_change\":";
    p6a_stdp_probe::write_json_num_prec( os, kP6dMaxAbsRespDiffChange, 6 );
    os << R"(},"layout":{"exc_readout":)" << rep.exc_readout_count
       << ",\"synapses_a\":" << rep.synapses_a_count
       << ",\"synapses_b\":" << rep.synapses_b_count
       << ",\"other_synapses\":" << rep.other_synapses_count << "},\"criteria\":";
    p6a_stdp_probe::write_criteria_json( os, rep.criteria );
    os << ",\"seeds\":[";
    write_p6d_seed_json( os, rep.seed1 );
    os << ",";
    write_p6d_seed_json( os, rep.seed2 );
    os << R"(],"stop_flags":{"flags_nonzero":)" << learnability_probe::json_bool( rep.stop_flags.flags_nonzero )
       << ",\"non_finite\":" << learnability_probe::json_bool( rep.stop_flags.non_finite )
       << ",\"weight_out_of_bounds\":" << learnability_probe::json_bool( rep.stop_flags.weight_out_of_bounds )
       << ",\"silence_spikes_nonzero\":" << learnability_probe::json_bool( rep.stop_flags.silence_spikes_nonzero )
       << ",\"runaway_not_stable\":" << learnability_probe::json_bool( rep.stop_flags.runaway_not_stable )
       << ",\"o4_gap_exceeded\":" << learnability_probe::json_bool( rep.stop_flags.o4_gap_exceeded )
       << ",\"o4_resp_diff_exceeded\":" << learnability_probe::json_bool( rep.stop_flags.o4_resp_diff_exceeded )
       << ",\"input_spikes_drift_gt_5pct\":"
       << learnability_probe::json_bool( rep.stop_flags.input_spikes_drift_gt_5pct )
       << ",\"timeout_exceeded\":" << learnability_probe::json_bool( rep.stop_flags.timeout_exceeded )
       << "}}\n";
    return os.str();
}

inline void format_p6d_seed_text( std::ostream& os, const P6dSeedReport& s )
{
    os << "[" << s.label << "] master=" << learnability_probe::format_seed_hex( s.master_seed )
       << " da_rng=" << learnability_probe::format_seed_hex( s.da_rng_seed )
       << " pairs=" << s.run.completed_pairs << "/" << s.run.requested_pairs
       << " da_counts(A:+" << s.da_counts.a_pos << "/-" << s.da_counts.a_neg
       << ", B:+" << s.da_counts.b_pos << "/-" << s.da_counts.b_neg << ")\n";
    for ( std::size_t i = 0u; i < s.run.checkpoints.size(); ++i )
    {
        p6a_stdp_probe::format_eval_point_text( os, s.run.checkpoints[i] );
        if ( i < s.checkpoint_weights_sha256.size() )
        {
            os << "    sha256=" << s.checkpoint_weights_sha256[i] << "\n";
        }
    }
    os << std::fixed << std::setprecision( 6 )
       << "  O4=" << s.o4_verdict
       << " |gap|=" << std::fabs( s.run.eval_end.weight_gap_a_minus_b )
       << " (<= " << kP6dMaxAbsWeightGap << ")"
       << " |delta_resp|=" << std::fabs( s.run.eval_end.paired_diff_change.change )
       << " (<= " << kP6dMaxAbsRespDiffChange << ")"
       << " CI95=[" << s.run.eval_end.paired_diff_change.ci95_low
       << ", " << s.run.eval_end.paired_diff_change.ci95_high << "]"
       << " O6=" << s.o6_verdict << "\n";
    p6a_stdp_probe::format_safety_text( os, s.label.c_str(), s.silence, s.runaway );
}

inline void format_p6d_text( std::ostream& os,
                             const P6dReport& rep,
                             const P6dConfig& cfg,
                             const p6a_stdp_probe::P6aJsonMeta& meta )
{
    const std::string probe_name = meta.probe_name.empty() ? std::string( "PR-PROBE-06d" ) : meta.probe_name;
    os << probe_name << " (random-DA negative control, dual-seed)\n"
       << "verdict=" << rep.verdict
       << " overall_pass=" << ( rep.overall_pass ? "true" : "false" )
       << " incomplete=" << ( rep.incomplete ? "true" : "false" )
       << std::fixed << std::setprecision( 3 )
       << " duration_sec=" << meta.duration_sec
       << " train_pairs=" << cfg.base.train_pairs
       << " eval_trials=" << cfg.base.eval_trials_per_sit << "\n"
       << "[criteria] O1=" << rep.criteria.o1_weight_direction
       << " O2=" << rep.criteria.o2_weight_gap
       << " O3=" << rep.criteria.o3_resp_diff_change
       << " O4=" << rep.criteria.o4_6d_dual_seed
       << " O5=" << rep.criteria.o5_controls
       << " O6=" << rep.criteria.o6_safety << "\n";
    format_p6d_seed_text( os, rep.seed1 );
    format_p6d_seed_text( os, rep.seed2 );
}

}  // namespace p6d_random_probe
