// SPDX-License-Identifier: MIT
// tools/p4_context_probe.hpp
// PR-PROBE-04: CPU-only situational-context Basal Ganglia P4 probe (probe-only; BgState 208B unchanged).
// Reuses core biocore::bg_cognitive_arbiter_step (gpi, STN conflict brake 0.80, select_action) and compute_rpe.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <numeric>
#include <ostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "biocore/basal_ganglia.hpp"
#include "core/bg_action_directive.hpp"
#include "core/status.hpp"
#include "learnability_probe_lib.hpp"

namespace p4_context_probe
{

static_assert( sizeof( biocore::BgState ) == 208u,
               "PR-PROBE-04 must preserve biocore::BgState 208-byte ABI" );

constexpr std::size_t kContextDim = 16u;
constexpr std::size_t kContextHalfDim = 8u;
constexpr std::size_t kBgChannels = biocore::kBgChannelCount;
constexpr double kFeatureNoiseStd = 0.1;
constexpr double kLearnRate = biocore::kBgRpeLearnRate;
constexpr double kExploreProb = 0.2;
constexpr double kRandomRewardProb = 0.2;
constexpr uint32_t kTrainUpdates = learnability_probe::kP4UpdateCount;
constexpr uint32_t kEvalTrialsPerSit = 100u;
constexpr double kPassThreshold = learnability_probe::kP4PassThreshold;
constexpr uint32_t kInvalidControlMinSeeds = 2u;
constexpr std::size_t kPredefinedSeedCount = 20u;

constexpr char kLegacyUnpassableNote[] =
    "unpassable by construction (context-free shared BgState; STN conflict brake fires kQuietWatch)";

constexpr std::array<uint64_t, kPredefinedSeedCount> kPredefinedSeeds = {
    0xA0B1C2D3E4F50617uLL, 0xA0B1C2D3E4F60618uLL, 0xA0B1C2D3E4F70619uLL, 0xA0B1C2D3E4F8061AuLL,
    0xA0B1C2D3E4F9061BuLL, 0xA0B1C2D3E4FA061CuLL, 0xA0B1C2D3E4FB061DuLL, 0xA0B1C2D3E4FC061EuLL,
    0xA0B1C2D3E4FD061FuLL, 0xA0B1C2D3E4FE0620uLL, 0xA0B1C2D3E4FF0621uLL, 0xA0B1C2D3E5000622uLL,
    0xA0B1C2D3E5010623uLL, 0xA0B1C2D3E5020624uLL, 0xA0B1C2D3E5030625uLL, 0xA0B1C2D3E5040626uLL,
    0xA0B1C2D3E5050627uLL, 0xA0B1C2D3E5060628uLL, 0xA0B1C2D3E5070629uLL, 0xA0B1C2D3E508062AuLL
};

struct ContextPartition
{
    std::array<uint8_t, kContextDim> mask_s0 {};
    std::array<uint8_t, kContextDim> mask_s1 {};
};

struct ContextWeights
{
    std::array<std::array<double, kContextDim>, kBgChannels> w_go {};
    std::array<std::array<double, kContextDim>, kBgChannels> w_nogo {};
    std::array<double, kContextDim> v {};
};

struct P4ContextModeResult
{
    learnability_probe::P4SituationStats sit0 {};
    learnability_probe::P4SituationStats sit1 {};
    bool pass { false };
};

struct P4ContextSeedResult
{
    uint64_t seed { 0uLL };
    P4ContextModeResult context {};
    P4ContextModeResult no_context {};
    P4ContextModeResult random_reward {};
    P4ContextModeResult rule_reversal {};
};

struct P4ContextReport
{
    std::vector<P4ContextSeedResult> seeds;
    uint32_t updates_performed { kTrainUpdates };
    uint32_t eval_trials_per_sit { kEvalTrialsPerSit };
    uint32_t context_pass_count { 0u };
    uint32_t no_context_pass_count { 0u };
    uint32_t random_reward_pass_count { 0u };
    uint32_t rule_reversal_pass_count { 0u };
    bool control_invalid { false };
    bool overall_pass { false };
    learnability_probe::P4Report p4_legacy {};
};

struct P4ContextJsonMeta
{
    std::string commit { "unknown" };
    double duration_ms { 0.0 };
    double duration_sec { 0.0 };
};

inline std::vector<uint64_t> default_predefined_seeds()
{
    return std::vector<uint64_t>( kPredefinedSeeds.begin(), kPredefinedSeeds.end() );
}

inline std::string format_seed_hex( const uint64_t seed )
{
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setfill( '0' ) << std::setw( 16 ) << seed;
    return oss.str();
}

inline const char* verdict_label( const P4ContextReport& rep ) noexcept
{
    if ( rep.control_invalid )
    {
        return "INVALID_CONTROL";
    }
    return rep.overall_pass ? "PASS" : "FAIL";
}

inline ContextPartition build_context_partition( uint64_t& rng, const bool same_distribution ) noexcept
{
    std::array<std::size_t, kContextDim> idx {};
    std::iota( idx.begin(), idx.end(), std::size_t { 0u } );
    for ( std::size_t i = kContextDim - 1u; i > 0u; --i )
    {
        const std::size_t j = static_cast<std::size_t>(
            learnability_probe::splitmix64_next( rng ) % static_cast<uint64_t>( i + 1u ) );
        std::swap( idx[i], idx[j] );
    }
    ContextPartition part {};
    for ( std::size_t k = 0u; k < kContextHalfDim; ++k )
    {
        part.mask_s0[idx[k]] = 1u;
    }
    if ( same_distribution )
    {
        part.mask_s1 = part.mask_s0;
        return part;
    }
    for ( std::size_t k = kContextHalfDim; k < kContextDim; ++k )
    {
        part.mask_s1[idx[k]] = 1u;
    }
    return part;
}

inline std::array<double, kContextDim> sample_context_vector(
    const std::array<uint8_t, kContextDim>& mask, uint64_t& rng ) noexcept
{
    std::array<double, kContextDim> x {};
    double sq_sum = 0.0;
    for ( std::size_t j = 0u; j < kContextDim; ++j )
    {
        const double base = ( mask[j] != 0u ) ? 1.0 : 0.0;
        const double noisy = base + ( kFeatureNoiseStd * learnability_probe::splitmix64_standard_normal( rng ) );
        const double clipped = ( noisy > 0.0 ) ? noisy : 0.0;
        x[j] = clipped;
        sq_sum += clipped * clipped;
    }
    const double norm = std::sqrt( sq_sum );
    if ( norm > 0.0 )
    {
        for ( double& val : x )
        {
            val /= norm;
        }
    }
    return x;
}

inline double dot_context( const std::array<double, kContextDim>& a,
                           const std::array<double, kContextDim>& b ) noexcept
{
    return std::inner_product( a.begin(), a.end(), b.begin(), 0.0 );
}

inline core::BgActionDirective select_bg_action_with_context(
    const ContextWeights& weights, const std::array<double, kContextDim>& x ) noexcept
{
    biocore::BgState st {};
    for ( std::size_t c = 0u; c < kBgChannels; ++c )
    {
        st.go[c] = std::clamp( dot_context( weights.w_go[c], x ), 0.0, 1.0 );
        st.no_go[c] = std::clamp( dot_context( weights.w_nogo[c], x ), 0.0, 1.0 );
    }
    const biocore::BgArbiterConfig acfg {};
    biocore::BgArbiterInput in {};
    in.dt_ms = 0.5;
    in.rpe = 0.0;
    in.acc_conflict = 0.0;
    in.pace_curiosity_drive = 0.0;
    in.speech_inhibit = false;
    in.task_switch_requested = false;
    biocore::SbfTimingState sbf {};
    biocore::BgArbiterStepResult out {};
    const Status step_st = biocore::bg_cognitive_arbiter_step( acfg, in, st, sbf, out );
    if ( !step_st.ok() )
    {
        return core::BgActionDirective::kQuietWatch;
    }
    return out.directive;
}

inline void update_context_weights( ContextWeights& weights,
                                    const std::array<double, kContextDim>& x,
                                    const uint32_t chosen_ch,
                                    const double reward ) noexcept
{
    if ( chosen_ch >= kBgChannels )
    {
        return;
    }
    const double expected = dot_context( weights.v, x );
    const double rpe = biocore::compute_rpe( expected, reward );
    const double step = kLearnRate * rpe;
    for ( std::size_t j = 0u; j < kContextDim; ++j )
    {
        const double delta = step * x[j];
        weights.v[j] += delta;
        weights.w_go[chosen_ch][j] = std::clamp( weights.w_go[chosen_ch][j] + delta, 0.0, 1.0 );
        weights.w_nogo[chosen_ch][j] = std::clamp( weights.w_nogo[chosen_ch][j] - delta, 0.0, 1.0 );
    }
}

inline uint32_t choose_training_action( const core::BgActionDirective directive, uint64_t& rng ) noexcept
{
    const bool random_explore = learnability_probe::splitmix64_unit_open01( rng ) < kExploreProb;
    const uint8_t raw = static_cast<uint8_t>( directive );
    const uint8_t ch0 = static_cast<uint8_t>( core::BgActionDirective::kChannel0 );
    const uint8_t ch4 = static_cast<uint8_t>( core::BgActionDirective::kChannel4 );
    const bool valid_channel = ( raw >= ch0 ) && ( raw <= ch4 );
    if ( random_explore || !valid_channel )
    {
        return static_cast<uint32_t>( learnability_probe::splitmix64_next( rng ) % kBgChannels );
    }
    return static_cast<uint32_t>( raw - ch0 );
}

inline void train_p4_context( ContextWeights& weights,
                              const ContextPartition& part,
                              uint64_t& rng,
                              const bool random_reward,
                              const uint32_t target_s0,
                              const uint32_t target_s1,
                              const uint32_t updates ) noexcept
{
    for ( uint32_t u = 0u; u < updates; ++u )
    {
        const bool is_s1 = ( u & 1u ) != 0u;
        const std::array<uint8_t, kContextDim>& mask = is_s1 ? part.mask_s1 : part.mask_s0;
        const uint32_t target_ch = is_s1 ? target_s1 : target_s0;
        const std::array<double, kContextDim> x = sample_context_vector( mask, rng );
        const core::BgActionDirective directive = select_bg_action_with_context( weights, x );
        const uint32_t chosen_ch = choose_training_action( directive, rng );
        double reward = ( chosen_ch == target_ch ) ? 1.0 : 0.0;
        if ( random_reward )
        {
            reward = ( learnability_probe::splitmix64_unit_open01( rng ) < kRandomRewardProb ) ? 1.0 : 0.0;
        }
        update_context_weights( weights, x, chosen_ch, reward );
    }
}

inline learnability_probe::P4SituationStats eval_p4_context_situation(
    const ContextWeights& weights,
    const std::array<uint8_t, kContextDim>& mask,
    const uint32_t target_ch,
    const uint32_t trials,
    uint64_t& rng ) noexcept
{
    learnability_probe::P4SituationStats sit {};
    sit.trials = trials;
    const core::BgActionDirective expected = static_cast<core::BgActionDirective>(
        static_cast<uint8_t>( core::BgActionDirective::kChannel0 ) + static_cast<uint8_t>( target_ch ) );
    std::array<uint32_t, learnability_probe::kBgActionDirectiveCount> hist {};
    for ( uint32_t tr = 0u; tr < trials; ++tr )
    {
        const std::array<double, kContextDim> x = sample_context_vector( mask, rng );
        const core::BgActionDirective act = select_bg_action_with_context( weights, x );
        if ( act == expected )
        {
            ++sit.hits;
        }
        const std::size_t idx = static_cast<std::size_t>( act );
        if ( idx < hist.size() )
        {
            ++hist[idx];
        }
    }
    const std::array<uint32_t, learnability_probe::kBgActionDirectiveCount>::const_iterator best_it =
        std::max_element( hist.cbegin(), hist.cend() );
    sit.mode_action = static_cast<core::BgActionDirective>(
        static_cast<uint8_t>( std::distance( hist.cbegin(), best_it ) ) );
    if ( trials > 0u )
    {
        sit.rate = static_cast<double>( sit.hits ) / static_cast<double>( trials );
        learnability_probe::compute_wilson_95( sit.hits, trials, sit.wilson_low, sit.wilson_high );
    }
    return sit;
}

inline P4ContextModeResult eval_p4_context_mode( const ContextWeights& weights,
                                                 const ContextPartition& part,
                                                 const uint32_t target_s0,
                                                 const uint32_t target_s1,
                                                 const uint32_t eval_trials,
                                                 uint64_t& rng ) noexcept
{
    P4ContextModeResult res {};
    res.sit0 = eval_p4_context_situation( weights, part.mask_s0, target_s0, eval_trials, rng );
    res.sit1 = eval_p4_context_situation( weights, part.mask_s1, target_s1, eval_trials, rng );
    res.pass = ( res.sit0.rate >= kPassThreshold ) && ( res.sit1.rate >= kPassThreshold );
    return res;
}

inline P4ContextSeedResult run_p4_context_seed( const uint64_t seed,
                                                const uint32_t updates,
                                                const uint32_t eval_trials ) noexcept
{
    P4ContextSeedResult out {};
    out.seed = seed;
    uint64_t seed_gen = seed;
    uint64_t rng_ctx = learnability_probe::splitmix64_next( seed_gen );
    uint64_t rng_noctx = learnability_probe::splitmix64_next( seed_gen );
    uint64_t rng_rand = learnability_probe::splitmix64_next( seed_gen );

    const ContextPartition part_ctx = build_context_partition( rng_ctx, false );
    ContextWeights w_ctx {};
    train_p4_context( w_ctx, part_ctx, rng_ctx, false,
                      biocore::kBgChPbwmWm, biocore::kBgChAttentionShift, updates );
    out.context = eval_p4_context_mode(
        w_ctx, part_ctx, biocore::kBgChPbwmWm, biocore::kBgChAttentionShift, eval_trials, rng_ctx );

    // Informational rule reversal (S0 <-> S1): does not affect verdict.
    train_p4_context( w_ctx, part_ctx, rng_ctx, false,
                      biocore::kBgChAttentionShift, biocore::kBgChPbwmWm, updates );
    out.rule_reversal = eval_p4_context_mode(
        w_ctx, part_ctx, biocore::kBgChAttentionShift, biocore::kBgChPbwmWm, eval_trials, rng_ctx );

    // Control 1: no_context (identical feature distribution for S0 and S1).
    const ContextPartition part_noctx = build_context_partition( rng_noctx, true );
    ContextWeights w_noctx {};
    train_p4_context( w_noctx, part_noctx, rng_noctx, false,
                      biocore::kBgChPbwmWm, biocore::kBgChAttentionShift, updates );
    out.no_context = eval_p4_context_mode(
        w_noctx, part_noctx, biocore::kBgChPbwmWm, biocore::kBgChAttentionShift, eval_trials, rng_noctx );

    // Control 2: random_reward (disjoint context, reward=1 with prob 0.2 independent of action).
    const ContextPartition part_rand = build_context_partition( rng_rand, false );
    ContextWeights w_rand {};
    train_p4_context( w_rand, part_rand, rng_rand, true,
                      biocore::kBgChPbwmWm, biocore::kBgChAttentionShift, updates );
    out.random_reward = eval_p4_context_mode(
        w_rand, part_rand, biocore::kBgChPbwmWm, biocore::kBgChAttentionShift, eval_trials, rng_rand );
    return out;
}

inline Status run_p4_context_suite( const std::vector<uint64_t>& seeds,
                                    const uint32_t updates,
                                    const uint32_t eval_trials,
                                    P4ContextReport& out )
{
    if ( seeds.empty() || updates == 0u || eval_trials == 0u )
    {
        return Status( Errc::Invalid, "invalid p4_context suite parameters" );
    }
    P4ContextReport tmp {};
    tmp.updates_performed = updates;
    tmp.eval_trials_per_sit = eval_trials;
    tmp.seeds.reserve( seeds.size() );
    for ( const uint64_t seed : seeds )
    {
        const P4ContextSeedResult sr = run_p4_context_seed( seed, updates, eval_trials );
        tmp.context_pass_count += sr.context.pass ? 1u : 0u;
        tmp.no_context_pass_count += sr.no_context.pass ? 1u : 0u;
        tmp.random_reward_pass_count += sr.random_reward.pass ? 1u : 0u;
        tmp.rule_reversal_pass_count += sr.rule_reversal.pass ? 1u : 0u;
        tmp.seeds.push_back( sr );
    }
    tmp.control_invalid = ( tmp.no_context_pass_count >= kInvalidControlMinSeeds ) ||
                          ( tmp.random_reward_pass_count >= kInvalidControlMinSeeds );
    tmp.overall_pass = ( !tmp.control_invalid ) &&
                       ( tmp.context_pass_count == static_cast<uint32_t>( seeds.size() ) );

    learnability_probe::ProbeConfig legacy_cfg {};
    legacy_cfg.trials = eval_trials;
    const std::vector<uint8_t> empty_gen0;
    const Status legacy_st = learnability_probe::run_p4_probe( empty_gen0, legacy_cfg, tmp.p4_legacy );
    if ( !legacy_st.ok() )
    {
        return legacy_st;
    }
    out = std::move( tmp );
    return Status {};
}

inline void format_p4_context_text( std::ostream& os,
                                    const P4ContextReport& rep,
                                    const P4ContextJsonMeta& meta )
{
    os << std::fixed << std::setprecision( 4 );
    os << "PR-PROBE-04 Situational-Context BG P4 Probe (CPU-only, probe-only, BgState=208B unchanged)\n";
    os << "Meta: commit=" << meta.commit
       << " seeds=" << rep.seeds.size()
       << " updates=" << rep.updates_performed
       << " eval_trials=" << rep.eval_trials_per_sit
       << " threshold=" << kPassThreshold
       << " duration_sec=" << meta.duration_sec << "\n";
    os << "Hints: speech_inhibit=0 task_switch_requested=0 acc_conflict=0 pace_curiosity_drive=0\n\n";
    os << "[P4_CONTEXT_SUMMARY]\n";
    os << "  context_pass: " << rep.context_pass_count << "/" << rep.seeds.size() << "\n";
    os << "  control_no_context_pass: " << rep.no_context_pass_count << "/" << rep.seeds.size()
       << " (invalid if >= " << kInvalidControlMinSeeds << ")\n";
    os << "  control_random_reward_pass: " << rep.random_reward_pass_count << "/" << rep.seeds.size()
       << " (invalid if >= " << kInvalidControlMinSeeds << ")\n";
    os << "  info_rule_reversal_pass: " << rep.rule_reversal_pass_count << "/" << rep.seeds.size()
       << " (informational only; does not affect verdict)\n";
    os << "  P4_LEGACY: S0=" << rep.p4_legacy.sit0.hits << "/" << rep.p4_legacy.sit0.trials
       << " S1=" << rep.p4_legacy.sit1.hits << "/" << rep.p4_legacy.sit1.trials
       << " stn_brake=" << ( rep.p4_legacy.final_stn_brake_fired ? 1 : 0 )
       << " mode_action=" << static_cast<int>( rep.p4_legacy.sit0.mode_action )
       << " [" << kLegacyUnpassableNote << "]\n";
    os << "  P4_CONTEXT_VERDICT: " << verdict_label( rep ) << "\n\n";
    os << "[P4_CONTEXT_SEEDS] All " << rep.seeds.size() << " seeds:\n";
    for ( std::size_t i = 0u; i < rep.seeds.size(); ++i )
    {
        const P4ContextSeedResult& s = rep.seeds[i];
        os << "  seed[" << std::setw( 2 ) << std::setfill( '0' ) << i << "]=" << format_seed_hex( s.seed )
           << " ctx=(S0:" << s.context.sit0.hits << "/" << s.context.sit0.trials
           << ",S1:" << s.context.sit1.hits << "/" << s.context.sit1.trials << ","
           << ( s.context.pass ? "PASS" : "FAIL" ) << ")"
           << " no_ctx=(S0:" << s.no_context.sit0.hits << "/" << s.no_context.sit0.trials
           << ",S1:" << s.no_context.sit1.hits << "/" << s.no_context.sit1.trials << ","
           << ( s.no_context.pass ? "PASS" : "FAIL" ) << ")"
           << " rand_rew=(S0:" << s.random_reward.sit0.hits << "/" << s.random_reward.sit0.trials
           << ",S1:" << s.random_reward.sit1.hits << "/" << s.random_reward.sit1.trials << ","
           << ( s.random_reward.pass ? "PASS" : "FAIL" ) << ")"
           << " rev_info=(S0:" << s.rule_reversal.sit0.hits << "/" << s.rule_reversal.sit0.trials
           << ",S1:" << s.rule_reversal.sit1.hits << "/" << s.rule_reversal.sit1.trials << ")\n";
    }
}

inline void write_mode_result_json( std::ostream& os, const P4ContextModeResult& m )
{
    os << R"({"s0":)";
    learnability_probe::write_p4_sit_json( os, m.sit0 );
    os << R"(,"s1":)";
    learnability_probe::write_p4_sit_json( os, m.sit1 );
    os << R"(,"pass":)" << learnability_probe::json_bool( m.pass ) << "}";
}

inline void write_seed_result_json( std::ostream& os, const P4ContextSeedResult& s )
{
    os << R"({"seed":)";
    learnability_probe::write_json_escaped( os, format_seed_hex( s.seed ) );
    os << R"(,"context":)";
    write_mode_result_json( os, s.context );
    os << R"(,"no_context":)";
    write_mode_result_json( os, s.no_context );
    os << R"(,"random_reward":)";
    write_mode_result_json( os, s.random_reward );
    os << R"(,"rule_reversal_info":)";
    write_mode_result_json( os, s.rule_reversal );
    os << "}";
}

inline void format_p4_context_json( const P4ContextReport& rep,
                                    const P4ContextJsonMeta& meta,
                                    std::ostream& os )
{
    os << std::fixed << std::setprecision( 6 );
    os << "{\n  \"meta\": {\n"
       << "    \"probe\": \"PR-PROBE-04\",\n"
       << "    \"commit\": ";
    learnability_probe::write_json_escaped( os, meta.commit );
    os << ",\n    \"duration_sec\": ";
    learnability_probe::write_json_number( os, meta.duration_sec );
    os << ",\n    \"duration_ms\": ";
    learnability_probe::write_json_number( os, meta.duration_ms );
    os << ",\n    \"bg_state_bytes\": " << sizeof( biocore::BgState ) << "\n  },\n"
       << "  \"config\": {\n"
       << "    \"context_dim\": " << kContextDim << ",\n"
       << "    \"context_half_dim\": " << kContextHalfDim << ",\n"
       << "    \"feature_noise_std\": ";
    learnability_probe::write_json_number( os, kFeatureNoiseStd );
    os << ",\n    \"learn_rate\": ";
    learnability_probe::write_json_number( os, kLearnRate );
    os << ",\n    \"explore_prob\": ";
    learnability_probe::write_json_number( os, kExploreProb );
    os << ",\n    \"random_reward_prob\": ";
    learnability_probe::write_json_number( os, kRandomRewardProb );
    os << ",\n    \"updates\": " << rep.updates_performed << ",\n"
       << "    \"eval_trials_per_sit\": " << rep.eval_trials_per_sit << ",\n"
       << "    \"pass_threshold\": ";
    learnability_probe::write_json_number( os, kPassThreshold );
    os << ",\n    \"invalid_control_min_seeds\": " << kInvalidControlMinSeeds << "\n  },\n"
       << "  \"summary\": {\n"
       << "    \"seed_count\": " << rep.seeds.size() << ",\n"
       << "    \"context_pass_count\": " << rep.context_pass_count << ",\n"
       << "    \"no_context_pass_count\": " << rep.no_context_pass_count << ",\n"
       << "    \"random_reward_pass_count\": " << rep.random_reward_pass_count << ",\n"
       << "    \"rule_reversal_pass_count\": " << rep.rule_reversal_pass_count << ",\n"
       << "    \"control_invalid\": " << learnability_probe::json_bool( rep.control_invalid ) << ",\n"
       << "    \"passed\": " << learnability_probe::json_bool( rep.overall_pass ) << ",\n"
       << R"(    "verdict": ")" << verdict_label( rep ) << "\"\n  },\n"
       << "  \"p4_legacy\": {\n"
       << R"(    "note": ")" << kLegacyUnpassableNote << "\",\n"
       << "    \"stn_brake_fired\": " << learnability_probe::json_bool( rep.p4_legacy.final_stn_brake_fired ) << ",\n"
       << "    \"s0\": ";
    learnability_probe::write_p4_sit_json( os, rep.p4_legacy.sit0 );
    os << ",\n    \"s1\": ";
    learnability_probe::write_p4_sit_json( os, rep.p4_legacy.sit1 );
    os << ",\n    \"passed\": " << learnability_probe::json_bool( rep.p4_legacy.pass ) << "\n  },\n"
       << "  \"seeds\": [\n";
    for ( std::size_t i = 0u; i < rep.seeds.size(); ++i )
    {
        if ( i > 0u )
        {
            os << ",\n";
        }
        os << "    ";
        write_seed_result_json( os, rep.seeds[i] );
    }
    os << "\n  ]\n}\n";
}

}  // namespace p4_context_probe
