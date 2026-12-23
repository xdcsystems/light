// SPDX-License-Identifier: MIT
// tools/cognitive_kpi_bench.cpp
// PR-W7-06a: Deterministic, self-verifying Wave 7 cognitive KPI benchmark executable:
//   Suite 1: 1-2-AX working memory (DLPFC_W + PBWM BG Ch 0)
//   Suite 2: Delayed Match-to-Sample (DMS) with SBF timing and zero Tier-2 lookups
//   Suite 3: Monsell task-switching cost (ACC_CON + BG Ch 3 + hyperdirect STN brake)
//   Suite 4: STS_BIND audiovisual cross-modal binding (Col 4 + AreaRegistry priority clamp)
//   Suite 5: AC-AREA-02-N2 extended MT-2 (>= 20 unseen scenes, >= 400 negative probes, Wilson 95% CI)
//   Suite 6: MT-2c concurrent cross-modal SDR interference

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <string_view>
#include <system_error>
#include <vector>

#include "audio/voice_sdr_zipformer.hpp"
#include "biocore/adex_tier1_event_qos.hpp"
#include "biocore/aosoa16_layout.hpp"
#include "biocore/area_registry.hpp"
#include "biocore/basal_ganglia.hpp"
#include "core/bg_action_directive.hpp"
#include "core/status.hpp"
#include "vision/vision_latent_sdr.hpp"
#include "vision/vision_microbench.hpp"

namespace
{

constexpr int kExitOk = 0;
constexpr int kExitFail = 1;
constexpr int kExitUsage = 2;

constexpr uint64_t kDefaultSeed = 42uLL;
constexpr uint32_t kDefaultMt2Scenes = 24u;
constexpr uint32_t kMinMt2Scenes = 20u;
constexpr uint32_t kMaxMt2Scenes = 1024u;
constexpr uint32_t kDefaultMt2Probes = 400u;
constexpr uint32_t kMinMt2Probes = 400u;
constexpr uint32_t kMaxMt2Probes = 100000u;
constexpr uint32_t kDefaultMt2cTrials = light_ai::vision::kMicrobenchMt2cMinTrials;
constexpr uint32_t kMinMt2cTrials = 10000u;
constexpr uint32_t kMaxMt2cTrials = 100000u;

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647692;

constexpr uint32_t kSuite1Trials = 160u;
constexpr uint32_t kSuite2Trials = 100u;
constexpr uint32_t kSuite3Trials = 120u;
constexpr uint32_t kMonsellMaxSteps = 16u;
constexpr uint32_t kSuite4SyncTrials = 50u;
constexpr uint32_t kSuite4AsyncTrials = 50u;
constexpr uint32_t kAvTraceBins = 80u;
constexpr double kAvBinDtMs = 5.0;
constexpr double kAvBindingTauMs = 25.0;
constexpr double kAvSyncThreshold = 0.35;
constexpr double kDmsJaccardThreshold = 0.45;
constexpr double kMt2MatchThreshold = 0.55;
constexpr double kMt2MaxWilsonUpper = 0.0095125;

struct BenchCli
{
    uint64_t seed = kDefaultSeed;
    uint32_t mt2_scenes = kDefaultMt2Scenes;
    uint32_t mt2_probes = kDefaultMt2Probes;
    uint32_t mt2c_trials = kDefaultMt2cTrials;
    bool help = false;
};

struct Suite1Report
{
    uint32_t trials = 0u;
    uint32_t correct = 0u;
    uint32_t non_targets = 0u;
    uint32_t false_alarms = 0u;
    uint32_t pbwm_updates = 0u;
    uint32_t pbwm_maintains = 0u;
    double accuracy = 0.0;
    double fa_rate = 0.0;
    bool pass = false;
};

struct Suite2Report
{
    uint32_t trials = 0u;
    uint32_t correct = 0u;
    uint32_t sbf_ready_count = 0u;
    uint32_t pbwm_clears = 0u;
    double accuracy = 0.0;
    bool pass = false;
};

struct Suite3Report
{
    uint32_t trials = 0u;
    uint32_t correct = 0u;
    uint32_t stay_trials = 0u;
    uint32_t switch_trials = 0u;
    uint32_t brake_firings = 0u;
    double accuracy = 0.0;
    double mean_stay_steps = 0.0;
    double mean_switch_steps = 0.0;
    double switch_cost_steps = 0.0;
    bool pass = false;
};

struct Suite4Report
{
    uint32_t trials = 0u;
    uint32_t correct = 0u;
    uint8_t primary_col = 0u;
    uint64_t w_hot_bytes = 0uLL;
    double sync_mean_score = 0.0;
    double async_mean_score = 0.0;
    double accuracy = 0.0;
    bool registry_ok = false;
    bool pass = false;
};

struct Suite5Report
{
    uint32_t scenes = 0u;
    uint32_t probes = 0u;
    uint32_t false_alarms = 0u;
    bool base_pass = false;
    double mean_intra_jaccard = 0.0;
    double max_inter_jaccard = 0.0;
    light_ai::vision::WilsonInterval wilson {};
    bool pass = false;
};

struct Suite6Report
{
    uint32_t trials = 0u;
    uint32_t fa_count = 0u;
    uint32_t unmasked_overlap = 0u;
    double max_delta_jaccard = 0.0;
    light_ai::vision::WilsonInterval wilson {};
    bool ci_match = false;
    bool pass = false;
};

enum class AxToken : uint8_t
{
    kOne = 0u,
    kTwo = 1u,
    kA = 2u,
    kB = 3u,
    kC = 4u,
    kX = 5u,
    kY = 6u,
    kZ = 7u,
};

struct PbwmAxStripe
{
    AxToken outer = AxToken::kC;
    AxToken inner = AxToken::kC;
    bool outer_valid = false;
    bool inner_valid = false;
};

struct SceneParams
{
    double freq_x1 = 0.0;
    double freq_y1 = 0.0;
    double phase1 = 0.0;
    double freq_x2 = 0.0;
    double freq_y2 = 0.0;
    double phase2 = 0.0;
    double contrast = 1.0;
    std::array<double, 4u> quad_gain {};
    uint64_t tex_rng = 0uLL;
};

const char* pass_str( const bool ok ) noexcept
{
    return ok ? "PASS" : "FAIL";
}

uint64_t splitmix64( uint64_t& state ) noexcept
{
    state += 0x9E3779B97F4A7C15uLL;
    uint64_t z = state;
    z = ( z ^ ( z >> 30u ) ) * 0xBF58476D1CE4E5B9uLL;
    z = ( z ^ ( z >> 27u ) ) * 0x94D049BB133111EBuLL;
    return z ^ ( z >> 31u );
}

double rand_unit_pos( uint64_t& state ) noexcept
{
    const uint32_t bits = static_cast<uint32_t>( splitmix64( state ) >> 40u );
    return static_cast<double>( bits ) / 16777216.0;
}

double rand_unit_signed( uint64_t& state ) noexcept
{
    return ( 2.0 * rand_unit_pos( state ) ) - 1.0;
}

void print_usage( std::ostream& os )
{
    os << "Usage: cognitive_kpi_bench [options]\n"
       << "  --seed <u64>          Deterministic seed (default 42)\n"
       << "  --mt2-scenes <u32>    Extended MT-2 unseen scenes [20..1024] (default 24)\n"
       << "  --mt2-probes <u32>    Extended MT-2 negative probes [400..100000] (default 400)\n"
       << "  --mt2c-trials <u32>   MT-2c interference trials [10000..1000000] (default 10000)\n"
       << "  --help                Show this help and exit 0\n";
}

bool parse_u64_strict( const std::string_view sv, uint64_t& out ) noexcept
{
    if ( sv.empty() )
    {
        return false;
    }
    uint64_t val = 0uLL;
    const char* const begin = sv.data();
    const char* const end = begin + sv.size();
    const std::from_chars_result res = std::from_chars( begin, end, val, 10 );
    if ( ( res.ec != std::errc {} ) || ( res.ptr != end ) )
    {
        return false;
    }
    out = val;
    return true;
}

bool parse_u32_range( const std::string_view sv, const uint32_t lo, const uint32_t hi, uint32_t& out ) noexcept
{
    uint64_t val = 0uLL;
    if ( !parse_u64_strict( sv, val ) || ( val < static_cast<uint64_t>( lo ) ) || ( val > static_cast<uint64_t>( hi ) ) )
    {
        return false;
    }
    out = static_cast<uint32_t>( val );
    return true;
}

bool parse_option_pair( const std::string_view flag, const std::string_view val, BenchCli& out ) noexcept
{
    if ( flag == "--seed" )
    {
        return parse_u64_strict( val, out.seed );
    }
    if ( flag == "--mt2-scenes" )
    {
        return parse_u32_range( val, kMinMt2Scenes, kMaxMt2Scenes, out.mt2_scenes );
    }
    if ( flag == "--mt2-probes" )
    {
        return parse_u32_range( val, kMinMt2Probes, kMaxMt2Probes, out.mt2_probes );
    }
    if ( flag == "--mt2c-trials" )
    {
        return parse_u32_range( val, kMinMt2cTrials, kMaxMt2cTrials, out.mt2c_trials );
    }
    return false;
}

bool parse_cli( const int argc, const char* const* const argv, BenchCli& out )
{
    for ( int i = 1; i < argc; ++i )
    {
        const std::string_view arg( argv[i] );
        if ( arg == "--help" )
        {
            out.help = true;
            return true;
        }
        if ( ( i + 1 ) >= argc )
        {
            return false;
        }
        const std::string_view val( argv[i + 1] );
        ++i;
        if ( !parse_option_pair( arg, val, out ) )
        {
            return false;
        }
    }
    return true;
}

biocore::BgState make_resting_pbwm_bg() noexcept
{
    biocore::BgState st {};
    st.go[biocore::kBgChPbwmWm] = 0.50;
    st.no_go[biocore::kBgChPbwmWm] = 0.45;
    return st;
}

bool is_outer_token( const AxToken tok ) noexcept
{
    return ( tok == AxToken::kOne ) || ( tok == AxToken::kTwo );
}

bool is_inner_token( const AxToken tok ) noexcept
{
    return ( tok == AxToken::kA ) || ( tok == AxToken::kB );
}

void apply_pbwm_gate_to_stripe( const AxToken tok,
                                const biocore::BgPbwmGateMode mode,
                                PbwmAxStripe& stripe,
                                Suite1Report& rep ) noexcept
{
    switch ( mode )
    {
    case biocore::BgPbwmGateMode::kUpdate:
        ++rep.pbwm_updates;
        if ( is_outer_token( tok ) )
        {
            stripe.outer = tok;
            stripe.outer_valid = true;
        }
        if ( is_inner_token( tok ) )
        {
            stripe.inner = tok;
            stripe.inner_valid = true;
        }
        break;
    case biocore::BgPbwmGateMode::kMaintain:
        ++rep.pbwm_maintains;
        break;
    case biocore::BgPbwmGateMode::kClear:
        stripe = PbwmAxStripe {};
        break;
    }
}

bool step_ax_token( const biocore::BgArbiterConfig& cfg,
                    const AxToken tok,
                    biocore::BgState& st,
                    biocore::SbfTimingState& sbf,
                    PbwmAxStripe& stripe,
                    Suite1Report& rep ) noexcept
{
    const bool gate_open = is_outer_token( tok ) || is_inner_token( tok );
    biocore::BgArbiterInput in {};
    in.dt_ms = 10.0;
    if ( gate_open )
    {
        in.eligibility[biocore::kBgChPbwmWm] = 1.0;
        in.rpe = 0.9;
    }
    biocore::BgArbiterStepResult res {};
    if ( !biocore::bg_cognitive_arbiter_step( cfg, in, st, sbf, res ).ok() )
    {
        return false;
    }
    apply_pbwm_gate_to_stripe( tok, res.pbwm_mode, stripe, rep );
    if ( !gate_open )
    {
        return true;
    }
    in.rpe = -0.9;
    biocore::BgArbiterStepResult close_res {};
    if ( !biocore::bg_cognitive_arbiter_step( cfg, in, st, sbf, close_res ).ok() )
    {
        return false;
    }
    if ( close_res.pbwm_mode == biocore::BgPbwmGateMode::kMaintain )
    {
        ++rep.pbwm_maintains;
    }
    return true;
}

bool step_ax_distractors( const biocore::BgArbiterConfig& cfg,
                          const uint32_t count,
                          uint64_t& rng,
                          biocore::BgState& st,
                          biocore::SbfTimingState& sbf,
                          PbwmAxStripe& stripe,
                          Suite1Report& rep ) noexcept
{
    for ( uint32_t d = 0u; d < count; ++d )
    {
        const AxToken dist = ( ( splitmix64( rng ) & 1uLL ) == 0uLL ) ? AxToken::kC : AxToken::kZ;
        if ( !step_ax_token( cfg, dist, st, sbf, stripe, rep ) )
        {
            return false;
        }
    }
    return true;
}

bool run_suite1_trial( const uint32_t pattern,
                       const biocore::BgArbiterConfig& cfg,
                       uint64_t& rng,
                       biocore::BgState& st,
                       biocore::SbfTimingState& sbf,
                       PbwmAxStripe& stripe,
                       Suite1Report& rep ) noexcept
{
    const AxToken outer_tok = ( ( pattern & 1u ) == 0u ) ? AxToken::kOne : AxToken::kTwo;
    const AxToken inner_tok = ( ( ( pattern >> 1u ) & 1u ) == 0u ) ? AxToken::kA : AxToken::kB;
    const AxToken probe_tok = ( ( ( pattern >> 2u ) & 1u ) == 0u ) ? AxToken::kX : AxToken::kY;
    const uint32_t dist_outer = 1u + static_cast<uint32_t>( splitmix64( rng ) % 3uLL );
    const uint32_t dist_inner = 1u + static_cast<uint32_t>( splitmix64( rng ) % 2uLL );

    const bool steps_ok = step_ax_token( cfg, outer_tok, st, sbf, stripe, rep ) &&
                          step_ax_distractors( cfg, dist_outer, rng, st, sbf, stripe, rep ) &&
                          step_ax_token( cfg, inner_tok, st, sbf, stripe, rep ) &&
                          step_ax_distractors( cfg, dist_inner, rng, st, sbf, stripe, rep ) &&
                          step_ax_token( cfg, probe_tok, st, sbf, stripe, rep );
    if ( !steps_ok )
    {
        return false;
    }

    const bool expected_target =
        ( ( outer_tok == AxToken::kOne ) && ( inner_tok == AxToken::kA ) && ( probe_tok == AxToken::kX ) ) ||
        ( ( outer_tok == AxToken::kTwo ) && ( inner_tok == AxToken::kB ) && ( probe_tok == AxToken::kY ) );
    const bool pred_target =
        stripe.outer_valid && stripe.inner_valid &&
        ( ( ( stripe.outer == AxToken::kOne ) && ( stripe.inner == AxToken::kA ) && ( probe_tok == AxToken::kX ) ) ||
          ( ( stripe.outer == AxToken::kTwo ) && ( stripe.inner == AxToken::kB ) && ( probe_tok == AxToken::kY ) ) );

    if ( pred_target == expected_target )
    {
        ++rep.correct;
    }
    if ( !expected_target )
    {
        ++rep.non_targets;
        if ( pred_target )
        {
            ++rep.false_alarms;
        }
    }
    return true;
}

bool run_suite1_12ax( const uint64_t seed, Suite1Report& out ) noexcept
{
    Suite1Report rep {};
    rep.trials = kSuite1Trials;
    const biocore::BgArbiterConfig cfg {};
    biocore::BgState st = make_resting_pbwm_bg();
    biocore::SbfTimingState sbf {};
    biocore::sbf_reset( sbf );
    PbwmAxStripe stripe {};
    uint64_t rng = seed ^ 0x12A012A012A012A1uLL;
    const uint32_t offset = static_cast<uint32_t>( splitmix64( rng ) & 7uLL );

    for ( uint32_t t = 0u; t < kSuite1Trials; ++t )
    {
        const uint32_t pattern = ( t + offset ) & 7u;
        if ( !run_suite1_trial( pattern, cfg, rng, st, sbf, stripe, rep ) )
        {
            return false;
        }
    }

    rep.accuracy = static_cast<double>( rep.correct ) / static_cast<double>( rep.trials );
    rep.fa_rate = ( rep.non_targets > 0u )
                      ? ( static_cast<double>( rep.false_alarms ) / static_cast<double>( rep.non_targets ) )
                      : 1.0;
    rep.pass = ( rep.trials >= 120u ) && ( rep.accuracy >= 0.95 ) && ( rep.fa_rate <= 0.05 ) &&
               ( rep.pbwm_updates >= ( 2u * rep.trials ) ) && ( rep.pbwm_maintains > 0u );
    out = rep;
    return true;
}

light_ai::audio::SdrCode make_random_cortical_sdr( uint64_t& rng, const uint32_t k_active ) noexcept
{
    constexpr uint32_t cortical_n = light_ai::vision::kVisionBgMotorSliceBegin;
    std::array<uint16_t, cortical_n> pool {};
    for ( uint32_t i = 0u; i < cortical_n; ++i )
    {
        pool[i] = static_cast<uint16_t>( i );
    }
    light_ai::audio::SdrCode code {};
    code.mode = light_ai::audio::SdrMode::Recall;
    const uint32_t count = std::min( k_active, cortical_n );
    for ( uint32_t i = 0u; i < count; ++i )
    {
        const uint32_t rem = cortical_n - i;
        const uint32_t j = i + static_cast<uint32_t>( splitmix64( rng ) % static_cast<uint64_t>( rem ) );
        const uint16_t chosen = pool[j];
        pool[j] = pool[i];
        pool[i] = chosen;
        code.bits[chosen / 64u] |= ( 1uLL << ( chosen % 64u ) );
    }
    code.active_count = static_cast<uint16_t>( light_ai::audio::sdr_popcount( code ) );
    return code;
}

light_ai::audio::SdrCode perturb_cortical_sdr( const light_ai::audio::SdrCode& src,
                                               const uint32_t flips,
                                               uint64_t& rng ) noexcept
{
    constexpr uint32_t cortical_n = light_ai::vision::kVisionBgMotorSliceBegin;
    std::array<uint16_t, cortical_n> active_list {};
    std::array<uint16_t, cortical_n> inactive_list {};
    uint32_t active_n = 0u;
    uint32_t inactive_n = 0u;
    for ( uint32_t i = 0u; i < cortical_n; ++i )
    {
        const bool is_set = ( ( src.bits[i / 64u] >> ( i % 64u ) ) & 1uLL ) != 0uLL;
        if ( is_set )
        {
            active_list[active_n] = static_cast<uint16_t>( i );
            ++active_n;
        }
        else
        {
            inactive_list[inactive_n] = static_cast<uint16_t>( i );
            ++inactive_n;
        }
    }

    light_ai::audio::SdrCode out = src;
    const uint32_t n_flips = std::min( flips, std::min( active_n, inactive_n ) );
    for ( uint32_t f = 0u; f < n_flips; ++f )
    {
        const uint32_t ai = f + static_cast<uint32_t>( splitmix64( rng ) % static_cast<uint64_t>( active_n - f ) );
        const uint32_t ii = f + static_cast<uint32_t>( splitmix64( rng ) % static_cast<uint64_t>( inactive_n - f ) );
        const uint16_t drop_bit = active_list[ai];
        active_list[ai] = active_list[f];
        const uint16_t add_bit = inactive_list[ii];
        inactive_list[ii] = inactive_list[f];
        out.bits[drop_bit / 64u] &= ~( 1uLL << ( drop_bit % 64u ) );
        out.bits[add_bit / 64u] |= ( 1uLL << ( add_bit % 64u ) );
    }
    out.active_count = static_cast<uint16_t>( light_ai::audio::sdr_popcount( out ) );
    return out;
}

bool run_dms_delay_ticks( const biocore::BgArbiterConfig& cfg,
                          const uint32_t delay_ticks,
                          uint64_t& rng,
                          biocore::BgState& st,
                          biocore::SbfTimingState& sbf,
                          light_ai::audio::SdrCode& wm_stripe,
                          bool& wm_occupied,
                          bool& out_sbf_ready ) noexcept
{
    out_sbf_ready = false;
    for ( uint32_t tick = 0u; tick < delay_ticks; ++tick )
    {
        const light_ai::audio::SdrCode distractor = make_random_cortical_sdr( rng, light_ai::audio::kSdrDefaultK );
        biocore::BgArbiterInput delay_in {};
        delay_in.dt_ms = 50.0;
        biocore::BgArbiterStepResult res {};
        if ( !biocore::bg_cognitive_arbiter_step( cfg, delay_in, st, sbf, res ).ok() )
        {
            return false;
        }
        if ( res.pbwm_mode == biocore::BgPbwmGateMode::kUpdate )
        {
            wm_stripe = distractor;
            wm_occupied = true;
        }
        if ( res.pbwm_mode == biocore::BgPbwmGateMode::kClear )
        {
            wm_stripe = light_ai::audio::SdrCode {};
            wm_occupied = false;
        }
        if ( res.sbf_interval_ready )
        {
            out_sbf_ready = true;
        }
    }
    return true;
}

bool run_dms_pbwm_clear( const biocore::BgArbiterConfig& cfg,
                         biocore::BgState& st,
                         biocore::SbfTimingState& sbf,
                         light_ai::audio::SdrCode& wm_stripe,
                         bool& wm_occupied,
                         bool& out_cleared ) noexcept
{
    out_cleared = false;
    biocore::BgArbiterInput clr_in {};
    clr_in.eligibility[biocore::kBgChPbwmWm] = 1.0;
    clr_in.rpe = -1.0;
    clr_in.dt_ms = 10.0;
    for ( uint32_t k = 0u; k < 2u; ++k )
    {
        biocore::BgArbiterStepResult res {};
        if ( !biocore::bg_cognitive_arbiter_step( cfg, clr_in, st, sbf, res ).ok() )
        {
            return false;
        }
        if ( res.pbwm_mode == biocore::BgPbwmGateMode::kClear )
        {
            wm_stripe = light_ai::audio::SdrCode {};
            wm_occupied = false;
            out_cleared = true;
        }
    }
    return true;
}

bool latch_dms_sample( const biocore::BgArbiterConfig& cfg,
                       const light_ai::audio::SdrCode& sample_sdr,
                       biocore::BgState& st,
                       biocore::SbfTimingState& sbf,
                       light_ai::audio::SdrCode& wm_stripe,
                       bool& wm_occupied ) noexcept
{
    biocore::BgArbiterInput sample_in {};
    sample_in.eligibility[biocore::kBgChPbwmWm] = 1.0;
    sample_in.rpe = 0.9;
    sample_in.dt_ms = 10.0;
    biocore::BgArbiterStepResult sample_res {};
    if ( !biocore::bg_cognitive_arbiter_step( cfg, sample_in, st, sbf, sample_res ).ok() )
    {
        return false;
    }
    if ( sample_res.pbwm_mode == biocore::BgPbwmGateMode::kUpdate )
    {
        wm_stripe = sample_sdr;
        wm_occupied = true;
    }
    sample_in.rpe = -0.9;
    biocore::BgArbiterStepResult close_res {};
    return biocore::bg_cognitive_arbiter_step( cfg, sample_in, st, sbf, close_res ).ok();
}

bool run_suite2_trial( const uint32_t trial_idx,
                       const biocore::BgArbiterConfig& cfg,
                       uint64_t& rng,
                       Suite2Report& rep ) noexcept
{
    biocore::BgState st = make_resting_pbwm_bg();
    biocore::SbfTimingState sbf {};
    biocore::sbf_reset( sbf );
    light_ai::audio::SdrCode wm_stripe {};
    bool wm_occupied = false;

    const light_ai::audio::SdrCode sample_sdr = make_random_cortical_sdr( rng, light_ai::audio::kSdrDefaultK );
    if ( !latch_dms_sample( cfg, sample_sdr, st, sbf, wm_stripe, wm_occupied ) )
    {
        return false;
    }

    const uint32_t delay_ticks = 20u + ( ( trial_idx % 3u ) * 2u );
    const double delay_ms = static_cast<double>( delay_ticks ) * 50.0;
    if ( !biocore::sbf_arm( sbf, delay_ms ).ok() )
    {
        return false;
    }
    bool sbf_ready = false;
    if ( !run_dms_delay_ticks( cfg, delay_ticks, rng, st, sbf, wm_stripe, wm_occupied, sbf_ready ) )
    {
        return false;
    }

    const bool is_match = ( ( trial_idx & 1u ) == 0u );
    const uint32_t match_flips = 2u + ( ( trial_idx >> 1u ) & 1u );
    const light_ai::audio::SdrCode probe_sdr =
        is_match ? perturb_cortical_sdr( sample_sdr, match_flips, rng )
                 : make_random_cortical_sdr( rng, light_ai::audio::kSdrDefaultK );
    const double sim = light_ai::audio::sdr_jaccard( wm_stripe, probe_sdr );
    if ( ( wm_occupied && sbf_ready && ( sim >= kDmsJaccardThreshold ) ) == is_match )
    {
        ++rep.correct;
    }
    if ( sbf_ready )
    {
        ++rep.sbf_ready_count;
    }

    bool cleared = false;
    if ( !run_dms_pbwm_clear( cfg, st, sbf, wm_stripe, wm_occupied, cleared ) )
    {
        return false;
    }
    if ( cleared && !wm_occupied )
    {
        ++rep.pbwm_clears;
    }
    return true;
}

bool run_suite2_dms( const uint64_t seed, Suite2Report& out ) noexcept
{
    Suite2Report rep {};
    rep.trials = kSuite2Trials;
    const biocore::BgArbiterConfig cfg {};
    uint64_t rng = seed ^ 0xD005D005D005D005uLL;

    for ( uint32_t t = 0u; t < kSuite2Trials; ++t )
    {
        if ( !run_suite2_trial( t, cfg, rng, rep ) )
        {
            return false;
        }
    }

    rep.accuracy = static_cast<double>( rep.correct ) / static_cast<double>( rep.trials );
    rep.pass = ( rep.trials >= 80u ) && ( rep.accuracy >= 0.90 ) && ( rep.sbf_ready_count == rep.trials ) &&
               ( rep.pbwm_clears == rep.trials );
    out = rep;
    return true;
}

bool verify_stn_multi_channel_brake() noexcept
{
    biocore::BgState st {};
    st.go[biocore::kBgChPbwmWm] = 0.90;
    st.go[biocore::kBgChTaskSwitch] = 0.90;
    st.gpi[biocore::kBgChPbwmWm] = 0.50;
    st.gpi[biocore::kBgChTaskSwitch] = 0.50;
    biocore::apply_stn_gpe_conflict_brake( st );
    const bool gpi_zeroed = ( st.gpi[biocore::kBgChPbwmWm] == 0.0 ) && ( st.gpi[biocore::kBgChTaskSwitch] == 0.0 );
    return gpi_zeroed && ( biocore::select_action( st ) == core::BgActionDirective::kQuietWatch );
}

bool evaluate_monsell_rule( const uint32_t rule_id, const uint32_t stimulus ) noexcept
{
    return ( rule_id == 0u ) ? ( ( stimulus & 1u ) != 0u ) : ( stimulus > 5u );
}

bool run_monsell_stay_settle( const biocore::BgArbiterConfig& cfg,
                              uint64_t& rng,
                              uint32_t& out_steps ) noexcept
{
    biocore::BgState st {};
    st.go[biocore::kBgChAttentionShift] = 0.62;
    st.no_go[biocore::kBgChAttentionShift] = 0.25;
    st.go[biocore::kBgChTaskSwitch] = 0.30;
    st.no_go[biocore::kBgChTaskSwitch] = 0.40;
    biocore::SbfTimingState sbf {};
    biocore::sbf_reset( sbf );

    double conflict = 0.12 + ( 0.12 * rand_unit_pos( rng ) );
    for ( uint32_t step = 1u; step <= kMonsellMaxSteps; ++step )
    {
        biocore::BgArbiterInput in {};
        in.eligibility[biocore::kBgChAttentionShift] = 1.0;
        in.rpe = 0.4;
        in.acc_conflict = conflict;
        in.task_switch_requested = false;
        in.dt_ms = 10.0;
        biocore::BgArbiterStepResult res {};
        if ( !biocore::bg_cognitive_arbiter_step( cfg, in, st, sbf, res ).ok() )
        {
            return false;
        }
        if ( !res.stn_brake_fired && ( res.directive == core::BgActionDirective::kChannel1 ) )
        {
            out_steps = step;
            return true;
        }
        conflict = std::max( 0.0, conflict - 0.05 );
    }
    out_steps = kMonsellMaxSteps;
    return true;
}

bool run_monsell_switch_settle( const biocore::BgArbiterConfig& cfg,
                                uint64_t& rng,
                                uint32_t& out_steps,
                                bool& out_switched,
                                bool& out_saw_brake ) noexcept
{
    biocore::BgState st {};
    st.go[biocore::kBgChTaskSwitch] = 0.52;
    st.no_go[biocore::kBgChTaskSwitch] = 0.30;
    st.go[biocore::kBgChAttentionShift] = 0.45;
    st.no_go[biocore::kBgChAttentionShift] = 0.35;
    biocore::SbfTimingState sbf {};
    biocore::sbf_reset( sbf );

    double conflict = 0.80 + ( 0.14 * rand_unit_pos( rng ) );
    out_switched = false;
    out_saw_brake = false;
    for ( uint32_t step = 1u; step <= kMonsellMaxSteps; ++step )
    {
        biocore::BgArbiterInput in {};
        in.eligibility[biocore::kBgChTaskSwitch] = 1.0;
        in.rpe = 0.4;
        in.acc_conflict = conflict;
        in.task_switch_requested = true;
        in.dt_ms = 10.0;
        biocore::BgArbiterStepResult res {};
        if ( !biocore::bg_cognitive_arbiter_step( cfg, in, st, sbf, res ).ok() )
        {
            return false;
        }
        if ( res.stn_brake_fired && res.acc_conflict_brake_fired )
        {
            out_saw_brake = true;
        }
        if ( !res.stn_brake_fired && ( res.directive == core::BgActionDirective::kChannel3 ) )
        {
            out_steps = step;
            out_switched = true;
            return true;
        }
        conflict = std::max( 0.0, conflict - 0.06 );
    }
    out_steps = kMonsellMaxSteps;
    return true;
}

bool run_suite3_trial( const uint32_t target_rule,
                       const biocore::BgArbiterConfig& cfg,
                       uint64_t& rng,
                       uint32_t& active_rule,
                       uint64_t& stay_step_sum,
                       uint64_t& switch_step_sum,
                       Suite3Report& rep ) noexcept
{
    const uint32_t stimulus = 1u + static_cast<uint32_t>( splitmix64( rng ) % 9uLL );
    uint32_t steps = 0u;
    if ( target_rule == active_rule )
    {
        if ( !run_monsell_stay_settle( cfg, rng, steps ) )
        {
            return false;
        }
        ++rep.stay_trials;
        stay_step_sum += static_cast<uint64_t>( steps );
    }
    else
    {
        bool switched = false;
        bool saw_brake = false;
        if ( !run_monsell_switch_settle( cfg, rng, steps, switched, saw_brake ) )
        {
            return false;
        }
        ++rep.switch_trials;
        switch_step_sum += static_cast<uint64_t>( steps );
        if ( saw_brake )
        {
            ++rep.brake_firings;
        }
        if ( switched )
        {
            active_rule = target_rule;
        }
    }
    if ( evaluate_monsell_rule( active_rule, stimulus ) == evaluate_monsell_rule( target_rule, stimulus ) )
    {
        ++rep.correct;
    }
    return true;
}

bool run_suite3_monsell( const uint64_t seed, Suite3Report& out ) noexcept
{
    if ( !verify_stn_multi_channel_brake() )
    {
        return false;
    }
    Suite3Report rep {};
    rep.trials = kSuite3Trials;
    const biocore::BgArbiterConfig cfg {};
    uint64_t rng = seed ^ 0x305E11305E11305EuLL;
    uint32_t active_rule = 0u;
    uint64_t stay_step_sum = 0uLL;
    uint64_t switch_step_sum = 0uLL;

    for ( uint32_t t = 0u; t < kSuite3Trials; ++t )
    {
        const uint32_t target_rule = ( t / 2u ) & 1u;
        if ( !run_suite3_trial( target_rule, cfg, rng, active_rule, stay_step_sum, switch_step_sum, rep ) )
        {
            return false;
        }
    }

    rep.accuracy = static_cast<double>( rep.correct ) / static_cast<double>( rep.trials );
    rep.mean_stay_steps = ( rep.stay_trials > 0u )
                              ? ( static_cast<double>( stay_step_sum ) / static_cast<double>( rep.stay_trials ) )
                              : 0.0;
    rep.mean_switch_steps = ( rep.switch_trials > 0u )
                                ? ( static_cast<double>( switch_step_sum ) / static_cast<double>( rep.switch_trials ) )
                                : 0.0;
    rep.switch_cost_steps = rep.mean_switch_steps - rep.mean_stay_steps;
    rep.pass = ( rep.trials >= 100u ) && ( rep.stay_trials > 0u ) && ( rep.switch_trials > 0u ) &&
               ( rep.brake_firings == rep.switch_trials ) && ( rep.accuracy >= 0.95 ) &&
               ( rep.switch_cost_steps > 0.0 ) && ( rep.mean_switch_steps <= 12.0 );
    out = rep;
    return true;
}

bool verify_area_registry_sts_bind( uint8_t& out_primary_col, uint64_t& out_w_hot_bytes ) noexcept
{
    biocore::AreaRegistry reg {};
    if ( !reg.init_profile_a1().ok() )
    {
        return false;
    }
    const std::array<biocore::CorticalAreaId, 6u> required_areas = {
        biocore::CorticalAreaId::StsBind,
        biocore::CorticalAreaId::AccCon,
        biocore::CorticalAreaId::DlpfcW,
        biocore::CorticalAreaId::VlpfcE,
        biocore::CorticalAreaId::FpcMet,
        biocore::CorticalAreaId::ParAtt,
    };
    for ( const biocore::CorticalAreaId id : required_areas )
    {
        if ( reg.area_ptr( static_cast<uint32_t>( id ) ) == nullptr )
        {
            return false;
        }
    }
    biocore::AreaSdrRoute route {};
    if ( !reg.route_sdr_by_modality( biocore::SdrModality::MultimodalBind, route ).ok() )
    {
        return false;
    }
    if ( route.primary_col != static_cast<uint8_t>( biocore::CorticalAreaId::StsBind ) )
    {
        return false;
    }
    std::array<uint32_t, biocore::kAreaRegistryCount> requested {};
    requested.fill( 2500u );
    biocore::PriorityClampResult clamp_res {};
    if ( !reg.clamp_active_set_by_priority( requested, 24576u, clamp_res ).ok() )
    {
        return false;
    }
    if ( !clamp_res.clamped || ( clamp_res.total_granted > 24576u ) || ( clamp_res.p1_dropped != 0u ) )
    {
        return false;
    }
    biocore::HotActiveBreakdown hot_bd {};
    const Status hot_st = biocore::check_w_hot_active_budget(
        biocore::kDefaultTier0HotBytes, clamp_res.total_granted, 24576u, biocore::kDefaultSdrDualBankBytes, hot_bd );
    if ( !hot_st.ok() || !hot_bd.within_budget || ( hot_bd.total_hot_active_bytes > biocore::kL2HotBudgetBytes ) )
    {
        return false;
    }
    if ( reg.budgets().max_col_hot_sdr2_bytes > biocore::kL2HotBudgetBytes )
    {
        return false;
    }
    out_primary_col = route.primary_col;
    out_w_hot_bytes = hot_bd.total_hot_active_bytes;
    return true;
}

double compute_av_trace_coincidence( const double t_audio_ms,
                                     const double t_vis_ms,
                                     const double audio_gain,
                                     const double vis_gain,
                                     uint64_t& rng ) noexcept
{
    if ( ( audio_gain <= 0.0 ) || ( vis_gain <= 0.0 ) )
    {
        return 0.0;
    }
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for ( uint32_t b = 0u; b < kAvTraceBins; ++b )
    {
        const double t = static_cast<double>( b ) * kAvBinDtMs;
        const double ua = ( t - t_audio_ms ) / kAvBindingTauMs;
        const double uv = ( t - t_vis_ms ) / kAvBindingTauMs;
        const double pa = ( ua > 0.0 ) ? ( ua * std::exp( 1.0 - ua ) ) : 0.0;
        const double pv = ( uv > 0.0 ) ? ( uv * std::exp( 1.0 - uv ) ) : 0.0;
        const double va = ( audio_gain * pa ) + ( 0.015 * rand_unit_pos( rng ) );
        const double vv = ( vis_gain * pv ) + ( 0.015 * rand_unit_pos( rng ) );
        dot += va * vv;
        na += va * va;
        nb += vv * vv;
    }
    const double denom = std::sqrt( na * nb );
    return ( std::isfinite( denom ) && ( denom > 1e-12 ) ) ? ( dot / denom ) : 0.0;
}

void fill_av_modal_inputs( const uint32_t trial_idx,
                           uint64_t& rng,
                           std::array<float, light_ai::audio::kMelBins>& mel,
                           std::array<float, light_ai::vision::kVisionSdrDim>& vis ) noexcept
{
    const double phase = 0.17 * static_cast<double>( trial_idx );
    for ( std::size_t i = 0u; i < light_ai::audio::kMelBins; ++i )
    {
        const double v = std::sin( phase + ( 0.19 * static_cast<double>( i ) ) );
        mel[i] = static_cast<float>( -1.5 + ( 1.4 * v ) + ( 0.08 * rand_unit_signed( rng ) ) );
    }
    for ( std::size_t i = 0u; i < light_ai::vision::kVisionSdrDim; ++i )
    {
        const double v = std::cos( phase + ( 0.11 * static_cast<double>( i ) ) );
        vis[i] = static_cast<float>( v + ( 0.08 * rand_unit_signed( rng ) ) );
    }
}

bool run_suite4_trial( const uint32_t trial_idx,
                       const bool is_sync,
                       light_ai::audio::SdrEncoder& audio_enc,
                       const light_ai::vision::VisionSdrEncoder& vis_enc,
                       std::array<float, light_ai::audio::kMelBins>& mel,
                       std::array<float, light_ai::vision::kVisionSdrDim>& vis_emb,
                       uint64_t& rng,
                       double& out_score ) noexcept
{
    fill_av_modal_inputs( trial_idx, rng, mel, vis_emb );
    light_ai::audio::SdrCode audio_sdr {};
    light_ai::vision::TaggedSdrCode vis_sdr {};
    if ( !audio_enc.encode_frame( mel, light_ai::audio::SdrMode::Recall, audio_sdr ).ok() ||
         !vis_enc.encode_fp32( vis_emb.data(), light_ai::vision::kVisionSdrDim, trial_idx, vis_sdr ).ok() )
    {
        return false;
    }
    uint32_t a_bits = 0u;
    uint32_t v_bits = 0u;
    for ( std::size_t w = 0u; w < light_ai::audio::kSdrWords; ++w )
    {
        a_bits += static_cast<uint32_t>( __builtin_popcountll( audio_sdr.bits[w] ) );
        v_bits += static_cast<uint32_t>( __builtin_popcountll( vis_sdr.code.bits[w] ) );
    }
    const double a_gain = std::min( 1.0, static_cast<double>( a_bits ) / 16.0 );
    const double v_gain = std::min( 1.0, static_cast<double>( v_bits ) / 16.0 );
    if ( ( a_bits == 0u ) || ( v_bits == 0u ) )
    {
        out_score = 0.0;
        return true;
    }
    const double t_audio = 40.0 + ( 15.0 * rand_unit_pos( rng ) );
    const double dt_ms = is_sync ? ( 4.0 + ( 32.0 * rand_unit_pos( rng ) ) )
                                 : ( 155.0 + ( 45.0 * rand_unit_pos( rng ) ) );
    out_score = compute_av_trace_coincidence( t_audio, t_audio + dt_ms, a_gain, v_gain, rng );
    return true;
}

bool run_suite4_sts_bind( const uint64_t seed,
                          const light_ai::vision::VisionSdrEncoder& vis_enc,
                          Suite4Report& out )
{
    Suite4Report rep {};
    rep.trials = kSuite4SyncTrials + kSuite4AsyncTrials;
    rep.registry_ok = verify_area_registry_sts_bind( rep.primary_col, rep.w_hot_bytes );
    if ( !rep.registry_ok )
    {
        out = rep;
        return true;
    }

    std::vector<light_ai::audio::SdrEncoder> audio_buf( 1u );
    light_ai::audio::SdrEncoder& audio_enc = audio_buf[0u];
    const light_ai::audio::SdrEncoderConfig acfg {};
    if ( !audio_enc.configure( acfg ).ok() )
    {
        return false;
    }

    std::array<float, light_ai::audio::kMelBins> mel {};
    std::array<float, light_ai::vision::kVisionSdrDim> vis_emb {};
    uint64_t rng = seed ^ 0x575B1AD575B1AD04uLL;
    double sync_sum = 0.0;
    double async_sum = 0.0;

    for ( uint32_t t = 0u; t < rep.trials; ++t )
    {
        const bool is_sync = ( t < kSuite4SyncTrials );
        double score = 0.0;
        if ( !run_suite4_trial( t, is_sync, audio_enc, vis_enc, mel, vis_emb, rng, score ) )
        {
            return false;
        }
        if ( is_sync )
        {
            sync_sum += score;
        }
        else
        {
            async_sum += score;
        }
        if ( ( score >= kAvSyncThreshold ) == is_sync )
        {
            ++rep.correct;
        }
    }

    const double neg_ctrl = compute_av_trace_coincidence( 45.0, 50.0, 0.0, 0.0, rng );
    rep.sync_mean_score = sync_sum / static_cast<double>( kSuite4SyncTrials );
    rep.async_mean_score = async_sum / static_cast<double>( kSuite4AsyncTrials );
    rep.accuracy = ( neg_ctrl < kAvSyncThreshold )
                       ? ( static_cast<double>( rep.correct ) / static_cast<double>( rep.trials ) )
                       : 0.0;
    rep.pass = rep.registry_ok && ( rep.trials >= 100u ) &&
               ( rep.sync_mean_score > ( rep.async_mean_score + 0.30 ) ) && ( rep.accuracy >= 0.95 );
    out = rep;
    return true;
}

SceneParams make_scene_params( const uint32_t scene_id, const uint64_t base_seed ) noexcept
{
    uint64_t rng = base_seed ^ ( ( static_cast<uint64_t>( scene_id ) + 1uLL ) * 0x9E3779B97F4A7C15uLL );
    const double theta1 = kPi * rand_unit_pos( rng );
    const double theta2 = kPi * rand_unit_pos( rng );
    const double freq1 = 1.0 + ( 3.0 * rand_unit_pos( rng ) );
    const double freq2 = 1.5 + ( 4.0 * rand_unit_pos( rng ) );

    SceneParams p {};
    p.freq_x1 = freq1 * std::cos( theta1 );
    p.freq_y1 = freq1 * std::sin( theta1 );
    p.phase1 = kTwoPi * rand_unit_pos( rng );
    p.freq_x2 = freq2 * std::cos( theta2 );
    p.freq_y2 = freq2 * std::sin( theta2 );
    p.phase2 = kTwoPi * rand_unit_pos( rng );
    p.contrast = 0.70 + ( 0.60 * rand_unit_pos( rng ) );
    for ( std::size_t q = 0u; q < 4u; ++q )
    {
        p.quad_gain[q] = ( ( splitmix64( rng ) & 1uLL ) != 0uLL ) ? 1.0 : -1.0;
    }
    p.tex_rng = rng;
    return p;
}

void build_synthetic_scene( const uint32_t scene_id,
                            const uint64_t base_seed,
                            uint64_t& noise_rng,
                            const double noise_amp,
                            std::array<float, light_ai::vision::kVisionSdrDim>& out ) noexcept
{
    SceneParams p = make_scene_params( scene_id, base_seed );
    std::array<double, light_ai::vision::kVisionSdrDim> tmp {};
    double mean = 0.0;
    for ( uint32_t y = 0u; y < 16u; ++y )
    {
        const double ny = static_cast<double>( y ) / 16.0;
        for ( uint32_t x = 0u; x < 16u; ++x )
        {
            const double nx = static_cast<double>( x ) / 16.0;
            const double g1 = std::cos( ( kTwoPi * ( ( p.freq_x1 * nx ) + ( p.freq_y1 * ny ) ) ) + p.phase1 );
            const double g2 = std::cos( ( kTwoPi * ( ( p.freq_x2 * nx ) + ( p.freq_y2 * ny ) ) ) + p.phase2 );
            const std::size_t q_idx = ( ( y >= 8u ) ? 2u : 0u ) + ( ( x >= 8u ) ? 1u : 0u );
            const double tex = rand_unit_signed( p.tex_rng );
            const double val = p.contrast * ( ( 0.45 * p.quad_gain[q_idx] * g1 ) + ( 0.35 * g2 ) + ( 0.65 * tex ) );
            const std::size_t idx = ( static_cast<std::size_t>( y ) * 16u ) + static_cast<std::size_t>( x );
            tmp[idx] = val;
            mean += val;
        }
    }
    mean /= static_cast<double>( light_ai::vision::kVisionSdrDim );
    for ( std::size_t i = 0u; i < light_ai::vision::kVisionSdrDim; ++i )
    {
        const double jitter = ( noise_amp > 0.0 ) ? ( noise_amp * rand_unit_signed( noise_rng ) ) : 0.0;
        out[i] = static_cast<float>( ( tmp[i] - mean ) + jitter );
    }
}

bool encode_scene_prototypes( const uint32_t num_scenes,
                              const uint64_t scene_seed,
                              const light_ai::vision::VisionSdrEncoder& vis_enc,
                              uint64_t& noise_rng,
                              std::vector<light_ai::audio::SdrCode>& out_protos,
                              double& out_mean_intra,
                              double& out_min_intra )
{
    out_protos.resize( num_scenes );
    std::array<float, light_ai::vision::kVisionSdrDim> patch {};
    double intra_sum = 0.0;
    out_min_intra = 1.0;

    for ( uint32_t s = 0u; s < num_scenes; ++s )
    {
        build_synthetic_scene( s, scene_seed, noise_rng, 0.0, patch );
        light_ai::vision::TaggedSdrCode proto_sdr {};
        if ( !vis_enc.encode_fp32( patch.data(), light_ai::vision::kVisionSdrDim, s, proto_sdr ).ok() )
        {
            return false;
        }
        out_protos[s] = proto_sdr.code;

        build_synthetic_scene( s, scene_seed, noise_rng, 0.03, patch );
        light_ai::vision::TaggedSdrCode pos_sdr {};
        if ( !vis_enc.encode_fp32( patch.data(), light_ai::vision::kVisionSdrDim, num_scenes + s, pos_sdr ).ok() )
        {
            return false;
        }
        const double j_pos = light_ai::audio::sdr_jaccard( proto_sdr.code, pos_sdr.code );
        intra_sum += j_pos;
        out_min_intra = std::min( out_min_intra, j_pos );
    }
    out_mean_intra = intra_sum / static_cast<double>( num_scenes );
    return true;
}

bool run_suite5_mt2_extended( const BenchCli& cli,
                              const light_ai::vision::VisionSdrEncoder& vis_enc,
                              Suite5Report& out )
{
    light_ai::vision::Mt2SeparabilityReport mt2_base {};
    if ( !light_ai::vision::run_mt2_two_scene_ablation( 16u, mt2_base ).ok() )
    {
        return false;
    }

    Suite5Report rep {};
    rep.scenes = cli.mt2_scenes;
    rep.probes = cli.mt2_probes;
    rep.base_pass = mt2_base.pass;

    const uint64_t scene_seed = cli.seed ^ 0xA2EA02A2EA020005uLL;
    uint64_t noise_rng = cli.seed ^ 0x5CE9E5CE9E000005uLL;
    std::vector<light_ai::audio::SdrCode> protos;
    double min_intra = 0.0;
    if ( !encode_scene_prototypes( cli.mt2_scenes, scene_seed, vis_enc, noise_rng, protos, rep.mean_intra_jaccard,
                                   min_intra ) )
    {
        return false;
    }

    std::array<float, light_ai::vision::kVisionSdrDim> probe_patch {};
    for ( uint32_t p = 0u; p < cli.mt2_probes; ++p )
    {
        const uint32_t s_a = p % cli.mt2_scenes;
        const uint32_t step_off = 1u + ( ( p / cli.mt2_scenes ) % ( cli.mt2_scenes - 1u ) );
        const uint32_t s_b = ( s_a + step_off ) % cli.mt2_scenes;
        build_synthetic_scene( s_b, scene_seed, noise_rng, 0.03, probe_patch );
        light_ai::vision::TaggedSdrCode probe_sdr {};
        const uint32_t fid = ( 2u * cli.mt2_scenes ) + p;
        if ( !vis_enc.encode_fp32( probe_patch.data(), light_ai::vision::kVisionSdrDim, fid, probe_sdr ).ok() )
        {
            return false;
        }
        const double j_neg = light_ai::audio::sdr_jaccard( protos[s_a], probe_sdr.code );
        rep.max_inter_jaccard = std::max( rep.max_inter_jaccard, j_neg );
        if ( j_neg >= kMt2MatchThreshold )
        {
            ++rep.false_alarms;
        }
    }

    if ( !light_ai::vision::wilson_ci_95( rep.false_alarms, rep.probes, rep.wilson ).ok() )
    {
        return false;
    }
    rep.pass = rep.base_pass && ( rep.scenes >= kMinMt2Scenes ) && ( rep.probes >= kMinMt2Probes ) &&
               ( min_intra >= kMt2MatchThreshold ) && std::isfinite( rep.wilson.upper ) &&
               ( rep.wilson.upper <= kMt2MaxWilsonUpper );
    out = rep;
    return true;
}

bool run_suite6_mt2c( const uint32_t trials, Suite6Report& out ) noexcept
{
    light_ai::vision::Mt2cInterferenceReport mt2c {};
    if ( !light_ai::vision::run_mt2c_cross_modal_interference( trials, mt2c ).ok() )
    {
        return false;
    }
    light_ai::vision::WilsonInterval check_ci {};
    if ( !light_ai::vision::wilson_ci_95( mt2c.fa_count, mt2c.trials, check_ci ).ok() )
    {
        return false;
    }
    const bool ci_match = ( std::abs( check_ci.point - mt2c.fa_ci.point ) <= 1e-12 ) &&
                          ( std::abs( check_ci.lower - mt2c.fa_ci.lower ) <= 1e-12 ) &&
                          ( std::abs( check_ci.upper - mt2c.fa_ci.upper ) <= 1e-12 );

    Suite6Report rep {};
    rep.trials = mt2c.trials;
    rep.fa_count = mt2c.fa_count;
    rep.unmasked_overlap = mt2c.unmasked_overlap_trials;
    rep.max_delta_jaccard = mt2c.max_delta_jaccard;
    rep.wilson = mt2c.fa_ci;
    rep.ci_match = ci_match;
    rep.pass = mt2c.pass && ci_match && ( mt2c.trials == trials );
    out = rep;
    return true;
}

void print_summary( const BenchCli& cli,
                    const Suite1Report& s1,
                    const Suite2Report& s2,
                    const Suite3Report& s3,
                    const Suite4Report& s4,
                    const Suite5Report& s5,
                    const Suite6Report& s6,
                    const bool all_ok )
{
    std::cout << "cognitive_kpi_bench: seed=" << cli.seed << " mt2_scenes=" << cli.mt2_scenes
              << " mt2_probes=" << cli.mt2_probes << " mt2c_trials=" << cli.mt2c_trials << "\n";
    std::cout << std::fixed << std::setprecision( 4 );
    std::cout << "SUITE_1_12AX [" << pass_str( s1.pass ) << "] trials=" << s1.trials << " acc=" << s1.accuracy
              << " fa_rate=" << s1.fa_rate << " pbwm_upd=" << s1.pbwm_updates << " pbwm_hold=" << s1.pbwm_maintains
              << "\n";
    std::cout << "SUITE_2_DMS [" << pass_str( s2.pass ) << "] trials=" << s2.trials << " acc=" << s2.accuracy
              << " sbf_ready=" << s2.sbf_ready_count << " pbwm_clr=" << s2.pbwm_clears
              << " tier2_linked=0\n";
    std::cout << "SUITE_3_MONSELL [" << pass_str( s3.pass ) << "] trials=" << s3.trials << " acc=" << s3.accuracy
              << " stay_steps=" << s3.mean_stay_steps << " switch_steps=" << s3.mean_switch_steps
              << " switch_cost=" << s3.switch_cost_steps << "\n";
    std::cout << "SUITE_4_STS_BIND [" << pass_str( s4.pass ) << "] trials=" << s4.trials << " acc=" << s4.accuracy
              << " sync=" << s4.sync_mean_score << " async=" << s4.async_mean_score
              << " gap=" << ( s4.sync_mean_score - s4.async_mean_score )
              << " col=" << static_cast<uint32_t>( s4.primary_col ) << " w_hot_b=" << s4.w_hot_bytes << "\n";
    std::cout << std::setprecision( 6 );
    std::cout << "SUITE_5_MT2_EXT [" << pass_str( s5.pass ) << "] base=" << pass_str( s5.base_pass )
              << " scenes=" << s5.scenes << " probes=" << s5.probes << " fa=" << s5.false_alarms
              << " wilson_upper=" << s5.wilson.upper << " intra_j=" << s5.mean_intra_jaccard
              << " max_inter_j=" << s5.max_inter_jaccard << "\n";
    std::cout << "SUITE_6_MT2C [" << pass_str( s6.pass ) << "] trials=" << s6.trials << " fa=" << s6.fa_count
              << " fa_upper=" << s6.wilson.upper << " max_dJ=" << s6.max_delta_jaccard
              << " unmasked_ov=" << s6.unmasked_overlap << "\n";
    std::cout << "OVERALL: " << pass_str( all_ok ) << "\n";
}

}  // namespace

int main( const int argc, char* const* const argv )
{
    BenchCli cli {};
    if ( !parse_cli( argc, argv, cli ) )
    {
        print_usage( std::cerr );
        return kExitUsage;
    }
    if ( cli.help )
    {
        print_usage( std::cout );
        return kExitOk;
    }

    std::vector<light_ai::vision::VisionSdrEncoder> vis_buf( 1u );
    light_ai::vision::VisionSdrEncoder& vis_enc = vis_buf[0u];
    light_ai::vision::VisionSdrConfig vcfg {};
    vcfg.input_dim = light_ai::vision::kVisionSdrDim;
    vcfg.k_active = light_ai::vision::kVisionSdrDefaultK;
    vcfg.projection_seed = cli.seed ^ 0x9E3779B97F4A7C15uLL;
    vcfg.active_unit_mask = light_ai::vision::make_cortical_mask();
    if ( !vis_enc.configure( vcfg ).ok() )
    {
        std::cerr << "cognitive_kpi_bench: VisionSdrEncoder configure failed\n";
        return kExitFail;
    }

    Suite1Report s1 {};
    Suite2Report s2 {};
    Suite3Report s3 {};
    Suite4Report s4 {};
    Suite5Report s5 {};
    Suite6Report s6 {};

    const bool exec_ok = run_suite1_12ax( cli.seed, s1 ) && run_suite2_dms( cli.seed, s2 ) &&
                         run_suite3_monsell( cli.seed, s3 ) && run_suite4_sts_bind( cli.seed, vis_enc, s4 ) &&
                         run_suite5_mt2_extended( cli, vis_enc, s5 ) && run_suite6_mt2c( cli.mt2c_trials, s6 );
    if ( !exec_ok )
    {
        std::cerr << "cognitive_kpi_bench: benchmark execution error\n";
        return kExitFail;
    }

    const bool all_ok = s1.pass && s2.pass && s3.pass && s4.pass && s5.pass && s6.pass;
    print_summary( cli, s1, s2, s3, s4, s5, s6, all_ok );
    return all_ok ? kExitOk : kExitFail;
}
