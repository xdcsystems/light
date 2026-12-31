// SPDX-License-Identifier: MIT
// Day-0 T5 deterministic 3-cycle consolidation (K-59) + BgAutonomyGuard (K-58) benchmark.
// Produces strict JSON inputs for scripts/bio_consolidation_3cycle_runner.py and
// scripts/run_day0_dag_wrapper.py --mode t5 without modifying /opt/light_ai.

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>

#include "audio/ec_index_calib_sprt.hpp"
#include "biocore/ewc_sleep_guard.hpp"
#include "biocore/schema_consolidation_gate.hpp"
#include "biocore/sleep_replay_planner.hpp"
#include "core/bg_autonomy_guard.hpp"
#include "core/nightly_sleep_fsm.hpp"
#include "core/sha256.hpp"
#include "training/weight_norm.hpp"

namespace {

constexpr std::size_t kNumLessons = 3u;
constexpr std::size_t kFeatureDim = 64u;
constexpr std::size_t kWeightCount = kNumLessons * kFeatureDim;
constexpr std::size_t kSharedDimEnd = 32u;
constexpr std::size_t kBPrivateEnd = 48u;
constexpr std::size_t kEpisodesPerLesson = 64u;
constexpr std::size_t kMinProbesPerLesson = 200u;
constexpr std::size_t kMaxProbesPerLesson = 512u;

constexpr double kRetentionBandDropMax = 0.10;
constexpr double kAcquisitionMinAcc = 0.75;
constexpr double kMinNonzeroEwcDeltaFrac = 0.15;
constexpr double kEwcLambdaStrength = 16.0;
constexpr double kEwcImportanceDecay = 0.85;
constexpr double kEwcMaxDampingRatio = 0.90;
constexpr const char* kEwcLambdaLabel = "lambda_16_decay_0p85_maxdamp_0p90";

constexpr float kLrAwake = 0.025f;
constexpr float kLrSleepBase = 0.14f;
constexpr float kSharedBGain = 0.65f;
constexpr float kOppScaleAwake = 0.25f;
constexpr float kOppScaleSleep = 0.55f;
constexpr float kEpisodeNoiseAmp = 0.35f;
constexpr float kProbeNoiseAmp = 0.65f;
constexpr uint32_t kFisherSamplePasses = 6u;

enum class BranchMode : uint8_t
{
    kEwcOn = 0u,
    kEwcOff = 1u,
    kPlaceboNight = 2u
};

struct CliOptions
{
    std::string metrics_out;
    std::string k58_out;
    std::string prereg_out;
    uint64_t seed = 42uLL;
    uint32_t probes_per_lesson = static_cast<uint32_t>( kMinProbesPerLesson );
    bool show_help = false;
};

struct Corpus
{
    uint64_t rng_seed = 0uLL;
    uint32_t probes_per_lesson = 0u;
    std::array<std::array<float, kFeatureDim>, kNumLessons> prototypes {};
    std::array<std::array<std::array<float, kFeatureDim>, kEpisodesPerLesson>, kNumLessons> episodes {};
    std::array<std::array<std::array<float, kFeatureDim>, kMaxProbesPerLesson>, kNumLessons> probes {};
    std::string episodes_sha256;
    std::string probes_sha256;
};

struct BranchState
{
    std::array<float, kWeightCount> weights {};
    std::array<double, kWeightCount> weights_f64 {};
    std::array<uint8_t, kWeightCount> importance {};
    std::array<float, kWeightCount> raw_delta {};
    std::array<float, kWeightCount> damped_delta {};
    std::array<float, kWeightCount> grad_sq {};
};

struct BranchMetrics
{
    uint64_t rng_seed = 0uLL;
    uint32_t probes_per_lesson = 0u;
    double acc_a_after_n1 = 0.0;
    double acc_a_after_n2 = 0.0;
    double acc_a_after_n3 = 0.0;
    double acc_b_after_n2 = 0.0;
    double acc_b_after_n3 = 0.0;
    double acc_c_after_n3 = 0.0;
    double ewc_protected_nonzero_delta_frac = 0.0;
    double conflict_probe_margin_b_vs_a = 0.0;
    double weight_norm_drift = 0.0;
    double fa_sprt_rate = 0.0;
    uint32_t prune_count = 0u;
};

struct K58Report
{
    bool passed = false;
    uint32_t limiters_verified = 0u;
    bool limiter1_habituation_ok = false;
    bool limiter2_night_vocalization_ok = false;
    bool limiter3_curiosity_collapse_ok = false;
    bool ablation_ok = false;
    bool nan_fail_closed_ok = false;
};

uint64_t next_splitmix64( uint64_t& state ) noexcept
{
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = ( z ^ ( z >> 30u ) ) * 0xBF58476D1CE4E5B9ULL;
    z = ( z ^ ( z >> 27u ) ) * 0x94D049BB133111EBULL;
    return z ^ ( z >> 31u );
}

float rand_signed( uint64_t& state ) noexcept
{
    const uint64_t bits = next_splitmix64( state ) >> 11u;
    const double unit = static_cast<double>( bits ) * ( 1.0 / 9007199254740992.0 );
    return static_cast<float>( ( 2.0 * unit ) - 1.0 );
}

void hash_u32_le( core::Sha256Hasher& hasher, const uint32_t value ) noexcept
{
    const std::array<uint8_t, 4u> buf {
        static_cast<uint8_t>( value & 0xFFu ),
        static_cast<uint8_t>( ( value >> 8u ) & 0xFFu ),
        static_cast<uint8_t>( ( value >> 16u ) & 0xFFu ),
        static_cast<uint8_t>( ( value >> 24u ) & 0xFFu )
    };
    hasher.update( buf.data(), buf.size() );
}

void hash_f32_le( core::Sha256Hasher& hasher, const float value ) noexcept
{
    uint32_t bits = 0u;
    std::memcpy( &bits, &value, sizeof( bits ) );
    hash_u32_le( hasher, bits );
}

void build_prototypes( const uint64_t seed, Corpus& out ) noexcept
{
    uint64_t st = seed ^ 0xA5A5A5A55A5A5A5AULL;
    for ( std::size_t d = 0u; d < kSharedDimEnd; ++d )
    {
        const float sign = ( rand_signed( st ) >= 0.0f ) ? 1.0f : -1.0f;
        out.prototypes[ 0u ][ d ] = sign;
        out.prototypes[ 1u ][ d ] = sign;
    }
    for ( std::size_t d = kSharedDimEnd; d < kBPrivateEnd; ++d )
    {
        out.prototypes[ 1u ][ d ] = ( rand_signed( st ) >= 0.0f ) ? 1.2f : -1.2f;
    }
    for ( std::size_t d = kBPrivateEnd; d < kFeatureDim; ++d )
    {
        out.prototypes[ 2u ][ d ] = ( rand_signed( st ) >= 0.0f ) ? 1.2f : -1.2f;
    }
}

void sample_corpus( const uint64_t seed, const uint32_t probes_per_lesson, Corpus& out )
{
    const uint32_t clamped_probes = std::clamp(
        probes_per_lesson,
        static_cast<uint32_t>( kMinProbesPerLesson ),
        static_cast<uint32_t>( kMaxProbesPerLesson ) );
    out.rng_seed = seed;
    out.probes_per_lesson = clamped_probes;
    build_prototypes( seed, out );

    uint64_t ep_rng = seed ^ 0x1111111111111111ULL;
    core::Sha256Hasher ep_hash;
    for ( std::size_t c = 0u; c < kNumLessons; ++c )
    {
        const uint8_t cls_byte = static_cast<uint8_t>( c );
        ep_hash.update( &cls_byte, 1u );
        hash_u32_le( ep_hash, static_cast<uint32_t>( kEpisodesPerLesson ) );
        for ( std::size_t e = 0u; e < kEpisodesPerLesson; ++e )
        {
            for ( std::size_t d = 0u; d < kFeatureDim; ++d )
            {
                const float val = out.prototypes[ c ][ d ] + ( kEpisodeNoiseAmp * rand_signed( ep_rng ) );
                out.episodes[ c ][ e ][ d ] = val;
                hash_f32_le( ep_hash, val );
            }
        }
    }
    out.episodes_sha256 = ep_hash.finish_hex();

    uint64_t pr_rng = seed ^ 0x2222222222222222ULL;
    core::Sha256Hasher pr_hash;
    for ( std::size_t c = 0u; c < kNumLessons; ++c )
    {
        const uint8_t cls_byte = static_cast<uint8_t>( c );
        pr_hash.update( &cls_byte, 1u );
        hash_u32_le( pr_hash, clamped_probes );
        for ( uint32_t p = 0u; p < clamped_probes; ++p )
        {
            for ( std::size_t d = 0u; d < kFeatureDim; ++d )
            {
                const float val = out.prototypes[ c ][ d ] + ( kProbeNoiseAmp * rand_signed( pr_rng ) );
                out.probes[ c ][ p ][ d ] = val;
                hash_f32_le( pr_hash, val );
            }
        }
    }
    out.probes_sha256 = pr_hash.finish_hex();
}

float dot_class( const BranchState& state, const std::size_t cls, const std::array<float, kFeatureDim>& vec ) noexcept
{
    double acc = 0.0;
    const std::size_t base = cls * kFeatureDim;
    for ( std::size_t d = 0u; d < kFeatureDim; ++d )
    {
        acc += static_cast<double>( state.weights[ base + d ] ) * static_cast<double>( vec[ d ] );
    }
    return static_cast<float>( acc );
}

double eval_lesson_accuracy( const BranchState& state, const Corpus& corpus, const std::size_t cls ) noexcept
{
    uint32_t correct = 0u;
    for ( uint32_t p = 0u; p < corpus.probes_per_lesson; ++p )
    {
        const auto& vec = corpus.probes[ cls ][ p ];
        const float s0 = dot_class( state, 0u, vec );
        const float s1 = dot_class( state, 1u, vec );
        const float s2 = dot_class( state, 2u, vec );
        std::size_t best = 0u;
        float best_val = s0;
        if ( s1 > best_val )
        {
            best = 1u;
            best_val = s1;
        }
        if ( s2 > best_val )
        {
            best = 2u;
        }
        if ( best == cls )
        {
            ++correct;
        }
    }
    return static_cast<double>( correct ) / static_cast<double>( corpus.probes_per_lesson );
}

double eval_conflict_margin_b_vs_a( const BranchState& state, const Corpus& corpus ) noexcept
{
    double sum_margin = 0.0;
    for ( uint32_t p = 0u; p < corpus.probes_per_lesson; ++p )
    {
        const auto& vec = corpus.probes[ 1u ][ p ];
        const double sb = static_cast<double>( dot_class( state, 1u, vec ) );
        const double sa = static_cast<double>( dot_class( state, 0u, vec ) );
        sum_margin += ( sb - sa );
    }
    return sum_margin / static_cast<double>( corpus.probes_per_lesson );
}

bool compute_l2_norm( BranchState& state, double& out_l2 ) noexcept
{
    for ( std::size_t i = 0u; i < kWeightCount; ++i )
    {
        state.weights_f64[ i ] = static_cast<double>( state.weights[ i ] );
    }
    training::WeightNormStats stats {};
    const bool ok = training::compute_weight_norm( state.weights_f64.data(), kWeightCount, stats );
    if ( !ok || !stats.all_finite )
    {
        return false;
    }
    out_l2 = stats.l2_norm;
    return true;
}

void build_class_delta( const Corpus& corpus,
                        const std::size_t cls,
                        const float lr,
                        const int32_t opp_cls,
                        const float opp_scale,
                        const float shared_gain,
                        std::array<float, kWeightCount>& out_delta ) noexcept
{
    out_delta.fill( 0.0f );
    const float inv_n = 1.0f / static_cast<float>( kEpisodesPerLesson );
    const std::size_t dst_base = cls * kFeatureDim;
    for ( std::size_t d = 0u; d < kFeatureDim; ++d )
    {
        double mean_x = 0.0;
        for ( std::size_t e = 0u; e < kEpisodesPerLesson; ++e )
        {
            mean_x += static_cast<double>( corpus.episodes[ cls ][ e ][ d ] );
        }
        const float avg = static_cast<float>( mean_x ) * inv_n;
        const float gain = ( d < kSharedDimEnd ) ? shared_gain : 1.0f;
        out_delta[ dst_base + d ] = lr * gain * avg;
        if ( ( opp_cls >= 0 ) && ( d < kSharedDimEnd ) )
        {
            const std::size_t opp_base = static_cast<std::size_t>( opp_cls ) * kFeatureDim;
            out_delta[ opp_base + d ] = -lr * opp_scale * avg;
        }
    }
}

bool apply_delta_with_ewc( const biocore::EwcSleepGuardConfig& cfg,
                           const bool in_sleep,
                           BranchState& state,
                           double& out_nonzero_protected_frac ) noexcept
{
    biocore::EwcDampStats stats {};
    const auto st = biocore::damp_sleep_delta_w( cfg,
                                                 in_sleep,
                                                 state.importance.data(),
                                                 static_cast<uint32_t>( kWeightCount ),
                                                 state.raw_delta.data(),
                                                 state.damped_delta.data(),
                                                 stats );
    if ( !st.ok() )
    {
        return false;
    }
    uint32_t protected_total = 0u;
    uint32_t protected_nonzero = 0u;
    for ( std::size_t i = 0u; i < kWeightCount; ++i )
    {
        state.weights[ i ] += state.damped_delta[ i ];
        if ( state.importance[ i ] > 0u )
        {
            ++protected_total;
            const double diff = std::fabs( static_cast<double>( state.damped_delta[ i ] ) -
                                           static_cast<double>( state.raw_delta[ i ] ) );
            const double mag = std::fabs( static_cast<double>( state.damped_delta[ i ] ) );
            if ( ( diff > 1e-9 ) && ( mag > 1e-9 ) )
            {
                ++protected_nonzero;
            }
        }
    }
    out_nonzero_protected_frac = ( protected_total > 0u )
                                     ? ( static_cast<double>( protected_nonzero ) / static_cast<double>( protected_total ) )
                                     : 0.0;
    return true;
}

bool update_fisher_for_lesson( const biocore::EwcSleepGuardConfig& cfg,
                               const Corpus& corpus,
                               const std::size_t cls,
                               BranchState& state ) noexcept
{
    state.grad_sq.fill( 0.0f );
    const float inv_n = 1.0f / static_cast<float>( kEpisodesPerLesson );
    const std::size_t base = cls * kFeatureDim;
    for ( std::size_t d = 0u; d < kFeatureDim; ++d )
    {
        double sum_sq = 0.0;
        for ( std::size_t e = 0u; e < kEpisodesPerLesson; ++e )
        {
            const double x = static_cast<double>( corpus.episodes[ cls ][ e ][ d ] );
            sum_sq += x * x;
        }
        state.grad_sq[ base + d ] = static_cast<float>( sum_sq ) * inv_n;
    }
    for ( uint32_t pass = 0u; pass < kFisherSamplePasses; ++pass )
    {
        uint32_t saturated = 0u;
        const auto st = biocore::update_ewc_importance_sample( cfg,
                                                               state.importance.data(),
                                                               static_cast<uint32_t>( kWeightCount ),
                                                               state.grad_sq.data(),
                                                               saturated );
        if ( !st.ok() )
        {
            return false;
        }
    }
    return true;
}

void build_replay_delta( const Corpus& corpus,
                         const std::size_t cls,
                         const biocore::SleepReplayPlan& plan,
                         const float lr,
                         const int32_t opp_cls,
                         const float opp_scale,
                         const float shared_gain,
                         std::array<float, kWeightCount>& out_delta ) noexcept
{
    out_delta.fill( 0.0f );
    const uint32_t nrem_n = std::min<uint32_t>( plan.nrem_count, static_cast<uint32_t>( plan.nrem_ids.size() ) );
    if ( nrem_n == 0u )
    {
        return;
    }
    const float inv_n = 1.0f / static_cast<float>( nrem_n );
    const std::size_t dst_base = cls * kFeatureDim;
    for ( std::size_t d = 0u; d < kFeatureDim; ++d )
    {
        double mean_x = 0.0;
        for ( uint32_t k = 0u; k < nrem_n; ++k )
        {
            const uint64_t ep = plan.nrem_ids[ k ];
            if ( ( ep >= 1uLL ) && ( ep <= kEpisodesPerLesson ) )
            {
                mean_x += static_cast<double>( corpus.episodes[ cls ][ ep - 1uLL ][ d ] );
            }
        }
        const float avg = static_cast<float>( mean_x ) * inv_n;
        const float gain = ( d < kSharedDimEnd ) ? shared_gain : 1.0f;
        out_delta[ dst_base + d ] = lr * gain * avg;
        if ( ( opp_cls >= 0 ) && ( d < kSharedDimEnd ) )
        {
            const std::size_t opp_base = static_cast<std::size_t>( opp_cls ) * kFeatureDim;
            out_delta[ opp_base + d ] = -lr * opp_scale * avg;
        }
    }
}

float cosine_class( const BranchState& state,
                    const std::size_t cls,
                    const std::array<float, kFeatureDim>& vec ) noexcept
{
    const std::size_t base = cls * kFeatureDim;
    double dot = 0.0;
    double nw = 0.0;
    double nv = 0.0;
    for ( std::size_t d = 0u; d < kFeatureDim; ++d )
    {
        const double w = static_cast<double>( state.weights[ base + d ] );
        const double v = static_cast<double>( vec[ d ] );
        dot += w * v;
        nw += w * w;
        nv += v * v;
    }
    const double denom = std::sqrt( nw * nv );
    if ( !( denom > 1e-12 ) )
    {
        return 0.0f;
    }
    return static_cast<float>( dot / denom );
}

void build_replay_candidates( const BranchState& state,
                              const Corpus& corpus,
                              const std::size_t cls,
                              std::array<biocore::SleepEpisodeCandidate, kEpisodesPerLesson>& out_cands ) noexcept
{
    const float locked_floor = biocore::kSleepMinReadoutMargin + 0.10f;
    for ( std::size_t e = 0u; e < kEpisodesPerLesson; ++e )
    {
        const auto& vec = corpus.episodes[ cls ][ e ];
        const std::array<float, kNumLessons> cos_scores {
            cosine_class( state, 0u, vec ),
            cosine_class( state, 1u, vec ),
            cosine_class( state, 2u, vec )
        };
        const float own_cos = cos_scores[ cls ];
        float best_other = 0.0f;
        for ( std::size_t c = 0u; c < kNumLessons; ++c )
        {
            if ( ( c != cls ) && ( cos_scores[ c ] > best_other ) )
            {
                best_other = cos_scores[ c ];
            }
        }
        const float raw_margin = own_cos - best_other;
        const bool is_locked = ( e == ( kEpisodesPerLesson - 1u ) );
        out_cands[ e ].episode_id = static_cast<uint64_t>( e + 1u );
        out_cands[ e ].tier1_attr_id = static_cast<uint32_t>( cls + 1u );
        out_cands[ e ].neuron_idx = static_cast<uint16_t>( 4000u + ( cls * kEpisodesPerLesson ) + e );
        out_cands[ e ].abs_rpe = std::fabs( 1.0 - static_cast<double>( own_cos ) ) + 0.05;
        out_cands[ e ].readout_margin = is_locked ? std::max( raw_margin, locked_floor ) : raw_margin;
        out_cands[ e ].structural_locked = is_locked;
    }
}

bool run_sleep_planner_and_schema( const BranchState& state,
                                   const Corpus& corpus,
                                   const std::size_t cls,
                                   const bool schema_enabled,
                                   biocore::SleepReplayPlan& out_plan,
                                   double& out_effective_rate,
                                   uint32_t& out_rejected ) noexcept
{
    std::array<biocore::SleepEpisodeCandidate, kEpisodesPerLesson> cands {};
    build_replay_candidates( state, corpus, cls, cands );
    const std::atomic<bool> abort_flag { false };
    const auto plan_st = biocore::plan_nrem_swr_replay( cands.data(),
                                                        cands.size(),
                                                        abort_flag,
                                                        biocore::kSleepMinReadoutMargin,
                                                        out_plan );
    if ( !plan_st.ok() || ( out_plan.nrem_count == 0u ) )
    {
        return false;
    }
    out_rejected = out_plan.ghost_rejected + out_plan.motor_rejected + out_plan.locked_rejected;

    biocore::SchemaConsolidationConfig scfg {};
    scfg.enabled = schema_enabled;
    scfg.min_consistency_threshold = 0.50;
    scfg.max_boost = biocore::kSchemaMaxAllowedBoost;
    biocore::SchemaEpisodeContext sctx {};
    sctx.episode_sdr = { 0x0F0F0F0F0F0F0F0FULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00FF00FF00FF00FFULL };
    sctx.schema_sdr = { 0x0F0F0F0F0F0F0F0FULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x0000FFFF0000FFFFULL };
    sctx.base_consolidation_rate = static_cast<double>( kLrSleepBase );
    sctx.da_stdp_gate_active = 0u;
    sctx.in_sleep_phase = true;
    sctx.seizure_detected = false;

    biocore::SchemaConsolidationDecision decision {};
    const auto sc_st = biocore::evaluate_schema_consolidation( scfg, sctx, decision );
    if ( !sc_st.ok() || decision.blocked_by_safety )
    {
        return false;
    }
    out_effective_rate = decision.effective_rate;
    return true;
}

bool advance_nightly_fsm_cycle() noexcept
{
    light_ai::NightlySleepFsm fsm {};
    if ( !fsm.start_cycle() )
    {
        return false;
    }
    const std::array<light_ai::NightlySleepPhase, 9u> seq {
        light_ai::NightlySleepPhase::kS1NremRem,
        light_ai::NightlySleepPhase::kS2EwcFisher,
        light_ai::NightlySleepPhase::kS2_5HomeoRecal,
        light_ai::NightlySleepPhase::kS3FpredRetrain,
        light_ai::NightlySleepPhase::kS4Gates,
        light_ai::NightlySleepPhase::kS5AtomicCommit,
        light_ai::NightlySleepPhase::kS6WalVacuum,
        light_ai::NightlySleepPhase::kS7SelfCheck,
        light_ai::NightlySleepPhase::kIdle
    };
    for ( const auto phase : seq )
    {
        if ( !fsm.transition_to( phase ) )
        {
            return false;
        }
    }
    return fsm.phase() == light_ai::NightlySleepPhase::kIdle;
}

bool eval_sprt_false_alarm_rate( const BranchState& state, const Corpus& corpus, double& out_fa_rate ) noexcept
{
    light_ai::audio::WaldSprtReadout sprt {};
    const light_ai::audio::SprtConfig scfg {};
    const auto cfg_st = sprt.configure( scfg );
    if ( !cfg_st.ok() )
    {
        return false;
    }
    uint32_t neg_trials = 0u;
    uint32_t false_alarms = 0u;
    for ( uint32_t p = 0u; p < corpus.probes_per_lesson; ++p )
    {
        sprt.reset();
        const auto& vec = corpus.probes[ 2u ][ p ];
        const double sc = static_cast<double>( dot_class( state, 2u, vec ) );
        const double sa = static_cast<double>( dot_class( state, 0u, vec ) );
        const double margin_a_minus_c = sa - sc;
        const double delta_llr = std::clamp( margin_a_minus_c * 0.25, -2.0, 2.0 );
        const double top1_prob = 1.0 / ( 1.0 + std::exp( -margin_a_minus_c ) );
        light_ai::audio::SprtDecision decision = light_ai::audio::SprtDecision::Undecided;
        for ( uint32_t w = 0u; w < 10u; ++w )
        {
            const auto st = sprt.step_window( delta_llr, top1_prob, std::fabs( margin_a_minus_c ), decision );
            if ( !st.ok() )
            {
                return false;
            }
            if ( decision != light_ai::audio::SprtDecision::Undecided )
            {
                break;
            }
        }
        ++neg_trials;
        if ( decision == light_ai::audio::SprtDecision::AcceptH1Recall )
        {
            ++false_alarms;
        }
    }
    out_fa_rate = ( neg_trials > 0u ) ? ( static_cast<double>( false_alarms ) / static_cast<double>( neg_trials ) ) : 0.0;
    return true;
}

bool run_awake_and_sleep_cycle( const biocore::EwcSleepGuardConfig& ewc_cfg,
                                const Corpus& corpus,
                                const std::size_t cls,
                                const int32_t opp_cls,
                                const float opp_scale_awake,
                                const float opp_scale_sleep,
                                const float shared_gain,
                                const bool do_sleep,
                                BranchState& state,
                                uint32_t& io_prune_count,
                                double& out_sleep_nonzero_frac ) noexcept
{
    double awake_frac = 0.0;
    build_class_delta( corpus, cls, kLrAwake, opp_cls, opp_scale_awake, shared_gain, state.raw_delta );
    if ( !apply_delta_with_ewc( ewc_cfg, false, state, awake_frac ) )
    {
        return false;
    }
    if ( !do_sleep )
    {
        out_sleep_nonzero_frac = 0.0;
        return true;
    }
    if ( !advance_nightly_fsm_cycle() )
    {
        return false;
    }
    biocore::SleepReplayPlan plan {};
    double eff_rate = 0.0;
    uint32_t rejected = 0u;
    if ( !run_sleep_planner_and_schema( state, corpus, cls, true, plan, eff_rate, rejected ) )
    {
        return false;
    }
    io_prune_count += rejected;
    build_replay_delta( corpus, cls, plan, static_cast<float>( eff_rate ), opp_cls, opp_scale_sleep, shared_gain,
                        state.raw_delta );
    return apply_delta_with_ewc( ewc_cfg, true, state, out_sleep_nonzero_frac );
}

bool run_branch( const Corpus& corpus, const BranchMode mode, BranchMetrics& out ) noexcept
{
    biocore::EwcSleepGuardConfig ewc_cfg {};
    ewc_cfg.enabled = ( mode == BranchMode::kEwcOn );
    ewc_cfg.max_protected_synapses = static_cast<uint32_t>( kWeightCount );
    ewc_cfg.lambda_strength = kEwcLambdaStrength;
    ewc_cfg.importance_decay = kEwcImportanceDecay;
    ewc_cfg.max_damping_ratio = kEwcMaxDampingRatio;
    if ( !biocore::validate_ewc_sleep_config( ewc_cfg, static_cast<uint32_t>( kWeightCount ) ).ok() )
    {
        return false;
    }

    const bool do_sleep = ( mode != BranchMode::kPlaceboNight );
    BranchState state {};
    BranchMetrics tmp {};
    double ignored_frac = 0.0;
    uint32_t prune_count = 0u;

    if ( !run_awake_and_sleep_cycle( ewc_cfg, corpus, 0u, -1, 0.0f, 0.0f, 1.0f, do_sleep, state, prune_count, ignored_frac ) )
    {
        return false;
    }
    if ( do_sleep && !update_fisher_for_lesson( ewc_cfg, corpus, 0u, state ) )
    {
        return false;
    }
    double norm_n1 = 0.0;
    if ( !compute_l2_norm( state, norm_n1 ) )
    {
        return false;
    }
    tmp.acc_a_after_n1 = eval_lesson_accuracy( state, corpus, 0u );

    if ( !run_awake_and_sleep_cycle( ewc_cfg, corpus, 1u, 0, kOppScaleAwake, kOppScaleSleep, kSharedBGain,
                                     do_sleep, state, prune_count, tmp.ewc_protected_nonzero_delta_frac ) )
    {
        return false;
    }
    tmp.acc_a_after_n2 = eval_lesson_accuracy( state, corpus, 0u );
    tmp.acc_b_after_n2 = eval_lesson_accuracy( state, corpus, 1u );

    if ( !run_awake_and_sleep_cycle( ewc_cfg, corpus, 2u, -1, 0.0f, 0.0f, 1.0f, do_sleep, state, prune_count, ignored_frac ) )
    {
        return false;
    }
    double norm_n3 = 0.0;
    if ( !compute_l2_norm( state, norm_n3 ) || !eval_sprt_false_alarm_rate( state, corpus, tmp.fa_sprt_rate ) )
    {
        return false;
    }

    tmp.rng_seed = corpus.rng_seed;
    tmp.probes_per_lesson = corpus.probes_per_lesson;
    tmp.acc_a_after_n3 = eval_lesson_accuracy( state, corpus, 0u );
    tmp.acc_b_after_n3 = eval_lesson_accuracy( state, corpus, 1u );
    tmp.acc_c_after_n3 = eval_lesson_accuracy( state, corpus, 2u );
    tmp.conflict_probe_margin_b_vs_a = eval_conflict_margin_b_vs_a( state, corpus );
    tmp.weight_norm_drift = std::fabs( norm_n3 - norm_n1 );
    tmp.prune_count = prune_count;
    out = tmp;
    return true;
}

void verify_k58_ablation_and_nan( const core::BgAutonomyGuardConfig& cfg,
                                  core::BgAutonomyGuard& guard,
                                  K58Report& out ) noexcept
{
    core::BgAutonomyGuardConfig off_cfg = cfg;
    off_cfg.guard_enabled = false;
    core::BgAutonomyGuard off_guard { off_cfg };
    core::BgUtteranceEval off_ev {};
    for ( uint32_t i = 0u; i < cfg.max_same_repeats; ++i )
    {
        off_ev = off_guard.evaluate_utterance_rpe( 101u, 0xCAFEBABEULL, 0.8f, 1000000000ULL * ( i + 1u ) );
    }
    const bool off_l1_ok =
        off_ev.valid_input && ( !off_ev.habituated ) && ( !off_ev.in_cooldown ) && ( off_ev.effective_rpe == 0.8f );
    const bool off_l2_ok = off_guard.allow_night_vocalization( 2u, true, true );
    const bool off_l3_clamp_ok = ( off_guard.clamp_curiosity_rpe( -0.50f ) == -0.50f );
    core::BgCollapseStatus off_col {};
    for ( uint32_t day = 0u; day < cfg.collapse_days_threshold; ++day )
    {
        off_col = off_guard.record_bio_day_proactive_share( 0.01f );
    }
    const bool off_l3_col_ok =
        off_col.valid_input && ( !off_col.quiet_watch_collapse_alert ) && ( off_col.recommended_boredom_boost == 0.0f );
    out.ablation_ok = off_l1_ok && off_l2_ok && off_l3_clamp_ok && off_l3_col_ok;

    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const auto nan_ev = guard.evaluate_utterance_rpe( 202u, 0x1234ULL, nan_val, 5000000000ULL );
    const float nan_clamp = guard.clamp_curiosity_rpe( nan_val );
    const auto nan_col = guard.record_bio_day_proactive_share( nan_val );
    out.nan_fail_closed_ok = ( !nan_ev.valid_input ) && ( nan_clamp == 0.0f ) && ( !nan_col.valid_input );
}

bool verify_k58_limiters( K58Report& out ) noexcept
{
    const core::BgAutonomyGuardConfig cfg {};
    core::BgAutonomyGuard guard { cfg };
    if ( !guard.config_valid() )
    {
        return false;
    }

    core::BgUtteranceEval ev {};
    for ( uint32_t i = 0u; i < cfg.max_same_repeats; ++i )
    {
        ev = guard.evaluate_utterance_rpe( 101u, 0xCAFEBABEULL, 0.8f, 1000000000ULL * ( i + 1u ) );
    }
    out.limiter1_habituation_ok = ev.valid_input && ev.habituated && ev.in_cooldown && ( ev.effective_rpe == 0.0f );

    const bool blocked_sleep = !guard.allow_night_vocalization( 2u, true, true );
    const bool allow1 = guard.allow_night_vocalization( 0u, true, true );
    const bool allow2 = guard.allow_night_vocalization( 0u, true, true );
    const bool blocked_cap = !guard.allow_night_vocalization( 0u, true, true );
    out.limiter2_night_vocalization_ok = blocked_sleep && allow1 && allow2 && blocked_cap;

    const float clamped = guard.clamp_curiosity_rpe( -0.50f );
    core::BgCollapseStatus col {};
    for ( uint32_t day = 0u; day < cfg.collapse_days_threshold; ++day )
    {
        col = guard.record_bio_day_proactive_share( 0.01f );
    }
    out.limiter3_curiosity_collapse_ok =
        ( clamped == cfg.curiosity_rpe_floor ) && col.valid_input && col.quiet_watch_collapse_alert &&
        ( col.recommended_boredom_boost == cfg.boredom_drive_boost );

    verify_k58_ablation_and_nan( cfg, guard, out );
    out.limiters_verified = static_cast<uint32_t>( out.limiter1_habituation_ok ) +
                            static_cast<uint32_t>( out.limiter2_night_vocalization_ok ) +
                            static_cast<uint32_t>( out.limiter3_curiosity_collapse_ok );
    out.passed = ( out.limiters_verified == 3u ) && out.ablation_ok && out.nan_fail_closed_ok;
    return out.passed;
}

bool canonicalize_output_path( const std::string& path, std::string& out_canon )
{
    if ( path.empty() )
    {
        return false;
    }
    std::error_code ec {};
    const std::filesystem::path abs_path = std::filesystem::absolute( std::filesystem::path( path ), ec );
    if ( ec )
    {
        return false;
    }
    const std::filesystem::path canon_path = std::filesystem::weakly_canonical( abs_path, ec );
    if ( ec )
    {
        return false;
    }
    std::string normalized = canon_path.string();
    while ( ( normalized.size() >= 2u ) && ( normalized[ 0u ] == '/' ) && ( normalized[ 1u ] == '/' ) )
    {
        normalized.erase( 0u, 1u );
    }
    out_canon = normalized;
    return true;
}

bool is_forbidden_output_path( const std::string& path )
{
    std::string canon {};
    if ( !canonicalize_output_path( path, canon ) )
    {
        return true;
    }
    if ( ( canon == "/tmp" ) || ( canon.rfind( "/tmp/", 0u ) == 0u ) )
    {
        return true;
    }
    if ( ( canon == "/var/tmp" ) || ( canon.rfind( "/var/tmp/", 0u ) == 0u ) )
    {
        return true;
    }
    return ( canon == "/opt/light_ai" ) || ( canon.rfind( "/opt/light_ai/", 0u ) == 0u );
}

bool write_all_bytes( const int fd, const std::string& content ) noexcept
{
    std::size_t written = 0u;
    const std::size_t total = content.size();
    while ( written < total )
    {
        const ssize_t n = ::write( fd, content.data() + written, total - written );
        if ( n < 0 )
        {
            if ( errno == EINTR )
            {
                continue;
            }
            return false;
        }
        if ( n == 0 )
        {
            return false;
        }
        written += static_cast<std::size_t>( n );
    }
    return true;
}

bool write_atomic_0644( const std::string& path, const std::string& content )
{
    if ( is_forbidden_output_path( path ) )
    {
        return false;
    }
    struct stat st_buf {};
    if ( ::lstat( path.c_str(), &st_buf ) == 0 )
    {
        if ( S_ISLNK( st_buf.st_mode ) || !S_ISREG( st_buf.st_mode ) )
        {
            return false;
        }
    }
    const std::string tmp_path = path + ".tmp." + std::to_string( static_cast<long long>( ::getpid() ) );
    const int fd = ::open( tmp_path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0644 );
    if ( fd < 0 )
    {
        return false;
    }
    const bool io_ok = write_all_bytes( fd, content );
    const bool chmod_ok = ( ::fchmod( fd, 0644 ) == 0 );
    const bool sync_ok = ( ::fsync( fd ) == 0 );
    const bool close_ok = ( ::close( fd ) == 0 );
    if ( !io_ok || !chmod_ok || !sync_ok || !close_ok )
    {
        ::unlink( tmp_path.c_str() );
        return false;
    }
    if ( ::rename( tmp_path.c_str(), path.c_str() ) != 0 )
    {
        ::unlink( tmp_path.c_str() );
        return false;
    }
    return true;
}

bool append_branch_json( std::ostringstream& os,
                         const char* const name,
                         const Corpus& corpus,
                         const BranchMetrics& m,
                         const bool trailing_comma )
{
    const std::array<double, 10u> vals {
        m.acc_a_after_n1, m.acc_a_after_n2, m.acc_a_after_n3,
        m.acc_b_after_n2, m.acc_b_after_n3, m.acc_c_after_n3,
        m.ewc_protected_nonzero_delta_frac, m.conflict_probe_margin_b_vs_a,
        m.weight_norm_drift, m.fa_sprt_rate
    };
    for ( const double v : vals )
    {
        if ( !std::isfinite( v ) )
        {
            return false;
        }
    }
    os << "  \"" << name << "\": {\n"
       << "    \"rng_seed\": " << m.rng_seed << ",\n"
       << "    \"episodes_sha256\": \"" << corpus.episodes_sha256 << "\",\n"
       << "    \"probes_sha256\": \"" << corpus.probes_sha256 << "\",\n"
       << "    \"probes_per_lesson\": " << m.probes_per_lesson << ",\n"
       << "    \"acc_a_after_n1\": " << m.acc_a_after_n1 << ",\n"
       << "    \"acc_a_after_n2\": " << m.acc_a_after_n2 << ",\n"
       << "    \"acc_a_after_n3\": " << m.acc_a_after_n3 << ",\n"
       << "    \"acc_b_after_n2\": " << m.acc_b_after_n2 << ",\n"
       << "    \"acc_b_after_n3\": " << m.acc_b_after_n3 << ",\n"
       << "    \"acc_c_after_n3\": " << m.acc_c_after_n3 << ",\n"
       << "    \"ewc_protected_nonzero_delta_frac\": " << m.ewc_protected_nonzero_delta_frac << ",\n"
       << "    \"conflict_probe_margin_b_vs_a\": " << m.conflict_probe_margin_b_vs_a << ",\n"
       << "    \"weight_norm_drift\": " << m.weight_norm_drift << ",\n"
       << "    \"fa_sprt_rate\": " << m.fa_sprt_rate << ",\n"
       << "    \"prune_count\": " << m.prune_count << "\n"
       << ( trailing_comma ? "  },\n" : "  }\n" );
    return true;
}

std::string build_prereg_json()
{
    std::ostringstream os;
    os << std::setprecision( 12 );
    os << "{\n"
       << "  \"min_probes_per_lesson\": " << kMinProbesPerLesson << ",\n"
       << "  \"retention_band_drop_max\": " << kRetentionBandDropMax << ",\n"
       << "  \"acquisition_min_acc\": " << kAcquisitionMinAcc << ",\n"
       << "  \"min_nonzero_ewc_delta_frac\": " << kMinNonzeroEwcDeltaFrac << ",\n"
       << "  \"ewc_lambda_label\": \"" << kEwcLambdaLabel << "\"\n"
       << "}\n";
    return os.str();
}

bool build_metrics_json( const Corpus& corpus,
                         const BranchMetrics& on_m,
                         const BranchMetrics& off_m,
                         const BranchMetrics& placebo_m,
                         std::string& out )
{
    std::ostringstream os;
    os << std::setprecision( 12 );
    os << "{\n"
       << "  \"preregistered_spec\": {\n"
       << "    \"min_probes_per_lesson\": " << kMinProbesPerLesson << ",\n"
       << "    \"retention_band_drop_max\": " << kRetentionBandDropMax << ",\n"
       << "    \"acquisition_min_acc\": " << kAcquisitionMinAcc << ",\n"
       << "    \"min_nonzero_ewc_delta_frac\": " << kMinNonzeroEwcDeltaFrac << ",\n"
       << "    \"ewc_lambda_label\": \"" << kEwcLambdaLabel << "\"\n"
       << "  },\n";
    if ( !append_branch_json( os, "ewc_on", corpus, on_m, true ) )
    {
        return false;
    }
    if ( !append_branch_json( os, "ewc_off", corpus, off_m, true ) )
    {
        return false;
    }
    if ( !append_branch_json( os, "placebo_night", corpus, placebo_m, false ) )
    {
        return false;
    }
    os << "}\n";
    out = os.str();
    return true;
}

std::string build_k58_json( const K58Report& rep )
{
    std::ostringstream os;
    os << "{\n"
       << "  \"passed\": " << ( rep.passed ? "true" : "false" ) << ",\n"
       << "  \"limiters_verified\": " << rep.limiters_verified << ",\n"
       << "  \"limiter1_habituation_ok\": " << ( rep.limiter1_habituation_ok ? "true" : "false" ) << ",\n"
       << "  \"limiter2_night_vocalization_ok\": " << ( rep.limiter2_night_vocalization_ok ? "true" : "false" ) << ",\n"
       << "  \"limiter3_curiosity_collapse_ok\": " << ( rep.limiter3_curiosity_collapse_ok ? "true" : "false" ) << ",\n"
       << "  \"ablation_ok\": " << ( rep.ablation_ok ? "true" : "false" ) << ",\n"
       << "  \"nan_fail_closed_ok\": " << ( rep.nan_fail_closed_ok ? "true" : "false" ) << "\n"
       << "}\n";
    return os.str();
}

bool parse_u64( const std::string_view sv, uint64_t& out ) noexcept
{
    if ( sv.empty() )
    {
        return false;
    }
    const char* const first = sv.data();
    const char* const last = first + sv.size();
    const auto res = std::from_chars( first, last, out );
    return ( res.ec == std::errc {} ) && ( res.ptr == last );
}

bool apply_cli_flag( const std::string_view arg, const std::string_view val, CliOptions& opts )
{
    if ( arg == "--metrics-out" )
    {
        opts.metrics_out = std::string( val );
        return true;
    }
    if ( ( arg == "--k58-out" ) || ( arg == "--k58-json" ) )
    {
        opts.k58_out = std::string( val );
        return true;
    }
    if ( arg == "--prereg-out" )
    {
        opts.prereg_out = std::string( val );
        return true;
    }
    if ( arg == "--seed" )
    {
        return parse_u64( val, opts.seed );
    }
    if ( arg == "--probes-per-lesson" )
    {
        uint64_t parsed = 0uLL;
        if ( !parse_u64( val, parsed ) || ( parsed < kMinProbesPerLesson ) || ( parsed > kMaxProbesPerLesson ) )
        {
            return false;
        }
        opts.probes_per_lesson = static_cast<uint32_t>( parsed );
        return true;
    }
    return false;
}

bool parse_cli( const int argc, const char* const* const argv, CliOptions& opts )
{
    for ( int i = 1; i < argc; ++i )
    {
        const std::string_view arg { argv[ i ] };
        if ( ( arg == "--help" ) || ( arg == "-h" ) )
        {
            opts.show_help = true;
            return true;
        }
        if ( ( i + 1 ) >= argc )
        {
            return false;
        }
        const std::string_view val { argv[ ++i ] };
        if ( !apply_cli_flag( arg, val, opts ) )
        {
            return false;
        }
    }
    return true;
}

bool validate_all_output_paths( const CliOptions& opts )
{
    std::string c_metrics {};
    std::string c_k58 {};
    std::string c_prereg {};
    if ( is_forbidden_output_path( opts.metrics_out ) || !canonicalize_output_path( opts.metrics_out, c_metrics ) )
    {
        return false;
    }
    if ( !opts.k58_out.empty() )
    {
        if ( is_forbidden_output_path( opts.k58_out ) || !canonicalize_output_path( opts.k58_out, c_k58 ) ||
             ( c_k58 == c_metrics ) )
        {
            return false;
        }
    }
    if ( !opts.prereg_out.empty() )
    {
        if ( is_forbidden_output_path( opts.prereg_out ) || !canonicalize_output_path( opts.prereg_out, c_prereg ) ||
             ( c_prereg == c_metrics ) || ( !c_k58.empty() && ( c_prereg == c_k58 ) ) )
        {
            return false;
        }
    }
    return true;
}

void print_usage()
{
    std::cout << "Usage: bio_t5_consolidation_bench --metrics-out <path> [--k58-out <path>] "
              << "[--prereg-out <path>] [--seed <u64>] [--probes-per-lesson <200..512>]\n";
}

}  // namespace

int main( const int argc, char** const argv )
{
    CliOptions opts {};
    if ( !parse_cli( argc, argv, opts ) )
    {
        std::cerr << "bio_t5_consolidation_bench: invalid arguments\n";
        print_usage();
        return 2;
    }
    if ( opts.show_help )
    {
        print_usage();
        return 0;
    }
    if ( opts.metrics_out.empty() )
    {
        std::cerr << "bio_t5_consolidation_bench: --metrics-out is required\n";
        return 2;
    }
    if ( !validate_all_output_paths( opts ) )
    {
        std::cerr << "bio_t5_consolidation_bench: forbidden output path (must be on NVMe, never /tmp)\n";
        return 1;
    }

    Corpus corpus {};
    sample_corpus( opts.seed, opts.probes_per_lesson, corpus );

    BranchMetrics on_m {};
    BranchMetrics off_m {};
    BranchMetrics placebo_m {};
    if ( !run_branch( corpus, BranchMode::kEwcOn, on_m ) ||
         !run_branch( corpus, BranchMode::kEwcOff, off_m ) ||
         !run_branch( corpus, BranchMode::kPlaceboNight, placebo_m ) )
    {
        std::cerr << "bio_t5_consolidation_bench: consolidation branch execution failed\n";
        return 3;
    }

    K58Report k58 {};
    if ( !verify_k58_limiters( k58 ) )
    {
        std::cerr << "bio_t5_consolidation_bench: K-58 BgAutonomyGuard verification failed\n";
        return 3;
    }

    std::string metrics_json;
    if ( !build_metrics_json( corpus, on_m, off_m, placebo_m, metrics_json ) )
    {
        std::cerr << "bio_t5_consolidation_bench: non-finite metric detected\n";
        return 3;
    }
    if ( !write_atomic_0644( opts.metrics_out, metrics_json ) )
    {
        std::cerr << "bio_t5_consolidation_bench: failed writing --metrics-out\n";
        return 1;
    }
    if ( !opts.k58_out.empty() && !write_atomic_0644( opts.k58_out, build_k58_json( k58 ) ) )
    {
        std::cerr << "bio_t5_consolidation_bench: failed writing --k58-out\n";
        return 1;
    }
    if ( !opts.prereg_out.empty() && !write_atomic_0644( opts.prereg_out, build_prereg_json() ) )
    {
        std::cerr << "bio_t5_consolidation_bench: failed writing --prereg-out\n";
        return 1;
    }

    std::cout << "bio_t5_consolidation_bench: OK (seed=" << opts.seed
              << ", probes=" << opts.probes_per_lesson
              << ", ewc_on_a3=" << on_m.acc_a_after_n3
              << ", ewc_off_a3=" << off_m.acc_a_after_n3
              << ", k58_limiters=" << k58.limiters_verified << "/3)\n";
    return 0;
}
