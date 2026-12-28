// SPDX-License-Identifier: MIT
// tools/speech_00a_probe_lib.hpp
// PR-SPEECH-00a (Experiment A): CPU 2-unit sequence learnability & local synapse type benchmark.
// Implements Entry 096, Entry 102 (V6), and Entry 104 Section A mandatory requirements:
//   1. Target words (0,1), (0,3), (2,1), (2,3) + separate step2_given_step1_acc reporting.
//   2. Baselines 6.25% (1/16), 25% (word set), 50% (one step); PASS requires Wilson 95% CI low > 50%
//      AND Wilson 95% CI low > max(ctrl Wilson 95% CI high) across shuffled/da_zero/gate_zero.
//   3. Fresh deterministic noise on every train and eval trial (no static held-out pair reuse).
//   4. Working spiking regime on real CpuNeonFp64Backend (learnability_probe g_axial=0.25, tau_syn=5ms,
//      15 nA sensory/context drive, warmed CpuRollbackState restore per step, subthreshold hidden/motor bias),
//      explicit spike counters, tie-rate > 20% -> INVALID (not KILL), and real positive/negative self-check.
//   5. V6 (Entry 102): 7% plastic local edge fraction (primary hybrid target) + 100% reference row.

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numeric>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <ostream>
#include <string>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "core/status.hpp"

namespace speech_00a
{

inline constexpr uint16_t kPoolNeurons = 256u;
inline constexpr uint16_t kPoolComps = 768u;
inline constexpr uint16_t kPoolBioSynapses = 1024u;
inline constexpr uint16_t kSensoryCount = 64u;
inline constexpr uint16_t kStepCtxBegin = 64u;
inline constexpr uint16_t kStepCtxGroups = 5u;
inline constexpr uint16_t kStepCtxPerGroup = 6u;
inline constexpr uint16_t kStepCtxCount = kStepCtxGroups * kStepCtxPerGroup;
inline constexpr uint16_t kHiddenBegin = kStepCtxBegin + kStepCtxCount;
inline constexpr uint16_t kHiddenCount = 98u;
inline constexpr uint16_t kMotorBegin = 192u;
inline constexpr uint16_t kMotorGroups = 4u;
inline constexpr uint16_t kMotorPerGroup = 16u;
inline constexpr uint32_t kNumWords = 4u;
inline constexpr uint32_t kNumOrderedPairs = 16u;
inline constexpr uint32_t kSdrActiveBits = 16u;
inline constexpr uint32_t kDefaultNoiseFlips = 2u;

// Variant B and learnability_probe physics. The readout rule (kDaLearnRate, kSuccessMargin, kReadoutInitScale, the motor
// drive and the exploration constants below) WAS tuned, on development seeds and, for kSuccessMargin, after a look at
// held-out seeds. Only the experiment seeds kSeed1..3 are free of tuning.
inline constexpr double kTauSynMs = 5.0;
inline constexpr double kAxialConductance = 0.25;
inline constexpr double kSensoryDriveNa = 15.0;
inline constexpr double kSubthresholdBiasNa = 2.0;
inline constexpr double kHiddenSynGainNa = 1.6;
inline constexpr double kMotorReadoutGainNa = 2.50;
inline constexpr double kMaxCurrentNa = 15.0;
inline constexpr uint32_t kWarmupWindows = 20u;
inline constexpr double kDaPos = 0.25;
inline constexpr double kDaNeg = -0.25;
inline constexpr double kDaLearnRate = 0.80;
// A rewarded choice strengthens the readout only while its own noise-free drive leads the runner-up by less than this
// margin (in units of the motor drive); an unrewarded choice is always weakened in full. Without the limit, words that
// are already learned keep strengthening shared weights and lock the remaining words out.
inline constexpr double kSuccessMargin = 2.0;
inline constexpr double kReadoutInitScale = 0.15;
// Motor drive: a subthreshold bias per group, a fixed step between its neurons and a limited readout term.
inline constexpr double kMotorBiasNa = 1.725;
inline constexpr double kMotorBiasStepNa = 0.15;
inline constexpr double kMotorDriveScaleMax = 1.05;
inline constexpr double kMotorDriveClip = 1.10;
// The input-to-hidden edges do not learn: only the readout does. Int4Frozen, Int4Plastic and Int16Delta then drive the
// hidden layer with the same weights, so the sieve runs only the formats that differ (is_testable_conn_type).
inline constexpr bool kHiddenLearningEnabled = false;
inline constexpr double kRewardBaselineInit = 0.0625;
inline constexpr double kRewardBaselineAlpha = 0.02;
inline constexpr double kDaScale = 1.0;
inline constexpr double kWeightMin = -3.0;
inline constexpr double kWeightMax = 3.0;
inline constexpr double kInt4Scale = 7.0;
inline constexpr double kQ88Scale = 256.0;
inline constexpr double kZ95 = 1.96;

// Pre-locked baselines and criteria (Entry 096 + Entry 102 V6 + Entry 104 A).
inline constexpr double kBaselineRandom16 = 1.0 / 16.0;
inline constexpr double kBaselineWordSet4 = 0.25;
inline constexpr double kBaselineOneStep2 = 0.50;
inline constexpr double kPassExactAccMin = 0.75;
inline constexpr double kPassCiLowMin = 0.50;
inline constexpr double kPassEntropyMinBits = 1.5;
inline constexpr double kKillExactAccMax = 0.30;
inline constexpr double kKillEntropyMinBits = 0.8;
inline constexpr uint32_t kKillMinUniquePairs = 2u;
inline constexpr double kMaxValidTieRate = 0.20;
// Controls that must learn nothing (shuffled, da_zero, gate_zero) stay undecided more often than a trained network.
inline constexpr double kMaxValidUntrainedTieRate = 0.50;
inline constexpr double kMaxIonDrift = 1e-9;
inline constexpr double kPartialGrowthExtend = 0.08;
inline constexpr double kPositiveControlExactMin = 0.95;
inline constexpr double kLearnabilityCheckAccMin = 0.70;
inline constexpr double kLearnabilitySeedAccMin = 0.60;
inline constexpr double kLearnabilityWordAccMin = 0.50;   // every word of every seed
inline constexpr uint32_t kLearnabilityCheckTrials = 400u;
inline constexpr double kExploreAmpStart = 0.40;
inline constexpr double kExploreAmpEnd = 0.08;
inline constexpr uint32_t kLearnabilityNumSeeds = 3u;
// Seen while the rule was developed: the check shows that the build still learns, it is not independent evidence.
inline constexpr std::array<uint64_t, kLearnabilityNumSeeds> kLearnabilitySeeds { {
    0x51C00001A1B2C3D4uLL,
    0x51C00002E5F60718uLL,
    0x51C000039A8B7C6DuLL,
} };

inline constexpr double kPlasticFractionHybrid = 0.07;
inline constexpr double kPlasticFractionFull = 1.00;

// Experiment seeds: the first 8 bytes of SHA-256("PR-SPEECH-00a experiment seed N"), N = 1..3. They are fixed before
// the run and used by the sieve only: never by the self-check, a unit test or a tuning run.
inline constexpr uint64_t kSeed1 = 0xF73244AB6A821958uLL;
inline constexpr uint64_t kSeed2 = 0xC0102A1603629131uLL;
inline constexpr uint64_t kSeed3 = 0xFE5B35145B2BCAFAuLL;
// Self-check and unit-test seeds (seen during development, so no result of the experiment may come from them).
inline constexpr uint64_t kDevSeed1 = 0xA0B1C2D3E4F50617uLL;
inline constexpr uint64_t kDevSeed2 = 0x1111111111111111uLL;
// The only seeds of --run-mode single_cell: a tuning run cannot reach the experiment seeds.
inline constexpr std::array<uint64_t, 2> kDevSeeds { { kDevSeed1, kDevSeed2 } };
inline constexpr double kDensityLow = 0.10;
inline constexpr double kDensityHigh = 0.30;

inline constexpr uint32_t kDefaultTrainTrials = 8000u;
inline constexpr uint32_t kDefaultEvalPerWord = 200u;
inline constexpr uint32_t kDefaultStepWindows = 24u;
inline constexpr uint32_t kDefaultFusedK = 10u;

enum class ConnectionType : uint8_t
{
    Bin1bFrozen = 0u,
    Int4Frozen = 1u,
    Int4Plastic = 2u,
    Int16Delta = 3u
};

enum class RunMode : uint8_t
{
    Lesson = 0u,
    Shuffled = 1u,
    DaZero = 2u,
    GateZero = 3u
};

// Entry 106 A1: PerStep is primary (stronger per-step hint); PerPair is reference-only.
enum class RewardSchedule : uint8_t
{
    PerStep = 0u,
    PerPair = 1u
};

inline const char* reward_schedule_name( const RewardSchedule rs ) noexcept
{
    return ( rs == RewardSchedule::PerStep ) ? "per_step" : "per_pair";
}

inline const char* reward_hint_level_name( const RewardSchedule rs ) noexcept
{
    return ( rs == RewardSchedule::PerStep ) ? "stronger_per_step_hint_primary" : "exact_pair_reference";
}

enum class Verdict : uint8_t
{
    SkippedSieve = 0u,
    Pass = 1u,
    PartialNeedLongerRun = 2u,
    PartialNeedLongerTag = 3u,
    PartialPlateauFail = 4u,
    Kill = 5u,
    Control = 6u,
    Stage1Evaluated = 7u,
    Invalid = 8u,
    NotTestedNoHiddenLearning = 9u
};

struct WordTarget
{
    uint8_t u1 = 0u;
    uint8_t u2 = 0u;
};

struct WilsonInterval
{
    double mean = 0.0;
    double low = 0.0;
    double high = 0.0;
};

struct EvalMetrics
{
    uint32_t total_trials = 0u;
    uint32_t exact_hits = 0u;
    uint32_t step1_hits = 0u;
    uint32_t step2_hits = 0u;
    uint32_t step2_given_step1_hits = 0u;
    uint32_t unique_pairs_used = 0u;
    uint64_t sensory_spikes = 0u;
    uint64_t hidden_spikes = 0u;
    uint64_t motor_spikes = 0u;
    uint32_t total_steps = 0u;
    uint32_t tie_steps = 0u;
    double tie_rate = 0.0;
    WilsonInterval exact_pair_acc {};
    WilsonInterval step1_acc {};
    WilsonInterval step2_acc {};
    WilsonInterval step2_given_step1_acc {};
    double entropy_bits = 0.0;
    double ion_drift_max = 0.0;
    uint32_t seizure_count = 0u;
    std::array<uint32_t, kNumOrderedPairs> pair_hist {};
    std::array<uint32_t, kNumWords> word_hits {};
    std::array<uint32_t, kNumWords> word_trials {};
    std::array<double, kNumWords> word_acc {};
};

struct CellConfig
{
    ConnectionType conn_type = ConnectionType::Bin1bFrozen;
    double density = kDensityLow;
    double plastic_fraction = kPlasticFractionHybrid;
    uint64_t seed = kDevSeed1;
    RunMode mode = RunMode::Lesson;
    RewardSchedule reward_schedule = RewardSchedule::PerStep;
    uint32_t train_trials = kDefaultTrainTrials;
    uint32_t eval_per_word = kDefaultEvalPerWord;
    uint32_t step_windows = kDefaultStepWindows;
    uint32_t noise_flips = kDefaultNoiseFlips;
};

struct CellResult
{
    CellConfig cfg {};
    bool executed = false;
    EvalMetrics ckpt_mid {};
    EvalMetrics ckpt_final {};
    double ion_drift_max = 0.0;
    uint32_t seizure_count = 0u;
    uint64_t weight_hash_before = 0u;
    uint64_t weight_hash_after = 0u;
    bool weights_changed = false;
    uint32_t plastic_edge_count = 0u;
    uint32_t total_edge_count = 0u;
    uint64_t elapsed_ms = 0u;
    Verdict verdict = Verdict::SkippedSieve;
};

struct SieveSelection
{
    bool valid = false;
    ConnectionType winner = ConnectionType::Bin1bFrozen;
    double winner_margin = -1.0;
    std::array<double, 4> margins { -1.0, -1.0, -1.0, -1.0 };
};

struct SelfCheckResult
{
    bool passed = false;
    EvalMetrics positive {};
    EvalMetrics negative {};
    EvalMetrics learnability {};
    std::array<double, kLearnabilityNumSeeds> learnability_seed_acc {};
    double learnability_word_acc_min = 0.0;
    uint32_t learnability_seeds_passed = 0u;
    bool learnability_weights_changed = false;
    Verdict positive_verdict = Verdict::Invalid;
    Verdict negative_verdict = Verdict::Invalid;
    Verdict learnability_verdict = Verdict::Invalid;
};

struct SieveRunConfig
{
    uint32_t train_trials = kDefaultTrainTrials;
    uint32_t eval_per_word = kDefaultEvalPerWord;
    uint32_t step_windows = kDefaultStepWindows;
    uint32_t noise_flips = kDefaultNoiseFlips;
    double plastic_fraction = kPlasticFractionHybrid;
    bool include_full_plastic_ref = true;
    bool include_per_pair_ref = true;
    bool self_check_only = false;
    bool single_cell_mode = false;
    ConnectionType single_conn_type = ConnectionType::Int4Frozen;
    double single_density = kDensityLow;
    uint64_t single_seed = kDevSeed1;
    RunMode single_mode = RunMode::Lesson;
    RewardSchedule single_reward_schedule = RewardSchedule::PerStep;
    std::string json_out_path {};
};

struct SieveReport
{
    SelfCheckResult self_check {};
    SieveSelection selection {};
    std::vector<CellResult> cells {};
};

struct LocalEdge
{
    uint16_t pre = 0u;
    uint16_t post = 0u;
    int8_t base_q = 0;
    int16_t delta_q88 = 0;
    bool plastic = false;
    double elig = 0.0;
    double frac_accum = 0.0;
    double fp_weight = 0.0;
};

struct LocalSynapsePool
{
    ConnectionType conn_type = ConnectionType::Bin1bFrozen;
    double density = kDensityLow;
    double plastic_fraction = kPlasticFractionHybrid;
    uint32_t plastic_edge_count = 0u;
    bool use_fp_weight = false;
    uint16_t active_hidden = kHiddenCount;
    std::vector<LocalEdge> edges {};
    std::vector<double> readout_w {};
    std::vector<double> readout_elig {};           // trace of the choice, used by negative dopamine
    std::vector<double> readout_elig_success {};   // the same trace scaled by the missing margin, for positive dopamine
};

struct StepOutcome
{
    uint8_t unit = 0u;
    bool was_tie = false;
    uint64_t sensory_spikes = 0u;
    uint64_t hidden_spikes = 0u;
    uint64_t motor_spikes = 0u;
    double ion_drift_max = 0.0;
    uint32_t seizure_count = 0u;
    uint32_t active_hidden_neurons = 0u;
};

inline constexpr std::array<WordTarget, kNumWords> kTargetWords { {
    { 0u, 1u },
    { 0u, 3u },
    { 2u, 1u },
    { 2u, 3u },
} };

inline constexpr std::array<uint64_t, 3> kAllSeeds { { kSeed1, kSeed2, kSeed3 } };
inline constexpr std::array<double, 2> kAllDensities { { kDensityLow, kDensityHigh } };
inline constexpr std::array<ConnectionType, 4> kAllConnTypes { {
    ConnectionType::Bin1bFrozen,
    ConnectionType::Int4Frozen,
    ConnectionType::Int4Plastic,
    ConnectionType::Int16Delta,
} };
inline constexpr std::array<RunMode, 4> kAllModes { {
    RunMode::Lesson,
    RunMode::Shuffled,
    RunMode::DaZero,
    RunMode::GateZero,
} };

inline uint64_t splitmix64_next( uint64_t& state ) noexcept
{
    state += 0x9E3779B97F4A7C15uLL;
    uint64_t z = state;
    z = ( z ^ ( z >> 30u ) ) * 0xBF58476D1CE4E5B9uLL;
    z = ( z ^ ( z >> 27u ) ) * 0x94D049BB133111EBuLL;
    return z ^ ( z >> 31u );
}

inline const char* conn_type_name( const ConnectionType t ) noexcept
{
    switch ( t )
    {
        case ConnectionType::Bin1bFrozen:
            return "bin1b_frozen";
        case ConnectionType::Int4Frozen:
            return "int4_frozen";
        case ConnectionType::Int4Plastic:
            return "int4_plastic";
        case ConnectionType::Int16Delta:
            return "int16_delta";
    }
    return "unknown";
}

inline const char* run_mode_name( const RunMode m ) noexcept
{
    switch ( m )
    {
        case RunMode::Lesson:
            return "lesson";
        case RunMode::Shuffled:
            return "shuffled";
        case RunMode::DaZero:
            return "da_zero";
        case RunMode::GateZero:
            return "gate_zero";
    }
    return "unknown";
}

inline const char* verdict_name( const Verdict v ) noexcept
{
    switch ( v )
    {
        case Verdict::SkippedSieve:
            return "SKIPPED_SIEVE";
        case Verdict::Pass:
            return "PASS";
        case Verdict::PartialNeedLongerRun:
            return "PARTIAL_NEED_LONGER_RUN";
        case Verdict::PartialNeedLongerTag:
            return "PARTIAL_NEED_LONGER_TAG";
        case Verdict::PartialPlateauFail:
            return "PARTIAL_PLATEAU_FAIL";
        case Verdict::NotTestedNoHiddenLearning:
            return "NOT_TESTED_NO_HIDDEN_LEARNING";
        case Verdict::Kill:
            return "KILL";
        case Verdict::Control:
            return "CONTROL";
        case Verdict::Stage1Evaluated:
            return "STAGE1_EVALUATED";
        case Verdict::Invalid:
            return "INVALID";
    }
    return "UNKNOWN";
}

inline bool is_local_plastic_type( const ConnectionType t ) noexcept
{
    return ( t == ConnectionType::Int4Plastic ) || ( t == ConnectionType::Int16Delta );
}

inline bool is_testable_conn_type( const ConnectionType t ) noexcept
{
    return kHiddenLearningEnabled || ( !is_local_plastic_type( t ) );
}

inline WilsonInterval compute_wilson_95( const uint32_t hits, const uint32_t total ) noexcept
{
    WilsonInterval out {};
    if ( total == 0u )
    {
        return out;
    }
    const uint32_t clamped_hits = std::min( hits, total );
    const double n = static_cast<double>( total );
    const double p = static_cast<double>( clamped_hits ) / n;
    const double z2 = kZ95 * kZ95;
    const double denom = 1.0 + ( z2 / n );
    const double center = ( p + ( z2 / ( 2.0 * n ) ) ) / denom;
    const double rad = ( kZ95 * std::sqrt( ( ( p * ( 1.0 - p ) ) + ( z2 / ( 4.0 * n ) ) ) / n ) ) / denom;
    out.mean = p;
    out.low = std::max( 0.0, center - rad );
    out.high = std::min( 1.0, center + rad );
    return out;
}

inline double compute_pair_entropy_bits( const std::array<uint32_t, kNumOrderedPairs>& hist,
                                         const uint32_t total ) noexcept
{
    if ( total == 0u )
    {
        return 0.0;
    }
    const double inv_total = 1.0 / static_cast<double>( total );
    double h = 0.0;
    for ( const uint32_t count : hist )
    {
        if ( count > 0u )
        {
            const double p = static_cast<double>( count ) * inv_total;
            h -= p * std::log2( p );
        }
    }
    return h;
}

inline uint32_t count_unique_pairs( const std::array<uint32_t, kNumOrderedPairs>& hist ) noexcept
{
    return static_cast<uint32_t>(
        std::count_if( hist.cbegin(), hist.cend(), []( const uint32_t count ) noexcept { return count > 0u; } ) );
}

inline uint64_t make_word_template_mask( const uint32_t word_idx, const uint64_t seed ) noexcept
{
    uint64_t rng = seed ^ ( 0x517CC1B727220A95uLL * ( static_cast<uint64_t>( word_idx ) + 1uLL ) );
    uint64_t mask = 0uLL;
    uint32_t set_bits = 0u;
    while ( set_bits < kSdrActiveBits )
    {
        const uint32_t bit = static_cast<uint32_t>( splitmix64_next( rng ) % kSensoryCount );
        const uint64_t flag = 1uLL << bit;
        if ( ( mask & flag ) == 0uLL )
        {
            mask |= flag;
            ++set_bits;
        }
    }
    return mask;
}

inline uint64_t flip_one_active_and_inactive_bit( uint64_t mask, uint64_t& rng ) noexcept
{
    const uint32_t off_bit = static_cast<uint32_t>( splitmix64_next( rng ) % kSensoryCount );
    for ( uint32_t probe = 0u; probe < kSensoryCount; ++probe )
    {
        const uint32_t cand = ( off_bit + probe ) % kSensoryCount;
        if ( ( mask & ( 1uLL << cand ) ) != 0uLL )
        {
            mask &= ~( 1uLL << cand );
            break;
        }
    }
    const uint32_t on_bit = static_cast<uint32_t>( splitmix64_next( rng ) % kSensoryCount );
    for ( uint32_t probe = 0u; probe < kSensoryCount; ++probe )
    {
        const uint32_t cand = ( on_bit + probe ) % kSensoryCount;
        if ( ( mask & ( 1uLL << cand ) ) == 0uLL )
        {
            mask |= ( 1uLL << cand );
            break;
        }
    }
    return mask;
}

inline uint64_t sample_noisy_word_mask( const uint64_t base_mask,
                                        const uint64_t seed,
                                        const uint64_t stream_salt,
                                        const uint32_t trial_idx,
                                        const uint32_t noise_flips ) noexcept
{
    uint64_t rng = seed ^ stream_salt ^ ( 0xD6E8FEB86659FD93uLL * ( static_cast<uint64_t>( trial_idx ) + 1uLL ) );
    uint64_t mask = base_mask;
    const uint32_t flips = std::min( noise_flips, kSdrActiveBits );
    for ( uint32_t f = 0u; f < flips; ++f )
    {
        mask = flip_one_active_and_inactive_bit( mask, rng );
    }
    return mask;
}

inline double effective_edge_weight( const LocalEdge& edge, const ConnectionType conn_type ) noexcept
{
    switch ( conn_type )
    {
        case ConnectionType::Bin1bFrozen:
            return ( edge.base_q >= 0 ) ? 0.5 : -0.5;
        case ConnectionType::Int4Frozen:
        case ConnectionType::Int4Plastic:
            return static_cast<double>( edge.base_q ) / kInt4Scale;
        case ConnectionType::Int16Delta:
            return ( static_cast<double>( edge.base_q ) / kInt4Scale ) +
                   ( static_cast<double>( edge.delta_q88 ) / kQ88Scale );
    }
    return 0.0;
}

inline void assign_plastic_edge_mask( LocalSynapsePool& pool, uint64_t& rng ) noexcept
{
    pool.plastic_edge_count = 0u;
    if ( !is_local_plastic_type( pool.conn_type ) || pool.edges.empty() )
    {
        return;
    }
    const double clamped = std::clamp( pool.plastic_fraction, 0.0, 1.0 );
    const std::size_t target =
        std::min( pool.edges.size(), static_cast<std::size_t>( std::llround( clamped * static_cast<double>( pool.edges.size() ) ) ) );
    if ( target == pool.edges.size() )
    {
        for ( LocalEdge& e : pool.edges )
        {
            e.plastic = true;
        }
        pool.plastic_edge_count = static_cast<uint32_t>( target );
        return;
    }
    std::vector<std::size_t> order( pool.edges.size(), 0u );
    for ( std::size_t i = 0u; i < order.size(); ++i )
    {
        order[i] = i;
    }
    for ( std::size_t i = 0u; i < target; ++i )
    {
        const std::size_t rem = order.size() - i;
        const std::size_t pick = i + static_cast<std::size_t>( splitmix64_next( rng ) % rem );
        std::swap( order[i], order[pick] );
        pool.edges[order[i]].plastic = true;
    }
    pool.plastic_edge_count = static_cast<uint32_t>( target );
}

inline void init_local_synapse_pool( const ConnectionType conn_type,
                                     const double density,
                                     const double plastic_fraction,
                                     const uint64_t seed,
                                     LocalSynapsePool& out )
{
    out.conn_type = conn_type;
    out.density = density;
    out.plastic_fraction = is_local_plastic_type( conn_type ) ? std::clamp( plastic_fraction, 0.0, 1.0 ) : 0.0;
    out.edges.clear();
    uint64_t rng = seed ^ 0xA5A5A5A55A5A5A5AuLL;
    const uint32_t fanout = std::max( 1u, static_cast<uint32_t>( std::lround( density * kPoolNeurons ) ) );
    const uint16_t input_span = static_cast<uint16_t>( kSensoryCount + kStepCtxCount );
    out.edges.reserve( static_cast<std::size_t>( kHiddenCount ) * fanout );
    for ( uint16_t h = 0u; h < kHiddenCount; ++h )
    {
        const uint16_t post = static_cast<uint16_t>( kHiddenBegin + h );
        for ( uint32_t k = 0u; k < fanout; ++k )
        {
            const uint16_t pre = static_cast<uint16_t>( splitmix64_next( rng ) % input_span );
            const int32_t raw = static_cast<int32_t>( splitmix64_next( rng ) % 15uLL ) - 7;
            LocalEdge e {};
            e.pre = pre;
            e.post = post;
            e.base_q = ( conn_type == ConnectionType::Bin1bFrozen ) ? ( ( raw >= 0 ) ? 1 : -1 )
                                                                    : static_cast<int8_t>( raw );
            out.edges.push_back( e );
        }
    }
    assign_plastic_edge_mask( out, rng );
    const std::size_t readout_count = static_cast<std::size_t>( kHiddenCount ) * kMotorGroups;
    out.readout_w.resize( readout_count );
    for ( std::size_t i = 0u; i < readout_count; ++i )
    {
        const double centered = ( static_cast<double>( splitmix64_next( rng ) % 2001uLL ) / 1000.0 ) - 1.0;
        out.readout_w[i] = kReadoutInitScale * centered;
    }
    out.readout_elig.assign( readout_count, 0.0 );
    out.readout_elig_success.assign( readout_count, 0.0 );
}

// Entry 104 Section A positive control: hand-wired known-good weights executed on the REAL CpuNeonFp64Backend.
inline void wire_positive_hidden_neuron( const uint64_t word_mask,
                                         const uint16_t ctx_group,
                                         const uint16_t h_idx,
                                         const uint8_t tgt_unit,
                                         LocalSynapsePool& out )
{
    const uint16_t post = static_cast<uint16_t>( kHiddenBegin + h_idx );
    for ( uint16_t bit = 0u; bit < kSensoryCount; ++bit )
    {
        const bool active = ( ( word_mask & ( 1uLL << bit ) ) != 0uLL );
        LocalEdge e {};
        e.pre = bit;
        e.post = post;
        e.base_q = active ? static_cast<int8_t>( 7 ) : static_cast<int8_t>( -7 );
        e.delta_q88 = active ? static_cast<int16_t>( 0 ) : static_cast<int16_t>( -256 );
        e.plastic = true;
        out.edges.push_back( e );
    }
    for ( uint16_t cg = 0u; cg < kStepCtxGroups; ++cg )
    {
        const uint16_t c_base = static_cast<uint16_t>( kStepCtxBegin + ( cg * kStepCtxPerGroup ) );
        const int8_t qv = ( cg == ctx_group ) ? static_cast<int8_t>( 7 ) : static_cast<int8_t>( -7 );
        const int16_t dv = ( cg == ctx_group ) ? static_cast<int16_t>( 0 ) : static_cast<int16_t>( -512 );
        for ( uint16_t k = 0u; k < kStepCtxPerGroup; ++k )
        {
            LocalEdge e {};
            e.pre = static_cast<uint16_t>( c_base + k );
            e.post = post;
            e.base_q = qv;
            e.delta_q88 = dv;
            e.plastic = true;
            out.edges.push_back( e );
        }
    }
    out.readout_w[( static_cast<std::size_t>( h_idx ) * kMotorGroups ) + tgt_unit] = 2.5;
}

inline void init_positive_control_pool( const std::array<uint64_t, kNumWords>& templates,
                                        LocalSynapsePool& out )
{
    out.conn_type = ConnectionType::Int16Delta;
    out.density = kDensityLow;
    out.plastic_fraction = kPlasticFractionFull;
    out.edges.clear();
    const std::size_t readout_count = static_cast<std::size_t>( kHiddenCount ) * kMotorGroups;
    out.readout_w.assign( readout_count, -1.0 );
    out.readout_elig.assign( readout_count, 0.0 );
    out.readout_elig_success.assign( readout_count, 0.0 );
    constexpr uint16_t hidden_per_combo = 12u;
    for ( uint32_t w = 0u; w < kNumWords; ++w )
    {
        const WordTarget target = kTargetWords[w];
        for ( uint32_t s = 0u; s < 2u; ++s )
        {
            const uint32_t combo = ( w * 2u ) + s;
            const uint16_t h_base = static_cast<uint16_t>( combo * hidden_per_combo );
            const uint16_t ctx_group = ( s == 0u ) ? 0u : static_cast<uint16_t>( 1u + target.u1 );
            const uint8_t tgt_unit = ( s == 0u ) ? target.u1 : target.u2;
            for ( uint16_t j = 0u; j < hidden_per_combo; ++j )
            {
                wire_positive_hidden_neuron( templates[w], ctx_group, static_cast<uint16_t>( h_base + j ), tgt_unit, out );
            }
        }
    }
    out.plastic_edge_count = static_cast<uint32_t>( out.edges.size() );
}

inline uint64_t hash_local_pool( const LocalSynapsePool& pool ) noexcept
{
    uint64_t h = 14695981039346656037uLL;
    for ( const LocalEdge& e : pool.edges )
    {
        const uint64_t w_bits = static_cast<uint64_t>( static_cast<uint16_t>( e.delta_q88 ) ) ^
                                ( static_cast<uint64_t>( static_cast<uint8_t>( e.base_q ) ) << 16u );
        h ^= w_bits;
        h *= 1099511628211uLL;
    }
    for ( const double w : pool.readout_w )
    {
        const uint64_t q = static_cast<uint64_t>( std::llround( w * 1e6 ) );
        h ^= q;
        h *= 1099511628211uLL;
    }
    return h;
}

inline Status init_biocore_256( biocore::CpuNeonFp64Backend& backend, biocore::CpuRollbackState& out_warm_snap )
{
    biocore::BioBackendInitConfig cfg {};
    cfg.active_neurons = kPoolNeurons;
    cfg.active_compartments = kPoolComps;
    cfg.active_synapses = kPoolBioSynapses;
    cfg.min_axonal_delay_ticks = 10u;
    const Status init_st = backend.init( cfg );
    if ( !init_st.ok() )
    {
        return init_st;
    }
    const Status tau_st = backend.set_synaptic_decay_tau_ms( kTauSynMs );
    if ( !tau_st.ok() )
    {
        return tau_st;
    }
    const Status g_st = backend.set_axial_conductance( kAxialConductance );
    if ( !g_st.ok() )
    {
        return g_st;
    }
    biocore::FastStepConfig wcfg {};
    wcfg.fused_k = kDefaultFusedK;
    wcfg.da_stdp_gate = 0u;
    const biocore::SensorySpikeBatch empty {};
    for ( uint32_t w = 0u; w < kWarmupWindows; ++w )
    {
        biocore::FastStepMetrics wm {};
        const Status wst = backend.step_fused( wcfg, empty, -1, -1, wm );
        if ( !wst.ok() )
        {
            return wst;
        }
    }
    const Status rb_st = backend.init_rollback_state( out_warm_snap );
    if ( !rb_st.ok() )
    {
        return rb_st;
    }
    backend.capture_rollback_state( out_warm_snap );
    if ( !out_warm_snap.valid )
    {
        return make_status( Errc::Failed, "biocore warm snapshot capture failed" );
    }
    return Status{};
}

inline void apply_local_da_stdp( LocalSynapsePool& pool,
                                 const double da_delta,
                                 const bool gate_open ) noexcept
{
    if ( !gate_open )
    {
        return;
    }
    if ( da_delta == 0.0 )
    {
        // DaZero path: gate is open and eligibility traces clear, but zero dopamine produces zero weight change.
        std::fill( pool.readout_elig.begin(), pool.readout_elig.end(), 0.0 );
        std::fill( pool.readout_elig_success.begin(), pool.readout_elig_success.end(), 0.0 );
        for ( LocalEdge& e : pool.edges )
        {
            e.elig = 0.0;
        }
        return;
    }
    const double step = kDaLearnRate * da_delta;
    const std::vector<double>& elig = ( da_delta > 0.0 ) ? pool.readout_elig_success : pool.readout_elig;
    for ( std::size_t i = 0u; i < pool.readout_w.size(); ++i )
    {
        pool.readout_w[i] = std::clamp( pool.readout_w[i] + ( step * elig[i] ), kWeightMin, kWeightMax );
    }
    std::fill( pool.readout_elig.begin(), pool.readout_elig.end(), 0.0 );
    std::fill( pool.readout_elig_success.begin(), pool.readout_elig_success.end(), 0.0 );
    // Hidden reservoir weights stay frozen (kHiddenLearningEnabled == false) to preserve hidden SDR separation;
    // clear hidden eligibility traces deterministically each step.
    for ( LocalEdge& e : pool.edges )
    {
        e.elig = 0.0;
    }
}

inline void apply_motor_readout_currents( const LocalSynapsePool& pool,
                                          const std::array<double, kPoolNeurons>& prev_active,
                                          const std::array<double, kMotorGroups>& motor_explore_noise,
                                          const double active_hidden_sum,
                                          std::array<double, kPoolNeurons>& accum ) noexcept
{
    const uint16_t h_limit = std::min( pool.active_hidden, kHiddenCount );
    const double shunt_norm = kMotorReadoutGainNa / std::sqrt( active_hidden_sum );
    std::array<double, kMotorGroups> group_drive {};
    for ( uint16_t h = 0u; h < h_limit; ++h )
    {
        const double act = prev_active[kHiddenBegin + h];
        if ( act <= 0.0 )
        {
            continue;
        }
        const std::size_t row = static_cast<std::size_t>( h ) * kMotorGroups;
        for ( uint16_t g = 0u; g < kMotorGroups; ++g )
        {
            group_drive[g] += shunt_norm * act * pool.readout_w[row + g];
        }
    }
    const double mean_drive = 0.25 * ( group_drive[0] + group_drive[1] + group_drive[2] + group_drive[3] );
    double max_abs_dev = 0.0;
    for ( double& gd : group_drive )
    {
        gd -= mean_drive;
        max_abs_dev = std::max( max_abs_dev, std::fabs( gd ) );
    }
    const double lat_scale = ( max_abs_dev > kMotorDriveScaleMax ) ? ( kMotorDriveScaleMax / max_abs_dev ) : 1.0;
    for ( uint16_t g = 0u; g < kMotorGroups; ++g )
    {
        const double d = std::clamp( ( group_drive[g] * lat_scale ) + motor_explore_noise[g],
                                     -kMotorDriveClip, kMotorDriveClip );
        const uint16_t g_base = static_cast<uint16_t>( kMotorBegin + ( g * kMotorPerGroup ) );
        for ( uint16_t k = 0u; k < kMotorPerGroup; ++k )
        {
            // Subthreshold until hidden spikes arrive; lateral divisive inhibition prevents 0/16 saturation ties.
            accum[g_base + k] = kMotorBiasNa + ( static_cast<double>( k ) * kMotorBiasStepNa ) + d;
        }
    }
}

inline void build_window_currents( const LocalSynapsePool& pool,
                                   const uint64_t sensory_mask,
                                   const uint16_t active_ctx_group,
                                   const std::array<double, kPoolNeurons>& prev_active,
                                   const std::array<double, kMotorGroups>& motor_explore_noise,
                                   std::array<float, kPoolNeurons>& currents ) noexcept
{
    std::array<double, kPoolNeurons> accum {};
    for ( uint16_t n = 0u; n < kSensoryCount; ++n )
    {
        if ( ( sensory_mask & ( 1uLL << n ) ) != 0uLL )
        {
            accum[n] = kSensoryDriveNa;
        }
    }
    const uint16_t ctx_base = static_cast<uint16_t>( kStepCtxBegin + ( active_ctx_group * kStepCtxPerGroup ) );
    for ( uint16_t k = 0u; k < kStepCtxPerGroup; ++k )
    {
        accum[ctx_base + k] = kSensoryDriveNa;
    }
    const uint16_t h_limit = std::min( pool.active_hidden, kHiddenCount );
    for ( uint16_t h = 0u; h < h_limit; ++h )
    {
        accum[kHiddenBegin + h] = kSubthresholdBiasNa;
    }
    for ( const LocalEdge& e : pool.edges )
    {
        if ( ( prev_active[e.pre] > 0.0 ) && ( e.post < ( kHiddenBegin + h_limit ) ) )
        {
            const double gain = ( e.pre >= kStepCtxBegin ) ? ( 1.2 * kHiddenSynGainNa ) : kHiddenSynGainNa;
            const double w = pool.use_fp_weight ? e.fp_weight : effective_edge_weight( e, pool.conn_type );
            accum[e.post] += gain * prev_active[e.pre] * w;
        }
    }
    double active_hidden_sum = 0.0;
    for ( uint16_t h = 0u; h < h_limit; ++h )
    {
        active_hidden_sum += prev_active[kHiddenBegin + h];
    }
    if ( active_hidden_sum > 0.0 )
    {
        apply_motor_readout_currents( pool, prev_active, motor_explore_noise, active_hidden_sum, accum );
    }
    for ( uint16_t n = 0u; n < kPoolNeurons; ++n )
    {
        currents[n] = static_cast<float>( std::clamp( accum[n], 0.0, kMaxCurrentNa ) );
    }
}

// 1 while the chosen unit does not lead the others, 0 from kSuccessMargin on. The lead is an estimate of the readout
// drive: raw weights of the hidden neurons that spiked in the step, without the decay, centering and limits of
// apply_motor_readout_currents() and without the exploration noise.
// Uses only the active hidden neurons, their weights and the choice: no information about the target.
inline double missing_success_margin( const LocalSynapsePool& pool,
                                      const std::array<uint32_t, kPoolNeurons>& step_spikes,
                                      const uint8_t chosen_unit,
                                      const uint32_t active_hidden ) noexcept
{
    const uint16_t h_limit = std::min( pool.active_hidden, kHiddenCount );
    std::array<double, kMotorGroups> drive {};
    for ( uint16_t h = 0u; h < h_limit; ++h )
    {
        if ( step_spikes[kHiddenBegin + h] == 0u )
        {
            continue;
        }
        const std::size_t row = static_cast<std::size_t>( h ) * kMotorGroups;
        for ( uint16_t g = 0u; g < kMotorGroups; ++g )
        {
            drive[g] += pool.readout_w[row + g];
        }
    }
    double runner_up = -std::numeric_limits<double>::infinity();
    for ( uint8_t g = 0u; g < kMotorGroups; ++g )
    {
        if ( g != chosen_unit )
        {
            runner_up = std::max( runner_up, drive[g] );
        }
    }
    const double lead = ( drive[chosen_unit] - runner_up ) * kMotorReadoutGainNa / std::sqrt( static_cast<double>( active_hidden ) );
    return 1.0 - std::clamp( lead / kSuccessMargin, 0.0, 1.0 );
}

inline void update_step_eligibility( LocalSynapsePool& pool,
                                     const std::array<uint32_t, kPoolNeurons>& step_spikes,
                                     const uint8_t chosen_unit,
                                     const uint64_t motor_spikes ) noexcept
{
    if ( motor_spikes == 0u )
    {
        return;
    }
    const uint16_t h_limit = std::min( pool.active_hidden, kHiddenCount );
    uint32_t active_hidden = 0u;
    for ( uint16_t h = 0u; h < h_limit; ++h )
    {
        if ( step_spikes[kHiddenBegin + h] > 0u )
        {
            ++active_hidden;
        }
    }
    if ( active_hidden == 0u )
    {
        return;
    }
    const double inv_hidden = 1.0 / static_cast<double>( active_hidden );
    const double success_gain = missing_success_margin( pool, step_spikes, chosen_unit, active_hidden );
    // Activity-normalized zero-sum competitive eligibility (+0.75 chosen, -0.25 unchosen) / active_hidden
    // conserves mean motor drive and normalizes step magnitude across varying hidden SDR sizes.
    for ( uint16_t h = 0u; h < h_limit; ++h )
    {
        const uint16_t hn = static_cast<uint16_t>( kHiddenBegin + h );
        if ( step_spikes[hn] == 0u )
        {
            continue;
        }
        const std::size_t row = static_cast<std::size_t>( h ) * kMotorGroups;
        for ( uint8_t g = 0u; g < kMotorGroups; ++g )
        {
            const double delta = ( ( g == chosen_unit ) ? 0.75 : -0.25 ) * inv_hidden;
            pool.readout_elig[row + g] = std::clamp( pool.readout_elig[row + g] + delta, -2.0, 2.0 );
            pool.readout_elig_success[row + g] =
                std::clamp( pool.readout_elig_success[row + g] + ( success_gain * delta ), -2.0, 2.0 );
        }
    }
}

inline double merge_ion_drift( const double a, const double b, uint32_t& io_seizures ) noexcept
{
    if ( ( !std::isfinite( a ) ) || ( !std::isfinite( b ) ) )
    {
        ++io_seizures;
        return std::numeric_limits<double>::infinity();
    }
    return std::max( a, b );
}

inline uint8_t select_motor_unit( const std::array<uint32_t, kMotorGroups>& group_spikes,
                                  uint64_t& tie_rng,
                                  bool& out_was_tie ) noexcept
{
    const auto* const best_it = std::max_element( group_spikes.cbegin(), group_spikes.cend() );
    const uint32_t max_val = *best_it;
    std::array<uint8_t, kMotorGroups> tied {};
    uint32_t tied_count = 0u;
    for ( uint8_t g = 0u; g < kMotorGroups; ++g )
    {
        if ( group_spikes[g] == max_val )
        {
            tied[tied_count] = g;
            ++tied_count;
        }
    }
    out_was_tie = ( tied_count > 1u );
    if ( tied_count <= 1u )
    {
        return tied[0];
    }
    return tied[static_cast<std::size_t>( splitmix64_next( tie_rng ) % tied_count )];
}

inline void accumulate_window_spikes( const std::vector<uint32_t>& spikes,
                                      std::array<double, kPoolNeurons>& prev_active,
                                      std::array<uint32_t, kPoolNeurons>& step_spikes,
                                      std::array<uint32_t, kMotorGroups>& group_spikes,
                                      StepOutcome& outcome ) noexcept
{
    for ( uint16_t n = 0u; n < kPoolNeurons; ++n )
    {
        const uint32_t s = spikes[n];
        step_spikes[n] += s;
        prev_active[n] = ( s > 0u ) ? 1.0 : ( 0.85 * prev_active[n] );
        if ( n < kHiddenBegin )
        {
            outcome.sensory_spikes += s;
            continue;
        }
        if ( n < kMotorBegin )
        {
            outcome.hidden_spikes += s;
            continue;
        }
        outcome.motor_spikes += s;
    }
    for ( uint16_t g = 0u; g < kMotorGroups; ++g )
    {
        const std::size_t g_base = static_cast<std::size_t>( kMotorBegin ) + ( static_cast<std::size_t>( g ) * kMotorPerGroup );
        for ( uint16_t k = 0u; k < kMotorPerGroup; ++k )
        {
            group_spikes[g] += spikes[g_base + k];
        }
    }
}

inline void sample_motor_explore_noise( const double explore_amp,
                                        uint64_t& tie_rng,
                                        std::array<double, kMotorGroups>& motor_explore_noise ) noexcept
{
    motor_explore_noise.fill( 0.0 );
    if ( explore_amp <= 0.0 )
    {
        return;
    }
    const double u_prob = static_cast<double>( splitmix64_next( tie_rng ) % 10000uLL ) / 10000.0;
    if ( u_prob < std::clamp( explore_amp, 0.0, 1.0 ) )
    {
        const uint16_t g_exp = static_cast<uint16_t>( splitmix64_next( tie_rng ) % kMotorGroups );
        motor_explore_noise.fill( -0.55 );
        motor_explore_noise[g_exp] = 1.65;
    }
}

inline Status run_motor_step_window( biocore::CpuNeonFp64Backend& backend,
                                     const LocalSynapsePool& pool,
                                     const uint64_t sensory_mask,
                                     const uint16_t active_ctx_group,
                                     const std::array<uint16_t, kPoolNeurons>& idxs,
                                     const std::array<double, kMotorGroups>& motor_explore_noise,
                                     std::array<float, kPoolNeurons>& currents,
                                     std::array<double, kPoolNeurons>& prev_active,
                                     std::array<uint32_t, kPoolNeurons>& step_spikes,
                                     std::array<uint32_t, kMotorGroups>& group_spikes,
                                     StepOutcome& res )
{
    build_window_currents( pool, sensory_mask, active_ctx_group, prev_active, motor_explore_noise, currents );
    biocore::FastStepConfig fcfg {};
    fcfg.fused_k = kDefaultFusedK;
    fcfg.da_stdp_gate = 0u;
    const biocore::SensorySpikeBatch batch { idxs.data(), kPoolNeurons, currents.data(), kPoolNeurons };
    biocore::FastStepMetrics fm {};
    const Status st = backend.step_fused( fcfg, batch, -1, -1, fm );
    if ( !st.ok() )
    {
        return st;
    }
    res.ion_drift_max = merge_ion_drift( res.ion_drift_max, fm.ion_drift_max, res.seizure_count );
    if ( ( fm.nan_inf_detected != 0u ) || ( fm.spike_count > ( kPoolNeurons * kDefaultFusedK ) ) )
    {
        ++res.seizure_count;
    }
    const std::vector<uint32_t>& spikes = backend.last_step_neuron_spikes_view();
    if ( spikes.size() < kPoolNeurons )
    {
        return make_status( Errc::Failed, "biocore spike view smaller than kPoolNeurons" );
    }
    accumulate_window_spikes( spikes, prev_active, step_spikes, group_spikes, res );
    return Status{};
}

inline Status run_motor_step( biocore::CpuNeonFp64Backend& backend,
                              const biocore::CpuRollbackState& warm_snap,
                              const LocalSynapsePool& pool,
                              LocalSynapsePool* const elig_pool,
                              const uint64_t sensory_mask,
                              const uint8_t step_idx,
                              const uint8_t prev_u1,
                              const uint32_t step_windows,
                              const double explore_amp,
                              uint64_t& tie_rng,
                              StepOutcome& out )
{
    const Status rst = backend.restore_rollback_state( warm_snap );
    if ( !rst.ok() )
    {
        return rst;
    }
    std::array<uint16_t, kPoolNeurons> idxs {};
    std::iota( idxs.begin(), idxs.end(), static_cast<uint16_t>( 0u ) );
    std::array<float, kPoolNeurons> currents {};
    std::array<uint32_t, kMotorGroups> group_spikes {};
    std::array<double, kPoolNeurons> prev_active {};
    std::array<uint32_t, kPoolNeurons> step_spikes {};
    const uint16_t active_ctx_group = ( step_idx == 0u ) ? 0u : static_cast<uint16_t>( 1u + ( prev_u1 % kMotorGroups ) );
    std::array<double, kMotorGroups> motor_explore_noise {};
    sample_motor_explore_noise( explore_amp, tie_rng, motor_explore_noise );
    StepOutcome res {};
    for ( uint32_t w = 0u; w < step_windows; ++w )
    {
        const Status wst = run_motor_step_window( backend, pool, sensory_mask, active_ctx_group, idxs,
                                                  motor_explore_noise, currents, prev_active, step_spikes, group_spikes,
                                                  res );
        if ( !wst.ok() )
        {
            return wst;
        }
    }
    const uint16_t h_limit = std::min( pool.active_hidden, kHiddenCount );
    for ( uint16_t h = 0u; h < h_limit; ++h )
    {
        if ( step_spikes[kHiddenBegin + h] > 0u )
        {
            ++res.active_hidden_neurons;
        }
    }
    res.unit = select_motor_unit( group_spikes, tie_rng, res.was_tie );
    if ( elig_pool != nullptr )
    {
        update_step_eligibility( *elig_pool, step_spikes, res.unit, res.motor_spikes );
    }
    out = res;
    return Status{};
}

inline void merge_step_into_eval( const StepOutcome& s, EvalMetrics& res ) noexcept
{
    res.sensory_spikes += s.sensory_spikes;
    res.hidden_spikes += s.hidden_spikes;
    res.motor_spikes += s.motor_spikes;
    ++res.total_steps;
    res.tie_steps += s.was_tie ? 1u : 0u;
    res.ion_drift_max = merge_ion_drift( res.ion_drift_max, s.ion_drift_max, res.seizure_count );
    res.seizure_count += s.seizure_count;
}

inline Status evaluate_word_reps( biocore::CpuNeonFp64Backend& backend,
                                  const biocore::CpuRollbackState& warm_snap,
                                  const LocalSynapsePool& pool,
                                  const uint32_t word_idx,
                                  const uint64_t word_template,
                                  const CellConfig& cfg,
                                  const uint64_t eval_salt,
                                  uint32_t& trial_counter,
                                  uint64_t& tie_rng,
                                  EvalMetrics& res )
{
    const WordTarget target = kTargetWords[word_idx];
    for ( uint32_t rep = 0u; rep < cfg.eval_per_word; ++rep )
    {
        const uint64_t noisy_mask =
            sample_noisy_word_mask( word_template, cfg.seed, eval_salt, trial_counter, cfg.noise_flips );
        ++trial_counter;
        StepOutcome s1 {};
        const Status st1 = run_motor_step( backend, warm_snap, pool, nullptr, noisy_mask, 0u, 0u,
                                           cfg.step_windows, 0.0, tie_rng, s1 );
        if ( !st1.ok() )
        {
            return st1;
        }
        merge_step_into_eval( s1, res );
        StepOutcome s2 {};
        const Status st2 = run_motor_step( backend, warm_snap, pool, nullptr, noisy_mask, 1u, s1.unit,
                                           cfg.step_windows, 0.0, tie_rng, s2 );
        if ( !st2.ok() )
        {
            return st2;
        }
        merge_step_into_eval( s2, res );
        ++res.total_trials;
        ++res.pair_hist[( static_cast<uint32_t>( s1.unit ) * kMotorGroups ) + s2.unit];
        const bool ok1 = ( s1.unit == target.u1 );
        const bool ok2 = ( s2.unit == target.u2 );
        res.step1_hits += ok1 ? 1u : 0u;
        res.step2_hits += ok2 ? 1u : 0u;
        res.step2_given_step1_hits += ( ok1 && ok2 ) ? 1u : 0u;
        res.exact_hits += ( ok1 && ok2 ) ? 1u : 0u;
        ++res.word_trials[word_idx];
        res.word_hits[word_idx] += ( ok1 && ok2 ) ? 1u : 0u;
    }
    res.word_acc[word_idx] =
        ( res.word_trials[word_idx] > 0u )
            ? ( static_cast<double>( res.word_hits[word_idx] ) / static_cast<double>( res.word_trials[word_idx] ) )
            : 0.0;
    return Status{};
}

inline Status evaluate_cell( biocore::CpuNeonFp64Backend& backend,
                             const biocore::CpuRollbackState& warm_snap,
                             const LocalSynapsePool& pool,
                             const std::array<uint64_t, kNumWords>& templates,
                             const CellConfig& cfg,
                             const uint64_t eval_salt,
                             EvalMetrics& out )
{
    EvalMetrics res {};
    uint64_t tie_rng = cfg.seed ^ eval_salt ^ 0x5A5A5A5A12345678uLL;
    uint32_t trial_counter = 0u;
    for ( uint32_t w = 0u; w < kNumWords; ++w )
    {
        const Status wst =
            evaluate_word_reps( backend, warm_snap, pool, w, templates[w], cfg, eval_salt, trial_counter, tie_rng, res );
        if ( !wst.ok() )
        {
            return wst;
        }
    }
    res.tie_rate = ( res.total_steps > 0u )
                       ? ( static_cast<double>( res.tie_steps ) / static_cast<double>( res.total_steps ) )
                       : 1.0;
    res.exact_pair_acc = compute_wilson_95( res.exact_hits, res.total_trials );
    res.step1_acc = compute_wilson_95( res.step1_hits, res.total_trials );
    res.step2_acc = compute_wilson_95( res.step2_hits, res.total_trials );
    res.step2_given_step1_acc = compute_wilson_95( res.step2_given_step1_hits, res.step1_hits );
    res.entropy_bits = compute_pair_entropy_bits( res.pair_hist, res.total_trials );
    res.unique_pairs_used = count_unique_pairs( res.pair_hist );
    out = res;
    return Status{};
}

// Entry 104 Section A verdict evaluator:
//   - Safety violation -> KILL
//   - Dead hidden/motor layers OR tie_rate > 20% (controls: > 50%) -> INVALID (not KILL)
//   - PASS: exact >= 75%, Wilson CI low > 50%, entropy >= 1.5 bits,
//     AND Wilson CI low > max(ctrl Wilson CI high) across shuffled, da_zero, gate_zero.
inline bool eval_metrics_valid( const EvalMetrics& m, const double max_tie_rate = kMaxValidTieRate ) noexcept
{
    return ( m.tie_rate <= max_tie_rate ) && ( m.hidden_spikes > 0u ) && ( m.motor_spikes > 0u ) &&
           std::isfinite( m.ion_drift_max ) && ( m.ion_drift_max <= kMaxIonDrift ) && ( m.seizure_count == 0u );
}

inline Verdict classify_lesson_verdict( const EvalMetrics& ckpt_mid,
                                        const EvalMetrics& ckpt_final,
                                        const EvalMetrics& ctrl_shuffled,
                                        const EvalMetrics& ctrl_da_zero,
                                        const EvalMetrics& ctrl_gate_zero,
                                        const double cell_ion_drift_max,
                                        const uint32_t cell_seizure_count ) noexcept
{
    if ( ( !std::isfinite( cell_ion_drift_max ) ) || ( cell_ion_drift_max > kMaxIonDrift ) ||
         ( cell_seizure_count > 0u ) )
    {
        return Verdict::Kill;
    }
    if ( ( !eval_metrics_valid( ckpt_final, kMaxValidTieRate ) ) ||
         ( !eval_metrics_valid( ctrl_shuffled, kMaxValidUntrainedTieRate ) ) ||
         ( !eval_metrics_valid( ctrl_da_zero, kMaxValidUntrainedTieRate ) ) ||
         ( !eval_metrics_valid( ctrl_gate_zero, kMaxValidUntrainedTieRate ) ) )
    {
        return Verdict::Invalid;
    }
    if ( ( ckpt_final.exact_pair_acc.mean < kKillExactAccMax ) ||
         ( ckpt_final.unique_pairs_used <= kKillMinUniquePairs ) ||
         ( ckpt_final.entropy_bits < kKillEntropyMinBits ) )
    {
        return Verdict::Kill;
    }
    const double max_ctrl_ci_hi = std::max(
        ctrl_shuffled.exact_pair_acc.high,
        std::max( ctrl_da_zero.exact_pair_acc.high, ctrl_gate_zero.exact_pair_acc.high ) );
    const bool controls_ok = ( ckpt_final.exact_pair_acc.low > max_ctrl_ci_hi );
    if ( ( ckpt_final.exact_pair_acc.mean >= kPassExactAccMin ) &&
         ( ckpt_final.exact_pair_acc.low > kPassCiLowMin ) &&
         ( ckpt_final.entropy_bits >= kPassEntropyMinBits ) && controls_ok )
    {
        return Verdict::Pass;
    }
    if ( ( ckpt_final.exact_pair_acc.mean - ckpt_mid.exact_pair_acc.mean ) >= kPartialGrowthExtend )
    {
        return Verdict::PartialNeedLongerRun;
    }
    if ( ( ckpt_final.step1_acc.mean >= kPassExactAccMin ) &&
         ( ckpt_final.step2_given_step1_acc.mean < kBaselineOneStep2 ) )
    {
        return Verdict::PartialNeedLongerTag;
    }
    return Verdict::PartialPlateauFail;
}

inline Status run_single_cell( const CellConfig& cfg, CellResult& out );

// The easy task: four words with separate sensory masks, one step, one motor unit per word.
inline constexpr std::array<uint64_t, kNumWords> kEasyWordMasks { {
    0x000000000000FFFFuLL,
    0x00000000FFFF0000uLL,
    0x0000FFFF00000000uLL,
    0xFFFF000000000000uLL,
} };

inline Status evaluate_easy_learnability( biocore::CpuNeonFp64Backend& backend,
                                          const biocore::CpuRollbackState& warm_snap,
                                          const LocalSynapsePool& learn_pool,
                                          const CellConfig& cfg,
                                          uint64_t& tie_rng,
                                          EvalMetrics& out_metrics )
{
    EvalMetrics lm {};
    uint32_t eval_idx = 0u;
    for ( uint32_t w = 0u; w < kNumWords; ++w )
    {
        for ( uint32_t rep = 0u; rep < cfg.eval_per_word; ++rep )
        {
            const uint64_t noisy = sample_noisy_word_mask( kEasyWordMasks[w], cfg.seed, 0x8888uLL, eval_idx, cfg.noise_flips );
            ++eval_idx;
            StepOutcome ls {};
            const Status est = run_motor_step( backend, warm_snap, learn_pool, nullptr, noisy, 0u, 0u,
                                               cfg.step_windows, 0.0, tie_rng, ls );
            if ( !est.ok() )
            {
                return est;
            }
            merge_step_into_eval( ls, lm );
            ++lm.total_trials;
            lm.exact_hits += ( ls.unit == w ) ? 1u : 0u;
            ++lm.word_trials[w];
            lm.word_hits[w] += ( ls.unit == w ) ? 1u : 0u;
        }
        lm.word_acc[w] = ( lm.word_trials[w] > 0u )
                             ? ( static_cast<double>( lm.word_hits[w] ) / static_cast<double>( lm.word_trials[w] ) )
                             : 0.0;
    }
    lm.tie_rate = ( lm.total_steps > 0u )
                      ? ( static_cast<double>( lm.tie_steps ) / static_cast<double>( lm.total_steps ) )
                      : 1.0;
    lm.exact_pair_acc = compute_wilson_95( lm.exact_hits, lm.total_trials );
    out_metrics = lm;
    return Status{};
}

inline Status run_easy_learnability_single_seed( biocore::CpuNeonFp64Backend& backend,
                                                 const biocore::CpuRollbackState& warm_snap,
                                                 const uint64_t seed,
                                                 const uint32_t eval_per_word,
                                                 const uint32_t step_windows,
                                                 const uint32_t noise_flips,
                                                 EvalMetrics& out_metrics,
                                                 bool& out_weights_changed )
{
    LocalSynapsePool learn_pool {};
    init_local_synapse_pool( ConnectionType::Int16Delta, kDensityLow, kPlasticFractionHybrid, seed, learn_pool );
    const uint64_t lh_before = hash_local_pool( learn_pool );
    uint64_t ltr_rng = seed ^ 0x13579BDF2468ACE0uLL;
    uint64_t ltie_rng = seed ^ 0xF0E1D2C3B4A59687uLL;
    double l_baseline = kBaselineWordSet4;
    for ( uint32_t tr = 0u; tr < kLearnabilityCheckTrials; ++tr )
    {
        const uint32_t w = static_cast<uint32_t>( splitmix64_next( ltr_rng ) % kNumWords );
        const uint64_t noisy = sample_noisy_word_mask( kEasyWordMasks[w], seed, 0x4444uLL, tr, noise_flips );
        const double prog = static_cast<double>( tr ) / static_cast<double>( kLearnabilityCheckTrials - 1u );
        const double exp_amp = kExploreAmpStart - ( ( kExploreAmpStart - kExploreAmpEnd ) * prog );
        StepOutcome ls {};
        const Status lst = run_motor_step( backend, warm_snap, learn_pool, &learn_pool, noisy, 0u, 0u,
                                           step_windows, exp_amp, ltie_rng, ls );
        if ( !lst.ok() )
        {
            return lst;
        }
        const double rew = ( ls.unit == w ) ? 1.0 : 0.0;
        const double da = std::clamp( rew - l_baseline, -1.0, 1.0 );
        l_baseline += kRewardBaselineAlpha * ( rew - l_baseline );
        apply_local_da_stdp( learn_pool, da, true );
    }
    CellConfig eval_cfg {};
    eval_cfg.seed = seed;
    eval_cfg.eval_per_word = eval_per_word;
    eval_cfg.step_windows = step_windows;
    eval_cfg.noise_flips = noise_flips;
    out_weights_changed = ( hash_local_pool( learn_pool ) != lh_before );
    return evaluate_easy_learnability( backend, warm_snap, learn_pool, eval_cfg, ltie_rng, out_metrics );
}

// Entry 106 A2: multi-seed (>= 3 seeds) noisy learnability self-check on an easy 1-step 4-way task.
inline Status run_easy_learnability_check( biocore::CpuNeonFp64Backend& backend,
                                           const biocore::CpuRollbackState& warm_snap,
                                           const uint32_t eval_per_word,
                                           const uint32_t step_windows,
                                           const uint32_t noise_flips,
                                           const uint32_t num_seeds,
                                           SelfCheckResult& out_sc )
{
    EvalMetrics agg {};
    bool all_changed = true;
    uint32_t seeds_passed = 0u;
    double word_acc_min = 1.0;
    if ( num_seeds > kLearnabilityNumSeeds )
    {
        return make_status( Errc::Invalid, "learnability check: too many seeds" );
    }
    for ( uint32_t si = 0u; si < num_seeds; ++si )
    {
        EvalMetrics sm {};
        bool changed = false;
        const Status st = run_easy_learnability_single_seed(
            backend, warm_snap, kLearnabilitySeeds[si], eval_per_word, step_windows, noise_flips, sm, changed );
        if ( !st.ok() )
        {
            return st;
        }
        out_sc.learnability_seed_acc[si] = sm.exact_pair_acc.mean;
        all_changed = all_changed && changed;
        const double seed_word_min = *std::min_element( sm.word_acc.cbegin(), sm.word_acc.cend() );
        word_acc_min = std::min( word_acc_min, seed_word_min );
        if ( changed && eval_metrics_valid( sm, kMaxValidTieRate ) &&
             ( sm.exact_pair_acc.mean >= kLearnabilitySeedAccMin ) && ( seed_word_min >= kLearnabilityWordAccMin ) )
        {
            ++seeds_passed;
        }
        agg.total_trials += sm.total_trials;
        agg.exact_hits += sm.exact_hits;
        agg.sensory_spikes += sm.sensory_spikes;
        agg.hidden_spikes += sm.hidden_spikes;
        agg.motor_spikes += sm.motor_spikes;
        agg.total_steps += sm.total_steps;
        agg.tie_steps += sm.tie_steps;
        agg.ion_drift_max = merge_ion_drift( agg.ion_drift_max, sm.ion_drift_max, agg.seizure_count );
        agg.seizure_count += sm.seizure_count;
    }
    agg.tie_rate = ( agg.total_steps > 0u )
                       ? ( static_cast<double>( agg.tie_steps ) / static_cast<double>( agg.total_steps ) )
                       : 1.0;
    agg.exact_pair_acc = compute_wilson_95( agg.exact_hits, agg.total_trials );
    out_sc.learnability = agg;
    out_sc.learnability_weights_changed = all_changed;
    out_sc.learnability_word_acc_min = word_acc_min;
    out_sc.learnability_seeds_passed = seeds_passed;
    return Status{};
}

// B2 (A2): the negative control is a genuinely trained shuffled-label network compared against
// independent reference controls (never compared against itself).
inline Status run_trained_shuffled_control( const CellConfig& base, const uint64_t seed, CellResult& out )
{
    CellConfig cfg = base;
    cfg.conn_type = ConnectionType::Int16Delta;
    cfg.density = kDensityHigh;
    cfg.plastic_fraction = kPlasticFractionFull;
    cfg.seed = seed;
    cfg.mode = RunMode::Shuffled;
    cfg.train_trials = 120u;
    return run_single_cell( cfg, out );
}

// The probe always asks for all kLearnabilityNumSeeds; a smaller learnability_seeds is for the short unit test only.
inline Status run_positive_negative_self_check( const uint32_t eval_per_word,
                                                const uint32_t step_windows,
                                                const uint32_t noise_flips,
                                                const uint32_t learnability_seeds,
                                                SelfCheckResult& out )
{
    if ( ( learnability_seeds == 0u ) || ( learnability_seeds > kLearnabilityNumSeeds ) )
    {
        return make_status( Errc::Invalid, "self-check: learnability seed count out of range" );
    }
    biocore::CpuNeonFp64Backend backend {};
    biocore::CpuRollbackState warm_snap {};
    const Status ist = init_biocore_256( backend, warm_snap );
    if ( !ist.ok() )
    {
        return ist;
    }
    std::array<uint64_t, kNumWords> templates {};
    for ( uint32_t w = 0u; w < kNumWords; ++w )
    {
        templates[w] = make_word_template_mask( w, kDevSeed1 );
    }
    CellConfig cfg {};
    cfg.seed = kDevSeed1;
    cfg.eval_per_word = eval_per_word;
    cfg.step_windows = step_windows;
    cfg.noise_flips = noise_flips;
    LocalSynapsePool pos_pool {};
    init_positive_control_pool( templates, pos_pool );
    LocalSynapsePool ctrl_ref_pool {};
    init_local_synapse_pool( ConnectionType::Bin1bFrozen, kDensityLow, 0.0, kDevSeed2, ctrl_ref_pool );
    SelfCheckResult res {};
    const Status pst = evaluate_cell( backend, warm_snap, pos_pool, templates, cfg, 0xAAAAuLL, res.positive );
    if ( !pst.ok() )
    {
        return pst;
    }
    EvalMetrics ctrl_ref {};
    const Status cst = evaluate_cell( backend, warm_snap, ctrl_ref_pool, templates, cfg, 0xCCCCuLL, ctrl_ref );
    if ( !cst.ok() )
    {
        return cst;
    }
    CellResult neg_cell {};
    const Status nst = run_trained_shuffled_control( cfg, kDevSeed1, neg_cell );
    if ( !nst.ok() )
    {
        return nst;
    }
    res.negative = neg_cell.ckpt_final;
    const Status lst =
        run_easy_learnability_check( backend, warm_snap, eval_per_word, step_windows, noise_flips, learnability_seeds, res );
    if ( !lst.ok() )
    {
        return lst;
    }
    CellResult neg_ref_cell {};
    const Status nrst = run_trained_shuffled_control( cfg, kDevSeed2, neg_ref_cell );
    if ( !nrst.ok() )
    {
        return nrst;
    }
    res.positive_verdict = classify_lesson_verdict(
        ctrl_ref, res.positive, res.negative, ctrl_ref, ctrl_ref,
        res.positive.ion_drift_max, res.positive.seizure_count );
    res.negative_verdict = classify_lesson_verdict(
        neg_cell.ckpt_mid, res.negative, neg_ref_cell.ckpt_final, ctrl_ref, ctrl_ref,
        neg_cell.ion_drift_max, neg_cell.seizure_count );
    const bool learn_ok = eval_metrics_valid( res.learnability, kMaxValidTieRate ) &&
                          res.learnability_weights_changed &&
                          ( res.learnability_seeds_passed == learnability_seeds ) &&
                          ( res.learnability.exact_pair_acc.mean >= kLearnabilityCheckAccMin ) &&
                          ( res.learnability.exact_pair_acc.low > kBaselineOneStep2 );
    res.learnability_verdict = learn_ok ? Verdict::Pass : Verdict::Invalid;
    res.passed = ( res.positive.exact_pair_acc.mean >= kPositiveControlExactMin ) &&
                 ( res.positive_verdict == Verdict::Pass ) &&
                 ( res.negative_verdict == Verdict::Kill ) &&
                 ( res.learnability_verdict == Verdict::Pass );
    out = res;
    return Status{};
}

inline bool cell_safety_ok( const CellResult& r ) noexcept
{
    const double max_tie_rate = ( r.cfg.mode == RunMode::Lesson ) ? kMaxValidTieRate : kMaxValidUntrainedTieRate;
    return std::isfinite( r.ion_drift_max ) && ( r.ion_drift_max <= kMaxIonDrift ) && ( r.seizure_count == 0u ) &&
           ( r.ckpt_final.tie_rate <= max_tie_rate ) && ( r.ckpt_final.hidden_spikes > 0u ) &&
           ( r.ckpt_final.motor_spikes > 0u );
}

inline SieveSelection select_sieve_winner( const std::array<CellResult, 4>& stage1_lesson,
                                           const std::array<CellResult, 4>& stage1_shuffled ) noexcept
{
    SieveSelection sel {};
    double best_margin = -2.0;
    double best_step2_cond = -1.0;
    for ( std::size_t i = 0u; i < 4u; ++i )
    {
        const CellResult& les = stage1_lesson[i];
        const CellResult& shf = stage1_shuffled[i];
        if ( ( !les.executed ) || ( !shf.executed ) || ( !is_testable_conn_type( les.cfg.conn_type ) ) )
        {
            continue;
        }
        const double margin = les.ckpt_final.exact_pair_acc.mean - shf.ckpt_final.exact_pair_acc.mean;
        sel.margins[i] = margin;
        if ( ( !cell_safety_ok( les ) ) || ( !cell_safety_ok( shf ) ) )
        {
            continue;
        }
        const double s2c = les.ckpt_final.step2_given_step1_acc.mean;
        const bool better_margin = ( margin > ( best_margin + 1e-12 ) );
        const bool tie_s2 = ( std::fabs( margin - best_margin ) <= 1e-12 ) && ( s2c > ( best_step2_cond + 1e-12 ) );
        if ( ( !sel.valid ) || better_margin || tie_s2 )
        {
            sel.valid = true;
            sel.winner = les.cfg.conn_type;
            sel.winner_margin = margin;
            best_margin = margin;
            best_step2_cond = s2c;
        }
    }
    return sel;
}

struct CellTrainState
{
    uint64_t train_rng = 0u;
    uint64_t tie_rng = 0u;
    double pair_baseline = kRewardBaselineInit;
    double step1_baseline = kBaselineWordSet4;
    double step2_baseline = kBaselineWordSet4;
};

inline void apply_cell_reward_update( LocalSynapsePool& pool,
                                      const double reward,
                                      double& baseline,
                                      const bool da_zero,
                                      const bool gate_open ) noexcept
{
    const double raw_da = std::clamp( kDaScale * ( reward - baseline ), -1.0, 1.0 );
    baseline += kRewardBaselineAlpha * ( reward - baseline );
    apply_local_da_stdp( pool, da_zero ? 0.0 : raw_da, gate_open );
}

inline Status run_cell_training_trial( biocore::CpuNeonFp64Backend& backend,
                                       const biocore::CpuRollbackState& warm_snap,
                                       const CellConfig& cfg,
                                       const std::array<uint64_t, kNumWords>& templates,
                                       const uint32_t tr,
                                       LocalSynapsePool& pool,
                                       CellTrainState& st,
                                       CellResult& res )
{
    const bool gate_open = ( cfg.mode != RunMode::GateZero );
    const bool da_zero = ( cfg.mode == RunMode::DaZero );
    LocalSynapsePool* const elig_ptr = gate_open ? &pool : nullptr;
    const uint32_t word_idx = static_cast<uint32_t>( splitmix64_next( st.train_rng ) % kNumWords );
    const uint32_t target_idx = ( cfg.mode == RunMode::Shuffled )
                                    ? static_cast<uint32_t>( splitmix64_next( st.train_rng ) % kNumWords )
                                    : word_idx;
    const WordTarget target = kTargetWords[target_idx];
    const uint64_t noisy = sample_noisy_word_mask( templates[word_idx], cfg.seed, 0x3333uLL, tr, cfg.noise_flips );
    const double prog = ( cfg.train_trials > 1u )
                            ? ( static_cast<double>( tr ) / static_cast<double>( cfg.train_trials - 1u ) )
                            : 1.0;
    const double explore_amp = kExploreAmpStart - ( ( kExploreAmpStart - kExploreAmpEnd ) * prog );
    StepOutcome s1 {};
    const Status st1 = run_motor_step( backend, warm_snap, pool, elig_ptr, noisy, 0u, 0u,
                                       cfg.step_windows, explore_amp, st.tie_rng, s1 );
    if ( !st1.ok() )
    {
        return st1;
    }
    res.ion_drift_max = merge_ion_drift( res.ion_drift_max, s1.ion_drift_max, res.seizure_count );
    res.seizure_count += s1.seizure_count;
    if ( cfg.reward_schedule == RewardSchedule::PerStep )
    {
        apply_cell_reward_update( pool, ( s1.unit == target.u1 ) ? 1.0 : 0.0, st.step1_baseline, da_zero, gate_open );
    }
    StepOutcome s2 {};
    const Status st2 = run_motor_step( backend, warm_snap, pool, elig_ptr, noisy, 1u, s1.unit,
                                       cfg.step_windows, explore_amp, st.tie_rng, s2 );
    if ( !st2.ok() )
    {
        return st2;
    }
    res.ion_drift_max = merge_ion_drift( res.ion_drift_max, s2.ion_drift_max, res.seizure_count );
    res.seizure_count += s2.seizure_count;
    if ( cfg.reward_schedule == RewardSchedule::PerStep )
    {
        apply_cell_reward_update( pool, ( s2.unit == target.u2 ) ? 1.0 : 0.0, st.step2_baseline, da_zero, gate_open );
        return Status{};
    }
    const double pair_rew = ( ( s1.unit == target.u1 ) && ( s2.unit == target.u2 ) ) ? 1.0 : 0.0;
    apply_cell_reward_update( pool, pair_rew, st.pair_baseline, da_zero, gate_open );
    return Status{};
}

inline Status run_single_cell( const CellConfig& cfg, CellResult& out )
{
    CellResult res {};
    res.cfg = cfg;
    biocore::CpuNeonFp64Backend backend {};
    biocore::CpuRollbackState warm_snap {};
    const Status init_st = init_biocore_256( backend, warm_snap );
    if ( !init_st.ok() )
    {
        return init_st;
    }
    LocalSynapsePool pool {};
    init_local_synapse_pool( cfg.conn_type, cfg.density, cfg.plastic_fraction, cfg.seed, pool );
    res.weight_hash_before = hash_local_pool( pool );
    res.plastic_edge_count = pool.plastic_edge_count;
    res.total_edge_count = static_cast<uint32_t>( pool.edges.size() );
    std::array<uint64_t, kNumWords> templates {};
    for ( uint32_t w = 0u; w < kNumWords; ++w )
    {
        templates[w] = make_word_template_mask( w, cfg.seed );
    }
    const auto t_start = std::chrono::steady_clock::now();
    CellTrainState tst {};
    tst.train_rng = cfg.seed ^ 0x13579BDF2468ACE0uLL;
    tst.tie_rng = cfg.seed ^ 0xF0E1D2C3B4A59687uLL;
    const uint32_t mid_trial = std::max<uint32_t>( 1u, cfg.train_trials / 2u );
    for ( uint32_t tr = 0u; tr < cfg.train_trials; ++tr )
    {
        const Status tr_st = run_cell_training_trial( backend, warm_snap, cfg, templates, tr, pool, tst, res );
        if ( !tr_st.ok() )
        {
            return tr_st;
        }
        if ( ( tr + 1u ) == mid_trial )
        {
            const Status em = evaluate_cell( backend, warm_snap, pool, templates, cfg, 0x7777uLL, res.ckpt_mid );
            if ( !em.ok() )
            {
                return em;
            }
            res.ion_drift_max = merge_ion_drift( res.ion_drift_max, res.ckpt_mid.ion_drift_max, res.seizure_count );
            res.seizure_count += res.ckpt_mid.seizure_count;
        }
    }
    const Status ef = evaluate_cell( backend, warm_snap, pool, templates, cfg, 0x9999uLL, res.ckpt_final );
    if ( !ef.ok() )
    {
        return ef;
    }
    res.ion_drift_max = merge_ion_drift( res.ion_drift_max, res.ckpt_final.ion_drift_max, res.seizure_count );
    res.seizure_count += res.ckpt_final.seizure_count;
    res.weight_hash_after = hash_local_pool( pool );
    res.weights_changed = ( res.weight_hash_after != res.weight_hash_before );
    res.elapsed_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>( std::chrono::steady_clock::now() - t_start ).count() );
    res.executed = true;
    res.verdict = ( cfg.mode == RunMode::Lesson ) ? Verdict::Stage1Evaluated : Verdict::Control;
    out = res;
    return Status{};
}

inline Status run_stage1_sieve( const SieveRunConfig& cfg,
                                std::array<CellResult, 4>& s1_lesson,
                                std::array<CellResult, 4>& s1_shuffled )
{
    for ( std::size_t i = 0u; i < 4u; ++i )
    {
        CellConfig c {};
        c.conn_type = kAllConnTypes[i];
        if ( !is_testable_conn_type( c.conn_type ) )
        {
            continue;   // executed stays false: select_sieve_winner() skips it, stage 2 lists it as not tested
        }
        c.density = kDensityLow;
        c.plastic_fraction = is_local_plastic_type( c.conn_type ) ? cfg.plastic_fraction : 0.0;
        c.seed = kSeed1;
        c.train_trials = cfg.train_trials;
        c.eval_per_word = cfg.eval_per_word;
        c.step_windows = cfg.step_windows;
        c.noise_flips = cfg.noise_flips;
        c.mode = RunMode::Lesson;
        const Status sl = run_single_cell( c, s1_lesson[i] );
        if ( !sl.ok() )
        {
            return sl;
        }
        c.mode = RunMode::Shuffled;
        const Status ss = run_single_cell( c, s1_shuffled[i] );
        if ( !ss.ok() )
        {
            return ss;
        }
    }
    return Status{};
}

inline Status run_stage2_mode_group( const SieveRunConfig& cfg,
                                     const std::size_t conn_idx,
                                     const bool selected,
                                     const double dens,
                                     const double plastic_frac,
                                     const uint64_t seed,
                                     const RewardSchedule reward_schedule,
                                     const bool reuse_stage1,
                                     const std::array<CellResult, 4>& s1_lesson,
                                     const std::array<CellResult, 4>& s1_shuffled,
                                     std::vector<CellResult>& out_cells )
{
    std::array<CellResult, 4> mode_res {};
    for ( std::size_t m = 0u; m < 4u; ++m )
    {
        CellConfig cc {};
        cc.conn_type = kAllConnTypes[conn_idx];
        cc.density = dens;
        cc.plastic_fraction = is_local_plastic_type( cc.conn_type ) ? plastic_frac : 0.0;
        cc.seed = seed;
        cc.mode = kAllModes[m];
        cc.reward_schedule = reward_schedule;
        cc.train_trials = cfg.train_trials;
        cc.eval_per_word = cfg.eval_per_word;
        cc.step_windows = cfg.step_windows;
        cc.noise_flips = cfg.noise_flips;
        if ( reuse_stage1 && ( m <= 1u ) && is_testable_conn_type( cc.conn_type ) )
        {
            mode_res[m] = ( m == 0u ) ? s1_lesson[conn_idx] : s1_shuffled[conn_idx];
            continue;
        }
        if ( !selected )
        {
            mode_res[m].cfg = cc;
            mode_res[m].executed = false;
            mode_res[m].verdict = is_testable_conn_type( cc.conn_type ) ? Verdict::SkippedSieve
                                                                        : Verdict::NotTestedNoHiddenLearning;
            continue;
        }
        const Status st = run_single_cell( cc, mode_res[m] );
        if ( !st.ok() )
        {
            return st;
        }
    }
    if ( selected )
    {
        mode_res[0].verdict = classify_lesson_verdict(
            mode_res[0].ckpt_mid, mode_res[0].ckpt_final, mode_res[1].ckpt_final,
            mode_res[2].ckpt_final, mode_res[3].ckpt_final,
            mode_res[0].ion_drift_max, mode_res[0].seizure_count );
    }
    for ( const CellResult& cr : mode_res )
    {
        out_cells.push_back( cr );
    }
    return Status{};
}

inline Status run_stage2_conn_type( const SieveRunConfig& cfg,
                                    const std::size_t conn_idx,
                                    const std::array<CellResult, 4>& s1_lesson,
                                    const std::array<CellResult, 4>& s1_shuffled,
                                    SieveReport& rep )
{
    const ConnectionType ct = kAllConnTypes[conn_idx];
    const bool selected = rep.selection.valid &&
                          ( ( ct == ConnectionType::Bin1bFrozen ) || ( ct == rep.selection.winner ) );
    for ( const double dens : kAllDensities )
    {
        for ( const uint64_t seed : kAllSeeds )
        {
            const bool reuse = ( dens == kDensityLow ) && ( seed == kSeed1 );
            const Status gst = run_stage2_mode_group(
                cfg, conn_idx, selected, dens, cfg.plastic_fraction, seed, RewardSchedule::PerStep,
                reuse, s1_lesson, s1_shuffled, rep.cells );
            if ( !gst.ok() )
            {
                return gst;
            }
        }
    }
    return Status{};
}

inline Status run_stage2_sieve_grid( const SieveRunConfig& cfg,
                                     const std::array<CellResult, 4>& s1_lesson,
                                     const std::array<CellResult, 4>& s1_shuffled,
                                     SieveReport& rep )
{
    for ( std::size_t ci = 0u; ci < 4u; ++ci )
    {
        const Status gst = run_stage2_conn_type( cfg, ci, s1_lesson, s1_shuffled, rep );
        if ( !gst.ok() )
        {
            return gst;
        }
    }
    if ( cfg.include_full_plastic_ref && rep.selection.valid && is_local_plastic_type( rep.selection.winner ) )
    {
        const std::size_t wi = static_cast<std::size_t>( rep.selection.winner );
        const Status ref_st = run_stage2_mode_group(
            cfg, wi, true, kDensityLow, kPlasticFractionFull, kSeed1, RewardSchedule::PerStep,
            false, s1_lesson, s1_shuffled, rep.cells );
        if ( !ref_st.ok() )
        {
            return ref_st;
        }
    }
    if ( cfg.include_per_pair_ref && rep.selection.valid )
    {
        const std::size_t wi = static_cast<std::size_t>( rep.selection.winner );
        return run_stage2_mode_group(
            cfg, wi, true, kDensityLow, cfg.plastic_fraction, kSeed1, RewardSchedule::PerPair,
            false, s1_lesson, s1_shuffled, rep.cells );
    }
    return Status{};
}

inline Status check_single_cell_config( const SieveRunConfig& cfg )
{
    if ( !cfg.single_cell_mode )
    {
        return Status{};
    }
    if ( !is_testable_conn_type( cfg.single_conn_type ) )
    {
        return make_status( Errc::Failed, "connection type not testable: hidden learning is off" );
    }
    if ( std::find( kAllSeeds.cbegin(), kAllSeeds.cend(), cfg.single_seed ) != kAllSeeds.cend() )
    {
        return make_status( Errc::Failed, "experiment seeds are reserved for the sieve" );
    }
    return Status{};
}

// Runs the cells only when the given self-check has passed.
inline Status run_sieve_after_self_check( const SieveRunConfig& cfg, const SelfCheckResult& self_check, SieveReport& out )
{
    const Status cfg_st = check_single_cell_config( cfg );
    if ( !cfg_st.ok() )
    {
        return cfg_st;
    }
    SieveReport rep {};
    rep.self_check = self_check;
    if ( cfg.self_check_only || ( !rep.self_check.passed ) )
    {
        out = std::move( rep );
        return Status{};
    }
    if ( cfg.single_cell_mode )
    {
        CellConfig sc {};
        sc.conn_type = cfg.single_conn_type;
        sc.density = cfg.single_density;
        sc.plastic_fraction = is_local_plastic_type( sc.conn_type ) ? cfg.plastic_fraction : 0.0;
        sc.seed = cfg.single_seed;
        sc.mode = cfg.single_mode;
        sc.reward_schedule = cfg.single_reward_schedule;
        sc.train_trials = cfg.train_trials;
        sc.eval_per_word = cfg.eval_per_word;
        sc.step_windows = cfg.step_windows;
        sc.noise_flips = cfg.noise_flips;
        CellResult cr {};
        const Status cst = run_single_cell( sc, cr );
        if ( !cst.ok() )
        {
            return cst;
        }
        rep.cells.push_back( cr );
        out = std::move( rep );
        return Status{};
    }
    std::array<CellResult, 4> s1_lesson {};
    std::array<CellResult, 4> s1_shuffled {};
    const Status s1_st = run_stage1_sieve( cfg, s1_lesson, s1_shuffled );
    if ( !s1_st.ok() )
    {
        return s1_st;
    }
    rep.selection = select_sieve_winner( s1_lesson, s1_shuffled );
    const Status s2_st = run_stage2_sieve_grid( cfg, s1_lesson, s1_shuffled, rep );
    if ( !s2_st.ok() )
    {
        return s2_st;
    }
    out = std::move( rep );
    return Status{};
}

inline Status run_sieve_experiment( const SieveRunConfig& cfg, SieveReport& out )
{
    const Status cfg_st = check_single_cell_config( cfg );
    if ( !cfg_st.ok() )
    {
        return cfg_st;
    }
    const uint32_t sc_eval = std::max<uint32_t>( cfg.eval_per_word, 25u );
    SelfCheckResult self_check {};
    const Status sc_st = run_positive_negative_self_check(
        sc_eval, cfg.step_windows, cfg.noise_flips, kLearnabilityNumSeeds, self_check );
    if ( !sc_st.ok() )
    {
        return sc_st;
    }
    return run_sieve_after_self_check( cfg, self_check, out );
}

inline void write_cell_json( std::ostream& os, const CellResult& c )
{
    os << R"(    {"conn_type":")" << conn_type_name( c.cfg.conn_type )
       << R"(","density":)" << c.cfg.density
       << R"(,"plastic_fraction":)" << c.cfg.plastic_fraction
       << R"(,"plastic_edges":)" << c.plastic_edge_count
       << R"(,"total_edges":)" << c.total_edge_count
       << R"(,"seed":"0x)" << std::hex << c.cfg.seed << std::dec << '"'
       << R"(,"mode":")" << run_mode_name( c.cfg.mode ) << '"'
       << R"(,"reward_schedule":")" << reward_schedule_name( c.cfg.reward_schedule ) << '"'
       << R"(,"reward_hint_level":")" << reward_hint_level_name( c.cfg.reward_schedule ) << '"'
       << R"(,"executed":)" << ( c.executed ? "true" : "false" )
       << R"(,"exact_pair_acc":)" << c.ckpt_final.exact_pair_acc.mean
       << R"(,"exact_ci95_low":)" << c.ckpt_final.exact_pair_acc.low
       << R"(,"exact_ci95_high":)" << c.ckpt_final.exact_pair_acc.high
       << R"(,"step1_acc":)" << c.ckpt_final.step1_acc.mean
       << R"(,"step2_acc":)" << c.ckpt_final.step2_acc.mean
       << R"(,"step2_given_step1_acc":)" << c.ckpt_final.step2_given_step1_acc.mean
       << R"(,"entropy_bits":)" << c.ckpt_final.entropy_bits
       << R"(,"sensory_spikes":)" << c.ckpt_final.sensory_spikes
       << R"(,"hidden_spikes":)" << c.ckpt_final.hidden_spikes
       << R"(,"motor_spikes":)" << c.ckpt_final.motor_spikes
       << R"(,"tie_rate":)" << c.ckpt_final.tie_rate
       << R"(,"weights_changed":)" << ( c.weights_changed ? "true" : "false" )
       << R"(,"ion_drift_max":)" << std::scientific << c.ion_drift_max << std::fixed
       << R"(,"seizures":)" << c.seizure_count
       << R"(,"word_acc":[)" << c.ckpt_final.word_acc[0] << ',' << c.ckpt_final.word_acc[1] << ','
       << c.ckpt_final.word_acc[2] << ',' << c.ckpt_final.word_acc[3] << ']'
       << R"(,"elapsed_ms":)" << c.elapsed_ms
       << R"(,"verdict":")" << verdict_name( c.verdict ) << R"("})";
}

inline void write_per_seed_comparisons_json( std::ostream& os, const std::vector<CellResult>& cells )
{
    os << R"(  "per_seed_comparisons": [)" << '\n';
    bool first = true;
    for ( const CellResult& les : cells )
    {
        if ( ( !les.executed ) || ( les.cfg.mode != RunMode::Lesson ) )
        {
            continue;
        }
        for ( const CellResult& shf : cells )
        {
            const bool match = shf.executed && ( shf.cfg.mode == RunMode::Shuffled ) &&
                               ( shf.cfg.conn_type == les.cfg.conn_type ) &&
                               ( shf.cfg.reward_schedule == les.cfg.reward_schedule ) &&
                               ( shf.cfg.seed == les.cfg.seed ) &&
                               ( std::fabs( shf.cfg.density - les.cfg.density ) < 1e-12 ) &&
                               ( std::fabs( shf.cfg.plastic_fraction - les.cfg.plastic_fraction ) < 1e-12 );
            if ( !match )
            {
                continue;
            }
            if ( !first )
            {
                os << ",\n";
            }
            first = false;
            os << R"(    {"conn_type":")" << conn_type_name( les.cfg.conn_type )
               << R"(","reward_schedule":")" << reward_schedule_name( les.cfg.reward_schedule )
               << R"(","density":)" << les.cfg.density
               << R"(,"plastic_fraction":)" << les.cfg.plastic_fraction
               << R"(,"seed":"0x)" << std::hex << les.cfg.seed << std::dec << '"'
               << R"(,"lesson_exact":)" << les.ckpt_final.exact_pair_acc.mean
               << R"(,"shuffled_exact":)" << shf.ckpt_final.exact_pair_acc.mean
               << R"(,"margin":)" << ( les.ckpt_final.exact_pair_acc.mean - shf.ckpt_final.exact_pair_acc.mean )
               << R"(,"lesson_ci95_low":)" << les.ckpt_final.exact_pair_acc.low
               << R"(,"shuffled_ci95_high":)" << shf.ckpt_final.exact_pair_acc.high
               << R"(,"lesson_verdict":")" << verdict_name( les.verdict ) << R"("})";
            break;
        }
    }
    os << "\n  ],\n";
}

inline void write_report_json( std::ostream& os, const SieveReport& rep )
{
    os << std::fixed << std::setprecision( 6 );
    os << "{\n";
    os << R"(  "experiment": "PR-SPEECH-00a",)" << '\n';
    os << R"(  "words": [[0,1],[0,3],[2,1],[2,3]],)" << '\n';
    os << R"(  "baselines": {"random_16": )" << kBaselineRandom16
       << R"(, "word_set_4": )" << kBaselineWordSet4
       << R"(, "one_step_2": )" << kBaselineOneStep2 << "},\n";
    os << R"(  "pass_ci_low_min": )" << kPassCiLowMin << ",\n";
    os << R"(  "max_valid_tie_rate": )" << kMaxValidTieRate << ",\n";
    os << R"(  "max_valid_untrained_tie_rate": )" << kMaxValidUntrainedTieRate << ",\n";
    os << R"(  "hidden_learning": )" << ( kHiddenLearningEnabled ? "true" : "false" ) << ",\n";
    os << R"(  "types_not_tested": [)" << ( kHiddenLearningEnabled ? "" : R"("int4_plastic", "int16_delta")" ) << "],\n";
    os << R"json(  "reward_policy": "per_step (stronger per-step hint, primary) + per_pair (reference)",)json" << '\n';
    os << R"(  "self_check": {"passed": )" << ( rep.self_check.passed ? "true" : "false" )
       << R"(, "positive_exact": )" << rep.self_check.positive.exact_pair_acc.mean
       << R"(, "positive_tie_rate": )" << rep.self_check.positive.tie_rate
       << R"(, "positive_hidden_spikes": )" << rep.self_check.positive.hidden_spikes
       << R"(, "positive_motor_spikes": )" << rep.self_check.positive.motor_spikes
       << R"(, "positive_verdict": ")" << verdict_name( rep.self_check.positive_verdict ) << '"'
       << R"(, "negative_exact": )" << rep.self_check.negative.exact_pair_acc.mean
       << R"(, "negative_tie_rate": )" << rep.self_check.negative.tie_rate
       << R"(, "negative_verdict": ")" << verdict_name( rep.self_check.negative_verdict ) << '"'
       << R"(, "learnability_exact": )" << rep.self_check.learnability.exact_pair_acc.mean
       << R"(, "learnability_tie_rate": )" << rep.self_check.learnability.tie_rate
       << R"(, "learnability_motor_spikes": )" << rep.self_check.learnability.motor_spikes
       << R"(, "learnability_weights_changed": )" << ( rep.self_check.learnability_weights_changed ? "true" : "false" )
       << R"(, "learnability_seeds_passed": )" << rep.self_check.learnability_seeds_passed
       << R"(, "learnability_seed_acc": [)" << rep.self_check.learnability_seed_acc[0] << ','
       << rep.self_check.learnability_seed_acc[1] << ',' << rep.self_check.learnability_seed_acc[2] << ']'
       << R"(, "learnability_word_acc_min": )" << rep.self_check.learnability_word_acc_min
       << R"(, "learnability_verdict": ")" << verdict_name( rep.self_check.learnability_verdict ) << R"("},)" << '\n';
    os << R"(  "sieve_winner": ")" << conn_type_name( rep.selection.winner ) << R"(",)" << '\n';
    os << R"(  "sieve_winner_margin": )" << rep.selection.winner_margin << ",\n";
    write_per_seed_comparisons_json( os, rep.cells );
    os << R"(  "cells": [)" << '\n';
    for ( std::size_t i = 0u; i < rep.cells.size(); ++i )
    {
        write_cell_json( os, rep.cells[i] );
        if ( ( i + 1u ) < rep.cells.size() )
        {
            os << ",";
        }
        os << "\n";
    }
    os << "  ]\n";
    os << "}\n";
}

}  // namespace speech_00a
