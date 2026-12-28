// SPDX-License-Identifier: MIT
// tools/speech_00a_exp_a_lib.hpp
// Experiment A Redesign v2 (Variant 1 + Entry 111 Section G + Entry 116 Section B):
//   1. Bit-budget: int16_delta = 4 + 16 = 20 bits/synapse -> 93% 1-bit + 7% int16_delta = 2.33 b/syn.
//   2. Track A1: single primary comparison (bin1b_frozen vs int4_frozen at density=0.10, 8000 trials,
//      12 disjoint paired seeds, 10,000-rep SplitMix64 paired median bootstrap 95% CI, win iff
//      median_diff >= +0.03 AND ci95_low > 0.0). Median fp_ref outside [0.65, 0.90] -> INCONCLUSIVE.
//   3. Neutral difficulty calibration on kDevSeeds ONLY using fp_ref_frozen ONLY.
//   4. Biophysical safety (ion drift, seizures, zero spikes) cancels outcome for ANY format;
//      tie_rate cancels outcome ONLY for the fp reference format (informational for quantized formats).
//   5. Grounded int4 readout scale: p50/p99/max |w| of trained fp64_plastic on dev seeds; frozen
//      kReadoutInt4ScaleMax shared by int4 and int16_delta base; identical [-3, +3] clip for all formats.
//   6. Track A2: honest rehearsed retention metric (old_word_acc_p2_rehearsed) + informational
//      no-rehearsal probe (new words only in Phase 2). Single binary rule (INT4 vs INT16_DELTA) or INCONCLUSIVE.
//   7. Protocol lock (protocol_ok): any deviation from frozen constants suppresses verdict (verdict=null).
//   8. Analytical int4_det viability uses actual active hidden count (mean_active_hidden_per_step) & scale_max.
//   9. Single-seed execution + deterministic JSON aggregation verifying all 12 seeds exactly once.
//  10. Explicit scope boundary: plasticity_scope = "readout_layer_only_input_hidden_frozen".

#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "speech_00a_probe_lib.hpp"

namespace speech_00a
{

// --- Bit-budget arithmetic (Entry 111 §G #1) ---
inline constexpr double kBitsPerSynBin1b = 1.0;
inline constexpr double kBitsPerSynInt4 = 4.0;
inline constexpr double kBitsPerSynInt16DeltaOnly = 16.0;
inline constexpr double kBitsPerSynInt16DeltaTotal = kBitsPerSynInt4 + kBitsPerSynInt16DeltaOnly;

inline constexpr double hybrid_bits_per_synapse( const double plastic_bits, const double plastic_fraction ) noexcept
{
    return ( ( 1.0 - plastic_fraction ) * kBitsPerSynBin1b ) + ( plastic_fraction * plastic_bits );
}

inline constexpr double kHybridBitsInt4 = hybrid_bits_per_synapse( kBitsPerSynInt4, kPlasticFractionHybrid );
inline constexpr double kHybridBitsInt16Delta =
    hybrid_bits_per_synapse( kBitsPerSynInt16DeltaTotal, kPlasticFractionHybrid );

// --- Explicit scope boundary (Entry 111 §G #8) ---
inline constexpr const char* kPlasticityScope = "readout_layer_only_input_hidden_frozen";

// --- Pre-registered Track A1 / A2 thresholds & bootstrap parameters ---
inline constexpr double kTrackA1PrimaryDensity = kDensityLow;
inline constexpr uint32_t kTrackA1PrimaryTrials = kDefaultTrainTrials;
inline constexpr uint32_t kTrackA1WinEvalPerWord = 100u;
inline constexpr double kTrackA1WinMinMedianDiff = 0.03;
inline constexpr double kTrackA1WinMinCiLow = 0.0;
inline constexpr double kTrackA1CalibLow = 0.65;
inline constexpr double kTrackA1CalibHigh = 0.90;
inline constexpr double kTrackA1CalibTarget = 0.775;

inline constexpr double kTrackA2DecisionCiLowMin = -0.02;
inline constexpr double kTrackA2Fp64MinOverallAcc = 0.60;
inline constexpr double kTrackA2Fp64MinRetentionAcc = 0.50;
// Frozen int4 readout scale max (Entry 118 §V.2: mean p99 |w| of trained fp64_plastic on kDevSeeds
// under frozen A2 conditions 8/3/64, 4+4 words, 4000+4000 = 1.944448; shared by int4 and int16_delta base).
// Weight clipping range [-kWeightMax, +kWeightMax] remains identical across all formats.
inline constexpr double kReadoutInt4ScaleMax = 1.944448;
inline constexpr double kReadoutInt4Step = kReadoutInt4ScaleMax / kInt4Scale;
inline constexpr int32_t kReadoutInt4MaxQ = 7;
inline constexpr int32_t kReadoutDeltaQ88Max = 1536;

inline constexpr uint32_t kBootstrapReps = 10000u;
inline constexpr uint64_t kBootstrapSeedA1 = 0xA1B00757A9000001uLL;
inline constexpr uint64_t kBootstrapSeedA2Overall = 0xA2B00757A9000001uLL;
inline constexpr uint64_t kBootstrapSeedA2Retention = 0xA2B00757A9000002uLL;

// Frozen Track A1 difficulty constants (Entry 118 §A/§V.1: 8 words, 3 noise flips, 64 active hidden).
inline constexpr uint32_t kTrackA1CalibratedNumWords = 8u;
inline constexpr uint32_t kTrackA1CalibratedNoiseFlips = 3u;
inline constexpr uint16_t kTrackA1CalibratedActiveHidden = 64u;

// Frozen Track A2 difficulty constants (Entry 118 §V.1/§V.3: 8 words, 4 phase-1 words, 3 noise flips,
// 64 active hidden, 4000+4000 trials; fp64 dev mean overall=0.7450 >= 0.70, old_rehearsed=0.7900 >= 0.60).
inline constexpr uint32_t kTrackA2CalibratedNumWords = 8u;
inline constexpr uint32_t kTrackA2DefaultPhase1Words = 4u;
inline constexpr uint32_t kTrackA2CalibratedNoiseFlips = 3u;
inline constexpr uint16_t kTrackA2CalibratedActiveHidden = 64u;
inline constexpr uint32_t kTrackA2DefaultPhase1Trials = 4000u;
inline constexpr uint32_t kTrackA2DefaultPhase2Trials = 4000u;

// Disjoint SHA-256-derived experiment seeds:
inline constexpr uint32_t kTrackA1NumSeeds = 12u;
inline constexpr std::array<uint64_t, kTrackA1NumSeeds> kTrackA1Seeds { {
    0xF0A57CAEEF21F758uLL,
    0x302B09AEDABEF461uLL,
    0xB258FC053ECD2EA3uLL,
    0xA39EEEA378B7F22AuLL,
    0x1A34E8B7C5B1150BuLL,
    0x495AAB39FACF5008uLL,
    0x29A135271C54A6E3uLL,
    0xF4A0D7790F1F1E3BuLL,
    0x553417C8D3433C05uLL,
    0xE40746A12083E0F3uLL,
    0x2EB22D1381C9D651uLL,
    0x5856C3D1D1CF8FD0uLL,
} };

inline constexpr uint32_t kTrackA2NumSeeds = 12u;
inline constexpr std::array<uint64_t, kTrackA2NumSeeds> kTrackA2Seeds { {
    0x65811ED6E94EFF79uLL,
    0xE6564BF1FC0A119AuLL,
    0x43854C4647D40213uLL,
    0x6A27AC05E4C47CA7uLL,
    0xD755BFD307269FACuLL,
    0xAC2F7A13FC3BE7E0uLL,
    0xD113FD5061496CB6uLL,
    0xBD09BAC7F9B55B1CuLL,
    0xFF4F28F49BC97990uLL,
    0xF3FD16C108D728B6uLL,
    0x193B9931FAFD5806uLL,
    0x1773B76061B29944uLL,
} };

inline bool is_reserved_experiment_seed( const uint64_t seed ) noexcept
{
    if ( std::find( kAllSeeds.cbegin(), kAllSeeds.cend(), seed ) != kAllSeeds.cend() )
    {
        return true;
    }
    if ( std::find( kTrackA1Seeds.cbegin(), kTrackA1Seeds.cend(), seed ) != kTrackA1Seeds.cend() )
    {
        return true;
    }
    return std::find( kTrackA2Seeds.cbegin(), kTrackA2Seeds.cend(), seed ) != kTrackA2Seeds.cend();
}

inline bool all_exp_a_seeds_disjoint()
{
    std::vector<uint64_t> all {};
    all.insert( all.end(), kAllSeeds.cbegin(), kAllSeeds.cend() );
    all.insert( all.end(), kDevSeeds.cbegin(), kDevSeeds.cend() );
    all.insert( all.end(), kLearnabilitySeeds.cbegin(), kLearnabilitySeeds.cend() );
    all.insert( all.end(), kTrackA1Seeds.cbegin(), kTrackA1Seeds.cend() );
    all.insert( all.end(), kTrackA2Seeds.cbegin(), kTrackA2Seeds.cend() );
    std::sort( all.begin(), all.end() );
    return std::adjacent_find( all.cbegin(), all.cend() ) == all.cend();
}

template <std::size_t N>
inline bool seeds_match_exact_set( const std::vector<uint64_t>& actual, const std::array<uint64_t, N>& expected )
{
    if ( actual.size() != N )
    {
        return false;
    }
    std::vector<uint64_t> a = actual;
    std::vector<uint64_t> b( expected.cbegin(), expected.cend() );
    std::sort( a.begin(), a.end() );
    std::sort( b.begin(), b.end() );
    return a == b;
}

inline constexpr std::array<WordTarget, kNumOrderedPairs> kOrderedPairCatalog { {
    { 0u, 1u }, { 0u, 3u }, { 2u, 1u }, { 2u, 3u },
    { 1u, 0u }, { 1u, 2u }, { 3u, 0u }, { 3u, 2u },
    { 0u, 0u }, { 0u, 2u }, { 2u, 0u }, { 2u, 2u },
    { 1u, 1u }, { 1u, 3u }, { 3u, 1u }, { 3u, 3u },
} };

inline std::vector<WordTarget> make_exp_a_words( const uint32_t num_words )
{
    const uint32_t n = std::clamp( num_words, 1u, kNumOrderedPairs );
    return std::vector<WordTarget>( kOrderedPairCatalog.cbegin(), kOrderedPairCatalog.cbegin() + n );
}

inline std::vector<uint64_t> make_exp_a_templates( const uint32_t num_words, const uint64_t seed )
{
    const uint32_t n = std::clamp( num_words, 1u, kNumOrderedPairs );
    std::vector<uint64_t> out( n, 0uLL );
    for ( uint32_t w = 0u; w < n; ++w )
    {
        out[w] = make_word_template_mask( w, seed );
    }
    return out;
}

// --- Deterministic Paired Median Bootstrap 95% CI ---
struct PairedBootstrapCi
{
    double median_diff = 0.0;
    double mean_diff = 0.0;
    double ci95_low = 0.0;
    double ci95_high = 0.0;
    uint32_t n_pairs = 0u;
    uint32_t reps = 0u;
};

inline double compute_median_sorted( const std::vector<double>& sorted ) noexcept
{
    if ( sorted.empty() )
    {
        return 0.0;
    }
    const std::size_t n = sorted.size();
    if ( ( n % 2u ) == 1u )
    {
        return sorted[n / 2u];
    }
    return 0.5 * ( sorted[( n / 2u ) - 1u] + sorted[n / 2u] );
}

inline double compute_median_unsorted( std::vector<double> vals )
{
    if ( vals.empty() )
    {
        return 0.0;
    }
    std::sort( vals.begin(), vals.end() );
    return compute_median_sorted( vals );
}

inline double compute_percentile_sorted( const std::vector<double>& sorted, const double frac ) noexcept
{
    if ( sorted.empty() )
    {
        return 0.0;
    }
    const double clamped = std::clamp( frac, 0.0, 1.0 );
    const std::size_t idx =
        static_cast<std::size_t>( std::llround( clamped * static_cast<double>( sorted.size() - 1u ) ) );
    return sorted[std::min( idx, sorted.size() - 1u )];
}

inline PairedBootstrapCi compute_paired_median_bootstrap_ci95( const std::vector<double>& diffs,
                                                               const uint64_t rng_seed,
                                                               const uint32_t reps = kBootstrapReps )
{
    PairedBootstrapCi out {};
    out.n_pairs = static_cast<uint32_t>( diffs.size() );
    out.reps = reps;
    if ( diffs.empty() || ( reps == 0u ) )
    {
        return out;
    }
    double sum = 0.0;
    for ( const double d : diffs )
    {
        sum += d;
    }
    out.mean_diff = sum / static_cast<double>( diffs.size() );
    out.median_diff = compute_median_unsorted( diffs );
    std::vector<double> boot_medians( reps, 0.0 );
    std::vector<double> sample( diffs.size(), 0.0 );
    uint64_t rng = rng_seed;
    const std::size_t n = diffs.size();
    for ( uint32_t r = 0u; r < reps; ++r )
    {
        for ( std::size_t i = 0u; i < n; ++i )
        {
            sample[i] = diffs[static_cast<std::size_t>( splitmix64_next( rng ) % n )];
        }
        std::sort( sample.begin(), sample.end() );
        boot_medians[r] = compute_median_sorted( sample );
    }
    std::sort( boot_medians.begin(), boot_medians.end() );
    const std::size_t idx_lo = static_cast<std::size_t>( std::floor( 0.025 * static_cast<double>( reps - 1u ) ) );
    const std::size_t idx_hi = static_cast<std::size_t>( std::ceil( 0.975 * static_cast<double>( reps - 1u ) ) );
    out.ci95_low = boot_medians[std::min( idx_lo, boot_medians.size() - 1u )];
    out.ci95_high = boot_medians[std::min( idx_hi, boot_medians.size() - 1u )];
    return out;
}

// --- Enums & Analysis Structs ---
enum class TrackA1Format : uint8_t
{
    Bin1bFrozen = 0u,
    Int4Frozen = 1u,
    FpRefFrozen = 2u
};

inline const char* track_a1_format_name( const TrackA1Format f ) noexcept
{
    switch ( f )
    {
        case TrackA1Format::Bin1bFrozen:
            return "bin1b_frozen";
        case TrackA1Format::Int4Frozen:
            return "int4_frozen";
        case TrackA1Format::FpRefFrozen:
            return "fp_ref_frozen";
    }
    return "unknown";
}

enum class TrackA1Verdict : uint8_t
{
    Invalid = 0u,
    Int4Wins = 1u,
    Bin1bSufficient = 2u,
    Inconclusive = 3u
};

inline const char* track_a1_verdict_name( const TrackA1Verdict v ) noexcept
{
    switch ( v )
    {
        case TrackA1Verdict::Invalid:
            return "INVALID";
        case TrackA1Verdict::Int4Wins:
            return "INT4_WINS";
        case TrackA1Verdict::Bin1bSufficient:
            return "BIN1B_SUFFICIENT";
        case TrackA1Verdict::Inconclusive:
            return "INCONCLUSIVE";
    }
    return "UNKNOWN";
}

enum class ReadoutPlasticity : uint8_t
{
    Fp64Plastic = 0u,
    Int4PlasticDet = 1u,
    Int4PlasticStoch = 2u,
    Int16DeltaPlastic = 3u
};

// Frozen int4 rounding variant (Entry 118 §V.4 dev selection at scale=1.944448: stoch 0.3925 vs det 0.0431).
inline constexpr ReadoutPlasticity kTrackA2SelectedInt4Variant = ReadoutPlasticity::Int4PlasticStoch;

inline const char* readout_plasticity_name( const ReadoutPlasticity p ) noexcept
{
    switch ( p )
    {
        case ReadoutPlasticity::Fp64Plastic:
            return "fp64_plastic";
        case ReadoutPlasticity::Int4PlasticDet:
            return "int4_plastic_det";
        case ReadoutPlasticity::Int4PlasticStoch:
            return "int4_plastic_stoch";
        case ReadoutPlasticity::Int16DeltaPlastic:
            return "int16_delta_plastic";
    }
    return "unknown";
}

enum class TrackA2Verdict : uint8_t
{
    Inconclusive = 0u,
    Int4 = 1u,
    Int16Delta = 2u
};

inline const char* track_a2_verdict_name( const TrackA2Verdict v ) noexcept
{
    switch ( v )
    {
        case TrackA2Verdict::Inconclusive:
            return "INCONCLUSIVE";
        case TrackA2Verdict::Int4:
            return "INT4";
        case TrackA2Verdict::Int16Delta:
            return "INT16_DELTA";
    }
    return "UNKNOWN";
}

// --- Entry 116 §B #3: Readout |w| distribution statistics (for p99 int4 scale selection) ---
struct ReadoutWeightStats
{
    double p50 = 0.0;
    double p99 = 0.0;
    double max_abs = 0.0;
    uint32_t nonzero_count = 0u;
    uint32_t total_count = 0u;
};

inline ReadoutWeightStats compute_readout_weight_stats( const std::vector<double>& readout_w,
                                                        const uint16_t active_hidden )
{
    ReadoutWeightStats out {};
    const uint16_t h_limit = std::min( active_hidden, kHiddenCount );
    const std::size_t limit = std::min( readout_w.size(), static_cast<std::size_t>( h_limit ) * kMotorGroups );
    if ( limit == 0u )
    {
        return out;
    }
    std::vector<double> abs_w;
    abs_w.reserve( limit );
    for ( std::size_t i = 0u; i < limit; ++i )
    {
        const double a = std::fabs( readout_w[i] );
        abs_w.push_back( a );
        if ( a > 1e-12 )
        {
            ++out.nonzero_count;
        }
    }
    std::sort( abs_w.begin(), abs_w.end() );
    out.total_count = static_cast<uint32_t>( limit );
    out.p50 = compute_percentile_sorted( abs_w, 0.50 );
    out.p99 = compute_percentile_sorted( abs_w, 0.99 );
    out.max_abs = abs_w.back();
    return out;
}

inline double select_int4_scale_from_p99( const double fp64_p99 ) noexcept
{
    return std::clamp( std::isfinite( fp64_p99 ) ? fp64_p99 : kReadoutInt4ScaleMax, kReadoutInitScale, kWeightMax );
}

// --- Entry 116 §B #6: Analytical int4_det single-step viability on actual active hidden neurons ---
struct Int4DetStepAnalysis
{
    uint32_t active_hidden_fired = 0u;
    double scale_max = kReadoutInt4ScaleMax;
    double step_int4 = kReadoutInt4Step;
    double half_step_int4 = 0.5 * kReadoutInt4Step;
    double max_single_step_dw = 0.0;
    double ratio_to_half_step = 0.0;
    uint32_t dead_threshold_active = 0u;
    bool det_is_dead = true;
};

inline Int4DetStepAnalysis analyze_int4_det_step_viability( const uint32_t active_hidden_fired,
                                                            const double scale_max = kReadoutInt4ScaleMax ) noexcept
{
    Int4DetStepAnalysis out {};
    out.active_hidden_fired = std::max( 1u, active_hidden_fired );
    out.scale_max = std::clamp( scale_max, kReadoutInitScale, kWeightMax );
    out.step_int4 = out.scale_max / kInt4Scale;
    out.half_step_int4 = 0.5 * out.step_int4;
    // Learning rule divides by actual firing hidden neurons: max |dw_chosen| = 0.80 * 1.0 * 0.75 / active = 0.60 / active.
    constexpr double max_numerator = kDaLearnRate * 0.75;
    out.max_single_step_dw = max_numerator / static_cast<double>( out.active_hidden_fired );
    out.ratio_to_half_step = out.max_single_step_dw / out.half_step_int4;
    out.dead_threshold_active = static_cast<uint32_t>( std::floor( max_numerator / out.half_step_int4 ) ) + 1u;
    out.det_is_dead = ( out.max_single_step_dw < out.half_step_int4 );
    return out;
}

// --- Paired Pool Initialization (Track A1 / A2) ---
inline void init_paired_track_a1_pool( const TrackA1Format fmt,
                                       const double density,
                                       const uint16_t active_hidden,
                                       const uint64_t seed,
                                       LocalSynapsePool& out )
{
    const uint16_t h_limit = std::clamp<uint16_t>( active_hidden, 1u, kHiddenCount );
    out.conn_type = ( fmt == TrackA1Format::Bin1bFrozen ) ? ConnectionType::Bin1bFrozen : ConnectionType::Int4Frozen;
    out.density = density;
    out.plastic_fraction = 0.0;
    out.plastic_edge_count = 0u;
    out.use_fp_weight = ( fmt == TrackA1Format::FpRefFrozen );
    out.active_hidden = h_limit;
    out.edges.clear();
    uint64_t rng = seed ^ 0xA5A5A5A55A5A5A5AuLL;
    const uint32_t fanout = std::max( 1u, static_cast<uint32_t>( std::lround( density * kPoolNeurons ) ) );
    const uint16_t input_span = static_cast<uint16_t>( kSensoryCount + kStepCtxCount );
    out.edges.reserve( static_cast<std::size_t>( h_limit ) * fanout );
    for ( uint16_t h = 0u; h < h_limit; ++h )
    {
        const uint16_t post = static_cast<uint16_t>( kHiddenBegin + h );
        for ( uint32_t k = 0u; k < fanout; ++k )
        {
            const uint16_t pre = static_cast<uint16_t>( splitmix64_next( rng ) % input_span );
            const double raw_fp = ( static_cast<double>( splitmix64_next( rng ) % 20001uLL ) / 10000.0 ) - 1.0;
            const int32_t q4 = std::clamp<int32_t>( static_cast<int32_t>( std::llround( raw_fp * kInt4Scale ) ), -7, 7 );
            LocalEdge e {};
            e.pre = pre;
            e.post = post;
            e.fp_weight = raw_fp;
            e.base_q = ( fmt == TrackA1Format::Bin1bFrozen ) ? ( ( raw_fp >= 0.0 ) ? 1 : -1 )
                                                             : static_cast<int8_t>( q4 );
            out.edges.push_back( e );
        }
    }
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

// --- Quantized Readout State for Track A2 (shared scale_max for int4 and int16_delta base) ---
struct QuantizedReadoutState
{
    ReadoutPlasticity mode = ReadoutPlasticity::Fp64Plastic;
    double scale_max = kReadoutInt4ScaleMax;
    double int4_step = kReadoutInt4Step;
    std::vector<int8_t> base_q {};
    std::vector<int16_t> delta_q88 {};
    uint64_t quant_rng = 0uLL;
};

inline void init_quantized_readout_state( const ReadoutPlasticity mode,
                                          const uint64_t seed,
                                          LocalSynapsePool& pool,
                                          QuantizedReadoutState& out,
                                          const double scale_max = kReadoutInt4ScaleMax )
{
    out.mode = mode;
    out.scale_max = std::clamp( scale_max, kReadoutInitScale, kWeightMax );
    out.int4_step = out.scale_max / kInt4Scale;
    out.quant_rng = seed ^ 0x510CA571C000A2uLL;
    const std::size_t n = pool.readout_w.size();
    out.base_q.assign( n, 0 );
    out.delta_q88.assign( n, 0 );
    for ( std::size_t i = 0u; i < n; ++i )
    {
        const int32_t q4 = std::clamp<int32_t>(
            static_cast<int32_t>( std::llround( pool.readout_w[i] / out.int4_step ) ),
            -kReadoutInt4MaxQ, kReadoutInt4MaxQ );
        out.base_q[i] = static_cast<int8_t>( q4 );
        switch ( mode )
        {
            case ReadoutPlasticity::Int4PlasticDet:
            case ReadoutPlasticity::Int4PlasticStoch:
                pool.readout_w[i] = std::clamp( static_cast<double>( q4 ) * out.int4_step, kWeightMin, kWeightMax );
                break;
            case ReadoutPlasticity::Int16DeltaPlastic:
            {
                const double base_w = static_cast<double>( q4 ) * out.int4_step;
                const int32_t dq = std::clamp<int32_t>(
                    static_cast<int32_t>( std::llround( ( pool.readout_w[i] - base_w ) * kQ88Scale ) ),
                    -kReadoutDeltaQ88Max, kReadoutDeltaQ88Max );
                out.delta_q88[i] = static_cast<int16_t>( dq );
                pool.readout_w[i] =
                    std::clamp( base_w + ( static_cast<double>( dq ) / kQ88Scale ), kWeightMin, kWeightMax );
                break;
            }
            case ReadoutPlasticity::Fp64Plastic:
            default:
                break;
        }
    }
}

inline void apply_quantized_readout_da_stdp( LocalSynapsePool& pool,
                                             QuantizedReadoutState& qstate,
                                             const double da_delta,
                                             const bool gate_open ) noexcept
{
    if ( !gate_open )
    {
        return;
    }
    if ( da_delta == 0.0 )
    {
        std::fill( pool.readout_elig.begin(), pool.readout_elig.end(), 0.0 );
        std::fill( pool.readout_elig_success.begin(), pool.readout_elig_success.end(), 0.0 );
        return;
    }
    const double step = kDaLearnRate * da_delta;
    const std::vector<double>& elig = ( da_delta > 0.0 ) ? pool.readout_elig_success : pool.readout_elig;
    for ( std::size_t i = 0u; i < pool.readout_w.size(); ++i )
    {
        const double dw = step * elig[i];
        if ( dw == 0.0 )
        {
            continue;
        }
        // Identical [-kWeightMax, +kWeightMax] weight clip for all formats.
        const double target = std::clamp( pool.readout_w[i] + dw, kWeightMin, kWeightMax );
        switch ( qstate.mode )
        {
            case ReadoutPlasticity::Fp64Plastic:
                pool.readout_w[i] = target;
                break;
            case ReadoutPlasticity::Int4PlasticDet:
            {
                const int32_t q4 = std::clamp<int32_t>(
                    static_cast<int32_t>( std::llround( target / qstate.int4_step ) ),
                    -kReadoutInt4MaxQ, kReadoutInt4MaxQ );
                qstate.base_q[i] = static_cast<int8_t>( q4 );
                pool.readout_w[i] = std::clamp( static_cast<double>( q4 ) * qstate.int4_step, kWeightMin, kWeightMax );
                break;
            }
            case ReadoutPlasticity::Int4PlasticStoch:
            {
                const double scaled = target / qstate.int4_step;
                const double floored = std::floor( scaled );
                const double frac = scaled - floored;
                const double u =
                    static_cast<double>( splitmix64_next( qstate.quant_rng ) & 0xFFFFFFFFuLL ) / 4294967296.0;
                const int32_t q4 = std::clamp<int32_t>(
                    static_cast<int32_t>( floored ) + ( ( u < frac ) ? 1 : 0 ),
                    -kReadoutInt4MaxQ, kReadoutInt4MaxQ );
                qstate.base_q[i] = static_cast<int8_t>( q4 );
                pool.readout_w[i] = std::clamp( static_cast<double>( q4 ) * qstate.int4_step, kWeightMin, kWeightMax );
                break;
            }
            case ReadoutPlasticity::Int16DeltaPlastic:
            {
                const double base_w = static_cast<double>( qstate.base_q[i] ) * qstate.int4_step;
                const int32_t dq = std::clamp<int32_t>(
                    static_cast<int32_t>( std::llround( ( target - base_w ) * kQ88Scale ) ),
                    -kReadoutDeltaQ88Max, kReadoutDeltaQ88Max );
                qstate.delta_q88[i] = static_cast<int16_t>( dq );
                pool.readout_w[i] =
                    std::clamp( base_w + ( static_cast<double>( dq ) / kQ88Scale ), kWeightMin, kWeightMax );
                break;
            }
        }
    }
    std::fill( pool.readout_elig.begin(), pool.readout_elig.end(), 0.0 );
    std::fill( pool.readout_elig_success.begin(), pool.readout_elig_success.end(), 0.0 );
}

// --- General N-Word Evaluation & Training Helpers ---
struct ExpAEvalSummary
{
    uint32_t total_trials = 0u;
    uint32_t exact_hits = 0u;
    uint32_t step1_hits = 0u;
    uint32_t step2_hits = 0u;
    uint32_t step2_given_step1_hits = 0u;
    uint32_t total_steps = 0u;
    uint32_t tie_steps = 0u;
    uint64_t hidden_spikes = 0u;
    uint64_t motor_spikes = 0u;
    uint64_t sum_active_hidden_neurons = 0u;
    double mean_active_hidden_per_step = 0.0;
    double tie_rate = 0.0;
    double ion_drift_max = 0.0;
    uint32_t seizure_count = 0u;
    WilsonInterval exact_acc {};
    WilsonInterval step1_acc {};
    WilsonInterval step2_acc {};
    WilsonInterval step2_given_step1_acc {};
    double entropy_bits = 0.0;
    uint32_t unique_pairs_used = 0u;
    std::array<uint32_t, kNumOrderedPairs> pair_hist {};
    std::vector<double> per_word_acc {};
};

// Entry 116 §B #2: Separate biophysical safety (all formats) from tie_rate (fp reference only).
inline bool exp_a_biophysical_safety_ok( const ExpAEvalSummary& m ) noexcept
{
    return ( m.hidden_spikes > 0u ) && ( m.motor_spikes > 0u ) && std::isfinite( m.ion_drift_max ) &&
           ( m.ion_drift_max <= kMaxIonDrift ) && ( m.seizure_count == 0u );
}

inline bool exp_a_ref_tie_ok( const ExpAEvalSummary& m, const double max_tie = kMaxValidTieRate ) noexcept
{
    return m.tie_rate <= max_tie;
}

inline bool exp_a_eval_safety_ok( const ExpAEvalSummary& m, const double max_tie = kMaxValidTieRate ) noexcept
{
    return exp_a_biophysical_safety_ok( m ) && exp_a_ref_tie_ok( m, max_tie );
}

inline Status evaluate_exp_a_single_trial( biocore::CpuNeonFp64Backend& backend,
                                           const biocore::CpuRollbackState& warm_snap,
                                           const LocalSynapsePool& pool,
                                           const WordTarget& target,
                                           const uint64_t word_template,
                                           const uint64_t seed,
                                           const uint64_t eval_salt,
                                           const uint32_t step_windows,
                                           const uint32_t noise_flips,
                                           uint32_t& trial_counter,
                                           uint64_t& tie_rng,
                                           uint32_t& word_hits,
                                           ExpAEvalSummary& res )
{
    const uint64_t noisy = sample_noisy_word_mask( word_template, seed, eval_salt, trial_counter, noise_flips );
    ++trial_counter;
    StepOutcome s1 {};
    const Status st1 =
        run_motor_step( backend, warm_snap, pool, nullptr, noisy, 0u, 0u, step_windows, 0.0, tie_rng, s1 );
    if ( !st1.ok() )
    {
        return st1;
    }
    StepOutcome s2 {};
    const Status st2 =
        run_motor_step( backend, warm_snap, pool, nullptr, noisy, 1u, s1.unit, step_windows, 0.0, tie_rng, s2 );
    if ( !st2.ok() )
    {
        return st2;
    }
    res.hidden_spikes += s1.hidden_spikes + s2.hidden_spikes;
    res.motor_spikes += s1.motor_spikes + s2.motor_spikes;
    res.sum_active_hidden_neurons +=
        static_cast<uint64_t>( s1.active_hidden_neurons ) + static_cast<uint64_t>( s2.active_hidden_neurons );
    res.total_steps += 2u;
    res.tie_steps += ( s1.was_tie ? 1u : 0u ) + ( s2.was_tie ? 1u : 0u );
    res.ion_drift_max = merge_ion_drift( res.ion_drift_max, s1.ion_drift_max, res.seizure_count );
    res.ion_drift_max = merge_ion_drift( res.ion_drift_max, s2.ion_drift_max, res.seizure_count );
    res.seizure_count += s1.seizure_count + s2.seizure_count;
    ++res.total_trials;
    ++res.pair_hist[( static_cast<uint32_t>( s1.unit ) * kMotorGroups ) + s2.unit];
    const bool ok1 = ( s1.unit == target.u1 );
    const bool ok2 = ( s2.unit == target.u2 );
    const uint32_t exact_inc = ( ok1 && ok2 ) ? 1u : 0u;
    res.step1_hits += ok1 ? 1u : 0u;
    res.step2_hits += ok2 ? 1u : 0u;
    res.step2_given_step1_hits += exact_inc;
    res.exact_hits += exact_inc;
    word_hits += exact_inc;
    return Status{};
}

inline Status evaluate_exp_a_word_range( biocore::CpuNeonFp64Backend& backend,
                                         const biocore::CpuRollbackState& warm_snap,
                                         const LocalSynapsePool& pool,
                                         const std::vector<WordTarget>& words,
                                         const std::vector<uint64_t>& templates,
                                         const uint32_t word_begin,
                                         const uint32_t word_end,
                                         const uint64_t seed,
                                         const uint64_t eval_salt,
                                         const uint32_t eval_per_word,
                                         const uint32_t step_windows,
                                         const uint32_t noise_flips,
                                         ExpAEvalSummary& out )
{
    ExpAEvalSummary res {};
    res.per_word_acc.assign( words.size(), 0.0 );
    uint64_t tie_rng = seed ^ eval_salt ^ 0x5A5A5A5A12345678uLL;
    uint32_t trial_counter = 0u;
    for ( uint32_t w = word_begin; w < word_end; ++w )
    {
        uint32_t w_hits = 0u;
        for ( uint32_t rep = 0u; rep < eval_per_word; ++rep )
        {
            const Status tst = evaluate_exp_a_single_trial( backend, warm_snap, pool, words[w], templates[w], seed,
                                                            eval_salt, step_windows, noise_flips, trial_counter,
                                                            tie_rng, w_hits, res );
            if ( !tst.ok() )
            {
                return tst;
            }
        }
        res.per_word_acc[w] =
            ( eval_per_word > 0u ) ? ( static_cast<double>( w_hits ) / static_cast<double>( eval_per_word ) ) : 0.0;
    }
    res.tie_rate =
        ( res.total_steps > 0u ) ? ( static_cast<double>( res.tie_steps ) / static_cast<double>( res.total_steps ) ) : 1.0;
    res.mean_active_hidden_per_step =
        ( res.total_steps > 0u )
            ? ( static_cast<double>( res.sum_active_hidden_neurons ) / static_cast<double>( res.total_steps ) )
            : 0.0;
    res.exact_acc = compute_wilson_95( res.exact_hits, res.total_trials );
    res.step1_acc = compute_wilson_95( res.step1_hits, res.total_trials );
    res.step2_acc = compute_wilson_95( res.step2_hits, res.total_trials );
    res.step2_given_step1_acc = compute_wilson_95( res.step2_given_step1_hits, res.step1_hits );
    res.entropy_bits = compute_pair_entropy_bits( res.pair_hist, res.total_trials );
    res.unique_pairs_used = count_unique_pairs( res.pair_hist );
    out = res;
    return Status{};
}

struct ExpATrainPhaseConfig
{
    uint32_t word_begin = 0u;
    uint32_t word_end = kTrackA1CalibratedNumWords;
    uint32_t trials = kDefaultTrainTrials;
    uint32_t step_windows = kDefaultStepWindows;
    uint32_t noise_flips = kTrackA1CalibratedNoiseFlips;
    uint64_t seed = kDevSeed1;
    uint64_t noise_salt = 0x3333uLL;
    RunMode mode = RunMode::Lesson;
};

inline void apply_exp_a_reward( LocalSynapsePool& pool,
                                QuantizedReadoutState* const qstate,
                                const double reward,
                                double& baseline,
                                const bool da_zero,
                                const bool gate_open ) noexcept
{
    const double raw_da = std::clamp( kDaScale * ( reward - baseline ), -1.0, 1.0 );
    baseline += kRewardBaselineAlpha * ( reward - baseline );
    const double da = da_zero ? 0.0 : raw_da;
    if ( qstate != nullptr )
    {
        apply_quantized_readout_da_stdp( pool, *qstate, da, gate_open );
    }
    else
    {
        apply_local_da_stdp( pool, da, gate_open );
    }
}

inline Status run_exp_a_train_phase( biocore::CpuNeonFp64Backend& backend,
                                     const biocore::CpuRollbackState& warm_snap,
                                     const ExpATrainPhaseConfig& cfg,
                                     const std::vector<WordTarget>& words,
                                     const std::vector<uint64_t>& templates,
                                     LocalSynapsePool& pool,
                                     QuantizedReadoutState* const qstate,
                                     CellTrainState& st,
                                     double& io_ion_drift_max,
                                     uint32_t& io_seizure_count )
{
    const uint32_t span = ( cfg.word_end > cfg.word_begin ) ? ( cfg.word_end - cfg.word_begin ) : 1u;
    const bool gate_open = ( cfg.mode != RunMode::GateZero );
    const bool da_zero = ( cfg.mode == RunMode::DaZero );
    LocalSynapsePool* const elig_ptr = gate_open ? &pool : nullptr;
    for ( uint32_t tr = 0u; tr < cfg.trials; ++tr )
    {
        const uint32_t w_idx = cfg.word_begin + static_cast<uint32_t>( splitmix64_next( st.train_rng ) % span );
        const uint32_t tgt_idx =
            ( cfg.mode == RunMode::Shuffled )
                ? ( cfg.word_begin + static_cast<uint32_t>( splitmix64_next( st.train_rng ) % span ) )
                : w_idx;
        const WordTarget target = words[tgt_idx];
        const uint64_t noisy = sample_noisy_word_mask( templates[w_idx], cfg.seed, cfg.noise_salt, tr, cfg.noise_flips );
        const double prog =
            ( cfg.trials > 1u ) ? ( static_cast<double>( tr ) / static_cast<double>( cfg.trials - 1u ) ) : 1.0;
        const double explore = kExploreAmpStart - ( ( kExploreAmpStart - kExploreAmpEnd ) * prog );
        StepOutcome s1 {};
        const Status st1 = run_motor_step( backend, warm_snap, pool, elig_ptr, noisy, 0u, 0u,
                                           cfg.step_windows, explore, st.tie_rng, s1 );
        if ( !st1.ok() )
        {
            return st1;
        }
        io_ion_drift_max = merge_ion_drift( io_ion_drift_max, s1.ion_drift_max, io_seizure_count );
        io_seizure_count += s1.seizure_count;
        apply_exp_a_reward( pool, qstate, ( s1.unit == target.u1 ) ? 1.0 : 0.0, st.step1_baseline, da_zero, gate_open );
        StepOutcome s2 {};
        const Status st2 = run_motor_step( backend, warm_snap, pool, elig_ptr, noisy, 1u, s1.unit,
                                           cfg.step_windows, explore, st.tie_rng, s2 );
        if ( !st2.ok() )
        {
            return st2;
        }
        io_ion_drift_max = merge_ion_drift( io_ion_drift_max, s2.ion_drift_max, io_seizure_count );
        io_seizure_count += s2.seizure_count;
        apply_exp_a_reward( pool, qstate, ( s2.unit == target.u2 ) ? 1.0 : 0.0, st.step2_baseline, da_zero, gate_open );
    }
    return Status{};
}

// --- Track A1: Calibration (dev seeds ONLY, neutral FpRefFrozen ONLY) ---
struct TrackA1CalibCandidate
{
    uint32_t num_words = kTrackA1CalibratedNumWords;
    uint32_t noise_flips = kTrackA1CalibratedNoiseFlips;
    uint16_t active_hidden = kTrackA1CalibratedActiveHidden;
    double mean_fp_ref_acc = 0.0;
    double min_fp_ref_acc = 0.0;
    double max_fp_ref_acc = 0.0;
    double max_tie_rate = 0.0;
    bool safety_ok = false;
    bool in_corridor = false;
};

struct TrackA1CalibReport
{
    std::vector<uint64_t> dev_seeds {};
    uint32_t train_trials = kTrackA1PrimaryTrials;
    uint32_t eval_per_word = kTrackA1WinEvalPerWord;
    std::vector<TrackA1CalibCandidate> candidates {};
    bool found_in_corridor = false;
    TrackA1CalibCandidate selected {};
};

inline Status run_track_a1_single_seed( const TrackA1Format fmt,
                                        const double density,
                                        const uint32_t num_words,
                                        const uint32_t noise_flips,
                                        const uint16_t active_hidden,
                                        const uint32_t train_trials,
                                        const uint32_t eval_per_word,
                                        const uint32_t step_windows,
                                        const uint64_t seed,
                                        ExpAEvalSummary& out_eval,
                                        double& out_ion_drift,
                                        uint32_t& out_seizures )
{
    biocore::CpuNeonFp64Backend backend {};
    biocore::CpuRollbackState warm_snap {};
    const Status ist = init_biocore_256( backend, warm_snap );
    if ( !ist.ok() )
    {
        return ist;
    }
    const std::vector<WordTarget> words = make_exp_a_words( num_words );
    const std::vector<uint64_t> templates = make_exp_a_templates( num_words, seed );
    LocalSynapsePool pool {};
    init_paired_track_a1_pool( fmt, density, active_hidden, seed, pool );
    CellTrainState st {};
    st.train_rng = seed ^ 0x1020304050607080uLL;
    st.tie_rng = seed ^ 0x9988776655443322uLL;
    ExpATrainPhaseConfig pcfg {};
    pcfg.word_begin = 0u;
    pcfg.word_end = static_cast<uint32_t>( words.size() );
    pcfg.trials = train_trials;
    pcfg.step_windows = step_windows;
    pcfg.noise_flips = noise_flips;
    pcfg.seed = seed;
    pcfg.noise_salt = 0x3333uLL;
    pcfg.mode = RunMode::Lesson;
    out_ion_drift = 0.0;
    out_seizures = 0u;
    const Status tst =
        run_exp_a_train_phase( backend, warm_snap, pcfg, words, templates, pool, nullptr, st, out_ion_drift, out_seizures );
    if ( !tst.ok() )
    {
        return tst;
    }
    const Status est = evaluate_exp_a_word_range( backend, warm_snap, pool, words, templates, 0u,
                                                  static_cast<uint32_t>( words.size() ), seed, 0x7777uLL, eval_per_word,
                                                  step_windows, noise_flips, out_eval );
    if ( !est.ok() )
    {
        return est;
    }
    out_ion_drift = merge_ion_drift( out_ion_drift, out_eval.ion_drift_max, out_seizures );
    out_seizures += out_eval.seizure_count;
    return Status{};
}

inline Status evaluate_track_a1_calib_candidate( const std::vector<uint64_t>& dev_seeds,
                                                 const uint32_t train_trials,
                                                 const uint32_t eval_per_word,
                                                 const uint32_t step_windows,
                                                 TrackA1CalibCandidate& cand )
{
    double sum_acc = 0.0;
    cand.min_fp_ref_acc = 1.0;
    cand.max_fp_ref_acc = 0.0;
    cand.max_tie_rate = 0.0;
    cand.safety_ok = true;
    for ( const uint64_t s : dev_seeds )
    {
        ExpAEvalSummary ev {};
        double ion = 0.0;
        uint32_t seiz = 0u;
        const Status st = run_track_a1_single_seed( TrackA1Format::FpRefFrozen, kTrackA1PrimaryDensity,
                                                    cand.num_words, cand.noise_flips, cand.active_hidden,
                                                    train_trials, eval_per_word, step_windows, s, ev, ion, seiz );
        if ( !st.ok() )
        {
            return st;
        }
        const double acc = ev.exact_acc.mean;
        sum_acc += acc;
        cand.min_fp_ref_acc = std::min( cand.min_fp_ref_acc, acc );
        cand.max_fp_ref_acc = std::max( cand.max_fp_ref_acc, acc );
        cand.max_tie_rate = std::max( cand.max_tie_rate, ev.tie_rate );
        const bool seed_safe =
            exp_a_eval_safety_ok( ev ) && std::isfinite( ion ) && ( ion <= kMaxIonDrift ) && ( seiz == 0u );
        if ( !seed_safe )
        {
            cand.safety_ok = false;
        }
    }
    cand.mean_fp_ref_acc = sum_acc / static_cast<double>( dev_seeds.size() );
    cand.in_corridor =
        cand.safety_ok && ( cand.mean_fp_ref_acc >= kTrackA1CalibLow ) && ( cand.mean_fp_ref_acc <= kTrackA1CalibHigh );
    return Status{};
}

inline Status run_track_a1_calibrate_ref( const std::vector<uint64_t>& dev_seeds,
                                          const uint32_t train_trials,
                                          const uint32_t eval_per_word,
                                          const uint32_t step_windows,
                                          const std::vector<TrackA1CalibCandidate>& grid,
                                          TrackA1CalibReport& out )
{
    if ( dev_seeds.empty() || grid.empty() )
    {
        return make_status( Errc::Invalid, "track_a1_calibrate: empty seeds or candidate grid" );
    }
    for ( const uint64_t s : dev_seeds )
    {
        if ( is_reserved_experiment_seed( s ) )
        {
            return make_status( Errc::Invalid, "track_a1_calibrate: reserved experiment seed forbidden in calibration" );
        }
    }
    TrackA1CalibReport rep {};
    rep.dev_seeds = dev_seeds;
    rep.train_trials = train_trials;
    rep.eval_per_word = eval_per_word;
    double best_dist = std::numeric_limits<double>::infinity();
    for ( TrackA1CalibCandidate cand : grid )
    {
        const Status cst =
            evaluate_track_a1_calib_candidate( dev_seeds, train_trials, eval_per_word, step_windows, cand );
        if ( !cst.ok() )
        {
            return cst;
        }
        rep.candidates.push_back( cand );
        if ( cand.in_corridor )
        {
            const double dist = std::fabs( cand.mean_fp_ref_acc - kTrackA1CalibTarget );
            if ( ( !rep.found_in_corridor ) || ( dist < best_dist ) )
            {
                rep.found_in_corridor = true;
                rep.selected = cand;
                best_dist = dist;
            }
        }
    }
    out = rep;
    return Status{};
}

// --- Track A1: Full Paired Experiment & Single-Seed Row ---
struct TrackA1SeedRow
{
    uint64_t seed = 0uLL;
    ExpAEvalSummary bin1b {};
    ExpAEvalSummary int4 {};
    ExpAEvalSummary fp_ref {};
    double diff_int4_minus_bin1b = 0.0;
    bool biophysical_ok = false;
    bool fp_ref_tie_ok = false;
    bool safety_ok = false;
};

struct TrackA1Config
{
    double density = kTrackA1PrimaryDensity;
    uint32_t num_words = kTrackA1CalibratedNumWords;
    uint32_t noise_flips = kTrackA1CalibratedNoiseFlips;
    uint16_t active_hidden = kTrackA1CalibratedActiveHidden;
    uint32_t train_trials = kTrackA1PrimaryTrials;
    uint32_t eval_per_word = kTrackA1WinEvalPerWord;
    uint32_t step_windows = kDefaultStepWindows;
    std::vector<uint64_t> seeds { kTrackA1Seeds.cbegin(), kTrackA1Seeds.cend() };
};

inline bool is_track_a1_params_locked( const TrackA1Config& cfg ) noexcept
{
    return ( std::fabs( cfg.density - kTrackA1PrimaryDensity ) <= 1e-12 ) &&
           ( cfg.num_words == kTrackA1CalibratedNumWords ) && ( cfg.noise_flips == kTrackA1CalibratedNoiseFlips ) &&
           ( cfg.active_hidden == kTrackA1CalibratedActiveHidden ) && ( cfg.train_trials == kTrackA1PrimaryTrials ) &&
           ( cfg.eval_per_word == kTrackA1WinEvalPerWord ) && ( cfg.step_windows == kDefaultStepWindows );
}

inline bool is_track_a1_protocol_locked( const TrackA1Config& cfg )
{
    return is_track_a1_params_locked( cfg ) && seeds_match_exact_set( cfg.seeds, kTrackA1Seeds );
}

struct TrackA1Report
{
    TrackA1Config cfg {};
    std::vector<TrackA1SeedRow> rows {};
    double median_bin1b = 0.0;
    double median_int4 = 0.0;
    double median_fp_ref = 0.0;
    PairedBootstrapCi primary_ci {};
    bool protocol_ok = false;
    bool all_safety_ok = false;
    bool has_verdict = false;
    TrackA1Verdict verdict = TrackA1Verdict::Invalid;
};

// Entry 116 §B #1: fp_ref outside [0.65, 0.90] -> INCONCLUSIVE (never Bin1bSufficient by default!).
inline TrackA1Verdict classify_track_a1_verdict( const PairedBootstrapCi& ci,
                                                 const double median_fp_ref,
                                                 const bool all_safety_ok ) noexcept
{
    if ( ( !all_safety_ok ) || ( ci.n_pairs == 0u ) || ( !std::isfinite( median_fp_ref ) ) )
    {
        return TrackA1Verdict::Invalid;
    }
    if ( ( median_fp_ref < kTrackA1CalibLow ) || ( median_fp_ref > kTrackA1CalibHigh ) )
    {
        return TrackA1Verdict::Inconclusive;
    }
    if ( ( ci.median_diff >= kTrackA1WinMinMedianDiff ) && ( ci.ci95_low > kTrackA1WinMinCiLow ) )
    {
        return TrackA1Verdict::Int4Wins;
    }
    return TrackA1Verdict::Bin1bSufficient;
}

inline Status run_track_a1_seed_row( const TrackA1Config& cfg, const uint64_t seed, TrackA1SeedRow& out )
{
    TrackA1SeedRow row {};
    row.seed = seed;
    double ion_b = 0.0;
    double ion_i = 0.0;
    double ion_f = 0.0;
    uint32_t sz_b = 0u;
    uint32_t sz_i = 0u;
    uint32_t sz_f = 0u;
    const Status sb = run_track_a1_single_seed( TrackA1Format::Bin1bFrozen, cfg.density, cfg.num_words, cfg.noise_flips,
                                                cfg.active_hidden, cfg.train_trials, cfg.eval_per_word,
                                                cfg.step_windows, seed, row.bin1b, ion_b, sz_b );
    if ( !sb.ok() )
    {
        return sb;
    }
    const Status si = run_track_a1_single_seed( TrackA1Format::Int4Frozen, cfg.density, cfg.num_words, cfg.noise_flips,
                                                cfg.active_hidden, cfg.train_trials, cfg.eval_per_word,
                                                cfg.step_windows, seed, row.int4, ion_i, sz_i );
    if ( !si.ok() )
    {
        return si;
    }
    const Status sf = run_track_a1_single_seed( TrackA1Format::FpRefFrozen, cfg.density, cfg.num_words, cfg.noise_flips,
                                                cfg.active_hidden, cfg.train_trials, cfg.eval_per_word,
                                                cfg.step_windows, seed, row.fp_ref, ion_f, sz_f );
    if ( !sf.ok() )
    {
        return sf;
    }
    row.diff_int4_minus_bin1b = row.int4.exact_acc.mean - row.bin1b.exact_acc.mean;
    // Entry 116 §B #2: biophysical safety on ALL 3 formats; tie_rate gate ONLY on fp_ref.
    row.biophysical_ok = exp_a_biophysical_safety_ok( row.bin1b ) && exp_a_biophysical_safety_ok( row.int4 ) &&
                         exp_a_biophysical_safety_ok( row.fp_ref ) && ( sz_b == 0u ) && ( sz_i == 0u ) &&
                         ( sz_f == 0u ) && ( ion_b <= kMaxIonDrift ) && ( ion_i <= kMaxIonDrift ) &&
                         ( ion_f <= kMaxIonDrift );
    row.fp_ref_tie_ok = exp_a_ref_tie_ok( row.fp_ref );
    row.safety_ok = row.biophysical_ok && row.fp_ref_tie_ok;
    out = row;
    return Status{};
}

inline TrackA1Report aggregate_track_a1_rows( const TrackA1Config& cfg, const std::vector<TrackA1SeedRow>& rows )
{
    TrackA1Report rep {};
    rep.cfg = cfg;
    rep.rows = rows;
    rep.all_safety_ok = !rows.empty();
    std::vector<double> bin1b_accs {};
    std::vector<double> int4_accs {};
    std::vector<double> fp_accs {};
    std::vector<double> diffs {};
    std::vector<uint64_t> seen_seeds {};
    for ( const TrackA1SeedRow& row : rows )
    {
        if ( !row.safety_ok )
        {
            rep.all_safety_ok = false;
        }
        seen_seeds.push_back( row.seed );
        bin1b_accs.push_back( row.bin1b.exact_acc.mean );
        int4_accs.push_back( row.int4.exact_acc.mean );
        fp_accs.push_back( row.fp_ref.exact_acc.mean );
        diffs.push_back( row.diff_int4_minus_bin1b );
    }
    rep.cfg.seeds = seen_seeds;
    rep.median_bin1b = compute_median_unsorted( bin1b_accs );
    rep.median_int4 = compute_median_unsorted( int4_accs );
    rep.median_fp_ref = compute_median_unsorted( fp_accs );
    rep.primary_ci = compute_paired_median_bootstrap_ci95( diffs, kBootstrapSeedA1, kBootstrapReps );
    rep.protocol_ok = is_track_a1_protocol_locked( rep.cfg );
    rep.has_verdict = rep.protocol_ok;
    if ( rep.has_verdict )
    {
        rep.verdict = classify_track_a1_verdict( rep.primary_ci, rep.median_fp_ref, rep.all_safety_ok );
    }
    return rep;
}

inline Status run_track_a1_experiment( const TrackA1Config& cfg, TrackA1Report& out )
{
    if ( cfg.seeds.empty() )
    {
        return make_status( Errc::Invalid, "track_a1: empty seed list" );
    }
    std::vector<TrackA1SeedRow> rows {};
    rows.reserve( cfg.seeds.size() );
    for ( const uint64_t seed : cfg.seeds )
    {
        TrackA1SeedRow row {};
        const Status st = run_track_a1_seed_row( cfg, seed, row );
        if ( !st.ok() )
        {
            return st;
        }
        rows.push_back( row );
    }
    out = aggregate_track_a1_rows( cfg, rows );
    return Status{};
}

// --- Track A2: Two-Phase Readout Plasticity (Rehearsed Main + Informational No-Rehearsal Probe) ---
struct TrackA2CellMetrics
{
    ReadoutPlasticity plasticity = ReadoutPlasticity::Fp64Plastic;
    uint64_t seed = 0uLL;
    double old_word_acc_p1 = 0.0;
    double overall_acc_p2 = 0.0;
    double old_word_acc_p2_rehearsed = 0.0;
    double new_word_acc_p2_rehearsed = 0.0;
    double old_word_retention_delta_rehearsed = 0.0;
    // Informational-only no-rehearsal Phase 2 (trained strictly on new words [phase1_words..num_words-1]).
    double old_word_acc_p2_no_rehearsal = 0.0;
    double new_word_acc_p2_no_rehearsal = 0.0;
    double mean_active_hidden_per_step = 0.0;
    ReadoutWeightStats weight_stats {};
    double max_tie_rate = 0.0;
    double ion_drift_max = 0.0;
    uint32_t seizure_count = 0u;
    bool biophysical_ok = false;
    bool tie_ok = false;
    bool safety_ok = false;
};

struct TrackA2Config
{
    double density = kTrackA1PrimaryDensity;
    uint32_t num_words = kTrackA2CalibratedNumWords;
    uint32_t phase1_words = kTrackA2DefaultPhase1Words;
    uint32_t noise_flips = kTrackA2CalibratedNoiseFlips;
    uint16_t active_hidden = kTrackA2CalibratedActiveHidden;
    uint32_t phase1_trials = kTrackA2DefaultPhase1Trials;
    uint32_t phase2_trials = kTrackA2DefaultPhase2Trials;
    uint32_t eval_per_word = kTrackA1WinEvalPerWord;
    uint32_t step_windows = kDefaultStepWindows;
    double readout_int4_scale_max = kReadoutInt4ScaleMax;
    ReadoutPlasticity selected_int4_variant = kTrackA2SelectedInt4Variant;
    std::vector<uint64_t> seeds { kTrackA2Seeds.cbegin(), kTrackA2Seeds.cend() };
};

inline bool is_track_a2_params_locked( const TrackA2Config& cfg ) noexcept
{
    return ( std::fabs( cfg.density - kTrackA1PrimaryDensity ) <= 1e-12 ) &&
           ( cfg.num_words == kTrackA2CalibratedNumWords ) && ( cfg.phase1_words == kTrackA2DefaultPhase1Words ) &&
           ( cfg.noise_flips == kTrackA2CalibratedNoiseFlips ) &&
           ( cfg.active_hidden == kTrackA2CalibratedActiveHidden ) &&
           ( cfg.phase1_trials == kTrackA2DefaultPhase1Trials ) && ( cfg.phase2_trials == kTrackA2DefaultPhase2Trials ) &&
           ( cfg.eval_per_word == kTrackA1WinEvalPerWord ) && ( cfg.step_windows == kDefaultStepWindows ) &&
           ( std::fabs( cfg.readout_int4_scale_max - kReadoutInt4ScaleMax ) <= 1e-12 ) &&
           ( cfg.selected_int4_variant == kTrackA2SelectedInt4Variant );
}

inline bool is_track_a2_protocol_locked( const TrackA2Config& cfg )
{
    return is_track_a2_params_locked( cfg ) && seeds_match_exact_set( cfg.seeds, kTrackA2Seeds );
}

inline Status run_track_a2_phase2_eval_pair( biocore::CpuNeonFp64Backend& backend,
                                             const biocore::CpuRollbackState& warm_snap,
                                             const TrackA2Config& cfg,
                                             const ExpATrainPhaseConfig& phase_cfg,
                                             const std::vector<WordTarget>& words,
                                             const std::vector<uint64_t>& templates,
                                             const uint64_t old_eval_salt,
                                             const uint64_t new_eval_salt,
                                             LocalSynapsePool& pool,
                                             QuantizedReadoutState& qstate,
                                             CellTrainState& st,
                                             double& ion_drift,
                                             uint32_t& seizures,
                                             ExpAEvalSummary& ev_old_out,
                                             ExpAEvalSummary& ev_new_out )
{
    const Status st_tr =
        run_exp_a_train_phase( backend, warm_snap, phase_cfg, words, templates, pool, &qstate, st, ion_drift, seizures );
    if ( !st_tr.ok() )
    {
        return st_tr;
    }
    const Status st_old = evaluate_exp_a_word_range( backend, warm_snap, pool, words, templates, 0u, cfg.phase1_words,
                                                     phase_cfg.seed, old_eval_salt, cfg.eval_per_word, cfg.step_windows,
                                                     cfg.noise_flips, ev_old_out );
    if ( !st_old.ok() )
    {
        return st_old;
    }
    return evaluate_exp_a_word_range( backend, warm_snap, pool, words, templates, cfg.phase1_words, cfg.num_words,
                                      phase_cfg.seed, new_eval_salt, cfg.eval_per_word, cfg.step_windows,
                                      cfg.noise_flips, ev_new_out );
}

struct TrackA2Phase1Snapshot
{
    LocalSynapsePool pool {};
    QuantizedReadoutState qstate {};
    CellTrainState st {};
};

struct TrackA2Phase2Evals
{
    ExpAEvalSummary p2_old {};
    ExpAEvalSummary p2_new {};
    ExpAEvalSummary nr_old {};
    ExpAEvalSummary nr_new {};
};

inline Status run_track_a2_phase2_noreh_probe( biocore::CpuNeonFp64Backend& backend,
                                               const biocore::CpuRollbackState& warm_snap,
                                               const TrackA2Config& cfg,
                                               const uint64_t seed,
                                               const std::vector<WordTarget>& words,
                                               const std::vector<uint64_t>& templates,
                                               const TrackA2Phase1Snapshot& p1_snap,
                                               ExpAEvalSummary& ev_nr_old,
                                               ExpAEvalSummary& ev_nr_new )
{
    LocalSynapsePool pool_noreh = p1_snap.pool;
    QuantizedReadoutState qstate_noreh = p1_snap.qstate;
    CellTrainState st_noreh = p1_snap.st;
    const ExpATrainPhaseConfig p2_nr { cfg.phase1_words, cfg.num_words, cfg.phase2_trials, cfg.step_windows,
                                       cfg.noise_flips,  seed,          0x4333uLL };
    double nr_ion = 0.0;
    uint32_t nr_seiz = 0u;
    return run_track_a2_phase2_eval_pair( backend, warm_snap, cfg, p2_nr, words, templates, 0x5444uLL, 0x5555uLL,
                                          pool_noreh, qstate_noreh, st_noreh, nr_ion, nr_seiz, ev_nr_old, ev_nr_new );
}

inline TrackA2CellMetrics assemble_track_a2_cell_metrics( const TrackA2Config& cfg,
                                                          const ReadoutPlasticity plasticity,
                                                          const uint64_t seed,
                                                          const LocalSynapsePool& pool,
                                                          const ExpAEvalSummary& ev_p1_old,
                                                          const TrackA2Phase2Evals& p2_evals,
                                                          double ion_drift,
                                                          uint32_t seizures )
{
    TrackA2CellMetrics res {};
    res.plasticity = plasticity;
    res.seed = seed;
    res.old_word_acc_p1 = ev_p1_old.exact_acc.mean;
    res.old_word_acc_p2_rehearsed = p2_evals.p2_old.exact_acc.mean;
    res.new_word_acc_p2_rehearsed = p2_evals.p2_new.exact_acc.mean;
    const uint32_t total_p2 = p2_evals.p2_old.total_trials + p2_evals.p2_new.total_trials;
    res.overall_acc_p2 = ( total_p2 > 0u )
                             ? ( static_cast<double>( p2_evals.p2_old.exact_hits + p2_evals.p2_new.exact_hits ) /
                                 static_cast<double>( total_p2 ) )
                             : 0.0;
    res.old_word_retention_delta_rehearsed = res.old_word_acc_p2_rehearsed - res.old_word_acc_p1;
    res.old_word_acc_p2_no_rehearsal = p2_evals.nr_old.exact_acc.mean;
    res.new_word_acc_p2_no_rehearsal = p2_evals.nr_new.exact_acc.mean;
    const uint32_t eval_steps = p2_evals.p2_old.total_steps + p2_evals.p2_new.total_steps;
    res.mean_active_hidden_per_step =
        ( eval_steps > 0u )
            ? ( static_cast<double>( p2_evals.p2_old.sum_active_hidden_neurons +
                                     p2_evals.p2_new.sum_active_hidden_neurons ) /
                static_cast<double>( eval_steps ) )
            : 0.0;
    res.weight_stats = compute_readout_weight_stats( pool.readout_w, cfg.active_hidden );
    res.max_tie_rate =
        std::max( ev_p1_old.tie_rate, std::max( p2_evals.p2_old.tie_rate, p2_evals.p2_new.tie_rate ) );
    ion_drift = merge_ion_drift( ion_drift, ev_p1_old.ion_drift_max, seizures );
    ion_drift = merge_ion_drift( ion_drift, p2_evals.p2_old.ion_drift_max, seizures );
    ion_drift = merge_ion_drift( ion_drift, p2_evals.p2_new.ion_drift_max, seizures );
    seizures += ev_p1_old.seizure_count + p2_evals.p2_old.seizure_count + p2_evals.p2_new.seizure_count;
    res.ion_drift_max = ion_drift;
    res.seizure_count = seizures;
    res.biophysical_ok = exp_a_biophysical_safety_ok( ev_p1_old ) && exp_a_biophysical_safety_ok( p2_evals.p2_old ) &&
                         exp_a_biophysical_safety_ok( p2_evals.p2_new ) && std::isfinite( ion_drift ) &&
                         ( ion_drift <= kMaxIonDrift ) && ( seizures == 0u );
    res.tie_ok = ( res.max_tie_rate <= kMaxValidTieRate );
    res.safety_ok = res.biophysical_ok && ( ( plasticity == ReadoutPlasticity::Fp64Plastic ) ? res.tie_ok : true );
    return res;
}

inline Status run_track_a2_single_seed_format( const TrackA2Config& cfg,
                                               const ReadoutPlasticity plasticity,
                                               const uint64_t seed,
                                               TrackA2CellMetrics& out )
{
    if ( ( cfg.phase1_words == 0u ) || ( cfg.phase1_words >= cfg.num_words ) )
    {
        return make_status( Errc::Invalid, "track_a2: phase1_words must be in [1, num_words - 1]" );
    }
    biocore::CpuNeonFp64Backend backend {};
    biocore::CpuRollbackState warm_snap {};
    const Status ist = init_biocore_256( backend, warm_snap );
    if ( !ist.ok() )
    {
        return ist;
    }
    const std::vector<WordTarget> words = make_exp_a_words( cfg.num_words );
    const std::vector<uint64_t> templates = make_exp_a_templates( cfg.num_words, seed );
    LocalSynapsePool pool {};
    init_paired_track_a1_pool( TrackA1Format::Int4Frozen, cfg.density, cfg.active_hidden, seed, pool );
    QuantizedReadoutState qstate {};
    init_quantized_readout_state( plasticity, seed, pool, qstate, cfg.readout_int4_scale_max );
    CellTrainState st {};
    st.train_rng = seed ^ 0x2030405060708090uLL;
    st.tie_rng = seed ^ 0x8877665544332211uLL;
    double ion_drift = 0.0;
    uint32_t seizures = 0u;

    // Phase 1: train on old words [0 .. phase1_words - 1].
    const Status st_p1 = run_exp_a_train_phase(
        backend, warm_snap,
        ExpATrainPhaseConfig { 0u, cfg.phase1_words, cfg.phase1_trials, cfg.step_windows, cfg.noise_flips, seed,
                               0x4111uLL },
        words, templates, pool, &qstate, st, ion_drift, seizures );
    if ( !st_p1.ok() )
    {
        return st_p1;
    }
    ExpAEvalSummary ev_p1_old {};
    const Status se1 = evaluate_exp_a_word_range( backend, warm_snap, pool, words, templates, 0u, cfg.phase1_words, seed,
                                                  0x5111uLL, cfg.eval_per_word, cfg.step_windows, cfg.noise_flips,
                                                  ev_p1_old );
    if ( !se1.ok() )
    {
        return se1;
    }

    // Snapshot Phase-1 state for informational no-rehearsal Phase-2 probe (new words only).
    const TrackA2Phase1Snapshot p1_snap { pool, qstate, st };
    TrackA2Phase2Evals p2_evals {};

    // Main Phase 2 (rehearsed): adapt to all words [0 .. num_words - 1].
    const Status sp2 = run_track_a2_phase2_eval_pair(
        backend, warm_snap, cfg,
        ExpATrainPhaseConfig { 0u, cfg.num_words, cfg.phase2_trials, cfg.step_windows, cfg.noise_flips, seed,
                               0x4222uLL },
        words, templates, 0x5222uLL, 0x5333uLL, pool, qstate, st, ion_drift, seizures, p2_evals.p2_old,
        p2_evals.p2_new );
    if ( !sp2.ok() )
    {
        return sp2;
    }

    // Informational Phase 2 (no rehearsal): train ONLY on new words [phase1_words .. num_words - 1].
    const Status snr = run_track_a2_phase2_noreh_probe( backend, warm_snap, cfg, seed, words, templates, p1_snap,
                                                        p2_evals.nr_old, p2_evals.nr_new );
    if ( !snr.ok() )
    {
        return snr;
    }

    out = assemble_track_a2_cell_metrics( cfg, plasticity, seed, pool, ev_p1_old, p2_evals, ion_drift, seizures );
    return Status{};
}

// Dev-seed selection between int4_plastic_det and int4_plastic_stoch + fp64_plastic p99 scale measurement.
struct TrackA2DevSelectReport
{
    Int4DetStepAnalysis step_analysis {};
    std::vector<TrackA2CellMetrics> fp64_rows {};
    std::vector<TrackA2CellMetrics> int4_det_rows {};
    std::vector<TrackA2CellMetrics> int4_stoch_rows {};
    std::vector<TrackA2CellMetrics> int16_delta_rows {};
    double mean_fp64_overall = 0.0;
    double mean_int4_det_overall = 0.0;
    double mean_int4_stoch_overall = 0.0;
    double mean_int16_delta_overall = 0.0;
    double mean_active_hidden_fired = 0.0;
    double mean_fp64_w_p50 = 0.0;
    double mean_fp64_w_p99 = 0.0;
    double max_fp64_w_abs = 0.0;
    double recommended_int4_scale_max = kReadoutInt4ScaleMax;
    ReadoutPlasticity selected_int4_variant = ReadoutPlasticity::Int4PlasticStoch;
};

inline Status run_track_a2_dev_select( const TrackA2Config& base_cfg,
                                       const std::vector<uint64_t>& dev_seeds,
                                       TrackA2DevSelectReport& out )
{
    if ( dev_seeds.empty() )
    {
        return make_status( Errc::Invalid, "track_a2_dev_select: empty dev seeds" );
    }
    for ( const uint64_t s : dev_seeds )
    {
        if ( is_reserved_experiment_seed( s ) )
        {
            return make_status( Errc::Invalid, "track_a2_dev_select: reserved experiment seed forbidden" );
        }
    }
    TrackA2DevSelectReport rep {};
    for ( const uint64_t s : dev_seeds )
    {
        TrackA2CellMetrics m_fp {};
        TrackA2CellMetrics m_det {};
        TrackA2CellMetrics m_st {};
        TrackA2CellMetrics m_i16 {};
        const Status s1 = run_track_a2_single_seed_format( base_cfg, ReadoutPlasticity::Fp64Plastic, s, m_fp );
        if ( !s1.ok() )
        {
            return s1;
        }
        const Status s2 = run_track_a2_single_seed_format( base_cfg, ReadoutPlasticity::Int4PlasticDet, s, m_det );
        if ( !s2.ok() )
        {
            return s2;
        }
        const Status s3 = run_track_a2_single_seed_format( base_cfg, ReadoutPlasticity::Int4PlasticStoch, s, m_st );
        if ( !s3.ok() )
        {
            return s3;
        }
        const Status s4 = run_track_a2_single_seed_format( base_cfg, ReadoutPlasticity::Int16DeltaPlastic, s, m_i16 );
        if ( !s4.ok() )
        {
            return s4;
        }
        rep.fp64_rows.push_back( m_fp );
        rep.int4_det_rows.push_back( m_det );
        rep.int4_stoch_rows.push_back( m_st );
        rep.int16_delta_rows.push_back( m_i16 );
        rep.mean_fp64_overall += m_fp.overall_acc_p2;
        rep.mean_int4_det_overall += m_det.overall_acc_p2;
        rep.mean_int4_stoch_overall += m_st.overall_acc_p2;
        rep.mean_int16_delta_overall += m_i16.overall_acc_p2;
        rep.mean_active_hidden_fired += m_fp.mean_active_hidden_per_step;
        rep.mean_fp64_w_p50 += m_fp.weight_stats.p50;
        rep.mean_fp64_w_p99 += m_fp.weight_stats.p99;
        rep.max_fp64_w_abs = std::max( rep.max_fp64_w_abs, m_fp.weight_stats.max_abs );
    }
    const double inv_n = 1.0 / static_cast<double>( dev_seeds.size() );
    rep.mean_fp64_overall *= inv_n;
    rep.mean_int4_det_overall *= inv_n;
    rep.mean_int4_stoch_overall *= inv_n;
    rep.mean_int16_delta_overall *= inv_n;
    rep.mean_active_hidden_fired *= inv_n;
    rep.mean_fp64_w_p50 *= inv_n;
    rep.mean_fp64_w_p99 *= inv_n;
    rep.recommended_int4_scale_max = select_int4_scale_from_p99( rep.mean_fp64_w_p99 );
    const uint32_t actual_active = std::max( 1u, static_cast<uint32_t>( std::llround( rep.mean_active_hidden_fired ) ) );
    rep.step_analysis = analyze_int4_det_step_viability( actual_active, base_cfg.readout_int4_scale_max );
    rep.selected_int4_variant = ( rep.mean_int4_stoch_overall >= rep.mean_int4_det_overall )
                                    ? ReadoutPlasticity::Int4PlasticStoch
                                    : ReadoutPlasticity::Int4PlasticDet;
    out = rep;
    return Status{};
}

// Track A2 Seed Row, Decision Rule & Aggregation
struct TrackA2SeedRow
{
    uint64_t seed = 0uLL;
    TrackA2CellMetrics fp64 {};
    TrackA2CellMetrics int4 {};
    TrackA2CellMetrics int16_delta {};
    double diff_overall_int4_minus_int16 = 0.0;
    double diff_retention_int4_minus_int16 = 0.0;
    bool biophysical_ok = false;
    bool fp64_tie_ok = false;
    bool safety_ok = false;
};

struct TrackA2Report
{
    TrackA2Config cfg {};
    Int4DetStepAnalysis step_analysis {};
    std::vector<TrackA2SeedRow> rows {};
    double median_fp64_overall = 0.0;
    double median_fp64_old_p2_rehearsed = 0.0;
    double median_int4_overall = 0.0;
    double median_int4_old_p2_rehearsed = 0.0;
    double median_int16_overall = 0.0;
    double median_int16_old_p2_rehearsed = 0.0;
    double median_fp64_old_p2_no_rehearsal = 0.0;
    double median_int4_old_p2_no_rehearsal = 0.0;
    double median_int16_old_p2_no_rehearsal = 0.0;
    double mean_active_hidden_fired = 0.0;
    PairedBootstrapCi ci_overall {};
    PairedBootstrapCi ci_retention_rehearsed {};
    bool protocol_ok = false;
    bool fp64_ref_passed = false;
    bool all_safety_ok = false;
    bool has_verdict = false;
    TrackA2Verdict verdict = TrackA2Verdict::Inconclusive;
};

inline TrackA2Verdict classify_track_a2_verdict( const double median_fp64_overall,
                                                 const double median_fp64_old_p2_rehearsed,
                                                 const PairedBootstrapCi& ci_overall,
                                                 const PairedBootstrapCi& ci_retention_rehearsed,
                                                 const bool all_safety_ok ) noexcept
{
    if ( ( !all_safety_ok ) || ( ci_overall.n_pairs == 0u ) || ( ci_retention_rehearsed.n_pairs == 0u ) )
    {
        return TrackA2Verdict::Inconclusive;
    }
    if ( ( median_fp64_overall < kTrackA2Fp64MinOverallAcc ) ||
         ( median_fp64_old_p2_rehearsed < kTrackA2Fp64MinRetentionAcc ) )
    {
        return TrackA2Verdict::Inconclusive;
    }
    if ( ( ci_overall.ci95_low > kTrackA2DecisionCiLowMin ) &&
         ( ci_retention_rehearsed.ci95_low > kTrackA2DecisionCiLowMin ) )
    {
        return TrackA2Verdict::Int4;
    }
    return TrackA2Verdict::Int16Delta;
}

inline Status run_track_a2_seed_row( const TrackA2Config& cfg, const uint64_t seed, TrackA2SeedRow& out )
{
    TrackA2SeedRow row {};
    row.seed = seed;
    const Status s1 = run_track_a2_single_seed_format( cfg, ReadoutPlasticity::Fp64Plastic, seed, row.fp64 );
    if ( !s1.ok() )
    {
        return s1;
    }
    const Status s2 = run_track_a2_single_seed_format( cfg, cfg.selected_int4_variant, seed, row.int4 );
    if ( !s2.ok() )
    {
        return s2;
    }
    const Status s3 =
        run_track_a2_single_seed_format( cfg, ReadoutPlasticity::Int16DeltaPlastic, seed, row.int16_delta );
    if ( !s3.ok() )
    {
        return s3;
    }
    row.diff_overall_int4_minus_int16 = row.int4.overall_acc_p2 - row.int16_delta.overall_acc_p2;
    row.diff_retention_int4_minus_int16 =
        row.int4.old_word_acc_p2_rehearsed - row.int16_delta.old_word_acc_p2_rehearsed;
    // Entry 116 §B #2: biophysical safety on ALL 3 formats; tie_rate gate ONLY on fp64_plastic.
    row.biophysical_ok = row.fp64.biophysical_ok && row.int4.biophysical_ok && row.int16_delta.biophysical_ok;
    row.fp64_tie_ok = row.fp64.tie_ok;
    row.safety_ok = row.biophysical_ok && row.fp64_tie_ok;
    out = row;
    return Status{};
}

inline TrackA2Report aggregate_track_a2_rows( const TrackA2Config& cfg, const std::vector<TrackA2SeedRow>& rows )
{
    TrackA2Report rep {};
    rep.cfg = cfg;
    rep.rows = rows;
    rep.all_safety_ok = !rows.empty();
    std::vector<double> fp_ov {};
    std::vector<double> fp_ret {};
    std::vector<double> i4_ov {};
    std::vector<double> i4_ret {};
    std::vector<double> i16_ov {};
    std::vector<double> i16_ret {};
    std::vector<double> fp_nr {};
    std::vector<double> i4_nr {};
    std::vector<double> i16_nr {};
    std::vector<double> diff_ov {};
    std::vector<double> diff_ret {};
    std::vector<uint64_t> seen_seeds {};
    double sum_active = 0.0;
    for ( const TrackA2SeedRow& row : rows )
    {
        if ( !row.safety_ok )
        {
            rep.all_safety_ok = false;
        }
        seen_seeds.push_back( row.seed );
        fp_ov.push_back( row.fp64.overall_acc_p2 );
        fp_ret.push_back( row.fp64.old_word_acc_p2_rehearsed );
        i4_ov.push_back( row.int4.overall_acc_p2 );
        i4_ret.push_back( row.int4.old_word_acc_p2_rehearsed );
        i16_ov.push_back( row.int16_delta.overall_acc_p2 );
        i16_ret.push_back( row.int16_delta.old_word_acc_p2_rehearsed );
        fp_nr.push_back( row.fp64.old_word_acc_p2_no_rehearsal );
        i4_nr.push_back( row.int4.old_word_acc_p2_no_rehearsal );
        i16_nr.push_back( row.int16_delta.old_word_acc_p2_no_rehearsal );
        diff_ov.push_back( row.diff_overall_int4_minus_int16 );
        diff_ret.push_back( row.diff_retention_int4_minus_int16 );
        sum_active += row.fp64.mean_active_hidden_per_step;
    }
    rep.cfg.seeds = seen_seeds;
    rep.mean_active_hidden_fired = rows.empty() ? 0.0 : ( sum_active / static_cast<double>( rows.size() ) );
    const uint32_t actual_active =
        ( rep.mean_active_hidden_fired >= 1.0 )
            ? static_cast<uint32_t>( std::llround( rep.mean_active_hidden_fired ) )
            : static_cast<uint32_t>( cfg.active_hidden );
    rep.step_analysis = analyze_int4_det_step_viability( actual_active, cfg.readout_int4_scale_max );
    rep.median_fp64_overall = compute_median_unsorted( fp_ov );
    rep.median_fp64_old_p2_rehearsed = compute_median_unsorted( fp_ret );
    rep.median_int4_overall = compute_median_unsorted( i4_ov );
    rep.median_int4_old_p2_rehearsed = compute_median_unsorted( i4_ret );
    rep.median_int16_overall = compute_median_unsorted( i16_ov );
    rep.median_int16_old_p2_rehearsed = compute_median_unsorted( i16_ret );
    rep.median_fp64_old_p2_no_rehearsal = compute_median_unsorted( fp_nr );
    rep.median_int4_old_p2_no_rehearsal = compute_median_unsorted( i4_nr );
    rep.median_int16_old_p2_no_rehearsal = compute_median_unsorted( i16_nr );
    rep.ci_overall = compute_paired_median_bootstrap_ci95( diff_ov, kBootstrapSeedA2Overall, kBootstrapReps );
    rep.ci_retention_rehearsed =
        compute_paired_median_bootstrap_ci95( diff_ret, kBootstrapSeedA2Retention, kBootstrapReps );
    rep.fp64_ref_passed = ( rep.median_fp64_overall >= kTrackA2Fp64MinOverallAcc ) &&
                          ( rep.median_fp64_old_p2_rehearsed >= kTrackA2Fp64MinRetentionAcc );
    rep.protocol_ok = is_track_a2_protocol_locked( rep.cfg );
    rep.has_verdict = rep.protocol_ok;
    if ( rep.has_verdict )
    {
        rep.verdict = classify_track_a2_verdict( rep.median_fp64_overall, rep.median_fp64_old_p2_rehearsed,
                                                 rep.ci_overall, rep.ci_retention_rehearsed, rep.all_safety_ok );
    }
    return rep;
}

inline Status run_track_a2_experiment( const TrackA2Config& cfg, TrackA2Report& out )
{
    if ( cfg.seeds.empty() )
    {
        return make_status( Errc::Invalid, "track_a2: empty seed list" );
    }
    std::vector<TrackA2SeedRow> rows {};
    rows.reserve( cfg.seeds.size() );
    for ( const uint64_t seed : cfg.seeds )
    {
        TrackA2SeedRow row {};
        const Status st = run_track_a2_seed_row( cfg, seed, row );
        if ( !st.ok() )
        {
            return st;
        }
        rows.push_back( row );
    }
    out = aggregate_track_a2_rows( cfg, rows );
    return Status{};
}

// --- Negative Controls at Calibrated Higher Word Count ---
struct ExpAControlRow
{
    RunMode mode = RunMode::DaZero;
    uint64_t seed = 0uLL;
    ExpAEvalSummary eval {};
    bool weights_changed = false;
    bool safety_ok = false;
};

struct ExpAControlsReport
{
    uint32_t num_words = kTrackA1CalibratedNumWords;
    uint32_t noise_flips = kTrackA1CalibratedNoiseFlips;
    uint16_t active_hidden = kTrackA1CalibratedActiveHidden;
    double chance_exact_pair = kBaselineRandom16;
    double chance_word_set = 0.0;
    std::vector<ExpAControlRow> rows {};
    double max_control_acc = 0.0;
    bool all_controls_near_chance = false;
};

inline Status run_exp_a_single_control( const uint64_t seed,
                                        const RunMode mode,
                                        const uint32_t noise_flips,
                                        const uint16_t active_hidden,
                                        const uint32_t train_trials,
                                        const uint32_t eval_per_word,
                                        const uint32_t step_windows,
                                        const std::vector<WordTarget>& words,
                                        const std::vector<uint64_t>& templates,
                                        ExpAControlRow& out_row )
{
    biocore::CpuNeonFp64Backend backend {};
    biocore::CpuRollbackState warm_snap {};
    const Status ist = init_biocore_256( backend, warm_snap );
    if ( !ist.ok() )
    {
        return ist;
    }
    LocalSynapsePool pool {};
    init_paired_track_a1_pool( TrackA1Format::Int4Frozen, kTrackA1PrimaryDensity, active_hidden, seed, pool );
    const uint64_t hash_before = hash_local_pool( pool );
    CellTrainState st {};
    st.train_rng = seed ^ 0x30405060708090A0uLL;
    st.tie_rng = seed ^ 0x7766554433221100uLL;
    ExpATrainPhaseConfig pcfg {};
    pcfg.word_begin = 0u;
    pcfg.word_end = static_cast<uint32_t>( words.size() );
    pcfg.trials = train_trials;
    pcfg.step_windows = step_windows;
    pcfg.noise_flips = noise_flips;
    pcfg.seed = seed;
    pcfg.mode = mode;
    double ion = 0.0;
    uint32_t seiz = 0u;
    const Status tst =
        run_exp_a_train_phase( backend, warm_snap, pcfg, words, templates, pool, nullptr, st, ion, seiz );
    if ( !tst.ok() )
    {
        return tst;
    }
    ExpAControlRow row {};
    row.mode = mode;
    row.seed = seed;
    row.weights_changed = ( hash_local_pool( pool ) != hash_before );
    const Status est = evaluate_exp_a_word_range( backend, warm_snap, pool, words, templates, 0u,
                                                  static_cast<uint32_t>( words.size() ), seed, 0x6666uLL,
                                                  eval_per_word, step_windows, noise_flips, row.eval );
    if ( !est.ok() )
    {
        return est;
    }
    row.safety_ok = exp_a_eval_safety_ok( row.eval, kMaxValidUntrainedTieRate ) && ( seiz == 0u ) &&
                    std::isfinite( ion ) && ( ion <= kMaxIonDrift );
    out_row = row;
    return Status{};
}

inline Status run_exp_a_controls( const std::vector<uint64_t>& seeds,
                                  const uint32_t num_words,
                                  const uint32_t noise_flips,
                                  const uint16_t active_hidden,
                                  const uint32_t train_trials,
                                  const uint32_t eval_per_word,
                                  const uint32_t step_windows,
                                  const bool allow_experiment_seeds,
                                  ExpAControlsReport& out )
{
    if ( seeds.empty() )
    {
        return make_status( Errc::Invalid, "exp_a_controls: empty seed list" );
    }
    if ( !allow_experiment_seeds )
    {
        for ( const uint64_t s : seeds )
        {
            if ( is_reserved_experiment_seed( s ) )
            {
                return make_status( Errc::Invalid, "exp_a_controls_dev: reserved experiment seed forbidden" );
            }
        }
    }
    ExpAControlsReport rep {};
    rep.num_words = num_words;
    rep.noise_flips = noise_flips;
    rep.active_hidden = active_hidden;
    rep.chance_exact_pair = kBaselineRandom16;
    rep.chance_word_set = 1.0 / static_cast<double>( std::max( 1u, num_words ) );
    constexpr std::array<RunMode, 3> control_modes { { RunMode::DaZero, RunMode::GateZero, RunMode::Shuffled } };
    const std::vector<WordTarget> words = make_exp_a_words( num_words );
    const double ceiling = std::max( 0.25, 2.5 * rep.chance_word_set );
    bool all_ok = true;
    for ( const uint64_t seed : seeds )
    {
        const std::vector<uint64_t> templates = make_exp_a_templates( num_words, seed );
        for ( const RunMode mode : control_modes )
        {
            ExpAControlRow row {};
            const Status rst = run_exp_a_single_control( seed, mode, noise_flips, active_hidden, train_trials,
                                                         eval_per_word, step_windows, words, templates, row );
            if ( !rst.ok() )
            {
                return rst;
            }
            const bool no_illegal_write = ( mode == RunMode::Shuffled ) || ( !row.weights_changed );
            if ( ( !row.safety_ok ) || ( !no_illegal_write ) || ( row.eval.exact_acc.mean >= ceiling ) )
            {
                all_ok = false;
            }
            rep.max_control_acc = std::max( rep.max_control_acc, row.eval.exact_acc.mean );
            rep.rows.push_back( row );
        }
    }
    rep.all_controls_near_chance = all_ok;
    out = rep;
    return Status{};
}

// --- Entry 116 §B #7: Single-Seed JSON Parsing & Aggregation Helpers ---
namespace detail
{

inline bool extract_json_token( const std::string_view json, const std::string_view key, std::string_view& out_tok )
{
    std::string needle = "\"";
    needle.append( key.data(), key.size() );
    needle.push_back( '"' );
    const std::size_t kpos = json.find( needle );
    if ( kpos == std::string_view::npos )
    {
        return false;
    }
    const std::size_t colon = json.find( ':', kpos + needle.size() );
    if ( colon == std::string_view::npos )
    {
        return false;
    }
    std::size_t vpos = colon + 1u;
    while ( ( vpos < json.size() ) && ( ( json[vpos] == ' ' ) || ( json[vpos] == '\t' ) || ( json[vpos] == '\n' ) ||
                                        ( json[vpos] == '\r' ) ) )
    {
        ++vpos;
    }
    if ( vpos >= json.size() )
    {
        return false;
    }
    std::size_t vend = vpos;
    while ( ( vend < json.size() ) && ( json[vend] != ',' ) && ( json[vend] != '}' ) && ( json[vend] != ']' ) &&
            ( json[vend] != '\n' ) && ( json[vend] != '\r' ) && ( json[vend] != ' ' ) && ( json[vend] != '\t' ) )
    {
        ++vend;
    }
    out_tok = json.substr( vpos, vend - vpos );
    return !out_tok.empty();
}

inline bool parse_json_u64( const std::string_view json, const std::string_view key, uint64_t& out )
{
    std::string_view tok {};
    if ( !extract_json_token( json, key, tok ) )
    {
        return false;
    }
    uint64_t val = 0uLL;
    const auto res = std::from_chars( tok.data(), tok.data() + tok.size(), val );
    if ( ( res.ec != std::errc {} ) || ( res.ptr != ( tok.data() + tok.size() ) ) )
    {
        return false;
    }
    out = val;
    return true;
}

inline bool parse_json_double( const std::string_view json, const std::string_view key, double& out )
{
    std::string_view tok {};
    if ( !extract_json_token( json, key, tok ) )
    {
        return false;
    }
    const std::string s( tok );
    char* endp = nullptr;
    const double val = std::strtod( s.c_str(), &endp );
    if ( ( endp != ( s.c_str() + s.size() ) ) || ( !std::isfinite( val ) ) )
    {
        return false;
    }
    out = val;
    return true;
}

inline bool parse_json_bool( const std::string_view json, const std::string_view key, bool& out )
{
    std::string_view tok {};
    if ( !extract_json_token( json, key, tok ) )
    {
        return false;
    }
    if ( tok == "true" )
    {
        out = true;
        return true;
    }
    if ( tok == "false" )
    {
        out = false;
        return true;
    }
    return false;
}

}  // namespace detail

inline void write_track_a1_seed_json( std::ostream& os, const TrackA1Config& cfg, const TrackA1SeedRow& r )
{
    os << std::fixed << std::setprecision( 6 ) << "{\n";
    os << "  \"mode\": \"track_a1_seed\",\n";
    os << R"(  "plasticity_scope": ")" << kPlasticityScope << "\",\n";
    os << "  \"density\": " << cfg.density << ",\n";
    os << "  \"num_words\": " << cfg.num_words << ",\n";
    os << "  \"noise_flips\": " << cfg.noise_flips << ",\n";
    os << "  \"active_hidden\": " << cfg.active_hidden << ",\n";
    os << "  \"train_trials\": " << cfg.train_trials << ",\n";
    os << "  \"eval_per_word\": " << cfg.eval_per_word << ",\n";
    os << "  \"step_windows\": " << cfg.step_windows << ",\n";
    os << "  \"seed\": " << r.seed << ",\n";
    os << "  \"bin1b_acc\": " << r.bin1b.exact_acc.mean << ",\n";
    os << "  \"int4_acc\": " << r.int4.exact_acc.mean << ",\n";
    os << "  \"fp_ref_acc\": " << r.fp_ref.exact_acc.mean << ",\n";
    os << "  \"bin1b_tie_rate\": " << r.bin1b.tie_rate << ",\n";
    os << "  \"int4_tie_rate\": " << r.int4.tie_rate << ",\n";
    os << "  \"fp_ref_tie_rate\": " << r.fp_ref.tie_rate << ",\n";
    os << "  \"diff\": " << r.diff_int4_minus_bin1b << ",\n";
    os << "  \"biophysical_ok\": " << ( r.biophysical_ok ? "true" : "false" ) << ",\n";
    os << "  \"fp_ref_tie_ok\": " << ( r.fp_ref_tie_ok ? "true" : "false" ) << ",\n";
    os << "  \"safety_ok\": " << ( r.safety_ok ? "true" : "false" ) << "\n";
    os << "}\n";
}

inline Status parse_track_a1_seed_json( const std::string_view json, TrackA1Config& out_cfg, TrackA1SeedRow& out_row )
{
    if ( json.find( R"("mode": "track_a1_seed")" ) == std::string_view::npos )
    {
        return make_status( Errc::Invalid, "track_a1_seed json missing mode" );
    }
    uint64_t nw = 0u;
    uint64_t nf = 0u;
    uint64_t ah = 0u;
    uint64_t tt = 0u;
    uint64_t epw = 0u;
    uint64_t sw = 0u;
    TrackA1Config cfg {};
    TrackA1SeedRow r {};
    const bool ok = detail::parse_json_double( json, "density", cfg.density ) &&
                    detail::parse_json_u64( json, "num_words", nw ) &&
                    detail::parse_json_u64( json, "noise_flips", nf ) &&
                    detail::parse_json_u64( json, "active_hidden", ah ) &&
                    detail::parse_json_u64( json, "train_trials", tt ) &&
                    detail::parse_json_u64( json, "eval_per_word", epw ) &&
                    detail::parse_json_u64( json, "step_windows", sw ) &&
                    detail::parse_json_u64( json, "seed", r.seed ) &&
                    detail::parse_json_double( json, "bin1b_acc", r.bin1b.exact_acc.mean ) &&
                    detail::parse_json_double( json, "int4_acc", r.int4.exact_acc.mean ) &&
                    detail::parse_json_double( json, "fp_ref_acc", r.fp_ref.exact_acc.mean ) &&
                    detail::parse_json_double( json, "bin1b_tie_rate", r.bin1b.tie_rate ) &&
                    detail::parse_json_double( json, "int4_tie_rate", r.int4.tie_rate ) &&
                    detail::parse_json_double( json, "fp_ref_tie_rate", r.fp_ref.tie_rate ) &&
                    detail::parse_json_bool( json, "biophysical_ok", r.biophysical_ok ) &&
                    detail::parse_json_bool( json, "fp_ref_tie_ok", r.fp_ref_tie_ok ) &&
                    detail::parse_json_bool( json, "safety_ok", r.safety_ok );
    if ( !ok )
    {
        return make_status( Errc::Invalid, "track_a1_seed json missing required fields" );
    }
    cfg.num_words = static_cast<uint32_t>( nw );
    cfg.noise_flips = static_cast<uint32_t>( nf );
    cfg.active_hidden = static_cast<uint16_t>( ah );
    cfg.train_trials = static_cast<uint32_t>( tt );
    cfg.eval_per_word = static_cast<uint32_t>( epw );
    cfg.step_windows = static_cast<uint32_t>( sw );
    r.diff_int4_minus_bin1b = r.int4.exact_acc.mean - r.bin1b.exact_acc.mean;
    out_cfg = cfg;
    out_row = r;
    return Status{};
}

inline void write_track_a2_seed_json( std::ostream& os, const TrackA2Config& cfg, const TrackA2SeedRow& r )
{
    os << std::fixed << std::setprecision( 6 ) << "{\n";
    os << "  \"mode\": \"track_a2_seed\",\n";
    os << R"(  "plasticity_scope": ")" << kPlasticityScope << "\",\n";
    os << "  \"density\": " << cfg.density << ",\n";
    os << "  \"num_words\": " << cfg.num_words << ",\n";
    os << "  \"phase1_words\": " << cfg.phase1_words << ",\n";
    os << "  \"noise_flips\": " << cfg.noise_flips << ",\n";
    os << "  \"active_hidden\": " << cfg.active_hidden << ",\n";
    os << "  \"phase1_trials\": " << cfg.phase1_trials << ",\n";
    os << "  \"phase2_trials\": " << cfg.phase2_trials << ",\n";
    os << "  \"eval_per_word\": " << cfg.eval_per_word << ",\n";
    os << "  \"step_windows\": " << cfg.step_windows << ",\n";
    os << "  \"readout_int4_scale_max\": " << cfg.readout_int4_scale_max << ",\n";
    os << "  \"seed\": " << r.seed << ",\n";
    os << "  \"fp64_overall\": " << r.fp64.overall_acc_p2 << ",\n";
    os << "  \"fp64_old_p2_rehearsed\": " << r.fp64.old_word_acc_p2_rehearsed << ",\n";
    os << "  \"fp64_old_p2_no_rehearsal\": " << r.fp64.old_word_acc_p2_no_rehearsal << ",\n";
    os << "  \"fp64_mean_active_hidden\": " << r.fp64.mean_active_hidden_per_step << ",\n";
    os << "  \"fp64_tie_rate\": " << r.fp64.max_tie_rate << ",\n";
    os << "  \"int4_overall\": " << r.int4.overall_acc_p2 << ",\n";
    os << "  \"int4_old_p2_rehearsed\": " << r.int4.old_word_acc_p2_rehearsed << ",\n";
    os << "  \"int4_old_p2_no_rehearsal\": " << r.int4.old_word_acc_p2_no_rehearsal << ",\n";
    os << "  \"int4_tie_rate\": " << r.int4.max_tie_rate << ",\n";
    os << "  \"int16_overall\": " << r.int16_delta.overall_acc_p2 << ",\n";
    os << "  \"int16_old_p2_rehearsed\": " << r.int16_delta.old_word_acc_p2_rehearsed << ",\n";
    os << "  \"int16_old_p2_no_rehearsal\": " << r.int16_delta.old_word_acc_p2_no_rehearsal << ",\n";
    os << "  \"int16_tie_rate\": " << r.int16_delta.max_tie_rate << ",\n";
    os << "  \"biophysical_ok\": " << ( r.biophysical_ok ? "true" : "false" ) << ",\n";
    os << "  \"fp64_tie_ok\": " << ( r.fp64_tie_ok ? "true" : "false" ) << ",\n";
    os << "  \"safety_ok\": " << ( r.safety_ok ? "true" : "false" ) << "\n";
    os << "}\n";
}

inline Status parse_track_a2_seed_json( const std::string_view json, TrackA2Config& out_cfg, TrackA2SeedRow& out_row )
{
    if ( json.find( R"("mode": "track_a2_seed")" ) == std::string_view::npos )
    {
        return make_status( Errc::Invalid, "track_a2_seed json missing mode" );
    }
    uint64_t nw = 0u;
    uint64_t p1w = 0u;
    uint64_t nf = 0u;
    uint64_t ah = 0u;
    uint64_t p1t = 0u;
    uint64_t p2t = 0u;
    uint64_t epw = 0u;
    uint64_t sw = 0u;
    TrackA2Config cfg {};
    TrackA2SeedRow r {};
    const bool ok = detail::parse_json_double( json, "density", cfg.density ) &&
                    detail::parse_json_u64( json, "num_words", nw ) &&
                    detail::parse_json_u64( json, "phase1_words", p1w ) &&
                    detail::parse_json_u64( json, "noise_flips", nf ) &&
                    detail::parse_json_u64( json, "active_hidden", ah ) &&
                    detail::parse_json_u64( json, "phase1_trials", p1t ) &&
                    detail::parse_json_u64( json, "phase2_trials", p2t ) &&
                    detail::parse_json_u64( json, "eval_per_word", epw ) &&
                    detail::parse_json_u64( json, "step_windows", sw ) &&
                    detail::parse_json_double( json, "readout_int4_scale_max", cfg.readout_int4_scale_max ) &&
                    detail::parse_json_u64( json, "seed", r.seed ) &&
                    detail::parse_json_double( json, "fp64_overall", r.fp64.overall_acc_p2 ) &&
                    detail::parse_json_double( json, "fp64_old_p2_rehearsed", r.fp64.old_word_acc_p2_rehearsed ) &&
                    detail::parse_json_double( json, "fp64_old_p2_no_rehearsal", r.fp64.old_word_acc_p2_no_rehearsal ) &&
                    detail::parse_json_double( json, "fp64_mean_active_hidden", r.fp64.mean_active_hidden_per_step ) &&
                    detail::parse_json_double( json, "fp64_tie_rate", r.fp64.max_tie_rate ) &&
                    detail::parse_json_double( json, "int4_overall", r.int4.overall_acc_p2 ) &&
                    detail::parse_json_double( json, "int4_old_p2_rehearsed", r.int4.old_word_acc_p2_rehearsed ) &&
                    detail::parse_json_double( json, "int4_old_p2_no_rehearsal", r.int4.old_word_acc_p2_no_rehearsal ) &&
                    detail::parse_json_double( json, "int4_tie_rate", r.int4.max_tie_rate ) &&
                    detail::parse_json_double( json, "int16_overall", r.int16_delta.overall_acc_p2 ) &&
                    detail::parse_json_double( json, "int16_old_p2_rehearsed", r.int16_delta.old_word_acc_p2_rehearsed ) &&
                    detail::parse_json_double( json, "int16_old_p2_no_rehearsal",
                                               r.int16_delta.old_word_acc_p2_no_rehearsal ) &&
                    detail::parse_json_double( json, "int16_tie_rate", r.int16_delta.max_tie_rate ) &&
                    detail::parse_json_bool( json, "biophysical_ok", r.biophysical_ok ) &&
                    detail::parse_json_bool( json, "fp64_tie_ok", r.fp64_tie_ok ) &&
                    detail::parse_json_bool( json, "safety_ok", r.safety_ok );
    if ( !ok )
    {
        return make_status( Errc::Invalid, "track_a2_seed json missing required fields" );
    }
    cfg.num_words = static_cast<uint32_t>( nw );
    cfg.phase1_words = static_cast<uint32_t>( p1w );
    cfg.noise_flips = static_cast<uint32_t>( nf );
    cfg.active_hidden = static_cast<uint16_t>( ah );
    cfg.phase1_trials = static_cast<uint32_t>( p1t );
    cfg.phase2_trials = static_cast<uint32_t>( p2t );
    cfg.eval_per_word = static_cast<uint32_t>( epw );
    cfg.step_windows = static_cast<uint32_t>( sw );
    r.diff_overall_int4_minus_int16 = r.int4.overall_acc_p2 - r.int16_delta.overall_acc_p2;
    r.diff_retention_int4_minus_int16 =
        r.int4.old_word_acc_p2_rehearsed - r.int16_delta.old_word_acc_p2_rehearsed;
    out_cfg = cfg;
    out_row = r;
    return Status{};
}

inline Status aggregate_track_a1_seed_jsons( const std::vector<std::string>& json_blobs, TrackA1Report& out )
{
    if ( json_blobs.size() != kTrackA1NumSeeds )
    {
        return make_status( Errc::Invalid, "track_a1_aggregate: expected exactly 12 seed JSONs" );
    }
    std::vector<TrackA1SeedRow> rows {};
    rows.reserve( json_blobs.size() );
    TrackA1Config first_cfg {};
    bool have_cfg = false;
    bool all_same_cfg = true;
    for ( const std::string& blob : json_blobs )
    {
        TrackA1Config c {};
        TrackA1SeedRow r {};
        const Status st = parse_track_a1_seed_json( blob, c, r );
        if ( !st.ok() )
        {
            return st;
        }
        if ( have_cfg )
        {
            const bool cfg_differs = ( std::fabs( c.density - first_cfg.density ) > 1e-12 ) ||
                                     ( c.num_words != first_cfg.num_words ) ||
                                     ( c.noise_flips != first_cfg.noise_flips ) ||
                                     ( c.active_hidden != first_cfg.active_hidden ) ||
                                     ( c.train_trials != first_cfg.train_trials ) ||
                                     ( c.eval_per_word != first_cfg.eval_per_word ) ||
                                     ( c.step_windows != first_cfg.step_windows );
            if ( cfg_differs )
            {
                all_same_cfg = false;
            }
        }
        if ( !have_cfg )
        {
            first_cfg = c;
            have_cfg = true;
        }
        rows.push_back( r );
    }
    std::vector<uint64_t> seen {};
    seen.reserve( rows.size() );
    for ( const TrackA1SeedRow& r : rows )
    {
        seen.push_back( r.seed );
    }
    if ( !seeds_match_exact_set( seen, kTrackA1Seeds ) )
    {
        return make_status( Errc::Invalid, "track_a1_aggregate: seed set must contain all 12 kTrackA1Seeds once" );
    }
    // Sort rows deterministically in canonical kTrackA1Seeds order.
    std::vector<TrackA1SeedRow> ordered {};
    ordered.reserve( kTrackA1NumSeeds );
    for ( const uint64_t expected_seed : kTrackA1Seeds )
    {
        const auto it = std::find_if( rows.cbegin(), rows.cend(),
                                      [expected_seed]( const TrackA1SeedRow& r ) { return r.seed == expected_seed; } );
        ordered.push_back( *it );
    }
    TrackA1Report rep = aggregate_track_a1_rows( first_cfg, ordered );
    if ( !all_same_cfg )
    {
        rep.protocol_ok = false;
        rep.has_verdict = false;
    }
    out = rep;
    return Status{};
}

inline Status aggregate_track_a2_seed_jsons( const std::vector<std::string>& json_blobs, TrackA2Report& out )
{
    if ( json_blobs.size() != kTrackA2NumSeeds )
    {
        return make_status( Errc::Invalid, "track_a2_aggregate: expected exactly 12 seed JSONs" );
    }
    std::vector<TrackA2SeedRow> rows {};
    rows.reserve( json_blobs.size() );
    TrackA2Config first_cfg {};
    bool have_cfg = false;
    bool all_same_cfg = true;
    for ( const std::string& blob : json_blobs )
    {
        TrackA2Config c {};
        TrackA2SeedRow r {};
        const Status st = parse_track_a2_seed_json( blob, c, r );
        if ( !st.ok() )
        {
            return st;
        }
        if ( have_cfg )
        {
            const bool cfg_differs = ( std::fabs( c.density - first_cfg.density ) > 1e-12 ) ||
                                     ( c.num_words != first_cfg.num_words ) ||
                                     ( c.phase1_words != first_cfg.phase1_words ) ||
                                     ( c.noise_flips != first_cfg.noise_flips ) ||
                                     ( c.active_hidden != first_cfg.active_hidden ) ||
                                     ( c.phase1_trials != first_cfg.phase1_trials ) ||
                                     ( c.phase2_trials != first_cfg.phase2_trials ) ||
                                     ( c.eval_per_word != first_cfg.eval_per_word ) ||
                                     ( c.step_windows != first_cfg.step_windows ) ||
                                     ( std::fabs( c.readout_int4_scale_max - first_cfg.readout_int4_scale_max ) > 1e-12 );
            if ( cfg_differs )
            {
                all_same_cfg = false;
            }
        }
        if ( !have_cfg )
        {
            first_cfg = c;
            have_cfg = true;
        }
        rows.push_back( r );
    }
    std::vector<uint64_t> seen {};
    seen.reserve( rows.size() );
    for ( const TrackA2SeedRow& r : rows )
    {
        seen.push_back( r.seed );
    }
    if ( !seeds_match_exact_set( seen, kTrackA2Seeds ) )
    {
        return make_status( Errc::Invalid, "track_a2_aggregate: seed set must contain all 12 kTrackA2Seeds once" );
    }
    std::vector<TrackA2SeedRow> ordered {};
    ordered.reserve( kTrackA2NumSeeds );
    for ( const uint64_t expected_seed : kTrackA2Seeds )
    {
        const auto it = std::find_if( rows.cbegin(), rows.cend(),
                                      [expected_seed]( const TrackA2SeedRow& r ) { return r.seed == expected_seed; } );
        ordered.push_back( *it );
    }
    TrackA2Report rep = aggregate_track_a2_rows( first_cfg, ordered );
    if ( !all_same_cfg )
    {
        rep.protocol_ok = false;
        rep.has_verdict = false;
    }
    out = rep;
    return Status{};
}

// --- JSON Serialization Helpers ---
inline void write_bit_budget_json( std::ostream& os )
{
    os << std::fixed << std::setprecision( 6 );
    os << R"(  "plasticity_scope": ")" << kPlasticityScope << "\",\n";
    os << "  \"bit_budget\": {\n";
    os << "    \"bin1b_bits\": " << kBitsPerSynBin1b << ",\n";
    os << "    \"int4_bits\": " << kBitsPerSynInt4 << ",\n";
    os << "    \"int16_delta_only_bits\": " << kBitsPerSynInt16DeltaOnly << ",\n";
    os << "    \"int16_delta_total_bits\": " << kBitsPerSynInt16DeltaTotal << ",\n";
    os << "    \"plastic_fraction\": " << kPlasticFractionHybrid << ",\n";
    os << "    \"hybrid_int4_bits_per_synapse\": " << kHybridBitsInt4 << ",\n";
    os << "    \"hybrid_int16_delta_bits_per_synapse\": " << kHybridBitsInt16Delta << "\n";
    os << "  },\n";
}

inline void write_bootstrap_ci_json( std::ostream& os, const PairedBootstrapCi& ci )
{
    os << std::fixed << std::setprecision( 6 );
    os << "{\"n_pairs\": " << ci.n_pairs << ", \"reps\": " << ci.reps << ", \"median_diff\": " << ci.median_diff
       << ", \"mean_diff\": " << ci.mean_diff << ", \"ci95_low\": " << ci.ci95_low
       << ", \"ci95_high\": " << ci.ci95_high << "}";
}

inline void write_track_a1_calib_json( std::ostream& os, const TrackA1CalibReport& rep )
{
    os << std::fixed << std::setprecision( 6 ) << "{\n";
    os << "  \"mode\": \"track_a1_calibrate\",\n";
    write_bit_budget_json( os );
    os << "  \"corridor\": [" << kTrackA1CalibLow << ", " << kTrackA1CalibHigh << "],\n";
    os << "  \"calibration_format\": \"fp_ref_frozen_only\",\n";
    os << "  \"found_in_corridor\": " << ( rep.found_in_corridor ? "true" : "false" ) << ",\n";
    os << R"(  "selected": {"num_words": )" << rep.selected.num_words
       << ", \"noise_flips\": " << rep.selected.noise_flips << ", \"active_hidden\": " << rep.selected.active_hidden
       << ", \"mean_fp_ref_acc\": " << rep.selected.mean_fp_ref_acc << "},\n";
    os << "  \"candidates\": [\n";
    for ( std::size_t i = 0u; i < rep.candidates.size(); ++i )
    {
        const TrackA1CalibCandidate& c = rep.candidates[i];
        os << "    {\"num_words\": " << c.num_words << ", \"noise_flips\": " << c.noise_flips
           << ", \"active_hidden\": " << c.active_hidden << ", \"mean_fp_ref_acc\": " << c.mean_fp_ref_acc
           << ", \"min_fp_ref_acc\": " << c.min_fp_ref_acc << ", \"max_fp_ref_acc\": " << c.max_fp_ref_acc
           << ", \"max_tie_rate\": " << c.max_tie_rate << ", \"safety_ok\": " << ( c.safety_ok ? "true" : "false" )
           << ", \"in_corridor\": " << ( c.in_corridor ? "true" : "false" ) << "}"
           << ( ( ( i + 1u ) < rep.candidates.size() ) ? "," : "" ) << "\n";
    }
    os << "  ]\n}\n";
}

inline void write_track_a1_report_json( std::ostream& os, const TrackA1Report& rep )
{
    os << std::fixed << std::setprecision( 6 ) << "{\n";
    os << "  \"mode\": \"track_a1\",\n";
    write_bit_budget_json( os );
    os << "  \"protocol_ok\": " << ( rep.protocol_ok ? "true" : "false" ) << ",\n";
    os << R"(  "primary_spec": {"density": )" << rep.cfg.density << ", \"train_trials\": " << rep.cfg.train_trials
       << ", \"num_words\": " << rep.cfg.num_words << ", \"noise_flips\": " << rep.cfg.noise_flips
       << ", \"active_hidden\": " << rep.cfg.active_hidden << ", \"num_seeds\": " << rep.cfg.seeds.size()
       << ", \"fp_ref_corridor\": [" << kTrackA1CalibLow << ", " << kTrackA1CalibHigh << "]"
       << ", \"win_min_median_diff\": " << kTrackA1WinMinMedianDiff
       << ", \"win_min_ci95_low\": " << kTrackA1WinMinCiLow << "},\n";
    if ( rep.has_verdict )
    {
        os << R"(  "verdict": ")" << track_a1_verdict_name( rep.verdict ) << "\",\n";
    }
    else
    {
        os << "  \"verdict\": null,\n";
    }
    os << "  \"all_safety_ok\": " << ( rep.all_safety_ok ? "true" : "false" ) << ",\n";
    os << "  \"primary_ci_int4_minus_bin1b\": ";
    write_bootstrap_ci_json( os, rep.primary_ci );
    os << ",\n";
    os << R"(  "informational_medians": {"informational_only": true, "bin1b_frozen": )" << rep.median_bin1b
       << ", \"int4_frozen\": " << rep.median_int4 << ", \"fp_ref_frozen\": " << rep.median_fp_ref << "},\n";
    os << "  \"seeds\": [\n";
    for ( std::size_t i = 0u; i < rep.rows.size(); ++i )
    {
        const TrackA1SeedRow& r = rep.rows[i];
        os << "    {\"seed\": " << r.seed << ", \"bin1b_acc\": " << r.bin1b.exact_acc.mean
           << ", \"int4_acc\": " << r.int4.exact_acc.mean << ", \"fp_ref_acc\": " << r.fp_ref.exact_acc.mean
           << ", \"bin1b_tie_rate\": " << r.bin1b.tie_rate << ", \"int4_tie_rate\": " << r.int4.tie_rate
           << ", \"fp_ref_tie_rate\": " << r.fp_ref.tie_rate << ", \"diff\": " << r.diff_int4_minus_bin1b
           << ", \"biophysical_ok\": " << ( r.biophysical_ok ? "true" : "false" )
           << ", \"fp_ref_tie_ok\": " << ( r.fp_ref_tie_ok ? "true" : "false" )
           << ", \"safety_ok\": " << ( r.safety_ok ? "true" : "false" ) << "}"
           << ( ( ( i + 1u ) < rep.rows.size() ) ? "," : "" ) << "\n";
    }
    os << "  ]\n}\n";
}

inline void write_track_a2_dev_select_json( std::ostream& os, const TrackA2DevSelectReport& rep )
{
    os << std::fixed << std::setprecision( 6 ) << "{\n";
    os << "  \"mode\": \"track_a2_dev_select\",\n";
    write_bit_budget_json( os );
    os << R"(  "int4_det_step_analysis": {"active_hidden_fired": )" << rep.step_analysis.active_hidden_fired
       << ", \"scale_max\": " << rep.step_analysis.scale_max << ", \"step_int4\": " << rep.step_analysis.step_int4
       << ", \"half_step_int4\": " << rep.step_analysis.half_step_int4
       << ", \"max_single_step_dw\": " << rep.step_analysis.max_single_step_dw
       << ", \"ratio_to_half_step\": " << rep.step_analysis.ratio_to_half_step
       << ", \"dead_threshold_active\": " << rep.step_analysis.dead_threshold_active
       << ", \"det_is_dead\": " << ( rep.step_analysis.det_is_dead ? "true" : "false" ) << "},\n";
    os << R"(  "fp64_weight_stats": {"p50": )" << rep.mean_fp64_w_p50 << ", \"p99\": " << rep.mean_fp64_w_p99
       << ", \"max_abs\": " << rep.max_fp64_w_abs
       << ", \"recommended_int4_scale_max\": " << rep.recommended_int4_scale_max << "},\n";
    os << "  \"mean_active_hidden_fired\": " << rep.mean_active_hidden_fired << ",\n";
    os << R"(  "dev_means": {"fp64_plastic": )" << rep.mean_fp64_overall
       << ", \"int4_plastic_det\": " << rep.mean_int4_det_overall
       << ", \"int4_plastic_stoch\": " << rep.mean_int4_stoch_overall
       << ", \"int16_delta_plastic\": " << rep.mean_int16_delta_overall << "},\n";
    os << R"(  "selected_int4_variant": ")" << readout_plasticity_name( rep.selected_int4_variant ) << "\"\n";
    os << "}\n";
}

inline void write_track_a2_report_json( std::ostream& os, const TrackA2Report& rep )
{
    os << std::fixed << std::setprecision( 6 ) << "{\n";
    os << "  \"mode\": \"track_a2\",\n";
    write_bit_budget_json( os );
    os << "  \"protocol_ok\": " << ( rep.protocol_ok ? "true" : "false" ) << ",\n";
    os << "  \"phase2_protocol\": \"rehearsed_all_words\",\n";
    os << R"(  "decision_spec": {"selected_int4_variant": ")"
       << readout_plasticity_name( rep.cfg.selected_int4_variant )
       << R"(", "readout_int4_scale_max": )" << rep.cfg.readout_int4_scale_max
       << ", \"ci95_low_threshold\": " << kTrackA2DecisionCiLowMin
       << ", \"fp64_min_overall\": " << kTrackA2Fp64MinOverallAcc
       << ", \"fp64_min_retention_rehearsed\": " << kTrackA2Fp64MinRetentionAcc
       << ", \"num_seeds\": " << rep.cfg.seeds.size() << "},\n";
    if ( rep.has_verdict )
    {
        os << R"(  "verdict": ")" << track_a2_verdict_name( rep.verdict ) << "\",\n";
    }
    else
    {
        os << "  \"verdict\": null,\n";
    }
    os << "  \"fp64_ref_passed\": " << ( rep.fp64_ref_passed ? "true" : "false" ) << ",\n";
    os << "  \"all_safety_ok\": " << ( rep.all_safety_ok ? "true" : "false" ) << ",\n";
    os << "  \"mean_active_hidden_fired\": " << rep.mean_active_hidden_fired << ",\n";
    os << "  \"ci_overall_int4_minus_int16\": ";
    write_bootstrap_ci_json( os, rep.ci_overall );
    os << ",\n";
    os << "  \"ci_retention_rehearsed_int4_minus_int16\": ";
    write_bootstrap_ci_json( os, rep.ci_retention_rehearsed );
    os << ",\n";
    os << R"(  "medians": {"fp64_overall": )" << rep.median_fp64_overall
       << ", \"fp64_old_p2_rehearsed\": " << rep.median_fp64_old_p2_rehearsed
       << ", \"int4_overall\": " << rep.median_int4_overall
       << ", \"int4_old_p2_rehearsed\": " << rep.median_int4_old_p2_rehearsed
       << ", \"int16_overall\": " << rep.median_int16_overall
       << ", \"int16_old_p2_rehearsed\": " << rep.median_int16_old_p2_rehearsed << "},\n";
    os << R"(  "informational_no_rehearsal": {"informational_only": true, "fp64_old_p2_no_rehearsal": )"
       << rep.median_fp64_old_p2_no_rehearsal << ", \"int4_old_p2_no_rehearsal\": "
       << rep.median_int4_old_p2_no_rehearsal << ", \"int16_old_p2_no_rehearsal\": "
       << rep.median_int16_old_p2_no_rehearsal << "},\n";
    os << "  \"seeds\": [\n";
    for ( std::size_t i = 0u; i < rep.rows.size(); ++i )
    {
        const TrackA2SeedRow& r = rep.rows[i];
        os << "    {\"seed\": " << r.seed << ", \"fp64_overall\": " << r.fp64.overall_acc_p2
           << ", \"fp64_old_p2_rehearsed\": " << r.fp64.old_word_acc_p2_rehearsed
           << ", \"fp64_old_p2_no_rehearsal\": " << r.fp64.old_word_acc_p2_no_rehearsal
           << ", \"int4_overall\": " << r.int4.overall_acc_p2
           << ", \"int4_old_p2_rehearsed\": " << r.int4.old_word_acc_p2_rehearsed
           << ", \"int4_old_p2_no_rehearsal\": " << r.int4.old_word_acc_p2_no_rehearsal
           << ", \"int16_overall\": " << r.int16_delta.overall_acc_p2
           << ", \"int16_old_p2_rehearsed\": " << r.int16_delta.old_word_acc_p2_rehearsed
           << ", \"int16_old_p2_no_rehearsal\": " << r.int16_delta.old_word_acc_p2_no_rehearsal
           << ", \"biophysical_ok\": " << ( r.biophysical_ok ? "true" : "false" )
           << ", \"fp64_tie_ok\": " << ( r.fp64_tie_ok ? "true" : "false" )
           << ", \"safety_ok\": " << ( r.safety_ok ? "true" : "false" ) << "}"
           << ( ( ( i + 1u ) < rep.rows.size() ) ? "," : "" ) << "\n";
    }
    os << "  ]\n}\n";
}

inline void write_exp_a_controls_json( std::ostream& os, const ExpAControlsReport& rep )
{
    os << std::fixed << std::setprecision( 6 ) << "{\n";
    os << "  \"mode\": \"exp_a_controls\",\n";
    write_bit_budget_json( os );
    os << "  \"num_words\": " << rep.num_words << ",\n";
    os << "  \"noise_flips\": " << rep.noise_flips << ",\n";
    os << "  \"active_hidden\": " << rep.active_hidden << ",\n";
    os << "  \"chance_exact_pair\": " << rep.chance_exact_pair << ",\n";
    os << "  \"chance_word_set\": " << rep.chance_word_set << ",\n";
    os << "  \"max_control_acc\": " << rep.max_control_acc << ",\n";
    os << "  \"all_controls_near_chance\": " << ( rep.all_controls_near_chance ? "true" : "false" ) << ",\n";
    os << "  \"rows\": [\n";
    for ( std::size_t i = 0u; i < rep.rows.size(); ++i )
    {
        const ExpAControlRow& r = rep.rows[i];
        os << R"(    {"control": ")" << run_mode_name( r.mode ) << R"(", "seed": )" << r.seed
           << ", \"exact_acc\": " << r.eval.exact_acc.mean << ", \"ci95_low\": " << r.eval.exact_acc.low
           << ", \"ci95_high\": " << r.eval.exact_acc.high << ", \"tie_rate\": " << r.eval.tie_rate
           << ", \"weights_changed\": " << ( r.weights_changed ? "true" : "false" )
           << ", \"safety_ok\": " << ( r.safety_ok ? "true" : "false" ) << "}"
           << ( ( ( i + 1u ) < rep.rows.size() ) ? "," : "" ) << "\n";
    }
    os << "  ]\n}\n";
}

}  // namespace speech_00a
