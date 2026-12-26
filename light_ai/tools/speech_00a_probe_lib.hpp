// SPDX-License-Identifier: MIT
// tools/speech_00a_probe_lib.hpp
// PR-SPEECH-00a (Experiment A): CPU 2-unit sequence learnability & local synapse type benchmark.
// Implements Entry 096 mandatory fixes:
//   1. Target words (0,1), (0,3), (2,1), (2,3) + separate step2_given_step1_acc reporting.
//   2. Baselines 6.25% (1/16), 25% (word set), 50% (one step); PASS requires Wilson 95% CI low > 50%.
//   3. Fresh deterministic noise on every train and eval trial (no static held-out pair reuse).
//   4. Two-stage sieve (Stage 1: 4 types x p=0.10 x seed1 x lesson+shuffled; Stage 2: winner + Bin1bFrozen
//      across all 3 seeds, densities 0.10/0.30, and 4 modes) with pre-locked selection rule and full 96-cell matrix.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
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
inline constexpr uint16_t kHiddenBegin = 64u;
inline constexpr uint16_t kHiddenCount = 128u;
inline constexpr uint16_t kMotorBegin = 192u;
inline constexpr uint16_t kMotorGroups = 4u;
inline constexpr uint16_t kMotorPerGroup = 16u;
inline constexpr uint32_t kNumWords = 4u;
inline constexpr uint32_t kNumOrderedPairs = 16u;
inline constexpr uint32_t kSdrActiveBits = 16u;
inline constexpr uint32_t kDefaultNoiseFlips = 2u;

// Variant B & production STDP constants (never tuned).
inline constexpr double kTauSynMs = 5.0;
inline constexpr double kAxialConductance = 1.0;
inline constexpr double kBiasNa = 6.0;
inline constexpr double kDaPos = 0.25;
inline constexpr double kDaNeg = -0.25;
inline constexpr double kDaLearnRate = 0.02;
inline constexpr double kWeightMin = 0.01;
inline constexpr double kWeightMax = 4.0;
inline constexpr double kInt4Scale = 7.0;
inline constexpr double kQ88Scale = 256.0;
inline constexpr double kZ95 = 1.96;

// Pre-locked baselines and criteria (Entry 096 + speech_opyty_neona.md).
inline constexpr double kBaselineRandom16 = 1.0 / 16.0;
inline constexpr double kBaselineWordSet4 = 0.25;
inline constexpr double kBaselineOneStep2 = 0.50;
inline constexpr double kPassExactAccMin = 0.75;
inline constexpr double kPassCiLowMin = 0.50;
inline constexpr double kPassEntropyMinBits = 1.5;
inline constexpr double kPassCtrlExactMax = 0.12;
inline constexpr double kPassCtrlStepMax = 0.32;
inline constexpr double kKillExactAccMax = 0.30;
inline constexpr double kKillEntropyMinBits = 0.8;
inline constexpr uint32_t kKillMinUniquePairs = 2u;
inline constexpr double kMaxIonDrift = 1e-9;
inline constexpr double kPartialGrowthExtend = 0.08;

inline constexpr uint64_t kSeed1 = 0xA0B1C2D3E4F50617uLL;
inline constexpr uint64_t kSeed2 = 0x1111111111111111uLL;
inline constexpr uint64_t kSeed3 = 0x2222222222222222uLL;
inline constexpr double kDensityLow = 0.10;
inline constexpr double kDensityHigh = 0.30;

inline constexpr uint32_t kDefaultTrainTrials = 8000u;
inline constexpr uint32_t kDefaultEvalPerWord = 200u;
inline constexpr uint32_t kDefaultStepWindows = 4u;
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

enum class Verdict : uint8_t
{
    SkippedSieve = 0u,
    Pass = 1u,
    PartialNeedLongerRun = 2u,
    PartialNeedLongerTag = 3u,
    PartialPlateauFail = 4u,
    Kill = 5u,
    Control = 6u,
    Stage1Evaluated = 7u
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
    WilsonInterval exact_pair_acc {};
    WilsonInterval step1_acc {};
    WilsonInterval step2_acc {};
    WilsonInterval step2_given_step1_acc {};
    double entropy_bits = 0.0;
    double ion_drift_max = 0.0;
    uint32_t seizure_count = 0u;
    std::array<uint32_t, kNumOrderedPairs> pair_hist {};
};

struct CellConfig
{
    ConnectionType conn_type = ConnectionType::Bin1bFrozen;
    double density = kDensityLow;
    uint64_t seed = kSeed1;
    RunMode mode = RunMode::Lesson;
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
    uint64_t weight_hash = 0u;
    Verdict verdict = Verdict::SkippedSieve;
};

struct SieveSelection
{
    bool valid = false;
    ConnectionType winner = ConnectionType::Bin1bFrozen;
    double winner_margin = -1.0;
    std::array<double, 4> margins { -1.0, -1.0, -1.0, -1.0 };
};

struct SieveRunConfig
{
    uint32_t train_trials = kDefaultTrainTrials;
    uint32_t eval_per_word = kDefaultEvalPerWord;
    uint32_t step_windows = kDefaultStepWindows;
    uint32_t noise_flips = kDefaultNoiseFlips;
    std::string json_out_path {};
};

struct SieveReport
{
    SieveSelection selection {};
    std::vector<CellResult> cells {};
};

struct LocalEdge
{
    uint16_t pre = 0u;
    uint16_t post = 0u;
    int8_t base_q = 0;
    int16_t delta_q88 = 0;
    double elig = 0.0;
    double frac_accum = 0.0;
};

struct LocalSynapsePool
{
    ConnectionType conn_type = ConnectionType::Bin1bFrozen;
    double density = kDensityLow;
    std::vector<LocalEdge> edges {};
    std::vector<double> readout_w {};
    std::vector<double> readout_elig {};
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
        case Verdict::Kill:
            return "KILL";
        case Verdict::Control:
            return "CONTROL";
        case Verdict::Stage1Evaluated:
            return "STAGE1_EVALUATED";
    }
    return "UNKNOWN";
}

// Local header-only Wilson 95% CI: vision_microbench::wilson_ci_95 and audio::compute_wilson_95_ci
// live in heavy subsystem .cpp units (vision/audio stacks); kept header-only here to avoid pulling them in.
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

// Entry 096 fix #3: generates fresh deterministic noise on every trial_idx (train or eval).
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

inline int8_t quantize_int4_signed( const double val ) noexcept
{
    const double clamped = std::clamp( val, -1.0, 1.0 );
    const long q = std::lround( clamped * kInt4Scale );
    return static_cast<int8_t>( std::clamp( q, -7L, 7L ) );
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

inline void init_local_synapse_pool( const ConnectionType conn_type,
                                     const double density,
                                     const uint64_t seed,
                                     LocalSynapsePool& out )
{
    out.conn_type = conn_type;
    out.density = density;
    out.edges.clear();
    uint64_t rng = seed ^ 0xA5A5A5A55A5A5A5AuLL;
    const uint32_t fanout = std::max( 1u, static_cast<uint32_t>( std::lround( density * kPoolNeurons ) ) );
    out.edges.reserve( static_cast<std::size_t>( kHiddenCount ) * fanout );
    for ( uint16_t post = kHiddenBegin; post < ( kHiddenBegin + kHiddenCount ); ++post )
    {
        for ( uint32_t k = 0u; k < fanout; ++k )
        {
            const uint16_t pre = static_cast<uint16_t>( splitmix64_next( rng ) % ( kHiddenBegin + kHiddenCount ) );
            const int32_t raw = static_cast<int32_t>( splitmix64_next( rng ) % 15uLL ) - 7;
            LocalEdge e {};
            e.pre = pre;
            e.post = post;
            e.base_q = ( conn_type == ConnectionType::Bin1bFrozen ) ? ( ( raw >= 0 ) ? 1 : -1 )
                                                                    : static_cast<int8_t>( raw );
            out.edges.push_back( e );
        }
    }
    const std::size_t readout_count = static_cast<std::size_t>( kHiddenCount ) * kMotorGroups;
    out.readout_w.assign( readout_count, 0.5 );
    out.readout_elig.assign( readout_count, 0.0 );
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

inline Status init_biocore_256( biocore::CpuNeonFp64Backend& backend )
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
    return backend.set_axial_conductance( kAxialConductance );
}

inline void apply_local_da_stdp( LocalSynapsePool& pool,
                                 const double da_delta,
                                 const bool gate_open ) noexcept
{
    if ( ( !gate_open ) || ( da_delta == 0.0 ) )
    {
        return;
    }
    const double step = kDaLearnRate * da_delta;
    for ( std::size_t i = 0u; i < pool.readout_w.size(); ++i )
    {
        pool.readout_w[i] = std::clamp( pool.readout_w[i] + ( step * pool.readout_elig[i] ), kWeightMin, kWeightMax );
        pool.readout_elig[i] = 0.0;
    }
    if ( pool.conn_type == ConnectionType::Int4Plastic )
    {
        const double q_step = 1.0 / kInt4Scale;
        for ( LocalEdge& e : pool.edges )
        {
            e.frac_accum = std::clamp( e.frac_accum + ( step * e.elig ), -1.0, 1.0 );
            if ( std::fabs( e.frac_accum ) >= q_step )
            {
                const int64_t ticks = static_cast<int64_t>( std::trunc( e.frac_accum / q_step ) );
                const int64_t next_q = std::clamp<int64_t>( static_cast<int64_t>( e.base_q ) + ticks, -7, 7 );
                e.base_q = static_cast<int8_t>( next_q );
                e.frac_accum -= static_cast<double>( ticks ) * q_step;
            }
            e.elig = 0.0;
        }
        return;
    }
    if ( pool.conn_type == ConnectionType::Int16Delta )
    {
        for ( LocalEdge& e : pool.edges )
        {
            const double cur_delta = static_cast<double>( e.delta_q88 ) / kQ88Scale;
            const double next_delta = std::clamp( cur_delta + ( step * e.elig ), -2.0, 2.0 );
            e.delta_q88 = static_cast<int16_t>( std::lround( next_delta * kQ88Scale ) );
            e.elig = 0.0;
        }
    }
}

inline void build_window_currents( const LocalSynapsePool& pool,
                                   const uint64_t sensory_mask,
                                   const std::array<double, kPoolNeurons>& prev_active,
                                   std::array<float, kPoolNeurons>& currents ) noexcept
{
    currents.fill( 0.0f );
    for ( uint16_t n = 0u; n < kSensoryCount; ++n )
    {
        if ( ( sensory_mask & ( 1uLL << n ) ) != 0uLL )
        {
            currents[n] = static_cast<float>( kBiasNa );
        }
    }
    for ( const LocalEdge& e : pool.edges )
    {
        if ( prev_active[e.pre] > 0.0 )
        {
            currents[e.post] += static_cast<float>( 0.25 * effective_edge_weight( e, pool.conn_type ) );
        }
    }
    for ( uint16_t h = 0u; h < kHiddenCount; ++h )
    {
        const uint16_t hn = static_cast<uint16_t>( kHiddenBegin + h );
        if ( prev_active[hn] <= 0.0 )
        {
            continue;
        }
        for ( uint16_t g = 0u; g < kMotorGroups; ++g )
        {
            const double rw = pool.readout_w[( static_cast<std::size_t>( h ) * kMotorGroups ) + g];
            const uint16_t mn = static_cast<uint16_t>( kMotorBegin + ( g * kMotorPerGroup ) + ( h % kMotorPerGroup ) );
            currents[mn] += static_cast<float>( 0.35 * rw );
        }
    }
}

inline void update_step_eligibility( LocalSynapsePool& pool,
                                     const std::array<double, kPoolNeurons>& prev_active,
                                     const uint8_t chosen_unit ) noexcept
{
    for ( LocalEdge& e : pool.edges )
    {
        if ( ( prev_active[e.pre] > 0.2 ) && ( prev_active[e.post] > 0.2 ) )
        {
            e.elig = std::clamp( e.elig + 0.5, -2.0, 2.0 );
        }
    }
    for ( uint16_t h = 0u; h < kHiddenCount; ++h )
    {
        const uint16_t hn = static_cast<uint16_t>( kHiddenBegin + h );
        if ( prev_active[hn] > 0.2 )
        {
            const std::size_t idx = ( static_cast<std::size_t>( h ) * kMotorGroups ) + chosen_unit;
            pool.readout_elig[idx] = std::clamp( pool.readout_elig[idx] + 0.5, -2.0, 2.0 );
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
                                  uint64_t& tie_rng ) noexcept
{
    const uint32_t max_val = *std::max_element( group_spikes.cbegin(), group_spikes.cend() );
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
    if ( tied_count <= 1u )
    {
        return tied[0];
    }
    return tied[static_cast<std::size_t>( splitmix64_next( tie_rng ) % tied_count )];
}

inline void init_motor_step_state( const uint64_t sensory_mask,
                                   const uint8_t step_idx,
                                   const uint8_t prev_u1,
                                   std::array<uint16_t, kPoolNeurons>& idxs,
                                   std::array<double, kPoolNeurons>& prev_active ) noexcept
{
    for ( uint16_t n = 0u; n < kPoolNeurons; ++n )
    {
        idxs[n] = n;
        prev_active[n] = ( ( n < kSensoryCount ) && ( ( sensory_mask & ( 1uLL << n ) ) != 0uLL ) ) ? 1.0 : 0.0;
    }
    if ( step_idx == 1u )
    {
        const uint16_t ctx_base = static_cast<uint16_t>( kHiddenBegin + ( static_cast<uint16_t>( prev_u1 ) * 8u ) );
        for ( uint16_t j = 0u; j < 8u; ++j )
        {
            prev_active[ctx_base + j] = 1.0;
        }
    }
}

inline void accumulate_window_spikes( const std::vector<uint32_t>& spikes,
                                      std::array<double, kPoolNeurons>& prev_active,
                                      std::array<uint32_t, kMotorGroups>& group_spikes ) noexcept
{
    for ( uint16_t n = 0u; n < kPoolNeurons; ++n )
    {
        prev_active[n] = ( spikes[n] > 0u ) ? 1.0 : ( 0.5 * prev_active[n] );
    }
    for ( uint16_t g = 0u; g < kMotorGroups; ++g )
    {
        for ( uint16_t k = 0u; k < kMotorPerGroup; ++k )
        {
            const std::size_t spike_idx =
                static_cast<std::size_t>( kMotorBegin ) + ( static_cast<std::size_t>( g ) * kMotorPerGroup ) + k;
            group_spikes[g] += spikes[spike_idx];
        }
    }
}

inline Status run_motor_step( biocore::CpuNeonFp64Backend& backend,
                              const LocalSynapsePool& pool,
                              LocalSynapsePool* const elig_pool,
                              const uint64_t sensory_mask,
                              const uint8_t step_idx,
                              const uint8_t prev_u1,
                              const uint32_t step_windows,
                              uint64_t& tie_rng,
                              uint8_t& out_unit,
                              double& io_ion_drift_max,
                              uint32_t& io_seizures )
{
    std::array<uint16_t, kPoolNeurons> idxs {};
    std::array<float, kPoolNeurons> currents {};
    std::array<uint32_t, kMotorGroups> group_spikes {};
    std::array<double, kPoolNeurons> prev_active {};
    init_motor_step_state( sensory_mask, step_idx, prev_u1, idxs, prev_active );
    double local_drift = io_ion_drift_max;
    uint32_t local_seizures = io_seizures;
    for ( uint32_t w = 0u; w < step_windows; ++w )
    {
        build_window_currents( pool, sensory_mask, prev_active, currents );
        biocore::FastStepConfig fcfg {};
        fcfg.fused_k = kDefaultFusedK;
        fcfg.da_stdp_gate = 0u;
        biocore::SensorySpikeBatch batch {};
        batch.neuron_indices = idxs.data();
        batch.neuron_count = kPoolNeurons;
        batch.input_currents_na = currents.data();
        batch.current_count = kPoolNeurons;
        biocore::FastStepMetrics fm {};
        const Status st = backend.step_fused( fcfg, batch, -1, -1, fm );
        if ( !st.ok() )
        {
            return st;
        }
        local_drift = merge_ion_drift( local_drift, fm.ion_drift_max, local_seizures );
        if ( ( fm.nan_inf_detected != 0u ) || ( fm.spike_count > ( kPoolNeurons * kDefaultFusedK ) ) )
        {
            ++local_seizures;
        }
        const std::vector<uint32_t>& spikes = backend.last_step_neuron_spikes_view();
        if ( spikes.size() < kPoolNeurons )
        {
            return make_status( Errc::Failed, "biocore spike view smaller than kPoolNeurons" );
        }
        accumulate_window_spikes( spikes, prev_active, group_spikes );
    }
    out_unit = select_motor_unit( group_spikes, tie_rng );
    io_ion_drift_max = local_drift;
    io_seizures = local_seizures;
    if ( elig_pool != nullptr )
    {
        update_step_eligibility( *elig_pool, prev_active, out_unit );
    }
    return Status{};
}

inline Status run_motor_pair( biocore::CpuNeonFp64Backend& backend,
                              const LocalSynapsePool& pool,
                              LocalSynapsePool* const elig_pool,
                              const uint64_t noisy_mask,
                              const uint32_t step_windows,
                              uint64_t& tie_rng,
                              uint8_t& out_u1,
                              uint8_t& out_u2,
                              double& io_ion_drift_max,
                              uint32_t& io_seizures )
{
    const Status s1 = run_motor_step( backend, pool, elig_pool, noisy_mask, 0u, 0u, step_windows, tie_rng, out_u1,
                                      io_ion_drift_max, io_seizures );
    if ( !s1.ok() )
    {
        return s1;
    }
    return run_motor_step( backend, pool, elig_pool, noisy_mask, 1u, out_u1, step_windows, tie_rng, out_u2,
                           io_ion_drift_max, io_seizures );
}

inline void record_eval_trial( const uint8_t pred_u1,
                               const uint8_t pred_u2,
                               const WordTarget target,
                               EvalMetrics& res ) noexcept
{
    ++res.total_trials;
    ++res.pair_hist[( static_cast<uint32_t>( pred_u1 ) * kMotorGroups ) + pred_u2];
    const bool ok1 = ( pred_u1 == target.u1 );
    const bool ok2 = ( pred_u2 == target.u2 );
    const bool exact = ok1 && ok2;
    res.step1_hits += ok1 ? 1u : 0u;
    res.step2_hits += ok2 ? 1u : 0u;
    res.step2_given_step1_hits += exact ? 1u : 0u;
    res.exact_hits += exact ? 1u : 0u;
}

inline Status evaluate_cell( biocore::CpuNeonFp64Backend& backend,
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
        const WordTarget target = kTargetWords[w];
        for ( uint32_t rep = 0u; rep < cfg.eval_per_word; ++rep )
        {
            const uint64_t noisy_mask =
                sample_noisy_word_mask( templates[w], cfg.seed, eval_salt, trial_counter, cfg.noise_flips );
            ++trial_counter;
            uint8_t pred_u1 = 0u;
            uint8_t pred_u2 = 0u;
            const Status st = run_motor_pair( backend, pool, nullptr, noisy_mask, cfg.step_windows, tie_rng, pred_u1,
                                              pred_u2, res.ion_drift_max, res.seizure_count );
            if ( !st.ok() )
            {
                return st;
            }
            record_eval_trial( pred_u1, pred_u2, target, res );
        }
    }
    res.exact_pair_acc = compute_wilson_95( res.exact_hits, res.total_trials );
    res.step1_acc = compute_wilson_95( res.step1_hits, res.total_trials );
    res.step2_acc = compute_wilson_95( res.step2_hits, res.total_trials );
    res.step2_given_step1_acc = compute_wilson_95( res.step2_given_step1_hits, res.step1_hits );
    res.entropy_bits = compute_pair_entropy_bits( res.pair_hist, res.total_trials );
    res.unique_pairs_used = count_unique_pairs( res.pair_hist );
    out = res;
    return Status{};
}

// Pre-locked verdict evaluator (Entry 096 #2: PASS requires exact >= 75% AND Wilson 95% CI low > 50%).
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
    if ( ( ckpt_final.exact_pair_acc.mean < kKillExactAccMax ) ||
         ( ckpt_final.unique_pairs_used <= kKillMinUniquePairs ) ||
         ( ckpt_final.entropy_bits < kKillEntropyMinBits ) )
    {
        return Verdict::Kill;
    }
    const double max_ctrl_ci_hi = std::max(
        ctrl_shuffled.exact_pair_acc.high,
        std::max( ctrl_da_zero.exact_pair_acc.high, ctrl_gate_zero.exact_pair_acc.high ) );
    const double max_ctrl_exact = std::max(
        ctrl_shuffled.exact_pair_acc.mean,
        std::max( ctrl_da_zero.exact_pair_acc.mean, ctrl_gate_zero.exact_pair_acc.mean ) );
    const double max_ctrl_step = std::max(
        std::max( ctrl_shuffled.step1_acc.mean, ctrl_shuffled.step2_acc.mean ),
        std::max( std::max( ctrl_da_zero.step1_acc.mean, ctrl_da_zero.step2_acc.mean ),
                  std::max( ctrl_gate_zero.step1_acc.mean, ctrl_gate_zero.step2_acc.mean ) ) );
    const bool controls_ok = ( max_ctrl_exact <= kPassCtrlExactMax ) &&
                             ( max_ctrl_step <= kPassCtrlStepMax ) &&
                             ( ckpt_final.exact_pair_acc.low > max_ctrl_ci_hi );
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

inline bool cell_safety_ok( const CellResult& r ) noexcept
{
    return std::isfinite( r.ion_drift_max ) && ( r.ion_drift_max <= kMaxIonDrift ) && ( r.seizure_count == 0u );
}

// Pre-locked Stage-1 sieve selection rule (Entry 096 #4).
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
        if ( ( !les.executed ) || ( !shf.executed ) )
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

inline double compute_trial_da( const RunMode mode, const bool exact ) noexcept
{
    if ( mode == RunMode::DaZero )
    {
        return 0.0;
    }
    return exact ? kDaPos : kDaNeg;
}

inline Status run_eval_checkpoint( biocore::CpuNeonFp64Backend& backend,
                                   const LocalSynapsePool& pool,
                                   const std::array<uint64_t, kNumWords>& templates,
                                   const CellConfig& cfg,
                                   const uint64_t eval_salt,
                                   EvalMetrics& ckpt_out,
                                   double& io_ion_drift_max,
                                   uint32_t& io_seizures )
{
    const Status st = evaluate_cell( backend, pool, templates, cfg, eval_salt, ckpt_out );
    if ( !st.ok() )
    {
        return st;
    }
    io_ion_drift_max = merge_ion_drift( io_ion_drift_max, ckpt_out.ion_drift_max, io_seizures );
    io_seizures += ckpt_out.seizure_count;
    return Status{};
}

inline Status run_train_trial( biocore::CpuNeonFp64Backend& backend,
                               LocalSynapsePool& pool,
                               const std::array<uint64_t, kNumWords>& templates,
                               const CellConfig& cfg,
                               const uint32_t trial_idx,
                               uint64_t& train_rng,
                               uint64_t& tie_rng,
                               double& io_ion_drift_max,
                               uint32_t& io_seizures )
{
    const uint32_t word_idx = static_cast<uint32_t>( splitmix64_next( train_rng ) % kNumWords );
    const uint32_t target_idx = ( cfg.mode == RunMode::Shuffled )
                                    ? static_cast<uint32_t>( splitmix64_next( train_rng ) % kNumWords )
                                    : word_idx;
    const WordTarget target = kTargetWords[target_idx];
    const uint64_t noisy =
        sample_noisy_word_mask( templates[word_idx], cfg.seed, 0x3333uLL, trial_idx, cfg.noise_flips );
    uint8_t u1 = 0u;
    uint8_t u2 = 0u;
    const Status st = run_motor_pair( backend, pool, &pool, noisy, cfg.step_windows, tie_rng, u1, u2,
                                      io_ion_drift_max, io_seizures );
    if ( !st.ok() )
    {
        return st;
    }
    const bool exact = ( u1 == target.u1 ) && ( u2 == target.u2 );
    apply_local_da_stdp( pool, compute_trial_da( cfg.mode, exact ), cfg.mode != RunMode::GateZero );
    return Status{};
}

inline Status run_single_cell( const CellConfig& cfg, CellResult& out )
{
    CellResult res {};
    res.cfg = cfg;
    biocore::CpuNeonFp64Backend backend {};
    const Status init_st = init_biocore_256( backend );
    if ( !init_st.ok() )
    {
        return init_st;
    }
    LocalSynapsePool pool {};
    init_local_synapse_pool( cfg.conn_type, cfg.density, cfg.seed, pool );
    std::array<uint64_t, kNumWords> templates {};
    for ( uint32_t w = 0u; w < kNumWords; ++w )
    {
        templates[w] = make_word_template_mask( w, cfg.seed );
    }
    uint64_t train_rng = cfg.seed ^ 0x13579BDF2468ACE0uLL;
    uint64_t tie_rng = cfg.seed ^ 0xF0E1D2C3B4A59687uLL;
    const uint32_t mid_trial = std::max<uint32_t>( 1u, cfg.train_trials / 2u );
    for ( uint32_t tr = 0u; tr < cfg.train_trials; ++tr )
    {
        const Status tr_st = run_train_trial( backend, pool, templates, cfg, tr, train_rng, tie_rng,
                                              res.ion_drift_max, res.seizure_count );
        if ( !tr_st.ok() )
        {
            return tr_st;
        }
        if ( ( tr + 1u ) == mid_trial )
        {
            const Status em = run_eval_checkpoint( backend, pool, templates, cfg, 0x7777uLL, res.ckpt_mid,
                                                   res.ion_drift_max, res.seizure_count );
            if ( !em.ok() )
            {
                return em;
            }
        }
    }
    const Status ef = run_eval_checkpoint( backend, pool, templates, cfg, 0x9999uLL, res.ckpt_final,
                                           res.ion_drift_max, res.seizure_count );
    if ( !ef.ok() )
    {
        return ef;
    }
    res.weight_hash = hash_local_pool( pool );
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
        c.density = kDensityLow;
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
                                     const uint64_t seed,
                                     const std::array<CellResult, 4>& s1_lesson,
                                     const std::array<CellResult, 4>& s1_shuffled,
                                     std::vector<CellResult>& out_cells )
{
    std::array<CellResult, 4> mode_res {};
    const bool is_s1_grid = ( dens == kDensityLow ) && ( seed == kSeed1 );
    for ( std::size_t m = 0u; m < 4u; ++m )
    {
        CellConfig cc {};
        cc.conn_type = kAllConnTypes[conn_idx];
        cc.density = dens;
        cc.seed = seed;
        cc.mode = kAllModes[m];
        cc.train_trials = cfg.train_trials;
        cc.eval_per_word = cfg.eval_per_word;
        cc.step_windows = cfg.step_windows;
        cc.noise_flips = cfg.noise_flips;
        if ( is_s1_grid && ( m <= 1u ) )
        {
            mode_res[m] = ( m == 0u ) ? s1_lesson[conn_idx] : s1_shuffled[conn_idx];
            continue;
        }
        if ( !selected )
        {
            mode_res[m].cfg = cc;
            mode_res[m].executed = false;
            mode_res[m].verdict = Verdict::SkippedSieve;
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

inline Status run_sieve_experiment( const SieveRunConfig& cfg, SieveReport& out )
{
    SieveReport rep {};
    std::array<CellResult, 4> s1_lesson {};
    std::array<CellResult, 4> s1_shuffled {};
    const Status s1_st = run_stage1_sieve( cfg, s1_lesson, s1_shuffled );
    if ( !s1_st.ok() )
    {
        return s1_st;
    }
    rep.selection = select_sieve_winner( s1_lesson, s1_shuffled );
    for ( std::size_t ci = 0u; ci < 4u; ++ci )
    {
        const ConnectionType ct = kAllConnTypes[ci];
        const bool selected = rep.selection.valid &&
                              ( ( ct == ConnectionType::Bin1bFrozen ) || ( ct == rep.selection.winner ) );
        for ( const double dens : kAllDensities )
        {
            for ( const uint64_t seed : kAllSeeds )
            {
                const Status gst = run_stage2_mode_group(
                    cfg, ci, selected, dens, seed, s1_lesson, s1_shuffled, rep.cells );
                if ( !gst.ok() )
                {
                    return gst;
                }
            }
        }
    }
    out = std::move( rep );
    return Status{};
}

inline void write_report_json( std::ostream& os, const SieveReport& rep )
{
    os << std::fixed << std::setprecision( 6 );
    os << "{\n";
    os << "  \"experiment\": \"PR-SPEECH-00a\",\n";
    os << "  \"words\": [[0,1],[0,3],[2,1],[2,3]],\n";
    os << R"(  "baselines": {"random_16": )" << kBaselineRandom16
       << ", \"word_set_4\": " << kBaselineWordSet4
       << ", \"one_step_2\": " << kBaselineOneStep2 << "},\n";
    os << "  \"pass_ci_low_min\": " << kPassCiLowMin << ",\n";
    os << R"(  "sieve_winner": ")" << conn_type_name( rep.selection.winner ) << "\",\n";
    os << "  \"sieve_winner_margin\": " << rep.selection.winner_margin << ",\n";
    os << "  \"cells\": [\n";
    for ( std::size_t i = 0u; i < rep.cells.size(); ++i )
    {
        const CellResult& c = rep.cells[i];
        os << R"(    {"conn_type":")" << conn_type_name( c.cfg.conn_type )
           << R"(","density":)" << c.cfg.density
           << R"(,"seed":"0x)" << std::hex << c.cfg.seed << std::dec << "\""
           << R"(,"mode":")" << run_mode_name( c.cfg.mode ) << "\""
           << ",\"executed\":" << ( c.executed ? "true" : "false" )
           << ",\"exact_pair_acc\":" << c.ckpt_final.exact_pair_acc.mean
           << ",\"exact_ci95_low\":" << c.ckpt_final.exact_pair_acc.low
           << ",\"exact_ci95_high\":" << c.ckpt_final.exact_pair_acc.high
           << ",\"step1_acc\":" << c.ckpt_final.step1_acc.mean
           << ",\"step2_acc\":" << c.ckpt_final.step2_acc.mean
           << ",\"step2_given_step1_acc\":" << c.ckpt_final.step2_given_step1_acc.mean
           << ",\"entropy_bits\":" << c.ckpt_final.entropy_bits
           << ",\"ion_drift_max\":" << std::scientific << c.ion_drift_max << std::fixed
           << ",\"seizures\":" << c.seizure_count
           << R"(,"verdict":")" << verdict_name( c.verdict ) << "\"}";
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
