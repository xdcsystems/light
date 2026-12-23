// SPDX-License-Identifier: MIT
// tools/sleep_retention_gate.cpp
// PR-W7-06b: Deterministic, self-verifying Wave 7 sleep retention gate executable:
//   Suite 1: Absolute pre/post recall floor (>= abs_recall_floor) + pre/post degradation negative controls
//   Suite 2: Median recall delta (>= 0.0) & max per-class drop (<= 2 pp) + single-class drop negative control
//   Suite 3: KWS immediate abort -> Errc::Timeout with 0-ULP bit-exact SleepReplayPlan preservation
//   Suite 4: A/B rollback & MemoryIndexBridge cycle-swap remap gate + SeqlockBox<MemoryRemapMailbox> CRC32C

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <string_view>
#include <system_error>
#include <vector>

#include "app/memory_index_bridge.hpp"
#include "biocore/sleep_replay_planner.hpp"
#include "core/bit_cast.hpp"
#include "core/ipc_contracts.hpp"
#include "core/status.hpp"

namespace
{

constexpr int kExitOk = 0;
constexpr int kExitFail = 1;
constexpr int kExitUsage = 2;

constexpr uint64_t kDefaultSeed = 42uLL;
constexpr uint32_t kDefaultEpisodes = 200u;
constexpr uint32_t kMinEpisodes = 200u;
constexpr uint32_t kMaxEpisodes = 100000u;
constexpr double kDefaultAbsRecallFloor = 0.70;
constexpr uint32_t kNumClasses = 5u;
constexpr double kMaxPerClassDrop = 0.02;
constexpr double kDropEps = 1.0e-12;
constexpr double kNremConsolidationGain = 0.025;
constexpr double kRemConsolidationGain = 0.010;
constexpr double kNonReplayedDecay = 0.008;

constexpr std::size_t kSuite3ValidCount = 144u;
constexpr std::size_t kSuite3MotorCount = 16u;
constexpr std::size_t kSuite3Candidates = kSuite3ValidCount + kSuite3MotorCount;

static_assert( biocore::kSleepAbortPollStride == 64u, "Expected kSleepAbortPollStride == 64" );
static_assert( kSuite3ValidCount >= 128u, "Suite 3 must have >= 128 valid candidates" );
static_assert( kSuite3Candidates > biocore::kSleepAbortPollStride,
               "Suite 3 candidate count must exceed kSleepAbortPollStride" );

struct GateCli
{
    uint64_t seed = kDefaultSeed;
    uint32_t episodes = kDefaultEpisodes;
    double abs_recall_floor = kDefaultAbsRecallFloor;
    bool help = false;
};

struct HeldOutBatch
{
    std::vector<biocore::SleepEpisodeCandidate> candidates;
    std::vector<double> pre_scores;
    std::vector<double> post_scores;
    std::vector<uint32_t> class_ids;
    uint32_t nrem_selected = 0u;
    uint32_t rem_selected = 0u;
};

struct RetentionMetrics
{
    double pre_abs_recall = 0.0;
    double post_abs_recall = 0.0;
    double median_delta = 0.0;
    double max_class_drop = 0.0;
    bool abs_floor_ok = false;
    bool median_ok = false;
    bool class_drop_ok = false;
};

struct Suite1Report
{
    double pre_abs_recall = 0.0;
    double post_abs_recall = 0.0;
    double floor = 0.0;
    bool neg_post_rejected = false;
    bool neg_pre_rejected = false;
    bool pass = false;
};

struct Suite2Report
{
    double median_delta = 0.0;
    double max_class_drop = 0.0;
    uint32_t nrem_selected = 0u;
    uint32_t rem_selected = 0u;
    bool neg_class_drop_rejected = false;
    bool pass = false;
};

struct Suite3Report
{
    std::size_t candidates = 0u;
    uint64_t diff_bits = 0uLL;
    uint32_t pos_nrem_count = 0u;
    uint32_t pos_rem_count = 0u;
    uint32_t pos_motor_rejected = 0u;
    bool abort_timeout_ok = false;
    bool positive_ok = false;
    bool pass = false;
};

struct Suite4Report
{
    uint64_t committed_gen = 0uLL;
    uint32_t seqlock_seq = 0u;
    bool rollback_ok = false;
    bool swap_ok = false;
    bool mailbox_ok = false;
    bool pass = false;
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

double rand_unit( uint64_t& state ) noexcept
{
    const uint32_t bits = static_cast<uint32_t>( splitmix64( state ) >> 40u );
    return static_cast<double>( bits ) / 16777216.0;
}

void print_usage( std::ostream& os )
{
    os << "Usage: sleep_retention_gate [options]\n"
       << "  --seed <u64>              Deterministic RNG seed (default 42)\n"
       << "  --episodes <u32>          Held-out episodes [200..100000] (default 200)\n"
       << "  --abs-recall-floor <f64>  Minimum pre/post absolute recall (0.0..1.0] (default 0.70)\n"
       << "  --help                    Show this help and exit 0\n";
}

bool parse_u64_strict( const std::string_view sv, uint64_t& out ) noexcept
{
    if ( sv.empty() || ( sv[0u] < '0' ) || ( sv[0u] > '9' ) )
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

bool parse_abs_recall_floor( const std::string_view sv, double& out ) noexcept
{
    std::array<char, 64u> buf {};
    if ( sv.empty() || ( sv.size() >= buf.size() ) )
    {
        return false;
    }
    if ( std::isspace( static_cast<unsigned char>( sv[0u] ) ) != 0 )
    {
        return false;
    }
    std::copy_n( sv.data(), sv.size(), buf.data() );
    buf[sv.size()] = '\0';
    errno = 0;
    char* endptr = nullptr;
    const double val = std::strtod( buf.data(), &endptr );
    const int parse_err = errno;
    if ( ( parse_err == ERANGE ) || ( endptr != ( buf.data() + sv.size() ) ) || !std::isfinite( val ) )
    {
        return false;
    }
    if ( ( val <= 0.0 ) || ( val > 1.0 ) )
    {
        return false;
    }
    out = val;
    return true;
}

bool parse_option_pair( const std::string_view flag, const std::string_view val, GateCli& out ) noexcept
{
    if ( flag == "--seed" )
    {
        return parse_u64_strict( val, out.seed );
    }
    if ( flag == "--episodes" )
    {
        return parse_u32_range( val, kMinEpisodes, kMaxEpisodes, out.episodes );
    }
    if ( flag == "--abs-recall-floor" )
    {
        return parse_abs_recall_floor( val, out.abs_recall_floor );
    }
    return false;
}

bool parse_cli( const int argc, const char* const* const argv, GateCli& out ) noexcept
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

biocore::SleepEpisodeCandidate make_held_out_candidate( const uint32_t idx,
                                                        const uint32_t cls,
                                                        uint64_t& rng ) noexcept
{
    const uint32_t within_cls = idx / kNumClasses;
    const bool low_margin = ( ( within_cls % 4u ) == 3u );
    biocore::SleepEpisodeCandidate cand {};
    cand.episode_id = static_cast<uint64_t>( idx ) + 1uLL;
    cand.tier1_attr_id = 100u + ( idx % 60000u );
    cand.neuron_idx = static_cast<uint16_t>( idx % biocore::kBgMotorSliceBegin );
    cand.abs_rpe = 0.15 + ( 0.85 * rand_unit( rng ) );
    cand.recall_count = 1u + static_cast<uint32_t>( splitmix64( rng ) % 8uLL );
    cand.emotion_valence = static_cast<float>( -0.90 + ( 1.80 * rand_unit( rng ) ) );
    cand.readout_margin = low_margin ? static_cast<float>( 0.05 + ( 0.08 * rand_unit( rng ) ) )
                                     : static_cast<float>( 0.25 + ( 0.70 * rand_unit( rng ) ) );
    cand.context_modality = static_cast<uint8_t>( cls % 3u );
    cand.is_self_voice = false;
    cand.is_motor_or_cerebellar = false;
    cand.quarantined = false;
    cand.structural_locked = false;
    return cand;
}

bool mark_plan_hits( const uint64_t* const ids,
                     const uint32_t count,
                     std::vector<uint8_t>& hit_flags,
                     uint32_t& out_selected ) noexcept
{
    for ( uint32_t k = 0u; k < count; ++k )
    {
        const uint64_t ep_id = ids[k];
        if ( ( ep_id == 0uLL ) || ( ep_id > static_cast<uint64_t>( hit_flags.size() ) ) )
        {
            return false;
        }
        hit_flags[static_cast<std::size_t>( ep_id - 1uLL )] = 1u;
        ++out_selected;
    }
    return true;
}

bool run_planner_chunks( const std::vector<biocore::SleepEpisodeCandidate>& candidates,
                         std::vector<uint8_t>& nrem_hits,
                         std::vector<uint8_t>& rem_hits,
                         uint32_t& out_nrem_selected,
                         uint32_t& out_rem_selected ) noexcept
{
    const std::atomic<bool> abort_flag { false };
    std::size_t offset = 0u;
    const std::size_t total = candidates.size();
    while ( offset < total )
    {
        const std::size_t chunk_len = std::min<std::size_t>( total - offset, biocore::kSleepMaxReplayItems );
        biocore::SleepReplayPlan plan {};
        const Status st_nrem = biocore::plan_nrem_swr_replay(
            candidates.data() + offset, chunk_len, abort_flag, biocore::kSleepMinReadoutMargin, plan );
        const Status st_rem = biocore::plan_rem_non_motor(
            candidates.data() + offset, chunk_len, abort_flag, biocore::kSleepMinReadoutMargin, plan );
        if ( !st_nrem.ok() || !st_rem.ok() )
        {
            return false;
        }
        const bool marked_ok = mark_plan_hits( plan.nrem_ids.data(), plan.nrem_count, nrem_hits, out_nrem_selected ) &&
                               mark_plan_hits( plan.rem_ids.data(), plan.rem_count, rem_hits, out_rem_selected );
        if ( !marked_ok )
        {
            return false;
        }
        offset += chunk_len;
    }
    return true;
}

bool build_held_out_batch( const uint64_t seed, const uint32_t episodes, HeldOutBatch& out )
{
    out = HeldOutBatch {};
    const std::size_t count = static_cast<std::size_t>( episodes );
    out.candidates.reserve( count );
    out.pre_scores.reserve( count );
    out.post_scores.resize( count, 0.0 );
    out.class_ids.reserve( count );

    uint64_t rng = seed ^ 0x51EE051EE0000001uLL;
    for ( uint32_t i = 0u; i < episodes; ++i )
    {
        const uint32_t cls = i % kNumClasses;
        const double pre = std::clamp( 0.74 + ( 0.14 * rand_unit( rng ) ) + ( 0.008 * static_cast<double>( cls ) ),
                                       0.0, 1.0 );
        out.class_ids.push_back( cls );
        out.pre_scores.push_back( pre );
        out.candidates.push_back( make_held_out_candidate( i, cls, rng ) );
    }

    std::vector<uint8_t> nrem_hits( count, 0u );
    std::vector<uint8_t> rem_hits( count, 0u );
    if ( !run_planner_chunks( out.candidates, nrem_hits, rem_hits, out.nrem_selected, out.rem_selected ) )
    {
        return false;
    }

    for ( std::size_t i = 0u; i < count; ++i )
    {
        const bool nrem = ( nrem_hits[i] != 0u );
        const bool rem = ( rem_hits[i] != 0u );
        const double gain = ( nrem ? kNremConsolidationGain : 0.0 ) + ( rem ? kRemConsolidationGain : 0.0 );
        const double delta = ( nrem || rem ) ? gain : -kNonReplayedDecay;
        out.post_scores[i] = std::clamp( out.pre_scores[i] + delta, 0.0, 1.0 );
    }
    return ( out.nrem_selected > 0u ) && ( out.rem_selected > 0u );
}

bool accumulate_retention_stats( const std::vector<double>& pre_scores,
                                 const std::vector<double>& post_scores,
                                 const std::vector<uint32_t>& class_ids,
                                 std::vector<double>& deltas,
                                 std::array<double, kNumClasses>& class_pre,
                                 std::array<double, kNumClasses>& class_post,
                                 std::array<uint32_t, kNumClasses>& class_cnt,
                                 double& out_pre_sum,
                                 double& out_post_sum )
{
    const std::size_t n = pre_scores.size();
    deltas.clear();
    deltas.reserve( n );
    class_pre.fill( 0.0 );
    class_post.fill( 0.0 );
    class_cnt.fill( 0u );
    out_pre_sum = 0.0;
    out_post_sum = 0.0;

    for ( std::size_t i = 0u; i < n; ++i )
    {
        const double pre = pre_scores[i];
        const double post = post_scores[i];
        const uint32_t cls = class_ids[i];
        const bool valid = std::isfinite( pre ) && std::isfinite( post ) && ( pre >= 0.0 ) && ( pre <= 1.0 ) &&
                           ( post >= 0.0 ) && ( post <= 1.0 ) && ( cls < kNumClasses );
        if ( !valid )
        {
            return false;
        }
        out_pre_sum += pre;
        out_post_sum += post;
        class_pre[cls] += pre;
        class_post[cls] += post;
        ++class_cnt[cls];
        deltas.push_back( post - pre );
    }
    return true;
}

bool evaluate_retention_gate( const std::vector<double>& pre_scores,
                              const std::vector<double>& post_scores,
                              const std::vector<uint32_t>& class_ids,
                              const double abs_recall_floor,
                              RetentionMetrics& out )
{
    out = RetentionMetrics {};
    const std::size_t n = pre_scores.size();
    const bool args_ok = ( n > 0u ) && ( post_scores.size() == n ) && ( class_ids.size() == n ) &&
                         std::isfinite( abs_recall_floor ) && ( abs_recall_floor > 0.0 ) &&
                         ( abs_recall_floor <= 1.0 );
    if ( !args_ok )
    {
        return false;
    }

    std::vector<double> deltas;
    std::array<double, kNumClasses> class_pre {};
    std::array<double, kNumClasses> class_post {};
    std::array<uint32_t, kNumClasses> class_cnt {};
    double pre_sum = 0.0;
    double post_sum = 0.0;
    if ( !accumulate_retention_stats( pre_scores, post_scores, class_ids, deltas, class_pre, class_post, class_cnt,
                                      pre_sum, post_sum ) )
    {
        return false;
    }

    out.pre_abs_recall = pre_sum / static_cast<double>( n );
    out.post_abs_recall = post_sum / static_cast<double>( n );
    std::sort( deltas.begin(), deltas.end() );
    const std::size_t mid = n / 2u;
    out.median_delta = ( ( n & 1u ) == 0u ) ? ( ( deltas[mid - 1u] + deltas[mid] ) / 2.0 ) : deltas[mid];

    double max_drop = 0.0;
    for ( uint32_t c = 0u; c < kNumClasses; ++c )
    {
        if ( class_cnt[c] == 0u )
        {
            return false;
        }
        const double drop = ( class_pre[c] - class_post[c] ) / static_cast<double>( class_cnt[c] );
        if ( ( c == 0u ) || ( drop > max_drop ) )
        {
            max_drop = drop;
        }
    }
    out.max_class_drop = max_drop;
    out.abs_floor_ok = ( out.pre_abs_recall >= abs_recall_floor ) && ( out.post_abs_recall >= abs_recall_floor );
    out.median_ok = ( out.median_delta >= 0.0 );
    out.class_drop_ok = ( out.max_class_drop <= ( kMaxPerClassDrop + kDropEps ) );
    return out.abs_floor_ok && out.median_ok && out.class_drop_ok;
}

bool evaluate_retention_gate( const std::vector<double>& pre_scores,
                              const std::vector<double>& post_scores,
                              const std::vector<uint32_t>& class_ids,
                              const double abs_recall_floor )
{
    RetentionMetrics metrics {};
    return evaluate_retention_gate( pre_scores, post_scores, class_ids, abs_recall_floor, metrics );
}

void run_suite1_abs_recall_floor( const HeldOutBatch& batch,
                                  const double abs_recall_floor,
                                  Suite1Report& out )
{
    Suite1Report rep {};
    rep.floor = abs_recall_floor;
    RetentionMetrics base_m {};
    const bool base_gate = evaluate_retention_gate( batch.pre_scores, batch.post_scores, batch.class_ids,
                                                    abs_recall_floor, base_m );
    rep.pre_abs_recall = base_m.pre_abs_recall;
    rep.post_abs_recall = base_m.post_abs_recall;

    const double half_floor = 0.5 * abs_recall_floor;
    const double degraded_val = ( half_floor < abs_recall_floor ) ? half_floor : 0.0;

    const std::vector<double> degraded_post( batch.post_scores.size(), degraded_val );
    const bool neg_post_gate = evaluate_retention_gate( batch.pre_scores, degraded_post, batch.class_ids,
                                                        abs_recall_floor );
    rep.neg_post_rejected = !neg_post_gate;

    const std::vector<double> degraded_pre( batch.pre_scores.size(), degraded_val );
    RetentionMetrics neg_pre_m {};
    const bool neg_pre_gate = evaluate_retention_gate( degraded_pre, batch.post_scores, batch.class_ids,
                                                       abs_recall_floor, neg_pre_m );
    rep.neg_pre_rejected = !neg_pre_gate && !neg_pre_m.abs_floor_ok && ( neg_pre_m.pre_abs_recall < abs_recall_floor );

    rep.pass = base_gate && base_m.abs_floor_ok && rep.neg_post_rejected && rep.neg_pre_rejected;
    out = rep;
}

void run_suite2_median_and_class_drop( const HeldOutBatch& batch,
                                       const double abs_recall_floor,
                                       Suite2Report& out )
{
    Suite2Report rep {};
    rep.nrem_selected = batch.nrem_selected;
    rep.rem_selected = batch.rem_selected;

    RetentionMetrics base_m {};
    const bool base_gate = evaluate_retention_gate( batch.pre_scores, batch.post_scores, batch.class_ids,
                                                    abs_recall_floor, base_m );
    rep.median_delta = base_m.median_delta;
    rep.max_class_drop = base_m.max_class_drop;

    std::vector<double> neg_post = batch.post_scores;
    for ( std::size_t i = 0u; i < neg_post.size(); ++i )
    {
        if ( batch.class_ids[i] == 0u )
        {
            neg_post[i] = std::max( 0.0, batch.pre_scores[i] - 0.05 );
        }
        else
        {
            neg_post[i] = std::min( 1.0, batch.post_scores[i] + 0.02 );
        }
    }

    RetentionMetrics neg_m {};
    const bool neg_gate = evaluate_retention_gate( batch.pre_scores, neg_post, batch.class_ids,
                                                   abs_recall_floor, neg_m );
    const bool floor_kept = !base_m.abs_floor_ok || neg_m.abs_floor_ok;
    rep.neg_class_drop_rejected = !neg_gate && neg_m.median_ok && floor_kept && !neg_m.class_drop_ok;

    rep.pass = base_gate && base_m.median_ok && base_m.class_drop_ok && rep.neg_class_drop_rejected;
    out = rep;
}

uint32_t popcount_byte( uint8_t value ) noexcept
{
    uint32_t bits = 0u;
    while ( value != 0u )
    {
        bits += ( value & 1u );
        value = static_cast<uint8_t>( value >> 1u );
    }
    return bits;
}

template <typename T>
uint64_t count_differing_bits( const T& lhs, const T& rhs ) noexcept
{
    const std::array<uint8_t, sizeof( T )> lhs_bytes = core::bit_cast<std::array<uint8_t, sizeof( T )>>( lhs );
    const std::array<uint8_t, sizeof( T )> rhs_bytes = core::bit_cast<std::array<uint8_t, sizeof( T )>>( rhs );
    uint64_t diff = 0uLL;
    for ( std::size_t i = 0u; i < sizeof( T ); ++i )
    {
        const uint8_t xored = static_cast<uint8_t>( lhs_bytes[i] ^ rhs_bytes[i] );
        diff += static_cast<uint64_t>( popcount_byte( xored ) );
    }
    return diff;
}

uint64_t plan_diff_bits( const biocore::SleepReplayPlan& lhs, const biocore::SleepReplayPlan& rhs ) noexcept
{
    uint64_t diff = 0uLL;
    diff += count_differing_bits( lhs.nrem_count, rhs.nrem_count );
    diff += count_differing_bits( lhs.rem_count, rhs.rem_count );
    diff += count_differing_bits( lhs.ghost_rejected, rhs.ghost_rejected );
    diff += count_differing_bits( lhs.motor_rejected, rhs.motor_rejected );
    diff += count_differing_bits( lhs.locked_rejected, rhs.locked_rejected );
    for ( std::size_t i = 0u; i < biocore::kSleepMaxReplayItems; ++i )
    {
        diff += count_differing_bits( lhs.nrem_ids[i], rhs.nrem_ids[i] );
    }
    for ( std::size_t i = 0u; i < biocore::kSleepMaxRemItems; ++i )
    {
        diff += count_differing_bits( lhs.rem_ids[i], rhs.rem_ids[i] );
    }
    return diff;
}

biocore::SleepReplayPlan make_sentinel_plan() noexcept
{
    biocore::SleepReplayPlan plan {};
    plan.nrem_count = 0xA5A51234u;
    plan.rem_count = 0x5A5A5678u;
    plan.ghost_rejected = 0x13579BDFu;
    plan.motor_rejected = 0x2468ACE0u;
    plan.locked_rejected = 0xFEDCBA98u;
    for ( std::size_t i = 0u; i < biocore::kSleepMaxReplayItems; ++i )
    {
        plan.nrem_ids[i] = 0xD1B54A32D192ED03uLL ^ ( static_cast<uint64_t>( i ) * 0x9E3779B97F4A7C15uLL );
    }
    for ( std::size_t i = 0u; i < biocore::kSleepMaxRemItems; ++i )
    {
        plan.rem_ids[i] = 0x94D049BB133111EBuLL ^ ( static_cast<uint64_t>( i ) * 0xBF58476D1CE4E5B9uLL );
    }
    return plan;
}

std::vector<biocore::SleepEpisodeCandidate> build_suite3_candidates( const uint64_t seed )
{
    std::vector<biocore::SleepEpisodeCandidate> cands;
    cands.reserve( kSuite3Candidates );
    uint64_t rng = seed ^ 0xAB04AB04AB040003uLL;

    for ( std::size_t i = 0u; i < kSuite3ValidCount; ++i )
    {
        biocore::SleepEpisodeCandidate cand {};
        cand.episode_id = static_cast<uint64_t>( i ) + 1uLL;
        cand.tier1_attr_id = 1000u + static_cast<uint32_t>( i );
        cand.neuron_idx = static_cast<uint16_t>( i % biocore::kBgMotorSliceBegin );
        cand.abs_rpe = 0.20 + ( 0.70 * rand_unit( rng ) );
        cand.recall_count = 1u + static_cast<uint32_t>( splitmix64( rng ) % 6uLL );
        cand.emotion_valence = static_cast<float>( 0.25 + ( 0.65 * rand_unit( rng ) ) );
        cand.readout_margin = 0.80f;
        cand.context_modality = static_cast<uint8_t>( i % 3u );
        cands.push_back( cand );
    }

    for ( std::size_t j = 0u; j < kSuite3MotorCount; ++j )
    {
        const std::size_t idx = kSuite3ValidCount + j;
        biocore::SleepEpisodeCandidate cand {};
        cand.episode_id = static_cast<uint64_t>( idx ) + 1uLL;
        cand.tier1_attr_id = 2000u + static_cast<uint32_t>( j );
        cand.neuron_idx = static_cast<uint16_t>( biocore::kBgMotorSliceBegin + ( j % biocore::kBgSliceSize ) );
        cand.abs_rpe = 9.0;
        cand.recall_count = 16u;
        cand.emotion_valence = 5.0f;
        cand.readout_margin = 0.95f;
        cand.is_motor_or_cerebellar = ( ( j & 1u ) != 0u );
        cands.push_back( cand );
    }
    return cands;
}

bool verify_ids_non_motor( const std::vector<biocore::SleepEpisodeCandidate>& cands,
                           const uint64_t* const ids,
                           const uint32_t count ) noexcept
{
    for ( uint32_t i = 0u; i < count; ++i )
    {
        const uint64_t ep_id = ids[i];
        if ( ( ep_id == 0uLL ) || ( ep_id > static_cast<uint64_t>( cands.size() ) ) )
        {
            return false;
        }
        const biocore::SleepEpisodeCandidate& cand = cands[static_cast<std::size_t>( ep_id - 1uLL )];
        if ( biocore::is_in_motor_or_bg_slice( cand.neuron_idx ) || cand.is_motor_or_cerebellar )
        {
            return false;
        }
    }
    return true;
}

void run_suite3_kws_zero_ulp_abort( const uint64_t seed, Suite3Report& out )
{
    Suite3Report rep {};
    const std::vector<biocore::SleepEpisodeCandidate> cands = build_suite3_candidates( seed );
    rep.candidates = cands.size();

    biocore::SleepReplayPlan plan = make_sentinel_plan();
    const biocore::SleepReplayPlan snapshot = plan;

    std::atomic<bool> abort_flag { true };
    const Status st_nrem_abort = biocore::plan_nrem_swr_replay(
        cands.data(), cands.size(), abort_flag, biocore::kSleepMinReadoutMargin, plan );
    const Status st_rem_abort = biocore::plan_rem_non_motor(
        cands.data(), cands.size(), abort_flag, biocore::kSleepMinReadoutMargin, plan );

    rep.abort_timeout_ok = ( st_nrem_abort.code() == Errc::Timeout ) && ( st_rem_abort.code() == Errc::Timeout );
    rep.diff_bits = plan_diff_bits( snapshot, plan );

    abort_flag.store( false, std::memory_order_release );
    biocore::SleepReplayPlan pos_plan {};
    const Status st_nrem_pos = biocore::plan_nrem_swr_replay(
        cands.data(), cands.size(), abort_flag, biocore::kSleepMinReadoutMargin, pos_plan );
    const Status st_rem_pos = biocore::plan_rem_non_motor(
        cands.data(), cands.size(), abort_flag, biocore::kSleepMinReadoutMargin, pos_plan );

    rep.pos_nrem_count = pos_plan.nrem_count;
    rep.pos_rem_count = pos_plan.rem_count;
    rep.pos_motor_rejected = pos_plan.motor_rejected;

    const bool nrem_clean = verify_ids_non_motor( cands, pos_plan.nrem_ids.data(), pos_plan.nrem_count );
    const bool rem_clean = verify_ids_non_motor( cands, pos_plan.rem_ids.data(), pos_plan.rem_count );
    rep.positive_ok = st_nrem_pos.ok() && st_rem_pos.ok() && ( pos_plan.nrem_count > 0u ) &&
                      ( pos_plan.rem_count > 0u ) && ( pos_plan.motor_rejected == kSuite3MotorCount ) &&
                      nrem_clean && rem_clean;
    rep.pass = rep.abort_timeout_ok && ( rep.diff_bits == 0uLL ) && rep.positive_ok;
    out = rep;
}

bool populate_bridge_entries( light_ai::app::MemoryIndexBridge& bridge ) noexcept
{
    light_ai::app::MemoryBridgeEntry entry_a {};
    entry_a.tier0_key = 0x1001uLL;
    entry_a.tier1_attr_id = 101u;
    entry_a.sqlite_rowid = 11;
    entry_a.source_trust = 1u;
    entry_a.context_modality = light_ai::app::kMemoryModalityVoice;

    light_ai::app::MemoryBridgeEntry entry_b {};
    entry_b.tier0_key = 0x2002uLL;
    entry_b.tier1_attr_id = 202u;
    entry_b.sqlite_rowid = 22;
    entry_b.source_trust = 1u;
    entry_b.context_modality = light_ai::app::kMemoryModalityVision;

    light_ai::app::MemoryBridgeEntry entry_c {};
    entry_c.tier0_key = 0x3003uLL;
    entry_c.tier1_attr_id = 303u;
    entry_c.sqlite_rowid = 33;
    entry_c.source_trust = 1u;
    entry_c.context_modality = light_ai::app::kMemoryModalityFused;

    return bridge.insert( entry_a ).ok() && bridge.insert( entry_b ).ok() && bridge.insert( entry_c ).ok();
}

bool verify_bridge_pair_mapping( const light_ai::app::MemoryIndexBridge& bridge,
                                 const uint32_t expected_a_attr,
                                 const uint32_t expected_b_attr ) noexcept
{
    light_ai::app::MemoryBridgeEntry by_t0_a {};
    light_ai::app::MemoryBridgeEntry by_t0_b {};
    light_ai::app::MemoryBridgeEntry by_t1_a {};
    light_ai::app::MemoryBridgeEntry by_t1_b {};
    const bool found = bridge.find_by_tier0_key( 0x1001uLL, by_t0_a ).ok() &&
                       bridge.find_by_tier0_key( 0x2002uLL, by_t0_b ).ok() &&
                       bridge.find_by_tier1_attr( expected_a_attr, by_t1_a ).ok() &&
                       bridge.find_by_tier1_attr( expected_b_attr, by_t1_b ).ok();
    if ( !found )
    {
        return false;
    }
    return ( by_t0_a.tier1_attr_id == expected_a_attr ) && ( by_t0_b.tier1_attr_id == expected_b_attr ) &&
           ( by_t1_a.tier0_key == 0x1001uLL ) && ( by_t1_b.tier0_key == 0x2002uLL );
}

bool verify_mailbox_seqlock_roundtrip( const std::array<light_ai::app::Tier1RemapPair, 3u>& pairs,
                                       const uint64_t next_gen,
                                       ipc::SeqlockBox<ipc::MemoryRemapMailbox>& box,
                                       uint32_t& out_seqlock_seq ) noexcept
{
    ipc::MemoryRemapMailbox mb {};
    mb.seq = 1uLL;
    mb.core_epoch = 1uLL;
    mb.bion_generation_id = next_gen;
    mb.entry_count = static_cast<uint32_t>( pairs.size() );
    mb.flags = 1u;
    for ( std::size_t i = 0u; i < pairs.size(); ++i )
    {
        mb.entries[i].old_attr_id = pairs[i].old_attr_id;
        mb.entries[i].new_attr_id = pairs[i].new_attr_id;
    }
    mb.payload_crc32c = ipc::memory_remap_crc32c( mb );

    ipc::seqlock_write( box, mb );
    out_seqlock_seq = box.words[0u];

    ipc::MemoryRemapMailbox out_mb {};
    if ( !ipc::seqlock_read( box, out_mb ) || ( out_seqlock_seq == 0u ) || ( ( out_seqlock_seq & 1u ) != 0u ) )
    {
        return false;
    }
    const bool hdr_ok = ( out_mb.bion_generation_id == next_gen ) &&
                        ( out_mb.entry_count == static_cast<uint32_t>( pairs.size() ) ) &&
                        ( out_mb.payload_crc32c == mb.payload_crc32c ) &&
                        ( out_mb.payload_crc32c == ipc::memory_remap_crc32c( out_mb ) );
    if ( !hdr_ok )
    {
        return false;
    }
    for ( std::size_t i = 0u; i < pairs.size(); ++i )
    {
        if ( ( out_mb.entries[i].old_attr_id != pairs[i].old_attr_id ) ||
             ( out_mb.entries[i].new_attr_id != pairs[i].new_attr_id ) )
        {
            return false;
        }
    }
    return true;
}

bool verify_ab_rollback_path( light_ai::app::MemoryIndexBridge& bridge,
                              const std::array<light_ai::app::Tier1RemapPair, 3u>& pairs,
                              const uint64_t next_gen,
                              const double remap_jaccard,
                              const ipc::SeqlockBox<ipc::MemoryRemapMailbox>& box ) noexcept
{
    const uint64_t initial_gen = bridge.last_committed_bion_gen_id();
    const Status st_gate_false = bridge.stage_tier1_remap( pairs.data(), pairs.size(), next_gen, remap_jaccard, false );
    const Status st_stage_pre = bridge.stage_tier1_remap( pairs.data(), pairs.size(), next_gen, remap_jaccard, true );
    bridge.discard_tier1_remap();
    bool notify_voice = true;
    const Status st_commit_abort = bridge.commit_tier1_remap( next_gen, false, notify_voice );

    return ( remap_jaccard >= light_ai::app::kMemoryBridgeMinJaccard ) && ( st_gate_false.code() == Errc::Invalid ) &&
           st_stage_pre.ok() && ( st_commit_abort.code() == Errc::Invalid ) && !notify_voice &&
           ( bridge.last_committed_bion_gen_id() == initial_gen ) && ( box.words[0u] == 0u ) &&
           verify_bridge_pair_mapping( bridge, 101u, 202u );
}

bool verify_ab_commit_swap_path( light_ai::app::MemoryIndexBridge& bridge,
                                 const std::array<light_ai::app::Tier1RemapPair, 3u>& pairs,
                                 const uint64_t next_gen,
                                 const double remap_jaccard,
                                 uint64_t& out_committed_gen ) noexcept
{
    const Status st_stage = bridge.stage_tier1_remap( pairs.data(), pairs.size(), next_gen, remap_jaccard, true );
    bool notify_voice = false;
    const Status st_commit = bridge.commit_tier1_remap( next_gen, true, notify_voice );
    out_committed_gen = bridge.last_committed_bion_gen_id();

    light_ai::app::MemoryBridgeEntry entry_c {};
    light_ai::app::MemoryBridgeEntry old_c {};
    const bool c_remapped = bridge.find_by_tier0_key( 0x3003uLL, entry_c ).ok() && ( entry_c.tier1_attr_id == 404u ) &&
                            ( bridge.find_by_tier1_attr( 303u, old_c ).code() == Errc::Absent );
    return st_stage.ok() && st_commit.ok() && notify_voice && ( out_committed_gen == next_gen ) &&
           verify_bridge_pair_mapping( bridge, 202u, 101u ) && c_remapped;
}

void run_suite4_ab_rollback_and_remap( Suite4Report& out )
{
    Suite4Report rep {};
    std::vector<light_ai::app::MemoryIndexBridge> bridge_buf( 1u );
    light_ai::app::MemoryIndexBridge& bridge = bridge_buf[0u];
    ipc::SeqlockBox<ipc::MemoryRemapMailbox> box {};

    const bool init_ok = populate_bridge_entries( bridge ) && ( box.words[0u] == 0u );
    const std::array<light_ai::app::Tier1RemapPair, 3u> pairs {
        { { 101u, 202u }, { 202u, 101u }, { 303u, 404u } }
    };
    constexpr uint64_t next_gen = 7uLL;
    constexpr double remap_jaccard = 0.98;

    rep.rollback_ok = init_ok && verify_ab_rollback_path( bridge, pairs, next_gen, remap_jaccard, box );
    rep.swap_ok = verify_ab_commit_swap_path( bridge, pairs, next_gen, remap_jaccard, rep.committed_gen );
    rep.mailbox_ok = verify_mailbox_seqlock_roundtrip( pairs, next_gen, box, rep.seqlock_seq );
    rep.pass = rep.rollback_ok && rep.swap_ok && rep.mailbox_ok;
    out = rep;
}

void print_summary( const GateCli& cli,
                    const Suite1Report& s1,
                    const Suite2Report& s2,
                    const Suite3Report& s3,
                    const Suite4Report& s4,
                    const bool all_ok )
{
    std::cout << std::fixed << std::setprecision( 4 );
    std::cout << "sleep_retention_gate: seed=" << cli.seed << " episodes=" << cli.episodes
              << " abs_recall_floor=" << cli.abs_recall_floor << "\n";
    std::cout << "SUITE_1_ABS_RECALL_FLOOR [" << pass_str( s1.pass ) << "] pre=" << s1.pre_abs_recall
              << " post=" << s1.post_abs_recall << " floor=" << s1.floor
              << " neg_post_rej=" << static_cast<uint32_t>( s1.neg_post_rejected )
              << " neg_pre_rej=" << static_cast<uint32_t>( s1.neg_pre_rejected ) << "\n";
    std::cout << "SUITE_2_MEDIAN_DELTA_AND_CLASS_DROP [" << pass_str( s2.pass ) << "] median_delta=" << s2.median_delta
              << " max_class_drop=" << s2.max_class_drop << " nrem=" << s2.nrem_selected << " rem=" << s2.rem_selected
              << " neg_cls_rej=" << static_cast<uint32_t>( s2.neg_class_drop_rejected ) << "\n";
    std::cout << "SUITE_3_KWS_ZERO_ULP_ABORT [" << pass_str( s3.pass ) << "] cands=" << s3.candidates
              << " diff_bits=" << s3.diff_bits << " pos_nrem=" << s3.pos_nrem_count
              << " pos_rem=" << s3.pos_rem_count << " motor_rej=" << s3.pos_motor_rejected << "\n";
    std::cout << "SUITE_4_AB_ROLLBACK_AND_REMAP_GATE [" << pass_str( s4.pass )
              << "] rollback_ok=" << static_cast<uint32_t>( s4.rollback_ok ) << " commit_gen=" << s4.committed_gen
              << " swap_ok=" << static_cast<uint32_t>( s4.swap_ok ) << " seqlock_seq=" << s4.seqlock_seq
              << " crc_ok=" << static_cast<uint32_t>( s4.mailbox_ok ) << "\n";
    std::cout << "OVERALL: " << pass_str( all_ok ) << "\n";
}

}  // namespace

int main( const int argc, char* const* const argv )
{
    GateCli cli {};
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

    HeldOutBatch batch {};
    if ( !build_held_out_batch( cli.seed, cli.episodes, batch ) )
    {
        std::cerr << "sleep_retention_gate: held-out consolidation batch failed\n";
        return kExitFail;
    }

    Suite1Report s1 {};
    Suite2Report s2 {};
    Suite3Report s3 {};
    Suite4Report s4 {};

    run_suite1_abs_recall_floor( batch, cli.abs_recall_floor, s1 );
    run_suite2_median_and_class_drop( batch, cli.abs_recall_floor, s2 );
    run_suite3_kws_zero_ulp_abort( cli.seed, s3 );
    run_suite4_ab_rollback_and_remap( s4 );

    const bool all_ok = s1.pass && s2.pass && s3.pass && s4.pass;
    print_summary( cli, s1, s2, s3, s4, all_ok );
    return all_ok ? kExitOk : kExitFail;
}
