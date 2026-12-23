// SPDX-License-Identifier: MIT
// src/audio/ec_index_calib_sprt.cpp
// PR-W4-08 (PR-EC-INDEX-CALIB-SPRT): EC learnable out-lists, Wald SPRT readout, and recall trigger.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#include "audio/ec_index_calib_sprt.hpp"

namespace light_ai::audio
{
namespace
{

constexpr double kWilsonZ = 1.959963984540054;
constexpr double kQ11Scale = 2048.0;
constexpr double kTwoPi = 6.28318530717958647692;
constexpr double kAr1NoiseScale = 0.8660254037844386;  // sqrt(1 - 0.5^2)
constexpr double kSprtLogTol = 1.0e-3;
constexpr float kStratumLoadPenalty = 0.20f;
constexpr double kLlrMarginPivot = 0.18;
constexpr double kLlrMarginGain = 2.8;
constexpr double kRivalryLlrGain = 2.6;

uint64_t splitmix64_next( uint64_t& state ) noexcept
{
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = ( z ^ ( z >> 30u ) ) * 0xBF58476D1CE4E5B9ULL;
    z = ( z ^ ( z >> 27u ) ) * 0x94D049BB133111EBULL;
    return z ^ ( z >> 31u );
}

double uniform01( uint64_t& state ) noexcept
{
    const uint64_t r = splitmix64_next( state ) >> 11u;
    const double inv_scale = 1.0 / 9007199254740992.0;  // 2^-53
    return static_cast<double>( r ) * inv_scale;
}

double gaussian_sample( uint64_t& state ) noexcept
{
    const double u1 = std::max( uniform01( state ), 1.0e-12 );
    const double u2 = uniform01( state );
    return std::sqrt( -2.0 * std::log( u1 ) ) * std::cos( kTwoPi * u2 );
}

bool sdr_bit_is_set( const SdrCode& sdr, const uint32_t bit ) noexcept
{
    if ( bit >= kSdrDim )
    {
        return false;
    }
    const std::size_t word_idx = static_cast<std::size_t>( bit >> 6u );
    const uint64_t mask = 1ULL << ( bit & 63u );
    return ( sdr.bits[word_idx] & mask ) != 0u;
}

bool set_sdr_bit( SdrCode& sdr, const uint32_t bit ) noexcept
{
    if ( bit >= kSdrDim )
    {
        return false;
    }
    const std::size_t w = static_cast<std::size_t>( bit >> 6u );
    const uint64_t mask = 1ULL << ( bit & 63u );
    if ( ( sdr.bits[w] & mask ) != 0u )
    {
        return false;
    }
    sdr.bits[w] |= mask;
    return true;
}

void fill_sdr_to_k( SdrCode& code, uint32_t set_bits, const uint32_t target_k, uint32_t cursor ) noexcept
{
    while ( set_bits < target_k )
    {
        if ( set_sdr_bit( code, cursor ) )
        {
            set_bits += 1u;
        }
        cursor = ( cursor + 1u ) % kSdrDim;
    }
}

void add_random_bits( SdrCode& code, const uint32_t count, uint32_t& set_bits, uint64_t& rng ) noexcept
{
    for ( uint32_t j = 0u; j < count; ++j )
    {
        const uint32_t bit = static_cast<uint32_t>( splitmix64_next( rng ) % kSdrDim );
        if ( set_sdr_bit( code, bit ) )
        {
            set_bits += 1u;
        }
    }
}

void add_proto_bits( SdrCode& code, const std::array<uint16_t, kSdrDefaultK>& proto, const uint32_t count,
                     uint32_t& set_bits ) noexcept
{
    for ( uint32_t j = 0u; j < count; ++j )
    {
        if ( set_sdr_bit( code, proto[j] ) )
        {
            set_bits += 1u;
        }
    }
}

void build_base_prototype_bits( const uint32_t intent_id,
                                std::array<uint16_t, kSdrDefaultK>& out_base ) noexcept
{
    std::array<uint16_t, kSdrDim> perm {};
    for ( uint32_t b = 0u; b < kSdrDim; ++b )
    {
        perm[b] = static_cast<uint16_t>( b );
    }
    uint64_t rng = 0xA1000000ULL ^ ( static_cast<uint64_t>( intent_id + 1u ) * 0x9E3779B97F4A7C15ULL );
    for ( uint32_t i = 0u; i < kSdrDefaultK; ++i )
    {
        const uint32_t swap_idx = i + static_cast<uint32_t>( splitmix64_next( rng ) % ( kSdrDim - i ) );
        std::swap( perm[i], perm[swap_idx] );
        out_base[i] = perm[i];
    }
}

bool array_contains_bit( const std::array<uint16_t, kSdrDefaultK>& arr, const uint32_t len,
                         const uint16_t bit ) noexcept
{
    for ( uint32_t i = 0u; i < len; ++i )
    {
        if ( arr[i] == bit )
        {
            return true;
        }
    }
    return false;
}

void build_intent_prototype( const uint32_t intent_id, const uint32_t num_intents,
                             std::array<uint16_t, kSdrDefaultK>& out_bits ) noexcept
{
    std::array<uint16_t, kSdrDefaultK> self_base {};
    std::array<uint16_t, kSdrDefaultK> nbr_base {};
    build_base_prototype_bits( intent_id, self_base );
    const uint32_t neighbor = ( intent_id + 1u ) % std::max( num_intents, 1u );
    build_base_prototype_bits( neighbor, nbr_base );

    uint32_t filled = 0u;
    for ( uint32_t i = 0u; i < 20u; ++i )
    {
        out_bits[filled] = self_base[i];
        filled += 1u;
    }
    // Copy 4 distinct non-colliding confuser bits from neighbor's base prototype.
    for ( uint32_t i = 0u; i < kSdrDefaultK && filled < kSdrDefaultK; ++i )
    {
        if ( !array_contains_bit( out_bits, filled, nbr_base[i] ) )
        {
            out_bits[filled] = nbr_base[i];
            filled += 1u;
        }
    }
    for ( uint32_t i = 20u; i < kSdrDefaultK && filled < kSdrDefaultK; ++i )
    {
        if ( !array_contains_bit( out_bits, filled, self_base[i] ) )
        {
            out_bits[filled] = self_base[i];
            filled += 1u;
        }
    }
}

int16_t clamp_q11( const double val ) noexcept
{
    if ( !std::isfinite( val ) )
    {
        return 0;
    }
    const double scaled = std::round( val * kQ11Scale );
    const double lo = static_cast<double>( std::numeric_limits<int16_t>::min() + 1 );
    const double hi = static_cast<double>( std::numeric_limits<int16_t>::max() );
    return static_cast<int16_t>( std::clamp( scaled, lo, hi ) );
}

int8_t quantize_sym_i8( const float val, const float scale ) noexcept
{
    if ( !std::isfinite( val ) || !std::isfinite( scale ) || scale <= 1.0e-9f )
    {
        return 0;
    }
    const float q = std::round( val / scale );
    return static_cast<int8_t>( std::clamp( q, -127.0f, 127.0f ) );
}

uint32_t ceil_group_size( const uint32_t s_max ) noexcept
{
    return std::max( 1u, ( s_max + kEcNumGroups - 1u ) / kEcNumGroups );
}

bool validate_ec_config( const EcIndexConfig& cfg ) noexcept
{
    if ( cfg.num_intents < 2u || cfg.num_intents > kEcMaxIntents )
    {
        return false;
    }
    if ( cfg.s_max < cfg.num_intents || cfg.s_max > kEcSMax || cfg.fanout == 0u || cfg.fanout > kEcFanout )
    {
        return false;
    }
    if ( !std::isfinite( cfg.max_gini ) || cfg.max_gini <= 0.0 || cfg.max_gini > 1.0 )
    {
        return false;
    }
    const std::size_t bytes =
        static_cast<std::size_t>( cfg.s_max ) * static_cast<std::size_t>( cfg.fanout ) * kEcEntryBytes;
    return bytes <= kEcInterfaceBudgetBytes;
}

bool validate_sprt_config( const SprtConfig& cfg ) noexcept
{
    if ( !std::isfinite( cfg.alpha ) || cfg.alpha <= 0.0 || cfg.alpha >= 0.5 )
    {
        return false;
    }
    if ( !std::isfinite( cfg.beta ) || cfg.beta <= 0.0 || cfg.beta >= 0.5 )
    {
        return false;
    }
    if ( !std::isfinite( cfg.ln_a ) || cfg.ln_a <= 0.0 || !std::isfinite( cfg.ln_b ) || cfg.ln_b >= 0.0 )
    {
        return false;
    }
    const double exp_ln_a = std::log( ( 1.0 - cfg.beta ) / cfg.alpha );
    const double exp_ln_b = std::log( cfg.beta / ( 1.0 - cfg.alpha ) );
    if ( std::fabs( cfg.ln_a - exp_ln_a ) > kSprtLogTol || std::fabs( cfg.ln_b - exp_ln_b ) > kSprtLogTol )
    {
        return false;
    }
    if ( cfg.window_ms == 0u || cfg.max_windows_p95 == 0u || !std::isfinite( cfg.clarify_min_margin ) ||
         cfg.clarify_min_margin < 0.0 )
    {
        return false;
    }
    return std::isfinite( cfg.clarify_min_prob ) && cfg.clarify_min_prob >= 0.0 && cfg.clarify_min_prob <= 1.0;
}

double percentile_sorted( const std::vector<double>& sorted, const double p ) noexcept
{
    if ( sorted.empty() )
    {
        return 0.0;
    }
    const double idx_f = std::ceil( p * static_cast<double>( sorted.size() ) ) - 1.0;
    const std::size_t idx =
        static_cast<std::size_t>( std::clamp( idx_f, 0.0, static_cast<double>( sorted.size() - 1u ) ) );
    return sorted[idx];
}

void accumulate_bit_counts( const SdrCode& sdr, std::array<uint32_t, kSdrDim>& counts ) noexcept
{
    for ( uint32_t b = 0u; b < kSdrDim; ++b )
    {
        if ( sdr_bit_is_set( sdr, b ) )
        {
            counts[b] += 1u;
        }
    }
}

void compute_intent_diff_weights( const uint32_t intent_id, const uint32_t intent_count, const std::size_t total_count,
                                  const std::array<std::array<uint32_t, kSdrDim>, kEcMaxIntents>& per_intent_bits,
                                  const std::array<uint32_t, kSdrDim>& total_bits,
                                  std::array<float, kSdrDim>& out_weights ) noexcept
{
    const double pos_denom = static_cast<double>( std::max( intent_count, 1u ) );
    const double neg_denom = static_cast<double>( std::max<std::size_t>( total_count - intent_count, 1u ) );
    for ( uint32_t b = 0u; b < kSdrDim; ++b )
    {
        const double p_pos = static_cast<double>( per_intent_bits[intent_id][b] ) / pos_denom;
        const double p_neg =
            static_cast<double>( total_bits[b] - per_intent_bits[intent_id][b] ) / neg_denom;
        out_weights[b] = static_cast<float>( p_pos - p_neg );
    }
}

Status compute_global_diff_table( const SdrCode* const sdrs, const uint32_t* const labels, const std::size_t count,
                                  const uint32_t num_intents, const uint32_t min_records_per_intent,
                                  std::array<std::array<float, kSdrDim>, kEcMaxIntents>& out_global_diff ) noexcept
{
    std::array<std::array<uint32_t, kSdrDim>, kEcMaxIntents> per_intent_bits {};
    std::array<uint32_t, kSdrDim> total_bits {};
    std::array<uint32_t, kEcMaxIntents> intent_counts {};

    for ( std::size_t i = 0u; i < count; ++i )
    {
        if ( labels[i] >= num_intents )
        {
            return Status( Errc::Invalid, "label out of range" );
        }
        intent_counts[labels[i]] += 1u;
        accumulate_bit_counts( sdrs[i], per_intent_bits[labels[i]] );
        accumulate_bit_counts( sdrs[i], total_bits );
    }
    for ( uint32_t c = 0u; c < num_intents; ++c )
    {
        if ( intent_counts[c] == 0u || intent_counts[c] < min_records_per_intent )
        {
            return Status( Errc::Invalid, "insufficient records per intent" );
        }
    }
    for ( uint32_t c = 0u; c < num_intents; ++c )
    {
        compute_intent_diff_weights( c, intent_counts[c], count, per_intent_bits, total_bits, out_global_diff[c] );
    }
    return Status {};
}

void compute_stratum_blended_diff( const SdrCode* const sdrs, const uint32_t* const labels, const std::size_t count,
                                   const uint32_t num_intents, const uint32_t group_id,
                                   const std::array<std::array<float, kSdrDim>, kEcMaxIntents>& global_diff,
                                   std::array<std::array<float, kSdrDim>, kEcMaxIntents>& out_blended ) noexcept
{
    std::array<std::array<uint32_t, kSdrDim>, kEcMaxIntents> s_bits {};
    std::array<uint32_t, kSdrDim> s_tot {};
    std::array<uint32_t, kEcMaxIntents> s_cnt {};
    std::size_t s_total_n = 0u;
    for ( std::size_t i = group_id; i < count; i += kEcNumGroups )
    {
        s_cnt[labels[i]] += 1u;
        accumulate_bit_counts( sdrs[i], s_bits[labels[i]] );
        accumulate_bit_counts( sdrs[i], s_tot );
        s_total_n += 1u;
    }
    out_blended = global_diff;
    for ( uint32_t c = 0u; c < num_intents; ++c )
    {
        if ( s_cnt[c] == 0u || s_total_n <= s_cnt[c] )
        {
            continue;
        }
        std::array<float, kSdrDim> local_w {};
        compute_intent_diff_weights( c, s_cnt[c], s_total_n, s_bits, s_tot, local_w );
        for ( uint32_t b = 0u; b < kSdrDim; ++b )
        {
            out_blended[c][b] = ( 0.70f * global_diff[c][b] ) + ( 0.30f * local_w[b] );
        }
    }
}

void extract_top2_scores( const std::array<float, kEcMaxIntents>& scores, const uint32_t num_intents,
                          uint32_t& out_best_c, float& out_best_v, float& out_second_v ) noexcept
{
    uint32_t best_c = 0u;
    float best_v = -std::numeric_limits<float>::infinity();
    float second_v = -std::numeric_limits<float>::infinity();
    for ( uint32_t c = 0u; c < num_intents; ++c )
    {
        if ( scores[c] > best_v )
        {
            second_v = best_v;
            best_v = scores[c];
            best_c = c;
            continue;
        }
        if ( scores[c] > second_v )
        {
            second_v = scores[c];
        }
    }
    out_best_c = best_c;
    out_best_v = best_v;
    out_second_v = second_v;
}

double compute_gini_sorted_span( const uint32_t* const sorted, const std::size_t n ) noexcept
{
    double sum = 0.0;
    double weighted_sum = 0.0;
    for ( std::size_t i = 0u; i < n; ++i )
    {
        const double v = static_cast<double>( sorted[i] );
        sum += v;
        weighted_sum += static_cast<double>( i + 1u ) * v;
    }
    if ( sum <= 0.0 )
    {
        return 0.0;
    }
    const double nf = static_cast<double>( n );
    const double gini = ( ( 2.0 * weighted_sum ) / ( nf * sum ) ) - ( ( nf + 1.0 ) / nf );
    return std::clamp( gini, 0.0, 1.0 );
}

SdrCode synthesize_hard_negative_sdr( const uint32_t regime, const uint32_t num_intents, uint64_t& rng ) noexcept
{
    SdrCode code {};
    uint32_t set_bits = 0u;
    const uint32_t c_a = static_cast<uint32_t>( splitmix64_next( rng ) % num_intents );
    const uint32_t c_b = ( c_a + 1u ) % num_intents;
    std::array<uint16_t, kSdrDefaultK> proto_a {};
    std::array<uint16_t, kSdrDefaultK> proto_b {};
    build_intent_prototype( c_a, num_intents, proto_a );
    build_intent_prototype( c_b, num_intents, proto_b );

    switch ( regime & 3u )
    {
        case 0u:
            add_random_bits( code, kSdrDefaultK, set_bits, rng );
            fill_sdr_to_k( code, set_bits, kSdrDefaultK, static_cast<uint32_t>( splitmix64_next( rng ) % kSdrDim ) );
            return code;
        case 1u:
            add_proto_bits( code, proto_a, 8u, set_bits );
            add_random_bits( code, kSdrDefaultK - 8u, set_bits, rng );
            fill_sdr_to_k( code, set_bits, kSdrDefaultK, 0u );
            return code;
        case 2u:
            add_proto_bits( code, proto_a, 12u, set_bits );
            add_proto_bits( code, proto_b, 12u, set_bits );
            fill_sdr_to_k( code, set_bits, kSdrDefaultK, 0u );
            return code;
        default:
            add_proto_bits( code, proto_a, 8u, set_bits );
            return code;
    }
}

SdrCode synthesize_blended_sdr( const uint32_t intent_a, const uint32_t intent_b, const uint32_t num_intents,
                                const double alpha, uint64_t& rng ) noexcept
{
    std::array<uint16_t, kSdrDefaultK> proto_a {};
    std::array<uint16_t, kSdrDefaultK> proto_b {};
    build_intent_prototype( intent_a, num_intents, proto_a );
    build_intent_prototype( intent_b, num_intents, proto_b );

    const uint32_t bits_a = static_cast<uint32_t>(
        std::clamp( std::round( alpha * static_cast<double>( kSdrDefaultK ) ), 0.0,
                    static_cast<double>( kSdrDefaultK ) ) );
    const uint32_t bits_b = kSdrDefaultK - bits_a;
    SdrCode code {};
    uint32_t set_bits = 0u;
    for ( uint32_t i = 0u; i < bits_a; ++i )
    {
        const uint32_t idx = static_cast<uint32_t>( ( i + ( splitmix64_next( rng ) % 3u ) ) % 20u );
        set_bits += set_sdr_bit( code, proto_a[idx] ) ? 1u : 0u;
    }
    for ( uint32_t i = 0u; i < bits_b; ++i )
    {
        const uint32_t idx = static_cast<uint32_t>( ( i + ( splitmix64_next( rng ) % 3u ) ) % 20u );
        set_bits += set_sdr_bit( code, proto_b[idx] ) ? 1u : 0u;
    }
    fill_sdr_to_k( code, set_bits, kSdrDefaultK, static_cast<uint32_t>( splitmix64_next( rng ) % kSdrDim ) );
    return code;
}

Status eval_cv_fold( EcIndexTable& table, const SdrCode* const sdrs, const uint32_t* const labels,
                     const std::vector<uint32_t>& fold_of, const uint32_t fold, const uint64_t seed,
                     uint32_t& fp32_ok, uint32_t& int8_ok ) noexcept
{
    const std::size_t count = fold_of.size();
    std::vector<SdrCode> train_x;
    std::vector<uint32_t> train_y;
    try
    {
        train_x.reserve( count );
        train_y.reserve( count );
        for ( std::size_t i = 0u; i < count; ++i )
        {
            if ( fold_of[i] != fold )
            {
                train_x.push_back( sdrs[i] );
                train_y.push_back( labels[i] );
            }
        }
    }
    catch ( const std::bad_alloc& )
    {
        return Status( Errc::NoMemory, "CV fold allocation failed" );
    }
    const Status tr_st = table.train_out_lists( train_x.data(), train_y.data(), train_x.size(), seed + fold );
    if ( !tr_st.ok() )
    {
        return tr_st;
    }
    for ( std::size_t i = 0u; i < count; ++i )
    {
        if ( fold_of[i] != fold )
        {
            continue;
        }
        uint32_t pred_fp32 = 0u;
        uint32_t pred_int8 = 0u;
        float margin = 0.0f;
        uint32_t mod_id = 0u;
        const Status s1 = table.predict_intent( sdrs[i], false, pred_fp32, margin, mod_id );
        const Status s2 = table.predict_intent( sdrs[i], true, pred_int8, margin, mod_id );
        if ( !s1.ok() || !s2.ok() )
        {
            return !s1.ok() ? s1 : s2;
        }
        fp32_ok += ( pred_fp32 == labels[i] ) ? 1u : 0u;
        int8_ok += ( pred_int8 == labels[i] ) ? 1u : 0u;
    }
    return Status {};
}

Status run_sprt_positive_trial( const EcIndexTable& index, WaldSprtReadout& sprt, const uint32_t target,
                                const uint32_t day, const double noise_sigma, uint64_t& rng,
                                double& out_lat_ms, double& out_mu, SprtDecision& out_dec ) noexcept
{
    const uint32_t num_intents = index.config().num_intents;
    const uint32_t max_w = sprt.config().max_windows_p95;
    sprt.reset();
    SprtDecision dec = SprtDecision::Undecided;
    double prev_noise = 0.0;
    for ( uint32_t w = 0u; w < max_w && dec == SprtDecision::Undecided; ++w )
    {
        const SdrCode pos_sdr = synthesize_intent_sdr( target, num_intents, day, 0.22, rng );
        std::array<float, kEcMaxIntents> sc {};
        const Status sc_st = index.score_intents( pos_sdr, true, sc );
        if ( !sc_st.ok() )
        {
            return sc_st;
        }
        uint32_t bc = 0u;
        float bv = 0.0f;
        float sv = 0.0f;
        extract_top2_scores( sc, num_intents, bc, bv, sv );
        const double nm = std::max( 0.0, static_cast<double>( bv - sv ) ) / static_cast<double>( kSdrDefaultK );
        const double raw_llr = ( bc == target ) ? ( ( nm - kLlrMarginPivot ) * kLlrMarginGain ) : -0.35;
        const double top1_prob = std::clamp( 0.45 + nm, 0.0, 1.0 );
        prev_noise = ( 0.5 * prev_noise ) + ( kAr1NoiseScale * noise_sigma * gaussian_sample( rng ) );
        const Status st = sprt.step_window( raw_llr + prev_noise, top1_prob, nm, dec );
        if ( !st.ok() )
        {
            return st;
        }
    }
    const SprtState sst = sprt.state();
    out_mu = sst.mu_per_window;
    out_lat_ms = static_cast<double>( static_cast<uint64_t>( sst.windows ) *
                                      static_cast<uint64_t>( sprt.config().window_ms ) );
    out_dec = dec;
    return Status {};
}

Status eval_sprt_negative_windows( const EcIndexTable& index, WaldSprtReadout& sprt, const uint32_t neg_windows,
                                   const double noise_sigma, uint64_t& rng, uint32_t& out_false_alarms ) noexcept
{
    const uint32_t num_intents = index.config().num_intents;
    uint32_t false_alarms = 0u;
    sprt.reset();
    double neg_noise = 0.0;
    for ( uint32_t w = 0u; w < neg_windows; ++w )
    {
        const SdrCode neg_sdr = synthesize_hard_negative_sdr( w, num_intents, rng );
        std::array<float, kEcMaxIntents> scores {};
        const Status sc_st = index.score_intents( neg_sdr, true, scores );
        if ( !sc_st.ok() )
        {
            return sc_st;
        }
        uint32_t best_c = 0u;
        float best_v = 0.0f;
        float second_v = 0.0f;
        extract_top2_scores( scores, num_intents, best_c, best_v, second_v );
        const double norm_margin = std::max( 0.0, static_cast<double>( best_v - second_v ) ) /
                                   static_cast<double>( kSdrDefaultK );
        neg_noise = ( 0.5 * neg_noise ) + ( kAr1NoiseScale * noise_sigma * gaussian_sample( rng ) );
        const double delta_llr = ( ( norm_margin - kLlrMarginPivot ) * kLlrMarginGain ) + neg_noise;
        const double top1_prob = std::clamp( 0.25 + norm_margin, 0.0, 1.0 );
        SprtDecision dec = SprtDecision::Undecided;
        const Status st = sprt.step_window( delta_llr, top1_prob, norm_margin, dec );
        if ( !st.ok() )
        {
            return st;
        }
        if ( dec == SprtDecision::AcceptH1Recall )
        {
            false_alarms += 1u;
            sprt.reset();
        }
        if ( dec == SprtDecision::RejectH0 || dec == SprtDecision::FallbackClarifyOnly )
        {
            sprt.reset();
        }
    }
    out_false_alarms = false_alarms;
    return Status {};
}

void record_rivalry_outcome( const double alpha, const SprtDecision dec_a, const SprtDecision dec_b,
                             RivalryReport& rep ) noexcept
{
    if ( dec_a == SprtDecision::AcceptH1Recall && dec_b == SprtDecision::AcceptH1Recall )
    {
        rep.double_triggers += 1u;
    }
    if ( alpha <= 0.51 )
    {
        const bool clarify = ( dec_a == SprtDecision::FallbackClarifyOnly ) ||
                             ( dec_b == SprtDecision::FallbackClarifyOnly );
        rep.ambig_clarify_count += clarify ? 1u : 0u;
        const bool blind = ( dec_a == SprtDecision::AcceptH1Recall ) || ( dec_b == SprtDecision::AcceptH1Recall );
        rep.ambig_blind_recalls += blind ? 1u : 0u;
    }
    if ( alpha >= 0.70 && dec_a == SprtDecision::AcceptH1Recall && dec_b != SprtDecision::AcceptH1Recall )
    {
        rep.clean_wins += 1u;
    }
}

Status run_rivalry_trial( const EcIndexTable& index, WaldSprtReadout& sprt_a, WaldSprtReadout& sprt_b,
                          const double alpha, const uint32_t max_windows, uint64_t& rng,
                          RivalryReport& rep ) noexcept
{
    const uint32_t num_intents = index.config().num_intents;
    const uint32_t intent_a = static_cast<uint32_t>( splitmix64_next( rng ) % num_intents );
    const uint32_t intent_b = ( intent_a + ( ( num_intents >= 3u ) ? 2u : 1u ) ) % num_intents;
    sprt_a.reset();
    sprt_b.reset();
    SprtDecision dec_a = SprtDecision::Undecided;
    SprtDecision dec_b = SprtDecision::Undecided;

    for ( uint32_t w = 0u; w < max_windows; ++w )
    {
        const SdrCode blend = synthesize_blended_sdr( intent_a, intent_b, num_intents, alpha, rng );
        std::array<float, kEcMaxIntents> scores {};
        const Status sc_st = index.score_intents( blend, true, scores );
        if ( !sc_st.ok() )
        {
            return sc_st;
        }
        const double diff = static_cast<double>( scores[intent_a] - scores[intent_b] ) /
                            static_cast<double>( kSdrDefaultK );
        const double margin = std::fabs( diff );
        const double llr_a = ( diff * kRivalryLlrGain ) + ( 0.06 * gaussian_sample( rng ) );
        const double prob_a = 1.0 / ( 1.0 + std::exp( -4.0 * diff ) );
        const double prob_b = 1.0 - prob_a;
        const Status sa = sprt_a.step_window( llr_a, prob_a, margin, dec_a );
        const Status sb = sprt_b.step_window( -llr_a, prob_b, margin, dec_b );
        if ( !sa.ok() || !sb.ok() )
        {
            return !sa.ok() ? sa : sb;
        }
        if ( dec_a != SprtDecision::Undecided && dec_b != SprtDecision::Undecided )
        {
            break;
        }
    }
    record_rivalry_outcome( alpha, dec_a, dec_b, rep );
    return Status {};
}

Status run_dialogue_turn2_distractor( const EcIndexTable& index, WaldSprtReadout& sprt, const uint32_t ep,
                                      uint64_t& rng ) noexcept
{
    const uint32_t num_intents = index.config().num_intents;
    sprt.reset();
    SprtDecision dec = SprtDecision::Undecided;
    for ( uint32_t w = 0u; w < 10u && dec == SprtDecision::Undecided; ++w )
    {
        const SdrCode neg = synthesize_hard_negative_sdr( ep + w, num_intents, rng );
        std::array<float, kEcMaxIntents> sc {};
        const Status st_s = index.score_intents( neg, true, sc );
        if ( !st_s.ok() )
        {
            return st_s;
        }
        uint32_t bc = 0u;
        float bv = 0.0f;
        float sv = 0.0f;
        extract_top2_scores( sc, num_intents, bc, bv, sv );
        const double nm = std::max( 0.0, static_cast<double>( bv - sv ) ) / static_cast<double>( kSdrDefaultK );
        const double delta_llr = ( ( nm - kLlrMarginPivot ) * kLlrMarginGain ) + ( 0.12 * gaussian_sample( rng ) );
        const double top1_prob = std::clamp( 0.25 + nm, 0.0, 1.0 );
        const Status st = sprt.step_window( delta_llr, top1_prob, nm, dec );
        if ( !st.ok() )
        {
            return st;
        }
    }
    return Status {};
}

Status run_single_dialogue_episode( const EcIndexTable& index, app::MemoryIndexBridge& bridge, WaldSprtReadout& sprt,
                                    const uint32_t ep, uint64_t& rng, ThreeTurnDialogueReport& rep,
                                    double& out_turn3_ms ) noexcept
{
    const uint32_t target_intent = ep % index.config().num_intents;
    const uint64_t key = 0x5100000000000000ULL + static_cast<uint64_t>( ep ) + 1ULL;
    app::MemoryBridgeEntry rec {};
    rec.tier0_key = key;
    rec.tier1_attr_id = 100u + ep;
    rec.sqlite_rowid = static_cast<int64_t>( ep ) + 1LL;
    rec.payload_crc32c = 0xA05A0000u ^ ep;
    rec.source_trust = 1u;
    rec.context_modality = app::kMemoryModalityVoice;
    rec.quarantined = false;
    const Status ins_st = bridge.insert( rec );
    if ( !ins_st.ok() )
    {
        return ins_st;
    }
    rep.turn1_stored += 1u;

    const Status t2_run = run_dialogue_turn2_distractor( index, sprt, ep, rng );
    if ( !t2_run.ok() )
    {
        return t2_run;
    }
    IntentRecallResult t2_res {};
    const Status t2_st = trigger_intent_recall( sprt, key, app::kMemoryModalityVoice, bridge, t2_res );
    rep.turn2_false_alarms += ( !t2_st.ok() || t2_res.recalled ) ? 1u : 0u;

    double mu = 0.0;
    SprtDecision dec = SprtDecision::Undecided;
    const Status t3_run =
        run_sprt_positive_trial( index, sprt, target_intent, ep % kEcProtocolDays, 0.14, rng, out_turn3_ms, mu, dec );
    if ( !t3_run.ok() )
    {
        return t3_run;
    }
    IntentRecallResult t3_res {};
    const Status t3_st = trigger_intent_recall( sprt, key, app::kMemoryModalityVoice, bridge, t3_res );
    if ( t3_st.ok() && t3_res.recalled && t3_res.entry.tier0_key == key &&
         t3_res.entry.tier1_attr_id == rec.tier1_attr_id )
    {
        rep.turn3_recalls_ok += 1u;
    }
    return Status {};
}

void compute_group_gini_and_hbp( const std::array<uint32_t, kEcSMax>& hits, const uint32_t s_max,
                                 const std::size_t count, EcCalibMetrics& metrics ) noexcept
{
    const uint32_t group_size = ceil_group_size( s_max );
    std::array<uint32_t, kEcNumGroups> group_loads {};
    for ( uint32_t g = 0u; g < kEcNumGroups; ++g )
    {
        const uint32_t start = g * group_size;
        const uint32_t len = ( start < s_max ) ? std::min( group_size, s_max - start ) : 0u;
        metrics.gini_per_group[g] = ( len > 0u ) ? compute_gini_coefficient( hits.data() + start, len ) : 0.0;
        for ( uint32_t j = 0u; j < len; ++j )
        {
            group_loads[g] += hits[start + j];
        }
    }
    metrics.gini_overall = compute_gini_coefficient( group_loads.data(), group_loads.size() );
    const double mean_group = static_cast<double>( count ) / static_cast<double>( kEcNumGroups );
    const uint32_t max_group = *std::max_element( group_loads.begin(), group_loads.end() );
    metrics.c_hbp = ( mean_group > 0.0 ) ? ( static_cast<double>( max_group ) / mean_group ) : 0.0;
}

}  // namespace

SdrCode synthesize_intent_sdr( const uint32_t intent_id, const uint32_t num_intents, const uint32_t day,
                               const double dropout_rate, uint64_t& rng ) noexcept
{
    std::array<uint16_t, kSdrDefaultK> proto {};
    build_intent_prototype( intent_id, num_intents, proto );
    const double drop_p = std::clamp( dropout_rate, 0.0, 0.95 );
    SdrCode code {};
    uint32_t set_bits = 0u;
    for ( uint32_t j = 0u; j < kSdrDefaultK; ++j )
    {
        const bool drop = ( uniform01( rng ) < drop_p );
        const uint32_t drift = ( j < 2u ) ? ( day % 3u ) : 0u;
        const uint32_t bit = drop ? static_cast<uint32_t>( splitmix64_next( rng ) % kSdrDim )
                                  : ( ( static_cast<uint32_t>( proto[j] ) + drift ) % kSdrDim );
        set_bits += set_sdr_bit( code, bit ) ? 1u : 0u;
    }
    fill_sdr_to_k( code, set_bits, kSdrDefaultK, static_cast<uint32_t>( proto[0] ) );
    return code;
}

Status EcIndexTable::configure( const EcIndexConfig& cfg ) noexcept
{
    if ( !validate_ec_config( cfg ) )
    {
        return Status( Errc::Invalid, "invalid EC index config" );
    }
    const std::size_t total_entries =
        static_cast<std::size_t>( cfg.s_max ) * static_cast<std::size_t>( cfg.fanout );
    try
    {
        std::vector<EcOutEntry> tmp( total_entries, EcOutEntry {} );
        entries_.swap( tmp );
    }
    catch ( const std::bad_alloc& )
    {
        return Status( Errc::NoMemory, "EC index allocation failed" );
    }
    module_intent_.fill( 0u );
    module_hits_.fill( 0u );
    intent_int8_scales_.fill( 1.0f );
    cfg_ = cfg;
    configured_ = true;
    trained_ = false;
    return Status {};
}

void EcIndexTable::populate_module_learnable( const uint32_t mod_id, const uint32_t intent_id,
                                              const std::array<float, kSdrDim>& diff_weights,
                                              const uint64_t seed ) noexcept
{
    std::array<std::pair<float, uint16_t>, kSdrDim> ranked {};
    uint64_t rng = seed ^ ( static_cast<uint64_t>( mod_id ) * 0x9E3779B97F4A7C15ULL );
    for ( uint32_t b = 0u; b < kSdrDim; ++b )
    {
        const float jitter = static_cast<float>( ( uniform01( rng ) - 0.5 ) * 0.04 );
        const float score = std::fabs( diff_weights[b] ) + jitter;
        ranked[b] = std::make_pair( score, static_cast<uint16_t>( b ) );
    }
    std::sort( ranked.begin(), ranked.end(),
               []( const std::pair<float, uint16_t>& a, const std::pair<float, uint16_t>& b ) noexcept
               {
                   if ( a.first != b.first )
                   {
                       return a.first > b.first;
                   }
                   return a.second < b.second;
               } );

    const std::size_t base = static_cast<std::size_t>( mod_id ) * static_cast<std::size_t>( cfg_.fanout );
    for ( uint32_t j = 0u; j < cfg_.fanout; ++j )
    {
        const uint16_t bit = ranked[j].second;
        EcOutEntry entry {};
        entry.src_bit = bit;
        entry.intent_id = static_cast<uint16_t>( intent_id );
        entry.weight_q11 = clamp_q11( static_cast<double>( diff_weights[bit] ) );
        entry.weight_i8 = 0;
        entry.flags = static_cast<uint8_t>( kEcFlagActive | kEcFlagLearnable );
        entries_[base + j] = entry;
    }
}

void EcIndexTable::populate_module_random( const uint32_t mod_id, const uint32_t intent_id,
                                           const uint64_t seed ) noexcept
{
    std::array<uint16_t, kSdrDim> perm {};
    for ( uint32_t b = 0u; b < kSdrDim; ++b )
    {
        perm[b] = static_cast<uint16_t>( b );
    }
    uint64_t rng = seed ^ ( static_cast<uint64_t>( mod_id ) * 0xBF58476D1CE4E5B9ULL );
    for ( uint32_t b = 0u; b < cfg_.fanout; ++b )
    {
        const uint32_t swap_idx = b + static_cast<uint32_t>( splitmix64_next( rng ) % ( kSdrDim - b ) );
        std::swap( perm[b], perm[swap_idx] );
    }
    const std::size_t base = static_cast<std::size_t>( mod_id ) * static_cast<std::size_t>( cfg_.fanout );
    for ( uint32_t j = 0u; j < cfg_.fanout; ++j )
    {
        const double w = ( uniform01( rng ) * 2.0 ) - 1.0;
        EcOutEntry entry {};
        entry.src_bit = perm[j];
        entry.intent_id = static_cast<uint16_t>( intent_id );
        entry.weight_q11 = clamp_q11( w * 0.25 );
        entry.weight_i8 = 0;
        entry.flags = kEcFlagActive;
        entries_[base + j] = entry;
    }
}

Status EcIndexTable::train_out_lists( const SdrCode* const sdrs, const uint32_t* const labels,
                                      const std::size_t count, const uint64_t seed ) noexcept
{
    if ( !configured_ )
    {
        return Status( Errc::Failed, "EC index not configured" );
    }
    if ( cfg_.num_intents == 0u || cfg_.num_intents > kEcMaxIntents )
    {
        return Status( Errc::Invalid, "invalid num_intents" );
    }
    if ( sdrs == nullptr || labels == nullptr || count == 0u )
    {
        return Status( Errc::Invalid, "empty training set" );
    }

    std::array<std::array<float, kSdrDim>, kEcMaxIntents> global_diff {};
    const Status diff_st =
        compute_global_diff_table( sdrs, labels, count, cfg_.num_intents, cfg_.min_records_per_intent, global_diff );
    if ( !diff_st.ok() )
    {
        return diff_st;
    }

    const uint32_t group_size = ceil_group_size( cfg_.s_max );
    for ( uint32_t g = 0u; g < kEcNumGroups; ++g )
    {
        const uint32_t start = g * group_size;
        const uint32_t end = std::min( cfg_.s_max, start + group_size );
        if ( start >= end )
        {
            continue;
        }
        std::array<std::array<float, kSdrDim>, kEcMaxIntents> blended {};
        compute_stratum_blended_diff( sdrs, labels, count, cfg_.num_intents, g, global_diff, blended );
        for ( uint32_t m = start; m < end; ++m )
        {
            const uint32_t intent_id = m % cfg_.num_intents;
            module_intent_[m] = static_cast<uint16_t>( intent_id );
            if ( cfg_.use_learnable_out_lists )
            {
                populate_module_learnable( m, intent_id, blended[intent_id], seed );
            }
            else
            {
                populate_module_random( m, intent_id, seed );
            }
        }
    }

    module_hits_.fill( 0u );
    quantize_int8();
    trained_ = true;
    return Status {};
}

void EcIndexTable::quantize_int8() noexcept
{
    if ( !configured_ )
    {
        return;
    }
    std::array<float, kEcMaxIntents> max_abs {};
    for ( const EcOutEntry& e : entries_ )
    {
        if ( ( e.flags & kEcFlagActive ) == 0u )
        {
            continue;
        }
        const float w = static_cast<float>( e.weight_q11 ) / static_cast<float>( kQ11Scale );
        max_abs[e.intent_id] = std::max( max_abs[e.intent_id], std::fabs( w ) );
    }
    for ( uint32_t c = 0u; c < cfg_.num_intents; ++c )
    {
        intent_int8_scales_[c] = ( max_abs[c] > 1.0e-9f ) ? ( max_abs[c] / 127.0f ) : 1.0f;
    }
    for ( EcOutEntry& e : entries_ )
    {
        if ( ( e.flags & kEcFlagActive ) == 0u )
        {
            e.weight_i8 = 0;
            continue;
        }
        const float w = static_cast<float>( e.weight_q11 ) / static_cast<float>( kQ11Scale );
        e.weight_i8 = quantize_sym_i8( w, intent_int8_scales_[e.intent_id] );
    }
}

float EcIndexTable::score_single_module( const uint32_t mod_id, const SdrCode& sdr,
                                         const bool use_int8 ) const noexcept
{
    const std::size_t base = static_cast<std::size_t>( mod_id ) * static_cast<std::size_t>( cfg_.fanout );
    float acc = 0.0f;
    const float inv_q11 = 1.0f / static_cast<float>( kQ11Scale );
    for ( uint32_t j = 0u; j < cfg_.fanout; ++j )
    {
        const EcOutEntry& e = entries_[base + j];
        if ( ( e.flags & kEcFlagActive ) == 0u || e.src_bit >= kSdrDim || !sdr_bit_is_set( sdr, e.src_bit ) )
        {
            continue;
        }
        const float w = use_int8 ? ( static_cast<float>( e.weight_i8 ) * intent_int8_scales_[e.intent_id] )
                                 : ( static_cast<float>( e.weight_q11 ) * inv_q11 );
        acc += w;
    }
    return acc;
}

uint32_t EcIndexTable::select_stratum_module( const uint32_t intent_id, const SdrCode& sdr,
                                              const bool use_int8 ) const noexcept
{
    const uint32_t group_size = ceil_group_size( cfg_.s_max );
    std::array<uint32_t, kEcNumGroups> group_hits {};
    for ( uint32_t m = 0u; m < cfg_.s_max; ++m )
    {
        const uint32_t g = std::min( m / group_size, kEcNumGroups - 1u );
        group_hits[g] += module_hits_[m];
    }
    uint32_t chosen_mod = intent_id;
    float best_obj = -std::numeric_limits<float>::infinity();
    for ( uint32_t m = 0u; m < cfg_.s_max; ++m )
    {
        if ( module_intent_[m] != intent_id )
        {
            continue;
        }
        const uint32_t g = std::min( m / group_size, kEcNumGroups - 1u );
        const float raw_score = score_single_module( m, sdr, use_int8 );
        const float pen = ( kStratumLoadPenalty * static_cast<float>( group_hits[g] ) ) +
                          ( 0.05f * static_cast<float>( module_hits_[m] ) );
        const float obj = raw_score - pen;
        if ( obj > best_obj )
        {
            best_obj = obj;
            chosen_mod = m;
        }
    }
    return chosen_mod;
}

Status EcIndexTable::score_intents( const SdrCode& sdr, const bool use_int8,
                                    std::array<float, kEcMaxIntents>& out_scores ) const noexcept
{
    if ( !configured_ || !trained_ )
    {
        return Status( Errc::Failed, "EC index not trained" );
    }
    std::array<float, kEcMaxIntents> sums {};
    std::array<uint32_t, kEcMaxIntents> counts {};
    for ( uint32_t m = 0u; m < cfg_.s_max; ++m )
    {
        const uint32_t c = module_intent_[m];
        sums[c] += score_single_module( m, sdr, use_int8 );
        counts[c] += 1u;
    }
    out_scores.fill( 0.0f );
    for ( uint32_t c = 0u; c < cfg_.num_intents; ++c )
    {
        out_scores[c] = ( counts[c] > 0u ) ? ( sums[c] / static_cast<float>( counts[c] ) ) : 0.0f;
    }
    return Status {};
}

Status EcIndexTable::predict_intent( const SdrCode& sdr, const bool use_int8, uint32_t& out_intent,
                                     float& out_margin, uint32_t& out_module_id ) noexcept
{
    std::array<float, kEcMaxIntents> scores {};
    const Status st = score_intents( sdr, use_int8, scores );
    if ( !st.ok() )
    {
        return st;
    }
    uint32_t best_c = 0u;
    float best_v = 0.0f;
    float second_v = 0.0f;
    extract_top2_scores( scores, cfg_.num_intents, best_c, best_v, second_v );
    const uint32_t chosen_mod = select_stratum_module( best_c, sdr, use_int8 );
    module_hits_[chosen_mod] += 1u;
    out_intent = best_c;
    out_margin = std::max( 0.0f, best_v - second_v );
    out_module_id = chosen_mod;
    return Status {};
}

Status EcIndexTable::measure_metrics( const SdrCode* const queries, const uint32_t* const labels,
                                      const std::size_t count, const bool use_int8,
                                      EcCalibMetrics& out ) noexcept
{
    if ( !configured_ || !trained_ )
    {
        return Status( Errc::Failed, "EC index not trained" );
    }
    if ( queries == nullptr || labels == nullptr || count == 0u )
    {
        return Status( Errc::Invalid, "empty queries" );
    }
    for ( std::size_t i = 0u; i < count; ++i )
    {
        if ( labels[i] >= cfg_.num_intents )
        {
            return Status( Errc::Invalid, "query label out of range" );
        }
    }
    const std::array<uint32_t, kEcSMax> saved_hits = module_hits_;
    module_hits_.fill( 0u );
    uint32_t correct = 0u;
    for ( std::size_t i = 0u; i < count; ++i )
    {
        uint32_t pred = 0u;
        float margin = 0.0f;
        uint32_t mod_id = 0u;
        const Status st = predict_intent( queries[i], use_int8, pred, margin, mod_id );
        if ( !st.ok() )
        {
            module_hits_ = saved_hits;
            return st;
        }
        correct += ( pred == labels[i] ) ? 1u : 0u;
    }

    EcCalibMetrics metrics {};
    metrics.c_rc = static_cast<double>( correct ) / static_cast<double>( count );
    compute_group_gini_and_hbp( module_hits_, cfg_.s_max, count, metrics );
    metrics.interface_bytes = interface_bytes();
    metrics.budget_ok = ( metrics.interface_bytes <= kEcInterfaceBudgetBytes );
    out = metrics;
    return Status {};
}

void EcIndexTable::reset_hit_counters() noexcept
{
    module_hits_.fill( 0u );
}

std::size_t EcIndexTable::interface_bytes() const noexcept
{
    return entries_.size() * sizeof( EcOutEntry );
}

bool EcIndexTable::configured() const noexcept
{
    return configured_;
}

bool EcIndexTable::trained() const noexcept
{
    return trained_;
}

const EcIndexConfig& EcIndexTable::config() const noexcept
{
    return cfg_;
}

Status WaldSprtReadout::configure( const SprtConfig& cfg ) noexcept
{
    if ( !validate_sprt_config( cfg ) )
    {
        return Status( Errc::Invalid, "invalid SPRT config" );
    }
    cfg_ = cfg;
    configured_ = true;
    reset();
    return Status {};
}

void WaldSprtReadout::reset() noexcept
{
    state_ = SprtState {};
}

Status WaldSprtReadout::step_window( const double delta_llr, const double top1_prob, const double margin,
                                     SprtDecision& out_decision ) noexcept
{
    if ( !configured_ )
    {
        return Status( Errc::Failed, "SPRT not configured" );
    }
    if ( !std::isfinite( delta_llr ) || !std::isfinite( top1_prob ) || !std::isfinite( margin ) ||
         top1_prob < 0.0 || top1_prob > 1.0 || margin < 0.0 )
    {
        return Status( Errc::Invalid, "invalid SPRT input" );
    }
    if ( state_.decision != SprtDecision::Undecided )
    {
        out_decision = state_.decision;
        return Status {};
    }
    const double next_sum = state_.llr_sum + delta_llr;
    if ( !std::isfinite( next_sum ) )
    {
        return Status( Errc::Invalid, "SPRT LLR overflow" );
    }

    state_.llr_sum = next_sum;
    state_.windows += 1u;
    state_.mu_per_window = state_.llr_sum / static_cast<double>( state_.windows );

    if ( state_.llr_sum >= cfg_.ln_a )
    {
        state_.decision = SprtDecision::AcceptH1Recall;
        state_.trigger_recall = true;
        state_.clarify_only = false;
        out_decision = state_.decision;
        return Status {};
    }
    if ( state_.llr_sum <= cfg_.ln_b )
    {
        state_.decision = SprtDecision::RejectH0;
        state_.trigger_recall = false;
        state_.clarify_only = false;
        out_decision = state_.decision;
        return Status {};
    }
    if ( state_.windows >= cfg_.max_windows_p95 )
    {
        const bool clarify =
            ( top1_prob >= cfg_.clarify_min_prob ) && ( margin < cfg_.clarify_min_margin );
        state_.decision = clarify ? SprtDecision::FallbackClarifyOnly : SprtDecision::RejectH0;
        state_.trigger_recall = false;
        state_.clarify_only = clarify;
        out_decision = state_.decision;
        return Status {};
    }
    out_decision = SprtDecision::Undecided;
    return Status {};
}

SprtState WaldSprtReadout::state() const noexcept
{
    return state_;
}

const SprtConfig& WaldSprtReadout::config() const noexcept
{
    return cfg_;
}

bool WaldSprtReadout::configured() const noexcept
{
    return configured_;
}

uint32_t sprt_cadence_window_ms( const SprtCadenceMode mode ) noexcept
{
    switch ( mode )
    {
        case SprtCadenceMode::CorticalSdr10Ms:
            return kSprtWindowMs;
        case SprtCadenceMode::ZipformerChunk160Ms:
            return kSprtZipformerChunkMs;
        default:
            return 0u;
    }
}

Status configure_sprt_cadence( const SprtCadenceMode mode, SprtConfig& out_cfg ) noexcept
{
    switch ( mode )
    {
        case SprtCadenceMode::CorticalSdr10Ms:
            out_cfg.window_ms = kSprtWindowMs;
            out_cfg.max_windows_p95 = kSprtP95MaxWindows;
            return Status {};
        case SprtCadenceMode::ZipformerChunk160Ms:
            out_cfg.window_ms = kSprtZipformerChunkMs;
            out_cfg.max_windows_p95 = kSprtZipformerP95MaxWindows;
            return Status {};
        default:
            return Status( Errc::Invalid, "unknown SPRT cadence mode" );
    }
}

Status validate_biocore_dt_ms_strict( const double dt_ms ) noexcept
{
    if ( !std::isfinite( dt_ms ) )
    {
        return Status( Errc::Invalid, "non-finite biocore dt_ms" );
    }
    if ( std::fabs( dt_ms - kBiocoreRequiredDtMs ) > kBiocoreDtToleranceMs )
    {
        return Status( Errc::Invalid, "biocore dt_ms must remain strictly 0.5 ms (AC-05-N1)" );
    }
    return Status {};
}

double compute_gini_coefficient( const uint32_t* const counts, const std::size_t n ) noexcept
{
    if ( counts == nullptr || n == 0u )
    {
        return 0.0;
    }
    if ( n <= kEcSMax )
    {
        std::array<uint32_t, kEcSMax> buf {};
        std::copy( counts, counts + n, buf.begin() );
        std::sort( buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>( n ) );
        return compute_gini_sorted_span( buf.data(), n );
    }
    try
    {
        std::vector<uint32_t> sorted( counts, counts + n );
        std::sort( sorted.begin(), sorted.end() );
        return compute_gini_sorted_span( sorted.data(), n );
    }
    catch ( const std::bad_alloc& )
    {
        return 0.0;
    }
}

WilsonCi compute_wilson_95_ci( const uint32_t successes, const uint32_t trials ) noexcept
{
    WilsonCi ci {};
    if ( trials == 0u )
    {
        return ci;
    }
    const uint32_t k = std::min( successes, trials );
    const double nf = static_cast<double>( trials );
    const double p = static_cast<double>( k ) / nf;
    const double z2 = kWilsonZ * kWilsonZ;
    const double denom = 1.0 + ( z2 / nf );
    const double center = ( p + ( z2 / ( 2.0 * nf ) ) ) / denom;
    const double half =
        ( kWilsonZ * std::sqrt( ( ( p * ( 1.0 - p ) ) / nf ) + ( z2 / ( 4.0 * nf * nf ) ) ) ) / denom;
    ci.rate = p;
    ci.lower = std::clamp( center - half, 0.0, 1.0 );
    ci.upper = std::clamp( center + half, 0.0, 1.0 );
    return ci;
}

Status trigger_intent_recall( const WaldSprtReadout& sprt, const uint64_t tier0_key,
                              const uint8_t expected_modality, const app::MemoryIndexBridge& bridge,
                              IntentRecallResult& out ) noexcept
{
    if ( !sprt.configured() )
    {
        return Status( Errc::Failed, "SPRT not configured" );
    }
    const SprtState st = sprt.state();
    IntentRecallResult res {};
    if ( st.decision == SprtDecision::FallbackClarifyOnly )
    {
        res.clarify_required = true;
        out = res;
        return Status {};
    }
    if ( st.decision != SprtDecision::AcceptH1Recall || !st.trigger_recall )
    {
        out = res;
        return Status {};
    }
    app::MemoryBridgeEntry entry {};
    const Status find_st = bridge.find_trusted_by_tier0_key( tier0_key, entry );
    if ( !find_st.ok() )
    {
        return find_st;
    }
    if ( entry.context_modality != expected_modality )
    {
        return Status( Errc::Invalid, "context modality mismatch on recall" );
    }
    res.recalled = true;
    res.clarify_required = false;
    res.entry = entry;
    out = res;
    return Status {};
}

Status run_5fold_stratified_cv( const SdrCode* const sdrs, const uint32_t* const labels,
                                const std::size_t count, const uint32_t num_intents,
                                const bool use_learnable, const uint64_t seed,
                                CvParityReport& out ) noexcept
{
    if ( sdrs == nullptr || labels == nullptr || count < kEcCvFolds || num_intents < 2u ||
         num_intents > kEcMaxIntents )
    {
        return Status( Errc::Invalid, "invalid CV inputs" );
    }

    std::vector<uint32_t> fold_of;
    try
    {
        fold_of.assign( count, 0u );
    }
    catch ( const std::bad_alloc& )
    {
        return Status( Errc::NoMemory, "CV fold buffer allocation failed" );
    }
    std::array<uint32_t, kEcMaxIntents> class_seen {};
    for ( std::size_t i = 0u; i < count; ++i )
    {
        if ( labels[i] >= num_intents )
        {
            return Status( Errc::Invalid, "CV label out of range" );
        }
        fold_of[i] = class_seen[labels[i]] % kEcCvFolds;
        class_seen[labels[i]] += 1u;
    }
    for ( uint32_t c = 0u; c < num_intents; ++c )
    {
        if ( class_seen[c] < kEcCvFolds )
        {
            return Status( Errc::Invalid, "each intent needs >= 5 samples for 5-fold CV" );
        }
    }

    EcIndexTable table;
    EcIndexConfig cfg {};
    cfg.num_intents = num_intents;
    cfg.min_records_per_intent = 1u;
    cfg.use_learnable_out_lists = use_learnable;
    const Status cfg_st = table.configure( cfg );
    if ( !cfg_st.ok() )
    {
        return cfg_st;
    }

    uint32_t fp32_ok = 0u;
    uint32_t int8_ok = 0u;
    for ( uint32_t fold = 0u; fold < kEcCvFolds; ++fold )
    {
        const Status f_st = eval_cv_fold( table, sdrs, labels, fold_of, fold, seed, fp32_ok, int8_ok );
        if ( !f_st.ok() )
        {
            return f_st;
        }
    }

    CvParityReport rep {};
    const uint32_t trials = static_cast<uint32_t>( count );
    rep.fp32_ci = compute_wilson_95_ci( fp32_ok, trials );
    rep.int8_ci = compute_wilson_95_ci( int8_ok, trials );
    rep.fp32_acc = rep.fp32_ci.rate;
    rep.int8_acc = rep.int8_ci.rate;
    rep.parity_drop_pp = std::fabs( rep.fp32_acc - rep.int8_acc ) * 100.0;
    rep.cv_pass = ( rep.fp32_acc >= kEcMinCvAccuracy ) && ( rep.int8_acc >= kEcMinCvAccuracy );
    rep.parity_pass = ( rep.parity_drop_pp <= kEcMaxInt8ParityDropPp );
    out = rep;
    return Status {};
}

Status evaluate_sprt_asn_and_fa( const EcIndexTable& index, const SprtConfig& cfg, const uint32_t pos_trials,
                                 const uint32_t neg_windows, const double noise_sigma, const uint64_t seed,
                                 SprtEvalReport& out ) noexcept
{
    if ( !index.configured() || !index.trained() || pos_trials == 0u || neg_windows < kSprtMinNegWindows ||
         !std::isfinite( noise_sigma ) || noise_sigma < 0.0 )
    {
        return Status( Errc::Invalid, "invalid SPRT eval args" );
    }
    WaldSprtReadout sprt;
    const Status cfg_st = sprt.configure( cfg );
    if ( !cfg_st.ok() )
    {
        return cfg_st;
    }

    std::vector<double> latencies_ms;
    try
    {
        latencies_ms.reserve( pos_trials );
    }
    catch ( const std::bad_alloc& )
    {
        return Status( Errc::NoMemory, "SPRT latency buffer allocation failed" );
    }

    uint64_t rng = seed;
    double sum_mu = 0.0;
    SprtEvalReport rep {};
    rep.pos_trials = pos_trials;
    rep.neg_windows_tested = neg_windows;

    for ( uint32_t t = 0u; t < pos_trials; ++t )
    {
        double lat_ms = 0.0;
        double mu = 0.0;
        SprtDecision dec = SprtDecision::Undecided;
        const Status st = run_sprt_positive_trial( index, sprt, t % index.config().num_intents,
                                                   t % kEcProtocolDays, noise_sigma, rng, lat_ms, mu, dec );
        if ( !st.ok() )
        {
            return st;
        }
        sum_mu += mu;
        latencies_ms.push_back( lat_ms );
        rep.pos_accepted += ( dec == SprtDecision::AcceptH1Recall ) ? 1u : 0u;
        rep.clarify_fallbacks += ( dec == SprtDecision::FallbackClarifyOnly ) ? 1u : 0u;
    }

    const Status neg_st = eval_sprt_negative_windows( index, sprt, neg_windows, noise_sigma, rng, rep.false_alarms );
    if ( !neg_st.ok() )
    {
        return neg_st;
    }

    std::sort( latencies_ms.begin(), latencies_ms.end() );
    rep.mean_mu_per_win = sum_mu / static_cast<double>( pos_trials );
    rep.p50_ms = percentile_sorted( latencies_ms, 0.50 );
    rep.p95_ms = percentile_sorted( latencies_ms, 0.95 );
    rep.fa_ci = compute_wilson_95_ci( rep.false_alarms, neg_windows );
    const double max_p95_ms = static_cast<double>( static_cast<uint64_t>( cfg.max_windows_p95 ) *
                                                   static_cast<uint64_t>( cfg.window_ms ) );
    const bool accept_ok =
        ( static_cast<uint64_t>( rep.pos_accepted ) * 100ULL ) >= ( static_cast<uint64_t>( pos_trials ) * 95ULL );
    rep.pass = ( rep.mean_mu_per_win >= kSprtMinMuP50Max ) && ( rep.p95_ms <= max_p95_ms ) &&
               ( rep.fa_ci.upper <= cfg.alpha ) && accept_ok;
    out = rep;
    return Status {};
}

Status evaluate_rivalry( const EcIndexTable& index, const SprtConfig& cfg, const uint32_t trials_per_alpha,
                         const uint64_t seed, RivalryReport& out ) noexcept
{
    if ( !index.configured() || !index.trained() || trials_per_alpha == 0u )
    {
        return Status( Errc::Invalid, "invalid rivalry args" );
    }
    WaldSprtReadout sprt_a;
    WaldSprtReadout sprt_b;
    const Status s1 = sprt_a.configure( cfg );
    const Status s2 = sprt_b.configure( cfg );
    if ( !s1.ok() || !s2.ok() )
    {
        return !s1.ok() ? s1 : s2;
    }

    const std::array<double, 4> alphas { 0.50, 0.60, 0.70, 0.80 };
    uint64_t rng = seed;
    RivalryReport rep {};

    for ( const double alpha : alphas )
    {
        for ( uint32_t t = 0u; t < trials_per_alpha; ++t )
        {
            rep.total_trials += 1u;
            const Status st = run_rivalry_trial( index, sprt_a, sprt_b, alpha, cfg.max_windows_p95, rng, rep );
            if ( !st.ok() )
            {
                return st;
            }
        }
    }

    const uint64_t expected_clean = 2ULL * static_cast<uint64_t>( trials_per_alpha );
    const bool clarify_ok = ( static_cast<uint64_t>( rep.ambig_clarify_count ) * 100ULL ) >=
                            ( static_cast<uint64_t>( trials_per_alpha ) * 90ULL );
    const bool clean_ok = ( static_cast<uint64_t>( rep.clean_wins ) * 100ULL ) >= ( expected_clean * 95ULL );
    rep.pass = ( rep.double_triggers == 0u ) && ( rep.ambig_blind_recalls == 0u ) && clarify_ok && clean_ok;
    out = rep;
    return Status {};
}

Status run_three_turn_recall_dialogue( const EcIndexTable& index, app::MemoryIndexBridge& bridge,
                                       const SprtConfig& sprt_cfg, const uint32_t num_episodes,
                                       const uint64_t seed, ThreeTurnDialogueReport& out ) noexcept
{
    if ( !index.configured() || !index.trained() || num_episodes == 0u )
    {
        return Status( Errc::Invalid, "invalid dialogue args" );
    }
    WaldSprtReadout sprt;
    const Status s_cfg = sprt.configure( sprt_cfg );
    if ( !s_cfg.ok() )
    {
        return s_cfg;
    }

    std::vector<double> turn3_latencies_ms;
    try
    {
        turn3_latencies_ms.reserve( num_episodes );
    }
    catch ( const std::bad_alloc& )
    {
        return Status( Errc::NoMemory, "dialogue latency buffer allocation failed" );
    }

    uint64_t rng = seed;
    ThreeTurnDialogueReport rep {};
    rep.episodes_tested = num_episodes;

    for ( uint32_t ep = 0u; ep < num_episodes; ++ep )
    {
        double lat_ms = 0.0;
        const Status st = run_single_dialogue_episode( index, bridge, sprt, ep, rng, rep, lat_ms );
        if ( !st.ok() )
        {
            return st;
        }
        turn3_latencies_ms.push_back( lat_ms );
    }

    std::sort( turn3_latencies_ms.begin(), turn3_latencies_ms.end() );
    rep.turn3_p95_ms = percentile_sorted( turn3_latencies_ms, 0.95 );
    const double max_p95_ms = static_cast<double>( static_cast<uint64_t>( sprt_cfg.max_windows_p95 ) *
                                                   static_cast<uint64_t>( sprt_cfg.window_ms ) );
    rep.pass = ( rep.turn1_stored == num_episodes ) && ( rep.turn2_false_alarms == 0u ) &&
               ( rep.turn3_recalls_ok == num_episodes ) && ( rep.turn3_p95_ms <= max_p95_ms );
    out = rep;
    return Status {};
}

}  // namespace light_ai::audio
