// SPDX-License-Identifier: MIT
// src/audio/voice_sdr_zipformer.cpp
// PR-W4-07 (PR-VOICE-SDR-ZIPFORMER) implementation: zero-heap SdrEncoder, Zipformer streaming adapter,
// CORE_2 PiMutex budget verifier, A55 shadow ASR thermal-aware scheduler, and SDR gate math.

#include <algorithm>
#include <cmath>
#include <limits>

#include "audio/voice_sdr_zipformer.hpp"

namespace light_ai::audio
{
namespace
{
    uint64_t splitmix64_next( uint64_t& state ) noexcept
    {
        state += 0x9E3779B97F4A7C15uLL;
        uint64_t z = state;
        z = ( z ^ ( z >> 30u ) ) * 0xBF58476D1CE4E5B9uLL;
        z = ( z ^ ( z >> 27u ) ) * 0x94D049BB133111EBuLL;
        return z ^ ( z >> 31u );
    }

    uint32_t popcount_u64( const uint64_t v ) noexcept
    {
        return static_cast<uint32_t>( __builtin_popcountll( v ) );
    }

    bool all_finite_mel( const std::array<float, kMelBins>& mel ) noexcept
    {
        for ( const float v : mel )
        {
            if ( !std::isfinite( v ) )
            {
                return false;
            }
        }
        return true;
    }

    bool all_finite_scores( const std::array<float, kSdrDim>& scores ) noexcept
    {
        for ( const float v : scores )
        {
            if ( !std::isfinite( v ) )
            {
                return false;
            }
        }
        return true;
    }

    float bipolar_weight_bit( const std::array<uint64_t, kSdrPackedWWords>& w_packed,
                              const uint32_t row, const uint32_t col ) noexcept
    {
        const uint32_t bit_idx = ( row * kSdrDim ) + col;
        const uint64_t word = w_packed[bit_idx >> 6u];
        const bool set = ( ( word >> ( bit_idx & 63u ) ) & 1uLL ) != 0uLL;
        return set ? 1.0f : -1.0f;
    }
}  // namespace

Status validate_sdr_config( const SdrEncoderConfig& cfg ) noexcept
{
    if ( ( cfg.k_active == 0u ) || ( cfg.k_active >= kSdrDim ) )
    {
        return make_status( Errc::Invalid, "sdr k_active out of range" );
    }
    if ( ( cfg.lookback_frames == 0u ) || ( cfg.lookback_frames > kSdrLookbackFrames ) )
    {
        return make_status( Errc::Invalid, "sdr lookback_frames out of range" );
    }
    if ( !std::isfinite( cfg.silence_ema_alpha ) || ( cfg.silence_ema_alpha <= 0.0f ) || ( cfg.silence_ema_alpha > 1.0f ) )
    {
        return make_status( Errc::Invalid, "sdr silence_ema_alpha out of range" );
    }
    if ( !std::isfinite( cfg.onset_weight ) || ( cfg.onset_weight < 0.0f ) ||
         !std::isfinite( cfg.offset_weight ) || ( cfg.offset_weight < 0.0f ) )
    {
        return make_status( Errc::Invalid, "sdr delta weights invalid" );
    }
    if ( !std::isfinite( cfg.stdp_decay ) || ( cfg.stdp_decay < 0.0f ) || ( cfg.stdp_decay > 1.0f ) )
    {
        return make_status( Errc::Invalid, "sdr stdp_decay out of range" );
    }
    return Status {};
}

Status validate_zipformer_config( const ZipformerStreamConfig& cfg ) noexcept
{
    if ( cfg.chunk_frames != kZipformerChunkFrames )
    {
        return make_status( Errc::Invalid, "zipformer chunk_frames must be 16 (160 ms)" );
    }
    if ( cfg.npu_core_mask != kVoiceNpuCoreMask )
    {
        return make_status( Errc::Invalid, "zipformer must run exclusively on NPU CORE_2" );
    }
    if ( cfg.selected_layer >= kZipformerMaxLayers )
    {
        return make_status( Errc::Invalid, "zipformer selected_layer out of range" );
    }
    if ( ( cfg.kws_budget_ms == 0u ) || ( cfg.kws_budget_ms > kCore2KwsBudgetMs ) ||
         ( cfg.zipformer_budget_ms == 0u ) || ( cfg.zipformer_budget_ms > kCore2ZipformerBudgetMs ) ||
         ( cfg.vocos_budget_ms == 0u ) || ( cfg.vocos_budget_ms > kCore2VocosFp16BudgetMs ) )
    {
        return make_status( Errc::Invalid, "CORE_2 PiMutex budget exceeds contract" );
    }
    if ( ( cfg.wake_to_intent_max_ms == 0u ) || ( cfg.wake_to_intent_max_ms > kWakeToIntentHardGateMs ) )
    {
        return make_status( Errc::Invalid, "wake_to_intent_max_ms exceeds 300 ms gate" );
    }
    return Status {};
}

uint32_t sdr_popcount( const SdrCode& code ) noexcept
{
    uint32_t total = 0u;
    for ( const uint64_t w : code.bits )
    {
        total += popcount_u64( w );
    }
    return total;
}

double sdr_jaccard( const SdrCode& a, const SdrCode& b ) noexcept
{
    uint32_t inter = 0u;
    uint32_t uni = 0u;
    for ( std::size_t i = 0u; i < kSdrWords; ++i )
    {
        inter += popcount_u64( a.bits[i] & b.bits[i] );
        uni += popcount_u64( a.bits[i] | b.bits[i] );
    }
    if ( uni == 0u )
    {
        return 0.0;
    }
    return static_cast<double>( inter ) / static_cast<double>( uni );
}

Status pool_utterance_sdr( const SdrCode* const frames, const std::size_t count,
                           const uint32_t k_active, SdrCode& out ) noexcept
{
    if ( ( frames == nullptr ) || ( count == 0u ) || ( k_active == 0u ) || ( k_active >= kSdrDim ) )
    {
        return make_status( Errc::Invalid, "pool_utterance_sdr invalid arguments" );
    }
    std::array<uint32_t, kSdrDim> hist {};
    for ( std::size_t f = 0u; f < count; ++f )
    {
        for ( uint32_t b = 0u; b < kSdrDim; ++b )
        {
            const uint64_t word = frames[f].bits[b >> 6u];
            if ( ( ( word >> ( b & 63u ) ) & 1uLL ) != 0uLL )
            {
                ++hist[b];
            }
        }
    }
    std::array<uint32_t, kSdrDim> idx {};
    for ( uint32_t i = 0u; i < kSdrDim; ++i )
    {
        idx[i] = i;
    }
    std::nth_element( idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>( k_active ), idx.end(),
                      [&hist]( const uint32_t a, const uint32_t b ) noexcept {
                          if ( hist[a] != hist[b] )
                          {
                              return hist[a] > hist[b];
                          }
                          return a < b;
                      } );
    SdrCode pooled {};
    pooled.active_count = static_cast<uint16_t>( k_active );
    pooled.mode = frames[count - 1u].mode;
    for ( uint32_t i = 0u; i < k_active; ++i )
    {
        const uint32_t bit = idx[i];
        pooled.bits[bit >> 6u] |= ( uint64_t { 1u } << ( bit & 63u ) );
    }
    out = pooled;
    return Status {};
}

Status evaluate_two_level_jaccard( const SdrCode* const codes, const uint32_t* const class_ids,
                                   const std::size_t count, const double min_intra, const double max_inter,
                                   SdrJaccardReport& out ) noexcept
{
    if ( ( codes == nullptr ) || ( class_ids == nullptr ) || ( count < 2u ) ||
         !std::isfinite( min_intra ) || !std::isfinite( max_inter ) )
    {
        return make_status( Errc::Invalid, "evaluate_two_level_jaccard invalid arguments" );
    }
    double intra_sum = 0.0;
    double inter_sum = 0.0;
    uint64_t intra_n = 0u;
    uint64_t inter_n = 0u;
    for ( std::size_t i = 0u; i < count; ++i )
    {
        for ( std::size_t j = i + 1u; j < count; ++j )
        {
            const double jac = sdr_jaccard( codes[i], codes[j] );
            if ( class_ids[i] == class_ids[j] )
            {
                intra_sum += jac;
                ++intra_n;
            }
            else
            {
                inter_sum += jac;
                ++inter_n;
            }
        }
    }
    if ( ( intra_n == 0u ) || ( inter_n == 0u ) )
    {
        return make_status( Errc::Invalid, "jaccard evaluation requires both intra and inter pairs" );
    }
    SdrJaccardReport rep {};
    rep.intra_mean = intra_sum / static_cast<double>( intra_n );
    rep.inter_mean = inter_sum / static_cast<double>( inter_n );
    rep.passed = ( rep.intra_mean > min_intra ) && ( rep.inter_mean < max_inter );
    out = rep;
    return Status {};
}

Status select_zipformer_probe_layer( const float* const layer_accuracies, const std::size_t num_layers,
                                     uint32_t& out_layer ) noexcept
{
    if ( ( layer_accuracies == nullptr ) || ( num_layers == 0u ) || ( num_layers > kZipformerMaxLayers ) )
    {
        return make_status( Errc::Invalid, "invalid linear probe layer list" );
    }
    uint32_t best_idx = 0u;
    float best_val = -1.0f;
    for ( std::size_t i = 0u; i < num_layers; ++i )
    {
        const float acc = layer_accuracies[i];
        if ( !std::isfinite( acc ) || ( acc < 0.0f ) || ( acc > 1.0f ) )
        {
            return make_status( Errc::Invalid, "non-finite or out-of-range layer probe score" );
        }
        if ( acc > best_val )
        {
            best_val = acc;
            best_idx = static_cast<uint32_t>( i );
        }
    }
    out_layer = best_idx;
    return Status {};
}

double marchenko_pastur_upper_edge( const uint32_t n_samples, const uint32_t dim, const double sigma2 ) noexcept
{
    if ( ( n_samples == 0u ) || ( dim == 0u ) || !std::isfinite( sigma2 ) || ( sigma2 <= 0.0 ) )
    {
        return 0.0;
    }
    const double ratio = static_cast<double>( dim ) / static_cast<double>( n_samples );
    const double root = 1.0 + std::sqrt( ratio );
    return sigma2 * root * root;
}

uint32_t corrected_jl_min_dim( const uint32_t n_points, const double eps ) noexcept
{
    if ( ( n_points < 2u ) || !std::isfinite( eps ) || ( eps <= 0.0 ) || ( eps >= 0.5 ) )
    {
        return 0u;
    }
    const double denom = ( 0.5 * eps * eps ) - ( ( eps * eps * eps ) / 3.0 );
    if ( denom <= 0.0 )
    {
        return std::numeric_limits<uint32_t>::max();
    }
    const double d_min = ( 4.0 * std::log( static_cast<double>( n_points ) ) ) / denom;
    const double ceiled = std::ceil( d_min );
    if ( !std::isfinite( ceiled ) || ( ceiled >= static_cast<double>( std::numeric_limits<uint32_t>::max() ) ) )
    {
        return std::numeric_limits<uint32_t>::max();
    }
    return static_cast<uint32_t>( ceiled );
}

Status SdrEncoder::configure( const SdrEncoderConfig& cfg ) noexcept
{
    const Status st = validate_sdr_config( cfg );
    if ( !st.ok() )
    {
        return st;
    }
    cfg_ = cfg;
    configured_ = true;
    init_packed_weights( cfg.seed );
    reset();
    return Status {};
}

void SdrEncoder::reset() noexcept
{
    has_prev_frame_ = false;
    has_silence_ema_ = false;
    lookback_head_ = 0u;
    lookback_count_ = 0u;
    frames_encoded_ = 0u;
    silence_updates_ = 0u;
    min_active_k_ = kSdrDim;
    max_active_k_ = 0u;
    max_c_sil_drift_ = 0.0f;
    stdp_trace_.fill( 0u );
    activation_counts_.fill( 0u );
    c_sil_.fill( 0.0f );
    c_sil_initial_.fill( 0.0f );
    prev_centered_.fill( 0.0f );
    for ( auto& row : lookback_ring_ )
    {
        row.fill( 0.0f );
    }
}

void SdrEncoder::init_packed_weights( const uint64_t seed ) noexcept
{
    uint64_t rng = ( seed != 0uLL ) ? seed : 0x517CC1B727220A95uLL;
    for ( uint64_t& word : w_packed_ )
    {
        word = splitmix64_next( rng );
    }
}

Status SdrEncoder::update_silence_ema( const std::array<float, kMelBins>& mel_bins, const bool vad_silence,
                                       const bool playback_active, const bool consolidation_active ) noexcept
{
    if ( !configured_ )
    {
        return make_status( Errc::Invalid, "sdr encoder not configured" );
    }
    if ( !all_finite_mel( mel_bins ) )
    {
        return make_status( Errc::Invalid, "non-finite mel_bins in update_silence_ema" );
    }
    if ( !vad_silence || playback_active || consolidation_active )
    {
        return Status {};
    }
    if ( !has_silence_ema_ )
    {
        c_sil_ = mel_bins;
        c_sil_initial_ = mel_bins;
        has_silence_ema_ = true;
        ++silence_updates_;
        return Status {};
    }
    const float alpha = cfg_.silence_ema_alpha;
    const float one_minus = 1.0f - alpha;
    float max_drift = max_c_sil_drift_;
    for ( std::size_t i = 0u; i < kMelBins; ++i )
    {
        c_sil_[i] = ( one_minus * c_sil_[i] ) + ( alpha * mel_bins[i] );
        const float drift = std::fabs( c_sil_[i] - c_sil_initial_[i] );
        if ( drift > max_drift )
        {
            max_drift = drift;
        }
    }
    max_c_sil_drift_ = max_drift;
    ++silence_updates_;
    return Status {};
}

void SdrEncoder::push_lookback_frame( const std::array<float, kMelBins>& centered ) noexcept
{
    lookback_ring_[lookback_head_] = centered;
    lookback_head_ = ( lookback_head_ + 1u ) % cfg_.lookback_frames;
    if ( lookback_count_ < cfg_.lookback_frames )
    {
        ++lookback_count_;
    }
}

void SdrEncoder::compute_projections( const std::array<float, kMelBins>& centered,
                                      std::array<float, kSdrDim>& scores ) const noexcept
{
    std::array<float, kSdrDim> features {};
    const bool full = ( lookback_count_ >= cfg_.lookback_frames );
    const uint32_t new_count = full ? cfg_.lookback_frames : ( lookback_count_ + 1u );
    const float inv_lb = 1.0f / static_cast<float>( new_count );
    for ( std::size_t d = 0u; d < kMelBins; ++d )
    {
        const float cur = centered[d];
        const float prev = has_prev_frame_ ? prev_centered_[d] : cur;
        const float diff = cur - prev;
        const float onset = ( diff > 0.0f ) ? diff : 0.0f;
        const float offset = ( diff < 0.0f ) ? -diff : 0.0f;
        float lb_sum = cur;
        for ( uint32_t f = 0u; f < lookback_count_; ++f )
        {
            if ( !full || ( f != lookback_head_ ) )
            {
                lb_sum += lookback_ring_[f][d];
            }
        }
        features[d] = cur;
        features[kMelBins + d] = ( cfg_.onset_weight * onset ) + ( cfg_.offset_weight * offset );
        features[( 2u * kMelBins ) + d] = lb_sum * inv_lb;
    }
    for ( uint32_t i = 0u; i < kSdrDim; ++i )
    {
        float acc = 0.0f;
        for ( uint32_t j = 0u; j < ( 3u * kMelBins ); ++j )
        {
            acc += bipolar_weight_bit( w_packed_, i, j ) * features[j];
        }
        scores[i] = acc;
    }
}

void SdrEncoder::select_kwta( const std::array<float, kSdrDim>& scores, const SdrMode mode, SdrCode& out ) noexcept
{
    std::array<uint32_t, kSdrDim> idx {};
    for ( uint32_t i = 0u; i < kSdrDim; ++i )
    {
        idx[i] = i;
    }
    const uint32_t k = cfg_.k_active;
    std::nth_element( idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>( k ), idx.end(),
                      [&scores]( const uint32_t a, const uint32_t b ) noexcept {
                          const bool fa = std::isfinite( scores[a] );
                          const bool fb = std::isfinite( scores[b] );
                          if ( fa != fb )
                          {
                              return fa;
                          }
                          if ( fa && ( scores[a] != scores[b] ) )
                          {
                              return scores[a] > scores[b];
                          }
                          return a < b;
                      } );
    SdrCode code {};
    code.mode = mode;
    for ( uint32_t i = 0u; i < k; ++i )
    {
        const uint32_t unit = idx[i];
        code.bits[unit >> 6u] |= ( uint64_t { 1u } << ( unit & 63u ) );
        ++activation_counts_[unit];
    }
    const uint32_t pop = sdr_popcount( code );
    code.active_count = static_cast<uint16_t>( pop );
    if ( pop < min_active_k_ )
    {
        min_active_k_ = pop;
    }
    if ( pop > max_active_k_ )
    {
        max_active_k_ = pop;
    }
    out = code;
}

void SdrEncoder::update_stdp_trace( const SdrCode& code, const SdrMode mode ) noexcept
{
    if ( mode == SdrMode::Recall )
    {
        return;
    }
    for ( uint32_t i = 0u; i < kSdrDim; ++i )
    {
        const float decayed = static_cast<float>( stdp_trace_[i] ) * cfg_.stdp_decay;
        uint32_t next = static_cast<uint32_t>( std::lround( decayed ) );
        const bool active = ( ( code.bits[i >> 6u] >> ( i & 63u ) ) & 1uLL ) != 0uLL;
        if ( active )
        {
            next = std::min<uint32_t>( next + static_cast<uint32_t>( cfg_.stdp_pulse ), 255u );
        }
        stdp_trace_[i] = static_cast<uint8_t>( next );
    }
}

Status SdrEncoder::encode_frame( const std::array<float, kMelBins>& mel_bins, const SdrMode mode, SdrCode& out ) noexcept
{
    if ( !configured_ )
    {
        return make_status( Errc::Invalid, "sdr encoder not configured" );
    }
    if ( !all_finite_mel( mel_bins ) )
    {
        return make_status( Errc::Invalid, "non-finite mel_bins in encode_frame" );
    }
    std::array<float, kMelBins> centered {};
    for ( std::size_t i = 0u; i < kMelBins; ++i )
    {
        centered[i] = mel_bins[i] - c_sil_[i];
    }
    if ( !all_finite_mel( centered ) )
    {
        return make_status( Errc::Invalid, "centered mel overflow in encode_frame" );
    }
    std::array<float, kSdrDim> scores {};
    compute_projections( centered, scores );
    if ( !all_finite_scores( scores ) )
    {
        return make_status( Errc::Invalid, "non-finite projection score in encode_frame" );
    }
    push_lookback_frame( centered );
    prev_centered_ = centered;
    has_prev_frame_ = true;

    SdrCode code {};
    select_kwta( scores, mode, code );
    update_stdp_trace( code, mode );
    ++frames_encoded_;
    out = code;
    return Status {};
}

SdrHealthStats SdrEncoder::health_stats() const noexcept
{
    SdrHealthStats st {};
    st.frames_encoded = frames_encoded_;
    st.silence_updates = silence_updates_;
    st.min_active_k = ( frames_encoded_ > 0u ) ? min_active_k_ : 0u;
    st.max_active_k = max_active_k_;
    st.max_c_sil_drift = max_c_sil_drift_;
    uint32_t dead = 0u;
    for ( const uint32_t c : activation_counts_ )
    {
        if ( c == 0u )
        {
            ++dead;
        }
    }
    st.dead_units = dead;
    return st;
}

Status ZipformerStreamAdapter::configure( const ZipformerStreamConfig& cfg ) noexcept
{
    const Status st = validate_zipformer_config( cfg );
    if ( !st.ok() )
    {
        return st;
    }
    cfg_ = cfg;
    configured_ = true;
    reset();
    return Status {};
}

void ZipformerStreamAdapter::reset() noexcept
{
    buffered_frames_ = 0u;
    chunks_emitted_ = 0u;
    chunk_accum_.fill( 0.0f );
}

Status ZipformerStreamAdapter::push_mel_frame( const MelFrame& frame, bool& out_chunk_ready,
                                               ZipformerChunkSummary& out_chunk ) noexcept
{
    if ( !configured_ )
    {
        return make_status( Errc::Invalid, "zipformer stream adapter not configured" );
    }
    if ( !all_finite_mel( frame.bins ) )
    {
        return make_status( Errc::Invalid, "non-finite mel frame in zipformer adapter" );
    }
    for ( std::size_t i = 0u; i < kMelBins; ++i )
    {
        chunk_accum_[i] += frame.bins[i];
    }
    ++buffered_frames_;
    if ( buffered_frames_ < cfg_.chunk_frames )
    {
        out_chunk_ready = false;
        return Status {};
    }
    ZipformerChunkSummary summary {};
    summary.chunk_index = chunks_emitted_;
    summary.selected_layer = cfg_.selected_layer;
    summary.frames_in_chunk = buffered_frames_;
    const float inv_n = 1.0f / static_cast<float>( buffered_frames_ );
    for ( std::size_t i = 0u; i < kMelBins; ++i )
    {
        summary.mean_mel[i] = chunk_accum_[i] * inv_n;
    }
    chunk_accum_.fill( 0.0f );
    buffered_frames_ = 0u;
    ++chunks_emitted_;
    out_chunk = summary;
    out_chunk_ready = true;
    return Status {};
}

Status ZipformerStreamAdapter::evaluate_core2_budget( const uint32_t kws_ms, const uint32_t zipformer_ms,
                                                      const uint32_t vocos_ms, const uint32_t wake_to_intent_ms,
                                                      Core2ScheduleReport& out ) const noexcept
{
    if ( !configured_ )
    {
        return make_status( Errc::Invalid, "zipformer stream adapter not configured" );
    }
    const bool ok = ( kws_ms <= cfg_.kws_budget_ms ) && ( zipformer_ms <= cfg_.zipformer_budget_ms ) &&
                    ( vocos_ms <= cfg_.vocos_budget_ms ) && ( wake_to_intent_ms <= cfg_.wake_to_intent_max_ms );
    Core2ScheduleReport rep {};
    rep.kws_ms = kws_ms;
    rep.zipformer_ms = zipformer_ms;
    rep.vocos_ms = vocos_ms;
    const uint64_t total_u64 = static_cast<uint64_t>( kws_ms ) +
                               static_cast<uint64_t>( zipformer_ms ) +
                               static_cast<uint64_t>( vocos_ms );
    rep.total_ms = ( total_u64 > std::numeric_limits<uint32_t>::max() )
                       ? std::numeric_limits<uint32_t>::max()
                       : static_cast<uint32_t>( total_u64 );
    rep.within_budgets = ok;
    out = rep;
    if ( !ok )
    {
        return make_status( Errc::Timeout, "CORE_2 or wake->intent latency budget exceeded" );
    }
    return Status {};
}

void ShadowAsrScheduler::reset() noexcept
{
    paused_thermal_ = false;
    head_ = 0u;
    count_ = 0u;
    completed_jobs_ = 0u;
    schedule_overflows_ = 0u;
    queue_.fill( ShadowAsrJob {} );
}

void ShadowAsrScheduler::set_thermal_level( const core::ThermalLevel level ) noexcept
{
    paused_thermal_ = ( static_cast<uint8_t>( level ) >= static_cast<uint8_t>( core::ThermalLevel::Throttle2 ) );
}

Status ShadowAsrScheduler::enqueue( const ShadowAsrJob& job ) noexcept
{
    if ( job.frame_count == 0u )
    {
        return make_status( Errc::Invalid, "shadow asr job frame_count must be > 0" );
    }
    if ( count_ >= kShadowAsrMaxQueue )
    {
        ++schedule_overflows_;
        return make_status( Errc::NoMemory, "shadow asr queue overflow" );
    }
    const uint32_t tail = ( head_ + count_ ) % static_cast<uint32_t>( kShadowAsrMaxQueue );
    queue_[tail] = job;
    ++count_;
    return Status {};
}

bool ShadowAsrScheduler::pop_next_if_allowed( ShadowAsrJob& out_job ) noexcept
{
    if ( paused_thermal_ || ( count_ == 0u ) )
    {
        return false;
    }
    out_job = queue_[head_];
    head_ = ( head_ + 1u ) % static_cast<uint32_t>( kShadowAsrMaxQueue );
    --count_;
    ++completed_jobs_;
    return true;
}

ShadowAsrStatus ShadowAsrScheduler::status() const noexcept
{
    ShadowAsrStatus st {};
    st.paused_thermal = paused_thermal_;
    st.nice_level = kShadowAsrNiceLevel;
    st.queued_jobs = count_;
    st.completed_jobs = completed_jobs_;
    st.schedule_overflows = schedule_overflows_;
    return st;
}

}  // namespace light_ai::audio
