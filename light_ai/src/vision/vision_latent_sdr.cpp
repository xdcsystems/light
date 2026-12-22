// SPDX-License-Identifier: MIT
// src/vision/vision_latent_sdr.cpp
// PR-W4-09 (PR-VISION-LATENT-SDR): SDK-free implementation of SeqlockBox+MpmcRing256 transport,
// Phase A frozen linear/PCA projection, 2-scene separability calibration gate, Phase B sparse coding,
// and BG-safe cortical current injection.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "core/crc32c.hpp"
#include "core/fp16.hpp"
#include "vision/vision_latent_sdr.hpp"

namespace light_ai::vision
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

uint32_t mask_popcount( const std::array<uint64_t, kVisionSdrWords>& mask ) noexcept
{
    uint32_t total = 0u;
    for ( const uint64_t w : mask )
    {
        total += static_cast<uint32_t>( __builtin_popcountll( w ) );
    }
    return total;
}

bool mask_has_unit( const std::array<uint64_t, kVisionSdrWords>& mask, const uint32_t idx ) noexcept
{
    const uint32_t word = idx / 64u;
    const uint32_t bit = idx % 64u;
    return ( ( mask[word] >> bit ) & 1uLL ) != 0uLL;
}

std::array<uint64_t, kVisionSdrWords> resolve_effective_mask(
    const std::array<uint64_t, kVisionSdrWords>& requested ) noexcept
{
    const std::array<uint64_t, kVisionSdrWords> cortical = make_cortical_mask();
    const bool any_requested = std::any_of(
        requested.begin(), requested.end(), []( const uint64_t w ) noexcept { return w != 0uLL; } );
    if ( !any_requested )
    {
        return cortical;
    }
    std::array<uint64_t, kVisionSdrWords> out {};
    for ( std::size_t i = 0u; i < kVisionSdrWords; ++i )
    {
        out[i] = requested[i] & cortical[i];
    }
    return out;
}

bool normalize_fp32_vector( const float* const src, const uint32_t dim, std::array<float, kVisionEmbMaxDim>& dst ) noexcept
{
    double sum_sq = 0.0;
    for ( uint32_t i = 0u; i < dim; ++i )
    {
        const float v = src[i];
        if ( !std::isfinite( v ) )
        {
            return false;
        }
        const double dv = static_cast<double>( v );
        sum_sq += dv * dv;
    }
    if ( !( sum_sq > 1e-24 ) || !std::isfinite( sum_sq ) )
    {
        return false;
    }
    const double inv_norm = 1.0 / std::sqrt( sum_sq );
    for ( uint32_t i = 0u; i < dim; ++i )
    {
        dst[i] = static_cast<float>( static_cast<double>( src[i] ) * inv_norm );
    }
    return true;
}

bool cosine_similarity_256( const std::array<float, kVisionSdrDim>& a,
                            const std::array<float, kVisionSdrDim>& b,
                            double& out_cos ) noexcept
{
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for ( uint32_t i = 0u; i < kVisionSdrDim; ++i )
    {
        if ( !std::isfinite( a[i] ) || !std::isfinite( b[i] ) )
        {
            return false;
        }
        const double da = static_cast<double>( a[i] );
        const double db = static_cast<double>( b[i] );
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    if ( !( na > 1e-24 ) || !( nb > 1e-24 ) )
    {
        return false;
    }
    out_cos = dot / std::sqrt( na * nb );
    return std::isfinite( out_cos );
}

bool is_better_candidate( const uint32_t cand,
                          const uint32_t best,
                          const std::array<float, kVisionSdrDim>& scores ) noexcept
{
    if ( best >= kVisionSdrDim )
    {
        return true;
    }
    if ( scores[cand] > scores[best] )
    {
        return true;
    }
    return ( scores[cand] == scores[best] ) && ( cand < best );
}

}  // namespace

uint32_t compute_mailbox_crc32c( const VisionEmbeddingMailbox& mb ) noexcept
{
    std::array<uint8_t, sizeof( VisionEmbeddingMailbox )> raw {};
    std::memcpy( raw.data(), &mb, sizeof( VisionEmbeddingMailbox ) );
    constexpr std::size_t crc_offset = offsetof( VisionEmbeddingMailbox, frame_id );
    return core::crc32c( raw.data() + crc_offset, sizeof( VisionEmbeddingMailbox ) - crc_offset );
}

bool is_monotonic_publish_chain( const uint64_t t_capture_ns,
                                 const uint64_t t_rga_done_ns,
                                 const uint64_t t_npu_done_ns ) noexcept
{
    return ( t_capture_ns > 0u ) && ( t_capture_ns <= t_rga_done_ns ) && ( t_rga_done_ns <= t_npu_done_ns );
}

bool is_monotonic_timestamp_chain( const VisionTimestampChain& ts ) noexcept
{
    if ( !is_monotonic_publish_chain( ts.t_capture_ns, ts.t_rga_done_ns, ts.t_npu_done_ns ) )
    {
        return false;
    }
    return ( ts.t_npu_done_ns <= ts.t_adapter_done_ns ) && ( ts.t_adapter_done_ns <= ts.t_mali_inject_ns );
}

Status pack_fp32_to_mailbox( const float* const emb,
                             const uint32_t dim,
                             const uint32_t frame_id,
                             const unsigned npu_core_mask,
                             const VisionTimestampChain& ts,
                             VisionEmbeddingMailbox& out_mb ) noexcept
{
    if ( !emb || dim < kVisionEmbMinDim || dim > kVisionEmbMaxDim )
    {
        return make_status( Errc::Invalid, "vision_pack_invalid_dim_or_null" );
    }
    if ( const Status st = rknn_tensor::validate_vision_core_mask( npu_core_mask ); !st.ok() )
    {
        return st;
    }
    if ( !is_monotonic_publish_chain( ts.t_capture_ns, ts.t_rga_done_ns, ts.t_npu_done_ns ) )
    {
        return make_status( Errc::Invalid, "vision_pack_non_monotonic_timestamps" );
    }
    std::array<float, kVisionEmbMaxDim> norm_emb {};
    if ( !normalize_fp32_vector( emb, dim, norm_emb ) )
    {
        return make_status( Errc::Invalid, "vision_pack_non_finite_or_zero_norm" );
    }

    VisionEmbeddingMailbox staged {};
    staged.frame_id = frame_id;
    staged.dim = static_cast<uint16_t>( dim );
    staged.npu_core_mask = static_cast<uint16_t>( npu_core_mask );
    staged.flags = static_cast<uint16_t>( kVisionMailboxFlagValid | kVisionMailboxFlagL2Norm );
    staged.t_capture_ns = ts.t_capture_ns;
    staged.t_rga_done_ns = ts.t_rga_done_ns;
    staged.t_npu_done_ns = ts.t_npu_done_ns;
    staged.t_adapter_done_ns = ts.t_adapter_done_ns;
    staged.t_mali_inject_ns = ts.t_mali_inject_ns;
    for ( uint32_t i = 0u; i < dim; ++i )
    {
        staged.emb_fp16[i] = float_to_fp16( norm_emb[i] );
    }
    staged.crc32c = compute_mailbox_crc32c( staged );
    out_mb = staged;
    return {};
}

Status validate_vision_sdr_config( const VisionSdrConfig& cfg ) noexcept
{
    if ( cfg.input_dim < kVisionEmbMinDim || cfg.input_dim > kVisionEmbMaxDim )
    {
        return make_status( Errc::Invalid, "vision_sdr_input_dim_out_of_range" );
    }
    if ( const Status st = rknn_tensor::validate_vision_core_mask( cfg.npu_core_mask ); !st.ok() )
    {
        return st;
    }
    if ( !std::isfinite( cfg.cortical_gain_na ) || cfg.cortical_gain_na <= 0.0f || cfg.cortical_gain_na > 20.0f )
    {
        return make_status( Errc::Invalid, "vision_sdr_invalid_gain" );
    }
    if ( !std::isfinite( cfg.cortical_clamp_na ) || cfg.cortical_clamp_na <= 0.0f || cfg.cortical_clamp_na > 50.0f )
    {
        return make_status( Errc::Invalid, "vision_sdr_invalid_clamp" );
    }
    const std::array<uint64_t, kVisionSdrWords> cortical = make_cortical_mask();
    for ( std::size_t i = 0u; i < kVisionSdrWords; ++i )
    {
        if ( ( cfg.active_unit_mask[i] & ~cortical[i] ) != 0uLL )
        {
            return make_status( Errc::Invalid, "vision_sdr_mask_touches_bg_motor_slice" );
        }
    }
    const std::array<uint64_t, kVisionSdrWords> eff_mask = resolve_effective_mask( cfg.active_unit_mask );
    const uint32_t avail_units = mask_popcount( eff_mask );
    if ( cfg.k_active == 0u || cfg.k_active > avail_units )
    {
        return make_status( Errc::Invalid, "vision_sdr_k_exceeds_masked_cortical_units" );
    }
    return {};
}

Status evaluate_two_scene_separability( const std::array<float, kVisionSdrDim>* const embeddings,
                                        const uint32_t* const scene_ids,
                                        const std::size_t count,
                                        const double min_intra_cos,
                                        const double max_inter_cos,
                                        const double min_gap,
                                        VisionCalibrationReport& out_report ) noexcept
{
    if ( !embeddings || !scene_ids || count < 4u )
    {
        return make_status( Errc::Invalid, "vision_calib_invalid_inputs" );
    }
    if ( !std::isfinite( min_intra_cos ) || !std::isfinite( max_inter_cos ) || !std::isfinite( min_gap ) )
    {
        return make_status( Errc::Invalid, "vision_calib_non_finite_thresholds" );
    }

    double intra_sum = 0.0;
    double inter_sum = 0.0;
    uint64_t intra_pairs = 0u;
    uint64_t inter_pairs = 0u;

    for ( std::size_t i = 0u; i < count; ++i )
    {
        for ( std::size_t j = i + 1u; j < count; ++j )
        {
            double c = 0.0;
            if ( !cosine_similarity_256( embeddings[i], embeddings[j], c ) )
            {
                return make_status( Errc::Invalid, "vision_calib_non_finite_or_zero_embedding" );
            }
            if ( scene_ids[i] == scene_ids[j] )
            {
                intra_sum += c;
                ++intra_pairs;
            }
            else
            {
                inter_sum += c;
                ++inter_pairs;
            }
        }
    }

    if ( intra_pairs == 0u || inter_pairs == 0u )
    {
        return make_status( Errc::Invalid, "vision_calib_requires_two_scenes" );
    }
    const double intra_cos = intra_sum / static_cast<double>( intra_pairs );
    const double inter_cos = inter_sum / static_cast<double>( inter_pairs );
    const double gap = intra_cos - inter_cos;
    out_report.intra_cos = intra_cos;
    out_report.inter_cos = inter_cos;
    out_report.gap = gap;
    out_report.passed = ( intra_cos >= min_intra_cos ) && ( inter_cos <= max_inter_cos ) && ( gap >= min_gap );
    return {};
}

VisionLatentChannel::VisionLatentChannel() noexcept
{
    reset();
}

void VisionLatentChannel::reset() noexcept
{
    mailbox_ = ipc::SeqlockBox<VisionEmbeddingMailbox> {};
    ipc::ring_init( notify_ring_ );
    published_frames_.store( 0u, std::memory_order_relaxed );
    in_publish_.store( false, std::memory_order_relaxed );
    dropped_oldest_.store( 0u, std::memory_order_relaxed );
    notify_push_failed_.store( 0u, std::memory_order_relaxed );
    read_success_.store( 0u, std::memory_order_relaxed );
    read_retries_.store( 0u, std::memory_order_relaxed );
    read_aborts_.store( 0u, std::memory_order_relaxed );
    torn_reads_.store( 0u, std::memory_order_relaxed );
}

Status VisionLatentChannel::publish( const VisionEmbeddingMailbox& src ) noexcept
{
    if ( src.dim < kVisionEmbMinDim || src.dim > kVisionEmbMaxDim )
    {
        return make_status( Errc::Invalid, "vision_channel_invalid_dim" );
    }
    if ( ( src.flags & kVisionMailboxFlagValid ) == 0u )
    {
        return make_status( Errc::Invalid, "vision_channel_missing_valid_flag" );
    }
    if ( const Status st = rknn_tensor::validate_vision_core_mask( src.npu_core_mask ); !st.ok() )
    {
        return st;
    }
    if ( !is_monotonic_publish_chain( src.t_capture_ns, src.t_rga_done_ns, src.t_npu_done_ns ) )
    {
        return make_status( Errc::Invalid, "vision_channel_non_monotonic_timestamps" );
    }
    if ( in_publish_.exchange( true, std::memory_order_acq_rel ) )
    {
        return make_status( Errc::Busy, "vision_channel_concurrent_writer" );
    }

    VisionEmbeddingMailbox staged = src;
    staged.pad0 = 0u;
    staged.pad1 = 0u;
    for ( uint32_t i = staged.dim; i < kVisionEmbMaxDim; ++i )
    {
        staged.emb_fp16[i] = 0u;
    }
    staged.crc32c = compute_mailbox_crc32c( staged );
    ipc::seqlock_write( mailbox_, staged );
    const uint32_t written_seq = ipc::atomic_load_relaxed( mailbox_.words[0] );

    const VisionMailboxNotification notif {
        staged.t_npu_done_ns,
        staged.frame_id,
        written_seq,
        staged.dim,
        staged.npu_core_mask,
        0u,
    };

    if ( !ipc::ring_try_push( notify_ring_, kVisionNotifyMsgType, notif ) )
    {
        // Latest-frame-wins / drop-oldest overload policy.
        uint16_t dropped_type = 0u;
        uint16_t dropped_len = 0u;
        uint8_t dropped_buf[ipc::kRingPayloadMaxBytes] {};
        if ( ipc::ring_try_pop( notify_ring_, dropped_type, dropped_len, dropped_buf ) )
        {
            dropped_oldest_.fetch_add( 1u, std::memory_order_relaxed );
        }
        if ( !ipc::ring_try_push( notify_ring_, kVisionNotifyMsgType, notif ) )
        {
            notify_push_failed_.fetch_add( 1u, std::memory_order_relaxed );
        }
    }
    published_frames_.fetch_add( 1u, std::memory_order_relaxed );
    in_publish_.store( false, std::memory_order_release );
    return {};
}

bool VisionLatentChannel::try_read_latest( VisionEmbeddingMailbox& out_dst,
                                           uint32_t& out_retries,
                                           const uint32_t max_retries ) noexcept
{
    constexpr std::size_t word_count = sizeof( VisionEmbeddingMailbox ) / sizeof( uint32_t );
    std::array<uint32_t, word_count> tmp {};
    const uint32_t limit = ( max_retries == 0u ) ? 1u : max_retries;

    for ( uint32_t attempt = 0u; attempt < limit; ++attempt )
    {
        const uint32_t s1 = ipc::atomic_load_acquire( mailbox_.words[0] );
        if ( ( s1 & 1u ) != 0u )
        {
            read_retries_.fetch_add( 1u, std::memory_order_relaxed );
            continue;
        }
        tmp[0] = s1;
        for ( std::size_t i = 1u; i < word_count; ++i )
        {
            tmp[i] = ipc::atomic_load_relaxed( mailbox_.words[i] );
        }
        std::atomic_thread_fence( std::memory_order_acquire );
        const uint32_t s2 = ipc::atomic_load_relaxed( mailbox_.words[0] );
        if ( s1 != s2 )
        {
            read_retries_.fetch_add( 1u, std::memory_order_relaxed );
            continue;
        }
        VisionEmbeddingMailbox candidate {};
        std::memcpy( &candidate, tmp.data(), sizeof( VisionEmbeddingMailbox ) );
        if ( candidate.seq == 0u || candidate.dim < kVisionEmbMinDim || candidate.dim > kVisionEmbMaxDim )
        {
            read_aborts_.fetch_add( 1u, std::memory_order_relaxed );
            out_retries = attempt;
            return false;
        }
        if ( compute_mailbox_crc32c( candidate ) != candidate.crc32c )
        {
            torn_reads_.fetch_add( 1u, std::memory_order_relaxed );
            out_retries = attempt;
            return false;
        }
        out_dst = candidate;
        out_retries = attempt;
        read_success_.fetch_add( 1u, std::memory_order_relaxed );
        return true;
    }

    out_retries = limit;
    read_aborts_.fetch_add( 1u, std::memory_order_relaxed );
    return false;
}

bool VisionLatentChannel::pop_notification( VisionMailboxNotification& out_notif ) noexcept
{
    uint16_t msg_type = 0u;
    uint16_t msg_len = 0u;
    uint8_t raw_buf[ipc::kRingPayloadMaxBytes] {};
    if ( !ipc::ring_try_pop( notify_ring_, msg_type, msg_len, raw_buf ) )
    {
        return false;
    }
    if ( msg_type != kVisionNotifyMsgType || msg_len != sizeof( VisionMailboxNotification ) )
    {
        return false;
    }
    std::memcpy( &out_notif, raw_buf, sizeof( VisionMailboxNotification ) );
    return true;
}

VisionChannelStats VisionLatentChannel::stats() const noexcept
{
    VisionChannelStats st {};
    st.published_frames = published_frames_.load( std::memory_order_relaxed );
    st.dropped_oldest_notifications = dropped_oldest_.load( std::memory_order_relaxed );
    st.notify_push_failed = notify_push_failed_.load( std::memory_order_relaxed );
    st.read_success = read_success_.load( std::memory_order_relaxed );
    st.read_retries = read_retries_.load( std::memory_order_relaxed );
    st.read_aborts = read_aborts_.load( std::memory_order_relaxed );
    st.torn_reads = torn_reads_.load( std::memory_order_relaxed );
    return st;
}

void VisionSdrEncoder::init_deterministic_projection( const uint64_t seed, const uint32_t input_dim ) noexcept
{
    proj_w_.fill( 0.0f );
    uint64_t rng = seed ^ 0xA5A55A5A13579BDFuLL;
    const double scale = 1.0 / std::sqrt( static_cast<double>( input_dim ) );

    for ( uint32_t row = 0u; row < kVisionSdrDim; ++row )
    {
        const std::size_t row_off = static_cast<std::size_t>( row ) * kVisionEmbMaxDim;
        for ( uint32_t col = 0u; col < input_dim; ++col )
        {
            // Deterministic signed Rademacher-like projection (+1 / -1) scaled by 1/sqrt(D):
            // preserves inner products and cosine geometry (JL property) with zero heap.
            const uint64_t bits = splitmix64_next( rng );
            const double sign = ( ( bits & 1uLL ) != 0uLL ) ? 1.0 : -1.0;
            proj_w_[row_off + col] = static_cast<float>( sign * scale );
        }
    }
}

Status VisionSdrEncoder::configure( const VisionSdrConfig& cfg ) noexcept
{
    if ( const Status st = validate_vision_sdr_config( cfg ); !st.ok() )
    {
        return st;
    }
    cfg_ = cfg;
    effective_mask_ = resolve_effective_mask( cfg.active_unit_mask );
    init_deterministic_projection( cfg.projection_seed, cfg.input_dim );
    configured_ = true;
    return {};
}

Status VisionSdrEncoder::configure_with_matrix( const VisionSdrConfig& cfg,
                                                const float* const row_major_w,
                                                const std::size_t count ) noexcept
{
    if ( const Status st = validate_vision_sdr_config( cfg ); !st.ok() )
    {
        return st;
    }
    const std::size_t expected = static_cast<std::size_t>( kVisionSdrDim ) * static_cast<std::size_t>( cfg.input_dim );
    if ( !row_major_w || count != expected )
    {
        return make_status( Errc::Invalid, "vision_sdr_matrix_size_mismatch" );
    }
    for ( std::size_t i = 0u; i < expected; ++i )
    {
        if ( !std::isfinite( row_major_w[i] ) )
        {
            return make_status( Errc::Invalid, "vision_sdr_matrix_non_finite" );
        }
    }
    proj_w_.fill( 0.0f );
    for ( uint32_t row = 0u; row < kVisionSdrDim; ++row )
    {
        const std::size_t dst_off = static_cast<std::size_t>( row ) * kVisionEmbMaxDim;
        const std::size_t src_off = static_cast<std::size_t>( row ) * static_cast<std::size_t>( cfg.input_dim );
        std::copy_n( row_major_w + src_off, cfg.input_dim, proj_w_.data() + dst_off );
    }
    cfg_ = cfg;
    effective_mask_ = resolve_effective_mask( cfg.active_unit_mask );
    configured_ = true;
    return {};
}

void VisionSdrEncoder::reset() noexcept
{
    configured_ = false;
    cfg_ = VisionSdrConfig {};
    effective_mask_.fill( 0uLL );
    proj_w_.fill( 0.0f );
}

Status VisionSdrEncoder::project_fp32( const float* const emb,
                                       const uint32_t dim,
                                       std::array<float, kVisionSdrDim>& out_latent ) const noexcept
{
    if ( !configured_ )
    {
        return make_status( Errc::Invalid, "vision_sdr_not_configured" );
    }
    if ( !emb || dim != cfg_.input_dim )
    {
        return make_status( Errc::Invalid, "vision_sdr_input_dim_mismatch" );
    }
    std::array<float, kVisionEmbMaxDim> norm_emb {};
    if ( !normalize_fp32_vector( emb, dim, norm_emb ) )
    {
        return make_status( Errc::Invalid, "vision_sdr_non_finite_or_zero_input" );
    }

    std::array<float, kVisionSdrDim> tmp {};
    for ( uint32_t row = 0u; row < kVisionSdrDim; ++row )
    {
        const std::size_t row_off = static_cast<std::size_t>( row ) * kVisionEmbMaxDim;
        double acc = 0.0;
        for ( uint32_t col = 0u; col < dim; ++col )
        {
            acc += static_cast<double>( proj_w_[row_off + col] ) * static_cast<double>( norm_emb[col] );
        }
        const float out_val = static_cast<float>( acc );
        if ( !std::isfinite( out_val ) )
        {
            return make_status( Errc::Invalid, "vision_sdr_projection_non_finite" );
        }
        tmp[row] = out_val;
    }
    out_latent = tmp;
    return {};
}

Status VisionSdrEncoder::project_fp16( const uint16_t* const emb_fp16,
                                       const uint32_t dim,
                                       std::array<float, kVisionSdrDim>& out_latent ) const noexcept
{
    if ( !configured_ )
    {
        return make_status( Errc::Invalid, "vision_sdr_not_configured" );
    }
    if ( !emb_fp16 || dim != cfg_.input_dim )
    {
        return make_status( Errc::Invalid, "vision_sdr_fp16_dim_mismatch" );
    }
    std::array<float, kVisionEmbMaxDim> fp32 {};
    for ( uint32_t i = 0u; i < dim; ++i )
    {
        fp32[i] = fp16_to_float( emb_fp16[i] );
    }
    return project_fp32( fp32.data(), dim, out_latent );
}

Status VisionSdrEncoder::encode_latent( const std::array<float, kVisionSdrDim>& latent,
                                        const uint32_t frame_id,
                                        TaggedSdrCode& out_sdr ) const noexcept
{
    if ( !configured_ )
    {
        return make_status( Errc::Invalid, "vision_sdr_not_configured" );
    }
    for ( uint32_t i = 0u; i < kVisionSdrDim; ++i )
    {
        if ( !std::isfinite( latent[i] ) )
        {
            return make_status( Errc::Invalid, "vision_sdr_latent_non_finite" );
        }
    }

    std::array<uint8_t, kVisionSdrDim> chosen {};
    TaggedSdrCode staged {};
    staged.context_modality = app::kMemoryModalityVision;
    staged.frame_id = frame_id;
    staged.code.mode = audio::SdrMode::Recall;

    for ( uint32_t pick = 0u; pick < cfg_.k_active; ++pick )
    {
        uint32_t best = kVisionSdrDim;
        for ( uint32_t idx = 0u; idx < kVisionBgMotorSliceBegin; ++idx )
        {
            if ( chosen[idx] != 0u || !mask_has_unit( effective_mask_, idx ) )
            {
                continue;
            }
            if ( is_better_candidate( idx, best, latent ) )
            {
                best = idx;
            }
        }
        if ( best >= kVisionBgMotorSliceBegin )
        {
            return make_status( Errc::Invalid, "vision_sdr_insufficient_masked_units" );
        }
        chosen[best] = 1u;
        staged.code.bits[best / 64u] |= ( 1uLL << ( best % 64u ) );
    }
    staged.code.active_count = static_cast<uint16_t>( mask_popcount( staged.code.bits ) );
    out_sdr = staged;
    return {};
}

Status VisionSdrEncoder::encode_fp32( const float* const emb,
                                      const uint32_t dim,
                                      const uint32_t frame_id,
                                      TaggedSdrCode& out_sdr ) const noexcept
{
    std::array<float, kVisionSdrDim> latent {};
    if ( const Status st = project_fp32( emb, dim, latent ); !st.ok() )
    {
        return st;
    }
    return encode_latent( latent, frame_id, out_sdr );
}

Status VisionSdrEncoder::encode_from_mailbox( const VisionEmbeddingMailbox& mb,
                                              const uint64_t t_adapter_done_ns,
                                              TaggedSdrCode& out_sdr ) const noexcept
{
    if ( !configured_ )
    {
        return make_status( Errc::Invalid, "vision_sdr_not_configured" );
    }
    if ( mb.dim != cfg_.input_dim || ( mb.flags & kVisionMailboxFlagValid ) == 0u )
    {
        return make_status( Errc::Invalid, "vision_sdr_mailbox_dim_or_flag_invalid" );
    }
    if ( const Status st = rknn_tensor::validate_vision_core_mask( mb.npu_core_mask ); !st.ok() )
    {
        return st;
    }
    if ( !is_monotonic_publish_chain( mb.t_capture_ns, mb.t_rga_done_ns, mb.t_npu_done_ns ) ||
         t_adapter_done_ns < mb.t_npu_done_ns )
    {
        return make_status( Errc::Invalid, "vision_sdr_mailbox_non_monotonic_timestamps" );
    }
    if ( compute_mailbox_crc32c( mb ) != mb.crc32c )
    {
        return make_status( Errc::Invalid, "vision_sdr_mailbox_crc_mismatch" );
    }
    std::array<float, kVisionSdrDim> latent {};
    if ( const Status st = project_fp16( mb.emb_fp16, mb.dim, latent ); !st.ok() )
    {
        return st;
    }
    return encode_latent( latent, mb.frame_id, out_sdr );
}

Status VisionSdrEncoder::inject_into_cortical_current( const TaggedSdrCode& sdr,
                                                       std::array<float, kVisionSdrDim>& out_na ) const noexcept
{
    if ( !configured_ )
    {
        return make_status( Errc::Invalid, "vision_sdr_not_configured" );
    }
    if ( sdr.context_modality != app::kMemoryModalityVision && sdr.context_modality != app::kMemoryModalityFused )
    {
        return make_status( Errc::Invalid, "vision_sdr_wrong_modality_for_vision_injection" );
    }
    const float current_na = std::min( cfg_.cortical_gain_na, cfg_.cortical_clamp_na );
    std::array<float, kVisionSdrDim> staged {};
    staged.fill( 0.0f );

    for ( uint32_t idx = 0u; idx < kVisionBgMotorSliceBegin; ++idx )
    {
        const bool active = ( ( sdr.code.bits[idx / 64u] >> ( idx % 64u ) ) & 1uLL ) != 0uLL;
        if ( active && mask_has_unit( effective_mask_, idx ) )
        {
            staged[idx] = current_na;
        }
    }
    // Strictly guarantee BG motor slice [208, 256) == 0.0f.
    for ( uint32_t idx = kVisionBgMotorSliceBegin; idx < kVisionBgMotorSliceEnd; ++idx )
    {
        staged[idx] = 0.0f;
    }
    out_na = staged;
    return {};
}

}  // namespace light_ai::vision
