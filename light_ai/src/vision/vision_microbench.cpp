// SPDX-License-Identifier: MIT
// src/vision/vision_microbench.cpp
// PR-W4-11 (PR-VISION-MICROBENCH): Deterministic closed-loop vision microbenchmark suite.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "audio/voice_sdr_zipformer.hpp"
#include "biocore/retina_temporal_diff.hpp"
#include "biocore/retina_y8.hpp"
#include "vision/vision_latent_sdr.hpp"
#include "vision/vision_microbench.hpp"

namespace light_ai::vision
{

namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr uint32_t kFrameW = 640u;
constexpr uint32_t kFrameH = 480u;
constexpr uint32_t kRetinaPixels = 64u * 52u;
constexpr uint32_t kRetinaNeurons = 256u;
constexpr uint32_t kMt2MaxSamples = 32u;
constexpr uint32_t kMt3MaxTrials = 256u;

uint64_t xorshift64( uint64_t& state ) noexcept
{
    state ^= state << 13u;
    state ^= state >> 7u;
    state ^= state << 17u;
    return state;
}

float rand_unit_signed( uint64_t& state ) noexcept
{
    const uint32_t bits = static_cast<uint32_t>( xorshift64( state ) >> 40u );
    return ( static_cast<float>( bits ) / 8388608.0f ) - 1.0f;
}

void cd_reset_retina( void* ctx ) noexcept
{
    auto* const diff = static_cast<biocore::RetinaTemporalDiff*>( ctx );
    if ( diff != nullptr )
        diff->reset_history();
}

void fill_y8_constant( std::array<uint8_t, kRetinaPixels>& buf, uint8_t val ) noexcept
{
    buf.fill( val );
}

void fill_y8_scene( std::array<uint8_t, kRetinaPixels>& buf, uint32_t scene_id, uint64_t& rng ) noexcept
{
    for ( uint32_t y = 0u; y < 52u; ++y )
    {
        for ( uint32_t x = 0u; x < 64u; ++x )
        {
            const uint32_t base = ( scene_id == 0u ) ? ( ( x < 32u ) ? 180u : 60u ) : ( ( y < 26u ) ? 180u : 60u );
            const int32_t jitter = static_cast<int32_t>( rand_unit_signed( rng ) * 4.0f );
            const int32_t v = std::clamp( static_cast<int32_t>( base ) + jitter, 0, 255 );
            buf[ static_cast<std::size_t>( y ) * 64u + x ] = static_cast<uint8_t>( v );
        }
    }
}

void build_ventral_embedding( uint32_t scene_id, uint64_t& rng, std::array<float, kVisionSdrDim>& out ) noexcept
{
    for ( uint32_t i = 0u; i < kVisionSdrDim; ++i )
    {
        const double angle = 0.07 * static_cast<double>( i );
        const float proto = ( scene_id == 0u ) ? static_cast<float>( std::sin( angle ) )
                                               : static_cast<float>( std::cos( angle + 1.1 ) );
        out[ i ] = proto + 0.04f * rand_unit_signed( rng );
    }
}

void inspect_cortical_currents( const std::array<float, kRetinaNeurons>& cur, uint32_t& bg_nonzero,
                                uint32_t& non_finite ) noexcept
{
    for ( uint32_t i = 0u; i < kRetinaNeurons; ++i )
    {
        if ( !std::isfinite( cur[ i ] ) )
            ++non_finite;
        if ( i >= kVisionBgMotorSliceBegin && cur[ i ] != 0.0f )
            ++bg_nonzero;
    }
}

double compute_vector_sparsity( const std::array<float, kVisionSdrDim>& cur ) noexcept
{
    uint32_t active = 0u;
    for ( uint32_t i = 0u; i < kVisionSdrDim; ++i )
    {
        if ( std::isfinite( cur[ i ] ) && std::abs( cur[ i ] ) > 1e-6f )
            ++active;
    }
    return static_cast<double>( active ) / static_cast<double>( kVisionSdrDim );
}

Status run_mt1_phase( biocore::RetinaTemporalDiff& diff, const biocore::RetinaGeometry& geom, uint32_t frames,
                      bool dark_mode, std::array<uint8_t, kRetinaPixels>& y8, std::array<float, kRetinaNeurons>& filt,
                      double& max_abs_na, double& rms_na, uint32_t& settled_frames, uint32_t& bg_nonzero,
                      uint32_t& non_finite ) noexcept
{
    diff.reset_history();
    double sq_sum = 0.0;
    uint64_t sq_samples = 0u;
    max_abs_na = 0.0;
    settled_frames = 0u;
    uint64_t dark_rng = 0x517cc1b727220a95ULL;

    for ( uint32_t f = 0u; f < frames; ++f )
    {
        const double wave = std::sin( 2.0 * kPi * 50.0 * static_cast<double>( f ) / 30.0 );
        const uint8_t luma = dark_mode ? static_cast<uint8_t>( xorshift64( dark_rng ) % 3u )
                                       : static_cast<uint8_t>( std::lround( 128.0 + 40.0 * wave ) );
        fill_y8_constant( y8, luma );
        filt.fill( 0.0f );
        if ( !diff.process_frame( y8.data(), geom, kVisionBgMotorSliceBegin, filt.data() ).ok() )
            return make_status( Errc::Failed, "run_mt1_flicker_and_dark: process_frame failed" );
        inspect_cortical_currents( filt, bg_nonzero, non_finite );
        if ( !diff.settled() )
            continue;
        ++settled_frames;
        for ( uint32_t i = 0u; i < kVisionBgMotorSliceBegin; ++i )
        {
            const double v = std::abs( static_cast<double>( filt[ i ] ) );
            max_abs_na = std::max( max_abs_na, v );
            sq_sum += v * v;
            ++sq_samples;
        }
    }

    rms_na = ( sq_samples > 0u ) ? std::sqrt( sq_sum / static_cast<double>( sq_samples ) ) : 0.0;
    return Status {};
}

double cosine_sim( const std::array<float, kVisionSdrDim>& a, const std::array<float, kVisionSdrDim>& b ) noexcept
{
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for ( uint32_t i = 0u; i < kVisionSdrDim; ++i )
    {
        const double va = static_cast<double>( a[ i ] );
        const double vb = static_cast<double>( b[ i ] );
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    const double denom = std::sqrt( na * nb );
    if ( !std::isfinite( denom ) || denom <= 1e-12 )
        return 0.0;
    return dot / denom;
}

void compute_arm_cosines( const std::vector<std::array<float, kVisionSdrDim>>& feats, uint32_t samples_per_scene,
                          Mt2ArmMetrics& out ) noexcept
{
    const uint32_t total = samples_per_scene * 2u;
    double intra_sum = 0.0;
    uint32_t intra_cnt = 0u;
    double inter_sum = 0.0;
    uint32_t inter_cnt = 0u;
    for ( uint32_t i = 0u; i < total; ++i )
    {
        for ( uint32_t j = i + 1u; j < total; ++j )
        {
            const double c = cosine_sim( feats[ i ], feats[ j ] );
            const bool same_scene = ( i < samples_per_scene ) == ( j < samples_per_scene );
            if ( same_scene )
            {
                intra_sum += c;
                ++intra_cnt;
            }
            else
            {
                inter_sum += c;
                ++inter_cnt;
            }
        }
    }
    out.intra_cos = ( intra_cnt > 0u ) ? ( intra_sum / static_cast<double>( intra_cnt ) ) : 0.0;
    out.inter_cos = ( inter_cnt > 0u ) ? ( inter_sum / static_cast<double>( inter_cnt ) ) : 1.0;
    out.gap = out.intra_cos - out.inter_cos;
}

bool arm_passes( const Mt2ArmMetrics& m ) noexcept
{
    return ( m.intra_cos >= kMicrobenchMt2MinIntraCos ) && ( m.inter_cos <= kMicrobenchMt2MaxInterCos )
           && ( m.gap >= kMicrobenchMt2MinGap ) && ( m.min_sparsity >= kMicrobenchMt2MinSparsity )
           && ( m.max_sparsity <= kMicrobenchMt2MaxSparsity ) && ( m.bg_slice_nonzero == 0u )
           && ( m.non_finite_count == 0u );
}

void build_mel_frame( uint32_t step, uint64_t& rng, std::array<float, audio::kMelBins>& out ) noexcept
{
    const double phase = 0.13 * static_cast<double>( step % 64u );
    for ( uint32_t i = 0u; i < audio::kMelBins; ++i )
    {
        const double w = std::sin( phase + 0.21 * static_cast<double>( i ) );
        out[ i ] = static_cast<float>( -2.0 + 1.5 * w + 0.1 * static_cast<double>( rand_unit_signed( rng ) ) );
    }
}

audio::SdrCode apply_mask( const audio::SdrCode& in, const std::array<uint64_t, kVisionSdrWords>& mask ) noexcept
{
    audio::SdrCode out {};
    out.mode = in.mode;
    for ( uint32_t w = 0u; w < kVisionSdrWords; ++w )
        out.bits[ w ] = in.bits[ w ] & mask[ w ];
    out.active_count = static_cast<uint16_t>( audio::sdr_popcount( out ) );
    return out;
}

uint32_t count_overlap_bits( const audio::SdrCode& a, const audio::SdrCode& b ) noexcept
{
    audio::SdrCode inter {};
    for ( uint32_t w = 0u; w < kVisionSdrWords; ++w )
        inter.bits[ w ] = a.bits[ w ] & b.bits[ w ];
    return audio::sdr_popcount( inter );
}

uint32_t count_bg_bits( const audio::SdrCode& code ) noexcept
{
    const uint64_t bg_mask = 0xFFFFFFFFFFFF0000ULL;
    const uint64_t bg_bits = code.bits[ 3u ] & bg_mask;
    audio::SdrCode tmp {};
    tmp.bits[ 3u ] = bg_bits;
    return audio::sdr_popcount( tmp );
}

Status run_mt2c_single_trial( uint32_t idx, uint64_t& rng, audio::SdrEncoder& voice_enc,
                              const VisionSdrEncoder& vis_enc,
                              const std::array<uint64_t, kVisionSdrWords>& voice_mask,
                              std::array<float, audio::kMelBins>& mel, std::array<float, kVisionSdrDim>& emb,
                              Mt2cInterferenceReport& rep, double& dj_sum ) noexcept
{
    build_mel_frame( idx, rng, mel );
    audio::SdrCode raw_voice {};
    if ( !voice_enc.encode_frame( mel, audio::SdrMode::Recall, raw_voice ).ok() )
        return make_status( Errc::Failed, "run_mt2c_cross_modal_interference: voice encode failed" );
    const audio::SdrCode voice_code = apply_mask( raw_voice, voice_mask );

    build_ventral_embedding( idx & 1u, rng, emb );
    TaggedSdrCode vis_tagged {};
    if ( !vis_enc.encode_fp32( emb.data(), kVisionSdrDim, idx, vis_tagged ).ok() )
        return make_status( Errc::Failed, "run_mt2c_cross_modal_interference: vision encode failed" );

    rep.min_voice_active_bits = std::min<uint32_t>( rep.min_voice_active_bits, voice_code.active_count );
    rep.min_vision_active_bits = std::min<uint32_t>( rep.min_vision_active_bits, vis_tagged.code.active_count );
    if ( count_overlap_bits( raw_voice, vis_tagged.code ) > 0u )
        ++rep.unmasked_overlap_trials;
    if ( count_overlap_bits( voice_code, vis_tagged.code ) > 0u )
        ++rep.fa_count;
    rep.bg_slice_nonzero += count_bg_bits( voice_code ) + count_bg_bits( vis_tagged.code );

    const double j_cross = audio::sdr_jaccard( voice_code, vis_tagged.code );
    if ( !std::isfinite( j_cross ) )
        return make_status( Errc::Failed, "run_mt2c_cross_modal_interference: non-finite jaccard" );
    dj_sum += j_cross;
    rep.max_delta_jaccard = std::max( rep.max_delta_jaccard, j_cross );
    return Status {};
}

FoaConfig make_bench_foa_config() noexcept
{
    FoaConfig cfg {};
    cfg.src_w = kFrameW;
    cfg.src_h = kFrameH;
    cfg.requested_gain = 1.0;
    cfg.max_slew_per_sec = 4.0f;
    cfg.min_dwell_us = 20000u;
    cfg.cooldown_us = 20000u;
    cfg.target_timeout_us = 150000u;
    cfg.hysteresis_enter = 0.01f;
    cfg.hysteresis_exit = 0.005f;
    return cfg;
}

bool run_single_mt3_trial( uint32_t trial_idx, FoaController& ctrl, uint64_t& now_us, double& out_latency_ms,
                           double& out_iou, uint32_t& total_steps, uint32_t& dropped_steps ) noexcept
{
    const float tx = 0.25f + 0.50f * static_cast<float>( ( trial_idx * 7u ) % 11u ) / 10.0f;
    const float ty = 0.25f + 0.50f * static_cast<float>( ( trial_idx * 5u ) % 9u ) / 8.0f;
    const FoaPose target { tx, ty, 0.50f };
    FoaStepOutput out {};
    const uint64_t start_us = now_us;
    for ( uint32_t s = 0u; s < 20u; ++s )
    {
        FoaStepInput in {};
        in.now_us = now_us;
        in.target_valid = true;
        in.target_confidence = 0.95f;
        in.frame_luma = 0.5f;
        in.target_pose = target;
        in.has_cycle_latency = true;
        in.cycle_latency_ms = 24.0;
        ++total_steps;
        if ( !ctrl.step( in, out ).ok() )
        {
            ++dropped_steps;
            now_us += 10000u;
            continue;
        }
        const double iou = foa_rect_iou( out.active_pose, target );
        if ( iou >= kMicrobenchMt3MinIou )
        {
            out_latency_ms = static_cast<double>( now_us - start_us ) * 1e-3 + in.cycle_latency_ms;
            out_iou = iou;
            now_us += 30000u;
            return true;
        }
        now_us += 10000u;
    }
    out_latency_ms = 200.0;
    out_iou = foa_rect_iou( out.active_pose, target );
    now_us += 30000u;
    return false;
}

bool in_closed_range( double v, double lo, double hi ) noexcept
{
    return std::isfinite( v ) && v >= lo && v <= hi;
}

bool in_half_open_range( double v, double lo, double hi ) noexcept
{
    return std::isfinite( v ) && v >= lo && v < hi;
}

}  // namespace

double foa_compute_gain( uint32_t n_crops, double t_full_ms, double t_crop_ms, double t_rga_ms ) noexcept
{
    if ( !std::isfinite( t_full_ms ) || !std::isfinite( t_crop_ms ) || !std::isfinite( t_rga_ms ) )
        return 0.0;
    if ( t_full_ms <= 0.0 || t_crop_ms < 0.0 || t_rga_ms < 0.0 )
        return 0.0;
    const double n = static_cast<double>( n_crops );
    const double denom = t_full_ms + n * ( t_crop_ms + t_rga_ms );
    if ( !std::isfinite( denom ) || denom <= 0.0 )
        return 0.0;
    const double gain = ( n + 1.0 ) * t_full_ms / denom;
    return std::isfinite( gain ) ? gain : 0.0;
}

Status wilson_ci_95( uint32_t k, uint32_t n, WilsonInterval& out ) noexcept
{
    if ( n == 0u || k > n )
        return make_status( Errc::Invalid, "wilson_ci_95: invalid k or n" );
    const double nd = static_cast<double>( n );
    const double p = static_cast<double>( k ) / nd;
    const double z2 = kMicrobenchWilsonZ95 * kMicrobenchWilsonZ95;
    const double denom = 1.0 + z2 / nd;
    const double center = ( p + z2 / ( 2.0 * nd ) ) / denom;
    const double margin = kMicrobenchWilsonZ95 * std::sqrt( ( p * ( 1.0 - p ) ) / nd + z2 / ( 4.0 * nd * nd ) ) / denom;
    const double lo = ( k == 0u ) ? 0.0 : std::max( 0.0, center - margin );
    const double hi = ( k == n ) ? 1.0 : std::min( 1.0, center + margin );
    out = WilsonInterval { p, lo, hi };
    return Status {};
}

double foa_rect_iou( const FoaPose& a, const FoaPose& b ) noexcept
{
    if ( !std::isfinite( a.cx ) || !std::isfinite( a.cy ) || !std::isfinite( a.scale ) )
        return 0.0;
    if ( !std::isfinite( b.cx ) || !std::isfinite( b.cy ) || !std::isfinite( b.scale ) )
        return 0.0;
    if ( a.scale <= 0.0f || b.scale <= 0.0f )
        return 0.0;
    const double ax0 = static_cast<double>( a.cx ) - 0.5 * static_cast<double>( a.scale );
    const double ay0 = static_cast<double>( a.cy ) - 0.5 * static_cast<double>( a.scale );
    const double ax1 = ax0 + static_cast<double>( a.scale );
    const double ay1 = ay0 + static_cast<double>( a.scale );
    const double bx0 = static_cast<double>( b.cx ) - 0.5 * static_cast<double>( b.scale );
    const double by0 = static_cast<double>( b.cy ) - 0.5 * static_cast<double>( b.scale );
    const double bx1 = bx0 + static_cast<double>( b.scale );
    const double by1 = by0 + static_cast<double>( b.scale );
    const double ix = std::max( 0.0, std::min( ax1, bx1 ) - std::max( ax0, bx0 ) );
    const double iy = std::max( 0.0, std::min( ay1, by1 ) - std::max( ay0, by0 ) );
    const double inter = ix * iy;
    const double area_a = std::max( 0.0, ax1 - ax0 ) * std::max( 0.0, ay1 - ay0 );
    const double area_b = std::max( 0.0, bx1 - bx0 ) * std::max( 0.0, by1 - by0 );
    const double uni = area_a + area_b - inter;
    return ( uni > 1e-12 ) ? ( inter / uni ) : 0.0;
}

Status run_mt1_flicker_and_dark( uint32_t frames, Mt1FlickerDarkReport& out ) noexcept
{
    if ( frames < 6u || frames > 600u )
        return make_status( Errc::Invalid, "run_mt1_flicker_and_dark: frames out of range" );

    biocore::RetinaGeometry geom {};
    if ( !biocore::make_retina_geometry( 64u, 52u, 64u, 208u, geom ).ok() )
        return make_status( Errc::Failed, "run_mt1_flicker_and_dark: geometry init failed" );
    biocore::RetinaTemporalDiff diff {};
    const biocore::RetinaTemporalDiffConfig dcfg {};
    if ( !diff.init( 208u, dcfg ).ok() )
        return make_status( Errc::Failed, "run_mt1_flicker_and_dark: diff init failed" );

    std::array<uint8_t, kRetinaPixels> y8 {};
    std::array<float, kRetinaNeurons> filt {};
    Mt1FlickerDarkReport rep {};
    double dark_rms_unused = 0.0;
    double flicker_max_unused = 0.0;

    const Status dark_st = run_mt1_phase( diff, geom, frames, true, y8, filt, rep.dark_frame_max_na, dark_rms_unused,
                                          rep.dark_settled_frames, rep.bg_slice_nonzero, rep.non_finite_count );
    if ( !dark_st.ok() )
        return dark_st;

    const Status flk_st = run_mt1_phase( diff, geom, frames, false, y8, filt, flicker_max_unused, rep.flicker_rms_na,
                                         rep.flicker_settled_frames, rep.bg_slice_nonzero, rep.non_finite_count );
    if ( !flk_st.ok() )
        return flk_st;

    rep.pass = ( rep.dark_settled_frames > 0u ) && ( rep.flicker_settled_frames > 0u )
               && std::isfinite( rep.dark_frame_max_na ) && ( rep.dark_frame_max_na <= kMicrobenchMt1MaxDarkNa )
               && std::isfinite( rep.flicker_rms_na ) && ( rep.flicker_rms_na <= kMicrobenchMt1MaxFlickerRmsNa )
               && ( rep.bg_slice_nonzero == 0u ) && ( rep.non_finite_count == 0u );
    out = rep;
    return Status {};
}

Status run_mt2_two_scene_ablation( uint32_t samples_per_scene, Mt2SeparabilityReport& out ) noexcept
{
    if ( samples_per_scene < 4u || samples_per_scene > kMt2MaxSamples )
        return make_status( Errc::Invalid, "run_mt2_two_scene_ablation: invalid samples_per_scene" );

    biocore::RetinaGeometry geom {};
    if ( !biocore::make_retina_geometry( 64u, 52u, 64u, 208u, geom ).ok() )
        return make_status( Errc::Failed, "run_mt2_two_scene_ablation: geometry init failed" );
    VisionSdrConfig vcfg {};
    vcfg.input_dim = kVisionSdrDim;
    vcfg.k_active = kVisionSdrDefaultK;
    vcfg.active_unit_mask = make_disjoint_vision_mask();

    // Heap-allocate large encoder/feature buffers once before loop to keep stack frames < 32 KiB.
    std::vector<VisionSdrEncoder> enc_buf( 1u );
    VisionSdrEncoder& enc = enc_buf[ 0u ];
    if ( !enc.configure( vcfg ).ok() )
        return make_status( Errc::Failed, "run_mt2_two_scene_ablation: encoder configure failed" );

    const uint32_t total = samples_per_scene * 2u;
    std::vector<std::array<float, kVisionSdrDim>> ret_feats( total );
    std::vector<std::array<float, kVisionSdrDim>> ven_feats( total );
    std::array<uint8_t, kRetinaPixels> y8 {};
    Mt2SeparabilityReport rep {};
    rep.retina_only.min_sparsity = 1.0;
    rep.retina_plus_ventral.min_sparsity = 1.0;
    uint64_t rng = 0x517cc1b727220a95ULL;

    for ( uint32_t idx = 0u; idx < total; ++idx )
    {
        const uint32_t scene_id = ( idx < samples_per_scene ) ? 0u : 1u;
        fill_y8_scene( y8, scene_id, rng );
        ret_feats[ idx ].fill( 0.0f );
        biocore::compute_retina_currents( y8.data(), geom, kVisionBgMotorSliceBegin, ret_feats[ idx ].data() );
        inspect_cortical_currents( ret_feats[ idx ], rep.retina_only.bg_slice_nonzero, rep.retina_only.non_finite_count );
        const double ret_sp = compute_vector_sparsity( ret_feats[ idx ] );
        rep.retina_only.min_sparsity = std::min( rep.retina_only.min_sparsity, ret_sp );
        rep.retina_only.max_sparsity = std::max( rep.retina_only.max_sparsity, ret_sp );

        std::array<float, kVisionSdrDim> emb {};
        build_ventral_embedding( scene_id, rng, emb );
        TaggedSdrCode sdr {};
        if ( !enc.encode_fp32( emb.data(), kVisionSdrDim, idx, sdr ).ok() )
            return make_status( Errc::Failed, "run_mt2_two_scene_ablation: encode_fp32 failed" );
        const double ven_sp = static_cast<double>( sdr.code.active_count ) / static_cast<double>( kVisionSdrDim );
        rep.retina_plus_ventral.min_sparsity = std::min( rep.retina_plus_ventral.min_sparsity, ven_sp );
        rep.retina_plus_ventral.max_sparsity = std::max( rep.retina_plus_ventral.max_sparsity, ven_sp );

        ven_feats[ idx ] = ret_feats[ idx ];
        if ( !enc.inject_into_cortical_current( sdr, ven_feats[ idx ] ).ok() )
            return make_status( Errc::Failed, "run_mt2_two_scene_ablation: cortical inject failed" );
        inspect_cortical_currents( ven_feats[ idx ], rep.retina_plus_ventral.bg_slice_nonzero,
                                   rep.retina_plus_ventral.non_finite_count );
    }

    compute_arm_cosines( ret_feats, samples_per_scene, rep.retina_only );
    compute_arm_cosines( ven_feats, samples_per_scene, rep.retina_plus_ventral );
    rep.retina_only.pass = arm_passes( rep.retina_only );
    rep.retina_plus_ventral.pass = arm_passes( rep.retina_plus_ventral );
    rep.ablation_improved_or_preserved = ( rep.retina_plus_ventral.gap >= rep.retina_only.gap );
    rep.pass = rep.retina_plus_ventral.pass && rep.ablation_improved_or_preserved
               && ( rep.retina_only.bg_slice_nonzero == 0u ) && ( rep.retina_only.non_finite_count == 0u );
    out = rep;
    return Status {};
}

Status run_mt2c_cross_modal_interference( uint32_t trials, Mt2cInterferenceReport& out ) noexcept
{
    if ( trials == 0u || trials > 100000u )
        return make_status( Errc::Invalid, "run_mt2c_cross_modal_interference: invalid trials" );

    const audio::SdrEncoderConfig acfg {};
    std::vector<audio::SdrEncoder> voice_buf( 1u );
    audio::SdrEncoder& voice_enc = voice_buf[ 0u ];
    if ( !voice_enc.configure( acfg ).ok() )
        return make_status( Errc::Failed, "run_mt2c_cross_modal_interference: voice encoder configure failed" );

    VisionSdrConfig vcfg {};
    vcfg.input_dim = kVisionSdrDim;
    vcfg.k_active = kVisionSdrDefaultK;
    vcfg.active_unit_mask = make_disjoint_vision_mask();
    std::vector<VisionSdrEncoder> vis_buf( 1u );
    VisionSdrEncoder& vis_enc = vis_buf[ 0u ];
    if ( !vis_enc.configure( vcfg ).ok() )
        return make_status( Errc::Failed, "run_mt2c_cross_modal_interference: vision encoder configure failed" );

    const std::array<uint64_t, kVisionSdrWords> voice_mask = make_disjoint_voice_mask();
    std::array<float, audio::kMelBins> mel {};
    std::array<float, kVisionSdrDim> emb {};
    Mt2cInterferenceReport rep {};
    rep.trials = trials;
    rep.min_voice_active_bits = kVisionSdrDim;
    rep.min_vision_active_bits = kVisionSdrDim;
    double dj_sum = 0.0;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;

    for ( uint32_t i = 0u; i < trials; ++i )
    {
        const Status st = run_mt2c_single_trial( i, rng, voice_enc, vis_enc, voice_mask, mel, emb, rep, dj_sum );
        if ( !st.ok() )
            return st;
    }

    if ( !wilson_ci_95( rep.fa_count, trials, rep.fa_ci ).ok() )
        return make_status( Errc::Failed, "run_mt2c_cross_modal_interference: wilson failed" );
    rep.mean_delta_jaccard = dj_sum / static_cast<double>( trials );
    rep.no_go = !std::isfinite( rep.fa_ci.point ) || !std::isfinite( rep.max_delta_jaccard )
                || ( rep.fa_ci.point > kMicrobenchMt2cNoGoFaRate )
                || ( rep.max_delta_jaccard > kMicrobenchMt2cNoGoDeltaJaccard );
    const bool non_vacuous = ( rep.min_voice_active_bits > 0u ) && ( rep.min_vision_active_bits > 0u )
                             && ( trials < 16u || rep.unmasked_overlap_trials > 0u );
    rep.pass = !rep.no_go && non_vacuous && std::isfinite( rep.fa_ci.upper )
               && ( rep.fa_ci.upper <= kMicrobenchMt2cMaxFaRate )
               && ( rep.max_delta_jaccard <= kMicrobenchMt2cMaxDeltaJaccard ) && ( rep.bg_slice_nonzero == 0u );
    out = rep;
    return Status {};
}

Status run_mt3_foa_saccade_latency( uint32_t trials, Mt3SaccadeReport& out ) noexcept
{
    if ( trials == 0u || trials > kMt3MaxTrials )
        return make_status( Errc::Invalid, "run_mt3_foa_saccade_latency: invalid trials" );

    biocore::RetinaTemporalDiff diff {};
    const biocore::RetinaTemporalDiffConfig dcfg {};
    if ( !diff.init( 208u, dcfg ).ok() )
        return make_status( Errc::Failed, "run_mt3_foa_saccade_latency: diff init failed" );

    FoaController ctrl {};
    if ( !ctrl.init( make_bench_foa_config(), &cd_reset_retina, &diff ).ok() )
        return make_status( Errc::Failed, "run_mt3_foa_saccade_latency: foa init failed" );

    std::array<double, kMt3MaxTrials> latencies {};
    Mt3SaccadeReport rep {};
    rep.trials = trials;
    rep.min_success_iou = 1.0;
    uint64_t now_us = 1000000u;

    for ( uint32_t i = 0u; i < trials; ++i )
    {
        double lat = 0.0;
        double iou = 0.0;
        if ( run_single_mt3_trial( i, ctrl, now_us, lat, iou, rep.total_steps, rep.dropped_steps ) )
        {
            ++rep.successes;
            rep.min_success_iou = std::min( rep.min_success_iou, iou );
        }
        latencies[ i ] = lat;
    }

    std::sort( latencies.begin(), latencies.begin() + static_cast<std::ptrdiff_t>( trials ) );
    const uint32_t p95_idx = std::min( trials - 1u, static_cast<uint32_t>( std::ceil( 0.95 * static_cast<double>( trials ) ) ) - 1u );
    rep.latency_p95_ms = latencies[ p95_idx ];
    if ( rep.successes == 0u )
        rep.min_success_iou = 0.0;
    rep.success_rate = static_cast<double>( rep.successes ) / static_cast<double>( trials );
    if ( !wilson_ci_95( rep.successes, trials, rep.success_ci ).ok() )
        return make_status( Errc::Failed, "run_mt3_foa_saccade_latency: wilson failed" );
    rep.drop_rate = ( rep.total_steps > 0u ) ? ( static_cast<double>( rep.dropped_steps ) / static_cast<double>( rep.total_steps ) ) : 1.0;
    rep.corollary_discharges = ctrl.corollary_discharge_count();
    rep.pass = ( rep.success_rate >= kMicrobenchMt3MinSuccessRate ) && ( rep.latency_p95_ms <= kMicrobenchMt3MaxP95Ms )
               && ( rep.drop_rate <= kMicrobenchMt3MaxDropRate ) && ( rep.corollary_discharges > 0u );
    out = rep;
    return Status {};
}

namespace
{
Status measure_mt4_quiet_return( FoaController& ctrl, uint64_t loss_us, double& return_sec ) noexcept
{
    constexpr uint32_t max_quiet_steps = 200u;  // 200 * 5 ms = 1.0 s
    uint64_t t_us = loss_us;
    FoaStepOutput step_out {};
    for ( uint32_t k = 0u; k <= max_quiet_steps; ++k )
    {
        FoaStepInput dark_in {};
        dark_in.now_us = t_us;
        dark_in.target_valid = false;
        dark_in.frame_luma = 0.01f;
        if ( !ctrl.step( dark_in, step_out ).ok() )
            return make_status( Errc::Failed, "run_mt4_foa_hold_anti_oscillation: dark fallback step failed" );
        if ( step_out.state == FoaState::FallbackFull )
        {
            return_sec = static_cast<double>( t_us - loss_us ) * 1e-6;
            return Status {};
        }
        t_us += kMicrobenchMt4StepUs;
    }
    return_sec = 9.9;
    return Status {};
}
}  // namespace

bool is_mt4_burst_over_80hz( uint64_t prev_saccade_us, uint64_t curr_saccade_us ) noexcept
{
    return ( curr_saccade_us >= prev_saccade_us ) && ( ( curr_saccade_us - prev_saccade_us ) < kMicrobenchMt4BurstMinIntervalUs );
}

Status run_mt4_foa_hold_anti_oscillation( uint32_t hold_steps, Mt4HoldReport& out ) noexcept
{
    if ( hold_steps < 20u || hold_steps > 2000u )
        return make_status( Errc::Invalid, "run_mt4_foa_hold_anti_oscillation: invalid hold_steps" );

    FoaController ctrl {};
    if ( !ctrl.init( make_bench_foa_config() ).ok() )
        return make_status( Errc::Failed, "run_mt4_foa_hold_anti_oscillation: foa init failed" );

    uint64_t now_us = 1000000u;
    uint64_t rng = 0xd6e8feb86659fd93ULL;
    FoaStepOutput step_out {};
    double sq_px = 0.0;
    bool has_last_saccade = false;
    uint64_t last_saccade_us = 0u;
    FoaState prev_state = FoaState::FallbackFull;
    Mt4HoldReport rep {};

    for ( uint32_t s = 0u; s < hold_steps; ++s )
    {
        FoaStepInput in {};
        in.now_us = now_us;
        in.target_valid = true;
        in.target_confidence = 0.95f;
        in.frame_luma = 0.5f;
        in.target_pose = FoaPose { 0.5f + 0.004f * rand_unit_signed( rng ), 0.5f + 0.004f * rand_unit_signed( rng ), 0.5f };
        if ( !ctrl.step( in, step_out ).ok() )
            return make_status( Errc::Failed, "run_mt4_foa_hold_anti_oscillation: step failed" );
        const double dx = static_cast<double>( step_out.active_pose.cx - 0.5f ) * static_cast<double>( kFrameW );
        const double dy = static_cast<double>( step_out.active_pose.cy - 0.5f ) * static_cast<double>( kFrameH );
        sq_px += dx * dx + dy * dy;
        const bool saccade_onset = ( prev_state != FoaState::Saccade ) && ( step_out.state == FoaState::Saccade );
        if ( saccade_onset )
        {
            if ( has_last_saccade && is_mt4_burst_over_80hz( last_saccade_us, now_us ) )
                ++rep.burst_over_80hz;
            last_saccade_us = now_us;
            has_last_saccade = true;
        }
        prev_state = step_out.state;
        if ( step_out.fallback_reason == FoaFallbackReason::Oscillation )
            ++rep.osc_over_2hz;
        now_us += kMicrobenchMt4StepUs;
    }

    if ( !measure_mt4_quiet_return( ctrl, now_us, rep.quiet_watch_return_sec ).ok() )
        return make_status( Errc::Failed, "run_mt4_foa_hold_anti_oscillation: quiet return failed" );

    rep.rms_jitter_px = std::sqrt( sq_px / static_cast<double>( hold_steps ) );
    rep.pass = std::isfinite( rep.rms_jitter_px ) && ( rep.rms_jitter_px <= kMicrobenchMt4MaxRmsPx )
               && ( rep.burst_over_80hz == 0u ) && ( rep.osc_over_2hz == 0u )
               && ( rep.quiet_watch_return_sec <= kMicrobenchMt4MaxQuietReturnSec );
    out = rep;
    return Status {};
}

Status evaluate_mt5_soc_budget( const Mt5SocSnapshot& snap, Mt5SocBudgetReport& out ) noexcept
{
    uint32_t mask = 0u;
    if ( !in_closed_range( snap.biocore_p99_ms, 0.0, kMicrobenchMt5MaxBiocoreP99Ms ) )
        mask |= kMt5FailBiocoreP99;
    if ( snap.major_page_faults != 0u )
        mask |= kMt5FailMajorPf;
    if ( !in_closed_range( snap.ion_drift_max, 0.0, kMicrobenchMt5MaxIonDrift ) )
        mask |= kMt5FailIonDrift;
    if ( snap.w_hot_bytes > kMicrobenchMt5MaxWHotBytes )
        mask |= kMt5FailWHot;
    if ( !std::isfinite( snap.mem_available_mib ) || snap.mem_available_mib < kMicrobenchMt5MinMemAvailMib )
        mask |= kMt5FailMemAvail;
    if ( !in_half_open_range( snap.voice_barge_in_ms, 0.0, kMicrobenchMt5MaxBargeInMs ) )
        mask |= kMt5FailVoiceBargeIn;
    if ( snap.rknpu_dma_errors != 0u )
        mask |= kMt5FailRknpuDma;
    if ( !std::isfinite( snap.rss_growth_pct ) || snap.rss_growth_pct > kMicrobenchMt5MaxRssGrowthPct )
        mask |= kMt5FailRssGrowth;
    if ( !std::isfinite( snap.soc_temp_c ) || snap.soc_temp_c < -20.0 || snap.soc_temp_c >= kMicrobenchMt5MaxSocTempC )
        mask |= kMt5FailSocTemp;

    out = Mt5SocBudgetReport { mask == 0u, mask };
    return Status {};
}

}  // namespace light_ai::vision
