// SPDX-License-Identifier: MIT
// tests/test_vision_latent_sdr.cpp
// PR-W4-09 (PR-VISION-LATENT-SDR): Unit & concurrency tests for SeqlockBox+MpmcRing256 transport
// (AC-09-N1), Phase A frozen linear/PCA projection & 2-scene separability calibration gate,
// Phase B sparse coding & BG [208, 256) == 0.0f cortical injection, and AC-09-N4 (Risk #17)
// cross-modal isolation against PR-W4-07 voice SdrEncoder and MemoryIndexBridge.

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

#include "app/memory_index_bridge.hpp"
#include "audio/voice_sdr_zipformer.hpp"
#include "biocore/basal_ganglia.hpp"
#include "check.hpp"
#include "core/perf_clock.hpp"
#include "suites.hpp"
#include "vision/scene_feature_vector.hpp"
#include "vision/vision_latent_sdr.hpp"

namespace
{

using light_ai::app::MemoryBridgeEntry;
using light_ai::app::MemoryIndexBridge;
using light_ai::audio::SdrCode;
using light_ai::audio::SdrEncoder;
using light_ai::audio::SdrEncoderConfig;
using light_ai::audio::SdrMode;
using light_ai::vision::TaggedSdrCode;
using light_ai::vision::VisionCalibrationReport;
using light_ai::vision::VisionChannelStats;
using light_ai::vision::VisionEmbeddingMailbox;
using light_ai::vision::VisionLatentChannel;
using light_ai::vision::VisionMailboxNotification;
using light_ai::vision::VisionSdrConfig;
using light_ai::vision::VisionSdrEncoder;
using light_ai::vision::VisionTimestampChain;

static_assert( light_ai::vision::kVisionBgMotorSliceBegin == biocore::kBgMotorSliceBegin,
               "Vision BG motor slice begin must match biocore::kBgMotorSliceBegin (208)" );
static_assert( light_ai::vision::kVisionBgMotorSliceEnd == biocore::kBgMotorSliceEnd,
               "Vision BG motor slice end must match biocore::kBgMotorSliceEnd (256)" );

std::array<float, light_ai::vision::kVisionEmbMaxDim> make_scene_embedding( const uint32_t dim,
                                                                            const uint32_t scene_id,
                                                                            const uint32_t sample_idx ) noexcept
{
    std::array<float, light_ai::vision::kVisionEmbMaxDim> emb {};
    const uint32_t half = dim / 2u;
    for ( uint32_t i = 0u; i < dim; ++i )
    {
        const float jitter = 0.02f * std::sin( static_cast<float>( ( sample_idx * 17u ) + ( i * 3u ) ) );
        const bool in_scene_band = ( scene_id == 0u ) ? ( i < half ) : ( i >= half );
        emb[i] = ( in_scene_band ? 1.0f : 0.05f ) + jitter;
    }
    return emb;
}

void test_mailbox_transport_and_overload( TestRun& t )
{
    VisionLatentChannel ch;
    const auto emb = make_scene_embedding( 256u, 0u, 1u );
    const VisionTimestampChain ts_ok { 1000u, 2000u, 3000u, 4000u, 5000u };
    CHECK( t, light_ai::vision::is_monotonic_timestamp_chain( ts_ok ) );
    CHECK( t, !light_ai::vision::is_monotonic_timestamp_chain( { 1000u, 999u, 3000u, 4000u, 5000u } ) );
    CHECK( t, !light_ai::vision::is_monotonic_timestamp_chain( { 0u, 2000u, 3000u, 4000u, 5000u } ) );

    // Reject CORE_2 and non-monotonic timestamps fail-closed without mutating out_mb.
    VisionEmbeddingMailbox mb_sentinel {};
    mb_sentinel.frame_id = 777u;
    CHECK_EQ( t, light_ai::vision::pack_fp32_to_mailbox( emb.data(), 256u, 1u, rknn_tensor::kCoreMask2, ts_ok, mb_sentinel ).code(),
              Errc::Invalid );
    CHECK_EQ( t, mb_sentinel.frame_id, 777u );

    const VisionTimestampChain ts_bad { 3000u, 2000u, 4000u, 5000u, 6000u };
    CHECK_EQ( t, light_ai::vision::pack_fp32_to_mailbox( emb.data(), 256u, 1u, rknn_tensor::kCoreMask01, ts_bad, mb_sentinel ).code(),
              Errc::Invalid );
    CHECK_EQ( t, mb_sentinel.frame_id, 777u );

    // Overload test: publish 100 frames into 64-slot ring -> latest-frame-wins / drop-oldest.
    for ( uint32_t f = 0u; f < 100u; ++f )
    {
        const VisionTimestampChain ts_f { 1000u + f, 2000u + f, 3000u + f, 0u, 0u };
        VisionEmbeddingMailbox mb {};
        CHECK( t, light_ai::vision::pack_fp32_to_mailbox( emb.data(), 256u, f, rknn_tensor::kCoreMask01, ts_f, mb ).ok() );
        CHECK( t, ch.publish( mb ).ok() );
    }

    const VisionChannelStats st = ch.stats();
    CHECK_EQ( t, st.published_frames, static_cast<uint64_t>( 100u ) );
    CHECK_EQ( t, st.dropped_oldest_notifications, static_cast<uint64_t>( 36u ) );
    CHECK_EQ( t, st.notify_push_failed, static_cast<uint64_t>( 0u ) );

    VisionEmbeddingMailbox latest {};
    uint32_t retries = 99u;
    CHECK( t, ch.try_read_latest( latest, retries ) );
    CHECK_EQ( t, latest.frame_id, 99u );
    CHECK_EQ( t, retries, 0u );

    VisionMailboxNotification notif {};
    CHECK( t, ch.pop_notification( notif ) );
    CHECK_EQ( t, notif.frame_id, 36u );

    // Reject missing valid flag fail-closed.
    VisionEmbeddingMailbox bad_flags = latest;
    bad_flags.flags = 0u;
    CHECK_EQ( t, ch.publish( bad_flags ).code(), Errc::Invalid );
}

void test_phase_a_projection_and_calibration( TestRun& t )
{
    VisionSdrEncoder enc;
    VisionSdrConfig cfg {};
    cfg.input_dim = 256u;
    cfg.k_active = 24u;
    cfg.npu_core_mask = rknn_tensor::kCoreMask0;

    // Reject CORE_2 in config fail-closed.
    VisionSdrConfig bad_cfg = cfg;
    bad_cfg.npu_core_mask = rknn_tensor::kCoreMask2;
    CHECK_EQ( t, enc.configure( bad_cfg ).code(), Errc::Invalid );
    CHECK( t, !enc.configured() );

    CHECK( t, enc.configure( cfg ).ok() );
    CHECK( t, enc.configured() );

    // 2-scene separability calibration gate: intra_cos >= 0.90, inter_cos <= 0.50, gap >= 0.40.
    constexpr std::size_t samples_per_scene = 12u;
    constexpr std::size_t total = 2u * samples_per_scene;
    std::array<std::array<float, light_ai::vision::kVisionSdrDim>, total> latents {};
    std::array<uint32_t, total> scene_ids {};

    const auto t0 = PerfClock::now();
    for ( std::size_t i = 0u; i < total; ++i )
    {
        const uint32_t sid = ( i < samples_per_scene ) ? 0u : 1u;
        const auto emb = make_scene_embedding( 256u, sid, static_cast<uint32_t>( i ) );
        CHECK( t, enc.project_fp32( emb.data(), 256u, latents[i] ).ok() );
        scene_ids[i] = sid;
    }
    const auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>( PerfClock::now() - t0 ).count();
    const double per_frame_ms = static_cast<double>( elapsed_ns ) / ( static_cast<double>( total ) * 1e6 );
    CHECK( t, per_frame_ms < 5.0 );

    VisionCalibrationReport report {};
    CHECK( t, light_ai::vision::evaluate_two_scene_separability(
                  latents.data(), scene_ids.data(), total, light_ai::vision::kCalibMinIntraCos,
                  light_ai::vision::kCalibMaxInterCos, light_ai::vision::kCalibMinGap, report )
                  .ok() );
    CHECK( t, report.passed );
    CHECK( t, report.intra_cos >= 0.90 );
    CHECK( t, report.inter_cos <= 0.50 );
    CHECK( t, report.gap >= 0.40 );

    // Negative calibration check: identical scenes must fail inter_cos / gap gate.
    std::array<std::array<float, light_ai::vision::kVisionSdrDim>, 8u> same_latents {};
    std::array<uint32_t, 8u> split_ids { 0u, 0u, 0u, 0u, 1u, 1u, 1u, 1u };
    for ( std::size_t i = 0u; i < 8u; ++i )
    {
        same_latents[i] = latents[i];
    }
    VisionCalibrationReport bad_report {};
    CHECK( t, light_ai::vision::evaluate_two_scene_separability(
                  same_latents.data(), split_ids.data(), 8u, 0.90, 0.50, 0.40, bad_report )
                  .ok() );
    CHECK( t, !bad_report.passed );

    // NaN / zero-norm fail-closed with zero output mutation.
    std::array<float, light_ai::vision::kVisionSdrDim> sentinel {};
    sentinel.fill( 3.25f );
    std::array<float, 256u> nan_emb {};
    nan_emb.fill( 1.0f );
    nan_emb[13u] = std::numeric_limits<float>::quiet_NaN();
    CHECK_EQ( t, enc.project_fp32( nan_emb.data(), 256u, sentinel ).code(), Errc::Invalid );
    CHECK_EQ( t, sentinel[0u], 3.25f );
    CHECK_EQ( t, sentinel[255u], 3.25f );

    // Frozen PCA matrix loading verification.
    std::vector<float> pca_w( static_cast<std::size_t>( 256u ) * 128u, 0.0f );
    for ( uint32_t r = 0u; r < 128u; ++r )
    {
        pca_w[( static_cast<std::size_t>( r ) * 128u ) + r] = 1.0f;
    }
    VisionSdrConfig pca_cfg {};
    pca_cfg.input_dim = 128u;
    pca_cfg.k_active = 24u;
    pca_cfg.npu_core_mask = rknn_tensor::kCoreMask1;
    VisionSdrEncoder pca_enc;
    CHECK( t, pca_enc.configure_with_matrix( pca_cfg, pca_w.data(), pca_w.size() ).ok() );
    std::array<float, 128u> unit_x {};
    unit_x[7u] = 2.0f;
    std::array<float, light_ai::vision::kVisionSdrDim> pca_out {};
    CHECK( t, pca_enc.project_fp32( unit_x.data(), 128u, pca_out ).ok() );
    CHECK( t, std::fabs( pca_out[7u] - 1.0f ) < 1e-6f );
    CHECK( t, std::fabs( pca_out[8u] ) < 1e-6f );
}

void check_bg_mask_fail_closed( TestRun& t )
{
    VisionSdrEncoder enc {};
    VisionSdrConfig valid_cfg {};
    valid_cfg.active_unit_mask = light_ai::vision::make_disjoint_vision_mask();
    CHECK( t, enc.configure( valid_cfg ).ok() );
    const auto saved_mask = enc.effective_unit_mask();

    // Mixed cortical + BG motor bit [208] must fail closed with zero state mutation.
    VisionSdrConfig mixed_cfg = valid_cfg;
    mixed_cfg.active_unit_mask[3u] |= ( 1uLL << 16u );
    CHECK_EQ( t, static_cast<int>( validate_vision_sdr_config( mixed_cfg ).code() ),
              static_cast<int>( Errc::Invalid ) );
    CHECK_EQ( t, static_cast<int>( enc.configure( mixed_cfg ).code() ), static_cast<int>( Errc::Invalid ) );
    CHECK( t, enc.configured() );
    CHECK( t, enc.effective_unit_mask() == saved_mask );

    // Full BG motor slice [208, 256) and top bit [255] must fail closed on both configure paths.
    VisionSdrConfig bg_only_cfg = valid_cfg;
    bg_only_cfg.active_unit_mask = { { 0uLL, 0uLL, 0uLL, 0xFFFFFFFFFFFF0000uLL } };
    CHECK_EQ( t, static_cast<int>( validate_vision_sdr_config( bg_only_cfg ).code() ),
              static_cast<int>( Errc::Invalid ) );
    CHECK_EQ( t, static_cast<int>( enc.configure( bg_only_cfg ).code() ), static_cast<int>( Errc::Invalid ) );
    const std::array<float, 1u> dummy_w { { 1.0f } };
    CHECK_EQ( t, static_cast<int>( enc.configure_with_matrix( bg_only_cfg, dummy_w.data(), dummy_w.size() ).code() ),
              static_cast<int>( Errc::Invalid ) );
    CHECK( t, enc.effective_unit_mask() == saved_mask );

    // All-zero mask still resolves to make_cortical_mask().
    const VisionSdrConfig default_cfg {};
    CHECK( t, enc.configure( default_cfg ).ok() );
    CHECK( t, enc.effective_unit_mask() == light_ai::vision::make_cortical_mask() );
}

void test_phase_b_sdr_and_bg_motor_isolation( TestRun& t )
{
    check_bg_mask_fail_closed( t );
    VisionSdrEncoder enc;
    VisionSdrConfig cfg {};
    cfg.input_dim = 256u;
    cfg.k_active = 24u;
    cfg.npu_core_mask = rknn_tensor::kCoreMask01;
    cfg.cortical_gain_na = 2.5f;
    cfg.cortical_clamp_na = 8.0f;
    CHECK( t, enc.configure( cfg ).ok() );

    const auto emb = make_scene_embedding( 256u, 1u, 5u );
    const VisionTimestampChain ts { 100u, 200u, 300u, 400u, 500u };
    VisionEmbeddingMailbox mb {};
    CHECK( t, light_ai::vision::pack_fp32_to_mailbox( emb.data(), 256u, 42u, rknn_tensor::kCoreMask01, ts, mb ).ok() );

    TaggedSdrCode sdr {};
    CHECK( t, enc.encode_from_mailbox( mb, 400u, sdr ).ok() );
    CHECK_EQ( t, sdr.context_modality, light_ai::app::kMemoryModalityVision );
    CHECK_EQ( t, sdr.frame_id, 42u );
    CHECK_EQ( t, static_cast<uint32_t>( sdr.code.active_count ), 24u );
    CHECK_EQ( t, light_ai::audio::sdr_popcount( sdr.code ), 24u );
    // BG motor bits [208, 256) in word 3 upper 48 bits must be strictly 0.
    CHECK_EQ( t, sdr.code.bits[3u] & 0xFFFFFFFFFFFF0000uLL, static_cast<uint64_t>( 0u ) );

    // Cortical injection: tamper with BG bits [208, 256) and verify injector still zeroes them strictly.
    TaggedSdrCode tampered = sdr;
    tampered.code.bits[3u] |= 0xFFFFFFFFFFFF0000uLL;
    std::array<float, light_ai::vision::kVisionSdrDim> out_na {};
    out_na.fill( -99.0f );
    CHECK( t, enc.inject_into_cortical_current( tampered, out_na ).ok() );

    uint32_t active_cortical = 0u;
    for ( uint32_t i = 0u; i < biocore::kBgMotorSliceBegin; ++i )
    {
        if ( out_na[i] > 0.0f )
        {
            CHECK( t, std::fabs( out_na[i] - 2.5f ) < 1e-6f );
            ++active_cortical;
        }
    }
    CHECK_EQ( t, active_cortical, 24u );
    for ( uint32_t i = biocore::kBgMotorSliceBegin; i < biocore::kBgMotorSliceEnd; ++i )
    {
        CHECK_EQ( t, out_na[i], 0.0f );
    }

    // Wrong modality (Voice) rejected without mutating out_na.
    TaggedSdrCode voice_tagged = sdr;
    voice_tagged.context_modality = light_ai::app::kMemoryModalityVoice;
    out_na[0u] = 4.5f;
    CHECK_EQ( t, enc.inject_into_cortical_current( voice_tagged, out_na ).code(), Errc::Invalid );
    CHECK_EQ( t, out_na[0u], 4.5f );
}

void test_risk17_cross_modal_isolation( TestRun& t )
{
    // Configure PR-W4-07 voice SdrEncoder and PR-W4-09 VisionSdrEncoder independently.
    SdrEncoder voice_enc;
    SdrEncoderConfig voice_cfg {};
    CHECK( t, voice_enc.configure( voice_cfg ).ok() );

    VisionSdrEncoder vision_enc;
    VisionSdrConfig vision_cfg {};
    vision_cfg.input_dim = 256u;
    vision_cfg.k_active = 24u;
    vision_cfg.npu_core_mask = rknn_tensor::kCoreMask01;
    vision_cfg.active_unit_mask = light_ai::vision::make_disjoint_vision_mask();
    CHECK( t, vision_enc.configure( vision_cfg ).ok() );

    const auto voice_mask = light_ai::vision::make_disjoint_voice_mask();
    const auto vision_mask = light_ai::vision::make_disjoint_vision_mask();
    for ( std::size_t w = 0u; w < light_ai::vision::kVisionSdrWords; ++w )
    {
        CHECK_EQ( t, voice_mask[w] & vision_mask[w], static_cast<uint64_t>( 0u ) );
    }

    // Baseline voice-only SDRs vs concurrent voice + vision SDRs: delta Jaccard == 0.0 <= 0.05, FA == 0% <= 1%.
    constexpr uint32_t trials = 200u;
    std::array<float, light_ai::audio::kMelBins> mel {};
    for ( uint32_t b = 0u; b < light_ai::audio::kMelBins; ++b )
    {
        mel[b] = 0.3f * std::cos( static_cast<float>( b ) * 0.25f );
    }
    SdrCode voice_base {};
    CHECK( t, voice_enc.encode_frame( mel, SdrMode::Recall, voice_base ).ok() );
    const auto trace_before = voice_enc.stdp_trace();

    uint32_t cross_modal_fa = 0u;
    double max_delta_jaccard = 0.0;
    for ( uint32_t i = 0u; i < trials; ++i )
    {
        const auto v_emb = make_scene_embedding( 256u, i & 1u, i );
        TaggedSdrCode v_sdr {};
        CHECK( t, vision_enc.encode_fp32( v_emb.data(), 256u, i, v_sdr ).ok() );
        CHECK_EQ( t, v_sdr.context_modality, light_ai::app::kMemoryModalityVision );

        // Disjoint vision mask guarantees 0 overlap with voice bank [0, 104).
        uint64_t overlap_bits = 0uLL;
        for ( std::size_t w = 0u; w < light_ai::vision::kVisionSdrWords; ++w )
        {
            overlap_bits |= ( v_sdr.code.bits[w] & voice_mask[w] );
        }
        if ( overlap_bits != 0uLL )
        {
            ++cross_modal_fa;
        }

        // Voice encoder remains completely unaffected by concurrent vision encoding.
        SdrCode voice_after {};
        CHECK( t, voice_enc.encode_frame( mel, SdrMode::Recall, voice_after ).ok() );
        const double jac = light_ai::audio::sdr_jaccard( voice_base, voice_after );
        const double delta = std::fabs( 1.0 - jac );
        if ( delta > max_delta_jaccard )
        {
            max_delta_jaccard = delta;
        }
    }
    CHECK_EQ( t, cross_modal_fa, 0u );
    CHECK( t, max_delta_jaccard <= 0.05 );
    CHECK( t, voice_enc.stdp_trace() == trace_before );

    // MemoryIndexBridge modality-filtered lookup isolation (Risk #17).
    MemoryIndexBridge bridge;
    MemoryBridgeEntry voice_ep {};
    voice_ep.tier0_key = 0x1001uLL;
    voice_ep.tier1_attr_id = 10u;
    voice_ep.sqlite_rowid = 1;
    voice_ep.context_modality = light_ai::app::kMemoryModalityVoice;
    CHECK( t, bridge.insert( voice_ep ).ok() );

    MemoryBridgeEntry vision_ep {};
    vision_ep.tier0_key = 0x2002uLL;
    vision_ep.tier1_attr_id = 20u;
    vision_ep.sqlite_rowid = 2;
    vision_ep.context_modality = light_ai::app::kMemoryModalityVision;
    CHECK( t, bridge.insert( vision_ep ).ok() );

    MemoryBridgeEntry found {};
    CHECK( t, bridge.find_trusted_by_tier0_key_for_modality(
                  0x1001uLL, light_ai::app::kMemoryModalityVoice, found )
                  .ok() );
    CHECK_EQ( t, found.sqlite_rowid, static_cast<int64_t>( 1 ) );

    MemoryBridgeEntry sentinel {};
    sentinel.sqlite_rowid = 999;
    CHECK_EQ( t, bridge.find_trusted_by_tier0_key_for_modality(
                     0x1001uLL, light_ai::app::kMemoryModalityVision, sentinel )
                     .code(),
              Errc::Absent );
    CHECK_EQ( t, sentinel.sqlite_rowid, static_cast<int64_t>( 999 ) );

    CHECK( t, bridge.find_trusted_by_tier0_key_for_modality(
                  0x2002uLL, light_ai::app::kMemoryModalityVision, found )
                  .ok() );
    CHECK_EQ( t, found.sqlite_rowid, static_cast<int64_t>( 2 ) );
    CHECK_EQ( t, bridge.find_trusted_by_tier0_key_for_modality(
                     0x2002uLL, light_ai::app::kMemoryModalityVoice, sentinel )
                     .code(),
              Errc::Absent );
    CHECK_EQ( t, sentinel.sqlite_rowid, static_cast<int64_t>( 999 ) );
}

void run_seqlock_writer( VisionLatentChannel& ch,
                         const std::array<float, light_ai::vision::kVisionEmbMaxDim>& emb0,
                         const std::array<float, light_ai::vision::kVisionEmbMaxDim>& emb1,
                         const uint32_t writer_pace_us,
                         const std::atomic<bool>& stop,
                         std::atomic<uint64_t>& writer_errors ) noexcept
{
    uint32_t fid = 2u;
    while ( !stop.load( std::memory_order_acquire ) )
    {
        const auto& emb = ( ( fid & 1u ) == 0u ) ? emb0 : emb1;
        const uint64_t base = static_cast<uint64_t>( fid ) * 100u;
        const VisionTimestampChain ts { base, base + 10u, base + 20u, 0u, 0u };
        VisionEmbeddingMailbox mb {};
        const bool ok_pack = light_ai::vision::pack_fp32_to_mailbox(
                                 emb.data(), 256u, fid, rknn_tensor::kCoreMask01, ts, mb )
                                 .ok();
        const bool ok_pub = ok_pack && ch.publish( mb ).ok();
        if ( !ok_pub )
        {
            writer_errors.fetch_add( 1u, std::memory_order_relaxed );
        }
        ++fid;
        if ( writer_pace_us > 0u )
        {
            std::this_thread::sleep_for( std::chrono::microseconds( writer_pace_us ) );
        }
    }
}

void run_seqlock_stress( TestRun& t, const uint64_t reader_iters, const uint32_t writer_pace_us )
{
    VisionLatentChannel ch;
    const auto emb0 = make_scene_embedding( 256u, 0u, 0u );
    const auto emb1 = make_scene_embedding( 256u, 1u, 1u );

    VisionEmbeddingMailbox init_mb {};
    const VisionTimestampChain ts0 { 10u, 20u, 30u, 0u, 0u };
    CHECK( t, light_ai::vision::pack_fp32_to_mailbox( emb0.data(), 256u, 1u, rknn_tensor::kCoreMask01, ts0, init_mb ).ok() );
    CHECK( t, ch.publish( init_mb ).ok() );

    std::atomic<bool> stop { false };
    std::atomic<uint64_t> writer_errors { 0u };
    std::thread writer( run_seqlock_writer, std::ref( ch ), std::cref( emb0 ), std::cref( emb1 ),
                        writer_pace_us, std::cref( stop ), std::ref( writer_errors ) );

    uint64_t ok_reads = 0u;
    uint64_t total_retries = 0u;
    uint32_t prev_frame = 0u;
    bool monotonic_ok = true;

    for ( uint64_t i = 0u; i < reader_iters; ++i )
    {
        VisionEmbeddingMailbox got {};
        uint32_t retries = 0u;
        if ( ch.try_read_latest( got, retries, 8u ) )
        {
            ++ok_reads;
            total_retries += retries;
            monotonic_ok = monotonic_ok && ( got.frame_id >= prev_frame );
            prev_frame = got.frame_id;
        }
    }

    stop.store( true, std::memory_order_release );
    writer.join();

    const VisionChannelStats st = ch.stats();
    CHECK_EQ( t, writer_errors.load( std::memory_order_relaxed ), static_cast<uint64_t>( 0u ) );
    CHECK_EQ( t, st.torn_reads, static_cast<uint64_t>( 0u ) );
    CHECK( t, monotonic_ok );
    CHECK( t, ok_reads > 0u );
    if ( writer_pace_us > 0u && reader_iters > 0u )
    {
        const double retry_rate = static_cast<double>( total_retries ) / static_cast<double>( reader_iters );
        CHECK( t, retry_rate <= 0.001 );  // AC-09-N1: retry <= 0.1%
    }
}

void check_scene_coco80_distinct_bins( TestRun& t )
{
    const TrajList empty_trajs {};
    for ( int cls = 0; cls < static_cast<int>( light_ai::vision::kSceneCocoClassBins ); ++cls )
    {
        DetList dets {};
        dets.push( Detection { 100.0f, 100.0f, 40.0f, 40.0f, cls, 0.75f } );
        std::array<float, light_ai::vision::kVisionSdrDim> emb {};
        light_ai::vision::build_scene_feature_vector( dets, empty_trajs, 640, 480, emb );
        for ( std::size_t b = 0u; b < light_ai::vision::kSceneCocoClassBins; ++b )
        {
            const float expected = ( b == static_cast<std::size_t>( cls ) ) ? 0.75f : 0.0f;
            CHECK( t, std::fabs( emb[b] - expected ) < 1e-6f );
        }
    }

    // Explicit Entry 097 collision pairs (cls vs cls + 64) must remain strictly separated.
    constexpr std::array<std::pair<int, int>, 5u> collision_pairs { {
        { 0, 64 },   // person vs mouse
        { 2, 66 },   // car vs keyboard
        { 3, 67 },   // motorcycle vs cell phone
        { 9, 73 },   // traffic light vs book
        { 15, 79 },  // cat vs toothbrush
    } };
    for ( const auto& pr : collision_pairs )
    {
        DetList dets {};
        dets.push( Detection { 10.0f, 10.0f, 20.0f, 20.0f, pr.first, 0.9f } );
        dets.push( Detection { 10.0f, 10.0f, 20.0f, 20.0f, pr.second, 0.4f } );
        std::array<float, light_ai::vision::kVisionSdrDim> emb {};
        light_ai::vision::build_scene_feature_vector( dets, empty_trajs, 640, 480, emb );
        CHECK( t, std::fabs( emb[static_cast<std::size_t>( pr.first )] - 0.9f ) < 1e-6f );
        CHECK( t, std::fabs( emb[static_cast<std::size_t>( pr.second )] - 0.4f ) < 1e-6f );
    }
}

void check_scene_bounds_grid_and_tracks( TestRun& t )
{
    // Out-of-range classes and invalid detections must never alias into [0..79] or emit NaN.
    DetList dets {};
    dets.push( Detection { 0.0f, 0.0f, 10.0f, 10.0f, -1, 0.5f } );
    dets.push( Detection { 630.0f, 470.0f, 10.0f, 10.0f, 80, 0.6f } );
    dets.push( Detection { 300.0f, 200.0f, 20.0f, 20.0f, 144, 0.7f } );
    dets.push( Detection { std::numeric_limits<float>::quiet_NaN(), 10.0f, 10.0f, 10.0f, 0, 0.8f } );
    dets.push( Detection { 10.0f, 10.0f, 10.0f, 10.0f, 3, std::numeric_limits<float>::quiet_NaN() } );
    dets.push( Detection { 10.0f, 10.0f, 10.0f, 10.0f, 1, -0.5f } );
    dets.push( Detection { 10.0f, 10.0f, 10.0f, 10.0f, 2, 0.0f } );
    dets.push( Detection { 10.0f, 10.0f, 10.0f, 10.0f, 5, 2.5f } );  // clamped to 1.0f

    TrajList filtered_trajs {};
    TrackState tent {};
    tent.state = TRACK_TENT;
    tent.cx = 50.0f;
    filtered_trajs.push( tent );

    TrackState dead_tr {};
    dead_tr.state = TRACK_DEAD;
    dead_tr.cx = 80.0f;
    filtered_trajs.push( dead_tr );

    TrackState nan_tr {};
    nan_tr.state = TRACK_CONF;
    nan_tr.cx = std::numeric_limits<float>::quiet_NaN();
    filtered_trajs.push( nan_tr );

    TrackState neg_pts_tr {};
    neg_pts_tr.id = 1;
    neg_pts_tr.state = TRACK_CONF;
    neg_pts_tr.cx = 32.0f;
    neg_pts_tr.cy = 240.0f;
    neg_pts_tr.bw = 64.0f;
    neg_pts_tr.bh = 48.0f;
    neg_pts_tr.vx = 64.0f;
    neg_pts_tr.vy = -48.0f;
    neg_pts_tr.n_pts = -5;
    filtered_trajs.push( neg_pts_tr );

    std::array<float, light_ai::vision::kVisionSdrDim> emb {};
    light_ai::vision::build_scene_feature_vector( dets, filtered_trajs, 640, 480, emb );
    for ( const float v : emb )
    {
        CHECK( t, std::isfinite( v ) );
    }
    CHECK( t, std::fabs( emb[0u] ) < 1e-6f );
    CHECK( t, std::fabs( emb[1u] ) < 1e-6f );
    CHECK( t, std::fabs( emb[2u] ) < 1e-6f );
    CHECK( t, std::fabs( emb[3u] ) < 1e-6f );
    CHECK( t, std::fabs( emb[5u] - 1.0f ) < 1e-6f );
    // Top-left cell (0,0) gets cls=-1 (0.5) + cls=5 (clamped 1.0) = 1.5; bottom-right (7,7) gets cls=80 (0.6).
    CHECK( t, std::fabs( emb[light_ai::vision::kSceneGridOffset] - 1.5f ) < 1e-6f );
    CHECK( t, std::fabs( emb[light_ai::vision::kSceneGridOffset + 63u] - 0.6f ) < 1e-6f );
    // Confirmed track packs into slot 0 after skipping TRACK_TENT, TRACK_DEAD, and NaN; n_pts < 0 clamps to 0.
    CHECK( t, std::fabs( emb[light_ai::vision::kSceneTrackOffset + 0u] - ( 32.0f / 640.0f ) ) < 1e-6f );
    CHECK( t, std::fabs( emb[light_ai::vision::kSceneTrackOffset + 6u] - 1.0f ) < 1e-6f );
    CHECK( t, std::fabs( emb[light_ai::vision::kSceneTrackOffset + 7u] ) < 1e-6f );

    // 16 confirmed tracks (> kSceneTrackSlots == 14): tracks 0..13 fill slots 0..13 without wraparound overwrite.
    TrajList full_trajs {};
    for ( int k = 0; k < 16; ++k )
    {
        TrackState tr {};
        tr.id = k + 1;
        tr.state = TRACK_CONF;
        tr.cx = static_cast<float>( ( k + 1 ) * 32 );
        tr.cy = 240.0f;
        tr.bw = 64.0f;
        tr.bh = 48.0f;
        tr.vx = 64.0f;
        tr.vy = -48.0f;
        tr.n_pts = k + 1;
        full_trajs.push( tr );
    }
    const DetList empty_dets {};
    light_ai::vision::build_scene_feature_vector( empty_dets, full_trajs, 640, 480, emb );
    for ( std::size_t s = 0u; s < light_ai::vision::kSceneTrackSlots; ++s )
    {
        const std::size_t base = light_ai::vision::kSceneTrackOffset + ( s * light_ai::vision::kSceneTrackFeatures );
        const float expected_cx = static_cast<float>( ( s + 1u ) * 32u ) / 640.0f;
        CHECK( t, std::fabs( emb[base + 0u] - expected_cx ) < 1e-6f );
        CHECK( t, std::fabs( emb[base + 6u] - 1.0f ) < 1e-6f );
    }

    // Invalid frame dimensions (w <= 0 or h <= 0) zero-fill all 256 elements fail-closed.
    constexpr std::array<std::pair<int, int>, 3u> bad_dims { { { 0, 480 }, { 640, 0 }, { -640, -480 } } };
    for ( const auto& dims : bad_dims )
    {
        emb.fill( 9.0f );
        light_ai::vision::build_scene_feature_vector( dets, full_trajs, dims.first, dims.second, emb );
        for ( const float v : emb )
        {
            CHECK_EQ( t, v, 0.0f );
        }
    }
}

void test_scene_feature_vector_coco80( TestRun& t )
{
    check_scene_coco80_distinct_bins( t );
    check_scene_bounds_grid_and_tracks( t );
}

}  // namespace

void test_vision_latent_sdr( TestRun& t )
{
    test_scene_feature_vector_coco80( t );
    test_mailbox_transport_and_overload( t );
    test_phase_a_projection_and_calibration( t );
    test_phase_b_sdr_and_bg_motor_isolation( t );
    test_risk17_cross_modal_isolation( t );
    // AC-09-N1: 10^6 reader iterations, 0 torn reads, retry <= 0.1% (writer paced at 100 Hz, >3x faster than 30 FPS).
    run_seqlock_stress( t, 1000000uLL, 10000u );
}

void test_vision_latent_sdr_threads( TestRun& t )
{
    // High-contention unpaced TSan stress test: verifies zero data races & zero torn reads under -fsanitize=thread.
    run_seqlock_stress( t, 20000uLL, 0u );
}
