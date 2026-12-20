// SPDX-License-Identifier: MIT
// tests/test_mel_frontend.cpp
// Unit tests for MelFrontend (80-bin zero-heap log-Mel DSP) and VoiceNpuStage
// (RKNN_NPU_CORE_2 exclusivity, MemAvailable >= 1000 MiB lazy-load gate, EventFd barge-in < 200 ms).

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>

#include "audio/mel_frontend.hpp"
#include "audio/voice_npu_stage.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{

using light_ai::audio::AudioFrame;
using light_ai::audio::check_lazy_load_budget;
using light_ai::audio::hz_to_mel;
using light_ai::audio::kMelBins;
using light_ai::audio::kMelDefaultLogFloor;
using light_ai::audio::kMelHopSamples;
using light_ai::audio::kMelSampleRateHz;
using light_ai::audio::kMelWindowSamples;
using light_ai::audio::kVoiceBargeInHardGateMs;
using light_ai::audio::kVoiceLazyLoadMinMemAvailableKiB;
using light_ai::audio::kVoiceNpuCoreMask;
using light_ai::audio::mel_to_hz;
using light_ai::audio::MelConfig;
using light_ai::audio::MelFrame;
using light_ai::audio::MelFrontend;
using light_ai::audio::MelScale;
using light_ai::audio::parse_mem_available_kib;
using light_ai::audio::validate_mel_config;
using light_ai::audio::validate_voice_npu_config;
using light_ai::audio::VoiceModelSlot;
using light_ai::audio::VoiceNpuConfig;
using light_ai::audio::VoiceNpuOps;
using light_ai::audio::VoiceNpuStage;
using light_ai::audio::VoiceNpuStats;
using light_ai::audio::VoiceState;

constexpr double kTestTwoPi = 6.28318530717958647692;

struct MockVoiceBackend
{
    std::array<bool, 3u> loaded {};
    std::array<int, 3u> load_calls {};
    std::array<int, 3u> unload_calls {};
    std::array<int, 3u> infer_calls {};
    unsigned last_core_mask = 0;
    uint64_t fake_mem_available_kib = kVoiceLazyLoadMinMemAvailableKiB;
    bool fail_mem_read = false;
    bool fail_next_load = false;
    bool fail_next_infer = false;
    int tts_sleep_ms = 0;
    std::atomic<bool> tts_entered { false };
};

Status mock_load( void* ctx, VoiceModelSlot slot, const char* /*path*/,
                  unsigned core_mask, int /*input_slots*/, bool /*require_dma32*/ ) noexcept
{
    auto* const b = static_cast<MockVoiceBackend*>( ctx );
    b->last_core_mask = core_mask;
    if ( core_mask != kVoiceNpuCoreMask )
        return make_status( Errc::Invalid, "mock rejected non-CORE_2 mask" );
    if ( b->fail_next_load )
    {
        b->fail_next_load = false;
        return make_status( Errc::Failed, "mock load error" );
    }
    const auto idx = static_cast<std::size_t>( slot );
    b->loaded[idx] = true;
    ++b->load_calls[idx];
    return {};
}

void mock_unload( void* ctx, VoiceModelSlot slot ) noexcept
{
    auto* const b = static_cast<MockVoiceBackend*>( ctx );
    const auto idx = static_cast<std::size_t>( slot );
    b->loaded[idx] = false;
    ++b->unload_calls[idx];
}

Status mock_infer( void* ctx, VoiceModelSlot slot, int /*in_slot*/,
                   const void* /*in_data*/, std::size_t in_bytes,
                   void* out_data, std::size_t out_cap, std::size_t& out_bytes ) noexcept
{
    auto* const b = static_cast<MockVoiceBackend*>( ctx );
    const auto idx = static_cast<std::size_t>( slot );
    if ( !b->loaded[idx] )
        return make_status( Errc::Invalid, "slot not loaded" );
    if ( b->fail_next_infer )
    {
        b->fail_next_infer = false;
        return make_status( Errc::Failed, "mock infer error" );
    }
    if ( slot == VoiceModelSlot::Tts )
    {
        b->tts_entered.store( true, std::memory_order_release );
        if ( b->tts_sleep_ms > 0 )
            std::this_thread::sleep_for( std::chrono::milliseconds( b->tts_sleep_ms ) );
    }
    ++b->infer_calls[idx];
    const std::size_t n = std::min<std::size_t>( out_cap, std::min<std::size_t>( in_bytes, 16u ) );
    std::memset( out_data, static_cast<int>( idx + 1u ), n );
    out_bytes = n;
    return {};
}

Status mock_read_mem( const void* ctx, uint64_t& out_kib ) noexcept
{
    const auto* const b = static_cast<const MockVoiceBackend*>( ctx );
    if ( b->fail_mem_read )
        return make_status( Errc::Failed, "mock meminfo read failed" );
    out_kib = b->fake_mem_available_kib;
    return {};
}

VoiceNpuOps make_mock_ops( MockVoiceBackend& b ) noexcept
{
    VoiceNpuOps ops {};
    ops.ctx = &b;
    ops.load = &mock_load;
    ops.unload = &mock_unload;
    ops.infer = &mock_infer;
    ops.read_mem_available_kib = &mock_read_mem;
    return ops;
}

VoiceNpuConfig make_valid_voice_cfg()
{
    VoiceNpuConfig cfg {};
    cfg.kws_model_path = "/models/kws_int8.rknn";
    cfg.asr_model_path = "/models/asr_int8.rknn";
    cfg.tts_model_path = "/models/tts_int8.rknn";
    return cfg;
}

std::size_t argmax_bin( const std::array<float, kMelBins>& bins ) noexcept
{
    const auto* const it = std::max_element( bins.begin(), bins.end() );
    return static_cast<std::size_t>( std::distance( bins.begin(), it ) );
}

void fill_sine( int16_t* dst, std::size_t count, double freq_hz, double amp ) noexcept
{
    for ( std::size_t i = 0; i < count; ++i )
    {
        const double phase = ( kTestTwoPi * freq_hz * static_cast<double>( i ) ) / static_cast<double>( kMelSampleRateHz );
        dst[i] = static_cast<int16_t>( std::lround( amp * std::sin( phase ) ) );
    }
}

bool all_bins_close( const std::array<float, kMelBins>& a,
                     const std::array<float, kMelBins>& b, float tol ) noexcept
{
    for ( std::size_t i = 0; i < kMelBins; ++i )
    {
        if ( std::fabs( a[i] - b[i] ) >= tol )
            return false;
    }
    return true;
}

void test_mel_config_and_scales( TestRun& t )
{
    const MelConfig good {};
    CHECK( t, validate_mel_config( good ).ok() );

    MelConfig bad_rate = good;
    bad_rate.sample_rate_hz = 48000u;
    CHECK( t, validate_mel_config( bad_rate ).code() == Errc::Invalid );

    MelConfig bad_freq = good;
    bad_freq.fmin_hz = 4000.0f;
    bad_freq.fmax_hz = 2000.0f;
    CHECK( t, validate_mel_config( bad_freq ).code() == Errc::Invalid );

    MelConfig bad_floor = good;
    bad_floor.log_floor = 0.0f;
    CHECK( t, validate_mel_config( bad_floor ).code() == Errc::Invalid );

    MelConfig bad_pre = good;
    bad_pre.preemphasis = 1.0f;
    CHECK( t, validate_mel_config( bad_pre ).code() == Errc::Invalid );

    const float htk_rt = mel_to_hz( hz_to_mel( 1500.0f, MelScale::Htk ), MelScale::Htk );
    const float slaney_lo = mel_to_hz( hz_to_mel( 500.0f, MelScale::Slaney ), MelScale::Slaney );
    const float slaney_hi = mel_to_hz( hz_to_mel( 3200.0f, MelScale::Slaney ), MelScale::Slaney );
    CHECK( t, std::fabs( htk_rt - 1500.0f ) < 1.0e-2f );
    CHECK( t, std::fabs( slaney_lo - 500.0f ) < 1.0e-2f );
    CHECK( t, std::fabs( slaney_hi - 3200.0f ) < 1.0e-1f );
}

void test_mel_dsp_silence_and_tones( TestRun& t )
{
    MelFrontend mel;
    CHECK( t, mel.filter_weight_count() > 0u );

    const std::array<int16_t, kMelWindowSamples> zeros {};
    std::array<float, kMelBins> out {};
    CHECK( t, mel.compute_window( zeros.data(), out ).ok() );
    const float expected_floor = std::log( kMelDefaultLogFloor );
    CHECK( t, std::fabs( out[0] - expected_floor ) < 1.0e-4f );
    CHECK( t, std::fabs( out[kMelBins - 1u] - expected_floor ) < 1.0e-4f );

    std::array<int16_t, kMelWindowSamples> tone_low {};
    std::array<int16_t, kMelWindowSamples> tone_high {};
    fill_sine( tone_low.data(), kMelWindowSamples, 1000.0, 16000.0 );
    fill_sine( tone_high.data(), kMelWindowSamples, 4000.0, 16000.0 );

    std::array<float, kMelBins> bins_low {};
    std::array<float, kMelBins> bins_high {};
    CHECK( t, mel.compute_window( tone_low.data(), bins_low ).ok() );
    CHECK( t, mel.compute_window( tone_high.data(), bins_high ).ok() );

    const std::size_t peak_low = argmax_bin( bins_low );
    const std::size_t peak_high = argmax_bin( bins_high );
    CHECK( t, peak_low > 15u && peak_low < 45u );
    CHECK( t, peak_high > peak_low + 15u );
    CHECK( t, bins_low[peak_low] > expected_floor + 10.0f );
}

void test_mel_streaming_hops_and_error_paths( TestRun& t )
{
    MelFrontend mel;
    std::array<int16_t, kMelHopSamples * 4u> stream {};
    fill_sine( stream.data(), stream.size(), 1500.0, 12000.0 );

    MelFrame mf {};
    mf.seq = 999u;
    CHECK( t, !mel.push_hop( nullptr, 10, 1, mf ) );
    CHECK( t, mf.seq == 999u );

    CHECK( t, !mel.push_hop( stream.data(), 10, 1, mf ) );
    CHECK( t, !mel.push_hop( stream.data() + kMelHopSamples, 20, 2, mf ) );
    CHECK( t, mel.push_hop( stream.data() + ( 2u * kMelHopSamples ), 30, 3, mf ) );
    CHECK( t, mf.seq == 3u && mf.timestamp_ns == 30 && mel.frames_emitted() == 1u );

    std::array<float, kMelBins> direct {};
    CHECK( t, mel.compute_window( stream.data() + 80u, direct ).ok() );
    CHECK( t, all_bins_close( mf.bins, direct, 1.0e-4f ) );

    CHECK( t, mel.push_hop( stream.data() + ( 3u * kMelHopSamples ), 40, 4, mf ) );
    CHECK( t, mf.seq == 4u && mel.frames_emitted() == 2u );
    CHECK( t, mel.compute_window( stream.data() + 240u, direct ).ok() );
    CHECK( t, all_bins_close( mf.bins, direct, 1.0e-4f ) );

    mel.reset();
    CHECK( t, !mel.push_hop( stream.data(), 50, 5, mf ) );
    CHECK( t, !mel.push_hop( stream.data() + kMelHopSamples, 60, 6, mf ) );
    CHECK( t, mel.push_hop( stream.data() + ( 2u * kMelHopSamples ), 70, 7, mf ) );

    AudioFrame bad_af {};
    bad_af.sample_count = 80u;
    CHECK( t, !mel.push_frame( bad_af, mf ) );

    MelConfig bad_cfg {};
    bad_cfg.sample_rate_hz = 8000u;
    CHECK( t, !mel.configure( bad_cfg ).ok() );
    CHECK( t, mel.config().sample_rate_hz == kMelSampleRateHz );
}

void test_voice_config_and_meminfo_parser( TestRun& t )
{
    VoiceNpuConfig cfg = make_valid_voice_cfg();
    CHECK( t, validate_voice_npu_config( cfg ).ok() );

    cfg.npu_core_mask = rknn_tensor::kCoreMaskAuto;
    CHECK( t, validate_voice_npu_config( cfg ).code() == Errc::Invalid );
    cfg.npu_core_mask = rknn_tensor::kCoreMask0;
    CHECK( t, validate_voice_npu_config( cfg ).code() == Errc::Invalid );
    cfg.npu_core_mask = rknn_tensor::kCoreMask01;
    CHECK( t, validate_voice_npu_config( cfg ).code() == Errc::Invalid );
    cfg.npu_core_mask = rknn_tensor::kCoreMask012;
    CHECK( t, validate_voice_npu_config( cfg ).code() == Errc::Invalid );

    uint64_t kib = 42u;
    const std::string_view sample =
        "MemTotal:        3900000 kB\n"
        "MemFree:          500000 kB\n"
        "MemAvailable:    1536000 kB\n";
    CHECK( t, parse_mem_available_kib( sample, kib ).ok() );
    CHECK( t, kib == 1536000u );

    kib = 77u;
    CHECK( t, parse_mem_available_kib( "MemTotal: 3900000 kB\n", kib ).code() == Errc::Absent );
    CHECK( t, kib == 77u );
    CHECK( t, parse_mem_available_kib( "MemAvailable: 1024 MB\n", kib ).code() == Errc::Invalid );
    CHECK( t, kib == 77u );

    CHECK( t, check_lazy_load_budget( 999u * 1024u, kVoiceLazyLoadMinMemAvailableKiB ).code() == Errc::NoMemory );
    CHECK( t, check_lazy_load_budget( 1000u * 1024u, kVoiceLazyLoadMinMemAvailableKiB ).ok() );
}

void test_voice_stage_lazy_load_and_fail_closed( TestRun& t )
{
    MockVoiceBackend backend {};
    VoiceNpuStage stage;
    const VoiceNpuConfig cfg = make_valid_voice_cfg();
    const VoiceNpuOps ops = make_mock_ops( backend );

    CHECK( t, stage.start( cfg, ops ).ok() );
    CHECK( t, backend.last_core_mask == kVoiceNpuCoreMask );
    CHECK( t, stage.state() == VoiceState::IdleListening );

    const std::array<float, kMelBins> mel_in {};
    std::array<uint8_t, 64u> out_buf {};
    std::size_t out_bytes = 0;
    CHECK( t, stage.run_kws( mel_in.data(), mel_in.size() * sizeof( float ), out_buf.data(), out_buf.size(), out_bytes ).ok() );
    CHECK( t, out_bytes == 16u );

    backend.fake_mem_available_kib = 999u * 1024u;
    const Status asr_denied = stage.run_asr( mel_in.data(), mel_in.size() * sizeof( float ),
                                             out_buf.data(), out_buf.size(), out_bytes );
    CHECK( t, asr_denied.code() == Errc::NoMemory );
    const VoiceNpuStats denied_stats = stage.stats();
    CHECK( t, denied_stats.lazy_load_denials == 1u );
    CHECK( t, denied_stats.kws_loaded && !denied_stats.asr_loaded );
    CHECK( t, denied_stats.state == VoiceState::IdleListening );

    backend.fake_mem_available_kib = 1200u * 1024u;
    CHECK( t, stage.run_asr( mel_in.data(), mel_in.size() * sizeof( float ), out_buf.data(), out_buf.size(), out_bytes ).ok() );
    CHECK( t, stage.stats().asr_loaded && stage.stats().asr_runs == 1u );

    stage.stop();
    CHECK( t, !backend.loaded[0] && !backend.loaded[1] && !backend.loaded[2] );
}

void test_voice_stage_barge_in_abort( TestRun& t )
{
    MockVoiceBackend backend {};
    backend.tts_sleep_ms = 20;
    backend.fake_mem_available_kib = 1500u * 1024u;

    light_ai::platform::EventFd barge_efd;
    CHECK( t, barge_efd.open() );

    VoiceNpuStage stage;
    CHECK( t, stage.start( make_valid_voice_cfg(), make_mock_ops( backend ), nullptr, &barge_efd ).ok() );
    CHECK( t, stage.barge_in_fd() == barge_efd.fd() );

    const std::array<uint8_t, 32u> tokens {};
    std::array<uint8_t, 64u> pcm_out {};
    std::size_t out_bytes = 99u;
    bool aborted = false;

    std::atomic<bool> saw_tts_state { false };
    std::thread barge_thread( [&]() {
        while ( !backend.tts_entered.load( std::memory_order_acquire ) )
            std::this_thread::sleep_for( std::chrono::milliseconds( 1 ) );
        if ( stage.state() == VoiceState::TtsSynthesizing )
        {
            saw_tts_state.store( true, std::memory_order_release );
            stage.request_barge_in();
        }
    } );

    const Status st = stage.run_tts_step( tokens.data(), tokens.size(), pcm_out.data(), pcm_out.size(), out_bytes, aborted );
    barge_thread.join();

    CHECK( t, st.ok() );
    CHECK( t, saw_tts_state.load( std::memory_order_acquire ) );
    CHECK( t, aborted && out_bytes == 0u );
    const VoiceNpuStats st_after = stage.stats();
    CHECK( t, st_after.state == VoiceState::IdleListening );
    CHECK( t, st_after.barge_in_aborts == 1u );
    CHECK( t, st_after.barge_in_last_us > 0u );
    CHECK( t, st_after.barge_in_last_us < static_cast<uint64_t>( kVoiceBargeInHardGateMs ) * 1000u );

    stage.clear_barge_in();
    backend.tts_sleep_ms = 0;
    CHECK( t, stage.run_tts_step( tokens.data(), tokens.size(), pcm_out.data(), pcm_out.size(), out_bytes, aborted ).ok() );
    CHECK( t, !aborted && out_bytes == 16u && stage.stats().tts_chunks == 1u );
    stage.stop();
}

}  // namespace

void test_mel_frontend( TestRun& t )
{
    test_mel_config_and_scales( t );
    test_mel_dsp_silence_and_tones( t );
    test_mel_streaming_hops_and_error_paths( t );
    test_voice_config_and_meminfo_parser( t );
    test_voice_stage_lazy_load_and_fail_closed( t );
    test_voice_stage_barge_in_abort( t );
}
