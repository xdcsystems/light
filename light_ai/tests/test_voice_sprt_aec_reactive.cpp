// SPDX-License-Identifier: MIT
// tests/test_voice_sprt_aec_reactive.cpp
// PR-W7-04c unit tests: SPRT FA CI calibration (Risk #30a), dual 10ms/160ms SPRT cadence
// + strict dt=0.5ms guard (Risk #30b/c), SpeexAec double-talk protection & debounced ERLE
// reset (Risk #30e), reactive SpeakRespond invariance + is_self_voice STDP guard, and
// CORE_2 PiMutex Vocos priority + barge-in preemption (< 200 ms).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "audio/ec_index_calib_sprt.hpp"
#include "audio/speex_aec.hpp"
#include "audio/voice_latent_bank.hpp"
#include "audio/voice_npu_stage.hpp"
#include "check.hpp"
#include "core/crc32c.hpp"
#include "suites.hpp"

namespace
{

using light_ai::audio::AecErleMonitorConfig;
using light_ai::audio::AecErleStats;
using light_ai::audio::EcIndexConfig;
using light_ai::audio::EcIndexTable;
using light_ai::audio::LatentBankHeader;
using light_ai::audio::LatentBankStats;
using light_ai::audio::LatentGateReason;
using light_ai::audio::LatentSlotMeta;
using light_ai::audio::LatentSlotPlasticity;
using light_ai::audio::LatentSteerDecision;
using light_ai::audio::LatentSteerRequest;
using light_ai::audio::SdrCode;
using light_ai::audio::SpeexAec;
using light_ai::audio::SpeexAecOps;
using light_ai::audio::SprtCadenceMode;
using light_ai::audio::SprtConfig;
using light_ai::audio::SprtEvalReport;
using light_ai::audio::VoiceLatentBank;
using light_ai::audio::VoiceModelSlot;
using light_ai::audio::VoiceNpuConfig;
using light_ai::audio::VoiceNpuOps;
using light_ai::audio::VoiceNpuStage;
using light_ai::audio::VoiceNpuStats;
using light_ai::audio::VoiceState;
using light_ai::audio::WilsonCi;
using light_ai::audio::compute_erle_db;
using light_ai::audio::compute_wilson_95_ci;
using light_ai::audio::configure_sprt_cadence;
using light_ai::audio::evaluate_sprt_asn_and_fa;
using light_ai::audio::kBiocoreRequiredDtMs;
using light_ai::audio::kLatentBankEndianMarker;
using light_ai::audio::kLatentBankFormatVersion;
using light_ai::audio::kLatentBankMagic;
using light_ai::audio::kLatentBankMinSlots;
using light_ai::audio::kLatentFlagHasPlasticity;
using light_ai::audio::kLatentMaxFramesPerSlot;
using light_ai::audio::kLatentMelBins;
using light_ai::audio::kSlotDirectiveSpeakInitiate;
using light_ai::audio::kSlotDirectiveSpeakRespond;
using light_ai::audio::kSlotFlagActive;
using light_ai::audio::kSpeexAecFrameSamples;
using light_ai::audio::kSpeexAecMinFilterLen;
using light_ai::audio::kSpeexAecSampleRateHz;
using light_ai::audio::kSpeexEchoSetSamplingRate;
using light_ai::audio::kSprtAlpha;
using light_ai::audio::kSprtP95MaxWindows;
using light_ai::audio::kSprtWindowMs;
using light_ai::audio::kSprtZipformerChunkMs;
using light_ai::audio::kSprtZipformerP95MaxWindows;
using light_ai::audio::kVoiceLazyLoadMinMemAvailableKiB;
using light_ai::audio::sprt_cadence_window_ms;
using light_ai::audio::synthesize_intent_sdr;
using light_ai::audio::validate_biocore_dt_ms_strict;

struct MockAecState
{
    double atten = 0.1;
    uint32_t destroy_calls = 0u;
    uint32_t reset_calls = 0u;
    uint32_t cancel_calls = 0u;
    int ctl_rate = 0;
};

struct MockAecCtx
{
    MockAecState* state = nullptr;
};

void* mock_aec_init( const void* const ctx, const int frame_size, const int filter_length )
{
    if ( ctx == nullptr || frame_size <= 0 || filter_length <= 0 )
    {
        return nullptr;
    }
    const auto* const c = static_cast<const MockAecCtx*>( ctx );
    return c->state;
}

void mock_aec_destroy( const void* const ctx, void* const state )
{
    const auto* const c = static_cast<const MockAecCtx*>( ctx );
    auto* const st = static_cast<MockAecState*>( state );
    if ( c != nullptr && st != nullptr && st == c->state )
    {
        ++st->destroy_calls;
    }
}

void mock_aec_reset( const void* const ctx, void* const state )
{
    const auto* const c = static_cast<const MockAecCtx*>( ctx );
    auto* const st = static_cast<MockAecState*>( state );
    if ( c != nullptr && st != nullptr && st == c->state )
    {
        ++st->reset_calls;
    }
}

void mock_aec_cancel( const void* const ctx,
                      void* const state,
                      const int16_t* const rec,
                      const int16_t* const play,
                      int16_t* const out )
{
    const auto* const c = static_cast<const MockAecCtx*>( ctx );
    auto* const st = static_cast<MockAecState*>( state );
    if ( c == nullptr || st == nullptr || st != c->state || rec == nullptr || play == nullptr || out == nullptr )
    {
        return;
    }
    ++st->cancel_calls;
    for ( uint32_t i = 0u; i < kSpeexAecFrameSamples; ++i )
    {
        const double scaled = static_cast<double>( rec[i] ) * st->atten;
        out[i] = static_cast<int16_t>( std::clamp( scaled, -32767.0, 32767.0 ) );
    }
}

int mock_aec_ctl( const void* const ctx, void* const state, const int request, void* const ptr )
{
    const auto* const c = static_cast<const MockAecCtx*>( ctx );
    auto* const st = static_cast<MockAecState*>( state );
    if ( c == nullptr || st == nullptr || st != c->state )
    {
        return -1;
    }
    if ( request == kSpeexEchoSetSamplingRate && ptr != nullptr )
    {
        auto* const rate_ptr = static_cast<int*>( ptr );
        st->ctl_rate = *rate_ptr;
        *rate_ptr = st->ctl_rate;
        return 0;
    }
    return -1;
}

std::vector<uint8_t> build_minimal_latent_bank( const uint32_t slot_count, const uint16_t frames_per_slot )
{
    const uint64_t total_frames = static_cast<uint64_t>( slot_count ) * frames_per_slot;
    const std::size_t meta_bytes = static_cast<std::size_t>( slot_count ) * sizeof( LatentSlotMeta );
    const std::size_t mel_elems = static_cast<std::size_t>( total_frames ) * kLatentMelBins;
    const std::size_t mel_bytes = mel_elems * sizeof( uint16_t );
    const std::size_t plast_bytes = static_cast<std::size_t>( slot_count ) * sizeof( LatentSlotPlasticity );

    std::vector<uint8_t> buf( sizeof( LatentBankHeader ) + meta_bytes + mel_bytes + plast_bytes, 0u );
    std::size_t off = sizeof( LatentBankHeader );
    for ( uint32_t i = 0u; i < slot_count; ++i )
    {
        LatentSlotMeta m {};
        m.topic_hash = 0ULL;
        m.slot_id = i;
        m.mel_offset_frames = i * frames_per_slot;
        m.base_score = 0.5f;
        m.energy_norm = 1.0f;
        m.frame_count = frames_per_slot;
        m.base_gain_q15 = 32767u;
        m.tone_tag = static_cast<uint8_t>( i % 5u );
        m.scene_tag = static_cast<uint8_t>( i % 4u );
        m.directive_mask = static_cast<uint8_t>( kSlotDirectiveSpeakRespond | kSlotDirectiveSpeakInitiate );
        m.flags = kSlotFlagActive;
        std::memcpy( buf.data() + off, &m, sizeof( LatentSlotMeta ) );
        off += sizeof( LatentSlotMeta );
    }
    for ( std::size_t e = 0u; e < mel_elems; ++e )
    {
        const uint16_t fp16_one = 0x3C00u;
        std::memcpy( buf.data() + off, &fp16_one, sizeof( uint16_t ) );
        off += sizeof( uint16_t );
    }

    LatentBankHeader hdr {};
    hdr.magic = kLatentBankMagic;
    hdr.version = kLatentBankFormatVersion;
    hdr.endian_marker = kLatentBankEndianMarker;
    hdr.slot_count = slot_count;
    hdr.mel_bins = kLatentMelBins;
    hdr.max_frames = kLatentMaxFramesPerSlot;
    hdr.flags = kLatentFlagHasPlasticity;
    hdr.total_mel_frames = total_frames;
    hdr.crc32c_payload =
        core::crc32c( buf.data() + sizeof( LatentBankHeader ), buf.size() - sizeof( LatentBankHeader ) );
    hdr.crc32c_header = core::crc32c( &hdr, offsetof( LatentBankHeader, crc32c_header ) );
    std::memcpy( buf.data(), &hdr, sizeof( LatentBankHeader ) );
    return buf;
}

LatentSteerRequest make_steer_req( const uint64_t now_ns,
                                   const uint32_t gen_id,
                                   const ipc::ActionDirective dir,
                                   const uint8_t proactive_allowed )
{
    LatentSteerRequest req {};
    req.directive.ts_mono_ns = now_ns;
    req.directive.gen_id = gen_id;
    req.directive.directive = static_cast<uint8_t>( dir );
    req.directive.tone_tag = 1u;
    req.directive.scene_tag = 1u;
    req.directive.proactive_allowed = proactive_allowed;
    req.bio_phase = ipc::BioPhase::Awake;
    req.bg_directive = core::BgActionDirective::kNone;
    req.bg_channel_margin = 0.25f;
    req.now_ns = now_ns;
    return req;
}

struct MockVoiceNpuCtx
{
    uint32_t load_calls = 0u;
    uint32_t unload_calls = 0u;
    uint32_t kws_calls = 0u;
    uint32_t asr_calls = 0u;
    uint32_t tts_calls = 0u;
    VoiceModelSlot last_slot = VoiceModelSlot::Kws;
    bool last_require_dma32 = false;
    uint64_t mem_kib = kVoiceLazyLoadMinMemAvailableKiB + 256u * 1024u;
};

Status mock_npu_load( void* const ctx,
                      const VoiceModelSlot slot,
                      const char* const path,
                      const unsigned core_mask,
                      const int input_slots,
                      const bool require_dma32 ) noexcept
{
    auto* const m = static_cast<MockVoiceNpuCtx*>( ctx );
    if ( m == nullptr || path == nullptr || path[0] == '\0' || core_mask == 0u || input_slots <= 0 )
    {
        return make_status( Errc::Invalid, "mock_npu_load: invalid args" );
    }
    m->last_slot = slot;
    m->last_require_dma32 = require_dma32;
    ++m->load_calls;
    return {};
}

void mock_npu_unload( void* const ctx, const VoiceModelSlot slot ) noexcept
{
    auto* const m = static_cast<MockVoiceNpuCtx*>( ctx );
    if ( m != nullptr )
    {
        m->last_slot = slot;
        ++m->unload_calls;
    }
}

Status mock_npu_infer( void* const ctx,
                       const VoiceModelSlot slot,
                       const int in_slot,
                       const void* const in_data,
                       const std::size_t in_bytes,
                       void* const out_data,
                       const std::size_t out_cap,
                       std::size_t& out_bytes ) noexcept
{
    auto* const m = static_cast<MockVoiceNpuCtx*>( ctx );
    if ( m == nullptr || in_slot < 0 || in_data == nullptr || in_bytes == 0u || out_data == nullptr )
    {
        return make_status( Errc::Invalid, "mock_npu_infer: invalid args" );
    }
    if ( slot == VoiceModelSlot::Kws )
    {
        ++m->kws_calls;
    }
    if ( slot == VoiceModelSlot::Asr )
    {
        ++m->asr_calls;
    }
    if ( slot == VoiceModelSlot::Tts )
    {
        ++m->tts_calls;
    }
    const std::size_t n = std::min<std::size_t>( out_cap, 16u );
    std::memset( out_data, 0x2A, n );
    out_bytes = n;
    return {};
}

Status mock_npu_mem( const void* const ctx, uint64_t& out_kib ) noexcept
{
    const auto* const m = static_cast<const MockVoiceNpuCtx*>( ctx );
    out_kib = m->mem_kib;
    return {};
}

void check_sprt_ci_and_cadence_and_dt( TestRun& t )
{
    const WilsonCi ci_zero = compute_wilson_95_ci( 0u, 10000u );
    const WilsonCi ci_ok = compute_wilson_95_ci( 80u, 10000u );
    const WilsonCi ci_fail = compute_wilson_95_ci( 120u, 10000u );
    CHECK( t, ci_zero.upper <= kSprtAlpha );
    CHECK( t, ci_ok.upper <= kSprtAlpha );
    CHECK( t, ci_fail.upper > kSprtAlpha );

    // Risk #30a: evaluate_sprt_asn_and_fa passes using fa_ci.upper <= cfg.alpha on n=10000
    EcIndexTable idx;
    EcIndexConfig icfg {};
    icfg.num_intents = 4u;
    CHECK( t, idx.configure( icfg ).ok() );
    std::vector<SdrCode> sdrs;
    std::vector<uint32_t> labels;
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for ( uint32_t intent = 0u; intent < icfg.num_intents; ++intent )
    {
        for ( uint32_t k = 0u; k < 50u; ++k )
        {
            sdrs.push_back( synthesize_intent_sdr( intent, icfg.num_intents, k % 7u, 0.05, rng ) );
            labels.push_back( intent );
        }
    }
    CHECK( t, idx.train_out_lists( sdrs.data(), labels.data(), sdrs.size(), 42u ).ok() );
    idx.quantize_int8();

    const SprtConfig scfg {};
    SprtEvalReport rep {};
    CHECK( t, evaluate_sprt_asn_and_fa( idx, scfg, 20u, 10000u, 0.15, 777u, rep ).ok() );
    CHECK( t, rep.fa_ci.upper <= scfg.alpha );
    CHECK( t, rep.pass );

    // Risk #30b/c: dual 10 ms cortical SDR vs 160 ms Zipformer chunk cadence
    CHECK_EQ( t, sprt_cadence_window_ms( SprtCadenceMode::CorticalSdr10Ms ), kSprtWindowMs );
    CHECK_EQ( t, sprt_cadence_window_ms( SprtCadenceMode::ZipformerChunk160Ms ), kSprtZipformerChunkMs );
    CHECK_EQ( t, sprt_cadence_window_ms( static_cast<SprtCadenceMode>( 99u ) ), 0u );

    SprtConfig c10 {};
    CHECK( t, configure_sprt_cadence( SprtCadenceMode::CorticalSdr10Ms, c10 ).ok() );
    CHECK_EQ( t, c10.window_ms, kSprtWindowMs );
    CHECK_EQ( t, c10.max_windows_p95, kSprtP95MaxWindows );

    SprtConfig c160 {};
    CHECK( t, configure_sprt_cadence( SprtCadenceMode::ZipformerChunk160Ms, c160 ).ok() );
    CHECK_EQ( t, c160.window_ms, kSprtZipformerChunkMs );
    CHECK_EQ( t, c160.max_windows_p95, kSprtZipformerP95MaxWindows );

    // Fail-closed on invalid mode with zero mutation of out_cfg
    CHECK_EQ( t, configure_sprt_cadence( static_cast<SprtCadenceMode>( 42u ), c160 ).code(), Errc::Invalid );
    CHECK_EQ( t, c160.window_ms, kSprtZipformerChunkMs );

    // Strict dt = 0.5 ms guard (forbids Plan B dt = 1.0 ms violating AC-05-N1)
    CHECK( t, validate_biocore_dt_ms_strict( kBiocoreRequiredDtMs ).ok() );
    CHECK_EQ( t, validate_biocore_dt_ms_strict( 1.0 ).code(), Errc::Invalid );
    CHECK_EQ( t, validate_biocore_dt_ms_strict( 0.0 ).code(), Errc::Invalid );
    CHECK_EQ( t, validate_biocore_dt_ms_strict( -0.5 ).code(), Errc::Invalid );
    CHECK_EQ( t, validate_biocore_dt_ms_strict( std::numeric_limits<double>::quiet_NaN() ).code(), Errc::Invalid );
}

void check_speex_aec_double_talk_and_erle_reset( TestRun& t )
{
    MockAecState mock_st {};
    const MockAecCtx mock_ctx { &mock_st };
    SpeexAecOps ops {};
    ops.ctx = &mock_ctx;
    ops.state_init = &mock_aec_init;
    ops.state_destroy = &mock_aec_destroy;
    ops.state_reset = &mock_aec_reset;
    ops.cancellation = &mock_aec_cancel;
    ops.ctl = &mock_aec_ctl;

    SpeexAec aec;
    CHECK( t, aec.init( kSpeexAecFrameSamples, kSpeexAecMinFilterLen, kSpeexAecSampleRateHz, ops ).ok() );

    std::array<int16_t, kSpeexAecFrameSamples> mic {};
    std::array<int16_t, kSpeexAecFrameSamples> ref {};
    std::array<int16_t, kSpeexAecFrameSamples> clean {};
    std::fill( ref.begin(), ref.end(), static_cast<int16_t>( 4000 ) );
    std::fill( mic.begin(), mic.end(), static_cast<int16_t>( 4000 ) );

    AecErleMonitorConfig cfg {};
    cfg.min_erle_db = 6.0f;
    cfg.debounce_frames = 15u;
    cfg.min_ref_rms = 250.0f;
    cfg.double_talk_ratio_max = 1.5f;

    AecErleStats st {};
    // 0. Cold start (not yet converged): low ERLE for 50 frames must NEVER trigger reset
    mock_st.atten = 0.95;
    for ( uint32_t f = 0u; f < 50u; ++f )
    {
        CHECK( t, aec.cancel_monitored( mic.data(), ref.data(), clean.data(), mic.size(), cfg, st ).ok() );
        CHECK( t, !st.converged );
        CHECK_EQ( t, st.collapsed_streak, 0u );
        CHECK( t, !st.reset_triggered );
    }
    CHECK_EQ( t, mock_st.reset_calls, 0u );

    // 1. Healthy cancellation (~20 dB ERLE): converges after 20 frames, 0 resets
    mock_st.atten = 0.1;
    for ( uint32_t f = 0u; f < 20u; ++f )
    {
        CHECK( t, aec.cancel_monitored( mic.data(), ref.data(), clean.data(), mic.size(), cfg, st ).ok() );
        CHECK( t, st.last_erle_db > 15.0f );
        CHECK_EQ( t, st.collapsed_streak, 0u );
        CHECK( t, !st.reset_triggered );
    }
    CHECK_EQ( t, mock_st.reset_calls, 0u );

    // 2. Double-talk burst (mic_rms > 1.5 * ref_rms) for 30 frames: must NOT trigger false reset
    std::fill( mic.begin(), mic.end(), static_cast<int16_t>( 12000 ) );
    mock_st.atten = 0.95;
    for ( uint32_t f = 0u; f < 30u; ++f )
    {
        CHECK( t, aec.cancel_monitored( mic.data(), ref.data(), clean.data(), mic.size(), cfg, st ).ok() );
        CHECK( t, !st.reset_triggered );
    }
    CHECK_EQ( t, st.double_talk_frames, 30u );
    CHECK_EQ( t, st.collapsed_streak, 0u );
    CHECK_EQ( t, mock_st.reset_calls, 0u );

    // 3. Sustained ERLE collapse (simulating +-100 ppm clock drift): triggers debounced reset at frame 15
    std::fill( mic.begin(), mic.end(), static_cast<int16_t>( 4000 ) );
    mock_st.atten = 0.9;  // ~0.9 dB ERLE < 6 dB
    for ( uint32_t f = 0u; f < 14u; ++f )
    {
        CHECK( t, aec.cancel_monitored( mic.data(), ref.data(), clean.data(), mic.size(), cfg, st ).ok() );
        CHECK_EQ( t, st.collapsed_streak, f + 1u );
        CHECK( t, !st.reset_triggered );
    }
    CHECK( t, aec.cancel_monitored( mic.data(), ref.data(), clean.data(), mic.size(), cfg, st ).ok() );
    CHECK( t, st.reset_triggered );
    CHECK_EQ( t, st.collapsed_streak, 0u );
    CHECK_EQ( t, st.reset_count, 1u );
    CHECK_EQ( t, mock_st.reset_calls, 1u );

    // 4. Invalid monitor config fails closed with zero mutation of clean and out_stats
    std::fill( clean.begin(), clean.end(), static_cast<int16_t>( 777 ) );
    AecErleMonitorConfig bad_cfg = cfg;
    bad_cfg.debounce_frames = 0u;
    const AecErleStats before = st;
    CHECK_EQ( t, aec.cancel_monitored( mic.data(), ref.data(), clean.data(), mic.size(), bad_cfg, st ).code(),
              Errc::Invalid );
    CHECK_EQ( t, clean[0], static_cast<int16_t>( 777 ) );
    CHECK_EQ( t, st.reset_count, before.reset_count );
}

void check_reactive_respond_and_self_voice_stdp_block( TestRun& t )
{
    const std::vector<uint8_t> bytes = build_minimal_latent_bank( kLatentBankMinSlots, 4u );
    VoiceLatentBank bank;
    CHECK( t, bank.load_from_memory( bytes.data(), bytes.size() ).ok() );

    const uint64_t t0 = 50000000000ULL;
    // Apply 3 negative rewards (non-self-voice) to trigger GlobalCooldown
    for ( uint32_t k = 0u; k < 3u; ++k )
    {
        const ipc::EventSocialReward neg { t0 + k, 100ULL + k, -16384, 0u };
        CHECK( t, bank.apply_social_reward_checked( neg, 1u, false ).ok() );
    }
    LatentSlotPlasticity p_before {};
    CHECK( t, bank.slot_plasticity( 1u, p_before ).ok() );
    const LatentBankStats st_before = bank.stats();
    CHECK( t, st_before.global_cooldown_until_ns > t0 );

    // Corollary Discharge guard: is_self_voice=true must NEVER mutate plasticity or cooldown
    const ipc::EventSocialReward self_neg { t0 + 1000u, 999ULL, -16384, 0u };
    CHECK( t, bank.apply_social_reward_checked( self_neg, 1u, true ).ok() );
    LatentSlotPlasticity p_after {};
    CHECK( t, bank.slot_plasticity( 1u, p_after ).ok() );
    const LatentBankStats st_after = bank.stats();
    CHECK_EQ( t, p_after.weight_q16, p_before.weight_q16 );
    CHECK_EQ( t, p_after.neg_reward_count, p_before.neg_reward_count );
    CHECK_EQ( t, p_after.last_episode_id, p_before.last_episode_id );
    CHECK_EQ( t, st_after.consecutive_neg_rewards, st_before.consecutive_neg_rewards );
    CHECK_EQ( t, st_after.stdp_blocked_self_voice, 1u );

    // During GlobalCooldown + kQuietWatch: SpeakInitiate is blocked, SpeakRespond is ALLOWED
    LatentSteerDecision dec {};
    LatentSteerRequest req_init =
        make_steer_req( t0 + 2000u, 1u, ipc::ActionDirective::SpeakInitiate, 1u );
    req_init.bg_directive = core::BgActionDirective::kQuietWatch;
    CHECK_EQ( t, bank.steer_and_begin( req_init, dec ).code(), Errc::Busy );
    CHECK_EQ( t, dec.reason, LatentGateReason::GlobalCooldown );

    LatentSteerRequest req_resp =
        make_steer_req( t0 + 2000u, 2u, ipc::ActionDirective::SpeakRespond, 0u );
    req_resp.bg_directive = core::BgActionDirective::kQuietWatch;
    CHECK( t, bank.steer_and_begin( req_resp, dec ).ok() );
    CHECK_EQ( t, dec.reason, LatentGateReason::Allowed );
}

void check_core2_vocos_priority_and_barge_in( TestRun& t )
{
    MockVoiceNpuCtx mctx {};
    VoiceNpuOps ops {};
    ops.ctx = &mctx;
    ops.load = &mock_npu_load;
    ops.unload = &mock_npu_unload;
    ops.infer = &mock_npu_infer;
    ops.read_mem_available_kib = &mock_npu_mem;

    VoiceNpuConfig cfg {};
    cfg.kws_model_path = "/models/kws.rknn";
    cfg.asr_model_path = "/models/asr.rknn";
    cfg.tts_model_path = "/models/tts.rknn";
    cfg.vocos_priority_enabled = true;

    VoiceNpuStage stage;
    CHECK( t, stage.start( cfg, ops ).ok() );

    const std::array<uint8_t, 32> in_buf {};
    std::array<uint8_t, 32> out_buf {};
    std::size_t out_bytes = 999u;
    bool aborted = false;

    // Activate Vocos priority: ASR defers lock-free with Errc::Busy, KWS & TTS still run
    stage.set_vocos_priority_active( true );
    CHECK( t, stage.vocos_priority_active() );
    CHECK_EQ( t, stage.run_asr( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes ).code(),
              Errc::Busy );
    CHECK_EQ( t, out_bytes, 999u );
    CHECK( t, stage.run_kws( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes ).ok() );
    CHECK( t, stage.run_tts_step( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes, aborted ).ok() );
    CHECK( t, !aborted );

    const VoiceNpuStats s1 = stage.stats();
    CHECK_EQ( t, s1.deferred_by_vocos_priority, 1u );
    CHECK_EQ( t, s1.asr_runs, 0u );
    CHECK_EQ( t, s1.kws_runs, 1u );
    CHECK_EQ( t, s1.tts_chunks, 1u );

    // Barge-in preempts TTS < 200 ms AND unblocks ASR immediately
    stage.request_barge_in();
    CHECK( t, stage.run_tts_step( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes, aborted ).ok() );
    CHECK( t, aborted );
    CHECK_EQ( t, out_bytes, 0u );
    CHECK_EQ( t, stage.state(), VoiceState::IdleListening );
    CHECK( t, stage.run_asr( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes ).ok() );

    const VoiceNpuStats s2 = stage.stats();
    CHECK_EQ( t, s2.barge_in_aborts, 1u );
    CHECK( t, s2.barge_in_last_us < 200000u );
    CHECK_EQ( t, s2.asr_runs, 1u );

    stage.stop();
}

void check_compute_erle_db_and_system_aec( TestRun& t )
{
    std::array<int16_t, kSpeexAecFrameSamples> mic {};
    std::array<int16_t, kSpeexAecFrameSamples> clean {};
    mic.fill( 10000 );
    clean.fill( 1000 );

    float erle_db = -99.0f;
    CHECK( t, compute_erle_db( mic.data(), clean.data(), mic.size(), erle_db ) );
    CHECK( t, std::fabs( erle_db - 20.0f ) < 0.05f );

    // Fail-closed contracts: invalid args or zero energy must not mutate out_erle_db.
    float sentinel = 7.25f;
    CHECK( t, !compute_erle_db( nullptr, clean.data(), mic.size(), sentinel ) );
    CHECK( t, !compute_erle_db( mic.data(), nullptr, mic.size(), sentinel ) );
    CHECK( t, !compute_erle_db( mic.data(), clean.data(), 0u, sentinel ) );
    const std::array<int16_t, kSpeexAecFrameSamples> zeros {};
    CHECK( t, !compute_erle_db( zeros.data(), clean.data(), zeros.size(), sentinel ) );
    CHECK( t, !compute_erle_db( mic.data(), zeros.data(), mic.size(), sentinel ) );
    CHECK( t, std::fabs( sentinel - 7.25f ) < 1e-6f );

    // Runtime-gated real libspeexdsp.so.1 echo convergence check (runs on CoolPi RK3588).
    SpeexAec sys_aec {};
    const Status sys_st = sys_aec.init_system( kSpeexAecFrameSamples, 1600u, kSpeexAecSampleRateHz );
#if !defined( __aarch64__ )
    if ( sys_st.code() == Errc::Absent )
    {
        CHECK( t, !sys_aec.initialized() );
        return;
    }
#endif
    CHECK( t, sys_st.ok() );
    if ( !sys_st.ok() )
    {
        return;
    }

    // Synthetic delayed FIR echo (20 ms delay = 320 samples, 0.7 gain, pseudo-random far-end).
    constexpr std::size_t delay_samples = 320u;
    std::array<int16_t, delay_samples> hist {};
    std::array<int16_t, kSpeexAecFrameSamples> far_blk {};
    std::array<int16_t, kSpeexAecFrameSamples> mic_blk {};
    std::array<int16_t, kSpeexAecFrameSamples> out_blk {};
    uint32_t rng = 0x13579BDFu;
    double sum_erle = 0.0;
    uint32_t erle_cnt = 0u;
    for ( uint32_t f = 0u; f < 180u; ++f )
    {
        for ( std::size_t i = 0u; i < kSpeexAecFrameSamples; ++i )
        {
            rng = rng * 1664525u + 1013904223u;
            const auto sample = static_cast<int16_t>( static_cast<int32_t>( ( rng >> 16u ) & 0x7FFFu ) - 16384 );
            far_blk[i] = sample;
            const std::size_t idx = ( static_cast<std::size_t>( f ) * kSpeexAecFrameSamples + i ) % delay_samples;
            const int16_t delayed = hist[idx];
            hist[idx] = sample;
            mic_blk[i] = static_cast<int16_t>( ( static_cast<int32_t>( delayed ) * 7 ) / 10 );
        }
        CHECK( t, sys_aec.cancel( mic_blk.data(), far_blk.data(), out_blk.data(), kSpeexAecFrameSamples ).ok() );
        float frame_erle = 0.0f;
        if ( f >= 140u && compute_erle_db( mic_blk.data(), out_blk.data(), kSpeexAecFrameSamples, frame_erle ) )
        {
            sum_erle += static_cast<double>( frame_erle );
            ++erle_cnt;
        }
    }
    CHECK( t, erle_cnt > 0u );
    if ( erle_cnt > 0u )
    {
        CHECK( t, ( sum_erle / static_cast<double>( erle_cnt ) ) >= 12.0 );
    }
    sys_aec.shutdown();
}

}  // namespace

void test_voice_sprt_aec_reactive( TestRun& t )
{
    check_sprt_ci_and_cadence_and_dt( t );
    check_speex_aec_double_talk_and_erle_reset( t );
    check_reactive_respond_and_self_voice_stdp_block( t );
    check_core2_vocos_priority_and_barge_in( t );
    check_compute_erle_db_and_system_aec( t );
}
