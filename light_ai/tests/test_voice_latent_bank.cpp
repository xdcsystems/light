// SPDX-License-Identifier: MIT
// tests/test_voice_latent_bank.cpp
// Exhaustive unit tests for PR-W4-04 Producer A VoiceLatentBank:
// binary CRC32C roundtrip & corruption rejection, fp16 NaN/Inf rejection,
// deterministic steering, anti-leakage gate, negative training & hysteresis,
// quarantine/reset, 64-bit episode dedup, and zero-mutation VocosIstft hop synthesis.

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "audio/vocos_istft.hpp"
#include "audio/voice_daemon_config.hpp"
#include "audio/voice_daemon_helpers.hpp"
#include "audio/voice_latent_bank.hpp"
#include "check.hpp"
#include "core/crc32c.hpp"
#include "core/fp16.hpp"
#include "core/log.hpp"
#include "suites.hpp"
#include "sys/core_ipc_shm.hpp"

namespace
{

using light_ai::audio::kLatentBankEndianMarker;
using light_ai::audio::kLatentBankFormatVersion;
using light_ai::audio::kLatentBankMagic;
using light_ai::audio::kLatentBankMinSlots;
using light_ai::audio::kLatentFlagHasPlasticity;
using light_ai::audio::kLatentMaxFramesPerSlot;
using light_ai::audio::kLatentMelBins;
using light_ai::audio::kLatentMinWeightQ16;
using light_ai::audio::kSlotDirectiveSpeakInitiate;
using light_ai::audio::kSlotDirectiveSpeakRespond;
using light_ai::audio::kSlotFlagActive;
using light_ai::audio::kVocosFreqBins;
using light_ai::audio::kVocosHopSize;
using light_ai::audio::LatentBankHeader;
using light_ai::audio::LatentBankStats;
using light_ai::audio::LatentGateReason;
using light_ai::audio::LatentSlotMeta;
using light_ai::audio::LatentSlotPlasticity;
using light_ai::audio::LatentSteerDecision;
using light_ai::audio::LatentSteerRequest;
using light_ai::audio::VocosIstft;
using light_ai::audio::VoiceLatentBank;

constexpr uint16_t kFp16Zero = 0x0000u;
constexpr uint16_t kFp16One = 0x3C00u;
constexpr uint16_t kFp16Half = 0x3800u;
constexpr uint16_t kFp16NegOne = 0xBC00u;
constexpr uint16_t kFp16QuietNan = 0x7E00u;
constexpr uint16_t kFp16SigNan = 0x7C01u;
constexpr uint16_t kFp16PosInf = 0x7C00u;
constexpr uint16_t kFp16NegInf = 0xFC00u;

std::vector<uint8_t> build_valid_bank_bytes( const uint32_t slot_count,
                                             const uint16_t frames_per_slot,
                                             const bool include_plasticity )
{
    const uint64_t total_frames = static_cast<uint64_t>( slot_count ) * frames_per_slot;
    const std::size_t meta_bytes = static_cast<std::size_t>( slot_count ) * sizeof( LatentSlotMeta );
    const std::size_t mel_elems = static_cast<std::size_t>( total_frames ) * kLatentMelBins;
    const std::size_t mel_bytes = mel_elems * sizeof( uint16_t );
    const std::size_t plast_bytes =
        include_plasticity ? ( static_cast<std::size_t>( slot_count ) * sizeof( LatentSlotPlasticity ) ) : 0u;
    std::vector<uint8_t> buf( sizeof( LatentBankHeader ) + meta_bytes + mel_bytes + plast_bytes, 0u );

    std::size_t cursor = sizeof( LatentBankHeader );
    for ( uint32_t i = 0u; i < slot_count; ++i )
    {
        LatentSlotMeta m {};
        m.topic_hash = ( i == 3u ) ? 0xABCDEF0123456789ULL : 0ULL;
        m.slot_id = i;
        m.mel_offset_frames = i * frames_per_slot;
        m.base_score = 0.1f + ( 0.01f * static_cast<float>( i % 5u ) );
        m.energy_norm = 0.5f;
        m.frame_count = frames_per_slot;
        m.base_gain_q15 = 32767u;
        m.tone_tag = static_cast<uint8_t>( i % 5u );
        m.scene_tag = static_cast<uint8_t>( i % 4u );
        m.directive_mask = static_cast<uint8_t>( kSlotDirectiveSpeakRespond | kSlotDirectiveSpeakInitiate );
        m.flags = kSlotFlagActive;
        std::memcpy( buf.data() + cursor, &m, sizeof( LatentSlotMeta ) );
        cursor += sizeof( LatentSlotMeta );
    }

    std::vector<uint16_t> mels( mel_elems, kFp16Half );
    for ( uint32_t s = 0u; s < slot_count; ++s )
    {
        const std::size_t base = static_cast<std::size_t>( s ) * frames_per_slot * kLatentMelBins;
        mels[base] = ( ( s % 2u ) == 0u ) ? kFp16One : kFp16NegOne;
    }
    std::memcpy( buf.data() + cursor, mels.data(), mel_bytes );
    cursor += mel_bytes;

    if ( include_plasticity )
    {
        for ( uint32_t i = 0u; i < slot_count; ++i )
        {
            LatentSlotPlasticity p {};
            std::memcpy( buf.data() + cursor, &p, sizeof( LatentSlotPlasticity ) );
            cursor += sizeof( LatentSlotPlasticity );
        }
    }

    LatentBankHeader hdr {};
    hdr.magic = kLatentBankMagic;
    hdr.version = kLatentBankFormatVersion;
    hdr.endian_marker = kLatentBankEndianMarker;
    hdr.slot_count = slot_count;
    hdr.mel_bins = kLatentMelBins;
    hdr.max_frames = kLatentMaxFramesPerSlot;
    hdr.flags = include_plasticity ? kLatentFlagHasPlasticity : 0u;
    hdr.total_mel_frames = total_frames;
    hdr.created_epoch_s = 1700000000ULL;
    hdr.crc32c_payload = core::crc32c( buf.data() + sizeof( LatentBankHeader ), buf.size() - sizeof( LatentBankHeader ) );
    hdr.crc32c_header = core::crc32c( &hdr, offsetof( LatentBankHeader, crc32c_header ) );
    std::memcpy( buf.data(), &hdr, sizeof( LatentBankHeader ) );
    return buf;
}

LatentSteerRequest make_valid_request( const uint64_t now_ns,
                                       const uint32_t gen_id,
                                       const ipc::ActionDirective dir,
                                       const uint8_t tone_tag,
                                       const uint8_t scene_tag,
                                       const uint8_t proactive_allowed,
                                       const uint64_t topic_hash ) noexcept
{
    LatentSteerRequest req {};
    req.directive.ts_mono_ns = now_ns;
    req.directive.gen_id = gen_id;
    req.directive.directive = static_cast<uint8_t>( dir );
    req.directive.tone_tag = tone_tag;
    req.directive.scene_tag = scene_tag;
    req.directive.proactive_allowed = proactive_allowed;
    req.directive.topic_hash_hint = topic_hash;
    req.bio_phase = ipc::BioPhase::Awake;
    req.bg_directive = core::BgActionDirective::kChannel1;
    req.bg_channel_margin = 0.2f;
    req.now_ns = now_ns;
    return req;
}

Status mock_vocos_synth( void* const ctx,
                         const uint16_t* const mel_100_fp16,
                         const float gain_scale,
                         uint16_t* const out_mag_513_fp16,
                         uint16_t* const out_phase_513_fp16 ) noexcept
{
    if ( mel_100_fp16 == nullptr || out_mag_513_fp16 == nullptr || out_phase_513_fp16 == nullptr )
    {
        return make_status( Errc::Invalid, "mock_vocos_synth null" );
    }
    if ( ctx != nullptr )
    {
        auto* const calls = static_cast<uint32_t*>( ctx );
        ++( *calls );
    }
    const float first_mel = fp16_to_float( mel_100_fp16[0] );
    const uint16_t mag_val = ( ( first_mel * gain_scale ) >= 0.0f ) ? kFp16One : kFp16Half;
    std::fill( out_mag_513_fp16, out_mag_513_fp16 + kVocosFreqBins, kFp16NegOne );
    std::fill( out_phase_513_fp16, out_phase_513_fp16 + kVocosFreqBins, kFp16Zero );
    out_mag_513_fp16[10] = mag_val;
    return {};
}

Status failing_vocos_synth( void* const,
                            const uint16_t* const,
                            const float,
                            uint16_t* const,
                            uint16_t* const ) noexcept
{
    return make_status( Errc::Failed, "simulated vocos npu failure" );
}

void check_binary_roundtrip_and_file_io( TestRun& t )
{
    const std::vector<uint8_t> raw = build_valid_bank_bytes( kLatentBankMinSlots, 4u, true );
    VoiceLatentBank bank;
    CHECK( t, bank.load_from_memory( raw.data(), raw.size() ).ok() );
    CHECK( t, bank.loaded() );
    CHECK_EQ( t, bank.slot_count(), kLatentBankMinSlots );

    std::vector<uint8_t> reserialized {};
    CHECK( t, bank.serialize_to_bytes( reserialized, true, 1700000000ULL ).ok() );
    CHECK_EQ( t, reserialized.size(), raw.size() );
    CHECK( t, std::equal( raw.begin(), raw.end(), reserialized.begin() ) );

    const std::string path = "/tmp/test_vlb1_" + std::to_string( static_cast<long>( ::getpid() ) ) + ".vlb";
    CHECK( t, bank.save_to_file( path, true, 1700000000ULL ).ok() );

    VoiceLatentBank from_disk;
    CHECK( t, from_disk.load_from_file( path ).ok() );
    CHECK_EQ( t, from_disk.slot_count(), kLatentBankMinSlots );
    LatentSlotMeta m3 {};
    CHECK( t, from_disk.slot_meta( 3u, m3 ).ok() );
    CHECK_EQ( t, m3.topic_hash, 0xABCDEF0123456789ULL );
    (void)::unlink( path.c_str() );

    CHECK_EQ( t, from_disk.load_from_file( "/tmp/does_not_exist_vlb1_99999.vlb" ).code(), Errc::Failed );
    CHECK_EQ( t, from_disk.slot_count(), kLatentBankMinSlots );
}

void check_corruption_and_fp16_rejection( TestRun& t )
{
    const std::vector<uint8_t> valid = build_valid_bank_bytes( kLatentBankMinSlots, 2u, true );
    VoiceLatentBank bank;
    CHECK( t, bank.load_from_memory( valid.data(), valid.size() ).ok() );

    std::vector<uint8_t> bad_hdr = valid;
    bad_hdr[0] ^= 0x01u;
    CHECK_EQ( t, bank.load_from_memory( bad_hdr.data(), bad_hdr.size() ).code(), Errc::Invalid );

    std::vector<uint8_t> bad_payload = valid;
    bad_payload[sizeof( LatentBankHeader ) + 12u] ^= 0x04u;
    CHECK_EQ( t, bank.load_from_memory( bad_payload.data(), bad_payload.size() ).code(), Errc::Invalid );

    CHECK_EQ( t, bank.load_from_memory( valid.data(), valid.size() - 4u ).code(), Errc::Invalid );
    CHECK_EQ( t, bank.load_from_memory( nullptr, valid.size() ).code(), Errc::Invalid );

    const std::array<uint16_t, 4u> bad_fp16s { kFp16QuietNan, kFp16SigNan, kFp16PosInf, kFp16NegInf };
    const std::size_t mel_offset = sizeof( LatentBankHeader ) + ( kLatentBankMinSlots * sizeof( LatentSlotMeta ) );
    for ( const uint16_t bad_val : bad_fp16s )
    {
        std::vector<uint8_t> bad_mel = valid;
        std::memcpy( bad_mel.data() + mel_offset, &bad_val, sizeof( uint16_t ) );
        LatentBankHeader hdr {};
        std::memcpy( &hdr, bad_mel.data(), sizeof( LatentBankHeader ) );
        hdr.crc32c_payload =
            core::crc32c( bad_mel.data() + sizeof( LatentBankHeader ), bad_mel.size() - sizeof( LatentBankHeader ) );
        hdr.crc32c_header = core::crc32c( &hdr, offsetof( LatentBankHeader, crc32c_header ) );
        std::memcpy( bad_mel.data(), &hdr, sizeof( LatentBankHeader ) );
        CHECK_EQ( t, bank.load_from_memory( bad_mel.data(), bad_mel.size() ).code(), Errc::Invalid );
    }

    CHECK( t, bank.loaded() );
    CHECK_EQ( t, bank.slot_count(), kLatentBankMinSlots );
}

void check_steering_and_anti_leakage_gate( TestRun& t )
{
    const std::vector<uint8_t> valid = build_valid_bank_bytes( kLatentBankMinSlots, 3u, true );
    VoiceLatentBank bank;
    CHECK( t, bank.load_from_memory( valid.data(), valid.size() ).ok() );

    const uint64_t t0 = 10000000000ULL;
    LatentSteerDecision dec {};

    const LatentSteerRequest r_silent =
        make_valid_request( t0, 1u, ipc::ActionDirective::SilentWatch, 1u, 1u, 1u, 0ULL );
    CHECK_EQ( t, bank.steer_and_begin( r_silent, dec ).code(), Errc::Busy );
    CHECK_EQ( t, dec.reason, LatentGateReason::NonSpeakingDirective );

    const LatentSteerRequest r_no_pro =
        make_valid_request( t0, 2u, ipc::ActionDirective::SpeakInitiate, 1u, 1u, 0u, 0ULL );
    CHECK_EQ( t, bank.steer_and_begin( r_no_pro, dec ).code(), Errc::Busy );
    CHECK_EQ( t, dec.reason, LatentGateReason::ProactiveDisallowed );

    LatentSteerRequest r_qw = make_valid_request( t0, 3u, ipc::ActionDirective::SpeakRespond, 1u, 1u, 1u, 0ULL );
    r_qw.bio_phase = ipc::BioPhase::QuietWatch;
    CHECK_EQ( t, bank.steer_and_begin( r_qw, dec ).code(), Errc::Busy );
    CHECK_EQ( t, dec.reason, LatentGateReason::BioPhaseBlocked );

    LatentSteerRequest r_bg = make_valid_request( t0, 4u, ipc::ActionDirective::SpeakInitiate, 1u, 1u, 1u, 0ULL );
    r_bg.bg_directive = core::BgActionDirective::kQuietWatch;
    CHECK_EQ( t, bank.steer_and_begin( r_bg, dec ).code(), Errc::Busy );
    CHECK_EQ( t, dec.reason, LatentGateReason::BgQuietWatch );
    LatentSteerRequest r_bg_resp = make_valid_request( t0, 40u, ipc::ActionDirective::SpeakRespond, 1u, 1u, 0u, 0ULL );
    r_bg_resp.bg_directive = core::BgActionDirective::kQuietWatch;
    CHECK( t, bank.steer_and_begin( r_bg_resp, dec ).ok() );
    CHECK_EQ( t, dec.reason, LatentGateReason::Allowed );
    bank.abort_utterance( t0 );

    LatentSteerRequest r_th = make_valid_request( t0, 5u, ipc::ActionDirective::SpeakRespond, 1u, 1u, 1u, 0ULL );
    r_th.thermal_pause_voice = 1u;
    CHECK_EQ( t, bank.steer_and_begin( r_th, dec ).code(), Errc::Busy );
    CHECK_EQ( t, dec.reason, LatentGateReason::ThermalPause );

    LatentSteerRequest r_bi = make_valid_request( t0, 6u, ipc::ActionDirective::SpeakRespond, 1u, 1u, 1u, 0ULL );
    r_bi.barge_in_latched = 1u;
    CHECK_EQ( t, bank.steer_and_begin( r_bi, dec ).code(), Errc::Busy );
    CHECK_EQ( t, dec.reason, LatentGateReason::BargeInLatched );

    LatentSteerRequest r_stale = make_valid_request( t0, 7u, ipc::ActionDirective::SpeakRespond, 1u, 1u, 1u, 0ULL );
    r_stale.now_ns = t0 + 5000000000ULL;
    CHECK_EQ( t, bank.steer_and_begin( r_stale, dec ).code(), Errc::Busy );
    CHECK_EQ( t, dec.reason, LatentGateReason::StaleDirective );

    LatentSteerRequest r_human = make_valid_request( t0, 8u, ipc::ActionDirective::SpeakInitiate, 1u, 1u, 1u, 0ULL );
    r_human.has_prosody = 1u;
    r_human.prosody = ipc::ProsodyFrame { t0, 150.0f, -20.0f, 3.0f, 0.9f, 1u, {} };
    CHECK_EQ( t, bank.steer_and_begin( r_human, dec ).code(), Errc::Busy );
    CHECK_EQ( t, dec.reason, LatentGateReason::HumanSpeaking );

    LatentSteerRequest r_nan = make_valid_request( t0, 9u, ipc::ActionDirective::SpeakRespond, 1u, 1u, 1u, 0ULL );
    r_nan.has_prosody = 1u;
    r_nan.prosody = ipc::ProsodyFrame { t0, std::numeric_limits<float>::quiet_NaN(), -20.0f, 3.0f, 0.2f, 0u, {} };
    CHECK_EQ( t, bank.steer_and_begin( r_nan, dec ).code(), Errc::Busy );
    CHECK_EQ( t, dec.reason, LatentGateReason::NonFiniteInput );

    const uint16_t* mel_ptr = nullptr;
    float gain = -1.0f;
    bool done = true;
    CHECK_EQ( t, bank.next_mel_frame( 4u, mel_ptr, gain, done ).code(), Errc::Invalid );
    CHECK( t, mel_ptr == nullptr );
    CHECK_EQ( t, bank.stats().leak_blocked_count, 1ULL );

    const LatentSteerRequest r_ok =
        make_valid_request( t0, 10u, ipc::ActionDirective::SpeakRespond, 3u, 3u, 0u, 0xABCDEF0123456789ULL );
    CHECK( t, bank.steer_and_begin( r_ok, dec ).ok() );
    CHECK_EQ( t, dec.slot_index, 3u );
    CHECK( t, bank.utterance_active() );

    CHECK_EQ( t, bank.next_mel_frame( 99u, mel_ptr, gain, done ).code(), Errc::Invalid );
    bank.abort_utterance( t0 + 1000ULL );
    CHECK( t, !bank.utterance_active() );
    CHECK_EQ( t, bank.next_mel_frame( 10u, mel_ptr, gain, done ).code(), Errc::Invalid );
    CHECK_EQ( t, bank.stats().leak_blocked_count, 3ULL );
}

void check_negative_training_quarantine_and_hysteresis( TestRun& t )
{
    const std::vector<uint8_t> valid = build_valid_bank_bytes( kLatentBankMinSlots, 2u, true );
    VoiceLatentBank bank;
    CHECK( t, bank.load_from_memory( valid.data(), valid.size() ).ok() );

    const uint64_t t0 = 50000000000ULL;
    LatentSteerDecision dec {};
    const LatentSteerRequest r_topic =
        make_valid_request( t0, 10u, ipc::ActionDirective::SpeakRespond, 3u, 3u, 0u, 0xABCDEF0123456789ULL );
    CHECK( t, bank.steer_and_begin( r_topic, dec ).ok() );
    CHECK_EQ( t, dec.slot_index, 3u );

    // 64-bit episode_id with low 32 bits == 0 must still be deduplicated properly
    const uint64_t high_ep = ( 1ULL << 32u );
    const ipc::EventSocialReward neg_hi { t0 + 1000ULL, high_ep, -65536, 0u };
    CHECK( t, bank.apply_social_reward_last( neg_hi ).ok() );
    CHECK_EQ( t, bank.apply_social_reward( neg_hi, 3u ).code(), Errc::Invalid );

    // Second negative reward suppresses slot 3 at -32768 (-0.50 Q16)
    const ipc::EventSocialReward neg2 { t0 + 2000ULL, high_ep | 102ULL, -65536, 0u };
    CHECK( t, bank.apply_social_reward( neg2, 3u ).ok() );
    LatentSlotPlasticity p {};
    CHECK( t, bank.slot_plasticity( 3u, p ).ok() );
    CHECK_EQ( t, p.weight_q16, -32768 );
    CHECK_EQ( t, p.suppressed, static_cast<uint8_t>( 1u ) );

    // Unsuppression hysteresis: +16384 brings weight to -16384 (still suppressed), next +16384 brings to 0 (clears)
    const ipc::EventSocialReward pos1 { t0 + 3000ULL, 301ULL, 16384, 0u };
    CHECK( t, bank.apply_social_reward( pos1, 3u ).ok() );
    CHECK( t, bank.slot_plasticity( 3u, p ).ok() );
    CHECK_EQ( t, p.weight_q16, -16384 );
    CHECK_EQ( t, p.suppressed, static_cast<uint8_t>( 1u ) );

    const ipc::EventSocialReward pos2 { t0 + 4000ULL, 302ULL, 16384, 0u };
    CHECK( t, bank.apply_social_reward( pos2, 3u ).ok() );
    CHECK( t, bank.slot_plasticity( 3u, p ).ok() );
    CHECK_EQ( t, p.weight_q16, 0 );
    CHECK_EQ( t, p.suppressed, static_cast<uint8_t>( 0u ) );

    // Quarantine excludes slot 3 even when topic matches
    CHECK( t, bank.set_slot_quarantined( 3u, true ).ok() );
    CHECK_EQ( t, bank.stats().quarantined_slots, 1u );
    const LatentSteerRequest r_after_q =
        make_valid_request( t0 + 700000000000ULL, 11u, ipc::ActionDirective::SpeakRespond, 3u, 3u, 0u, 0xABCDEF0123456789ULL );
    CHECK( t, bank.steer_and_begin( r_after_q, dec ).ok() );
    CHECK( t, dec.slot_index != 3u );
    CHECK( t, bank.set_slot_quarantined( 3u, false ).ok() );

    // Extreme negative clamp + global cooldown + reset_plasticity
    for ( uint32_t k = 0u; k < 6u; ++k )
    {
        const ipc::EventSocialReward r { t0 + 800000000000ULL + k, 500ULL + k, -65536, 0u };
        CHECK( t, bank.apply_social_reward( r, 3u ).ok() );
    }
    CHECK( t, bank.slot_plasticity( 3u, p ).ok() );
    CHECK_EQ( t, p.weight_q16, kLatentMinWeightQ16 );
    const LatentSteerRequest r_cool =
        make_valid_request( t0 + 800000001000ULL, 12u, ipc::ActionDirective::SpeakInitiate, 1u, 1u, 1u, 0ULL );
    CHECK_EQ( t, bank.steer_and_begin( r_cool, dec ).code(), Errc::Busy );
    CHECK_EQ( t, dec.reason, LatentGateReason::GlobalCooldown );
    const LatentSteerRequest r_cool_resp =
        make_valid_request( t0 + 800000001000ULL, 13u, ipc::ActionDirective::SpeakRespond, 1u, 1u, 0u, 0ULL );
    CHECK( t, bank.steer_and_begin( r_cool_resp, dec ).ok() );
    CHECK_EQ( t, dec.reason, LatentGateReason::Allowed );
    bank.abort_utterance( t0 + 800000001000ULL );

    bank.reset_plasticity();
    const LatentBankStats st = bank.stats();
    CHECK_EQ( t, st.suppressed_slots, 0u );
    CHECK_EQ( t, st.consecutive_neg_rewards, 0u );
    CHECK_EQ( t, st.global_cooldown_until_ns, 0ULL );
}

void check_vocos_pipeline_smoke_and_zero_mutation( TestRun& t )
{
    const std::vector<uint8_t> valid = build_valid_bank_bytes( kLatentBankMinSlots, 3u, true );
    VoiceLatentBank bank;
    CHECK( t, bank.load_from_memory( valid.data(), valid.size() ).ok() );

    const uint64_t t0 = 90000000000ULL;
    const LatentSteerRequest req = make_valid_request( t0, 42u, ipc::ActionDirective::SpeakRespond, 0u, 0u, 0u, 0ULL );
    LatentSteerDecision dec {};
    CHECK( t, bank.steer_and_begin( req, dec ).ok() );

    VocosIstft istft;
    std::array<float, kVocosHopSize> hop {};
    std::fill( hop.begin(), hop.end(), 123.5f );
    bool done = true;

    // Failing synth_fn must NOT advance frame cursor, frames_emitted, hop buffer, or done
    CHECK_EQ( t,
              light_ai::audio::synthesize_next_hop(
                  bank, istft, 42u, &failing_vocos_synth, nullptr, hop.data(), hop.size(), done )
                  .code(),
              Errc::Failed );
    CHECK_NEAR( t, hop[0], 123.5f, 1e-6f );
    CHECK( t, done );
    CHECK_EQ( t, bank.stats().frames_emitted, 0ULL );
    CHECK( t, bank.utterance_active() );

    // Now run all 3 hops cleanly
    uint32_t synth_calls = 0u;
    done = false;
    uint32_t hops = 0u;
    float max_abs = 0.0f;
    while ( !done && hops < 10u )
    {
        CHECK( t,
               light_ai::audio::synthesize_next_hop(
                   bank, istft, 42u, &mock_vocos_synth, &synth_calls, hop.data(), hop.size(), done )
                   .ok() );
        for ( const float s : hop )
        {
            CHECK( t, std::isfinite( s ) );
            const float a = std::fabs( s );
            if ( a > max_abs )
            {
                max_abs = a;
            }
        }
        ++hops;
    }
    CHECK( t, done );
    CHECK_EQ( t, hops, 3u );
    CHECK_EQ( t, synth_calls, 3u );
    CHECK( t, max_abs > 1e-4f );
    CHECK( t, !bank.utterance_active() );
}


struct VlbMockPcm
{
    int open_calls = 0;
    int close_calls = 0;
    int drop_calls = 0;
    bool fail_write = false;
    std::atomic<uint64_t> writei_calls { 0uLL };
    VlbMockPcm* self = nullptr;
};

int vlb_mock_open( const void* const ctx, void** const out, const char*, int, int )
{
    if ( ctx == nullptr || out == nullptr )
        return -22;
    VlbMockPcm* const dev = static_cast<const VlbMockPcm*>( ctx )->self;
    if ( dev == nullptr )
        return -22;
    ++dev->open_calls;
    *out = dev;
    return 0;
}

int vlb_mock_close( const void*, void* const pcm )
{
    auto* const dev = static_cast<VlbMockPcm*>( pcm );
    if ( dev != nullptr )
        ++dev->close_calls;
    return 0;
}

int vlb_mock_set_params( const void*, void*, int, int, unsigned int, unsigned int, int, unsigned int )
{
    return 0;
}

int vlb_mock_prepare( const void*, void* )
{
    return 0;
}

long vlb_mock_writei( const void*, void* const pcm, const void*, const unsigned long size )
{
    auto* const dev = static_cast<VlbMockPcm*>( pcm );
    if ( dev == nullptr || dev->fail_write )
        return -5;
    dev->writei_calls.fetch_add( 1uLL, std::memory_order_relaxed );
    return static_cast<long>( size );
}

int vlb_mock_drop( const void*, void* const pcm )
{
    auto* const dev = static_cast<VlbMockPcm*>( pcm );
    if ( dev != nullptr )
        ++dev->drop_calls;
    return 0;
}

int vlb_mock_drain( const void*, void* )
{
    return 0;
}

light_ai::audio::PlaybackPcmOps make_vlb_mock_ops( VlbMockPcm& dev ) noexcept
{
    dev.self = &dev;
    light_ai::audio::PlaybackPcmOps ops {};
    ops.ctx = &dev;
    ops.open = &vlb_mock_open;
    ops.close = &vlb_mock_close;
    ops.set_params = &vlb_mock_set_params;
    ops.prepare = &vlb_mock_prepare;
    ops.writei = &vlb_mock_writei;
    ops.drop = &vlb_mock_drop;
    ops.drain = &vlb_mock_drain;
    return ops;
}

light_ai::audio::CoreIpcVoiceTickState make_speak_tick_state( const uint64_t ts_ns, const uint32_t gen_id ) noexcept
{
    light_ai::audio::CoreIpcVoiceTickState st {};
    st.bio_phase = static_cast<uint32_t>( ipc::BioPhase::Awake );
    st.has_curator_directive = true;
    st.curator_directive.ts_mono_ns = ts_ns;
    st.curator_directive.gen_id = gen_id;
    st.curator_directive.directive = static_cast<uint8_t>( ipc::ActionDirective::SpeakRespond );
    st.curator_directive.tone_tag = 1u;
    st.curator_directive.scene_tag = 1u;
    st.curator_directive.proactive_allowed = 0u;
    st.curator_directive.topic_hash_hint = 0uLL;
    return st;
}

void check_producer_a_init_and_fail_closed( TestRun& t )
{
    std::ostringstream out_ss;
    std::ostringstream err_ss;
    const Log log( out_ss, err_ss );

    light_ai::audio::VoiceDaemonConfig cfg {};
    cfg.enable_aec = false;
    VlbMockPcm dev {};
    const light_ai::audio::PlaybackPcmOps ops = make_vlb_mock_ops( dev );
    light_ai::audio::VoiceLatentContext latent {};
    light_ai::audio::VoiceS2sContext s2s {};

    CHECK( t, light_ai::audio::init_voice_latent_context( cfg, latent, log ).ok() );
    CHECK( t, !latent.active );
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, s2s, log, &ops ).ok() );
    CHECK( t, !s2s.active );
    CHECK_EQ( t, dev.open_calls, 0 );

    cfg.latent_bank_path = "/tmp/nonexistent_vlb_pr_int_03.vlb";
    CHECK( t, !light_ai::audio::init_voice_latent_context( cfg, latent, log ).ok() );
    CHECK( t, !latent.active );
    CHECK( t, !latent.bank.loaded() );

    const std::string path = "/tmp/test_vlb_int03_" + std::to_string( static_cast<long long>( ::getpid() ) ) + ".vlb";
    const std::vector<uint8_t> valid = build_valid_bank_bytes( kLatentBankMinSlots, 3u, true );
    VoiceLatentBank writer;
    CHECK( t, writer.load_from_memory( valid.data(), valid.size() ).ok() );
    CHECK( t, writer.save_to_file( path ).ok() );

    cfg.latent_bank_path = path;
    CHECK( t, light_ai::audio::init_voice_latent_context( cfg, latent, log ).ok() );
    CHECK( t, latent.active );
    CHECK( t, latent.bank.loaded() );
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, s2s, log, &ops ).ok() );
    CHECK( t, s2s.active );
    CHECK( t, !s2s.s2s_rx_active );
    CHECK_EQ( t, dev.open_calls, 1 );

    // Fail-closed when synth_fn is null (zero mutation of bank or arbiter)
    const uint64_t t0 = 100000000000ULL;
    const light_ai::audio::CoreIpcVoiceTickState ipc_st = make_speak_tick_state( t0, 7u );
    CHECK_EQ( t, light_ai::audio::step_voice_latent_bank( latent, s2s, ipc_st, false, t0, log ).code(),
              Errc::Absent );
    CHECK( t, !latent.bank.utterance_active() );
    CHECK_EQ( t, s2s.arbiter.state(), light_ai::audio::ArbiterState::Idle );
    CHECK_EQ( t, dev.writei_calls.load(), 0uLL );

    light_ai::audio::shutdown_voice_latent_context( latent, t0 );
    light_ai::audio::shutdown_voice_s2s_context( s2s );
    static_cast<void>( ::unlink( path.c_str() ) );
}

void check_producer_a_step_and_preemption( TestRun& t )
{
    std::ostringstream out_ss;
    std::ostringstream err_ss;
    const Log log( out_ss, err_ss );

    const std::string path =
        "/tmp/test_vlb_int03_pre_" + std::to_string( static_cast<long long>( ::getpid() ) ) + ".vlb";
    const std::vector<uint8_t> valid = build_valid_bank_bytes( kLatentBankMinSlots, 3u, true );
    VoiceLatentBank writer;
    CHECK( t, writer.load_from_memory( valid.data(), valid.size() ).ok() );
    CHECK( t, writer.save_to_file( path ).ok() );

    light_ai::audio::VoiceDaemonConfig cfg {};
    cfg.enable_aec = false;
    cfg.latent_bank_path = path;
    VlbMockPcm dev {};
    const light_ai::audio::PlaybackPcmOps ops = make_vlb_mock_ops( dev );
    light_ai::audio::VoiceLatentContext latent {};
    light_ai::audio::VoiceS2sContext s2s {};
    CHECK( t, light_ai::audio::init_voice_latent_context( cfg, latent, log ).ok() );
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, s2s, log, &ops ).ok() );

    uint32_t synth_calls = 0u;
    latent.synth_fn = &mock_vocos_synth;
    latent.synth_ctx = &synth_calls;

    const uint64_t t0 = 200000000000ULL;
    std::array<float, kVocosHopSize> b_pcm {};
    b_pcm.fill( 0.1f );
    CHECK( t, s2s.arbiter.write_producer_b( b_pcm.data(), b_pcm.size(), static_cast<int64_t>( t0 ) ).ok() );
    CHECK_EQ( t, s2s.arbiter.state(), light_ai::audio::ArbiterState::PlayingB );

    const light_ai::audio::CoreIpcVoiceTickState ipc_st = make_speak_tick_state( t0 + 1000000ULL, 11u );
    CHECK( t, light_ai::audio::step_voice_latent_bank( latent, s2s, ipc_st, false, t0 + 1000000ULL, log ).ok() );
    CHECK_EQ( t, s2s.arbiter.state(), light_ai::audio::ArbiterState::PlayingA );
    CHECK( t, s2s.arbiter.stats().b_preempted_by_a >= 1uLL );
    CHECK( t, s2s.arbiter.is_self_voice_active( static_cast<int64_t>( t0 + 1000000ULL ) ) );
    CHECK_EQ( t, synth_calls, 1u );

    // Step companion S2S while s2s_rx_active == false (must not disturb Producer A)
    light_ai::audio::CoreIpcVoiceTickState idle_st {};
    idle_st.bio_phase = static_cast<uint32_t>( ipc::BioPhase::Awake );
    const uint64_t hop_ns = static_cast<uint64_t>( light_ai::audio::kVoiceVocosHopIntervalNs );
    light_ai::audio::step_companion_s2s( s2s, idle_st, false, static_cast<int64_t>( t0 + 1000000ULL + hop_ns ), log );
    CHECK( t, light_ai::audio::step_voice_latent_bank( latent, s2s, idle_st, false, t0 + 1000000ULL + hop_ns, log ).ok() );
    CHECK( t, light_ai::audio::step_voice_latent_bank( latent, s2s, idle_st, false, t0 + 1000000ULL + 2ULL * hop_ns, log ).ok() );
    CHECK_EQ( t, synth_calls, 3u );
    CHECK( t, !latent.bank.utterance_active() );
    CHECK_EQ( t, s2s.arbiter.state(), light_ai::audio::ArbiterState::Idle );
    CHECK( t, s2s.arbiter.stats().a_chunks_written >= 3uLL );

    light_ai::audio::shutdown_voice_latent_context( latent, t0 + 30000000ULL );
    light_ai::audio::shutdown_voice_s2s_context( s2s );
    static_cast<void>( ::unlink( path.c_str() ) );
}

void check_producer_a_barge_in_suppression_and_errors( TestRun& t )
{
    std::ostringstream out_ss;
    std::ostringstream err_ss;
    const Log log( out_ss, err_ss );

    const std::string path =
        "/tmp/test_vlb_int03_bi_" + std::to_string( static_cast<long long>( ::getpid() ) ) + ".vlb";
    const std::vector<uint8_t> valid = build_valid_bank_bytes( kLatentBankMinSlots, 4u, true );
    VoiceLatentBank writer;
    CHECK( t, writer.load_from_memory( valid.data(), valid.size() ).ok() );
    CHECK( t, writer.save_to_file( path ).ok() );

    light_ai::audio::VoiceDaemonConfig cfg {};
    cfg.enable_aec = false;
    cfg.latent_bank_path = path;
    VlbMockPcm dev {};
    const light_ai::audio::PlaybackPcmOps ops = make_vlb_mock_ops( dev );
    light_ai::audio::VoiceLatentContext latent {};
    light_ai::audio::VoiceS2sContext s2s {};
    CHECK( t, light_ai::audio::init_voice_latent_context( cfg, latent, log ).ok() );
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, s2s, log, &ops ).ok() );

    uint32_t synth_calls = 0u;
    latent.synth_fn = &mock_vocos_synth;
    latent.synth_ctx = &synth_calls;

    const uint64_t t0 = 300000000000ULL;
    const light_ai::audio::CoreIpcVoiceTickState ipc_st = make_speak_tick_state( t0, 21u );
    CHECK( t, light_ai::audio::step_voice_latent_bank( latent, s2s, ipc_st, false, t0, log ).ok() );
    CHECK( t, latent.bank.utterance_active() );

    // Phase-1 barge-in abort via step_voice_latent_bank(barge_in_event=true)
    light_ai::audio::CoreIpcVoiceTickState awake_idle {};
    awake_idle.bio_phase = static_cast<uint32_t>( ipc::BioPhase::Awake );
    CHECK( t, light_ai::audio::step_voice_latent_bank( latent, s2s, awake_idle, true, t0 + 5000000ULL, log ).ok() );
    CHECK( t, !latent.bank.utterance_active() );
    CHECK_EQ( t, s2s.arbiter.state(), light_ai::audio::ArbiterState::BargeInCooldown );
    CHECK( t, s2s.arbiter.stats().barge_in_aborts >= 1uLL );

    // Expire cooldown via sync_voice_arbiter_policy (exact daemon order) and start directive on same tick
    const uint64_t t1 = t0 + 400000000ULL;
    const light_ai::audio::CoreIpcVoiceTickState ipc_st2 = make_speak_tick_state( t1, 22u );
    light_ai::audio::sync_voice_arbiter_policy( s2s, ipc_st2, false, static_cast<int64_t>( t1 ), log );
    CHECK( t, light_ai::audio::step_voice_latent_bank( latent, s2s, ipc_st2, false, t1, log ).ok() );
    CHECK( t, latent.bank.utterance_active() );
    CHECK_EQ( t, s2s.arbiter.state(), light_ai::audio::ArbiterState::PlayingA );

    // Failing synth_fn preserves committed frames/writes AND releases utterance + arbiter (no wedge)
    const uint64_t emitted_before = latent.bank.stats().frames_emitted;
    const uint64_t writes_before = dev.writei_calls.load();
    latent.synth_fn = &failing_vocos_synth;
    const uint64_t hop_ns = static_cast<uint64_t>( light_ai::audio::kVoiceVocosHopIntervalNs );
    CHECK_EQ( t, light_ai::audio::step_voice_latent_bank( latent, s2s, awake_idle, false, t1 + hop_ns, log ).code(),
              Errc::Failed );
    CHECK_EQ( t, latent.bank.stats().frames_emitted, emitted_before );
    CHECK_EQ( t, dev.writei_calls.load(), writes_before );
    CHECK( t, !latent.bank.utterance_active() );
    CHECK_EQ( t, s2s.arbiter.state(), light_ai::audio::ArbiterState::Idle );

    // Thermal/sleep suppression aborts active Producer A utterance
    latent.synth_fn = &mock_vocos_synth;
    const light_ai::audio::CoreIpcVoiceTickState ipc_st2b = make_speak_tick_state( t1 + 15000000ULL, 220u );
    CHECK( t, light_ai::audio::step_voice_latent_bank( latent, s2s, ipc_st2b, false, t1 + 15000000ULL, log ).ok() );
    CHECK( t, latent.bank.utterance_active() );
    light_ai::audio::CoreIpcVoiceTickState sleep_st {};
    sleep_st.bio_phase = static_cast<uint32_t>( ipc::BioPhase::SleepConsolidation );
    sleep_st.pause_voice = true;
    CHECK( t, light_ai::audio::step_voice_latent_bank( latent, s2s, sleep_st, false, t1 + 20000000ULL, log ).ok() );
    CHECK( t, !latent.bank.utterance_active() );
    CHECK_EQ( t, s2s.arbiter.state(), light_ai::audio::ArbiterState::Idle );

    // Failing playback write aborts cleanly without lockup; double shutdown is idempotent
    latent.synth_fn = &mock_vocos_synth;
    dev.fail_write = true;
    const light_ai::audio::CoreIpcVoiceTickState ipc_st3 = make_speak_tick_state( t1 + 30000000ULL, 23u );
    CHECK( t, !light_ai::audio::step_voice_latent_bank( latent, s2s, ipc_st3, false, t1 + 30000000ULL, log ).ok() );
    CHECK( t, !latent.bank.utterance_active() );
    CHECK_EQ( t, s2s.arbiter.state(), light_ai::audio::ArbiterState::Idle );

    light_ai::audio::shutdown_voice_latent_context( latent, t1 + 40000000ULL );
    light_ai::audio::shutdown_voice_latent_context( latent, t1 + 40000000ULL );
    light_ai::audio::shutdown_voice_s2s_context( s2s );
    light_ai::audio::shutdown_voice_s2s_context( s2s );
    CHECK( t, !latent.active );
    CHECK( t, !s2s.active );
    static_cast<void>( ::unlink( path.c_str() ) );
}

void check_core_ipc_curator_directive_roundtrip( TestRun& t )
{
    const std::string shm_name =
        "/light_ai_test_cd_" + std::to_string( static_cast<long long>( ::getpid() ) );
    light_ai::sys::CoreIpcShmHost host;
    CHECK( t, host.open( shm_name, true ).ok() );
    light_ai::sys::CoreIpcShmClient client;
    CHECK( t, client.try_attach( shm_name ) );

    ipc::CuratorDirectivePayload sent {};
    sent.ts_mono_ns = 987654321ULL;
    sent.gen_id = 42u;
    sent.directive = static_cast<uint8_t>( ipc::ActionDirective::SpeakRespond );
    sent.tone_tag = 2u;
    sent.scene_tag = 1u;
    sent.proactive_allowed = 1u;
    sent.topic_hash_hint = 0x1234uLL;
    CHECK( t, ipc::ring_try_push(
                  host.shm()->core_to_voice,
                  static_cast<uint16_t>( ipc::CoreToVoiceType::CuratorDirective ),
                  sent ) );

    uint32_t bio_phase = 0u;
    uint32_t thermal_level = 0u;
    bool pause_curio = false;
    bool pause_voice = false;
    client.poll_core_state( bio_phase, thermal_level, pause_curio, pause_voice );

    ipc::CuratorDirectivePayload got {};
    CHECK( t, client.take_curator_directive( got ) );
    CHECK_EQ( t, got.ts_mono_ns, sent.ts_mono_ns );
    CHECK_EQ( t, got.gen_id, sent.gen_id );
    CHECK_EQ( t, got.directive, sent.directive );
    CHECK_EQ( t, got.tone_tag, sent.tone_tag );
    CHECK_EQ( t, got.scene_tag, sent.scene_tag );
    CHECK_EQ( t, got.proactive_allowed, sent.proactive_allowed );
    CHECK_EQ( t, got.topic_hash_hint, sent.topic_hash_hint );
    CHECK( t, !client.take_curator_directive( got ) );

    // Unread directive cleared on detach
    CHECK( t, ipc::ring_try_push(
                  host.shm()->core_to_voice,
                  static_cast<uint16_t>( ipc::CoreToVoiceType::CuratorDirective ),
                  sent ) );
    client.poll_core_state( bio_phase, thermal_level, pause_curio, pause_voice );
    client.detach();
    CHECK( t, !client.take_curator_directive( got ) );
    host.close();
}

void check_producer_a_hop_pacing_and_barge_in_dedup( TestRun& t )
{
    std::ostringstream out_ss;
    std::ostringstream err_ss;
    const Log log( out_ss, err_ss );

    const std::string path =
        "/tmp/test_vlb_int04_pace_" + std::to_string( static_cast<long long>( ::getpid() ) ) + ".vlb";
    const std::vector<uint8_t> valid = build_valid_bank_bytes( kLatentBankMinSlots, 4u, true );
    VoiceLatentBank writer;
    CHECK( t, writer.load_from_memory( valid.data(), valid.size() ).ok() );
    CHECK( t, writer.save_to_file( path ).ok() );

    light_ai::audio::VoiceDaemonConfig cfg {};
    cfg.enable_aec = false;
    cfg.latent_bank_path = path;
    VlbMockPcm dev {};
    const light_ai::audio::PlaybackPcmOps ops = make_vlb_mock_ops( dev );
    light_ai::audio::VoiceLatentContext latent {};
    light_ai::audio::VoiceS2sContext s2s {};
    CHECK( t, light_ai::audio::init_voice_latent_context( cfg, latent, log ).ok() );
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, s2s, log, &ops ).ok() );

    uint32_t synth_calls = 0u;
    latent.synth_fn = &mock_vocos_synth;
    latent.synth_ctx = &synth_calls;

    const uint64_t hop_ns = static_cast<uint64_t>( light_ai::audio::kVoiceVocosHopIntervalNs );
    const uint64_t t0 = 400000000000ULL;
    const light_ai::audio::CoreIpcVoiceTickState ipc_st = make_speak_tick_state( t0, 31u );
    light_ai::audio::CoreIpcVoiceTickState idle_st {};
    idle_st.bio_phase = static_cast<uint32_t>( ipc::BioPhase::Awake );

    // Hop 1 fires immediately on directive arrival
    CHECK( t, light_ai::audio::step_voice_latent_bank( latent, s2s, ipc_st, false, t0, log ).ok() );
    CHECK_EQ( t, synth_calls, 1u );
    CHECK_EQ( t, latent.next_hop_ns, static_cast<int64_t>( t0 + hop_ns ) );

    // Rapid ticks before next_hop_ns MUST NOT burst extra hops
    CHECK( t, light_ai::audio::step_voice_latent_bank( latent, s2s, idle_st, false, t0 + 2000000ULL, log ).ok() );
    CHECK( t, light_ai::audio::step_voice_latent_bank( latent, s2s, idle_st, false, t0 + hop_ns - 1ULL, log ).ok() );
    CHECK_EQ( t, synth_calls, 1u );

    // Hop 2 fires at exact grid boundary
    CHECK( t, light_ai::audio::step_voice_latent_bank( latent, s2s, idle_st, false, t0 + hop_ns, log ).ok() );
    CHECK_EQ( t, synth_calls, 2u );

    // Stall > 3 hops resynchronizes next_hop_ns to stall_ns + hop_ns (no burst)
    const uint64_t stall_ns = t0 + 10ULL * hop_ns;
    CHECK( t, light_ai::audio::step_voice_latent_bank( latent, s2s, idle_st, false, stall_ns, log ).ok() );
    CHECK_EQ( t, synth_calls, 3u );
    CHECK_EQ( t, latent.next_hop_ns, static_cast<int64_t>( stall_ns + hop_ns ) );

    // Exact daemon per-tick barge-in sequence: abort once, preserve barge_in_until_ns, drop_calls == 1
    const uint64_t bi_ns = stall_ns + 1000000ULL;
    const int64_t bi_i64 = static_cast<int64_t>( bi_ns );
    const int64_t step_i64 = bi_i64 + 500000LL;
    const int drops_before = dev.drop_calls;
    const uint64_t aborts_before = s2s.arbiter.stats().barge_in_aborts;
    light_ai::audio::abort_voice_latent_utterance( latent, bi_ns );
    light_ai::audio::abort_s2s_on_barge_in( s2s, bi_i64 );
    const int drops_after_abort = dev.drop_calls;
    CHECK( t, drops_after_abort > drops_before );
    const int64_t expected_until = s2s.barge_in_until_ns;
    light_ai::audio::sync_voice_arbiter_policy( s2s, idle_st, true, step_i64, log );
    CHECK( t, light_ai::audio::step_voice_latent_bank( latent, s2s, idle_st, true, bi_ns + 500000ULL, log ).ok() );
    light_ai::audio::step_companion_s2s( s2s, idle_st, true, step_i64, log, false );

    CHECK_EQ( t, s2s.arbiter.stats().barge_in_aborts - aborts_before, 1uLL );
    CHECK_EQ( t, dev.drop_calls, drops_after_abort );
    CHECK_EQ( t, s2s.barge_in_until_ns, expected_until );
    CHECK_EQ( t, latent.next_hop_ns, 0LL );

    light_ai::audio::shutdown_voice_latent_context( latent, bi_ns + 1000000ULL );
    light_ai::audio::shutdown_voice_s2s_context( s2s );
    static_cast<void>( ::unlink( path.c_str() ) );
}
}  // namespace

void test_voice_latent_bank( TestRun& t )
{
    check_binary_roundtrip_and_file_io( t );
    check_corruption_and_fp16_rejection( t );
    check_steering_and_anti_leakage_gate( t );
    check_negative_training_quarantine_and_hysteresis( t );
    check_vocos_pipeline_smoke_and_zero_mutation( t );
    check_producer_a_init_and_fail_closed( t );
    check_producer_a_step_and_preemption( t );
    check_producer_a_barge_in_suppression_and_errors( t );
    check_core_ipc_curator_directive_roundtrip( t );
    check_producer_a_hop_pacing_and_barge_in_dedup( t );
}
