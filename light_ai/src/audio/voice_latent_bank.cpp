// SPDX-License-Identifier: MIT
// src/audio/voice_latent_bank.cpp
// Producer A textless voice latent bank implementation (PR-W4-04).

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

#include "audio/voice_latent_bank.hpp"
#include "core/crc32c.hpp"
#include "core/file_io.hpp"
#include "core/fp16.hpp"

namespace light_ai::audio
{

namespace
{

constexpr std::array<uint64_t, 4u> kSlotNegBackoffNs {
    0ULL,
    30000000000ULL,
    120000000000ULL,
    600000000000ULL,
};

constexpr std::array<float, 5u> kToneGainMultipliers {
    0.85f,
    1.00f,
    1.05f,
    0.70f,
    0.55f,
};

bool all_bytes_zero( const uint8_t* const ptr, const std::size_t len ) noexcept
{
    return std::all_of( ptr, ptr + len, []( const uint8_t b ) noexcept { return b == 0u; } );
}

uint32_t saturating_inc_u32( const uint32_t v ) noexcept
{
    if ( v == std::numeric_limits<uint32_t>::max() )
    {
        return v;
    }
    return v + 1u;
}

uint64_t saturating_inc_u64( const uint64_t v ) noexcept
{
    if ( v == std::numeric_limits<uint64_t>::max() )
    {
        return v;
    }
    return v + 1u;
}

uint64_t saturating_add_u64( const uint64_t a, const uint64_t b ) noexcept
{
    if ( a > ( std::numeric_limits<uint64_t>::max() - b ) )
    {
        return std::numeric_limits<uint64_t>::max();
    }
    return a + b;
}

Status validate_header( const LatentBankHeader& hdr, const std::size_t total_bytes ) noexcept
{
    if ( hdr.magic != kLatentBankMagic )
    {
        return make_status( Errc::Invalid, "voice latent bank magic mismatch" );
    }
    if ( hdr.version != kLatentBankFormatVersion )
    {
        return make_status( Errc::Unsupported, "voice latent bank version unsupported" );
    }
    if ( hdr.endian_marker != kLatentBankEndianMarker || hdr.reserved_hdr != 0u || hdr.reserved_pad != 0u )
    {
        return make_status( Errc::Invalid, "voice latent bank endian or header padding invalid" );
    }
    if ( !all_bytes_zero( hdr.reserved, sizeof( hdr.reserved ) ) )
    {
        return make_status( Errc::Invalid, "voice latent bank reserved header bytes non-zero" );
    }
    if ( ( hdr.flags & ~kLatentFlagHasPlasticity ) != 0u )
    {
        return make_status( Errc::Invalid, "voice latent bank unknown header flags" );
    }
    if ( hdr.slot_count < kLatentBankMinSlots || hdr.slot_count > kLatentBankMaxSlots )
    {
        return make_status( Errc::Invalid, "voice latent bank slot_count out of range" );
    }
    if ( hdr.mel_bins != kLatentMelBins || hdr.max_frames != kLatentMaxFramesPerSlot )
    {
        return make_status( Errc::Invalid, "voice latent bank mel geometry mismatch" );
    }
    const uint64_t max_total_frames = static_cast<uint64_t>( hdr.slot_count ) * kLatentMaxFramesPerSlot;
    if ( hdr.total_mel_frames < hdr.slot_count || hdr.total_mel_frames > max_total_frames )
    {
        return make_status( Errc::Invalid, "voice latent bank total_mel_frames out of range" );
    }
    const uint32_t expected_hdr_crc = core::crc32c( &hdr, offsetof( LatentBankHeader, crc32c_header ) );
    if ( hdr.crc32c_header != expected_hdr_crc )
    {
        return make_status( Errc::Invalid, "voice latent bank header crc32c mismatch" );
    }
    const bool has_plast = ( hdr.flags & kLatentFlagHasPlasticity ) != 0u;
    const std::size_t meta_bytes = static_cast<std::size_t>( hdr.slot_count ) * sizeof( LatentSlotMeta );
    const std::size_t mel_bytes =
        static_cast<std::size_t>( hdr.total_mel_frames ) * kLatentMelBins * sizeof( uint16_t );
    const std::size_t plast_bytes =
        has_plast ? ( static_cast<std::size_t>( hdr.slot_count ) * sizeof( LatentSlotPlasticity ) ) : 0u;
    const std::size_t expected_bytes = sizeof( LatentBankHeader ) + meta_bytes + mel_bytes + plast_bytes;
    if ( total_bytes != expected_bytes )
    {
        return make_status( Errc::Invalid, "voice latent bank byte length mismatch" );
    }
    return {};
}

Status validate_slot_meta( const LatentSlotMeta& meta,
                           const uint32_t expected_slot_id,
                           const uint64_t expected_frame_offset ) noexcept
{
    if ( meta.slot_id != expected_slot_id )
    {
        return make_status( Errc::Invalid, "voice latent bank slot_id sequence invalid" );
    }
    if ( meta.frame_count == 0u || meta.frame_count > kLatentMaxFramesPerSlot )
    {
        return make_status( Errc::Invalid, "voice latent bank frame_count out of range" );
    }
    if ( static_cast<uint64_t>( meta.mel_offset_frames ) != expected_frame_offset )
    {
        return make_status( Errc::Invalid, "voice latent bank mel_offset_frames non-contiguous" );
    }
    if ( meta.tone_tag > kLatentMaxToneTag )
    {
        return make_status( Errc::Invalid, "voice latent bank tone_tag out of range" );
    }
    if ( meta.base_gain_q15 > 32767u )
    {
        return make_status( Errc::Invalid, "voice latent bank base_gain_q15 out of range" );
    }
    if ( ( meta.directive_mask & ~( kSlotDirectiveSpeakRespond | kSlotDirectiveSpeakInitiate ) ) != 0u )
    {
        return make_status( Errc::Invalid, "voice latent bank directive_mask invalid" );
    }
    if ( ( meta.flags & ~( kSlotFlagActive | kSlotFlagQuarantined ) ) != 0u )
    {
        return make_status( Errc::Invalid, "voice latent bank slot flags invalid" );
    }
    if ( !std::isfinite( meta.base_score ) || meta.base_score < -1.0f || meta.base_score > 1.0f )
    {
        return make_status( Errc::Invalid, "voice latent bank base_score out of range" );
    }
    if ( !std::isfinite( meta.energy_norm ) || meta.energy_norm < 0.0f || meta.energy_norm > 1.0f )
    {
        return make_status( Errc::Invalid, "voice latent bank energy_norm out of range" );
    }
    if ( !all_bytes_zero( meta.reserved, sizeof( meta.reserved ) ) )
    {
        return make_status( Errc::Invalid, "voice latent bank slot reserved bytes non-zero" );
    }
    return {};
}

Status validate_plasticity( const LatentSlotPlasticity& p ) noexcept
{
    if ( p.weight_q16 < kLatentMinWeightQ16 || p.weight_q16 > kLatentMaxWeightQ16 )
    {
        return make_status( Errc::Invalid, "voice latent bank plasticity weight out of range" );
    }
    if ( p.backoff_stage >= kSlotNegBackoffNs.size() || p.suppressed > 1u || p.reserved != 0u || p.reserved_pad != 0u )
    {
        return make_status( Errc::Invalid, "voice latent bank plasticity fields invalid" );
    }
    return {};
}

Status parse_meta_array( const uint8_t* const data,
                         const uint32_t slot_count,
                         const uint64_t total_mel_frames,
                         std::array<LatentSlotMeta, kLatentBankMaxSlots>& out_meta ) noexcept
{
    uint64_t expected_offset = 0u;
    for ( uint32_t i = 0u; i < slot_count; ++i )
    {
        std::memcpy( &out_meta[i], data + ( static_cast<std::size_t>( i ) * sizeof( LatentSlotMeta ) ),
                     sizeof( LatentSlotMeta ) );
        const Status ms = validate_slot_meta( out_meta[i], i, expected_offset );
        if ( !ms.ok() )
        {
            return ms;
        }
        expected_offset += out_meta[i].frame_count;
    }
    if ( expected_offset != total_mel_frames )
    {
        return make_status( Errc::Invalid, "voice latent bank frame sum mismatch" );
    }
    return {};
}

Status parse_plasticity_array( const uint8_t* const data,
                               const uint32_t slot_count,
                               std::array<LatentSlotPlasticity, kLatentBankMaxSlots>& out_plast ) noexcept
{
    for ( uint32_t i = 0u; i < slot_count; ++i )
    {
        std::memcpy( &out_plast[i], data + ( static_cast<std::size_t>( i ) * sizeof( LatentSlotPlasticity ) ),
                     sizeof( LatentSlotPlasticity ) );
        const Status ps = validate_plasticity( out_plast[i] );
        if ( !ps.ok() )
        {
            return ps;
        }
    }
    return {};
}

bool validate_fp16_buffer_finite( const std::vector<uint16_t>& mel_vals ) noexcept
{
    return std::all_of( mel_vals.begin(), mel_vals.end(), []( const uint16_t h ) noexcept {
        return std::isfinite( fp16_to_float( h ) );
    } );
}

int fsync_retry_eintr( const int fd ) noexcept
{
    int rc = ::fsync( fd );
    while ( rc != 0 && errno == EINTR )
    {
        rc = ::fsync( fd );
    }
    return rc;
}

Status write_all_fd( const int fd, const uint8_t* const data, const std::size_t bytes ) noexcept
{
    std::size_t written = 0u;
    while ( written < bytes )
    {
        const ssize_t n = ::write( fd, data + written, bytes - written );
        if ( n < 0 )
        {
            if ( errno == EINTR )
            {
                continue;
            }
            return errno_status( Errc::Failed, "write failed on latent bank temp file", errno );
        }
        if ( n == 0 )
        {
            return make_status( Errc::Failed, "zero-byte write on latent bank temp file" );
        }
        written += static_cast<std::size_t>( n );
    }
    return {};
}

Status fsync_parent_directory( const std::string& path ) noexcept
{
    const std::size_t slash = path.find_last_of( '/' );
    std::string dir_path {};
    try
    {
        dir_path = ( slash == std::string::npos ) ? "." : ( ( slash == 0u ) ? "/" : path.substr( 0u, slash ) );
    }
    catch ( const std::bad_alloc& )
    {
        return make_status( Errc::NoMemory, "latent bank parent dir path OOM" );
    }
    const int dir_fd = ::open( dir_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC );
    if ( dir_fd < 0 )
    {
        return errno_status( Errc::Failed, "open parent dir failed after latent bank rename", errno );
    }
    const int sync_rc = fsync_retry_eintr( dir_fd );
    const int sync_err = ( sync_rc != 0 ) ? errno : 0;
    (void)::close( dir_fd );
    if ( sync_rc != 0 )
    {
        return errno_status( Errc::Failed, "fsync parent dir failed after latent bank rename", sync_err );
    }
    return {};
}

LatentGateReason check_prosody_gate( const ipc::ProsodyFrame& pf, const bool is_initiate ) noexcept
{
    const bool finite_pf = std::isfinite( pf.f0_hz ) && std::isfinite( pf.energy_dbfs ) &&
                           std::isfinite( pf.speech_rate_sps ) && std::isfinite( pf.vad_prob );
    if ( !finite_pf )
    {
        return LatentGateReason::NonFiniteInput;
    }
    if ( is_initiate && pf.is_speech != 0u && pf.vad_prob > 0.7f )
    {
        return LatentGateReason::HumanSpeaking;
    }
    return LatentGateReason::Allowed;
}

LatentGateReason check_hard_gates( const LatentSteerRequest& req,
                                   const bool loaded,
                                   const uint64_t global_cooldown_until_ns ) noexcept
{
    if ( !loaded )
    {
        return LatentGateReason::BankNotLoaded;
    }
    if ( req.thermal_pause_voice != 0u )
    {
        return LatentGateReason::ThermalPause;
    }
    if ( req.barge_in_latched != 0u )
    {
        return LatentGateReason::BargeInLatched;
    }
    if ( req.bio_phase != ipc::BioPhase::Awake && req.bio_phase != ipc::BioPhase::WakeOnDemand )
    {
        return LatentGateReason::BioPhaseBlocked;
    }
    if ( !std::isfinite( req.bg_channel_margin ) )
    {
        return LatentGateReason::NonFiniteInput;
    }
    const uint8_t dir = req.directive.directive;
    const bool is_respond = ( dir == static_cast<uint8_t>( ipc::ActionDirective::SpeakRespond ) );
    const bool is_initiate = ( dir == static_cast<uint8_t>( ipc::ActionDirective::SpeakInitiate ) );
    if ( !is_respond && !is_initiate )
    {
        return LatentGateReason::NonSpeakingDirective;
    }
    if ( is_initiate && req.now_ns < global_cooldown_until_ns )
    {
        return LatentGateReason::GlobalCooldown;
    }
    if ( is_initiate && req.bg_directive == core::BgActionDirective::kQuietWatch )
    {
        return LatentGateReason::BgQuietWatch;
    }
    if ( is_initiate && req.directive.proactive_allowed != 1u )
    {
        return LatentGateReason::ProactiveDisallowed;
    }
    if ( req.directive.tone_tag > kLatentMaxToneTag )
    {
        return LatentGateReason::InvalidTone;
    }
    if ( req.now_ns < req.directive.ts_mono_ns || ( req.now_ns - req.directive.ts_mono_ns ) > kLatentDirectiveMaxAgeNs )
    {
        return LatentGateReason::StaleDirective;
    }
    if ( req.has_prosody != 0u )
    {
        return check_prosody_gate( req.prosody, is_initiate );
    }
    return LatentGateReason::Allowed;
}

float compute_slot_score( const LatentSlotMeta& meta,
                          const LatentSlotPlasticity& plast,
                          const LatentSteerRequest& req ) noexcept
{
    constexpr float k_q16_scale = 65536.0f;
    constexpr float k_plast_weight = 0.75f;
    const float w_plast = std::clamp( static_cast<float>( plast.weight_q16 ) / k_q16_scale, -1.0f, 1.0f );
    const float s_tone = ( meta.tone_tag == req.directive.tone_tag ) ? 1.0f : 0.0f;
    const float s_scene = ( meta.scene_tag == kLatentSceneAny || meta.scene_tag == req.directive.scene_tag ) ? 0.5f : 0.0f;
    const float s_topic =
        ( req.directive.topic_hash_hint != 0ULL && meta.topic_hash == req.directive.topic_hash_hint ) ? 1.5f : 0.0f;
    const float s_bg = std::clamp( req.bg_channel_margin, -0.5f, 0.5f );
    return meta.base_score + s_tone + s_scene + s_topic + s_bg + ( k_plast_weight * w_plast );
}

float compute_gain_scale( const LatentSlotMeta& meta, const LatentSteerRequest& req ) noexcept
{
    constexpr float k_gain_q15_denom = 32767.0f;
    constexpr float k_min_gain = 0.15f;
    constexpr float k_max_gain = 1.20f;
    float gain = ( static_cast<float>( meta.base_gain_q15 ) / k_gain_q15_denom ) *
                 kToneGainMultipliers[req.directive.tone_tag];
    if ( req.has_prosody != 0u )
    {
        const float mod = std::clamp( 1.0f - ( 0.01f * ( req.prosody.energy_dbfs + 24.0f ) ), 0.70f, 1.25f );
        gain *= mod;
    }
    return std::clamp( gain, k_min_gain, k_max_gain );
}

bool slot_eligible( const LatentSlotMeta& meta,
                    const LatentSlotPlasticity& plast,
                    const uint8_t dir_bit,
                    const uint64_t now_ns ) noexcept
{
    if ( ( meta.flags & kSlotFlagActive ) == 0u || ( meta.flags & kSlotFlagQuarantined ) != 0u )
    {
        return false;
    }
    if ( ( meta.directive_mask & dir_bit ) == 0u )
    {
        return false;
    }
    if ( plast.suppressed != 0u || now_ns < plast.cooldown_until_ns )
    {
        return false;
    }
    return plast.weight_q16 > kLatentMinPlayableWeightQ16;
}

}  // namespace

Status VoiceLatentBank::load_from_memory( const uint8_t* const data, const std::size_t bytes ) noexcept
{
    if ( data == nullptr || bytes < sizeof( LatentBankHeader ) || bytes > kLatentBankMaxFileBytes )
    {
        return make_status( Errc::Invalid, "voice latent bank buffer null or out of range" );
    }
    LatentBankHeader hdr {};
    std::memcpy( &hdr, data, sizeof( LatentBankHeader ) );
    const Status hdr_st = validate_header( hdr, bytes );
    if ( !hdr_st.ok() )
    {
        return hdr_st;
    }
    const std::size_t payload_bytes = bytes - sizeof( LatentBankHeader );
    if ( core::crc32c( data + sizeof( LatentBankHeader ), payload_bytes ) != hdr.crc32c_payload )
    {
        return make_status( Errc::Invalid, "voice latent bank payload crc32c mismatch" );
    }
    std::array<LatentSlotMeta, kLatentBankMaxSlots> staged_meta {};
    std::array<LatentSlotPlasticity, kLatentBankMaxSlots> staged_plast {};
    std::size_t cursor = sizeof( LatentBankHeader );
    const Status ms = parse_meta_array( data + cursor, hdr.slot_count, hdr.total_mel_frames, staged_meta );
    if ( !ms.ok() )
    {
        return ms;
    }
    cursor += static_cast<std::size_t>( hdr.slot_count ) * sizeof( LatentSlotMeta );
    const std::size_t mel_elems = static_cast<std::size_t>( hdr.total_mel_frames ) * kLatentMelBins;
    const std::size_t mel_bytes = mel_elems * sizeof( uint16_t );
    std::vector<uint16_t> staged_mel {};
    try
    {
        staged_mel.resize( mel_elems );
    }
    catch ( const std::bad_alloc& )
    {
        return make_status( Errc::NoMemory, "voice latent bank allocation failed" );
    }
    std::memcpy( staged_mel.data(), data + cursor, mel_bytes );
    cursor += mel_bytes;
    if ( !validate_fp16_buffer_finite( staged_mel ) )
    {
        return make_status( Errc::Invalid, "voice latent bank contains non-finite fp16 mel value" );
    }
    if ( ( hdr.flags & kLatentFlagHasPlasticity ) != 0u )
    {
        const Status ps = parse_plasticity_array( data + cursor, hdr.slot_count, staged_plast );
        if ( !ps.ok() )
        {
            return ps;
        }
    }
    slot_meta_ = staged_meta;
    plasticity_ = staged_plast;
    mel_pool_ = std::move( staged_mel );
    slot_count_ = hdr.slot_count;
    total_mel_frames_ = hdr.total_mel_frames;
    loaded_ = true;
    utterance_active_ = false;
    active_slot_ = kLatentInvalidSlot;
    active_gen_id_ = 0u;
    active_frame_cursor_ = 0u;
    active_gain_scale_ = 0.0f;
    last_played_slot_ = kLatentInvalidSlot;
    consecutive_neg_rewards_ = 0u;
    global_cooldown_until_ns_ = 0u;
    stdp_blocked_self_voice_ = 0u;
    return {};
}

Status VoiceLatentBank::load_from_file( const std::string& path ) noexcept
{
    if ( path.empty() )
    {
        return make_status( Errc::Invalid, "voice latent bank path empty" );
    }
    std::vector<uint8_t> raw {};
    try
    {
        const Status rd = core::read_file_bytes( path, raw, sizeof( LatentBankHeader ), kLatentBankMaxFileBytes );
        if ( !rd.ok() )
        {
            return rd;
        }
    }
    catch ( const std::bad_alloc& )
    {
        return make_status( Errc::NoMemory, "voice latent bank file read OOM" );
    }
    return load_from_memory( raw.data(), raw.size() );
}

Status VoiceLatentBank::serialize_to_bytes( std::vector<uint8_t>& out_bytes,
                                            const bool include_plasticity,
                                            const uint64_t created_epoch_s ) const noexcept
{
    if ( !loaded_ || slot_count_ < kLatentBankMinSlots )
    {
        return make_status( Errc::Invalid, "voice latent bank not loaded" );
    }
    const std::size_t meta_bytes = static_cast<std::size_t>( slot_count_ ) * sizeof( LatentSlotMeta );
    const std::size_t mel_bytes = mel_pool_.size() * sizeof( uint16_t );
    const std::size_t plast_bytes =
        include_plasticity ? ( static_cast<std::size_t>( slot_count_ ) * sizeof( LatentSlotPlasticity ) ) : 0u;
    const std::size_t total_bytes = sizeof( LatentBankHeader ) + meta_bytes + mel_bytes + plast_bytes;
    std::vector<uint8_t> staged {};
    try
    {
        staged.resize( total_bytes, 0u );
    }
    catch ( const std::bad_alloc& )
    {
        return make_status( Errc::NoMemory, "voice latent bank serialize OOM" );
    }
    std::size_t cursor = sizeof( LatentBankHeader );
    std::memcpy( staged.data() + cursor, slot_meta_.data(), meta_bytes );
    cursor += meta_bytes;
    std::memcpy( staged.data() + cursor, mel_pool_.data(), mel_bytes );
    cursor += mel_bytes;
    if ( include_plasticity )
    {
        std::memcpy( staged.data() + cursor, plasticity_.data(), plast_bytes );
    }
    LatentBankHeader hdr {};
    hdr.magic = kLatentBankMagic;
    hdr.version = kLatentBankFormatVersion;
    hdr.endian_marker = kLatentBankEndianMarker;
    hdr.slot_count = slot_count_;
    hdr.mel_bins = kLatentMelBins;
    hdr.max_frames = kLatentMaxFramesPerSlot;
    hdr.flags = include_plasticity ? kLatentFlagHasPlasticity : 0u;
    hdr.total_mel_frames = total_mel_frames_;
    hdr.created_epoch_s = created_epoch_s;
    hdr.crc32c_payload = core::crc32c( staged.data() + sizeof( LatentBankHeader ), total_bytes - sizeof( LatentBankHeader ) );
    hdr.crc32c_header = core::crc32c( &hdr, offsetof( LatentBankHeader, crc32c_header ) );
    std::memcpy( staged.data(), &hdr, sizeof( LatentBankHeader ) );
    out_bytes = std::move( staged );
    return {};
}

Status VoiceLatentBank::save_to_file( const std::string& path,
                                      const bool include_plasticity,
                                      const uint64_t created_epoch_s ) const noexcept
{
    if ( path.empty() )
    {
        return make_status( Errc::Invalid, "voice latent bank save path empty" );
    }
    std::vector<uint8_t> bytes {};
    const Status ser = serialize_to_bytes( bytes, include_plasticity, created_epoch_s );
    if ( !ser.ok() )
    {
        return ser;
    }
    std::string tmp_path {};
    try
    {
        tmp_path = path + ".tmp.XXXXXX";
    }
    catch ( const std::bad_alloc& )
    {
        return make_status( Errc::NoMemory, "voice latent bank tmp path OOM" );
    }
    const int fd = ::mkostemp( tmp_path.data(), O_CLOEXEC );
    if ( fd < 0 )
    {
        return errno_status( Errc::Failed, "mkostemp failed for latent bank", errno );
    }
    (void)::fchmod( fd, 0640 );
    const Status wr = write_all_fd( fd, bytes.data(), bytes.size() );
    const int sync_rc = wr.ok() ? fsync_retry_eintr( fd ) : -1;
    const int sync_err = ( wr.ok() && sync_rc != 0 ) ? errno : 0;
    const int close_rc = ::close( fd );
    const int close_err = ( close_rc != 0 ) ? errno : 0;
    if ( !wr.ok() || sync_rc != 0 || close_rc != 0 )
    {
        (void)::unlink( tmp_path.c_str() );
        if ( !wr.ok() )
        {
            return wr;
        }
        return errno_status( Errc::Failed, "fsync or close failed on latent bank temp file",
                             ( sync_rc != 0 ) ? sync_err : close_err );
    }
    if ( ::rename( tmp_path.c_str(), path.c_str() ) != 0 )
    {
        const int ren_err = errno;
        (void)::unlink( tmp_path.c_str() );
        return errno_status( Errc::Failed, "atomic rename failed on latent bank file", ren_err );
    }
    return fsync_parent_directory( path );
}

Status VoiceLatentBank::steer_and_begin( const LatentSteerRequest& req, LatentSteerDecision& out_decision ) noexcept
{
    const LatentGateReason gate = check_hard_gates( req, loaded_, global_cooldown_until_ns_ );
    if ( gate != LatentGateReason::Allowed )
    {
        gate_denials_ = saturating_inc_u64( gate_denials_ );
        out_decision.slot_index = kLatentInvalidSlot;
        out_decision.frame_count = 0u;
        out_decision.gen_id = 0u;
        out_decision.score = 0.0f;
        out_decision.gain_scale = 0.0f;
        out_decision.reason = gate;
        return make_status( Errc::Busy, "voice latent bank gate denied" );
    }
    const uint8_t dir_bit = static_cast<uint8_t>( 1u << req.directive.directive );
    uint32_t best_slot = kLatentInvalidSlot;
    float best_score = -std::numeric_limits<float>::infinity();
    for ( uint32_t i = 0u; i < slot_count_; ++i )
    {
        if ( !slot_eligible( slot_meta_[i], plasticity_[i], dir_bit, req.now_ns ) )
        {
            continue;
        }
        const float score = compute_slot_score( slot_meta_[i], plasticity_[i], req );
        if ( score > best_score )
        {
            best_score = score;
            best_slot = i;
        }
    }
    if ( best_slot == kLatentInvalidSlot )
    {
        gate_denials_ = saturating_inc_u64( gate_denials_ );
        out_decision.slot_index = kLatentInvalidSlot;
        out_decision.frame_count = 0u;
        out_decision.gen_id = 0u;
        out_decision.score = 0.0f;
        out_decision.gain_scale = 0.0f;
        out_decision.reason = LatentGateReason::NoEligibleSlot;
        return make_status( Errc::Absent, "no eligible voice latent slot" );
    }
    const float gain_scale = compute_gain_scale( slot_meta_[best_slot], req );
    utterance_active_ = true;
    active_slot_ = best_slot;
    active_gen_id_ = req.directive.gen_id;
    active_frame_cursor_ = 0u;
    active_gain_scale_ = gain_scale;
    last_played_slot_ = best_slot;
    plasticity_[best_slot].play_count = saturating_inc_u32( plasticity_[best_slot].play_count );
    utterances_started_ = saturating_inc_u64( utterances_started_ );

    out_decision.slot_index = best_slot;
    out_decision.frame_count = slot_meta_[best_slot].frame_count;
    out_decision.gen_id = req.directive.gen_id;
    out_decision.score = best_score;
    out_decision.gain_scale = gain_scale;
    out_decision.reason = LatentGateReason::Allowed;
    return {};
}

Status VoiceLatentBank::peek_mel_frame( const uint32_t gen_id,
                                        const uint16_t*& out_mel_100_fp16,
                                        float& out_gain_scale ) noexcept
{
    if ( !loaded_ || !utterance_active_ || active_slot_ >= slot_count_ || gen_id != active_gen_id_ )
    {
        leak_blocked_count_ = saturating_inc_u64( leak_blocked_count_ );
        return make_status( Errc::Invalid, "voice latent bank gate closed or gen_id mismatch" );
    }
    const LatentSlotMeta& meta = slot_meta_[active_slot_];
    if ( active_frame_cursor_ >= meta.frame_count )
    {
        utterance_active_ = false;
        active_slot_ = kLatentInvalidSlot;
        leak_blocked_count_ = saturating_inc_u64( leak_blocked_count_ );
        return make_status( Errc::Invalid, "voice latent bank utterance already exhausted" );
    }
    const std::size_t frame_index = static_cast<std::size_t>( meta.mel_offset_frames ) + active_frame_cursor_;
    const std::size_t elem_offset = frame_index * kLatentMelBins;
    if ( elem_offset + kLatentMelBins > mel_pool_.size() )
    {
        utterance_active_ = false;
        active_slot_ = kLatentInvalidSlot;
        return make_status( Errc::Invalid, "voice latent bank mel pool bounds error" );
    }
    out_mel_100_fp16 = mel_pool_.data() + elem_offset;
    out_gain_scale = active_gain_scale_;
    return {};
}

Status VoiceLatentBank::peek_mel_window( const uint32_t gen_id,
                                         const uint32_t past_frames,
                                         const uint32_t batch_frames,
                                         const uint32_t future_frames,
                                         uint16_t* const out_window_fp16,
                                         const std::size_t out_cap_elems,
                                         uint32_t& out_valid_frames,
                                         float& out_gain_scale ) noexcept
{
    if ( !loaded_ || !utterance_active_ || active_slot_ >= slot_count_ || gen_id != active_gen_id_ )
    {
        leak_blocked_count_ = saturating_inc_u64( leak_blocked_count_ );
        return make_status( Errc::Invalid, "voice latent bank gate closed or gen_id mismatch" );
    }
    if ( batch_frames == 0u || out_window_fp16 == nullptr )
        return make_status( Errc::Invalid, "voice latent bank peek_mel_window invalid arguments" );

    const std::size_t total_frames =
        static_cast<std::size_t>( past_frames ) + static_cast<std::size_t>( batch_frames ) +
        static_cast<std::size_t>( future_frames );
    const std::size_t required_elems = total_frames * kLatentMelBins;
    if ( out_cap_elems < required_elems )
        return make_status( Errc::Invalid, "voice latent bank window output buffer too small" );

    const LatentSlotMeta& meta = slot_meta_[active_slot_];
    if ( active_frame_cursor_ >= meta.frame_count )
    {
        utterance_active_ = false;
        active_slot_ = kLatentInvalidSlot;
        leak_blocked_count_ = saturating_inc_u64( leak_blocked_count_ );
        return make_status( Errc::Invalid, "voice latent bank utterance already exhausted" );
    }

    const std::size_t slot_end_frame = static_cast<std::size_t>( meta.mel_offset_frames ) + meta.frame_count;
    if ( ( slot_end_frame * kLatentMelBins ) > mel_pool_.size() )
    {
        utterance_active_ = false;
        active_slot_ = kLatentInvalidSlot;
        return make_status( Errc::Invalid, "voice latent bank mel pool bounds error" );
    }

    const int64_t last_frame = static_cast<int64_t>( meta.frame_count - 1u );
    const int64_t base_cursor = static_cast<int64_t>( active_frame_cursor_ ) - static_cast<int64_t>( past_frames );
    for ( std::size_t t = 0u; t < total_frames; ++t )
    {
        const int64_t rel = base_cursor + static_cast<int64_t>( t );
        const uint32_t clamped = static_cast<uint32_t>( std::clamp<int64_t>( rel, 0LL, last_frame ) );
        const std::size_t src_elem = ( static_cast<std::size_t>( meta.mel_offset_frames ) + clamped ) * kLatentMelBins;
        std::memcpy( out_window_fp16 + ( t * kLatentMelBins ), mel_pool_.data() + src_elem,
                     kLatentMelBins * sizeof( uint16_t ) );
    }

    const uint32_t remaining = static_cast<uint32_t>( meta.frame_count ) - active_frame_cursor_;
    out_valid_frames = std::min( batch_frames, remaining );
    out_gain_scale = active_gain_scale_;
    return {};
}

Status VoiceLatentBank::commit_mel_frame( const uint32_t gen_id, bool& out_done ) noexcept
{
    if ( !loaded_ || !utterance_active_ || active_slot_ >= slot_count_ || gen_id != active_gen_id_ )
    {
        leak_blocked_count_ = saturating_inc_u64( leak_blocked_count_ );
        return make_status( Errc::Invalid, "voice latent bank commit gate closed or gen_id mismatch" );
    }
    const LatentSlotMeta& meta = slot_meta_[active_slot_];
    if ( active_frame_cursor_ >= meta.frame_count )
    {
        utterance_active_ = false;
        active_slot_ = kLatentInvalidSlot;
        return make_status( Errc::Invalid, "voice latent bank commit cursor exhausted" );
    }
    ++active_frame_cursor_;
    frames_emitted_ = saturating_inc_u64( frames_emitted_ );
    const bool done = ( active_frame_cursor_ >= meta.frame_count );
    out_done = done;
    if ( done )
    {
        utterance_active_ = false;
        active_slot_ = kLatentInvalidSlot;
    }
    return {};
}

Status VoiceLatentBank::next_mel_frame( const uint32_t gen_id,
                                        const uint16_t*& out_mel_100_fp16,
                                        float& out_gain_scale,
                                        bool& out_done ) noexcept
{
    const Status pk = peek_mel_frame( gen_id, out_mel_100_fp16, out_gain_scale );
    if ( !pk.ok() )
    {
        return pk;
    }
    return commit_mel_frame( gen_id, out_done );
}

void VoiceLatentBank::abort_utterance( const uint64_t now_ns ) noexcept
{
    (void)now_ns;
    utterance_active_ = false;
    active_slot_ = kLatentInvalidSlot;
    active_gen_id_ = 0u;
    active_frame_cursor_ = 0u;
    active_gain_scale_ = 0.0f;
}

Status VoiceLatentBank::apply_social_reward( const ipc::EventSocialReward& reward, const uint32_t slot_id ) noexcept
{
    if ( !loaded_ || slot_id >= slot_count_ )
    {
        return make_status( Errc::Invalid, "voice latent bank invalid slot_id for reward" );
    }
    if ( reward.episode_id == 0ULL )
    {
        return make_status( Errc::Invalid, "voice latent bank reward episode_id zero" );
    }
    LatentSlotPlasticity& p = plasticity_[slot_id];
    if ( p.last_episode_id != 0ULL && reward.episode_id == p.last_episode_id )
    {
        return make_status( Errc::Invalid, "voice latent bank duplicate reward episode_id" );
    }
    const int32_t delta = std::clamp( reward.da_social_q16, -kLatentMaxDaDeltaQ16, kLatentMaxDaDeltaQ16 );
    const int64_t sum = static_cast<int64_t>( p.weight_q16 ) + static_cast<int64_t>( delta );
    const int32_t clamped_w =
        static_cast<int32_t>( std::clamp<int64_t>( sum, kLatentMinWeightQ16, kLatentMaxWeightQ16 ) );
    p.weight_q16 = clamped_w;
    p.last_episode_id = reward.episode_id;

    if ( delta < 0 )
    {
        p.neg_reward_count = saturating_inc_u32( p.neg_reward_count );
        const uint8_t max_stage = static_cast<uint8_t>( kSlotNegBackoffNs.size() - 1u );
        if ( p.backoff_stage < max_stage )
        {
            ++p.backoff_stage;
        }
        p.cooldown_until_ns = saturating_add_u64( reward.ts_mono_ns, kSlotNegBackoffNs[p.backoff_stage] );
        if ( clamped_w <= kLatentSuppressThresholdQ16 )
        {
            p.suppressed = 1u;
        }
        consecutive_neg_rewards_ = saturating_inc_u32( consecutive_neg_rewards_ );
        if ( consecutive_neg_rewards_ >= kLatentMaxConsecutiveNegRewards )
        {
            global_cooldown_until_ns_ = saturating_add_u64( reward.ts_mono_ns, kLatentGlobalCooldownNs );
        }
        return {};
    }
    if ( delta > 0 )
    {
        p.pos_reward_count = saturating_inc_u32( p.pos_reward_count );
        if ( p.backoff_stage > 0u )
        {
            --p.backoff_stage;
        }
        if ( clamped_w > kLatentUnsuppressThresholdQ16 )
        {
            p.suppressed = 0u;
        }
        consecutive_neg_rewards_ = 0u;
    }
    return {};
}

Status VoiceLatentBank::apply_social_reward_last( const ipc::EventSocialReward& reward ) noexcept
{
    if ( last_played_slot_ == kLatentInvalidSlot )
    {
        return make_status( Errc::Absent, "no previous utterance slot for social reward" );
    }
    return apply_social_reward( reward, last_played_slot_ );
}

Status VoiceLatentBank::apply_social_reward_checked( const ipc::EventSocialReward& reward,
                                                     const uint32_t slot_id,
                                                     const bool is_self_voice ) noexcept
{
    if ( !loaded_ || slot_id >= slot_count_ )
    {
        return make_status( Errc::Invalid, "voice latent bank invalid slot_id for reward" );
    }
    if ( reward.episode_id == 0ULL )
    {
        return make_status( Errc::Invalid, "voice latent bank reward episode_id zero" );
    }
    if ( is_self_voice )
    {
        ++stdp_blocked_self_voice_;
        return {};
    }
    return apply_social_reward( reward, slot_id );
}

Status VoiceLatentBank::apply_social_reward_last_checked( const ipc::EventSocialReward& reward,
                                                          const bool is_self_voice ) noexcept
{
    if ( last_played_slot_ == kLatentInvalidSlot )
    {
        return make_status( Errc::Absent, "no previous utterance slot for social reward" );
    }
    return apply_social_reward_checked( reward, last_played_slot_, is_self_voice );
}

Status VoiceLatentBank::set_slot_quarantined( const uint32_t slot_id, const bool quarantined ) noexcept
{
    if ( !loaded_ || slot_id >= slot_count_ )
    {
        return make_status( Errc::Invalid, "voice latent bank invalid slot_id for quarantine" );
    }
    if ( quarantined )
    {
        slot_meta_[slot_id].flags = static_cast<uint8_t>( slot_meta_[slot_id].flags | kSlotFlagQuarantined );
        return {};
    }
    slot_meta_[slot_id].flags = static_cast<uint8_t>( slot_meta_[slot_id].flags & ~kSlotFlagQuarantined );
    return {};
}

void VoiceLatentBank::reset_plasticity() noexcept
{
    std::fill( plasticity_.begin(), plasticity_.end(), LatentSlotPlasticity {} );
    consecutive_neg_rewards_ = 0u;
    global_cooldown_until_ns_ = 0u;
    stdp_blocked_self_voice_ = 0u;
}

bool VoiceLatentBank::loaded() const noexcept
{
    return loaded_;
}

uint32_t VoiceLatentBank::slot_count() const noexcept
{
    return slot_count_;
}

bool VoiceLatentBank::utterance_active() const noexcept
{
    return utterance_active_;
}

uint32_t VoiceLatentBank::active_slot() const noexcept
{
    return utterance_active_ ? active_slot_ : kLatentInvalidSlot;
}

uint32_t VoiceLatentBank::active_frame_cursor() const noexcept
{
    return utterance_active_ ? active_frame_cursor_ : 0u;
}

uint64_t VoiceLatentBank::active_utterance_seq() const noexcept
{
    return utterance_active_ ? utterances_started_ : 0uLL;
}

uint32_t VoiceLatentBank::last_played_slot() const noexcept
{
    return last_played_slot_;
}

Status VoiceLatentBank::slot_meta( const uint32_t slot_id, LatentSlotMeta& out_meta ) const noexcept
{
    if ( !loaded_ || slot_id >= slot_count_ )
    {
        return make_status( Errc::Invalid, "voice latent bank slot_meta out of range" );
    }
    out_meta = slot_meta_[slot_id];
    return {};
}

Status VoiceLatentBank::slot_plasticity( const uint32_t slot_id, LatentSlotPlasticity& out_plast ) const noexcept
{
    if ( !loaded_ || slot_id >= slot_count_ )
    {
        return make_status( Errc::Invalid, "voice latent bank slot_plasticity out of range" );
    }
    out_plast = plasticity_[slot_id];
    return {};
}

LatentBankStats VoiceLatentBank::stats() const noexcept
{
    LatentBankStats st {};
    st.slot_count = slot_count_;
    for ( uint32_t i = 0u; i < slot_count_; ++i )
    {
        if ( plasticity_[i].suppressed != 0u )
        {
            ++st.suppressed_slots;
        }
        if ( ( slot_meta_[i].flags & kSlotFlagQuarantined ) != 0u )
        {
            ++st.quarantined_slots;
        }
    }
    st.consecutive_neg_rewards = consecutive_neg_rewards_;
    st.utterances_started = utterances_started_;
    st.frames_emitted = frames_emitted_;
    st.gate_denials = gate_denials_;
    st.leak_blocked_count = leak_blocked_count_;
    st.global_cooldown_until_ns = global_cooldown_until_ns_;
    st.stdp_blocked_self_voice = stdp_blocked_self_voice_;
    return st;
}

Status synthesize_next_hop( VoiceLatentBank& bank,
                            VocosIstft& istft,
                            const uint32_t gen_id,
                            const VocosFrameSynthFn synth_fn,
                            void* const synth_ctx,
                            float* const out_hop_256,
                            const std::size_t out_cap,
                            bool& out_done ) noexcept
{
    if ( synth_fn == nullptr || out_hop_256 == nullptr || out_cap < kVocosHopSize )
    {
        return make_status( Errc::Invalid, "synthesize_next_hop invalid arguments" );
    }
    const uint16_t* mel_ptr = nullptr;
    float gain_scale = 0.0f;
    const Status peek_st = bank.peek_mel_frame( gen_id, mel_ptr, gain_scale );
    if ( !peek_st.ok() )
    {
        return peek_st;
    }
    std::array<uint16_t, kVocosFreqBins> mag_fp16 {};
    std::array<uint16_t, kVocosFreqBins> phase_fp16 {};
    const Status synth_st = synth_fn( synth_ctx, mel_ptr, gain_scale, mag_fp16.data(), phase_fp16.data() );
    if ( !synth_st.ok() )
    {
        return synth_st;
    }
    const Status istft_st =
        istft.synthesize_mag_phase_fp16( mag_fp16.data(), phase_fp16.data(), kVocosFreqBins, out_hop_256, out_cap );
    if ( !istft_st.ok() )
    {
        return istft_st;
    }
    return bank.commit_mel_frame( gen_id, out_done );
}

Status synthesize_next_hop_window( VoiceLatentBank& bank,
                                   VocosIstft& istft,
                                   VocosBatchCache& cache,
                                   const uint32_t gen_id,
                                   const uint32_t batch_frames,
                                   const VocosWindowSynthFn synth_fn,
                                   void* const synth_ctx,
                                   float* const out_hop_256,
                                   const std::size_t out_cap,
                                   bool& out_done ) noexcept
{
    if ( synth_fn == nullptr || out_hop_256 == nullptr || out_cap < kVocosHopSize || batch_frames == 0u ||
         batch_frames > kVocosBatchMaxFrames )
    {
        cache.reset();
        return make_status( Errc::Invalid, "synthesize_next_hop_window invalid arguments" );
    }

    const uint32_t cur_slot = bank.active_slot();
    const uint32_t cur_cursor = bank.active_frame_cursor();
    const uint64_t cur_seq = bank.active_utterance_seq();
    const bool cache_hit = bank.utterance_active() && cache.valid && cache.gen_id == gen_id &&
                           cache.slot_index == cur_slot && cache.utterance_seq == cur_seq &&
                           cache.batch_size == batch_frames && cur_cursor >= cache.start_frame &&
                           ( cur_cursor - cache.start_frame ) < cache.valid_frames;

    std::size_t frame_offset = 0u;
    uint32_t valid_frames = cache.valid_frames;
    if ( cache_hit )
    {
        frame_offset = static_cast<std::size_t>( cur_cursor - cache.start_frame );
    }
    else
    {
        cache.reset();
        float gain_scale = 0.0f;
        const Status peek_st = bank.peek_mel_window( gen_id, kVocosBatchContextPad, batch_frames,
                                                     kVocosBatchContextPad, cache.mel_window_fp16.data(),
                                                     cache.mel_window_fp16.size(), valid_frames, gain_scale );
        if ( !peek_st.ok() )
            return peek_st;

        const std::size_t input_frames = static_cast<std::size_t>( kVocosBatchTotalPad ) + batch_frames;
        const std::size_t out_elems = static_cast<std::size_t>( batch_frames ) * kVocosFreqBins;
        const Status synth_st = synth_fn( synth_ctx, cache.mel_window_fp16.data(), input_frames, gain_scale,
                                          cache.mag_fp16.data(), out_elems, cache.phase_fp16.data(), out_elems );
        if ( !synth_st.ok() )
            return synth_st;
    }

    std::array<float, kVocosHopSize> tmp_hop {};
    const std::size_t bin_offset = frame_offset * kVocosFreqBins;
    const Status istft_st = istft.synthesize_mag_phase_fp16(
        cache.mag_fp16.data() + bin_offset, cache.phase_fp16.data() + bin_offset, kVocosFreqBins,
        tmp_hop.data(), tmp_hop.size() );
    if ( !istft_st.ok() )
    {
        cache.reset();
        return istft_st;
    }

    bool done = false;
    const Status commit_st = bank.commit_mel_frame( gen_id, done );
    if ( !commit_st.ok() )
    {
        cache.reset();
        return commit_st;
    }

    std::memcpy( out_hop_256, tmp_hop.data(), kVocosHopSize * sizeof( float ) );
    out_done = done;
    if ( done || ( frame_offset + 1u ) >= valid_frames )
    {
        cache.reset();
        return {};
    }
    if ( !cache_hit )
    {
        cache.utterance_seq = cur_seq;
        cache.gen_id = gen_id;
        cache.slot_index = cur_slot;
        cache.start_frame = cur_cursor;
        cache.valid_frames = valid_frames;
        cache.batch_size = batch_frames;
        cache.valid = true;
    }
    return {};
}

}  // namespace light_ai::audio
