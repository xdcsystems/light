// SPDX-License-Identifier: MIT
// include/audio/voice_latent_bank.hpp
// Producer A textless voice latent bank (16-64 slots of 100-bin IEEE-754 fp16 Mel frames)
// steered by low-rate CuratorDirectivePayload + BgActionDirective + EventSocialReward,
// with fail-closed negative training and anti-leakage gating.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "audio/vocos_istft.hpp"
#include "core/bg_action_directive.hpp"
#include "core/ipc_contracts.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace light_ai::audio
{

inline constexpr uint32_t kLatentBankMagic = 0x564C4231u;  // "VLB1"
inline constexpr uint32_t kLatentBankFormatVersion = 1u;
inline constexpr uint16_t kLatentBankEndianMarker = 0x1234u;
inline constexpr uint32_t kLatentBankMinSlots = 16u;
inline constexpr uint32_t kLatentBankMaxSlots = 64u;
inline constexpr uint32_t kLatentMelBins = 100u;
inline constexpr uint32_t kLatentMaxFramesPerSlot = 512u;
inline constexpr uint32_t kLatentInvalidSlot = 0xFFFFFFFFu;
inline constexpr uint8_t kLatentMaxToneTag = 4u;
inline constexpr uint8_t kLatentSceneAny = 0xFFu;

inline constexpr uint32_t kVocosBatchContextPad = 27u;
inline constexpr uint32_t kVocosBatchTotalPad = 2u * kVocosBatchContextPad;
inline constexpr uint32_t kVocosBatchMaxFrames = 32u;
inline constexpr uint32_t kVocosBatchMaxWindowFrames = kVocosBatchTotalPad + kVocosBatchMaxFrames;

inline constexpr uint32_t kLatentFlagHasPlasticity = 1u << 0u;
inline constexpr uint8_t kSlotFlagActive = 1u << 0u;
inline constexpr uint8_t kSlotFlagQuarantined = 1u << 1u;
inline constexpr uint8_t kSlotDirectiveSpeakRespond = 1u << 1u;
inline constexpr uint8_t kSlotDirectiveSpeakInitiate = 1u << 2u;

inline constexpr int32_t kLatentMaxDaDeltaQ16 = 16384;          // +/-0.25 in Q16
inline constexpr int32_t kLatentMinWeightQ16 = -65536;         // -1.0 in Q16
inline constexpr int32_t kLatentMaxWeightQ16 = 65536;          // +1.0 in Q16
inline constexpr int32_t kLatentMinPlayableWeightQ16 = -16384; // -0.25 in Q16
inline constexpr int32_t kLatentSuppressThresholdQ16 = -32768; // -0.50 in Q16
inline constexpr int32_t kLatentUnsuppressThresholdQ16 = -16384;  // -0.25 hysteresis
inline constexpr uint32_t kLatentMaxConsecutiveNegRewards = 3u;
inline constexpr uint64_t kLatentDirectiveMaxAgeNs = 2000000000ULL;    // 2 s
inline constexpr uint64_t kLatentGlobalCooldownNs = 300000000000ULL;   // 5 min

struct alignas( 8 ) LatentBankHeader
{
    uint32_t magic;
    uint32_t version;
    uint16_t endian_marker;
    uint16_t reserved_hdr;
    uint32_t slot_count;
    uint32_t mel_bins;
    uint32_t max_frames;
    uint32_t flags;
    uint32_t reserved_pad;
    uint64_t total_mel_frames;
    uint64_t created_epoch_s;
    uint32_t crc32c_payload;
    uint32_t crc32c_header;
    uint8_t reserved[8];
};
static_assert( sizeof( LatentBankHeader ) == 64u );
static_assert( offsetof( LatentBankHeader, crc32c_header ) == 52u );
static_assert( std::is_trivially_copyable_v<LatentBankHeader> );

struct alignas( 8 ) LatentSlotMeta
{
    uint64_t topic_hash;
    uint32_t slot_id;
    uint32_t mel_offset_frames;
    float base_score;
    float energy_norm;
    uint16_t frame_count;
    uint16_t base_gain_q15;
    uint8_t tone_tag;
    uint8_t scene_tag;
    uint8_t directive_mask;
    uint8_t flags;
    uint8_t reserved[32];
};
static_assert( sizeof( LatentSlotMeta ) == 64u );
static_assert( std::is_trivially_copyable_v<LatentSlotMeta> );

struct alignas( 8 ) LatentSlotPlasticity
{
    uint64_t cooldown_until_ns;
    uint64_t last_episode_id;
    int32_t weight_q16;
    uint32_t play_count;
    uint32_t pos_reward_count;
    uint32_t neg_reward_count;
    uint8_t backoff_stage;
    uint8_t suppressed;
    uint16_t reserved;
    uint32_t reserved_pad;
};
static_assert( sizeof( LatentSlotPlasticity ) == 40u );
static_assert( std::is_trivially_copyable_v<LatentSlotPlasticity> );

inline constexpr std::size_t kLatentBankMaxFileBytes =
    sizeof( LatentBankHeader ) + ( kLatentBankMaxSlots * sizeof( LatentSlotMeta ) ) +
    ( static_cast<std::size_t>( kLatentBankMaxSlots ) * kLatentMaxFramesPerSlot * kLatentMelBins * sizeof( uint16_t ) ) +
    ( kLatentBankMaxSlots * sizeof( LatentSlotPlasticity ) );

enum class LatentGateReason : uint8_t
{
    Allowed = 0,
    BankNotLoaded = 1,
    NonSpeakingDirective = 2,
    ProactiveDisallowed = 3,
    BioPhaseBlocked = 4,
    BgQuietWatch = 5,
    ThermalPause = 6,
    BargeInLatched = 7,
    GlobalCooldown = 8,
    StaleDirective = 9,
    InvalidTone = 10,
    HumanSpeaking = 11,
    NonFiniteInput = 12,
    NoEligibleSlot = 13,
};

struct LatentSteerRequest
{
    ipc::CuratorDirectivePayload directive {};
    ipc::BioPhase bio_phase { ipc::BioPhase::Awake };
    core::BgActionDirective bg_directive { core::BgActionDirective::kNone };
    float bg_channel_margin { 0.0f };
    uint64_t now_ns { 0u };
    uint8_t thermal_pause_voice { 0u };
    uint8_t barge_in_latched { 0u };
    uint8_t has_prosody { 0u };
    uint8_t pad { 0u };
    ipc::ProsodyFrame prosody {};
};

struct LatentSteerDecision
{
    uint32_t slot_index { kLatentInvalidSlot };
    uint32_t frame_count { 0u };
    uint32_t gen_id { 0u };
    float score { 0.0f };
    float gain_scale { 0.0f };
    LatentGateReason reason { LatentGateReason::BankNotLoaded };
};

struct LatentBankStats
{
    uint32_t slot_count { 0u };
    uint32_t suppressed_slots { 0u };
    uint32_t quarantined_slots { 0u };
    uint32_t consecutive_neg_rewards { 0u };
    uint64_t utterances_started { 0u };
    uint64_t frames_emitted { 0u };
    uint64_t gate_denials { 0u };
    uint64_t leak_blocked_count { 0u };
    uint64_t global_cooldown_until_ns { 0u };
    uint64_t stdp_blocked_self_voice { 0u };
};

// Callback mapping one 100-bin FP16 Mel frame + gain scale into Vocos 513-bin FP16 log-mag and phase.
using VocosFrameSynthFn = Status ( * )( void* ctx,
                                        const uint16_t* mel_100_fp16,
                                        float gain_scale,
                                        uint16_t* out_mag_513_fp16,
                                        uint16_t* out_phase_513_fp16 ) noexcept;

// Callback mapping a (54 + N)-frame Mel-100 FP16 context window + gain scale into N frame-major
// 513-bin FP16 log-mag and phase frames (output frame n corresponds to input frame 27 + n).
using VocosWindowSynthFn = Status ( * )( void* ctx,
                                         const uint16_t* mel_frames_fp16,
                                         std::size_t frame_count,
                                         float gain_scale,
                                         uint16_t* out_mag_fp16,
                                         std::size_t out_mag_elems,
                                         uint16_t* out_phase_fp16,
                                         std::size_t out_phase_elems ) noexcept;

// Zero-heap fixed-capacity cache holding one synthesized N-frame Vocos batch (up to N = 32).
// Must be reset on barge-in, thermal pause, new phrase, gen_id change, model unload, and error.
struct VocosBatchCache
{
    void reset() noexcept
    {
        valid = false;
        gen_id = 0u;
        slot_index = kLatentInvalidSlot;
        start_frame = 0u;
        valid_frames = 0u;
        batch_size = 0u;
        utterance_seq = 0uLL;
    }

    std::array<uint16_t, static_cast<std::size_t>( kVocosBatchMaxWindowFrames ) * kLatentMelBins> mel_window_fp16 {};
    std::array<uint16_t, static_cast<std::size_t>( kVocosBatchMaxFrames ) * kVocosFreqBins> mag_fp16 {};
    std::array<uint16_t, static_cast<std::size_t>( kVocosBatchMaxFrames ) * kVocosFreqBins> phase_fp16 {};
    uint64_t utterance_seq { 0uLL };
    uint32_t gen_id { 0u };
    uint32_t slot_index { kLatentInvalidSlot };
    uint32_t start_frame { 0u };
    uint32_t valid_frames { 0u };
    uint32_t batch_size { 0u };
    bool valid { false };
};

class VoiceLatentBank : private NonMovable<VoiceLatentBank>
{
public:
    VoiceLatentBank() noexcept = default;

    // Loads and validates a binary latent bank from memory (atomic swap; zero mutation on error).
    // Resets active utterance and negative-training streak/cooldown on a successful fresh load.
    Status load_from_memory( const uint8_t* data, std::size_t bytes ) noexcept;

    // Loads and validates a binary latent bank from disk via core::read_file_bytes (zero mutation on error).
    Status load_from_file( const std::string& path ) noexcept;

    // Serializes the currently loaded bank to a byte buffer (zero mutation of out_bytes on error).
    Status serialize_to_bytes( std::vector<uint8_t>& out_bytes,
                               bool include_plasticity = true,
                               uint64_t created_epoch_s = 0u ) const noexcept;

    // Atomically saves the loaded bank to disk via unique temp file + fsync + rename + dir fsync.
    Status save_to_file( const std::string& path,
                         bool include_plasticity = true,
                         uint64_t created_epoch_s = 0u ) const noexcept;

    // Evaluates hard anti-leakage gates and deterministically selects a slot to stream.
    // Zero heap allocation; on denial sets out_decision.reason with zero internal utterance mutation.
    Status steer_and_begin( const LatentSteerRequest& req, LatentSteerDecision& out_decision ) noexcept;

    // Peeks the current 100-bin FP16 Mel frame without advancing cursor or counters.
    // Fails closed and increments leak_blocked_count if no gate is open or gen_id mismatches.
    Status peek_mel_frame( uint32_t gen_id,
                           const uint16_t*& out_mel_100_fp16,
                           float& out_gain_scale ) noexcept;

    // Peeks a (past_frames + batch_frames + future_frames) Mel-100 context window around the
    // current frame cursor without advancing cursor or counters. Edge frames of the active phrase
    // are repeated beyond phrase boundaries; neighboring slots never leak into the window.
    // Zero mutation of out_window_fp16, out_valid_frames, or out_gain_scale on error.
    Status peek_mel_window( uint32_t gen_id,
                            uint32_t past_frames,
                            uint32_t batch_frames,
                            uint32_t future_frames,
                            uint16_t* out_window_fp16,
                            std::size_t out_cap_elems,
                            uint32_t& out_valid_frames,
                            float& out_gain_scale ) noexcept;

    // Commits the peeked Mel frame, advancing cursor/frames_emitted and closing gate on final frame.
    Status commit_mel_frame( uint32_t gen_id, bool& out_done ) noexcept;

    // Convenience peek + commit for callers that consume Mel frames directly.
    Status next_mel_frame( uint32_t gen_id,
                           const uint16_t*& out_mel_100_fp16,
                           float& out_gain_scale,
                           bool& out_done ) noexcept;

    // Immediately closes the active utterance gate (e.g., barge-in, thermal pause, shutdown).
    // Callers owning a VocosIstft instance must also invoke istft.reset() on abort.
    void abort_utterance( uint64_t now_ns ) noexcept;

    // Applies bounded positive/negative social reward to a specific slot (zero mutation on error).
    Status apply_social_reward( const ipc::EventSocialReward& reward, uint32_t slot_id ) noexcept;

    // Convenience overload targeting the most recently started utterance slot.
    Status apply_social_reward_last( const ipc::EventSocialReward& reward ) noexcept;

    // Corollary-discharge guarded social reward: blocks STDP mutation when is_self_voice is true.
    Status apply_social_reward_checked( const ipc::EventSocialReward& reward,
                                        uint32_t slot_id,
                                        bool is_self_voice ) noexcept;

    // Corollary-discharge guarded overload targeting the most recently started utterance slot.
    Status apply_social_reward_last_checked( const ipc::EventSocialReward& reward,
                                             bool is_self_voice ) noexcept;

    // Explicitly quarantines or un-quarantines a slot (zero mutation on error).
    Status set_slot_quarantined( uint32_t slot_id, bool quarantined ) noexcept;

    // Resets all per-slot plasticity and global negative-training cooldown state.
    void reset_plasticity() noexcept;

    bool loaded() const noexcept;
    uint32_t slot_count() const noexcept;
    bool utterance_active() const noexcept;
    uint32_t active_slot() const noexcept;
    uint32_t active_frame_cursor() const noexcept;
    uint64_t active_utterance_seq() const noexcept;
    uint32_t last_played_slot() const noexcept;
    Status slot_meta( uint32_t slot_id, LatentSlotMeta& out_meta ) const noexcept;
    Status slot_plasticity( uint32_t slot_id, LatentSlotPlasticity& out_plast ) const noexcept;
    LatentBankStats stats() const noexcept;

private:
    bool loaded_ { false };
    uint32_t slot_count_ { 0u };
    uint64_t total_mel_frames_ { 0u };
    std::array<LatentSlotMeta, kLatentBankMaxSlots> slot_meta_ {};
    std::array<LatentSlotPlasticity, kLatentBankMaxSlots> plasticity_ {};
    std::vector<uint16_t> mel_pool_ {};

    bool utterance_active_ { false };
    uint32_t active_slot_ { kLatentInvalidSlot };
    uint32_t active_gen_id_ { 0u };
    uint32_t active_frame_cursor_ { 0u };
    float active_gain_scale_ { 0.0f };
    uint32_t last_played_slot_ { kLatentInvalidSlot };

    uint32_t consecutive_neg_rewards_ { 0u };
    uint64_t utterances_started_ { 0u };
    uint64_t frames_emitted_ { 0u };
    uint64_t gate_denials_ { 0u };
    uint64_t leak_blocked_count_ { 0u };
    uint64_t global_cooldown_until_ns_ { 0u };
    uint64_t stdp_blocked_self_voice_ { 0u };
};

// Zero-heap end-to-end step: VoiceLatentBank -> Vocos frame synth callback -> VocosIstft 256-sample hop.
// Fail-closed with zero mutation of bank cursor, out_hop_256, or out_done on error.
Status synthesize_next_hop( VoiceLatentBank& bank,
                            VocosIstft& istft,
                            uint32_t gen_id,
                            VocosFrameSynthFn synth_fn,
                            void* synth_ctx,
                            float* out_hop_256,
                            std::size_t out_cap,
                            bool& out_done ) noexcept;

// Zero-heap context-window step: calls synth_fn once per batch_frames (N in [1, 32]) with
// 27 past + N + 27 future Mel frames, caches N (log-mag, phase) frames in cache, and emits
// one 256-sample VocosIstft hop per call. Fail-closed with zero mutation of bank cursor,
// out_hop_256, or out_done on error.
Status synthesize_next_hop_window( VoiceLatentBank& bank,
                                   VocosIstft& istft,
                                   VocosBatchCache& cache,
                                   uint32_t gen_id,
                                   uint32_t batch_frames,
                                   VocosWindowSynthFn synth_fn,
                                   void* synth_ctx,
                                   float* out_hop_256,
                                   std::size_t out_cap,
                                   bool& out_done ) noexcept;

}  // namespace light_ai::audio
