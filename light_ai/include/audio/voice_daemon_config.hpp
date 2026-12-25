// SPDX-License-Identifier: MIT
// include/audio/voice_daemon_config.hpp
// CLI status and daemon configuration structs for the dedicated A55 voice process (light-ai-voice).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "audio/alsa_capture.hpp"
#include "audio/alsa_playback.hpp"
#include "audio/companion_s2s_arbiter.hpp"
#include "audio/companion_s2s_jitter.hpp"
#include "audio/companion_s2s_wire.hpp"
#include "audio/curiosity_client.hpp"
#include "audio/speex_aec.hpp"
#include "audio/vad_trigger.hpp"
#include "audio/vocos_istft.hpp"
#include "audio/voice_latent_bank.hpp"
#include "audio/voice_npu_stage.hpp"
#include "core/audio_ring.hpp"
#include "core/log.hpp"
#include "sys/core_ipc_shm.hpp"

namespace light_ai::audio
{

constexpr float kDefaultKwsWakeThreshold = 0.5f;
constexpr uint64_t kDefaultKwsCooldownNs = 1500000000uLL;  // 1.5 s refractory debounce
constexpr int64_t kVoiceBargeInCooldownNs = 300000000LL;   // 300 ms barge-in recovery window
constexpr int64_t kVoiceS2sFrameIntervalNs = 20000000LL;   // 20 ms Companion S2S playout cadence
constexpr int64_t kVoiceS2sMaxCatchupLagNs = 3LL * kVoiceS2sFrameIntervalNs;  // 60 ms (3 frames) resync threshold
constexpr int64_t kVoiceVocosHopIntervalNs = 10666667LL;   // 256 / 24000 s (~10.67 ms) Producer A hop cadence
constexpr int64_t kVoiceVocosMaxCatchupLagNs = 3LL * kVoiceVocosHopIntervalNs;  // 3-hop (~32 ms) resync threshold
constexpr int kVoicePollTimeoutMs = 20;                    // 50 Hz default poll (2x 10 ms frames/tick nominal)
constexpr int kVoicePollTimeoutS2sMs = 10;                 // 100 Hz Companion S2S poll cadence
constexpr int kVoicePollTimeoutVocosMs = 5;                // 200 Hz poll cadence during active Producer A utterance
constexpr std::size_t kMaxCaptureDrainPerTick = 16u;       // 800 frames/s drain ceiling (8x nominal capture rate)
constexpr uint32_t kDefaultAecFilterLen = 1600u;           // 100 ms @ 16 kHz (SpeexDSP recommended tail)
constexpr std::size_t kAecMaxRefQueueFrames = 8u;          // 80 ms bounded far-end lag cap (< 100 ms tail)
constexpr uint32_t kAecRawFallbackBypassFrames = 15u;      // 150 ms consecutive bypasses before raw barge-in fallback
constexpr std::size_t kMaxKwsFramesPerTick = 4u;           // Bounds peak NPU CORE_2 KWS calls per poll tick (<= 200/s burst)

static_assert( kVoiceS2sFrameIntervalNs > 0LL, "S2S frame interval must be positive" );
static_assert( kVoiceS2sMaxCatchupLagNs >= kVoiceS2sFrameIntervalNs,
               "S2S max catch-up lag must be at least one frame interval" );
static_assert( kVoiceVocosHopIntervalNs > 0LL, "Vocos hop interval must be positive" );
static_assert( kVoiceVocosMaxCatchupLagNs >= kVoiceVocosHopIntervalNs,
               "Vocos max catch-up lag must be at least one hop interval" );
static_assert( kVoicePollTimeoutMs > 0, "Default voice poll timeout must be positive" );
static_assert( kVoicePollTimeoutS2sMs > 0, "S2S voice poll timeout must be positive" );
static_assert( kVoicePollTimeoutVocosMs > 0 && kVoicePollTimeoutVocosMs <= kVoicePollTimeoutS2sMs,
               "Vocos voice poll timeout must be positive and at most S2S poll timeout" );
static_assert( kMaxKwsFramesPerTick > 0u, "Per-tick KWS budget must be positive" );
static_assert( kMaxCaptureDrainPerTick >= kMaxKwsFramesPerTick,
               "Capture drain cap must be at least the per-tick KWS cap" );
static_assert( kAecMaxRefQueueFrames > 0u && kAecMaxRefQueueFrames < kAudioRingCapacity,
               "AEC far-end lag cap must fit within AudioRing capacity" );
static_assert( kAudioFrameSamples == kSpeexAecFrameSamples,
               "AudioRing frame size must match SpeexAec frame size" );
static_assert( kAecRawFallbackBypassFrames > 0u && kAecRawFallbackBypassFrames < 20u,
               "AEC raw barge-in fallback must be positive and below 200 ms SLA" );

enum class VoiceCliStatus : uint8_t
{
    Run = 0,
    Help = 1,
    Error = 2,
};

struct KwsWakeConfig
{
    float threshold = kDefaultKwsWakeThreshold;
    uint64_t cooldown_ns = kDefaultKwsCooldownNs;
};

struct KwsWakeState
{
    uint64_t last_wake_ns = 0uLL;
    bool has_wake = false;
};

struct VoiceTickEvents
{
    bool barge_in = false;
    bool kws_wake = false;
};

struct VoiceDaemonConfig
{
    AlsaCaptureConfig alsa {};
    AlsaPlaybackConfig playback {};
    VoiceNpuConfig npu {};
    CompanionS2sReceiverConfig companion_rx {};
    std::string core_ipc_shm = light_ai::sys::kDefaultCoreIpcShmName;
    std::string curiosity_sock = kDefaultCuriositySockPath;
    std::string s2s_key_file {};
    std::string bion_state_dir {};
    std::string emmc_backup_dir {};
    std::string episodic_db_path {};
    std::string latent_bank_path {};
    std::string vocos_model_path {};
    Log::Level log_level = Log::Level::Info;
    uint32_t s2s_jitter_depth = kCompanionJitterDefaultDepth;
    KwsWakeConfig kws_wake {};
    AecErleMonitorConfig aec_erle {};
    uint32_t aec_filter_len = kDefaultAecFilterLen;
    bool allow_unlocked_mem = false;
    bool enable_companion_s2s = false;
    bool enable_aec = true;
};

struct CoreIpcVoiceTickState
{
    uint32_t bio_phase = 0u;
    uint32_t thermal_level = 0u;
    bool pause_voice = false;
    ipc::CuratorDirectivePayload curator_directive {};
    bool has_curator_directive = false;
};

struct VoiceS2sContext
{
    // Declared before `sink` so `sink` is destroyed first and never holds a dangling ring/mutex pointer.
    AudioRing aec_ref_ring {};
    light_ai::platform::PiMutex aec_ref_mu {};
    SpeexAec aec {};
    VadTrigger clean_vad {};
    AlsaPlaybackSink sink {};
    VoiceProducerArbiter arbiter {};
    CompanionS2sJitterBuffer jitter {};
    CompanionS2sReceiver rx {};
    std::array<float, kCompanionS2sMaxSamples> pcm_buf {};
    AecErleStats last_erle {};
    uint64_t aec_ref_dropped_slip = 0uLL;
    uint64_t aec_frames_processed = 0uLL;
    uint64_t aec_frames_bypassed = 0uLL;
    uint32_t aec_consec_bypass_speaking = 0u;
    int64_t barge_in_until_ns = 0LL;
    int64_t next_playout_ns = 0LL;
    bool s2s_rx_active = false;
    bool active = false;
};

struct VoiceLatentContext
{
    VoiceLatentBank bank {};
    VocosIstft istft {};
    VocosBatchCache batch_cache {};
    std::array<float, kVocosHopSize> hop_buf {};
    VocosFrameSynthFn synth_fn = nullptr;
    VocosWindowSynthFn window_synth_fn = nullptr;
    void* synth_ctx = nullptr;
    int64_t next_hop_ns = 0LL;
    uint32_t window_batch_frames = 0u;
    uint32_t active_gen_id = 0u;
    bool active = false;
};

}  // namespace light_ai::audio
