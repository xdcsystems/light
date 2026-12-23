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
#include "audio/voice_npu_stage.hpp"
#include "core/log.hpp"
#include "sys/core_ipc_shm.hpp"

namespace light_ai::audio
{

constexpr float kDefaultKwsWakeThreshold = 0.5f;
constexpr uint64_t kDefaultKwsCooldownNs = 1500000000uLL;  // 1.5 s refractory debounce
constexpr int64_t kVoiceBargeInCooldownNs = 300000000LL;   // 300 ms barge-in recovery window
constexpr int64_t kVoiceS2sFrameIntervalNs = 20000000LL;   // 20 ms Companion S2S playout cadence
constexpr int64_t kVoiceS2sMaxCatchupLagNs = 3LL * kVoiceS2sFrameIntervalNs;  // 60 ms (3 frames) resync threshold
constexpr int kVoicePollTimeoutMs = 20;                    // 50 Hz default poll (2x 10 ms frames/tick nominal)
constexpr int kVoicePollTimeoutS2sMs = 10;                 // 100 Hz Companion S2S poll cadence
constexpr std::size_t kMaxCaptureDrainPerTick = 16u;       // 800 frames/s drain ceiling (8x nominal capture rate)
constexpr std::size_t kMaxKwsFramesPerTick = 4u;           // Bounds peak NPU CORE_2 KWS calls per poll tick (<= 200/s burst)

static_assert( kVoiceS2sFrameIntervalNs > 0LL, "S2S frame interval must be positive" );
static_assert( kVoiceS2sMaxCatchupLagNs >= kVoiceS2sFrameIntervalNs,
               "S2S max catch-up lag must be at least one frame interval" );
static_assert( kVoicePollTimeoutMs > 0, "Default voice poll timeout must be positive" );
static_assert( kVoicePollTimeoutS2sMs > 0, "S2S voice poll timeout must be positive" );
static_assert( kMaxKwsFramesPerTick > 0u, "Per-tick KWS budget must be positive" );
static_assert( kMaxCaptureDrainPerTick >= kMaxKwsFramesPerTick,
               "Capture drain cap must be at least the per-tick KWS cap" );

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
    Log::Level log_level = Log::Level::Info;
    uint32_t s2s_jitter_depth = kCompanionJitterDefaultDepth;
    KwsWakeConfig kws_wake {};
    bool allow_unlocked_mem = false;
    bool enable_companion_s2s = false;
};

struct CoreIpcVoiceTickState
{
    uint32_t bio_phase = 0u;
    uint32_t thermal_level = 0u;
    bool pause_voice = false;
};

struct VoiceS2sContext
{
    AlsaPlaybackSink sink {};
    VoiceProducerArbiter arbiter {};
    CompanionS2sJitterBuffer jitter {};
    CompanionS2sReceiver rx {};
    std::array<float, kCompanionS2sMaxSamples> pcm_buf {};
    int64_t barge_in_until_ns = 0LL;
    int64_t next_playout_ns = 0LL;
    bool active = false;
};

}  // namespace light_ai::audio
