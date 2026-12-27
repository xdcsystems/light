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
constexpr uint32_t kDefaultAecFilterLen = 3200u;           // 200 ms @ 16 kHz (covers room delay + reverb tail)
constexpr std::size_t kAecMaxRefQueueFrames = 32u;         // 320 ms continuous far-end queue cap (absorbs 200 ms stall)
constexpr std::size_t kAecMaxNonContinuousRefQueueFrames = 8u;  // 80 ms non-continuous cap (< 200 ms Speex filter tail)
constexpr std::size_t kAecTargetRefQueueFrames = 2u;       // 20 ms (320 samples @ 16 kHz) nominal ref ring pre-fill
// Causality target for sub-frame lag estimator (16 kHz samples, -160 = -10 ms):
//   raw_lag = Q_16k + dt_16k - pb_delay_16k measures how long ago the popped ref sample hit the DAC.
//   raw_lag > 0 means ref already played BEFORE reaching Speex (non-causal if raw_lag > acoustic+capture delay).
//   raw_lag < 0 means ref reaches Speex (-raw_lag) samples BEFORE hitting the DAC (strictly causal).
//   At target_lag = -160 (-10 ms), acoustic echo arrives at (10 ms + hw_delay) > 0 strictly after ref even at 0 ms HW delay.
constexpr float kAecTargetLagSamples = -160.0f;
constexpr std::size_t kAecRefStageCapSamples = 1600u;      // 10 frames (100 ms) @ 16 kHz for one-shot align + +/-1 drift servo
constexpr uint32_t kAecSilentRefBypassFrames = 20u;        // 200 ms zero-ref tail before bypassing Speex AEC in pauses
constexpr float kAecLagEmaAlpha = 0.125f;                  // EMA smoothing factor for sub-frame lag estimator
constexpr float kAecDriftDeadbandSamples = 1.0f;           // 0.0625 ms deadband (4x tighter than 0.25 ms SLA)
constexpr int64_t kAecMaxTimeDeltaNs = 350000000LL;        // 350 ms outlier guard covering 320 ms ref queue burst
constexpr int64_t kAecMaxInitialAlignStaleNs = 50000000LL; // 50 ms freshness gate for post-resync one-shot align
constexpr uint32_t kAecMaxInitialAlignClampedRetries = 4u;    // Best-effort align commit after 4 clamped frames (40 ms)
constexpr uint32_t kAecMaxStalePostResyncBypassFrames = 48u;  // Escape hatch ceiling on stale post-resync discard
constexpr double kAecMaxHwDelaySamples16k = 800.0;         // 50 ms physical ALSA playback delay cap @ 16 kHz
constexpr double kAecSamplePeriodNs = 62500.0;             // 1e9 / 16000 ns per 16 kHz sample
constexpr uint64_t kVoiceTelemetryIntervalNs = 10000000000uLL;  // 10 s periodic AEC sync telemetry log cadence
constexpr uint32_t kAecRawFallbackBypassFrames = 15u;      // 150 ms consecutive bypasses before raw barge-in fallback
constexpr uint32_t kAecRawFallbackConsecFrames = 3u;       // 30 ms consecutive raw mic hits above b_raw * G * ref_peak
constexpr float kDefaultBargeInEchoRatio = 0.65f;          // b: post-AEC residual threshold vs G * ref_peak
constexpr float kDefaultBargeInRawEchoRatio = 1.50f;       // b_raw: raw fallback threshold vs G * ref_peak (> 1.0)
constexpr uint32_t kDefaultBargeInConsecFrames = 8u;       // n: 80 ms consecutive frames (<= 200 ms SLA)
constexpr float kDefaultBargeInMinCleanRms = 500.0f;       // Residual RMS floor (S16_LE)
constexpr std::size_t kBargeInRefPeakWindowFrames = 30u;   // 300 ms @ 10 ms/frame peak reference window
constexpr float kDefaultBargeInGainMinRefRms = 250.0f;       // Minimum far-end RMS to update energy-ratio G
constexpr float kDefaultBargeInGainEnergyAlpha = 0.003992f;  // 1 - exp(-0.01 / 2.5): ~2.5 s forgetting @ 10 ms/frame
constexpr float kDefaultBargeInGainEnergyMinRefE = 1e-6f;    // Denominator floor for energy-ratio G
constexpr uint32_t kDefaultBargeInWarmupFrames = 300u;       // ~3.0 s active-ref warmup before arming barge-in
constexpr float kDefaultBargeInMinVerifiedErleDb = 4.5f;     // Closes 1..3.74 dB ERLE deadband for b = 0.65
constexpr float kDefaultBargeInMicEchoVerifyRatio = 1.25f;   // Raw mic <= 1.25 * G * ref_peak confirms pure echo
constexpr float kDefaultBargeInRhoEchoJumpThresh = 0.40f;    // Signed <clean, y_hat> corr threshold (2x volume jump)
constexpr float kDefaultBargeInRhoEmaAlpha = 0.25f;          // Short EMA for residual/echo correlation
constexpr float kDefaultBargeInRhoGainAlpha = 0.06f;         // Faster symmetric energy EMA on confirmed gain jump
constexpr float kDefaultBargeInRhoMinYhatRms = 100.0f;       // Min AEC echo-estimate RMS for valid correlation
constexpr float kDefaultBargeInGainMinRatio = 0.02f;         // Lower sanity clamp for acoustic gain G
constexpr float kDefaultBargeInGainMaxRatio = 8.0f;          // Upper sanity clamp for acoustic gain G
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
static_assert( kAecTargetRefQueueFrames >= 1u && kAecTargetRefQueueFrames < kAecMaxRefQueueFrames,
               "AEC target ref queue depth must lie strictly within (0, kAecMaxRefQueueFrames)" );
static_assert( kAecMaxNonContinuousRefQueueFrames > kAecTargetRefQueueFrames &&
                   kAecMaxNonContinuousRefQueueFrames <= kAecMaxRefQueueFrames,
               "AEC non-continuous ref queue cap must lie within (kAecTargetRefQueueFrames, kAecMaxRefQueueFrames]" );
static_assert( kAecMaxTimeDeltaNs >= static_cast<int64_t>( kAecMaxRefQueueFrames ) * 10000000LL,
               "AEC max time delta must cover full kAecMaxRefQueueFrames burst" );
static_assert( kAecMaxInitialAlignStaleNs > 0LL && kAecMaxInitialAlignStaleNs <= kAecMaxTimeDeltaNs,
               "AEC initial-align freshness gate must lie within (0, kAecMaxTimeDeltaNs]" );
static_assert( kAecMaxInitialAlignClampedRetries > 0u && kAecMaxInitialAlignClampedRetries <= 16u,
               "AEC clamped initial-align retry ceiling must be bounded" );
static_assert( kAecMaxStalePostResyncBypassFrames >= kAecMaxRefQueueFrames &&
                   kAecMaxStalePostResyncBypassFrames <= static_cast<uint32_t>( kAudioRingCapacity ),
               "AEC stale post-resync bypass ceiling must cover overflow backlog and stay bounded" );
static_assert( kAecMaxHwDelaySamples16k > 0.0, "AEC max HW playback delay cap must be positive" );
static_assert( kAecRefStageCapSamples >= ( kAudioFrameSamples * 2u ) + 1u,
               "AEC ref staging FIFO must fit at least two frames plus one servo sample" );
static_assert( kAudioFrameSamples == kSpeexAecFrameSamples,
               "AudioRing frame size must match SpeexAec frame size" );
static_assert( kAecRawFallbackBypassFrames > 0u && kAecRawFallbackBypassFrames < 20u,
               "AEC raw barge-in fallback must be positive and below 200 ms SLA" );
static_assert( kDefaultAecFilterLen >= kSpeexAecMinFilterLen && kDefaultAecFilterLen <= kSpeexAecMaxFilterLen,
               "Default AEC filter length must lie within SpeexDSP bounds" );
static_assert( kDefaultBargeInConsecFrames > 0u && kDefaultBargeInConsecFrames < 20u,
               "Barge-in consecutive frames must be positive and below 200 ms SLA" );
static_assert( kDefaultBargeInEchoRatio > 0.0f && kDefaultBargeInEchoRatio < 1.0f &&
                   kDefaultBargeInRawEchoRatio > 1.0f && kDefaultBargeInRawEchoRatio > kDefaultBargeInEchoRatio,
               "Barge-in echo ratios must satisfy 0 < b < 1 < b_raw" );
static_assert( kBargeInRefPeakWindowFrames == 30u, "Ref peak window must span 300 ms @ 10 ms/frame" );
static_assert( kAecRawFallbackConsecFrames > 0u &&
                   ( kAecRawFallbackBypassFrames + kAecRawFallbackConsecFrames ) < 20u,
               "Raw fallback bypass + consec frames must stay below 200 ms SLA" );
static_assert( kDefaultBargeInMinVerifiedErleDb >= 3.75f && kDefaultBargeInMicEchoVerifyRatio > 1.0f,
               "Verified ERLE floor (>= -20*log10(0.65) = 3.74 dB) and mic echo verify ratio must be valid" );
static_assert( kDefaultBargeInGainEnergyAlpha > 0.0f && kDefaultBargeInGainEnergyAlpha <= 1.0f &&
                   kDefaultBargeInWarmupFrames > 0u,
               "Energy-ratio gain alpha and warmup frames must be valid" );
static_assert( kDefaultBargeInRhoEchoJumpThresh > 0.0f && kDefaultBargeInRhoEchoJumpThresh < 1.0f &&
                   kDefaultBargeInRhoEmaAlpha > 0.0f && kDefaultBargeInRhoEmaAlpha <= 1.0f &&
                   kDefaultBargeInRhoGainAlpha > 0.0f && kDefaultBargeInRhoGainAlpha <= 1.0f,
               "Gain-jump correlation parameters must be in valid ranges" );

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

struct BargeInEchoConfig
{
    float echo_ratio = kDefaultBargeInEchoRatio;
    float raw_echo_ratio = kDefaultBargeInRawEchoRatio;
    float unconverged_echo_ratio = kDefaultBargeInRawEchoRatio;
    uint32_t consec_frames = kDefaultBargeInConsecFrames;
    float min_clean_rms = kDefaultBargeInMinCleanRms;
    float gain_min_ref_rms = kDefaultBargeInGainMinRefRms;
    float gain_energy_alpha = kDefaultBargeInGainEnergyAlpha;
    uint32_t warmup_frames = kDefaultBargeInWarmupFrames;
    float gain_min_ratio = kDefaultBargeInGainMinRatio;
    float gain_max_ratio = kDefaultBargeInGainMaxRatio;
    float min_verified_erle_db = kDefaultBargeInMinVerifiedErleDb;
    float mic_echo_verify_ratio = kDefaultBargeInMicEchoVerifyRatio;
    float rho_echo_jump_thresh = kDefaultBargeInRhoEchoJumpThresh;
    float rho_ema_alpha = kDefaultBargeInRhoEmaAlpha;
    float rho_gain_alpha = kDefaultBargeInRhoGainAlpha;
    float rho_min_yhat_rms = kDefaultBargeInRhoMinYhatRms;
};

struct BargeInTelemetry
{
    float residual_rms = 0.0f;
    float expected_echo_rms = 0.0f;
    float gain_estimate = 0.0f;
    float erle_db = 0.0f;
    uint64_t speech_elapsed_ms = 0uLL;
    float delay_est_samples = 0.0f;
    int64_t drift_adjust_samples = 0LL;
    uint64_t resync_epoch = 0uLL;
    uint64_t playback_xrun = 0uLL;
    uint64_t capture_loss = 0uLL;
    bool valid = false;
};

struct AecRefSampleFifo
{
    std::array<int16_t, kAecRefStageCapSamples> buf {};
    std::size_t head = 0u;
    std::size_t count = 0u;
};

struct AecSyncState
{
    AecRefSampleFifo ref_stage {};
    uint64_t resync_epoch = 0uLL;
    uint64_t last_pb_reopen_epoch = 0uLL;
    uint64_t last_mic_seq = 0uLL;
    uint64_t capture_loss_count = 0uLL;
    int64_t drift_adjust_samples = 0LL;
    int64_t last_align_shift_samples = 0LL;
    int64_t last_align_applied_samples = 0LL;
    uint64_t initial_align_count = 0uLL;
    uint32_t consec_zero_ref_frames = 0u;
    uint32_t initial_align_clamped_retries = 0u;
    uint32_t stale_post_resync_bypass_frames = 0u;
    float delay_est_samples = 0.0f;
    float last_raw_q_16k = 0.0f;
    float last_raw_dt_16k = 0.0f;
    float last_raw_pb_delay_16k = 0.0f;
    bool delay_est_valid = false;
    bool initial_align_pending = true;
    bool last_align_clamped = false;
    bool has_last_mic_seq = false;
    bool ref_underrun_resynced = false;
    bool stale_post_resync_gate_released = false;
    bool last_bypass_was_stale_post_resync = false;
};

struct EchoRatioBargeInState
{
    std::array<float, kBargeInRefPeakWindowFrames> ref_rms_ring {};
    std::size_t rms_ring_head = 0u;
    std::size_t rms_ring_count = 0u;
    uint32_t active_ref_frames = 0u;
    uint32_t consec_hits = 0u;
    float mic_energy_ema = 0.0f;
    float ref_energy_ema = 0.0f;
    float g_estimate = 0.0f;
    float last_mic_rms = 0.0f;
    float last_ref_rms = 0.0f;
    float last_clean_rms = 0.0f;
    float last_clean_yhat_rho = 0.0f;
    float rho_ema = 0.0f;
    float erle_verified_ema_db = 0.0f;
    int64_t speech_start_ns = 0LL;
    BargeInTelemetry last_telemetry {};
    bool erle_ema_valid = false;
    bool last_rho_valid = false;
    bool g_valid = false;
};

struct VoiceTickEvents
{
    BargeInTelemetry barge_in_telemetry {};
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
    BargeInEchoConfig barge_in {};
    uint32_t aec_filter_len = kDefaultAecFilterLen;
    bool allow_unlocked_mem = false;
    bool enable_companion_s2s = false;
    bool enable_aec = true;
    bool enable_social_reward = false;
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
    EchoRatioBargeInState barge_in {};
    AecSyncState aec_sync {};
    uint64_t aec_ref_dropped_slip = 0uLL;
    uint64_t aec_frames_processed = 0uLL;
    uint64_t aec_frames_bypassed = 0uLL;
    uint64_t s2s_frames_dropped_busy = 0uLL;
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
