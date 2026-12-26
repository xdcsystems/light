// SPDX-License-Identifier: MIT
// include/audio/voice_daemon_helpers.hpp
// SDK-free helpers for KWS wake threshold/debounce (Audit C-05) and Companion S2S wiring (Audit C-03).

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "audio/alsa_playback.hpp"
#include "audio/mel_frontend.hpp"
#include "audio/voice_daemon_config.hpp"
#include "core/log.hpp"
#include "core/status.hpp"
#include "npu/rknn_tensor_attr.hpp"
#include "platform/event_fd.hpp"

namespace light_ai::audio
{

// Parses a finite float threshold strictly within (0.0, 1.0]. Does not mutate `out` on error.
bool parse_voice_float_threshold( std::string_view text, float& out ) noexcept;

// Decodes a raw scalar KWS output tensor according to `out_dtype` (strict FP16 2 B or FP32 4 B).
// Fails closed on null, byte-size mismatch, or unsupported dtype without mutating `out_score`.
bool decode_kws_score( const uint8_t* out_data,
                       std::size_t out_bytes,
                       rknn_tensor::TensorDType out_dtype,
                       float& out_score ) noexcept;

// Evaluates raw KWS inference output bytes according to `out_dtype` (FP16 or FP32 probability in [0, 1])
// against `cfg.threshold` with a refractory `cfg.cooldown_ns`. Fails closed on null, size mismatch,
// unsupported dtype, non-finite/out-of-range score or threshold, zero timestamp, or clock regression.
// Updates `state` only when returning true.
bool evaluate_kws_wake( const uint8_t* out_data,
                        std::size_t out_bytes,
                        rknn_tensor::TensorDType out_dtype,
                        const KwsWakeConfig& cfg,
                        uint64_t mono_ns,
                        KwsWakeState& state ) noexcept;

// Initializes Companion S2S playback sink, arbiter, jitter buffer, and non-blocking UDP receiver.
// When `cfg.enable_companion_s2s` is false, returns Ok with `ctx.active == false`.
// Fails closed with full rollback on any open/attach error.
Status init_voice_s2s_context( const VoiceDaemonConfig& cfg,
                               VoiceS2sContext& ctx,
                               const Log& log,
                               const PlaybackPcmOps* ops_override = nullptr,
                               const SpeexAecOps* aec_ops_override = nullptr ) noexcept;

// Idempotent shutdown in strict drain order: rx.close() -> arbiter.detach_sink() -> sink.close() -> aec.shutdown().
void shutdown_voice_s2s_context( VoiceS2sContext& ctx ) noexcept;

// Clears any buffered far-end AEC reference frames under `ctx.aec_ref_mu`.
void clear_voice_aec_ref( VoiceS2sContext& ctx ) noexcept;

// Runs full-duplex SpeexAec on `frame` using a bounded far-end reference from `ctx.aec_ref_ring`.
// Bypasses cleanly when AEC is inactive or `aec_ref_ring` is empty; trims excess lag (> kAecMaxRefQueueFrames)
// to bound dual-clock drift; never mutates `frame.pcm` on error. Updates `out_clean_vad_active`.
bool process_voice_aec_frame( VoiceS2sContext& ctx,
                              const VoiceDaemonConfig& cfg,
                              AudioFrame& frame,
                              bool& out_clean_vad_active,
                              bool speaking = false,
                              const Log* log = nullptr ) noexcept;

// Validates BargeInEchoConfig parameters (finite floats, positive bounds, valid window sizes).
bool is_valid_barge_in_echo_config( const BargeInEchoConfig& cfg ) noexcept;

// Evaluates post-AEC barge-in during active playback using relative echo-ratio gating
// (`rms_clean > b * G * max(rms_ref over 300 ms)` for `n` consecutive frames and `rms_clean >= 500`)
// with online acoustic coupling gain `G` estimation. Suppresses barge-in while AEC is unavailable
// (`!ctx.active || !ctx.aec.initialized()`), invalid config, or `!G_valid`, and elevates threshold to
// `unconverged_echo_ratio` when AEC is unconverged or echo cancellation is unverified. When far-end
// ref underruns reach `kAecRawFallbackBypassFrames`, requires `kAecRawFallbackConsecFrames` consecutive
// raw mic hits above `b_raw * G * ref_peak`. Zero post-init heap allocation.
bool should_trigger_post_aec_barge_in( VoiceS2sContext& ctx,
                                       bool speaking,
                                       bool aec_processed,
                                       bool vad_active,
                                       const BargeInEchoConfig& cfg = BargeInEchoConfig {},
                                       int64_t now_ns = 0LL ) noexcept;

// Emits a single non-RT warning per utterance when own speech starts while AEC is unavailable.
// Resets `warned_for_utterance` when `speaking` becomes false. Zero heap allocations.
void note_speech_aec_unavailable_once( bool speaking,
                                       const VoiceS2sContext& ctx,
                                       bool& warned_for_utterance,
                                       const Log& log ) noexcept;

// Drains `vad_wake_efd`; suppresses raw VAD abort during own speech (returns false),
// otherwise dispatches CuriosityClient::send_abort_all(VadSpeech) and returns true.
bool handle_voice_vad_wake_event( bool speaking,
                                  CuriosityClient& curio,
                                  const platform::EventFd& vad_wake_efd,
                                  uint64_t mono_ns ) noexcept;

// Immediately aborts active Companion S2S playout and resets jitter/ref/clean_vad/playout cadence on barge-in
// while keeping the converged SpeexAec filter and online gain G intact across phrases.
void abort_s2s_on_barge_in( VoiceS2sContext& ctx, int64_t now_ns ) noexcept;

// Expires elapsed barge-in cooldown, updates arbiter suppression policy, and applies barge-in abort.
void sync_voice_arbiter_policy( VoiceS2sContext& ctx,
                                const CoreIpcVoiceTickState& ipc_st,
                                bool barge_in_event,
                                int64_t now_ns,
                                const Log& log ) noexcept;

// Advances Companion S2S UDP poll, barge-in cooldown, suppression dominance, and at most one
// paced 20 ms playout frame. Zero post-init heap allocations.
void step_companion_s2s( VoiceS2sContext& ctx,
                         const CoreIpcVoiceTickState& ipc_st,
                         bool barge_in_event,
                         int64_t now_ns,
                         const Log& log,
                         bool sync_policy = true ) noexcept;

// Initializes Producer A (VoiceLatentBank + VocosIstft) from `cfg.latent_bank_path` when non-empty.
// Returns Ok with `ctx.active == false` when omitted. Fails closed with zero mutation on load error.
Status init_voice_latent_context( const VoiceDaemonConfig& cfg,
                                  VoiceLatentContext& ctx,
                                  const Log& log ) noexcept;

// Immediately aborts any active Producer A utterance and resets VocosIstft overlap-add state.
void abort_voice_latent_utterance( VoiceLatentContext& ctx, uint64_t now_ns ) noexcept;

// Idempotent shutdown for Producer A context (aborts utterance, resets VocosIstft, clears hooks).
void shutdown_voice_latent_context( VoiceLatentContext& ctx, uint64_t now_ns ) noexcept;

// Advances Producer A (VoiceLatentBank -> VocosFrameSynthFn -> VocosIstft -> VoiceProducerArbiter)
// by at most one 256-sample 24 kHz hop per tick. Fails closed without mutating state when synth_fn
// is absent or fails. Zero post-init heap allocations.
Status step_voice_latent_bank( VoiceLatentContext& ctx,
                               VoiceS2sContext& s2s,
                               const CoreIpcVoiceTickState& ipc_st,
                               bool barge_in_event,
                               uint64_t now_ns,
                               const Log& log ) noexcept;

// Advances the fixed 20 ms Companion S2S playout grid without accumulating poll jitter.
// Resynchronizes to `now_ns + 20 ms` only when lag exceeds `kVoiceS2sMaxCatchupLagNs` (60 ms).
int64_t advance_s2s_playout_ns( int64_t prev_next_ns, int64_t now_ns ) noexcept;

// Advances the fixed 256/24000 s (~10.67 ms) Producer A Vocos hop grid without accumulating jitter.
// Resynchronizes to `now_ns + hop` only when lag exceeds `kVoiceVocosMaxCatchupLagNs` (3 hops).
int64_t advance_vocos_hop_ns( int64_t prev_next_ns, int64_t now_ns ) noexcept;

// Securely zeroes a CompanionS2sAuthKey buffer and clears `configured`.
void scrub_companion_s2s_auth_key( CompanionS2sAuthKey& key ) noexcept;

// Returns true iff `bind_ip` parses as a strict IPv4 address in 127.0.0.0/8.
bool is_s2s_ipv4_loopback( std::string_view bind_ip ) noexcept;

// Parses a 32-char hex Companion S2S SipHash-2-4 key (optional outer ASCII whitespace).
// Zero error-path mutation on `out_key`. Never includes key bytes in Status messages.
Status parse_companion_s2s_key_hex( std::string_view raw, CompanionS2sAuthKey& out_key ) noexcept;

// Loads and validates a 16-byte Companion S2S key from a regular file owned by geteuid()
// with mode & 07177u == 0u (0600 or 0400), opened with O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK.
// Zero error-path mutation on `out_key`; wipes stack buffers with explicit_bzero on all paths.
Status load_companion_s2s_key_file( std::string_view path, CompanionS2sAuthKey& out_key ) noexcept;

// Validates S2S CLI auth config: loads s2s_key_file when present, enforces non-loopback bind
// requires a valid key, and sets companion_rx.require_auth = true when a key is loaded.
// Zero error-path mutation on `cfg.companion_rx` when returning an error.
Status configure_voice_s2s_auth( VoiceDaemonConfig& cfg ) noexcept;

// Selects poll() timeout for light-ai-voice main loop: 5 ms while a Producer A Vocos utterance
// is active, 10 ms when Companion S2S / playback is active, and 20 ms in default KWS mode.
constexpr int select_voice_poll_timeout_ms( const bool s2s_active, const bool vocos_active = false ) noexcept
{
    if ( vocos_active )
        return kVoicePollTimeoutVocosMs;
    return s2s_active ? kVoicePollTimeoutS2sMs : kVoicePollTimeoutMs;
}

// Returns true while the per-tick KWS inference budget has not been exhausted.
constexpr bool should_run_kws_this_tick( const std::size_t kws_runs_this_tick,
                                         const std::size_t max_kws_per_tick = kMaxKwsFramesPerTick ) noexcept
{
    return kws_runs_this_tick < max_kws_per_tick;
}

// Drains up to kMaxCaptureDrainPerTick 10 ms capture frames in one poll tick, invoking
// `on_frame(frame)` on every drained frame (for AEC / S2S tagging / barge-in), feeding MelFrontend
// when `!pause_voice` to preserve 25 ms overlap continuity, invoking `on_mel(frame, mel_frame)` for
// every emitted Mel frame BEFORE the KWS cap (returning false skips KWS without consuming budget),
// and invoking `on_kws(frame, mel_frame)` at most `max_kws_per_tick` times.
// Returns the number of drained frames; optionally records Mel frames skipped past the KWS cap.
template <typename PopFn, typename FrameFn, typename MelFn, typename KwsFn>
std::size_t drain_voice_capture_frames( PopFn&& pop_frame,
                                        MelFrontend& mel,
                                        const bool pause_voice,
                                        FrameFn&& on_frame,
                                        MelFn&& on_mel,
                                        KwsFn&& on_kws,
                                        std::size_t* kws_skipped_out = nullptr,
                                        const std::size_t max_kws_per_tick = kMaxKwsFramesPerTick ) noexcept
{
    AudioFrame frame {};
    MelFrame mel_frame {};
    std::size_t drained = 0u;
    std::size_t kws_runs = 0u;
    std::size_t kws_skipped = 0u;
    for ( ; drained < kMaxCaptureDrainPerTick && pop_frame( frame ); ++drained )
    {
        on_frame( frame );
        if ( pause_voice || !mel.push_frame( frame, mel_frame ) )
            continue;
        if ( !on_mel( frame, mel_frame ) )
            continue;
        if ( !should_run_kws_this_tick( kws_runs, max_kws_per_tick ) )
        {
            ++kws_skipped;
            continue;
        }
        ++kws_runs;
        on_kws( frame, mel_frame );
    }
    if ( kws_skipped_out != nullptr )
        *kws_skipped_out = kws_skipped;
    return drained;
}

// Checks whether all three paired eMMC backup flags (--bio-state-dir, --bio-backup-dir, --episodic-db)
// are configured. If any flag is missing, logs one warning listing the missing keys and returns false.
bool validate_voice_backup_config( const VoiceDaemonConfig& cfg, const Log& log ) noexcept;

// Applies an explicit --kws-model CLI value; rejects empty strings so omitted vs empty are distinct.
bool apply_voice_kws_model_option( std::string_view value, VoiceNpuConfig& cfg );

}  // namespace light_ai::audio
