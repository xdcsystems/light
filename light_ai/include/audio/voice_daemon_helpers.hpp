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

namespace light_ai::audio
{

// Parses a finite float threshold strictly within (0.0, 1.0]. Does not mutate `out` on error.
bool parse_voice_float_threshold( std::string_view text, float& out ) noexcept;

// Evaluates raw KWS inference output bytes (little-endian float32 probability in [0, 1]) against
// `cfg.threshold` with a refractory `cfg.cooldown_ns`. Fails closed on null, short buffer,
// non-finite/out-of-range score or threshold, zero timestamp, or non-monotonic clock regression.
// Updates `state` only when returning true.
bool evaluate_kws_wake( const uint8_t* out_data,
                        std::size_t out_bytes,
                        const KwsWakeConfig& cfg,
                        uint64_t mono_ns,
                        KwsWakeState& state ) noexcept;

// Initializes Companion S2S playback sink, arbiter, jitter buffer, and non-blocking UDP receiver.
// When `cfg.enable_companion_s2s` is false, returns Ok with `ctx.active == false`.
// Fails closed with full rollback on any open/attach error.
Status init_voice_s2s_context( const VoiceDaemonConfig& cfg,
                               VoiceS2sContext& ctx,
                               const Log& log,
                               const PlaybackPcmOps* ops_override = nullptr ) noexcept;

// Idempotent shutdown in strict drain order: rx.close() -> arbiter.detach_sink() -> sink.close().
void shutdown_voice_s2s_context( VoiceS2sContext& ctx ) noexcept;

// Immediately aborts active Companion S2S playout and resets jitter/playout cadence on barge-in.
void abort_s2s_on_barge_in( VoiceS2sContext& ctx, int64_t now_ns ) noexcept;

// Advances Companion S2S UDP poll, barge-in cooldown, suppression dominance, and at most one
// paced 20 ms playout frame. Zero post-init heap allocations.
void step_companion_s2s( VoiceS2sContext& ctx,
                         const CoreIpcVoiceTickState& ipc_st,
                         bool barge_in_event,
                         int64_t now_ns,
                         const Log& log ) noexcept;

// Selects poll() timeout for light-ai-voice main loop: 10 ms when Companion S2S is active
// and 20 ms in default capture/KWS mode (50 Hz, 2x 10 ms frames/tick nominal).
constexpr int select_voice_poll_timeout_ms( const bool s2s_active ) noexcept
{
    return s2s_active ? kVoicePollTimeoutS2sMs : kVoicePollTimeoutMs;
}

// Returns true while the per-tick KWS inference budget has not been exhausted.
constexpr bool should_run_kws_this_tick( const std::size_t kws_runs_this_tick,
                                         const std::size_t max_kws_per_tick = kMaxKwsFramesPerTick ) noexcept
{
    return kws_runs_this_tick < max_kws_per_tick;
}

// Drains up to kMaxCaptureDrainPerTick 10 ms capture frames in one poll tick, invoking
// `on_frame(frame)` on every drained frame (for S2S tagging / barge-in), feeding MelFrontend
// when `!pause_voice` to preserve 25 ms overlap continuity, and invoking `on_kws(frame, mel_frame)`
// at most `max_kws_per_tick` times (oldest-first per tick to bound NPU CORE_2 latency).
// Returns the number of drained frames; optionally records Mel frames skipped past the KWS cap.
template <typename PopFn, typename FrameFn, typename KwsFn>
std::size_t drain_voice_capture_frames( PopFn&& pop_frame,
                                        MelFrontend& mel,
                                        const bool pause_voice,
                                        FrameFn&& on_frame,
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

}  // namespace light_ai::audio
