// SPDX-License-Identifier: MIT
// src/audio/voice_daemon_helpers.cpp
// SDK-free helpers for KWS wake threshold/debounce (Audit C-05) and Companion S2S wiring (Audit C-03).

#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>

#include "audio/voice_daemon_helpers.hpp"
#include "core/ipc_contracts.hpp"

namespace light_ai::audio
{

namespace
{

constexpr std::size_t kMaxFloatTextBytes = 63u;

int64_t saturating_add_i64( const int64_t base, const int64_t delta ) noexcept
{
    if ( delta <= 0LL )
        return base;
    if ( base > ( std::numeric_limits<int64_t>::max() - delta ) )
        return std::numeric_limits<int64_t>::max();
    return base + delta;
}

ipc::BioPhase decode_bio_phase( const uint32_t raw ) noexcept
{
    switch ( raw )
    {
        case static_cast<uint32_t>( ipc::BioPhase::Awake ):
            return ipc::BioPhase::Awake;
        case static_cast<uint32_t>( ipc::BioPhase::QuietWatch ):
            return ipc::BioPhase::QuietWatch;
        case static_cast<uint32_t>( ipc::BioPhase::SleepConsolidation ):
            return ipc::BioPhase::SleepConsolidation;
        case static_cast<uint32_t>( ipc::BioPhase::WakeOnDemand ):
            return ipc::BioPhase::WakeOnDemand;
        case static_cast<uint32_t>( ipc::BioPhase::DegradedFreeze ):
            return ipc::BioPhase::DegradedFreeze;
        case static_cast<uint32_t>( ipc::BioPhase::DegradedSlowTime ):
            return ipc::BioPhase::DegradedSlowTime;
        default:
            // Unknown phase fails closed to DegradedFreeze (suppresses Companion S2S).
            return ipc::BioPhase::DegradedFreeze;
    }
}

uint8_t clamp_thermal_u8( const uint32_t raw ) noexcept
{
    if ( raw > static_cast<uint32_t>( std::numeric_limits<uint8_t>::max() ) )
        return std::numeric_limits<uint8_t>::max();
    return static_cast<uint8_t>( raw );
}

bool can_play_producer_b( const ArbiterState st ) noexcept
{
    return st == ArbiterState::Idle || st == ArbiterState::PlayingB;
}

void play_one_s2s_frame( VoiceS2sContext& ctx, const int64_t now_ns, const Log& log ) noexcept
{
    if ( !can_play_producer_b( ctx.arbiter.state() ) )
        return;
    if ( ctx.next_playout_ns != 0LL && now_ns < ctx.next_playout_ns )
        return;

    std::size_t n_out = 0u;
    const CompanionPopResult pop =
        ctx.jitter.pop_24k_float( ctx.pcm_buf.data(), ctx.pcm_buf.size(), n_out, now_ns );
    switch ( pop )
    {
        case CompanionPopResult::AudioFrame:
        case CompanionPopResult::UnderrunFade:
            if ( n_out > 0u )
            {
                const Status wst = ctx.arbiter.write_producer_b( ctx.pcm_buf.data(), n_out, now_ns );
                if ( !wst.ok() )
                {
                    if ( wst.code() != Errc::Busy )
                        log.warn() << "light-ai-voice: S2S playback write failed: " << wst << '\n';
                    return;
                }
            }
            ctx.next_playout_ns = saturating_add_i64( now_ns, kVoiceS2sFrameIntervalNs );
            return;
        case CompanionPopResult::EndOfStream:
        case CompanionPopResult::IdleTimeout:
            static_cast<void>( ctx.arbiter.finish_producer_b( now_ns ) );
            ctx.next_playout_ns = 0LL;
            return;
        case CompanionPopResult::Buffering:
            return;
    }
}

}  // namespace

bool parse_voice_float_threshold( const std::string_view text, float& out ) noexcept
{
    if ( text.empty() || text.size() > kMaxFloatTextBytes )
        return false;
    if ( std::isspace( static_cast<unsigned char>( text.front() ) ) != 0 )
        return false;
    std::array<char, kMaxFloatTextBytes + 1u> buf {};
    std::memcpy( buf.data(), text.data(), text.size() );
    buf[text.size()] = '\0';

    errno = 0;
    char* end = nullptr;
    const float val = std::strtof( buf.data(), &end );
    if ( errno != 0 || end != buf.data() + text.size() )
        return false;
    if ( !std::isfinite( val ) || val <= 0.0f || val > 1.0f )
        return false;
    out = val;
    return true;
}

bool evaluate_kws_wake( const uint8_t* const out_data,
                        const std::size_t out_bytes,
                        const KwsWakeConfig& cfg,
                        const uint64_t mono_ns,
                        KwsWakeState& state ) noexcept
{
    if ( out_data == nullptr || out_bytes < sizeof( float ) || mono_ns == 0uLL )
        return false;
    if ( !std::isfinite( cfg.threshold ) || cfg.threshold <= 0.0f || cfg.threshold > 1.0f )
        return false;

    float score = 0.0f;
    std::memcpy( &score, out_data, sizeof( float ) );
    if ( !std::isfinite( score ) || score < 0.0f || score > 1.0f || score < cfg.threshold )
        return false;

    if ( state.has_wake )
    {
        if ( mono_ns < state.last_wake_ns )
            return false;
        if ( ( mono_ns - state.last_wake_ns ) < cfg.cooldown_ns )
            return false;
    }

    state.last_wake_ns = mono_ns;
    state.has_wake = true;
    return true;
}

Status init_voice_s2s_context( const VoiceDaemonConfig& cfg,
                               VoiceS2sContext& ctx,
                               const Log& log,
                               const PlaybackPcmOps* const ops_override ) noexcept
{
    shutdown_voice_s2s_context( ctx );
    if ( !cfg.enable_companion_s2s )
        return {};

    const Status jst = ctx.jitter.configure( cfg.s2s_jitter_depth );
    if ( !jst.ok() )
        return jst;

    const Status sst = ( ops_override != nullptr )
                           ? ctx.sink.open( cfg.playback, *ops_override )
                           : ctx.sink.open_system( cfg.playback );
    if ( !sst.ok() )
    {
        ctx.jitter.reset();
        return sst;
    }

    const Status ast = ctx.arbiter.attach_sink( &ctx.sink );
    if ( !ast.ok() )
    {
        ctx.sink.close();
        ctx.jitter.reset();
        return ast;
    }

    const Status rst = ctx.rx.open( cfg.companion_rx );
    if ( !rst.ok() )
    {
        ctx.arbiter.detach_sink();
        ctx.sink.close();
        ctx.jitter.reset();
        return rst;
    }

    ctx.active = true;
    log.info() << "light-ai-voice: Companion S2S active on " << cfg.companion_rx.bind_ip
               << ':' << ctx.rx.bound_port() << " -> " << cfg.playback.device << '\n';
    return {};
}

void shutdown_voice_s2s_context( VoiceS2sContext& ctx ) noexcept
{
    ctx.rx.close();
    ctx.arbiter.detach_sink();
    ctx.sink.close();
    ctx.jitter.reset();
    ctx.barge_in_until_ns = 0LL;
    ctx.next_playout_ns = 0LL;
    ctx.active = false;
}

void abort_s2s_on_barge_in( VoiceS2sContext& ctx, const int64_t now_ns ) noexcept
{
    if ( !ctx.active )
        return;
    const ArbiterState st = ctx.arbiter.state();
    if ( st != ArbiterState::Suppressed && st != ArbiterState::BargeInCooldown )
        static_cast<void>( ctx.arbiter.trigger_barge_in( now_ns ) );
    ctx.jitter.reset();
    ctx.next_playout_ns = 0LL;
    ctx.barge_in_until_ns = saturating_add_i64( now_ns, kVoiceBargeInCooldownNs );
}

void step_companion_s2s( VoiceS2sContext& ctx,
                         const CoreIpcVoiceTickState& ipc_st,
                         const bool barge_in_event,
                         const int64_t now_ns,
                         const Log& log ) noexcept
{
    if ( !ctx.active )
        return;

    // Drain socket first so stale pre-barge-in / pre-suppression datagrams are discarded cleanly.
    if ( ctx.rx.is_open() )
    {
        const Status rx_st = ctx.rx.poll_receive( ctx.jitter, now_ns );
        if ( !rx_st.ok() )
            log.warn() << "light-ai-voice: S2S UDP receive error: " << rx_st << '\n';
    }

    // Expire barge-in cooldown BEFORE applying suppression so suppression always dominates playout.
    if ( !barge_in_event && ctx.arbiter.state() == ArbiterState::BargeInCooldown &&
         now_ns >= ctx.barge_in_until_ns )
    {
        ctx.arbiter.clear_barge_in();
        ctx.barge_in_until_ns = 0LL;
    }

    const VoiceSuppressionPolicy policy {
        clamp_thermal_u8( ipc_st.thermal_level ),
        ipc_st.pause_voice ? static_cast<uint8_t>( 1u ) : static_cast<uint8_t>( 0u ),
        decode_bio_phase( ipc_st.bio_phase ),
    };
    const Status sup_st = ctx.arbiter.update_suppression( policy, now_ns );
    if ( !sup_st.ok() )
        log.warn() << "light-ai-voice: S2S suppression update failed: " << sup_st << '\n';

    if ( barge_in_event )
        abort_s2s_on_barge_in( ctx, now_ns );

    const ArbiterState st = ctx.arbiter.state();
    if ( is_companion_suppressed( policy ) || st == ArbiterState::BargeInCooldown ||
         st == ArbiterState::Suppressed )
    {
        ctx.jitter.reset();
        ctx.next_playout_ns = 0LL;
        return;
    }
    play_one_s2s_frame( ctx, now_ns, log );
}

}  // namespace light_ai::audio
