// SPDX-License-Identifier: MIT
// src/audio/voice_daemon_helpers.cpp
// SDK-free helpers for KWS wake threshold/debounce (C-05) and Companion S2S runtime wiring (C-03).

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

void update_s2s_barge_in( VoiceS2sContext& ctx, const bool barge_in_event, const int64_t now_ns ) noexcept
{
    if ( barge_in_event )
    {
        static_cast<void>( ctx.arbiter.trigger_barge_in( now_ns ) );
        ctx.jitter.reset();
        ctx.barge_in_until_ns = ( now_ns <= ( std::numeric_limits<int64_t>::max() - kVoiceBargeInCooldownNs ) )
                                    ? ( now_ns + kVoiceBargeInCooldownNs )
                                    : std::numeric_limits<int64_t>::max();
        return;
    }
    if ( ctx.arbiter.state() == ArbiterState::BargeInCooldown && now_ns >= ctx.barge_in_until_ns )
    {
        ctx.arbiter.clear_barge_in();
        ctx.barge_in_until_ns = 0LL;
    }
}

void drain_s2s_jitter_frames( VoiceS2sContext& ctx, const int64_t now_ns, const Log& log ) noexcept
{
    for ( uint32_t step = 0u; step < kCompanionJitterSlots; ++step )
    {
        if ( step > 0u && ctx.jitter.queued_frames() == 0u )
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
                    if ( !wst.ok() && wst.code() != Errc::Busy )
                        log.warn() << "light-ai-voice: S2S playback write failed: " << wst << '\n';
                }
                if ( pop == CompanionPopResult::UnderrunFade )
                    return;
                break;
            case CompanionPopResult::EndOfStream:
            case CompanionPopResult::IdleTimeout:
                static_cast<void>( ctx.arbiter.finish_producer_b( now_ns ) );
                return;
            case CompanionPopResult::Buffering:
                return;
        }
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
                        const float threshold,
                        const uint64_t mono_ns,
                        const uint64_t cooldown_ns,
                        uint64_t& last_wake_ns ) noexcept
{
    if ( out_data == nullptr || out_bytes < sizeof( float ) )
        return false;
    if ( !std::isfinite( threshold ) || threshold <= 0.0f || threshold > 1.0f )
        return false;

    float score = 0.0f;
    std::memcpy( &score, out_data, sizeof( float ) );
    if ( !std::isfinite( score ) || score < threshold )
        return false;

    if ( last_wake_ns != 0uLL && mono_ns >= last_wake_ns &&
         ( mono_ns - last_wake_ns ) < cooldown_ns )
    {
        return false;
    }

    last_wake_ns = ( mono_ns == 0uLL ) ? 1uLL : mono_ns;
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
    ctx.active = false;
}

void step_companion_s2s( VoiceS2sContext& ctx,
                         const CoreIpcVoiceTickState& ipc_st,
                         const bool barge_in_event,
                         const int64_t now_ns,
                         const Log& log ) noexcept
{
    if ( !ctx.active )
        return;

    const VoiceSuppressionPolicy policy {
        clamp_thermal_u8( ipc_st.thermal_level ),
        ipc_st.pause_voice ? static_cast<uint8_t>( 1u ) : static_cast<uint8_t>( 0u ),
        decode_bio_phase( ipc_st.bio_phase ),
    };
    const Status sup_st = ctx.arbiter.update_suppression( policy, now_ns );
    if ( !sup_st.ok() )
        log.warn() << "light-ai-voice: S2S suppression update failed: " << sup_st << '\n';

    // Drain socket before barge-in/suppression reset so stale pre-barge-in datagrams are discarded.
    const Status rx_st = ctx.rx.poll_receive( ctx.jitter, now_ns );
    if ( !rx_st.ok() )
        log.warn() << "light-ai-voice: S2S UDP receive error: " << rx_st << '\n';

    update_s2s_barge_in( ctx, barge_in_event, now_ns );

    const ArbiterState st = ctx.arbiter.state();
    if ( st == ArbiterState::BargeInCooldown || st == ArbiterState::Suppressed )
    {
        ctx.jitter.reset();
        return;
    }
    drain_s2s_jitter_frames( ctx, now_ns, log );
}

}  // namespace light_ai::audio
