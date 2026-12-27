// SPDX-License-Identifier: MIT
// src/main_voice.cpp
// Dedicated A55 (0-3) voice daemon (light-ai-voice): sole owner of RKNN_NPU_CORE_2 (KWS/ASR/TTS),
// ALSA USB mic capture + VadTrigger + zero-heap 80-bin MelFrontend + EventFd barge-in abort (< 200 ms),
// CoreIpcShm client (light_ai <-> light-ai-voice), non-blocking CuriosityClient abort signaling,
// and optional Companion S2S UDP receiver + VoiceProducerArbiter + AlsaPlaybackSink.

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <exception>
#include <iostream>
#include <limits>
#include <poll.h>
#include <string>
#include <string_view>

#include "audio/alsa_capture.hpp"
#include "audio/curiosity_client.hpp"
#include "audio/kws_mel_window.hpp"
#include "audio/mel_frontend.hpp"
#include "audio/vocos_rknn_backend.hpp"
#include "audio/voice_daemon_config.hpp"
#include "audio/voice_daemon_helpers.hpp"
#include "audio/voice_npu_stage.hpp"
#include "audio/voice_rknn_backend.hpp"
#include "core/ipc_contracts.hpp"
#include "core/log.hpp"
#include "core/stop_flag.hpp"
#include "core/throw_on.hpp"
#include "platform/event_fd.hpp"
#include "platform/log_sink.hpp"
#include "speech/voice_backup_worker.hpp"
#include "sys/core_ipc_shm.hpp"
#include "sys/cpu_affinity.hpp"
#include "sys/process_env.hpp"
#include "sys/rpath_verify.hpp"
#include "sys/signal_waiter.hpp"

namespace
{

constexpr std::size_t kVoiceScratchOutBytes = 4096u;
constexpr uint64_t kMiBToKiB = 1024u;
constexpr uint64_t kNsPerSec = 1000000000uLL;
constexpr uint64_t kMaxUdpPort = 65535uLL;

using light_ai::audio::ArbiterState;
using light_ai::audio::CoreIpcVoiceTickState;
using light_ai::audio::CurioAbortReason;
using light_ai::audio::CuriosityClient;
using light_ai::audio::KwsWakeState;
using light_ai::audio::VoiceCliStatus;
using light_ai::audio::VoiceDaemonConfig;
using light_ai::audio::VoiceLatentContext;
using light_ai::audio::VoiceS2sContext;
using light_ai::audio::VoiceTickEvents;

uint64_t now_mono_ns() noexcept
{
    struct timespec ts {};
    if ( ::clock_gettime( CLOCK_MONOTONIC, &ts ) != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 )
        return 0uLL;
    return static_cast<uint64_t>( ts.tv_sec ) * kNsPerSec + static_cast<uint64_t>( ts.tv_nsec );
}

int64_t now_realtime_epoch_sec() noexcept
{
    struct timespec ts {};
    if ( ::clock_gettime( CLOCK_REALTIME, &ts ) != 0 || ts.tv_sec < 0 )
        return 0LL;
    return static_cast<int64_t>( ts.tv_sec );
}

int64_t to_i64_ns( const uint64_t ns ) noexcept
{
    const uint64_t max_i64 = static_cast<uint64_t>( std::numeric_limits<int64_t>::max() );
    return static_cast<int64_t>( std::min( ns, max_i64 ) );
}

uint32_t map_dialog_fsm( const light_ai::audio::VoiceState st ) noexcept
{
    switch ( st )
    {
        case light_ai::audio::VoiceState::Stopped:
        case light_ai::audio::VoiceState::IdleListening:
        case light_ai::audio::VoiceState::Faulted:
            return static_cast<uint32_t>( ipc::DialogFsmState::IdleObserve );
        case light_ai::audio::VoiceState::AsrActive:
            return static_cast<uint32_t>( ipc::DialogFsmState::Listening );
        case light_ai::audio::VoiceState::TtsSynthesizing:
            return static_cast<uint32_t>( ipc::DialogFsmState::Speaking );
    }
    return static_cast<uint32_t>( ipc::DialogFsmState::IdleObserve );
}

void print_usage( std::ostream& os )
{
    os << "Usage: light-ai-voice [--kws-model <path>] [options]\n"
       << "  --kws-model <path>        Optional always-on KWS .rknn model (omit to disable KWS; NPU CORE_2)\n"
       << "  --asr-model <path>        Lazy-loaded ASR INT8 .rknn model (MemAvailable >= 1000 MiB)\n"
       << "  --tts-model <path>        Lazy-loaded TTS .rknn model (MemAvailable >= 1000 MiB)\n"
       << "  --device <alsa_dev>       ALSA capture device (default: auto)\n"
       << "  --mem-budget-mib <MiB>    Minimum MemAvailable MiB for lazy-load (default: 1000)\n"
       << "  --core-ipc-shm <name>     CoreIpcShm POSIX SHM name (default: /light_ai_core_ipc_v1)\n"
       << "  --curiosity-sock <path>   Curiosity AF_UNIX socket (default: /run/light_ai_curiosity/curiosity.sock)\n"
       << "  --kws-threshold <float>   KWS wake trigger score threshold in (0, 1] (default: 0.5)\n"
       << "  --enable-s2s              Enable optional Companion S2S UDP receiver + ALSA playback sink\n"
       << "  --enable-social-reward    Enable EventSocialReward IPC emission (default: OFF)\n"
       << "  --playback-device <dev>   ALSA playback device for Companion S2S (default: plughw:2,0)\n"
       << "  --s2s-bind <ipv4>         Companion S2S UDP bind IPv4 (default: 127.0.0.1)\n"
       << "  --s2s-port <port>         Companion S2S UDP port 1..65535 (default: 18424)\n"
       << "  --s2s-key-file <path>     Companion S2S 32-hex key file (0600/0400; required if non-loopback)\n"
       << "  --bio-state-dir <dir>     BioEngine .bion A/B slot directory for paired eMMC backup\n"
       << "  --bio-backup-dir <dir>    eMMC backup root directory for CmdConsolidateEpisodes\n"
       << "  --episodic-db <path>      SQLite WAL episodic DB path for paired eMMC backup\n"
       << "  --latent-bank <path>      Optional VLB1 VoiceLatentBank file for Producer A synthesis\n"
       << "  --vocos-model <path>      Optional Vocos FP16 .rknn model for Producer A synthesis (NPU CORE_2)\n"
       << "  --allow-unlocked-mem      Allow startup without mlockall(MCL_CURRENT) (dev/non-CAP_IPC_LOCK)\n"
       << "  --log-level <level>       debug|info|warn|error (default: info)\n"
       << "  --help                    Show this help message\n";
}

bool parse_u64( std::string_view text, uint64_t& out ) noexcept
{
    if ( text.empty() )
        return false;
    uint64_t val = 0;
    const auto res = std::from_chars( text.data(), text.data() + text.size(), val );
    if ( res.ec != std::errc {} || res.ptr != text.data() + text.size() )
        return false;
    out = val;
    return true;
}

bool parse_log_level( std::string_view text, Log::Level& out ) noexcept
{
    if ( text == "debug" )
    {
        out = Log::Level::Debug;
        return true;
    }
    if ( text == "info" )
    {
        out = Log::Level::Info;
        return true;
    }
    if ( text == "warn" )
    {
        out = Log::Level::Warn;
        return true;
    }
    if ( text == "error" )
    {
        out = Log::Level::Error;
        return true;
    }
    return false;
}

bool parse_backup_option( std::string_view arg, std::string_view value, VoiceDaemonConfig& cfg )
{
    if ( arg == "--bio-state-dir" )
    {
        if ( value.empty() )
            return false;
        cfg.bion_state_dir = std::string( value );
        return true;
    }
    if ( arg == "--bio-backup-dir" )
    {
        if ( value.empty() )
            return false;
        cfg.emmc_backup_dir = std::string( value );
        return true;
    }
    if ( arg == "--episodic-db" )
    {
        if ( value.empty() )
            return false;
        cfg.episodic_db_path = std::string( value );
        return true;
    }
    if ( arg == "--latent-bank" )
    {
        if ( value.empty() )
            return false;
        cfg.latent_bank_path = std::string( value );
        return true;
    }
    if ( arg == "--vocos-model" )
    {
        if ( value.empty() )
            return false;
        cfg.vocos_model_path = std::string( value );
        return true;
    }
    return false;
}

bool parse_s2s_kws_option( std::string_view arg, std::string_view value, VoiceDaemonConfig& cfg )
{
    if ( arg == "--kws-threshold" )
        return light_ai::audio::parse_voice_float_threshold( value, cfg.kws_wake.threshold );
    if ( arg == "--playback-device" )
    {
        if ( value.empty() )
            return false;
        cfg.playback.device = std::string( value );
        return true;
    }
    if ( arg == "--s2s-bind" )
    {
        if ( value.empty() )
            return false;
        cfg.companion_rx.bind_ip = std::string( value );
        return true;
    }
    if ( arg == "--s2s-port" )
    {
        uint64_t port = 0uLL;
        if ( !parse_u64( value, port ) || port == 0uLL || port > kMaxUdpPort )
            return false;
        cfg.companion_rx.port = static_cast<uint16_t>( port );
        return true;
    }
    if ( arg == "--s2s-key-file" )
    {
        if ( value.empty() )
            return false;
        cfg.s2s_key_file = std::string( value );
        return true;
    }
    return false;
}

bool parse_value_option( std::string_view arg, std::string_view value, VoiceDaemonConfig& cfg )
{
    if ( arg == "--kws-model" )
    {
        return light_ai::audio::apply_voice_kws_model_option( value, cfg.npu );
    }
    if ( arg == "--asr-model" )
    {
        cfg.npu.asr_model_path = std::string( value );
        return true;
    }
    if ( arg == "--tts-model" )
    {
        cfg.npu.tts_model_path = std::string( value );
        return true;
    }
    if ( arg == "--device" )
    {
        cfg.alsa.device_name = std::string( value );
        return true;
    }
    if ( arg == "--mem-budget-mib" )
    {
        uint64_t mib = 0;
        constexpr uint64_t max_mib = std::numeric_limits<uint64_t>::max() / kMiBToKiB;
        if ( !parse_u64( value, mib ) || mib == 0u || mib > max_mib )
            return false;
        cfg.npu.min_mem_available_kib = mib * kMiBToKiB;
        return true;
    }
    if ( arg == "--core-ipc-shm" )
    {
        cfg.core_ipc_shm = std::string( value );
        return true;
    }
    if ( arg == "--curiosity-sock" )
    {
        cfg.curiosity_sock = std::string( value );
        return true;
    }
    if ( arg == "--log-level" )
        return parse_log_level( value, cfg.log_level );
    return parse_s2s_kws_option( arg, value, cfg ) || parse_backup_option( arg, value, cfg );
}

bool is_disallowed_s2s_key_arg( const std::string_view arg ) noexcept
{
    return arg == "--s2s-key" || arg.rfind( "--s2s-key=", 0u ) == 0u;
}

VoiceCliStatus parse_cli( int argc, const char* const* argv, VoiceDaemonConfig& cfg, const Log& log )
{
    for ( int i = 1; i < argc; ++i )
    {
        const std::string_view arg( argv[i] );
        if ( arg == "--help" || arg == "-h" )
            return VoiceCliStatus::Help;
        if ( arg == "--allow-unlocked-mem" )
        {
            cfg.allow_unlocked_mem = true;
            continue;
        }
        if ( arg == "--enable-s2s" )
        {
            cfg.enable_companion_s2s = true;
            continue;
        }
        if ( arg == "--enable-social-reward" )
        {
            cfg.enable_social_reward = true;
            continue;
        }
        if ( is_disallowed_s2s_key_arg( arg ) )
        {
            log.error() << "light-ai-voice: --s2s-key is not supported; use --s2s-key-file <0600 path>\n";
            return VoiceCliStatus::Error;
        }
        if ( i + 1 >= argc )
        {
            log.error() << "light-ai-voice: missing value for " << arg << '\n';
            return VoiceCliStatus::Error;
        }
        const std::string_view val( argv[++i] );
        if ( !parse_value_option( arg, val, cfg ) )
        {
            log.error() << "light-ai-voice: invalid option or value: " << arg << ' ' << val << '\n';
            return VoiceCliStatus::Error;
        }
    }
    const Status npu_st = light_ai::audio::validate_voice_npu_config( cfg.npu );
    if ( !npu_st.ok() )
    {
        log.error() << "light-ai-voice: " << npu_st << '\n';
        return VoiceCliStatus::Error;
    }
    const Status alsa_st = light_ai::audio::validate_alsa_capture_config( cfg.alsa );
    if ( !alsa_st.ok() )
    {
        log.error() << "light-ai-voice: " << alsa_st << '\n';
        return VoiceCliStatus::Error;
    }
    const Status s2s_st = light_ai::audio::configure_voice_s2s_auth( cfg );
    if ( !s2s_st.ok() )
    {
        log.error() << "light-ai-voice: " << s2s_st << '\n';
        return VoiceCliStatus::Error;
    }
    return VoiceCliStatus::Run;
}

CoreIpcVoiceTickState sync_core_ipc_voice_tick( const VoiceDaemonConfig& cfg,
                                                light_ai::sys::CoreIpcShmClient& core_ipc,
                                                CuriosityClient& curio,
                                                const uint64_t mono_ns,
                                                uint64_t& last_attach_try_ns,
                                                bool& prev_pause_curiosity,
                                                const Log& log ) noexcept
{
    if ( core_ipc.is_attached() )
        static_cast<void>( core_ipc.verify_or_reattach( mono_ns ) );

    const bool attach_due = ( last_attach_try_ns == 0uLL ) ||
                            ( mono_ns >= last_attach_try_ns && ( mono_ns - last_attach_try_ns ) >= kNsPerSec );
    if ( !core_ipc.is_attached() && !cfg.core_ipc_shm.empty() && attach_due )
    {
        last_attach_try_ns = mono_ns;
        if ( core_ipc.try_attach( cfg.core_ipc_shm ) )
            log.info() << "light-ai-voice: attached CoreIpcShm " << cfg.core_ipc_shm << '\n';
    }
    CoreIpcVoiceTickState tick_st {};
    if ( !core_ipc.is_attached() )
    {
        if ( !cfg.core_ipc_shm.empty() )
            tick_st.bio_phase = static_cast<uint32_t>( ipc::BioPhase::DegradedFreeze );
        return tick_st;
    }

    bool pause_curiosity = false;
    core_ipc.poll_core_state( tick_st.bio_phase, tick_st.thermal_level, pause_curiosity, tick_st.pause_voice );
    tick_st.has_curator_directive = core_ipc.take_curator_directive( tick_st.curator_directive );
    if ( !pause_curiosity )
        prev_pause_curiosity = false;
    if ( pause_curiosity && !prev_pause_curiosity )
    {
        if ( curio.send_abort_all( mono_ns, CurioAbortReason::ThermalL1 ) )
            prev_pause_curiosity = true;
    }
    return tick_st;
}

bool is_voice_speaking( const light_ai::audio::VoiceNpuStage& npu,
                        const VoiceS2sContext& s2s,
                        const VoiceLatentContext& latent ) noexcept
{
    if ( npu.state() == light_ai::audio::VoiceState::TtsSynthesizing || latent.bank.utterance_active() )
        return true;
    if ( !s2s.active )
        return false;
    const ArbiterState st = s2s.arbiter.state();
    return st == ArbiterState::PlayingA || st == ArbiterState::PlayingB;
}

uint32_t resolve_dialog_fsm( const light_ai::audio::VoiceNpuStage& npu,
                             const VoiceS2sContext& s2s,
                             const VoiceLatentContext& latent ) noexcept
{
    if ( is_voice_speaking( npu, s2s, latent ) )
        return static_cast<uint32_t>( ipc::DialogFsmState::Speaking );
    return map_dialog_fsm( npu.state() );
}

void trigger_voice_barge_in( light_ai::audio::VoiceNpuStage& npu,
                             VoiceS2sContext& s2s,
                             VoiceLatentContext& latent,
                             CuriosityClient& curio,
                             const uint64_t mono_ns,
                             VoiceTickEvents& events ) noexcept
{
    if ( npu.state() == light_ai::audio::VoiceState::TtsSynthesizing )
        npu.request_barge_in();
    if ( s2s.barge_in.last_telemetry.valid )
        events.barge_in_telemetry = s2s.barge_in.last_telemetry;
    s2s.barge_in.last_telemetry = {};
    light_ai::audio::abort_voice_latent_utterance( latent, mono_ns );
    npu.set_vocos_priority_active( false );
    light_ai::audio::abort_s2s_on_barge_in( s2s, to_i64_ns( mono_ns ) );
    events.barge_in = true;
    static_cast<void>( curio.send_abort_all( mono_ns, CurioAbortReason::BargeIn ) );
}

void process_audio_frames( const VoiceDaemonConfig& cfg,
                           light_ai::audio::AlsaCapture& capture,
                           light_ai::audio::MelFrontend& mel,
                           light_ai::audio::KwsMelWindowRing& kws_window,
                           const rknn_tensor::TensorDType kws_out_dtype,
                           std::array<uint8_t, light_ai::audio::kMaxKwsPackedBytes>& kws_in_buf,
                           light_ai::audio::VoiceNpuStage& npu,
                           VoiceS2sContext& s2s,
                           VoiceLatentContext& latent,
                           CuriosityClient& curio,
                           const bool pause_voice,
                           KwsWakeState& kws_state,
                           VoiceTickEvents& events,
                           const Log& log ) noexcept
{
    std::array<uint8_t, kVoiceScratchOutBytes> out_buf {};
    uint64_t frame_ns = 0uLL;
    const auto pop_fn = [&capture]( light_ai::audio::AudioFrame& out ) noexcept { return capture.pop_frame( out ); };
    const auto on_frame =
        [&cfg, &npu, &s2s, &latent, &curio, &events, &frame_ns, &log]( light_ai::audio::AudioFrame& frame ) noexcept
    {
        frame_ns = now_mono_ns();
        const bool speaking = is_voice_speaking( npu, s2s, latent );
        bool clean_vad_active = ( frame.vad_active != 0u );
        bool aec_processed = false;
        if ( s2s.active )
        {
            aec_processed =
                light_ai::audio::process_voice_aec_frame( s2s, cfg, frame, clean_vad_active, speaking, &log );
            s2s.arbiter.tag_capture_frame( frame, to_i64_ns( frame_ns ) );
        }
        const bool want_barge_in = light_ai::audio::should_trigger_post_aec_barge_in(
            s2s, speaking, aec_processed, clean_vad_active, cfg.barge_in, to_i64_ns( frame_ns ) );
        if ( !events.barge_in && want_barge_in )
            trigger_voice_barge_in( npu, s2s, latent, curio, frame_ns, events );
    };
    const auto on_mel = [&npu, &kws_window]( const light_ai::audio::AudioFrame&,
                                             const light_ai::audio::MelFrame& mel_frame ) noexcept
    {
        if ( npu.kws_disabled() )
            return false;
        return kws_window.push( mel_frame.bins.data(), mel_frame.bins.size() ) && kws_window.ready();
    };
    const auto on_kws = [&cfg, &kws_window, kws_out_dtype, &kws_in_buf, &npu, &kws_state, &events, &out_buf, &frame_ns,
                         &log]( const light_ai::audio::AudioFrame&, const light_ai::audio::MelFrame& ) noexcept
    {
        if ( npu.kws_disabled() )
            return;
        const std::size_t in_bytes = kws_window.expected_in_bytes();
        if ( !kws_window.pack( kws_in_buf.data(), kws_in_buf.size() ) )
            return;
        std::size_t out_bytes = 0u;
        const Status st = npu.run_kws( kws_in_buf.data(), in_bytes, out_buf.data(), out_buf.size(), out_bytes );
        if ( !st.ok() )
        {
            log.warn() << "light-ai-voice: KWS inference failed: " << st << '\n';
            return;
        }
        if ( light_ai::audio::evaluate_kws_wake(
                 out_buf.data(), out_bytes, kws_out_dtype, cfg.kws_wake, frame_ns, kws_state ) )
            events.kws_wake = true;
    };
    if ( pause_voice )
        kws_window.reset();
    std::size_t kws_skipped = 0u;
    static_cast<void>( light_ai::audio::drain_voice_capture_frames(
        pop_fn, mel, pause_voice, on_frame, on_mel, on_kws, &kws_skipped ) );
    if ( events.barge_in && events.barge_in_telemetry.valid )
    {
        const light_ai::audio::BargeInTelemetry& bt = events.barge_in_telemetry;
        log.info() << "light-ai-voice: barge-in residual_rms=" << bt.residual_rms
                   << " expected_echo_rms=" << bt.expected_echo_rms << " gain_g=" << bt.gain_estimate
                   << " erle_db=" << bt.erle_db << " speech_ms=" << bt.speech_elapsed_ms
                   << " delay_est_samples=" << bt.delay_est_samples
                   << " drift_adjust_samples=" << bt.drift_adjust_samples << " resync_epoch=" << bt.resync_epoch
                   << " playback_xrun=" << bt.playback_xrun << " capture_loss=" << bt.capture_loss << '\n';
    }
    if ( kws_skipped > 0u )
        log.debug() << "light-ai-voice: skipped " << kws_skipped << " KWS frames during backlog drain\n";
}

void start_backup_worker_if_configured( const VoiceDaemonConfig& cfg,
                                        light_ai::speech::VoiceBackupWorker& worker,
                                        const Log& log ) noexcept
{
    if ( !light_ai::audio::validate_voice_backup_config( cfg, log ) )
        return;
    try
    {
        light_ai::speech::VoiceBackupWorkerConfig wcfg {};
        wcfg.bion_state_dir = cfg.bion_state_dir;
        wcfg.emmc_backup_dir = cfg.emmc_backup_dir;
        wcfg.episodic_db_path = cfg.episodic_db_path;
        wcfg.enforce_used_limit_75pct = true;
        wcfg.lower_thread_priority = true;
        const Status st = worker.start( wcfg, log );
        if ( st.ok() )
            log.info() << "light-ai-voice: started non-RT eMMC backup worker\n";
        else
            log.warn() << "light-ai-voice: failed to start eMMC backup worker: " << st << '\n';
    }
    catch ( const std::exception& )
    {
        // Startup backup worker failure must not abort noexcept helper.
    }
}

void drain_and_submit_backup_cmd( light_ai::sys::CoreIpcShmClient& core_ipc,
                                  light_ai::speech::VoiceBackupWorker& backup_worker ) noexcept
{
    if ( !core_ipc.is_attached() )
        return;
    ipc::CmdConsolidateEpisodes cmd {};
    if ( !core_ipc.take_consolidate_episodes( cmd ) )
        return;
    (void)backup_worker.submit( cmd, now_realtime_epoch_sec() );
}

void poll_and_dispatch_remap_batch( light_ai::sys::CoreIpcShmClient& core_ipc,
                                    light_ai::speech::VoiceBackupWorker& backup_worker,
                                    const uint64_t mono_ns,
                                    const Log& log )
{
    if ( !core_ipc.is_attached() )
        return;
    ipc::MemoryRemapMailbox batch {};
    bool core_restarted = false;
    const bool have_batch = core_ipc.try_poll_remap_batch( batch, core_restarted );
    if ( have_batch && !backup_worker.submit_remap( batch ) )
        log.warn() << "light-ai-voice: Tier-1 remap batch gen=" << batch.bion_generation_id << " not queued\n";

    uint64_t ack_gen_id = 0uLL;
    uint32_t ack_status = 0u;
    for ( size_t i = 0u; i < light_ai::speech::kVoiceBackupRemapQueueCapacity; ++i )
    {
        if ( !backup_worker.take_completed_remap_ack( ack_gen_id, ack_status ) )
            break;
        static_cast<void>( core_ipc.ack_remap_batch( mono_ns, ack_gen_id, ack_status ) );
    }
}

void maybe_push_social_reward_on_wake( const VoiceDaemonConfig& cfg,
                                       light_ai::sys::CoreIpcShmClient& core_ipc,
                                       const uint64_t mono_ns,
                                       const bool kws_wake ) noexcept
{
    if ( !cfg.enable_social_reward || !kws_wake || !core_ipc.is_attached() )
        return;
    constexpr int32_t default_social_reward_q16 = 16384;  // +0.25 bounded social reward pulse
    const ipc::EventSocialReward ev { mono_ns, 0uLL, default_social_reward_q16, 0u };
    static_cast<void>( core_ipc.push_social_reward( ev ) );
}

void handle_s2s_rx_poll_error( pollfd& s2s_fd,
                               VoiceS2sContext& s2s,
                               const VoiceLatentContext& latent,
                               const Log& log ) noexcept
{
    if ( s2s_fd.fd < 0 || ( s2s_fd.revents & ( POLLERR | POLLNVAL ) ) == 0 )
        return;
    log.warn() << "light-ai-voice: Companion S2S UDP fd error; closing S2S UDP receiver\n";
    s2s.rx.close();
    s2s.jitter.reset();
    s2s.next_playout_ns = 0LL;
    s2s.s2s_rx_active = false;
    const Status finish_st = s2s.arbiter.finish_producer_b( to_i64_ns( now_mono_ns() ) );
    if ( !finish_st.ok() )
        log.debug() << "light-ai-voice: S2S producer B finish on fd error: " << finish_st << '\n';
    if ( !latent.active )
        light_ai::audio::shutdown_voice_s2s_context( s2s );
    s2s_fd.fd = -1;
}

void log_aec_sync_telemetry_if_due( const VoiceS2sContext& s2s,
                                    const light_ai::audio::AlsaCaptureStats& cap_stats,
                                    const uint64_t step_ns,
                                    uint64_t& last_aec_telemetry_ns,
                                    const Log& log ) noexcept
{
    if ( !s2s.active )
        return;
    const bool due = ( last_aec_telemetry_ns == 0uLL ) ||
                     ( step_ns >= last_aec_telemetry_ns &&
                       ( step_ns - last_aec_telemetry_ns ) >= light_ai::audio::kVoiceTelemetryIntervalNs );
    if ( !due )
        return;
    last_aec_telemetry_ns = step_ns;
    const uint64_t cap_loss =
        std::max( s2s.aec_sync.capture_loss_count, cap_stats.frames_dropped + cap_stats.xrun_recoveries );
    log.info() << "light-ai-voice: aec_sync delay_est_samples=" << s2s.aec_sync.delay_est_samples
               << " drift_adjust_samples=" << s2s.aec_sync.drift_adjust_samples
               << " resync_epoch=" << s2s.aec_sync.resync_epoch
               << " playback_xrun=" << s2s.sink.xrun_count() << " capture_loss=" << cap_loss
               << " raw_q=" << s2s.aec_sync.last_raw_q_16k
               << " raw_dt=" << s2s.aec_sync.last_raw_dt_16k
               << " raw_delay=" << s2s.aec_sync.last_raw_pb_delay_16k
               << " partial_writes=" << s2s.sink.partial_write_count()
               << " partial_write_err=" << s2s.sink.partial_write_error_count()
               << " write_err=" << s2s.sink.write_error_count()
               << " delay_err=" << s2s.sink.delay_error_count()
               << " staged_resets=" << cap_stats.staged_frames_resets
               << " s2s_busy_drop=" << s2s.s2s_frames_dropped_busy << '\n';
}

Status run_voice_loop( const VoiceDaemonConfig& cfg,
                       light_ai::audio::AlsaCapture& capture,
                       light_ai::audio::MelFrontend& mel,
                       light_ai::audio::KwsMelWindowRing& kws_window,
                       const rknn_tensor::TensorDType kws_out_dtype,
                       std::array<uint8_t, light_ai::audio::kMaxKwsPackedBytes>& kws_in_buf,
                       light_ai::audio::VoiceNpuStage& npu,
                       VoiceS2sContext& s2s,
                       VoiceLatentContext& latent,
                       light_ai::sys::CoreIpcShmClient& core_ipc,
                       light_ai::speech::VoiceBackupWorker& backup_worker,
                       CuriosityClient& curio,
                       const light_ai::platform::EventFd& vad_wake_efd,
                       const StopFlag& stop,
                       const Log& log ) noexcept
{
    std::array<pollfd, 3u> fds {};
    fds[0].fd = vad_wake_efd.fd();
    fds[0].events = POLLIN;
    fds[1].fd = stop.wake_fd();
    fds[1].events = POLLIN;
    fds[2].fd = s2s.s2s_rx_active ? s2s.rx.fd() : -1;
    fds[2].events = POLLIN;

    uint64_t last_attach_try_ns = 0uLL;
    uint64_t last_aec_telemetry_ns = 0uLL;
    KwsWakeState kws_state {};
    bool no_aec_warned = false;
    bool prev_pause_curiosity = false;

    while ( !stop.requested() )
    {
        const int timeout_ms =
            light_ai::audio::select_voice_poll_timeout_ms( s2s.active, latent.bank.utterance_active() );
        const int rc = ::poll( fds.data(), static_cast<nfds_t>( fds.size() ), timeout_ms );
        if ( rc < 0 )
        {
            if ( errno == EINTR )
                continue;
            return make_status( Errc::Failed, "main_voice poll() failed" );
        }
        if ( stop.requested() )
            break;
        handle_s2s_rx_poll_error( fds[2], s2s, latent, log );

        const uint64_t mono_ns = now_mono_ns();
        const CoreIpcVoiceTickState ipc_st = sync_core_ipc_voice_tick(
            cfg, core_ipc, curio, mono_ns, last_attach_try_ns, prev_pause_curiosity, log );
        drain_and_submit_backup_cmd( core_ipc, backup_worker );
        poll_and_dispatch_remap_batch( core_ipc, backup_worker, mono_ns, log );

        VoiceTickEvents events {};
        if ( ( fds[0].revents & POLLIN ) != 0 )
            static_cast<void>( light_ai::audio::handle_voice_vad_wake_event(
                is_voice_speaking( npu, s2s, latent ), curio, vad_wake_efd, mono_ns ) );

        process_audio_frames( cfg, capture, mel, kws_window, kws_out_dtype, kws_in_buf,
                              npu, s2s, latent, curio, ipc_st.pause_voice, kws_state, events, log );
        const uint64_t step_ns = now_mono_ns();
        light_ai::audio::sync_voice_arbiter_policy( s2s, ipc_st, events.barge_in, to_i64_ns( step_ns ), log );
        static_cast<void>(
            light_ai::audio::step_voice_latent_bank( latent, s2s, ipc_st, events.barge_in, step_ns, log ) );
        npu.set_vocos_priority_active( latent.bank.utterance_active() );
        light_ai::audio::step_companion_s2s( s2s, ipc_st, events.barge_in, to_i64_ns( step_ns ), log, false );
        light_ai::audio::note_speech_aec_unavailable_once(
            is_voice_speaking( npu, s2s, latent ), s2s, no_aec_warned, log );
        if ( core_ipc.is_attached() )
            core_ipc.publish_voice_state(
                step_ns, resolve_dialog_fsm( npu, s2s, latent ), events.barge_in, events.kws_wake );
        maybe_push_social_reward_on_wake( cfg, core_ipc, step_ns, events.kws_wake );
        const light_ai::audio::AlsaCaptureStats cap_stats = capture.stats();
        log_aec_sync_telemetry_if_due( s2s, cap_stats, step_ns, last_aec_telemetry_ns, log );
        if ( !cap_stats.running )
            return make_status( Errc::Failed, "ALSA capture thread exited unexpectedly" );
    }
    return {};
}

void shutdown_voice_runtime( VoiceS2sContext& s2s,
                             VoiceLatentContext& latent,
                             light_ai::audio::VocosRknnBackend& vocos_backend,
                             light_ai::audio::AlsaCapture& capture,
                             light_ai::audio::VoiceNpuStage& npu,
                             light_ai::sys::CoreIpcShmClient& core_ipc,
                             light_ai::speech::VoiceBackupWorker& backup_worker ) noexcept
{
    light_ai::audio::shutdown_voice_latent_context( latent, now_mono_ns() );
    latent.synth_fn = nullptr;
    latent.window_synth_fn = nullptr;
    latent.window_batch_frames = 0u;
    latent.synth_ctx = nullptr;
    npu.set_vocos_priority_active( false );
    vocos_backend.unload();
    light_ai::audio::shutdown_voice_s2s_context( s2s );
    capture.stop();
    npu.stop();
    core_ipc.detach();
    backup_worker.stop();
}

void start_voice_latent_if_configured( const VoiceDaemonConfig& cfg,
                                       VoiceLatentContext& latent,
                                       light_ai::audio::VoiceNpuStage& npu,
                                       light_ai::audio::VocosRknnBackend& vocos_backend,
                                       const Log& log ) noexcept
{
    if ( !cfg.latent_bank_path.empty() )
    {
        const Status st = light_ai::audio::init_voice_latent_context( cfg, latent, log );
        if ( !st.ok() )
            log.warn() << "light-ai-voice: VoiceLatentBank load failed (" << st << "), continuing without Producer A\n";
    }
    if ( cfg.vocos_model_path.empty() )
        return;
    if ( !latent.active )
    {
        log.warn() << "light-ai-voice: --vocos-model ignored without active VoiceLatentBank\n";
        return;
    }
    const Status vst = vocos_backend.load( cfg.vocos_model_path, npu );
    if ( !vst.ok() )
    {
        log.warn() << "light-ai-voice: Vocos RKNN load failed (" << vst << "), continuing without Producer A synth\n";
        return;
    }
    const light_ai::audio::VocosIoContract& contract = vocos_backend.contract();
    if ( contract.mode == light_ai::audio::VocosModelMode::ContextWindow )
    {
        latent.window_synth_fn = vocos_backend.window_synth_fn();
        latent.window_batch_frames = static_cast<uint32_t>( contract.output_frames );
        latent.synth_fn = nullptr;
        latent.synth_ctx = &vocos_backend;
        return;
    }
    log.warn() << "light-ai-voice: loaded single-frame Vocos model; unsuitable for speech\n";
    latent.window_synth_fn = nullptr;
    latent.window_batch_frames = 0u;
    latent.synth_fn = vocos_backend.synth_fn();
    latent.synth_ctx = &vocos_backend;
}

bool start_voice_s2s_if_enabled( const VoiceDaemonConfig& cfg,
                                 const VoiceLatentContext& latent,
                                 VoiceS2sContext& s2s,
                                 const Log& log ) noexcept
{
    if ( !cfg.enable_companion_s2s && !latent.active )
        return true;
    const Status s2s_st = light_ai::audio::init_voice_s2s_context( cfg, s2s, log );
    if ( !s2s_st.ok() )
    {
        log.error() << "light-ai-voice: playback/S2S init failed: " << s2s_st << '\n';
        return false;
    }
    return true;
}

int run_voice_runtime( VoiceDaemonConfig& cfg, SignalWaiter& waiter, const StopFlag& stop, const Log& log )
{
    light_ai::platform::EventFd vad_wake_efd;
    if ( !vad_wake_efd.open() )
        throw_on( make_status( Errc::Failed, "failed to open voice VAD wake eventfd" ), "eventfd" );
    light_ai::platform::EventFd barge_in_efd;
    if ( !barge_in_efd.open() )
        throw_on( make_status( Errc::Failed, "failed to open voice barge-in eventfd" ), "eventfd" );

    light_ai::sys::CoreIpcShmClient core_ipc;
    if ( !cfg.core_ipc_shm.empty() && core_ipc.try_attach( cfg.core_ipc_shm ) )
        log.info() << "light-ai-voice: attached CoreIpcShm " << cfg.core_ipc_shm << '\n';

    light_ai::speech::VoiceBackupWorker backup_worker;
    start_backup_worker_if_configured( cfg, backup_worker, log );

    CuriosityClient curio;
    if ( !cfg.curiosity_sock.empty() && !curio.configure( cfg.curiosity_sock ) )
        log.warn() << "light-ai-voice: invalid curiosity socket path: " << cfg.curiosity_sock << '\n';

    light_ai::audio::MelFrontend mel;
    light_ai::audio::VoiceRknnBackend rknn_backend( log );
    light_ai::audio::VoiceNpuStage npu;
    throw_on( npu.start( cfg.npu, rknn_backend.make_ops(), &log, &barge_in_efd ), "voice_npu_start" );
    light_ai::audio::KwsIoContract kws_contract {};
    light_ai::audio::KwsMelWindowRing kws_window;
    if ( npu.kws_disabled() )
    {
        if ( !cfg.npu.kws_model_path.empty() )
            log.warn() << "light-ai-voice: running without always-on KWS (disabled at startup)\n";
    }
    else
    {
        throw_on( npu.kws_io_contract( kws_contract ), "kws_io_contract" );
        throw_on( kws_window.configure( kws_contract.window_frames, kws_contract.in_dtype ), "kws_window_configure" );
    }
    std::array<uint8_t, light_ai::audio::kMaxKwsPackedBytes> kws_in_buf {};

    light_ai::audio::AlsaCapture capture;
    throw_on( capture.start( cfg.alsa, &log, &vad_wake_efd, nullptr, &stop ), "alsa_capture_start" );

    VoiceLatentContext latent;
    light_ai::audio::VocosRknnBackend vocos_backend( log );
    start_voice_latent_if_configured( cfg, latent, npu, vocos_backend, log );
    VoiceS2sContext s2s;
    const bool s2s_ok = start_voice_s2s_if_enabled( cfg, latent, s2s, log );
    light_ai::audio::scrub_companion_s2s_auth_key( cfg.companion_rx.auth_key );
    if ( !s2s_ok || !lock_process_memory( log, cfg.allow_unlocked_mem ) )
    {
        shutdown_voice_runtime( s2s, latent, vocos_backend, capture, npu, core_ipc, backup_worker );
        return 3;
    }
    const SignalWaiter::Armed armed( waiter );
    const Status rst = run_voice_loop( cfg, capture, mel, kws_window, kws_contract.out_dtype, kws_in_buf,
                                       npu, s2s, latent, core_ipc, backup_worker, curio, vad_wake_efd, stop, log );
    shutdown_voice_runtime( s2s, latent, vocos_backend, capture, npu, core_ipc, backup_worker );
    return rst.ok() ? 0 : 1;
}

}  // namespace

int main( int argc, char* const* argv )
{
    const Log cli_log( std::cout, std::cerr );
    VoiceDaemonConfig cfg {};
    cfg.playback.continuous_stream = true;
    switch ( parse_cli( argc, argv, cfg, cli_log ) )
    {
        case VoiceCliStatus::Help:
            print_usage( std::cout );
            return 0;
        case VoiceCliStatus::Error:
            return 2;
        case VoiceCliStatus::Run:
            break;
    }

    try
    {
        const ProcessEnv env;
        configure_rt_allocator( cli_log );
        pin_current_thread_to_little_cores( "light-ai-voice", cli_log );
        light_ai::platform::AsyncLogSink async_sink( std::cout, std::cerr );
        const Log log( async_sink.sink_fn(), cfg.log_level );

#ifdef LIGHT_AI_DEPS_LIB_PREFIX
        constexpr std::string_view deps_prefix = LIGHT_AI_DEPS_LIB_PREFIX;
#else
        constexpr std::string_view deps_prefix = light_ai::sys::kDefaultDepsLibPrefix;
#endif
        throw_on( light_ai::sys::verify_ffmpeg_rpath( deps_prefix, log, false ), "rpath_verify" );

        StopFlag stop;
        SignalWaiter waiter( env, stop );
        return run_voice_runtime( cfg, waiter, stop, log );
    }
    catch ( const std::exception& e )
    {
        light_ai::audio::scrub_companion_s2s_auth_key( cfg.companion_rx.auth_key );
        cli_log.error() << "Fatal: " << e.what() << '\n';
        return 3;
    }
}
