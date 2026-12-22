// SPDX-License-Identifier: MIT
// src/main_voice.cpp
// Dedicated A55 (0-3) voice daemon (light-ai-voice): sole owner of RKNN_NPU_CORE_2 (KWS/ASR/TTS),
// ALSA USB mic capture + VadTrigger + zero-heap 80-bin MelFrontend + EventFd barge-in abort (< 200 ms).

#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <poll.h>
#include <string>
#include <string_view>

#include "audio/alsa_capture.hpp"
#include "audio/mel_frontend.hpp"
#include "audio/voice_daemon_config.hpp"
#include "audio/voice_npu_stage.hpp"
#include "audio/voice_rknn_backend.hpp"
#include "core/log.hpp"
#include "core/stop_flag.hpp"
#include "core/throw_on.hpp"
#include "platform/event_fd.hpp"
#include "platform/log_sink.hpp"
#include "sys/cpu_affinity.hpp"
#include "sys/process_env.hpp"
#include "sys/rpath_verify.hpp"
#include "sys/signal_waiter.hpp"

namespace
{

constexpr int kVoicePollTimeoutMs = 50;
constexpr std::size_t kVoiceScratchOutBytes = 4096u;
constexpr uint64_t kMiBToKiB = 1024u;

using light_ai::audio::VoiceCliStatus;
using light_ai::audio::VoiceDaemonConfig;

void print_usage( std::ostream& os )
{
    os << "Usage: light-ai-voice --kws-model <path> [options]\n"
       << "  --kws-model <path>        Always-on KWS .rknn model (required, pinned to NPU CORE_2)\n"
       << "  --asr-model <path>        Lazy-loaded ASR INT8 .rknn model (MemAvailable >= 1000 MiB)\n"
       << "  --tts-model <path>        Lazy-loaded TTS .rknn model (MemAvailable >= 1000 MiB)\n"
       << "  --device <alsa_dev>       ALSA capture device (default: auto)\n"
       << "  --mem-budget-mib <MiB>    Minimum MemAvailable MiB for lazy-load (default: 1000)\n"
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

bool parse_value_option( std::string_view arg, std::string_view value, VoiceDaemonConfig& cfg )
{
    if ( arg == "--kws-model" )
    {
        cfg.npu.kws_model_path = std::string( value );
        return true;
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
    if ( arg == "--log-level" )
        return parse_log_level( value, cfg.log_level );
    return false;
}

VoiceCliStatus parse_cli( int argc, const char* const* argv, VoiceDaemonConfig& cfg, const Log& log )
{
    for ( int i = 1; i < argc; ++i )
    {
        const std::string_view arg( argv[i] );
        if ( arg == "--help" || arg == "-h" )
            return VoiceCliStatus::Help;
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
    return VoiceCliStatus::Run;
}

void process_audio_frames( light_ai::audio::AlsaCapture& capture,
                           light_ai::audio::MelFrontend& mel,
                           light_ai::audio::VoiceNpuStage& npu,
                           const Log& log ) noexcept
{
    light_ai::audio::AudioFrame frame {};
    light_ai::audio::MelFrame mel_frame {};
    std::array<uint8_t, kVoiceScratchOutBytes> out_buf {};

    while ( capture.pop_frame( frame ) )
    {
        if ( frame.vad_active != 0u && npu.state() == light_ai::audio::VoiceState::TtsSynthesizing )
            npu.request_barge_in();
        if ( !mel.push_frame( frame, mel_frame ) )
            continue;

        std::size_t out_bytes = 0;
        const Status st = npu.run_kws( mel_frame.bins.data(),
                                       mel_frame.bins.size() * sizeof( float ),
                                       out_buf.data(), out_buf.size(), out_bytes );
        if ( !st.ok() )
            log.warn() << "light-ai-voice: KWS inference failed: " << st << '\n';
    }
}

Status run_voice_loop( light_ai::audio::AlsaCapture& capture,
                       light_ai::audio::MelFrontend& mel,
                       light_ai::audio::VoiceNpuStage& npu,
                       const light_ai::platform::EventFd& vad_wake_efd,
                       const StopFlag& stop,
                       const Log& log ) noexcept
{
    std::array<pollfd, 2u> fds {};
    fds[0].fd = vad_wake_efd.fd();
    fds[0].events = POLLIN;
    fds[1].fd = stop.wake_fd();
    fds[1].events = POLLIN;

    while ( !stop.requested() )
    {
        const int rc = ::poll( fds.data(), static_cast<nfds_t>( fds.size() ), kVoicePollTimeoutMs );
        if ( rc < 0 )
        {
            if ( errno == EINTR )
                continue;
            return make_status( Errc::Failed, "main_voice poll() failed" );
        }
        if ( stop.requested() )
            break;
        if ( ( fds[0].revents & POLLIN ) != 0 )
        {
            vad_wake_efd.drain();
            if ( npu.state() == light_ai::audio::VoiceState::TtsSynthesizing )
                npu.request_barge_in();
        }
        process_audio_frames( capture, mel, npu, log );
        if ( !capture.stats().running )
            return make_status( Errc::Failed, "ALSA capture thread exited unexpectedly" );
    }
    return {};
}

}  // namespace

int main( int argc, char* const* argv )
{
    const Log cli_log( std::cout, std::cerr );
    VoiceDaemonConfig cfg {};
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
        // Pin main thread to A55 (0-3) before spawning AsyncLogSink and worker threads so all children inherit little-core mask.
        pin_current_thread_to_little_cores( "light-ai-voice", cli_log );
        light_ai::platform::AsyncLogSink async_sink( std::cout, std::cerr );
        const Log log( async_sink.sink_fn(), cfg.log_level );

#ifdef LIGHT_AI_DEPS_LIB_PREFIX
        constexpr std::string_view deps_prefix = LIGHT_AI_DEPS_LIB_PREFIX;
#else
        constexpr std::string_view deps_prefix = light_ai::sys::kDefaultDepsLibPrefix;
#endif
        throw_on( light_ai::sys::verify_ffmpeg_rpath( deps_prefix, log ), "rpath_verify" );

        StopFlag stop;
        SignalWaiter waiter( env, stop );
        light_ai::platform::EventFd vad_wake_efd;
        if ( !vad_wake_efd.open() )
            throw_on( make_status( Errc::Failed, "failed to open voice VAD wake eventfd" ), "eventfd" );
        light_ai::platform::EventFd barge_in_efd;
        if ( !barge_in_efd.open() )
            throw_on( make_status( Errc::Failed, "failed to open voice barge-in eventfd" ), "eventfd" );

        light_ai::audio::MelFrontend mel;
        light_ai::audio::VoiceRknnBackend rknn_backend( log );
        light_ai::audio::VoiceNpuStage npu;
        throw_on( npu.start( cfg.npu, rknn_backend.make_ops(), &log, &barge_in_efd ), "voice_npu_start" );

        light_ai::audio::AlsaCapture capture;
        throw_on( capture.start( cfg.alsa, &log, &vad_wake_efd ), "alsa_capture_start" );

        static_cast<void>( lock_process_memory( log, true ) );
        const SignalWaiter::Armed armed( waiter );
        const Status rst = run_voice_loop( capture, mel, npu, vad_wake_efd, stop, log );
        capture.stop();
        npu.stop();
        return rst.ok() ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        cli_log.error() << "Fatal: " << e.what() << '\n';
        return 3;
    }
}
