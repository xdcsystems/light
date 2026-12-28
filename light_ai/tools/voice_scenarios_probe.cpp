// SPDX-License-Identifier: MIT
// tools/voice_scenarios_probe.cpp
// Standalone unattended 4-scenario audio/AEC/barge-in probe for CoolPi RK3588.
// Reuses the exact production audio/AEC classes compiled into light-ai-voice without modifying it.

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "core/log.hpp"
#include "core/status.hpp"
#include "core/stop_flag.hpp"
#include "platform/log_sink.hpp"
#include "sys/cpu_affinity.hpp"
#include "sys/process_env.hpp"
#include "sys/signal_waiter.hpp"
#include "voice_scenarios_probe_lib.hpp"

namespace
{

using light_ai::tools::PhraseMetrics;
using light_ai::tools::VoiceProbeConfig;
using light_ai::tools::VoiceProbeReport;

enum class ProbeCliAction : uint8_t
{
    Run = 0,
    Help = 1,
    Error = 2,
};

struct ProbeCliOptions
{
    VoiceProbeConfig cfg {};
    std::string json_out_path;
    Log::Level log_level = Log::Level::Info;
};

void print_usage( std::ostream& os )
{
    os << "Usage: voice_scenarios_probe [options]\n"
       << "  --device <alsa_dev>       ALSA capture device (default: auto)\n"
       << "  --playback-device <dev>   ALSA playback device (default: plughw:2,0)\n"
       << "  --phrase-ms <ms>          Phrase duration in [200, 5000] (default: 600)\n"
       << "  --pause-ms <ms>           Pause between phrases in [100, 5000] (default: 320)\n"
       << "  --stall-ms <ms>           Scenario 3 main-loop stall in [50, 500] (default: 200)\n"
       << "  --amplitude <0..0.9>      Phrase amplitude (default: 0.25)\n"
       << "  --lag-tol <samples>       Scenario 4 lag tolerance around -160, at most 40 (default: 40.0)\n"
       << "  --json-out <path>         Optional path to write JSON summary\n"
       << "  --log-level <level>       debug|info|warn|error (default: info)\n"
       << "  --help                    Show this help message\n";
}

bool parse_u32( const std::string_view text, uint32_t& out ) noexcept
{
    if ( text.empty() )
        return false;
    uint32_t val = 0u;
    const auto res = std::from_chars( text.data(), text.data() + text.size(), val );
    if ( res.ec != std::errc {} || res.ptr != text.data() + text.size() )
        return false;
    out = val;
    return true;
}

bool parse_f32( const std::string_view text, float& out )
{
    if ( text.empty() )
        return false;
    const std::string copy( text );
    char* end = nullptr;
    errno = 0;
    const float val = std::strtof( copy.c_str(), &end );
    if ( errno == ERANGE || end == nullptr || *end != '\0' || !std::isfinite( val ) )
        return false;
    out = val;
    return true;
}

bool parse_log_level( const std::string_view text, Log::Level& out ) noexcept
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

bool apply_value_option( const std::string_view arg, const std::string_view val, ProbeCliOptions& opts )
{
    if ( arg == "--device" )
    {
        if ( val.empty() )
            return false;
        opts.cfg.capture_device = std::string( val );
        return true;
    }
    if ( arg == "--playback-device" )
    {
        if ( val.empty() )
            return false;
        opts.cfg.playback_device = std::string( val );
        return true;
    }
    if ( arg == "--phrase-ms" )
        return parse_u32( val, opts.cfg.phrase_ms );
    if ( arg == "--pause-ms" )
        return parse_u32( val, opts.cfg.pause_ms );
    if ( arg == "--stall-ms" )
    {
        if ( !parse_u32( val, opts.cfg.scenario3_stall_ms ) )
            return false;
        opts.cfg.scenario3_prequeue_ms = std::min<uint32_t>(
            600u, std::max( opts.cfg.scenario3_prequeue_ms, opts.cfg.scenario3_stall_ms + 100u ) );
        return true;
    }
    if ( arg == "--amplitude" )
        return parse_f32( val, opts.cfg.phrase_amplitude );
    if ( arg == "--lag-tol" )
        return parse_f32( val, opts.cfg.lag_tolerance_samples );
    if ( arg == "--json-out" )
    {
        if ( val.empty() )
            return false;
        opts.json_out_path = std::string( val );
        return true;
    }
    if ( arg == "--log-level" )
        return parse_log_level( val, opts.log_level );
    return false;
}

ProbeCliAction parse_cli( const int argc, const char* const* const argv, ProbeCliOptions& opts, std::ostream& err )
{
    for ( int i = 1; i < argc; ++i )
    {
        const std::string_view arg( argv[i] );
        if ( arg == "--help" || arg == "-h" )
            return ProbeCliAction::Help;
        if ( i + 1 >= argc )
        {
            err << "Missing value for option: " << arg << '\n';
            return ProbeCliAction::Error;
        }
        ++i;
        if ( !apply_value_option( arg, std::string_view( argv[i] ), opts ) )
        {
            err << "Invalid option or value: " << arg << '\n';
            return ProbeCliAction::Error;
        }
    }
    return ProbeCliAction::Run;
}

const char* pass_str( const bool ok ) noexcept
{
    return ok ? "PASS" : "FAIL";
}

double finite_num( const double v ) noexcept
{
    return std::isfinite( v ) ? v : 0.0;
}

double gap_ms( const uint64_t frames_48k ) noexcept
{
    return static_cast<double>( frames_48k ) / 48.0;
}

void write_phrases_json( const std::vector<PhraseMetrics>& phrases, std::ostream& os )
{
    os << '[';
    for ( std::size_t i = 0u; i < phrases.size(); ++i )
    {
        const PhraseMetrics& m = phrases[i];
        os << ( i == 0u ? "" : ", " ) << "{\"audible\": " << ( m.audible ? "true" : "false" )
           << ", \"mic_corr\": " << finite_num( m.mic_corr )
           << ", \"mic_corr_control\": " << finite_num( m.mic_corr_control )
           << ", \"peak_mic_rms\": " << finite_num( m.peak_mic_rms )
           << ", \"mean_mic_rms\": " << finite_num( m.mean_mic_rms )
           << ", \"peak_ref_rms\": " << finite_num( m.peak_ref_rms )
           << ", \"sounding_span_48k\": " << m.sounding_span_48k
           << ", \"gap_count\": " << m.gap_count
           << ", \"gap_ms\": " << finite_num( gap_ms( m.gap_frames_48k ) ) << '}';
    }
    os << ']';
}

const char* bool_json( const bool ok ) noexcept
{
    return ok ? "true" : "false";
}

std::string json_escape( const std::string_view text )
{
    constexpr char hex_digits[] = "0123456789abcdef";
    std::string out;
    out.reserve( text.size() + 8u );
    for ( const char ch : text )
    {
        const auto uc = static_cast<unsigned char>( ch );
        switch ( ch )
        {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if ( uc < 0x20u )
                {
                    out += "\\u00";
                    out.push_back( hex_digits[( uc >> 4u ) & 0x0Fu] );
                    out.push_back( hex_digits[uc & 0x0Fu] );
                }
                else
                {
                    out.push_back( ch );
                }
                break;
        }
    }
    return out;
}

void write_json_report( const VoiceProbeConfig& cfg, const VoiceProbeReport& r, std::ostream& os )
{
    os << std::fixed << std::setprecision( 2 );
    os << "{\n"
       << "  \"all_passed\": " << bool_json( r.all_passed ) << ",\n"
       << "  \"playout_continuous\": " << bool_json( r.playout_continuous ) << ",\n"
       << "  \"phrase_ms\": " << cfg.phrase_ms << ",\n"
       << "  \"pause_ms\": " << cfg.pause_ms << ",\n"
       << "  \"amplitude\": " << finite_num( cfg.phrase_amplitude ) << ",\n"
       << "  \"lag_tolerance_samples\": " << finite_num( cfg.lag_tolerance_samples ) << ",\n"
       << "  \"aborted_by_signal\": " << bool_json( r.aborted_by_signal ) << ",\n"
       << R"(  "capture_device": ")" << json_escape( r.resolved_capture_device ) << "\",\n"
       << R"(  "playback_device": ")" << json_escape( r.playback_device ) << "\",\n"
       << "  \"baseline_mic_rms\": " << finite_num( r.baseline_mic_rms ) << ",\n"
       << "  \"scenario_1\": {\n"
       << "    \"passed\": " << bool_json( r.s1.passed ) << ",\n"
       << "    \"audible_phrases\": " << r.s1.audible_phrases << ",\n"
       << "    \"expected_phrases\": " << cfg.scenario1_phrases << ",\n"
       << "    \"write_busy_or_err\": " << r.s1.write_busy_or_err << ",\n"
       << "    \"write_err\": " << r.s1.write_err_delta << ",\n"
       << "    \"partial_write_err\": " << r.s1.partial_write_err_delta << ",\n"
       << "    \"playback_xrun\": " << r.s1.playback_xrun_delta << ",\n"
       << "    \"delay_err\": " << r.s1.delay_err_delta << ",\n"
       << "    \"reopen_delta\": " << r.s1.reopen_delta << ",\n"
       << "    \"aec_desync_delta\": " << r.s1.aec_desync_delta << ",\n"
       << "    \"gap_count\": " << r.s1.gap_count << ",\n"
       << "    \"gap_ms\": " << gap_ms( r.s1.gap_frames_48k ) << ",\n"
       << "    \"phrases\": ";
    write_phrases_json( r.s1.phrases, os );
    os << "\n"
       << "  },\n"
       << "  \"scenario_2\": {\n"
       << "    \"passed\": " << bool_json( r.s2.passed ) << ",\n"
       << "    \"interrupted_count\": " << r.s2.interrupted_count << ",\n"
       << "    \"barge_in_count_delta\": " << r.s2.barge_in_count_delta << ",\n"
       << "    \"full_after_audible\": " << r.s2.full_after_audible << ",\n"
       << "    \"expected_full_after\": " << cfg.scenario2_full_after << ",\n"
       << "    \"write_busy_or_err\": " << r.s2.write_busy_or_err << ",\n"
       << "    \"aec_desync_delta\": " << r.s2.aec_desync_delta << ",\n"
       << "    \"playback_xrun\": " << r.s2.playback_xrun_delta << ",\n"
       << "    \"write_err\": " << r.s2.write_err_delta << ",\n"
       << "    \"partial_write_err\": " << r.s2.partial_write_err_delta << ",\n"
       << "    \"delay_err\": " << r.s2.delay_err_delta << ",\n"
       << "    \"reopen_delta\": " << r.s2.reopen_delta << ",\n"
       << "    \"gap_count\": " << r.s2.gap_count << ",\n"
       << "    \"gap_ms\": " << gap_ms( r.s2.gap_frames_48k ) << ",\n"
       << "    \"full_phrases\": ";
    write_phrases_json( r.s2.full_phrases, os );
    os << "\n"
       << "  },\n"
       << "  \"scenario_3\": {\n"
       << "    \"passed\": " << bool_json( r.s3.passed ) << ",\n"
       << "    \"stall_actual_ms\": " << r.s3.stall_actual_ms << ",\n"
       << "    \"frames_written_during_stall\": " << r.s3.frames_written_during_stall << ",\n"
       << "    \"expected_min_stall_frames\": " << r.s3.expected_min_stall_frames << ",\n"
       << "    \"write_busy_or_err\": " << r.s3.write_busy_or_err << ",\n"
       << "    \"playback_xrun\": " << r.s3.playback_xrun_delta << ",\n"
       << "    \"write_err\": " << r.s3.write_err_delta << ",\n"
       << "    \"partial_write_err\": " << r.s3.partial_write_err_delta << ",\n"
       << "    \"delay_err\": " << r.s3.delay_err_delta << ",\n"
       << "    \"reopen_delta\": " << r.s3.reopen_delta << ",\n"
       << "    \"aec_desync_delta\": " << r.s3.aec_desync_delta << ",\n"
       << "    \"prequeue_gap_count\": " << r.s3.prequeue_gap_count << ",\n"
       << "    \"prequeue_sounding_frames_48k\": " << r.s3.prequeue_sounding_frames_48k << ",\n"
       << "    \"stalled_phrase_gap_ms\": " << finite_num( gap_ms( r.s3.stalled_phrase.gap_frames_48k ) ) << ",\n"
       << "    \"post_stall_audible\": " << bool_json( r.s3.post_stall_phrase.audible ) << "\n"
       << "  },\n"
       << "  \"scenario_4\": {\n"
       << "    \"passed\": " << bool_json( r.s4.passed ) << ",\n"
       << "    \"self_barge_in_count\": " << r.s4.self_barge_in_count << ",\n"
       << "    \"armed_speaking_frames\": " << r.s4.armed_speaking_frames << ",\n"
       << "    \"steady_erle_db\": " << finite_num( r.s4.steady_erle_db ) << ",\n"
       << "    \"steady_gain_estimate\": " << finite_num( r.s4.steady_gain_estimate ) << ",\n"
       << "    \"barge_in_armed\": " << bool_json( r.s4.barge_in_armed ) << ",\n"
       << "    \"steady_delay_est_valid\": " << bool_json( r.s4.steady_delay_est_valid ) << ",\n"
       << "    \"delay_est_valid\": " << bool_json( r.s4.delay_est_valid ) << ",\n"
       << "    \"steady_delay_est_samples\": " << finite_num( r.s4.steady_delay_est_samples ) << ",\n"
       << "    \"final_delay_est_samples\": " << finite_num( r.s4.final_delay_est_samples ) << ",\n"
       << "    \"lag_target_samples\": " << finite_num( cfg.lag_target_samples ) << ",\n"
       << "    \"lag_within_tolerance\": " << bool_json( r.s4.lag_within_tolerance ) << ",\n"
       << "    \"final_erle_db\": " << finite_num( r.s4.final_erle_db ) << ",\n"
       << "    \"final_gain_estimate\": " << finite_num( r.s4.final_gain_estimate ) << ",\n"
       << "    \"aec_frames_processed\": " << r.s4.aec_frames_processed << ",\n"
       << "    \"capture_loss_count\": " << r.s4.capture_loss_count << "\n"
       << "  }\n"
       << "}\n";
}

void print_summary( const VoiceProbeConfig& cfg, const VoiceProbeReport& r, std::ostream& os )
{
    os << std::fixed << std::setprecision( 2 );
    os << "=== voice_scenarios_probe summary ===\n"
       << "devices: capture=" << r.resolved_capture_device << " playback=" << r.playback_device
       << " baseline_mic_rms=" << r.baseline_mic_rms << '\n'
       << "[S1 10-phrases]     " << pass_str( r.s1.passed ) << " audible=" << r.s1.audible_phrases << '/'
       << cfg.scenario1_phrases << " busy_err=" << r.s1.write_busy_or_err
       << " write_err=" << r.s1.write_err_delta << " partial_err=" << r.s1.partial_write_err_delta
       << " xrun=" << r.s1.playback_xrun_delta << " delay_err=" << r.s1.delay_err_delta
       << " reopen=" << r.s1.reopen_delta << " aec_desync=" << r.s1.aec_desync_delta << '\n'
       << "[S2 barge-in+5]     " << pass_str( r.s2.passed ) << " interrupted=" << r.s2.interrupted_count
       << " barge_in_cnt=" << r.s2.barge_in_count_delta << " full_audible=" << r.s2.full_after_audible << '/'
       << cfg.scenario2_full_after << " busy_err=" << r.s2.write_busy_or_err
       << " aec_desync=" << r.s2.aec_desync_delta << " xrun=" << r.s2.playback_xrun_delta
       << " reopen=" << r.s2.reopen_delta << '\n'
       << "[S3 200ms-stall]    " << pass_str( r.s3.passed ) << " stall_ms=" << r.s3.stall_actual_ms
       << " frames_during_stall=" << r.s3.frames_written_during_stall << " (min " << r.s3.expected_min_stall_frames
       << ") prequeue_gaps=" << r.s3.prequeue_gap_count << " prequeue_sounding=" << r.s3.prequeue_sounding_frames_48k
       << " stalled_phrase_gap_ms=" << gap_ms( r.s3.stalled_phrase.gap_frames_48k )
       << " busy_err=" << r.s3.write_busy_or_err << " xrun=" << r.s3.playback_xrun_delta
       << " post_audible=" << bool_json( r.s3.post_stall_phrase.audible ) << '\n'
       << "[S4 0-self-barge]   " << pass_str( r.s4.passed ) << " self_barge_in=" << r.s4.self_barge_in_count
       << " armed=" << bool_json( r.s4.barge_in_armed ) << " steady_lag=" << r.s4.steady_delay_est_samples
       << " (valid=" << bool_json( r.s4.steady_delay_est_valid ) << ") final_lag=" << r.s4.final_delay_est_samples
       << " (valid=" << bool_json( r.s4.delay_est_valid ) << ", target=" << cfg.lag_target_samples
       << ") armed_frames=" << r.s4.armed_speaking_frames << " steady_erle_db=" << r.s4.steady_erle_db
       << " final_erle_db=" << r.s4.final_erle_db << " gain=" << r.s4.steady_gain_estimate << '\n'
       << "[playout holes]     " << pass_str( r.playout_continuous ) << " S1=" << r.s1.gap_count << " ("
       << gap_ms( r.s1.gap_frames_48k ) << " ms) S2=" << r.s2.gap_count << " (" << gap_ms( r.s2.gap_frames_48k )
       << " ms)\n"
       << "OVERALL: " << pass_str( r.all_passed ) << '\n';
}

}  // namespace

int main( const int argc, char* const* const argv )
{
    ProbeCliOptions opts {};
    const ProbeCliAction action = parse_cli( argc, argv, opts, std::cerr );
    if ( action == ProbeCliAction::Help )
    {
        print_usage( std::cout );
        return 0;
    }
    if ( action == ProbeCliAction::Error )
    {
        print_usage( std::cerr );
        return 2;
    }

    light_ai::platform::AsyncLogSink async_sink( std::cout, std::cerr );
    const Log log( async_sink.sink_fn(), opts.log_level );
    pin_current_thread_to_little_cores( "voice_scenarios_probe", log );

    const ProcessEnv env;
    StopFlag stop;
    SignalWaiter waiter( env, stop );
    const SignalWaiter::Armed armed( waiter );

    VoiceProbeReport report {};
    const Status st = light_ai::tools::run_voice_scenarios_probe( opts.cfg, log, stop, report );
    if ( !st.ok() )
    {
        std::cerr << "voice_scenarios_probe: init/run error: " << st << '\n';
        return 2;
    }

    print_summary( opts.cfg, report, std::cout );
    if ( !opts.json_out_path.empty() )
    {
        std::ofstream jf( opts.json_out_path );
        if ( !jf )
        {
            std::cerr << "voice_scenarios_probe: failed to open " << opts.json_out_path << '\n';
            return 2;
        }
        write_json_report( opts.cfg, report, jf );
        jf.flush();
        jf.close();
        if ( !jf )
        {
            std::cerr << "voice_scenarios_probe: failed to flush/close " << opts.json_out_path << '\n';
            return 2;
        }
    }

    if ( report.aborted_by_signal )
        return 3;
    return report.all_passed ? 0 : 1;
}
