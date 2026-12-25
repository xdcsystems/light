// SPDX-License-Identifier: MIT
// tools/vocos_npu_smoke.cpp
// Standalone RK3588 NPU CORE_2 smoke bench for Vocos RKNN + VocosIstft (A55 pinned, zero code copies).

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "audio/vocos_istft.hpp"
#include "audio/vocos_rknn_backend.hpp"
#include "audio/voice_npu_stage.hpp"
#include "audio/voice_rknn_backend.hpp"
#include "core/log.hpp"
#include "core/perf_clock.hpp"
#include "sys/cpu_affinity.hpp"
#include "vocos_npu_smoke_lib.hpp"

#ifndef LIGHT_AI_BUILD_COMMIT
#define LIGHT_AI_BUILD_COMMIT "unknown"
#endif

namespace
{

void print_usage( std::ostream& out )
{
    out << "Usage: vocos_npu_smoke --model <path.rknn> --report <out.json> "
           "[--frames <N>] [--cycles <N>] [--seed <U64>]\n"
        << "  --model <path>   Path to Vocos RKNN model (required, runs on RKNN_NPU_CORE_2)\n"
        << "  --report <path>  Output JSON report path (required)\n"
        << "  --frames <N>     Calls per cycle (default: 1000)\n"
        << "  --cycles <N>     Load/synthesize/unload cycles (default: 3)\n"
        << "  --seed <U64>     Deterministic Mel-100 RNG seed (optional)\n"
        << "Exit codes: 0=PASS, 1=FAIL, 2=bad CLI / model not found / load failed\n";
}

bool write_report_file( const std::string& path, const std::string& json_text, std::string& err )
{
    std::ofstream out( path, std::ios::binary | std::ios::trunc );
    if ( !out.is_open() )
    {
        err = "Failed to open report file for writing: " + path;
        return false;
    }
    out.write( json_text.data(), static_cast<std::streamsize>( json_text.size() ) );
    out.flush();
    out.close();
    if ( !out.good() )
    {
        err = "Failed while writing report file: " + path;
        return false;
    }
    return true;
}

void record_hop_result( const double npu_ms,
                        const double npu_per_frame_ms,
                        const double total_ms,
                        const std::array<float, light_ai::audio::kVocosHopSize>& pcm_hop,
                        light_ai::tools::CycleReport& cyc,
                        light_ai::tools::SmokeTimingSamples& cyc_samples,
                        light_ai::tools::SmokeTimingSamples& all_samples )
{
    cyc_samples.npu_ms.push_back( npu_ms );
    cyc_samples.npu_per_frame_ms.push_back( npu_per_frame_ms );
    cyc_samples.total_ms.push_back( total_ms );
    all_samples.npu_ms.push_back( npu_ms );
    all_samples.npu_per_frame_ms.push_back( npu_per_frame_ms );
    all_samples.total_ms.push_back( total_ms );

    for ( const float s : pcm_hop )
    {
        if ( !std::isfinite( s ) )
            ++cyc.non_finite_samples;
    }
    ++cyc.frames_completed;
}

void run_smoke_single_frames( const std::size_t cycle_idx,
                              const light_ai::tools::VocosSmokeConfig& cfg,
                              light_ai::audio::VocosRknnBackend& vocos,
                              light_ai::audio::VocosIstft& istft,
                              light_ai::tools::CycleReport& cyc,
                              light_ai::tools::SmokeTimingSamples& cyc_samples,
                              light_ai::tools::SmokeTimingSamples& all_samples )
{
    std::array<uint16_t, light_ai::audio::kLatentMelBins> mel_fp16 {};
    std::array<uint16_t, light_ai::audio::kVocosFreqBins> mag_fp16 {};
    std::array<uint16_t, light_ai::audio::kVocosFreqBins> phase_fp16 {};
    std::array<float, light_ai::audio::kVocosHopSize> pcm_hop {};

    for ( std::size_t f = 0u; f < cfg.frames; ++f )
    {
        light_ai::tools::fill_deterministic_mel_fp16( cfg.seed, cycle_idx, f, mel_fp16.data() );
        const PerfClock::time_point t0 = PerfClock::now();
        const Status synth_st = vocos.synth_frame( mel_fp16.data(), 1.0f, mag_fp16.data(), phase_fp16.data() );
        const PerfClock::time_point t1 = PerfClock::now();
        if ( !synth_st.ok() )
        {
            ++cyc.errors;
            continue;
        }
        const Status istft_st = istft.synthesize_mag_phase_fp16(
            mag_fp16.data(), phase_fp16.data(), light_ai::audio::kVocosFreqBins, pcm_hop.data(), pcm_hop.size() );
        const PerfClock::time_point t2 = PerfClock::now();
        if ( !istft_st.ok() )
        {
            ++cyc.errors;
            continue;
        }
        const double npu_ms = ms_between( t0, t1 );
        record_hop_result( npu_ms, npu_ms, ms_between( t0, t2 ), pcm_hop, cyc, cyc_samples, all_samples );
    }
}

void run_smoke_window_frames( const std::size_t cycle_idx,
                              const light_ai::tools::VocosSmokeConfig& cfg,
                              light_ai::audio::VocosRknnBackend& vocos,
                              light_ai::audio::VocosIstft& istft,
                              light_ai::tools::CycleReport& cyc,
                              light_ai::tools::SmokeTimingSamples& cyc_samples,
                              light_ai::tools::SmokeTimingSamples& all_samples )
{
    const light_ai::audio::VocosIoContract& contract = vocos.contract();
    const std::size_t in_frames = contract.input_frames;
    const std::size_t out_n = contract.output_frames;
    std::vector<uint16_t> mel_window( in_frames * light_ai::audio::kLatentMelBins, 0u );
    std::vector<uint16_t> mag_window( out_n * light_ai::audio::kVocosFreqBins, 0u );
    std::vector<uint16_t> phase_window( out_n * light_ai::audio::kVocosFreqBins, 0u );
    std::array<float, light_ai::audio::kVocosHopSize> pcm_hop {};

    for ( std::size_t f = 0u; f < cfg.frames; ++f )
    {
        for ( std::size_t t = 0u; t < in_frames; ++t )
        {
            light_ai::tools::fill_deterministic_mel_fp16(
                cfg.seed, cycle_idx, ( f * in_frames ) + t,
                mel_window.data() + ( t * light_ai::audio::kLatentMelBins ) );
        }
        const PerfClock::time_point t0 = PerfClock::now();
        const Status synth_st = vocos.synth_window( mel_window.data(), in_frames, 1.0f, mag_window.data(),
                                                    mag_window.size(), phase_window.data(), phase_window.size() );
        const PerfClock::time_point t1 = PerfClock::now();
        if ( !synth_st.ok() )
        {
            ++cyc.errors;
            continue;
        }
        const Status istft_st = istft.synthesize_mag_phase_fp16(
            mag_window.data(), phase_window.data(), light_ai::audio::kVocosFreqBins, pcm_hop.data(), pcm_hop.size() );
        const PerfClock::time_point t2 = PerfClock::now();
        if ( !istft_st.ok() )
        {
            ++cyc.errors;
            continue;
        }
        const double npu_ms = ms_between( t0, t1 );
        const double per_frame_ms = npu_ms / static_cast<double>( out_n );
        record_hop_result( npu_ms, per_frame_ms, ms_between( t0, t2 ), pcm_hop, cyc, cyc_samples, all_samples );
    }
}

int run_smoke_cycle( const std::size_t cycle_idx,
                     const light_ai::tools::VocosSmokeConfig& cfg,
                     light_ai::audio::VoiceNpuStage& npu_stage,
                     light_ai::audio::VocosRknnBackend& vocos,
                     light_ai::audio::VocosIstft& istft,
                     light_ai::tools::VocosSmokeReport& report,
                     light_ai::tools::SmokeTimingSamples& all_samples )
{
    light_ai::tools::CycleReport cyc {};
    cyc.cycle = cycle_idx + 1u;

    const PerfClock::time_point t_load0 = PerfClock::now();
    const Status load_st = vocos.load( cfg.model_path, npu_stage, false );
    const PerfClock::time_point t_load1 = PerfClock::now();
    cyc.load_ms = ms_between( t_load0, t_load1 );
    if ( !load_st.ok() )
    {
        std::cerr << "vocos_npu_smoke: model load failed on cycle " << cyc.cycle << ": " << load_st << "\n";
        return 2;
    }
    if ( cycle_idx == 0u )
        report.contract = vocos.contract();

    istft.reset();
    light_ai::tools::SmokeTimingSamples cyc_samples {};
    cyc_samples.npu_ms.reserve( cfg.frames );
    cyc_samples.npu_per_frame_ms.reserve( cfg.frames );
    cyc_samples.total_ms.reserve( cfg.frames );
    if ( vocos.contract().mode == light_ai::audio::VocosModelMode::ContextWindow )
    {
        run_smoke_window_frames( cycle_idx, cfg, vocos, istft, cyc, cyc_samples, all_samples );
    }
    else
    {
        run_smoke_single_frames( cycle_idx, cfg, vocos, istft, cyc, cyc_samples, all_samples );
    }

    const PerfClock::time_point t_unload0 = PerfClock::now();
    vocos.unload();
    const PerfClock::time_point t_unload1 = PerfClock::now();
    cyc.unload_ms = ms_between( t_unload0, t_unload1 );

    cyc.npu = light_ai::tools::compute_latency_stats( cyc_samples.npu_ms );
    cyc.npu_per_frame = light_ai::tools::compute_latency_stats( cyc_samples.npu_per_frame_ms );
    cyc.npu_istft = light_ai::tools::compute_latency_stats( cyc_samples.total_ms );
    cyc.mem_after = light_ai::tools::sample_process_memory();

    report.error_count += cyc.errors;
    report.non_finite_samples += cyc.non_finite_samples;
    report.cycles.push_back( cyc );
    ++report.cycles_completed;
    return 0;
}

light_ai::tools::VocosSmokeReport make_initial_report( const light_ai::tools::VocosSmokeConfig& cfg,
                                                       const std::string& sha256_hex )
{
    light_ai::tools::VocosSmokeReport report {};
    report.commit = LIGHT_AI_BUILD_COMMIT;
    report.model_path = cfg.model_path;
    report.model_sha256 = sha256_hex;
    report.seed = cfg.seed;
    report.frames_per_cycle = cfg.frames;
    report.cycles_requested = cfg.cycles;
    report.mem_before = light_ai::tools::sample_process_memory();
    return report;
}

int finalize_and_write_report( const light_ai::tools::VocosSmokeConfig& cfg,
                               light_ai::tools::VocosSmokeReport& report,
                               const light_ai::tools::SmokeTimingSamples& all_samples,
                               std::string& err )
{
    report.npu_overall = light_ai::tools::compute_latency_stats( all_samples.npu_ms );
    report.npu_per_frame_overall = light_ai::tools::compute_latency_stats( all_samples.npu_per_frame_ms );
    report.npu_istft_overall = light_ai::tools::compute_latency_stats( all_samples.total_ms );
    report.mem_end = light_ai::tools::sample_process_memory();
    report.verdict = light_ai::tools::evaluate_vocos_smoke_verdict( report.cycles_requested, report.cycles_completed,
                                                                    report.error_count, report.non_finite_samples,
                                                                    report.npu_istft_overall.p99_ms );

    const std::string json_text = light_ai::tools::format_vocos_smoke_report_json( report );
    if ( !write_report_file( cfg.report_path, json_text, err ) )
    {
        std::cerr << "vocos_npu_smoke: " << err << "\n";
        return 2;
    }

    std::cout << "vocos_npu_smoke: verdict=" << ( report.verdict.pass ? "PASS" : "FAIL" )
              << " reason=" << report.verdict.reason << " npu_p99_ms=" << report.npu_overall.p99_ms
              << " npu_per_frame_p99_ms=" << report.npu_per_frame_overall.p99_ms
              << " npu_istft_p99_ms=" << report.npu_istft_overall.p99_ms << " errors=" << report.error_count
              << " non_finite=" << report.non_finite_samples << " report=" << cfg.report_path << "\n";
    return report.verdict.pass ? 0 : 1;
}

}  // namespace

int main( const int argc, char* const* const argv )
{
    light_ai::tools::VocosSmokeConfig cfg {};
    std::string err;
    if ( !light_ai::tools::parse_vocos_smoke_args( argc, argv, cfg, err ) )
    {
        std::cerr << "vocos_npu_smoke: " << err << "\n";
        print_usage( std::cerr );
        return 2;
    }
    if ( cfg.show_help )
    {
        print_usage( std::cout );
        return 0;
    }

    std::string sha256_hex;
    if ( !light_ai::tools::sha256_file_hex( cfg.model_path, sha256_hex, err ) )
    {
        std::cerr << "vocos_npu_smoke: " << err << "\n";
        return 2;
    }

    const Log log( std::cout, std::cerr, Log::Level::Info );
    pin_current_thread_to_little_cores( "vocos_npu_smoke", log );

    light_ai::audio::VoiceRknnBackend voice_backend( log );
    light_ai::audio::VoiceNpuStage npu_stage;
    light_ai::audio::VoiceNpuConfig npu_cfg {};
    npu_cfg.kws_model_path = "";
    const Status stage_st = npu_stage.start( npu_cfg, voice_backend.make_ops(), &log );
    if ( !stage_st.ok() )
    {
        std::cerr << "vocos_npu_smoke: VoiceNpuStage start failed: " << stage_st << "\n";
        return 2;
    }

    light_ai::audio::VocosRknnBackend vocos( log );
    light_ai::audio::VocosIstft istft;
    light_ai::tools::VocosSmokeReport report = make_initial_report( cfg, sha256_hex );

    light_ai::tools::SmokeTimingSamples all_samples {};
    all_samples.npu_ms.reserve( cfg.frames * cfg.cycles );
    all_samples.npu_per_frame_ms.reserve( cfg.frames * cfg.cycles );
    all_samples.total_ms.reserve( cfg.frames * cfg.cycles );

    for ( std::size_t c = 0u; c < cfg.cycles; ++c )
    {
        const int rc = run_smoke_cycle( c, cfg, npu_stage, vocos, istft, report, all_samples );
        if ( rc != 0 )
        {
            npu_stage.stop();
            return rc;
        }
    }

    npu_stage.stop();
    return finalize_and_write_report( cfg, report, all_samples, err );
}
