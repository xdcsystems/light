// SPDX-License-Identifier: MIT
// tests/test_vocos_npu_smoke.cpp
// Host-side unit tests for tools/vocos_npu_smoke_lib.hpp (CLI, percentiles, verdict,
// deterministic Mel-100 generator, SHA-256, VmRSS parser, and JSON report formatting).

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <unistd.h>

#include "audio/vocos_contract.hpp"
#include "check.hpp"
#include "core/fp16.hpp"
#include "suites.hpp"
#include "vocos_npu_smoke_lib.hpp"

namespace
{

using light_ai::audio::VocosOutputLayout;
using light_ai::tools::CycleReport;
using light_ai::tools::LatencyStats;
using light_ai::tools::VocosSmokeConfig;
using light_ai::tools::VocosSmokeReport;
using light_ai::tools::VocosSmokeVerdict;

void run_cli_parsing_tests( TestRun& t )
{
    VocosSmokeConfig cfg {};
    std::string err;

    const char* const ok_defaults[] = {
        "vocos_npu_smoke", "--model", "/opt/models/vocos.rknn", "--report", "/tmp/vocos.json"
    };
    CHECK( t, light_ai::tools::parse_vocos_smoke_args( 5, ok_defaults, cfg, err ) );
    CHECK( t, !cfg.show_help && cfg.model_path == "/opt/models/vocos.rknn" && cfg.report_path == "/tmp/vocos.json" );
    CHECK( t, cfg.frames == 1000u && cfg.cycles == 3u && cfg.seed == light_ai::tools::kVocosSmokeDefaultSeed );

    const char* const ok_custom[] = {
        "vocos_npu_smoke", "--model", "m.rknn", "--report", "r.json", "--frames", "250", "--cycles", "5", "--seed", "42"
    };
    CHECK( t, light_ai::tools::parse_vocos_smoke_args( 11, ok_custom, cfg, err ) );
    CHECK( t, cfg.frames == 250u && cfg.cycles == 5u && cfg.seed == 42u );

    const char* const help_args[] = { "vocos_npu_smoke", "--help" };
    CHECK( t, light_ai::tools::parse_vocos_smoke_args( 2, help_args, cfg, err ) );
    CHECK( t, cfg.show_help );

    const char* const missing_model[] = { "vocos_npu_smoke", "--report", "r.json" };
    CHECK( t, !light_ai::tools::parse_vocos_smoke_args( 3, missing_model, cfg, err ) );

    const char* const empty_model[] = { "vocos_npu_smoke", "--model", "", "--report", "r.json" };
    CHECK( t, !light_ai::tools::parse_vocos_smoke_args( 5, empty_model, cfg, err ) );

    const char* const zero_frames[] = { "vocos_npu_smoke", "--model", "m.rknn", "--report", "r.json", "--frames", "0" };
    CHECK( t, !light_ai::tools::parse_vocos_smoke_args( 7, zero_frames, cfg, err ) );

    const char* const bad_cycles[] = {
        "vocos_npu_smoke", "--model", "m.rknn", "--report", "r.json", "--cycles", "abc"
    };
    CHECK( t, !light_ai::tools::parse_vocos_smoke_args( 7, bad_cycles, cfg, err ) );

    const char* const unknown_flag[] = {
        "vocos_npu_smoke", "--model", "m.rknn", "--report", "r.json", "--bogus"
    };
    CHECK( t, !light_ai::tools::parse_vocos_smoke_args( 6, unknown_flag, cfg, err ) );

    const char* const huge_frames[] = {
        "vocos_npu_smoke", "--model", "m.rknn", "--report", "r.json", "--frames", "999999999"
    };
    CHECK( t, !light_ai::tools::parse_vocos_smoke_args( 7, huge_frames, cfg, err ) );

    const char* const huge_prod[] = {
        "vocos_npu_smoke", "--model", "m.rknn", "--report", "r.json", "--frames", "500000", "--cycles", "100"
    };
    CHECK( t, !light_ai::tools::parse_vocos_smoke_args( 9, huge_prod, cfg, err ) );
}

void run_percentile_and_verdict_tests( TestRun& t )
{
    std::vector<double> samples;
    samples.reserve( 100u );
    for ( int i = 100; i >= 1; --i )
        samples.push_back( static_cast<double>( i ) * 0.1 );

    const LatencyStats st = light_ai::tools::compute_latency_stats( samples );
    CHECK( t, st.count == 100u );
    CHECK( t, std::fabs( st.p50_ms - 5.0 ) < 1e-9 );
    CHECK( t, std::fabs( st.p95_ms - 9.5 ) < 1e-9 );
    CHECK( t, std::fabs( st.p99_ms - 9.9 ) < 1e-9 );
    CHECK( t, std::fabs( st.max_ms - 10.0 ) < 1e-9 );

    // NaN sample in compute_latency_stats must not UB-sort; returns NaN p99 which fails verdict.
    const LatencyStats st_nan = light_ai::tools::compute_latency_stats(
        { 1.0, std::numeric_limits<double>::quiet_NaN(), 2.0 } );
    CHECK( t, st_nan.count == 3u && std::isnan( st_nan.p99_ms ) );

    // PASS: all cycles complete, 0 errors, 0 non-finite, p99 <= 10.67 ms.
    const VocosSmokeVerdict v_pass = light_ai::tools::evaluate_vocos_smoke_verdict( 3u, 3u, 0u, 0u, 10.67 );
    CHECK( t, v_pass.pass && v_pass.reason == "ok" );

    // FAIL: p99 > 10.67 ms.
    const VocosSmokeVerdict v_slow = light_ai::tools::evaluate_vocos_smoke_verdict( 3u, 3u, 0u, 0u, 10.68 );
    CHECK( t, !v_slow.pass && v_slow.reason == "p99_exceeds_limit" );

    // FAIL: NaN p99.
    const VocosSmokeVerdict v_nan =
        light_ai::tools::evaluate_vocos_smoke_verdict( 3u, 3u, 0u, 0u, std::numeric_limits<double>::quiet_NaN() );
    CHECK( t, !v_nan.pass && v_nan.reason == "p99_exceeds_limit" );

    // FAIL: synthesis error.
    const VocosSmokeVerdict v_err = light_ai::tools::evaluate_vocos_smoke_verdict( 3u, 3u, 1u, 0u, 4.5 );
    CHECK( t, !v_err.pass && v_err.reason == "synthesis_errors" );

    // FAIL: non-finite output sample.
    const VocosSmokeVerdict v_nf = light_ai::tools::evaluate_vocos_smoke_verdict( 3u, 3u, 0u, 2u, 4.5 );
    CHECK( t, !v_nf.pass && v_nf.reason == "non_finite_samples" );

    // FAIL: incomplete cycles.
    const VocosSmokeVerdict v_inc = light_ai::tools::evaluate_vocos_smoke_verdict( 3u, 2u, 0u, 0u, 4.5 );
    CHECK( t, !v_inc.pass && v_inc.reason == "incomplete_cycles" );
}

void run_mel_sha256_memory_and_json_tests( TestRun& t )
{
    // Deterministic finite Mel-100 frames.
    std::array<uint16_t, light_ai::audio::kLatentMelBins> a {};
    std::array<uint16_t, light_ai::audio::kLatentMelBins> b {};
    std::array<uint16_t, light_ai::audio::kLatentMelBins> c {};
    light_ai::tools::fill_deterministic_mel_fp16( 12345uLL, 0u, 7u, a.data() );
    light_ai::tools::fill_deterministic_mel_fp16( 12345uLL, 0u, 7u, b.data() );
    light_ai::tools::fill_deterministic_mel_fp16( 12345uLL, 0u, 8u, c.data() );
    CHECK( t, a == b );
    CHECK( t, a != c );
    for ( const uint16_t h : a )
    {
        const float v = fp16_to_float( h );
        CHECK( t, std::isfinite( v ) && v >= -6.1f && v <= 2.1f );
    }

    // Standard FIPS 180-4 SHA-256 test vectors ("abc" and empty).
    const std::string abc = "abc";
    const std::string hash_abc =
        light_ai::tools::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( abc.data() ), abc.size() );
    CHECK( t, hash_abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" );
    const std::string hash_empty = light_ai::tools::sha256_bytes_hex( nullptr, 0u );
    CHECK( t, hash_empty == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" );

    // File SHA-256 on a temporary file.
    const std::string tmp_path = "/tmp/vocos_smoke_sha_test_" + std::to_string( ::getpid() ) + ".bin";
    {
        std::ofstream out( tmp_path, std::ios::binary | std::ios::trunc );
        out.write( abc.data(), static_cast<std::streamsize>( abc.size() ) );
    }
    std::string file_hex;
    std::string err;
    CHECK( t, light_ai::tools::sha256_file_hex( tmp_path, file_hex, err ) && file_hex == hash_abc );
    ::unlink( tmp_path.c_str() );

    // VmRSS parser.
    uint64_t rss = 0u;
    CHECK( t, light_ai::tools::parse_proc_status_vm_rss_kib( "Name:\tfoo\nVmRSS:\t  42180 kB\nThreads:\t2\n", rss ) );
    CHECK( t, rss == 42180u );
    CHECK( t, !light_ai::tools::parse_proc_status_vm_rss_kib( "Name:\tfoo\nThreads:\t2\n", rss ) );
    CHECK( t, !light_ai::tools::parse_proc_status_vm_rss_kib( "VmRSS:\t 100 mB\n", rss ) );

    // JSON report contains all mandatory fields including audio_quality_checked: false and shapes.
    VocosSmokeReport r {};
    r.commit = "9f876c2";
    r.model_path = "/opt/models/vocos.rknn";
    r.model_sha256 = hash_abc;
    r.frames_per_cycle = 1000u;
    r.cycles_requested = 1u;
    r.cycles_completed = 1u;
    r.contract.in_dtype = rknn_tensor::TensorDType::Fp16;
    r.contract.in_n_dims = 3u;
    r.contract.in_dims = { 1u, 100u, 1u, 0u };
    r.contract.expected_in_bytes = 200u;
    r.contract.out_layout = VocosOutputLayout::SplitTwoTensors;
    r.contract.out0_dtype = rknn_tensor::TensorDType::Fp16;
    r.contract.out0_n_dims = 2u;
    r.contract.out0_dims = { 1u, 513u, 0u, 0u };
    r.contract.expected_out0_bytes = 1026u;
    r.contract.out1_dtype = rknn_tensor::TensorDType::Fp16;
    r.contract.out1_n_dims = 2u;
    r.contract.out1_dims = { 1u, 513u, 0u, 0u };
    r.contract.expected_out1_bytes = 1026u;
    r.contract.valid = true;
    r.npu_overall = { 2.1, 2.5, 2.9, 3.2, 1000u };
    r.npu_istft_overall = { 3.1, 3.6, 4.1, 4.8, 1000u };
    r.mem_before = { true, 120000u, true, 18000u };
    r.mem_end = { true, 119800u, true, 18500u };
    CycleReport c1 {};
    c1.cycle = 1u;
    c1.load_ms = 45.0;
    c1.unload_ms = 5.0;
    c1.frames_completed = 1000u;
    c1.npu = r.npu_overall;
    c1.npu_istft = r.npu_istft_overall;
    c1.mem_after = r.mem_end;
    r.cycles.push_back( c1 );
    r.verdict = light_ai::tools::evaluate_vocos_smoke_verdict( 1u, 1u, 0u, 0u, r.npu_istft_overall.p99_ms );

    const std::string json = light_ai::tools::format_vocos_smoke_report_json( r );
    CHECK( t, json.find( "\"commit\": \"9f876c2\"" ) != std::string::npos );
    CHECK( t, json.find( "\"model_sha256\": \"" + hash_abc + "\"" ) != std::string::npos );
    CHECK( t, json.find( "\"audio_quality_checked\": false" ) != std::string::npos );
    CHECK( t, json.find( "\"shape\": [1, 100, 1]" ) != std::string::npos );
    CHECK( t, json.find( "\"shape\": [1, 513]" ) != std::string::npos );
    CHECK( t, json.find( "\"delta_cma_free_kib\": -200" ) != std::string::npos );
    CHECK( t, json.find( "\"delta_vm_rss_kib\": 500" ) != std::string::npos );
    CHECK( t, json.find( "\"verdict\": \"PASS\"" ) != std::string::npos );
    CHECK( t, json.find( "\"mode\": \"single_frame\"" ) != std::string::npos );
    CHECK( t, json.find( "\"output_frames\": 1" ) != std::string::npos );
    CHECK( t, json.find( "\"window_size\": 1" ) != std::string::npos );
    CHECK( t, json.find( "\"npu_per_frame\":" ) != std::string::npos );

    // Context-window N=16 report includes mode, output_frames, window_size, and npu_per_frame.
    VocosSmokeReport rw = r;
    rw.contract.mode = light_ai::audio::VocosModelMode::ContextWindow;
    rw.contract.input_frames = 70u;
    rw.contract.output_frames = 16u;
    rw.contract.in_dims = { 1u, 100u, 70u, 0u };
    rw.contract.out0_dims = { 1u, 1026u, 16u, 0u };
    rw.npu_per_frame_overall = { 0.30, 0.31, 0.32, 0.35, 1000u };
    const std::string json_w = light_ai::tools::format_vocos_smoke_report_json( rw );
    CHECK( t, json_w.find( "\"mode\": \"context_window\"" ) != std::string::npos );
    CHECK( t, json_w.find( "\"output_frames\": 16" ) != std::string::npos );
    CHECK( t, json_w.find( "\"window_size\": 70" ) != std::string::npos );
    CHECK( t, json_w.find( "\"npu_per_frame\": {\"count\": 1000, \"p50_ms\": 0.3000" ) != std::string::npos );
}

}  // namespace

void test_vocos_npu_smoke( TestRun& t )
{
    run_cli_parsing_tests( t );
    run_percentile_and_verdict_tests( t );
    run_mel_sha256_memory_and_json_tests( t );
}
