// SPDX-License-Identifier: MIT
// tools/vocos_npu_smoke_lib.hpp
// SDK-free pure C++17 helpers for tools/vocos_npu_smoke.cpp (CLI, SHA-256, percentiles,
// verdict, memory parsing, deterministic Mel-100 generator, and JSON report formatting).

#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "audio/vocos_contract.hpp"
#include "core/fp16.hpp"
#include "sys/meminfo_preflight.hpp"

namespace light_ai::tools
{

constexpr double kVocosSmokeP99LimitMs = 10.67;
constexpr std::size_t kVocosSmokeDefaultFrames = 1000u;
constexpr std::size_t kVocosSmokeDefaultCycles = 3u;
constexpr std::size_t kVocosSmokeMaxFrames = 1000000u;
constexpr std::size_t kVocosSmokeMaxCycles = 10000u;
constexpr std::size_t kVocosSmokeMaxTotalFrames = 10000000u;
constexpr uint64_t kVocosSmokeDefaultSeed = 0x564F434F53303031uLL;

struct VocosSmokeConfig
{
    std::string model_path;
    std::string report_path;
    std::size_t frames = kVocosSmokeDefaultFrames;
    std::size_t cycles = kVocosSmokeDefaultCycles;
    uint64_t seed = kVocosSmokeDefaultSeed;
    bool show_help = false;
};

struct LatencyStats
{
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double max_ms = 0.0;
    std::size_t count = 0u;
};

struct SmokeTimingSamples
{
    std::vector<double> npu_ms;
    std::vector<double> npu_per_frame_ms;
    std::vector<double> total_ms;
};

struct VocosSmokeVerdict
{
    bool pass = false;
    std::string reason;
};

struct MemorySample
{
    bool has_cma_free = false;
    uint64_t cma_free_kib = 0u;
    bool has_vm_rss = false;
    uint64_t vm_rss_kib = 0u;
};

struct CycleReport
{
    std::size_t cycle = 0u;
    double load_ms = 0.0;
    double unload_ms = 0.0;
    LatencyStats npu {};
    LatencyStats npu_per_frame {};
    LatencyStats npu_istft {};
    std::size_t frames_completed = 0u;
    std::size_t errors = 0u;
    std::size_t non_finite_samples = 0u;
    MemorySample mem_after {};
};

struct VocosSmokeReport
{
    std::string commit = "unknown";
    std::string model_path;
    std::string model_sha256;
    uint64_t seed = kVocosSmokeDefaultSeed;
    std::size_t frames_per_cycle = 0u;
    std::size_t cycles_requested = 0u;
    std::size_t cycles_completed = 0u;
    audio::VocosIoContract contract {};
    LatencyStats npu_overall {};
    LatencyStats npu_per_frame_overall {};
    LatencyStats npu_istft_overall {};
    double p99_limit_ms = kVocosSmokeP99LimitMs;
    std::size_t error_count = 0u;
    std::size_t non_finite_samples = 0u;
    MemorySample mem_before {};
    MemorySample mem_end {};
    std::vector<CycleReport> cycles;
    VocosSmokeVerdict verdict {};
};

namespace detail
{

inline constexpr char kHexDigits[] = "0123456789abcdef";
inline constexpr std::size_t kSha256BlockBytes = 64u;
inline constexpr std::array<uint32_t, 64u> kSha256K {
    0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
    0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
    0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
    0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u, 0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
    0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
    0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
    0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
    0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u
};

inline bool parse_u64_exact( const std::string_view sv, uint64_t& out ) noexcept
{
    if ( sv.empty() )
        return false;
    uint64_t val = 0u;
    const char* const first = sv.data();
    const char* const last = sv.data() + sv.size();
    const std::from_chars_result res = std::from_chars( first, last, val, 10 );
    if ( res.ec != std::errc {} || res.ptr != last )
        return false;
    out = val;
    return true;
}

inline uint64_t splitmix64_next( uint64_t& state ) noexcept
{
    state += 0x9E3779B97F4A7C15uLL;
    uint64_t z = state;
    z = ( z ^ ( z >> 30u ) ) * 0xBF58476D1CE4E5B9uLL;
    z = ( z ^ ( z >> 27u ) ) * 0x94D049BB133111EBuLL;
    return z ^ ( z >> 31u );
}

inline uint32_t rotr32( const uint32_t x, const uint32_t n ) noexcept
{
    return ( x >> n ) | ( x << ( 32u - n ) );
}

inline std::array<uint32_t, 64u> build_sha256_schedule( const uint8_t* const blk ) noexcept
{
    std::array<uint32_t, 64u> w {};
    for ( std::size_t i = 0u; i < 16u; ++i )
    {
        const std::size_t j = i * 4u;
        w[i] = ( static_cast<uint32_t>( blk[j] ) << 24u ) | ( static_cast<uint32_t>( blk[j + 1u] ) << 16u ) |
               ( static_cast<uint32_t>( blk[j + 2u] ) << 8u ) | static_cast<uint32_t>( blk[j + 3u] );
    }
    for ( std::size_t i = 16u; i < 64u; ++i )
    {
        const uint32_t s0 = rotr32( w[i - 15u], 7u ) ^ rotr32( w[i - 15u], 18u ) ^ ( w[i - 15u] >> 3u );
        const uint32_t s1 = rotr32( w[i - 2u], 17u ) ^ rotr32( w[i - 2u], 19u ) ^ ( w[i - 2u] >> 10u );
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    return w;
}

class Sha256Hasher
{
public:
    void update( const uint8_t* const data, const std::size_t len ) noexcept
    {
        if ( data == nullptr || len == 0u )
            return;
        std::size_t off = 0u;
        while ( off < len )
        {
            const std::size_t take = std::min( kSha256BlockBytes - buf_len_, len - off );
            for ( std::size_t i = 0u; i < take; ++i )
                buf_[buf_len_ + i] = data[off + i];
            buf_len_ += take;
            off += take;
            total_bytes_ += static_cast<uint64_t>( take );
            if ( buf_len_ == kSha256BlockBytes )
            {
                compress_block( buf_.data() );
                buf_len_ = 0u;
            }
        }
    }

    std::string finish_hex()
    {
        const uint64_t bit_len = total_bytes_ * 8uLL;
        buf_[buf_len_] = 0x80u;
        ++buf_len_;
        if ( buf_len_ > 56u )
        {
            while ( buf_len_ < kSha256BlockBytes )
            {
                buf_[buf_len_] = 0u;
                ++buf_len_;
            }
            compress_block( buf_.data() );
            buf_len_ = 0u;
        }
        while ( buf_len_ < 56u )
        {
            buf_[buf_len_] = 0u;
            ++buf_len_;
        }
        for ( std::size_t i = 0u; i < 8u; ++i )
            buf_[56u + i] = static_cast<uint8_t>( ( bit_len >> ( 56u - ( i * 8u ) ) ) & 0xFFu );
        compress_block( buf_.data() );
        buf_len_ = 0u;

        std::string out;
        out.reserve( 64u );
        for ( const uint32_t h : state_ )
        {
            for ( int shift = 28; shift >= 0; shift -= 4 )
                out.push_back( kHexDigits[( h >> static_cast<unsigned>( shift ) ) & 0xFu] );
        }
        return out;
    }

private:
    void compress_block( const uint8_t* const blk ) noexcept
    {
        const std::array<uint32_t, 64u> w = build_sha256_schedule( blk );

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for ( std::size_t i = 0u; i < 64u; ++i )
        {
            const uint32_t s1 = rotr32( e, 6u ) ^ rotr32( e, 11u ) ^ rotr32( e, 25u );
            const uint32_t ch = ( e & f ) ^ ( ( ~e ) & g );
            const uint32_t t1 = h + s1 + ch + kSha256K[i] + w[i];
            const uint32_t s0 = rotr32( a, 2u ) ^ rotr32( a, 13u ) ^ rotr32( a, 22u );
            const uint32_t maj = ( a & b ) ^ ( a & c ) ^ ( b & c );
            const uint32_t t2 = s0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<uint32_t, 8u> state_ {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
    };
    std::array<uint8_t, kSha256BlockBytes> buf_ {};
    std::size_t buf_len_ = 0u;
    uint64_t total_bytes_ = 0uLL;
};

inline std::string json_escape( const std::string_view s )
{
    std::string out;
    out.reserve( s.size() + 4u );
    for ( const char ch : s )
    {
        if ( ch == '"' )
        {
            out += R"(\")";
            continue;
        }
        if ( ch == '\\' )
        {
            out += R"(\\)";
            continue;
        }
        if ( ch == '\n' )
        {
            out += R"(\n)";
            continue;
        }
        if ( ch == '\r' )
        {
            out += R"(\r)";
            continue;
        }
        if ( ch == '\t' )
        {
            out += R"(\t)";
            continue;
        }
        const unsigned char u = static_cast<unsigned char>( ch );
        if ( u < 0x20u )
        {
            out += R"(\u00)";
            out.push_back( kHexDigits[( u >> 4u ) & 0xFu] );
            out.push_back( kHexDigits[u & 0xFu] );
            continue;
        }
        out.push_back( ch );
    }
    return out;
}

inline const char* dtype_to_str( const rknn_tensor::TensorDType dtype ) noexcept
{
    switch ( dtype )
    {
        case rknn_tensor::TensorDType::Int8:
            return "INT8";
        case rknn_tensor::TensorDType::Uint8:
            return "UINT8";
        case rknn_tensor::TensorDType::Fp16:
            return "FP16";
        case rknn_tensor::TensorDType::Fp32:
            return "FP32";
        default:
            return "UNKNOWN";
    }
}

inline void write_finite_double_json( std::ostringstream& os, const double v )
{
    if ( !std::isfinite( v ) )
    {
        os << "null";
        return;
    }
    os << v;
}

inline void write_dims_json( std::ostringstream& os,
                             const uint32_t n_dims,
                             const std::array<uint32_t, rknn_tensor::kMaxTensorDims>& dims )
{
    os << "[";
    const uint32_t count = std::min( n_dims, rknn_tensor::kMaxTensorDims );
    for ( uint32_t i = 0u; i < count; ++i )
    {
        if ( i > 0u )
            os << ", ";
        os << dims[i];
    }
    os << "]";
}

inline void write_latency_json( std::ostringstream& os, const LatencyStats& st )
{
    os << R"({"count": )" << st.count << R"(, "p50_ms": )";
    write_finite_double_json( os, st.p50_ms );
    os << R"(, "p95_ms": )";
    write_finite_double_json( os, st.p95_ms );
    os << R"(, "p99_ms": )";
    write_finite_double_json( os, st.p99_ms );
    os << R"(, "max_ms": )";
    write_finite_double_json( os, st.max_ms );
    os << "}";
}

inline void write_memory_json( std::ostringstream& os, const MemorySample& m )
{
    os << R"({"cma_free_kib": )";
    if ( m.has_cma_free )
        os << m.cma_free_kib;
    if ( !m.has_cma_free )
        os << "null";
    os << R"(, "vm_rss_kib": )";
    if ( m.has_vm_rss )
        os << m.vm_rss_kib;
    if ( !m.has_vm_rss )
        os << "null";
    os << "}";
}

inline void write_opt_delta_json( std::ostringstream& os,
                                  const bool has_before,
                                  const uint64_t before,
                                  const bool has_end,
                                  const uint64_t end )
{
    if ( !has_before || !has_end )
    {
        os << "null";
        return;
    }
    if ( end >= before )
    {
        os << ( end - before );
        return;
    }
    os << "-" << ( before - end );
}

inline void write_io_contract_json( std::ostringstream& os, const audio::VocosIoContract& c )
{
    const char* const layout_str = ( c.out_layout == audio::VocosOutputLayout::SplitTwoTensors )
                                       ? "split_two_tensors"
                                       : "packed_single_tensor";
    const char* const mode_str =
        ( c.mode == audio::VocosModelMode::ContextWindow ) ? "context_window" : "single_frame";
    os << R"(  "io_contract": {)" << "\n";
    os << R"(    "mode": ")" << mode_str << R"(",)" << "\n";
    os << R"(    "output_frames": )" << c.output_frames << ",\n";
    os << R"(    "window_size": )" << c.input_frames << ",\n";
    os << R"(    "input": {"dtype": ")" << dtype_to_str( c.in_dtype ) << R"(", "shape": )";
    write_dims_json( os, c.in_n_dims, c.in_dims );
    os << R"(, "bytes": )" << c.expected_in_bytes << "},\n";
    os << R"(    "output_layout": ")" << layout_str << R"(",)" << "\n";
    os << R"(    "output0": {"dtype": ")" << dtype_to_str( c.out0_dtype ) << R"(", "shape": )";
    write_dims_json( os, c.out0_n_dims, c.out0_dims );
    os << R"(, "bytes": )" << c.expected_out0_bytes << "},\n";
    os << R"(    "output1": {"dtype": ")" << dtype_to_str( c.out1_dtype ) << R"(", "shape": )";
    write_dims_json( os, c.out1_n_dims, c.out1_dims );
    os << R"(, "bytes": )" << c.expected_out1_bytes << "}\n";
    os << "  },\n";
}

inline void write_memory_section_json( std::ostringstream& os, const MemorySample& before, const MemorySample& end )
{
    os << R"(  "memory_kib": {)" << "\n";
    os << R"(    "threshold_applied": false,)" << "\n";
    os << R"(    "before": )";
    write_memory_json( os, before );
    os << ",\n";
    os << R"(    "end": )";
    write_memory_json( os, end );
    os << ",\n";
    os << R"(    "delta_cma_free_kib": )";
    write_opt_delta_json( os, before.has_cma_free, before.cma_free_kib, end.has_cma_free, end.cma_free_kib );
    os << ",\n";
    os << R"(    "delta_vm_rss_kib": )";
    write_opt_delta_json( os, before.has_vm_rss, before.vm_rss_kib, end.has_vm_rss, end.vm_rss_kib );
    os << "\n  },\n";
}

inline void write_cycles_json( std::ostringstream& os, const std::vector<CycleReport>& cycles )
{
    os << R"(  "cycles": [)" << "\n";
    for ( std::size_t i = 0u; i < cycles.size(); ++i )
    {
        const CycleReport& c = cycles[i];
        os << R"(    {"cycle": )" << c.cycle << R"(, "load_ms": )";
        write_finite_double_json( os, c.load_ms );
        os << R"(, "unload_ms": )";
        write_finite_double_json( os, c.unload_ms );
        os << R"(, "frames_completed": )" << c.frames_completed << R"(, "errors": )" << c.errors
           << R"(, "non_finite_samples": )" << c.non_finite_samples << R"(, "npu": )";
        write_latency_json( os, c.npu );
        os << R"(, "npu_per_frame": )";
        write_latency_json( os, c.npu_per_frame );
        os << R"(, "npu_istft": )";
        write_latency_json( os, c.npu_istft );
        os << R"(, "memory_after_kib": )";
        write_memory_json( os, c.mem_after );
        os << "}" << ( ( i + 1u < cycles.size() ) ? "," : "" ) << "\n";
    }
    os << "  ],\n";
}

inline bool parse_non_empty_path_opt( const int argc,
                                      const char* const* const argv,
                                      int& i,
                                      const std::string_view flag,
                                      std::string& dst,
                                      std::string& err )
{
    if ( i + 1 >= argc || argv[i + 1][0] == '\0' )
    {
        err = std::string( flag ) + " requires a non-empty path";
        return false;
    }
    dst = argv[++i];
    return true;
}

inline bool parse_bounded_size_opt( const int argc,
                                    const char* const* const argv,
                                    int& i,
                                    const std::string_view flag,
                                    const std::size_t max_val,
                                    std::size_t& dst,
                                    std::string& err )
{
    uint64_t v = 0u;
    if ( i + 1 >= argc || !parse_u64_exact( argv[i + 1], v ) || v == 0u || v > static_cast<uint64_t>( max_val ) )
    {
        err = std::string( flag ) + " requires an integer in [1, " + std::to_string( max_val ) + "]";
        return false;
    }
    dst = static_cast<std::size_t>( v );
    ++i;
    return true;
}

inline bool parse_one_smoke_arg( const int argc,
                                 const char* const* const argv,
                                 int& i,
                                 VocosSmokeConfig& cfg,
                                 std::string& err )
{
    const std::string_view arg = argv[i];
    if ( arg == "--help" || arg == "-h" )
    {
        cfg.show_help = true;
        return true;
    }
    if ( arg == "--model" )
        return parse_non_empty_path_opt( argc, argv, i, "--model", cfg.model_path, err );
    if ( arg == "--report" || arg == "--json" )
        return parse_non_empty_path_opt( argc, argv, i, "--report", cfg.report_path, err );
    if ( arg == "--frames" )
        return parse_bounded_size_opt( argc, argv, i, "--frames", kVocosSmokeMaxFrames, cfg.frames, err );
    if ( arg == "--cycles" )
        return parse_bounded_size_opt( argc, argv, i, "--cycles", kVocosSmokeMaxCycles, cfg.cycles, err );
    if ( arg == "--seed" )
    {
        uint64_t v = 0u;
        if ( i + 1 >= argc || !parse_u64_exact( argv[i + 1], v ) )
        {
            err = "--seed requires an unsigned 64-bit integer";
            return false;
        }
        cfg.seed = v;
        ++i;
        return true;
    }
    err = "Unknown argument: " + std::string( arg );
    return false;
}

inline bool parse_vm_rss_line( const std::string_view line, uint64_t& out_kib ) noexcept
{
    constexpr std::string_view key = "VmRSS:";
    if ( line.size() < key.size() || line.substr( 0u, key.size() ) != key )
        return false;
    std::string_view rest = line.substr( key.size() );
    while ( !rest.empty() && ( rest.front() == ' ' || rest.front() == '\t' ) )
        rest.remove_prefix( 1u );
    std::size_t num_end = 0u;
    while ( num_end < rest.size() && rest[num_end] >= '0' && rest[num_end] <= '9' )
        ++num_end;
    uint64_t kib = 0u;
    if ( !parse_u64_exact( rest.substr( 0u, num_end ), kib ) )
        return false;
    std::string_view unit = rest.substr( num_end );
    while ( !unit.empty() && ( unit.front() == ' ' || unit.front() == '\t' ) )
        unit.remove_prefix( 1u );
    while ( !unit.empty() && ( unit.back() == ' ' || unit.back() == '\t' || unit.back() == '\r' ) )
        unit.remove_suffix( 1u );
    if ( unit != "kB" )
        return false;
    out_kib = kib;
    return true;
}

}  // namespace detail

inline bool parse_vocos_smoke_args( const int argc,
                                    const char* const* const argv,
                                    VocosSmokeConfig& out,
                                    std::string& err )
{
    VocosSmokeConfig cfg {};
    for ( int i = 1; i < argc; ++i )
    {
        if ( !detail::parse_one_smoke_arg( argc, argv, i, cfg, err ) )
            return false;
        if ( cfg.show_help )
        {
            out = cfg;
            return true;
        }
    }
    if ( cfg.model_path.empty() )
    {
        err = "--model is required";
        return false;
    }
    if ( cfg.report_path.empty() )
    {
        err = "--report is required";
        return false;
    }
    if ( cfg.frames > ( kVocosSmokeMaxTotalFrames / cfg.cycles ) )
    {
        err = "frames * cycles exceeds maximum total frames (" + std::to_string( kVocosSmokeMaxTotalFrames ) + ")";
        return false;
    }
    out = cfg;
    return true;
}

inline LatencyStats compute_latency_stats( std::vector<double> samples )
{
    LatencyStats st {};
    if ( samples.empty() )
        return st;
    for ( const double v : samples )
    {
        if ( !std::isfinite( v ) )
        {
            const double qnan = std::numeric_limits<double>::quiet_NaN();
            st.count = samples.size();
            st.p50_ms = qnan;
            st.p95_ms = qnan;
            st.p99_ms = qnan;
            st.max_ms = qnan;
            return st;
        }
    }
    std::sort( samples.begin(), samples.end() );
    const std::size_t n = samples.size();
    const auto pick_pct = [&]( const std::size_t pct ) noexcept -> double {
        const std::size_t q = n / 100u;
        const std::size_t r = n % 100u;
        const std::size_t rank = ( q * pct ) + ( ( ( r * pct ) + 99u ) / 100u );
        const std::size_t idx = ( rank > 0u ) ? std::min( rank - 1u, n - 1u ) : 0u;
        return samples[idx];
    };
    st.count = n;
    st.p50_ms = pick_pct( 50u );
    st.p95_ms = pick_pct( 95u );
    st.p99_ms = pick_pct( 99u );
    st.max_ms = samples[n - 1u];
    return st;
}

inline VocosSmokeVerdict evaluate_vocos_smoke_verdict( const std::size_t cycles_requested,
                                                       const std::size_t cycles_completed,
                                                       const std::size_t error_count,
                                                       const std::size_t non_finite_samples,
                                                       const double p99_npu_istft_ms,
                                                       const double p99_limit_ms = kVocosSmokeP99LimitMs )
{
    VocosSmokeVerdict v {};
    if ( cycles_requested == 0u || cycles_completed < cycles_requested )
    {
        v.pass = false;
        v.reason = "incomplete_cycles";
        return v;
    }
    if ( error_count > 0u )
    {
        v.pass = false;
        v.reason = "synthesis_errors";
        return v;
    }
    if ( non_finite_samples > 0u )
    {
        v.pass = false;
        v.reason = "non_finite_samples";
        return v;
    }
    if ( !std::isfinite( p99_npu_istft_ms ) || p99_npu_istft_ms > p99_limit_ms )
    {
        v.pass = false;
        v.reason = "p99_exceeds_limit";
        return v;
    }
    v.pass = true;
    v.reason = "ok";
    return v;
}

inline void fill_deterministic_mel_fp16( const uint64_t seed,
                                         const std::size_t cycle_idx,
                                         const std::size_t frame_idx,
                                         uint16_t* const out_mel_100 ) noexcept
{
    if ( out_mel_100 == nullptr )
        return;
    uint64_t st = seed ^ ( static_cast<uint64_t>( cycle_idx ) * 0xD1B54A32D192ED03uLL ) ^
                  ( static_cast<uint64_t>( frame_idx ) * 0x94D049BB133111EBuLL );
    for ( std::size_t i = 0u; i < audio::kLatentMelBins; ++i )
    {
        const uint64_t r = detail::splitmix64_next( st );
        const double unit = static_cast<double>( r >> 11u ) * ( 1.0 / 9007199254740992.0 );
        const float mel = static_cast<float>( -6.0 + ( unit * 8.0 ) );
        out_mel_100[i] = float_to_fp16( mel );
    }
}

inline bool parse_proc_status_vm_rss_kib( const std::string_view text, uint64_t& out_kib ) noexcept
{
    std::size_t pos = 0u;
    while ( pos < text.size() )
    {
        const std::size_t nl = text.find( '\n', pos );
        const std::size_t end = ( nl == std::string_view::npos ) ? text.size() : nl;
        if ( detail::parse_vm_rss_line( text.substr( pos, end - pos ), out_kib ) )
            return true;
        pos = ( nl == std::string_view::npos ) ? text.size() : ( nl + 1u );
    }
    return false;
}

inline MemorySample sample_process_memory()
{
    MemorySample m {};
    std::ifstream meminfo_in( "/proc/meminfo" );
    if ( meminfo_in.is_open() )
    {
        std::ostringstream ss;
        ss << meminfo_in.rdbuf();
        sys::MeminfoSnapshot snap {};
        if ( sys::parse_meminfo( ss.str(), snap ).ok() && snap.has_cma_free )
        {
            m.has_cma_free = true;
            m.cma_free_kib = snap.cma_free_kib;
        }
    }
    std::ifstream status_in( "/proc/self/status" );
    if ( status_in.is_open() )
    {
        std::ostringstream ss;
        ss << status_in.rdbuf();
        uint64_t rss_kib = 0u;
        if ( parse_proc_status_vm_rss_kib( ss.str(), rss_kib ) )
        {
            m.has_vm_rss = true;
            m.vm_rss_kib = rss_kib;
        }
    }
    return m;
}

inline std::string sha256_bytes_hex( const uint8_t* const data, const std::size_t len )
{
    detail::Sha256Hasher hasher;
    hasher.update( data, len );
    return hasher.finish_hex();
}

inline bool sha256_file_hex( const std::string& path, std::string& out_hex, std::string& err )
{
    std::ifstream in( path, std::ios::binary );
    if ( !in.is_open() )
    {
        err = "Failed to open model file for SHA-256: " + path;
        return false;
    }
    detail::Sha256Hasher hasher;
    std::array<char, 65536u> buf {};
    while ( in.good() )
    {
        in.read( buf.data(), static_cast<std::streamsize>( buf.size() ) );
        const std::streamsize got = in.gcount();
        if ( got > 0 )
            hasher.update( reinterpret_cast<const uint8_t*>( buf.data() ), static_cast<std::size_t>( got ) );
    }
    if ( !in.eof() && in.fail() )
    {
        err = "I/O error while reading model file for SHA-256: " + path;
        return false;
    }
    out_hex = hasher.finish_hex();
    return true;
}

inline std::string format_vocos_smoke_report_json( const VocosSmokeReport& r )
{
    std::ostringstream os;
    os << std::fixed << std::setprecision( 4 );
    os << "{\n";
    os << R"(  "commit": ")" << detail::json_escape( r.commit ) << R"(",)" << "\n";
    os << R"(  "model_path": ")" << detail::json_escape( r.model_path ) << R"(",)" << "\n";
    os << R"(  "model_sha256": ")" << detail::json_escape( r.model_sha256 ) << R"(",)" << "\n";
    os << R"(  "npu_core": "RKNN_NPU_CORE_2",)" << "\n";
    os << R"(  "seed": )" << r.seed << ",\n";
    os << R"(  "frames_per_cycle": )" << r.frames_per_cycle << ",\n";
    os << R"(  "cycles_requested": )" << r.cycles_requested << ",\n";
    os << R"(  "cycles_completed": )" << r.cycles_completed << ",\n";
    os << R"(  "audio_quality_checked": false,)" << "\n";
    os << R"(  "audio_quality_note": "Audio quality is not checked by this smoke tool; )"
       << R"(only load/unload, synthesis speed, and numeric/memory stability are measured.",)" << "\n";
    detail::write_io_contract_json( os, r.contract );
    os << R"(  "latency_ms": {)" << "\n";
    os << R"(    "npu": )";
    detail::write_latency_json( os, r.npu_overall );
    os << ",\n";
    os << R"(    "npu_per_frame": )";
    detail::write_latency_json( os, r.npu_per_frame_overall );
    os << ",\n";
    os << R"(    "npu_istft": )";
    detail::write_latency_json( os, r.npu_istft_overall );
    os << ",\n";
    os << R"(    "p99_limit_ms": )";
    detail::write_finite_double_json( os, r.p99_limit_ms );
    os << "\n  },\n";
    os << R"(  "error_count": )" << r.error_count << ",\n";
    os << R"(  "non_finite_samples": )" << r.non_finite_samples << ",\n";
    detail::write_memory_section_json( os, r.mem_before, r.mem_end );
    detail::write_cycles_json( os, r.cycles );
    os << R"(  "verdict": ")" << ( r.verdict.pass ? "PASS" : "FAIL" ) << R"(",)" << "\n";
    os << R"(  "verdict_reason": ")" << detail::json_escape( r.verdict.reason ) << R"(")" << "\n";
    os << "}\n";
    return os.str();
}

}  // namespace light_ai::tools
