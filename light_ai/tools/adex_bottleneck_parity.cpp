// SPDX-License-Identifier: MIT
// tools/adex_bottleneck_parity.cpp
// AC-05-N1 (Master Plan v1.5, PR-W4-05): AdEx Tier 1 first-spike timing parity
// against FP32 oracle (dt = 0.05 ms) on real cortical RS parameters
// (a=2.0 nS, tau_w=120 ms, b=60 pA, V_peak=+20 mV, clamp[-20, 10]) over
// I = [1.05..3.00] * 180 pA. Proves dt=1.0 ms lags > 2.0 ms and dt=0.5 ms passes.

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

#include "biocore/adex_tier1_soa.hpp"

namespace
{
    constexpr int kExitOk = 0;
    constexpr int kExitFail = 1;
    constexpr int kExitBadCli = 2;

    void print_usage()
    {
        std::cout << "Usage: adex_bottleneck_parity [--help]\n"
                  << "  Sweeps I = [1.05..3.00] * 180 pA on real AdEx Tier 1 parameters.\n"
                  << "  Verifies dt=0.5 ms (FP32 & SoA int16) passes |dT| <= 2.0 ms vs dt=0.05 ms oracle,\n"
                  << "  and confirms dt=1.0 ms exceeds 2.0 ms lag in the bottleneck regime.\n";
    }

    bool parse_args( const std::vector<std::string_view>& args, bool& out_help )
    {
        out_help = false;
        if ( args.empty() )
        {
            return true;
        }
        if ( args.size() == 1u && ( args[0] == "--help" || args[0] == "-h" ) )
        {
            out_help = true;
            return true;
        }
        return false;
    }

    double print_grid_and_max_err( const std::string_view label,
                                   const std::vector<biocore::AdexBottleneckPoint>& pts,
                                   bool& out_all_firing_matched )
    {
        out_all_firing_matched = true;
        double max_abs_err = 0.0;
        std::cout << "=== " << label << " ===\n";
        std::cout << std::fixed << std::setprecision( 2 );
        for ( const auto& p : pts )
        {
            std::cout << "  I=" << p.i_mult << "x180 (" << p.i_ext_pa << " pA): ";
            if ( !p.oracle_spiked && !p.test_spiked )
            {
                std::cout << "NONE (adapted)\n";
                continue;
            }
            if ( p.oracle_spiked != p.test_spiked )
            {
                out_all_firing_matched = false;
                std::cout << "MISMATCH\n";
                continue;
            }
            const double abs_err = std::fabs( p.dt_err_ms );
            if ( abs_err > max_abs_err )
            {
                max_abs_err = abs_err;
            }
            std::cout << "oracle=" << p.oracle_t1_ms << " ms, test=" << p.test_t1_ms
                      << " ms, dT=" << p.dt_err_ms << " ms\n";
        }
        return max_abs_err;
    }
}  // namespace

int main( const int argc, char* const* const argv )
{
    std::vector<std::string_view> args;
    if ( argc > 1 )
    {
        args.reserve( static_cast<size_t>( argc - 1 ) );
        for ( int i = 1; i < argc; ++i )
        {
            args.emplace_back( argv[i] );
        }
    }
    bool help_only = false;
    if ( !parse_args( args, help_only ) )
    {
        std::cerr << "Error: invalid arguments\n";
        print_usage();
        return kExitBadCli;
    }
    if ( help_only )
    {
        print_usage();
        return kExitOk;
    }

    namespace bc = biocore;

    std::vector<bc::AdexBottleneckPoint> pts_dt05_fp32;
    std::vector<bc::AdexBottleneckPoint> pts_dt05_soa;
    std::vector<bc::AdexBottleneckPoint> pts_dt10_fp32;
    uint32_t sat_fp32 = 0u;
    uint32_t sat_soa = 0u;
    uint32_t sat_dt10 = 0u;

    bc::evaluate_adex_bottleneck_grid( bc::kAdexDt05Ms, false, pts_dt05_fp32, sat_fp32 );
    bc::evaluate_adex_bottleneck_grid( bc::kAdexDt05Ms, true, pts_dt05_soa, sat_soa );
    bc::evaluate_adex_bottleneck_grid( bc::kAdexDt10Ms, false, pts_dt10_fp32, sat_dt10 );

    bool ok_fp32 = false;
    bool ok_soa = false;
    bool ok_dt10 = false;
    const double max_err_05_fp32 = print_grid_and_max_err( "FP32 dt=0.5 ms", pts_dt05_fp32, ok_fp32 );
    const double max_err_05_soa = print_grid_and_max_err( "SoA int16 dt=0.5 ms", pts_dt05_soa, ok_soa );
    const double max_err_10_fp32 = print_grid_and_max_err( "FP32 dt=1.0 ms (expected > 2.0 ms)", pts_dt10_fp32, ok_dt10 );

    const bool pass_05_fp32 = ok_fp32 && ( sat_fp32 == 0u ) && ( max_err_05_fp32 <= bc::kSoaBottleneckMaxDtMs );
    const bool pass_05_soa = ok_soa && ( sat_soa == 0u ) && ( max_err_05_soa <= bc::kSoaBottleneckMaxDtMs );
    const bool dt10_exceeds = ok_dt10 && ( sat_dt10 == 0u ) && ( max_err_10_fp32 > bc::kSoaBottleneckMaxDtMs );

    std::cout << "SUMMARY: dt05_fp32_max_err=" << max_err_05_fp32 << " ms (" << ( pass_05_fp32 ? "PASS" : "FAIL" )
              << "), dt05_soa_max_err=" << max_err_05_soa << " ms (sat=" << sat_soa << ", "
              << ( pass_05_soa ? "PASS" : "FAIL" ) << "), dt10_max_err=" << max_err_10_fp32
              << " ms (exceeds_2ms=" << ( dt10_exceeds ? "YES" : "NO" ) << ")\n";

    return ( pass_05_fp32 && pass_05_soa && dt10_exceeds ) ? kExitOk : kExitFail;
}
